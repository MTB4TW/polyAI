"""Tests for tools/kevinz_bot (kevinz917's engine and bots as opponents).

Pure tests always run. Engine tests run when their engine (`polytopia_engine_rs`) is installed in this venv and
their clone is at KEVINZ_BOT_SRC; the policy-server test also needs their virtualenv (KEVINZ_BOT_PYTHON) and
KEVINZ_RUN_SERVER_TESTS=1 (it loads JAX and the champion, ~10 s). docs/kevinz-bot.md says how to set them up.
"""

import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.kevinz_bot import engine as ke  # noqa: E402
from tools.kevinz_bot.client import parse_spec  # noqa: E402

HAVE_ENGINE = importlib.util.find_spec("polytopia_engine_rs") is not None and (
    ke.source_dir() / "src/polytopia_bot/gpu/rules.json").exists()


class PureTest(unittest.TestCase):
    def test_view_layout_width(self):
        for size in (11, 14, 18):
            n = size * size
            width = sum(int(np.prod(s)) if s else 1 for _, s in ke.view_layout(size))
            self.assertEqual(width, (40 + 3) * n + 397 + 128)  # engine-rs kernels.rs view_width, 3 history turns

    def test_catalog_width(self):
        n = 121
        self.assertEqual(sum(a * b for a, b in ke.family_shapes(11)), 2 * n * n + 2 * n * 128 + 128 + n * 20 + 20)

    def test_parse_spec(self):
        self.assertEqual(parse_spec("champion"), {"bot": "champion", "search": "off"})
        self.assertEqual(parse_spec("champion+search:lanes=8:replies=16"),
                         {"bot": "champion", "search": "studio", "lanes": 8, "replies": 16})
        self.assertEqual(parse_spec("hero-1v1:sample")["sample"], True)

    def test_league_leaves_the_champion_to_the_env(self):
        # The league's scripted opponents are Tribes Java agents (polyfish); the polybots env plays kevinz:BOT itself.
        from pol_env.Tribes.py import combat_selfplay as S
        from pol_env.Tribes.py import polybots_env as pe

        given = {"POLYVISION_COMBAT_LEAGUE_SCRIPTED": "kevinz:champion",
                 "POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB": "0.75", "POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB": "0"}
        with self.assertRaises(ValueError):
            S.CombatLeague(dict(given))
        league = S.CombatLeague(pe.league_environ(given))
        self.assertIsNone(league.scripted)
        self.assertEqual(league.simple_prob, 0.0)
        self.assertEqual(given["POLYVISION_COMBAT_LEAGUE_SCRIPTED"], "kevinz:champion")  # the env still reads it
        polyfish = dict(given, POLYVISION_COMBAT_LEAGUE_SCRIPTED="polyfish")
        self.assertEqual(pe.league_environ(polyfish), polyfish)


@unittest.skipUnless(HAVE_ENGINE, "their engine is not installed (docs/kevinz-bot.md)")
class EngineTest(unittest.TestCase):
    def setUp(self):
        from pol_env.Tribes.py import polybots_env as pe
        self.pe = pe
        self.batch = pe.make_batch(ke, 11)
        self.game = pe.EngineGame(self.batch, ke)

    def _play(self, seed, decisions=400):
        from tools import arena_bot as ab
        pe, g = self.pe, self.game
        g.reset(seed, [ke.TRIBE_BARDUR] * 2, 1, 4, 3000)
        rng = np.random.default_rng(seed)
        for _ in range(decisions):
            if not g.playing():
                break
            yield g, ab
            g.play(pe.rush_move(g.turn(), rng))

    def test_rush_games_translate(self):
        unmapped = {}
        for g, ab in self._play(1):
            turn = g.turn()
            tr = ab.translate(turn, g.turns_ended.get(g.mover(), 0))
            self.assertTrue(any(a["type"] == "END_TURN" for a in tr.legal))
            for k, v in tr.unmapped.items():
                unmapped[k] = unmapped.get(k, 0) + v
            self.assertEqual(len(turn.moves), len(self.batch.move_triples()))
        self.assertNotIn("Move", unmapped)
        self.assertNotIn("Attack", unmapped)

    def test_fog(self):
        for g, _ in self._play(2, 120):
            t = g.turn()
            names = t.names["tile_planes"]
            explored = t.tiles[names.index("explored")] == 1
            for plane in ("terrain", "unit_kind", "unit_owner", "improvement", "ruling_city"):
                self.assertTrue(np.all(t.tiles[names.index(plane)][~explored] == -1), plane)
            # nothing of the other seat's own-only fields leaks
            other = 3 - g.mover()
            owner = t.tiles[names.index("unit_owner")]
            self.assertTrue(np.all(t.tiles[names.index("unit_moved")][owner == other] == -1))
        self.assertGreater(int((~explored).sum()), 0)

    def test_previews_predict_kills(self):
        checked = 0
        for g, _ in self._play(3, 2000):
            t = g.turn()
            kinds = self.pe.move_kinds(t)
            for i, k in enumerate(kinds):
                if k != "Attack":
                    continue
                flags = int(t.previews[i][3])
                victim = int(t.moves[i][2])
                ex = self.batch.export_state()
                self.assertEqual(int(t.previews[i][0]), 1)
                # play it on a copy: the preview's kill flag matches what the engine does
                copy = ke.Batch(size=11)
                copy.batch.import_(ex)
                copy._touch()
                copy._status = ke.STATUS_PLAYING
                self.assertTrue(copy.step_triple(*self.batch.move_triples()[i]))
                after = copy.export_state()
                killed = int(np.asarray(after["units.owner"])[0][victim]) != int(np.asarray(ex["units.owner"])[0][victim])
                self.assertEqual(bool(flags & ke.PREVIEW_KILLS), killed)
                checked += 1
            if checked >= 10:
                break
        self.assertGreater(checked, 0)

    def test_rejects_other_maps(self):
        with self.assertRaises(ValueError):
            self.batch.reset([0], [1], [4, 4], map=3)


@unittest.skipUnless(HAVE_ENGINE and os.environ.get("KEVINZ_RUN_SERVER_TESTS") == "1",
                     "set KEVINZ_RUN_SERVER_TESTS=1 (needs their virtualenv)")
class ServerTest(unittest.TestCase):
    def test_champion_plays_legal_turns(self):
        from pol_env.Tribes.py import polybots_env as pe
        from tools.kevinz_bot.client import KevinzClient, KevinzSeat

        client = KevinzClient("champion", size=11, max_turns=30)
        try:
            seat = KevinzSeat(client)
            game = pe.EngineGame(pe.make_batch(ke, 11), ke)
            game.reset(5, [4, 4], 1, 4, 3000)
            seat.reset(5)
            rng = np.random.default_rng(0)
            while game.playing() and game.batch.turn_number() < 6:
                game.play(seat.move_game(game) if game.mover() == 1 else pe.rush_move(game.turn(), rng))
            self.assertEqual(seat.counts["replans"], 0)
            self.assertEqual(seat.counts["server_errors"], 0)
            self.assertGreater(seat.counts["policy"], 5)
        finally:
            client.close()

    def test_labels_are_a_distribution_whose_greedy_move_is_their_move(self):
        """op "label": the product of their three conditionals sums to 1 over the legal catalog, and the sequential
        argmax of it (tools/kevinz_distill.generate.greedy_row) is the move their deterministic policy plays."""
        from tools.kevinz_bot.client import KevinzClient
        from tools.kevinz_distill.generate import greedy_row

        client = KevinzClient("champion", size=11, max_turns=30)
        try:
            b = ke.Batch(size=11)
            agree = total = 0
            for seed in (3, 4):
                b.reset(seeds=(seed,))
                for _ in range(25):
                    if b.status()[0] != ke.STATUS_PLAYING:
                        break
                    state = b.export_state()
                    idx, logp, value, _ = client.teacher_label(state)
                    self.assertAlmostEqual(float(np.exp(logp.astype(np.float64)).sum()), 1.0, places=4)
                    self.assertTrue(-1.5 < value < 1.5)
                    triples = np.asarray(b.move_triples(), np.int64).reshape(-1, 3)
                    widths = np.array([w for _, w in ke.family_shapes(11)])
                    flat = b._offsets[triples[:, 0]] + triples[:, 1] * widths[triples[:, 0]] + triples[:, 2]
                    self.assertEqual(sorted(flat.tolist()), sorted(idx.tolist()))  # the same legal entries
                    lp = dict(zip(idx.tolist(), logp.tolist()))
                    row = greedy_row(triples[:, 0], triples[:, 1], np.array([lp[int(f)] for f in flat]))
                    actions, _ = client.turn(state, seed=0)
                    total += 1
                    agree += tuple(actions[0]) == tuple(int(v) for v in triples[row])
                    self.assertTrue(b.step_triple(*actions[0]))
            self.assertEqual(agree, total)
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
