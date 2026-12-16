"""tools/human_replay.py: weights, command parsing, the real-game replay on saved states, the slot labels, shards.

Needs polybots-engine with the PolyAI patch (export_state / import_state: PYTHONPATH=$HOME/engine-fast-patched) and,
for the encoder tests, the Java wrapper and the allfeat 1M checkpoint; the real-game tests read the bot's private
saved states (~/.local/state/polyai-bot) and print nothing of them. Each test is skipped when what it needs is
missing. No map seeds are played here except the play-page record's own (40060)."""

import glob
import json
import os
import struct
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools import human_replay as hr  # noqa: E402

UNREADABLE = hr.STATE_ROOT / "unreadable"
LOG = hr.STATE_ROOT / "games.jsonl"
RECORDS = sorted(glob.glob(str(hr.PLAY_PAGE_DIR / "*.json")))


def engine():
    try:
        import engine_fast as ef
    except ImportError:
        return None
    return ef if hasattr(ef.Batch, "export_state") else None


def states(prefix):
    return sorted(glob.glob(str(UNREADABLE / f"{prefix}_*.bin")))


def wrapper_available():
    return engine() is not None and (REPO_ROOT / "pol_env/Tribes/out").is_dir() and hr.DEFAULT_MODEL.exists() \
        and Path(str(hr.DEFAULT_MODEL) + ".action_interface.json").exists()


_LABELER = None


def labeler():
    global _LABELER
    if _LABELER is None:
        _LABELER = hr.Labeler(hr.DEFAULT_MODEL)
    return _LABELER


class WeightTest(unittest.TestCase):
    def test_formula(self):
        self.assertAlmostEqual(hr.position_weight(1500, True), 1.0)
        self.assertAlmostEqual(hr.position_weight(1500, False), 0.5)
        self.assertAlmostEqual(hr.position_weight(None, True), 1.0)
        self.assertAlmostEqual(hr.position_weight(1900, True), 4.0)  # 10 ** 1 clipped at 4
        self.assertAlmostEqual(hr.position_weight(1700, True), 10 ** 0.5, places=5)
        self.assertAlmostEqual(hr.position_weight(1000, True), 0.25)  # clipped at 0.25
        self.assertAlmostEqual(hr.position_weight(1000, False), 0.125)

    def test_forbidden_seeds(self):
        for s in (101, 600, 1001, 1360, 20000, 29999):
            self.assertTrue(hr.seed_forbidden(s))
        for s in (100, 601, 1361, 30000, 40060):
            self.assertFalse(hr.seed_forbidden(s))


class ParseCommandsTest(unittest.TestCase):
    def test_synthetic(self):
        cmds = [struct.pack("<H", 15) + b"\x01", struct.pack("<H", 6) + bytes(21), struct.pack("<H", 35) + b"\x02\x02\x00\x01"]
        tail = struct.pack("<H", len(cmds)) + b"".join(cmds) + struct.pack("<H", 0) + bytes(5)
        state = struct.pack("<I", 124) + b"\x07" * 40 + tail
        self.assertEqual(hr.parse_commands(state, 3), cmds)
        self.assertIsNone(hr.parse_commands(state, 4))


@unittest.skipUnless(engine() is not None and states("21ef8d3f") and LOG.exists(),
                     "needs the patched engine and the saved 21ef8d3f states")
class RealReplayTest(unittest.TestCase):
    """Game 21ef8d3f (14x14, 8 snapshots at commands 1..17): replayed from the human's first decision through the
    game's end, every command matched uniquely to one legal move, every later snapshot equal to the replay."""

    def test_replay_matches_every_snapshot(self):
        ef = engine()
        from pol_env.Tribes.py import polybots_env as pe
        facts = hr.facts_for(hr.game_facts(LOG), "21ef8d3f")
        self.assertTrue(facts.get("human_account"))
        snaps = [hr.read_snapshot(ef, p, hr.BOT_ACCOUNT_ID, facts["human_account"]) for p in states("21ef8d3f")]
        snaps = [s for s in snaps if s]
        self.assertGreaterEqual(len(snaps), 5)
        master = max(snaps, key=lambda s: s.n).commands
        for s in snaps:  # every state's history is a prefix of the latest one
            self.assertEqual(s.commands, master[:s.n])
        human_seat = 3 - snaps[0].bot_seat
        stats = Counter()
        seen = list(hr.replay_real_game(ef, pe, snaps, human_seat, stats))
        self.assertGreater(len(seen), 0)
        self.assertGreater(stats["snapshot_checks_ok"], 0)
        self.assertEqual(stats["snapshot_checks_failed"], 0)
        # every human decision is the human's own view: the engine's player to move is the human
        for d in seen:
            self.assertEqual(int(d.turn.scalars[0]), human_seat)
            self.assertEqual(d.seat, human_seat)
            self.assertEqual(master[d.cmd][2], human_seat)  # the recorded command was the human's
        # the human's moves are all the human-player commands after the earliest playable snapshot
        first = min(s.n for s in snaps if s.mover_account)
        self.assertEqual(len(seen), sum(1 for c in master[first:] if c[2] == human_seat))
        self.assertEqual(stats["bot_commands"] + stats["human_commands"] + stats["commands_nature_skipped"]
                         + sum(v for k, v in stats.items() if k.startswith("replay_stopped")),
                         len(master) - first)

    def test_human_view_from_load_equals_replay(self):
        """A human-to-move snapshot loaded for the human's account (their own view and moves) equals the replayed
        game at that command."""
        ef = engine()
        facts = hr.facts_for(hr.game_facts(LOG), "21ef8d3f")
        snaps = sorted((s for s in (hr.read_snapshot(ef, p, hr.BOT_ACCOUNT_ID, facts["human_account"])
                                    for p in states("21ef8d3f")) if s), key=lambda s: s.n)
        human = [s for s in snaps if s.mover_account == facts["human_account"]]
        self.assertGreaterEqual(len(human), 2)
        a, b = human[0], human[1]
        x = ef.Batch(games=1, size=a.size)
        x.load(0, a.data, a.mover_account)
        r = ef.Batch(games=1, size=a.size)
        r.import_state(0, x.export_state(0))
        master = max(snaps, key=lambda s: s.n).commands
        for k in range(a.n, b.n):
            c = master[k]
            if c[2] == hr.NATURE:
                continue
            nl = int(r.moves()[0][1])
            hits = [i for i in range(nl) if bytes(r.command(0, i))[4:] == c]
            self.assertEqual(len(hits), 1)
            r.step(np.array(hits, dtype=np.int32))
        y = ef.Batch(games=1, size=b.size)
        seat, n = y.load(0, b.data, b.mover_account)
        self.assertEqual(n, b.n)
        self.assertTrue(np.array_equal(np.asarray(y.moves()[1]), np.asarray(r.moves()[1])))
        for u, v in zip(y.views(), r.views()):
            self.assertTrue(np.array_equal(np.asarray(u), np.asarray(v)))


@unittest.skipUnless(engine() is not None and states("0d24b6f2") and states("9a65b778"),
                     "needs the patched engine and the saved 11x11 states")
class SavedElevenStatesTest(unittest.TestCase):
    def test_load_parse_and_import(self):
        """Each saved 11x11 state: read for the bot, its whole command list parsed, and the exported game imported
        again gives the same legal moves (and the same `command` bytes) and the same view."""
        ef = engine()
        for prefix in ("0d24b6f2", "9a65b778"):
            s = hr.read_snapshot(ef, states(prefix)[0], hr.BOT_ACCOUNT_ID, None)
            self.assertIsNotNone(s)
            self.assertEqual(s.size, 11)
            self.assertEqual(s.mover_account, hr.BOT_ACCOUNT_ID)
            self.assertEqual(len(s.commands), s.n)
            self.assertTrue(set(c[2] for c in s.commands) <= {1, 2, hr.NATURE})
            b = ef.Batch(games=1, size=11)
            b.load(0, s.data, hr.BOT_ACCOUNT_ID)
            r = ef.Batch(games=1, size=11)
            r.import_state(0, b.export_state(0))
            self.assertTrue(np.array_equal(np.asarray(b.moves()[1]), np.asarray(r.moves()[1])))
            self.assertTrue(np.array_equal(np.asarray(b.views()[0]), np.asarray(r.views()[0])))
            nl = int(b.moves()[0][1])
            self.assertEqual([bytes(b.command(0, i)) for i in range(nl)], [bytes(r.command(0, i)) for i in range(nl)])

    def test_a_single_snapshot_yields_no_positions(self):
        """With one state, at the bot's turn, every human move is in the past: nothing to replay (the state holds the
        current game, not its start)."""
        ef = engine()
        from pol_env.Tribes.py import polybots_env as pe
        s = hr.read_snapshot(ef, states("0d24b6f2")[0], hr.BOT_ACCOUNT_ID, None)
        stats = Counter()
        self.assertEqual(list(hr.replay_real_game(ef, pe, [s], 3 - s.bot_seat, stats)), [])
        self.assertEqual(stats["commands_before_first_snapshot"], s.n)


@unittest.skipUnless(wrapper_available() and states("0d24b6f2") and states("9a65b778"),
                     "needs the engine, the Java wrapper, the allfeat checkpoint and the saved 11x11 states")
class SlotLabelTest(unittest.TestCase):
    def test_label_is_the_inverse_of_policy_seat(self):
        """On real 11x11 views: for every legal engine move, the labelled slot is the one PolicySeat would play it
        through (slot -> global id -> id_to_raw -> arena_index -> the same engine row)."""
        ef = engine()
        lab = labeler()
        pe = lab.pe
        totals = Counter()
        for prefix in ("0d24b6f2", "9a65b778"):
            s = hr.read_snapshot(ef, states(prefix)[0], hr.BOT_ACCOUNT_ID, None)
            batch = pe.make_batch(ef, 11)
            b = ef.Batch(games=1, size=11)
            b.load(0, s.data, hr.BOT_ACCOUNT_ID)
            batch.import_state(0, b.export_state(0))
            g = pe.EngineGame(batch, ef)
            turn = g.turn()
            te = int(turn.scalars[list(turn.names["scalar_fields"]).index("turn")])
            turns = min(te, lab.horizon - 1)
            tr = pe.ab.translate(turn, turns)
            memory = {}
            pe.attach_extra(lab.encoder, tr, turn, turns, memory)
            enc = lab.encoder.encode(tr.obs, tr.legal, turns)
            slots = np.flatnonzero(enc.valid)
            for index in range(len(turn.moves)):
                row, why = lab.label(hr.Decision(turn, index, te, s.n, int(turn.scalars[0]), te), {})
                if row is None:
                    totals[why.split(":")[0]] += 1
                    continue
                totals["labelled"] += 1
                self.assertAlmostEqual(float(row["teacher"].sum()), 1.0, places=6)
                self.assertEqual(float(row["teacher"][row["chosen"]]), float(row["teacher"].max()))
                self.assertTrue(np.array_equal(row["ids"], enc.ids[slots]))
                gid = int(row["ids"][row["chosen"]])
                self.assertEqual(int(tr.arena_index[enc.id_to_raw[gid]]), index)  # PolicySeat._move's mapping
                self.assertTrue(np.array_equal(row["obs"], enc.vec))
        self.assertGreater(totals["labelled"], 0)
        self.assertGreater(totals["labelled"], totals["not_translated"])

    @unittest.skipUnless(RECORDS, "needs a play-page record")
    def test_label_round_trip_on_rich_positions(self):
        """The same check on the play-page game's positions with many moves (either seat, test only: nothing is
        written), so moves, attacks, trains and builds are all covered."""
        lab = labeler()
        pe, ef = lab.pe, lab.ef
        rec = json.loads(Path(RECORDS[0]).read_text())
        batch = pe.make_batch(ef, 11)
        game = pe.EngineGame(batch, ef)
        game.reset(int(rec["seed"]), rec["tribes"], 1, pe.MODE_MIGHT, 3000)
        kinds, checked = Counter(), 0
        for m in rec["moves"]:
            game._turn = None
            turn = game.turn()
            if len(turn.moves) >= 8 and checked < 5:
                checked += 1
                te = game.turns_ended[game.mover()]
                for index in range(len(turn.moves)):
                    row, why = lab.label(hr.Decision(turn, index, te, m["n"], game.mover(), te), {})
                    if row is None:
                        kinds[why] += 1
                        continue
                    kinds["labelled:" + row["kind"]] += 1
                    tr = pe.ab.translate(turn, min(te, lab.horizon - 1))
                    enc = lab.encoder.encode(tr.obs, tr.legal, min(te, lab.horizon - 1))
                    gid = int(row["ids"][row["chosen"]])
                    self.assertEqual(int(tr.arena_index[enc.id_to_raw[gid]]), index)
            game.play(int(m["index"]))
        self.assertEqual(checked, 5)
        self.assertGreater(kinds["labelled:Move"], 0)
        self.assertGreater(sum(v for k, v in kinds.items() if k.startswith("labelled")),
                           sum(v for k, v in kinds.items() if not k.startswith("labelled")))
        print("label coverage on 5 play-page positions:", dict(kinds))


@unittest.skipUnless(wrapper_available() and RECORDS, "needs the engine, the Java wrapper, the checkpoint, a record")
class PlayPageTest(unittest.TestCase):
    def test_build_shards_from_the_record(self):
        rec = json.loads(Path(RECORDS[0]).read_text())
        human_moves = [m for m in rec["moves"] if m["who"] == "human"]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "shards"
            args = hr.parse_args(["--out", str(out), "--states-dir", "", "--unreadable-dir", "", "--log", "",
                                  "--play-page-dir", str(hr.PLAY_PAGE_DIR), "--keep-passive-games"])
            summary = hr.build(args, labeler())
            self.assertEqual(summary["human_decisions"], sum(len([m for m in json.loads(Path(r).read_text())["moves"]
                                                                  if m["who"] == "human"]) for r in RECORDS))
            self.assertGreater(summary["labelled"], 0)
            self.assertTrue(summary["shards"])
            d = np.load(out / summary["shards"][0])
            from tools.kevinz_distill.generate import SHARD_FIELDS
            for k in SHARD_FIELDS:
                if k != "priv":
                    self.assertIn(k, d.files)
            for k in ("weight", "elo", "won", "cmd", "source"):
                self.assertIn(k, d.files)
            n = len(d["obs"])
            starts = d["legal_start"]
            self.assertEqual(len(starts), n + 1)
            self.assertEqual(int(starts[-1]), len(d["ids"]))
            for i in range(n):
                t = d["teacher"][starts[i]:starts[i + 1]]
                self.assertAlmostEqual(float(t.sum()), 1.0, places=6)
                self.assertEqual(float(t[int(d["chosen"][i])]), float(t.max()))
            # only the human's seat, never the bot's moves
            self.assertTrue((d["seat"] == rec["human_seat"]).all())
            self.assertTrue((d["role"] == hr.HUMAN_ROLE).all())
            self.assertTrue(set(d["cmd"].tolist()) <= {m["n"] for m in human_moves})
            won = rec["outcome"] == "win"
            self.assertTrue(np.allclose(d["weight"], hr.position_weight(1500, won)))
            self.assertTrue((d["outcome"] == (1 if won else -1)).all())
            self.assertEqual(os.stat(out / summary["shards"][0]).st_mode & 0o777, 0o600)
            # without --keep-passive-games a game of nothing but EndTurn is left out
            if all(m["kind"] == "EndTurn" for m in human_moves):
                args = hr.parse_args(["--out", str(Path(tmp) / "b"), "--states-dir", "", "--unreadable-dir", "",
                                      "--log", "", "--play-page-dir", str(hr.PLAY_PAGE_DIR)])
                self.assertEqual(hr.build(args, labeler())["labelled"], 0)


if __name__ == "__main__":
    unittest.main()
