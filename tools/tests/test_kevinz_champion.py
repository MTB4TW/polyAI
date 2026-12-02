"""Tests for tools/kevinz_bot/champion.py: kevinz917's champion ported onto polybots-engine (engine_fast).

Pure tests always run (random weights, synthetic views). The others run when what they need is present:
- their clone at KEVINZ_BOT_SRC (rule table and weights): ids, weight loading;
- their engine (`polytopia_engine_rs`) as well: the encoder, catalog and decisions against their own observe() on
  positions of their engine (tools/kevinz_bot/validate_champion.py, a short run);
- engine_fast as well: the ported champion plays polybots-engine games to the end.
docs/kevinz-bot.md ("The champion on polybots-engine") describes the port and the full validation.
"""

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.kevinz_bot import champion as ch  # noqa: E402

KINDS = {"Attack": 2, "Boost": 25, "BreakPeace": 29, "Build": 1, "Capture": 7, "CityReward": 11, "Destroy": 9,
         "Disband": 10, "Disembark": 36, "EndMatch": 22, "EndTurn": 15, "EstablishEmbassy": 30, "ExamineRuins": 14,
         "HealOthers": 4, "Move": 6, "PeaceRequestResponse": 28, "PeaceTreaty": 27, "Promote": 13, "Recover": 3,
         "Research": 8, "Resign": 35, "Train": 5, "Upgrade": 16}
KIND_NAMES = {v: k for k, v in KINDS.items()}
TILE_PLANES = ["explored", "terrain", "climate", "resource", "improvement", "improvement_level", "owner",
               "capital_of", "ruling_city", "road", "route", "effects", "ruin_hint", "unit_kind", "unit_owner",
               "unit_health", "unit_veteran", "unit_effects", "unit_passenger", "unit_moved", "unit_attacked",
               "unit_kills", "unit_home", "city_population", "city_connected", "city_progress", "city_wall",
               "city_parks", "city_super_units"]
NAMES = {"tile_planes": TILE_PLANES, "scalar_fields": ["viewer", "turn", "stars"],
         "player_fields": ["seat", "tribe", "relation", "score"],
         "move_fields": ["kind", "source", "target", "option", "opponent", "price"], "kinds": KINDS}

HAVE_CLONE = ch.weights_path().exists()
HAVE_THEIR_ENGINE = HAVE_CLONE and importlib.util.find_spec("polytopia_engine_rs") is not None
HAVE_ENGINE_FAST = HAVE_CLONE and importlib.util.find_spec("engine_fast") is not None


def random_params(seed=0):
    rng = np.random.default_rng(seed)
    shapes = {"blocks.0.0": (3, 3, 64, 64), "blocks.0.1": (3, 3, 64, 64), "blocks.1.0": (3, 3, 64, 64),
              "blocks.1.1": (3, 3, 64, 64), "critic_hidden.b": (64,), "critic_hidden.w": (525, 64),
              "family.b": (17,), "family.w": (64, 17), "family_embedding": (17, 64), "global.b": (64,),
              "global.w": (525, 64), "norm.bias": (64,), "norm.scale": (64,), "parameter_embedding": (17, 196, 64),
              "query.b": (64,), "query.w": (128, 64), "source.b": (17,), "source.w": (64, 17),
              "stem": (3, 3, 138, 64), "value.b": (1,), "value.w": (64, 1)}
    return {k: (rng.standard_normal(s) * 0.1).astype(np.float32) for k, s in shapes.items()}


def blank_turn(size=11, viewer=1, moves=()):
    n = size * size
    tiles = np.full((len(TILE_PLANES), n), -1, dtype=np.int16)
    P = {name: i for i, name in enumerate(TILE_PLANES)}
    tiles[P["explored"]] = 1
    for name in ("terrain",):
        tiles[P[name]] = 3
    for name in ("resource", "improvement", "improvement_level", "owner", "capital_of", "road", "unit_kind",
                 "unit_owner"):
        tiles[P[name]] = 0
    players = np.full((4, 4), -1, dtype=np.int64)
    players[0] = [viewer, 4, 0, 0]
    return SimpleNamespace(size=size, tiles=tiles, scalars=np.array([viewer, 3, 5], np.int32), players=players,
                           tech=np.array([0, 1, -1], np.int16), moves=np.asarray(moves, np.int32).reshape(-1, 6),
                           names=NAMES), P


class RowMappingTest(unittest.TestCase):
    def triple(self, kind, s=-1, t=-1, o=-1):
        return ch.row_to_triple([KINDS[kind], s, t, o, -1, -1], KIND_NAMES)

    def test_every_family(self):
        self.assertEqual(self.triple("Move", 3, 4), (ch.MOVE, 3, 4))
        self.assertEqual(self.triple("Attack", 3, 15), (ch.ATTACK, 3, 15))
        self.assertEqual(self.triple("Train", -1, 60, 3), (ch.SUMMON, 60, 3))       # target = the city
        self.assertEqual(self.triple("Upgrade", 70, -1, 42), (ch.SUMMON, 70, 42))   # a Raft into a Scoutship
        self.assertEqual(self.triple("Build", -1, 9, 5), (ch.BUILD, 9, 5))          # farm
        self.assertEqual(self.triple("Build", -1, 9, 3), (ch.BUILD, 9, 3))          # road
        self.assertEqual(self.triple("Research", -1, -1, 6), (ch.RESEARCH, 0, 6))
        for improvement in (7, 9, 15):                                              # fishing, hunting, fruit
            self.assertEqual(self.triple("Build", -1, 9, improvement), (ch.HARVEST, 9, 0))
        self.assertEqual(self.triple("Build", -1, 9, 11), (ch.FOREST, 9, 0))        # burn
        self.assertEqual(self.triple("Build", -1, 9, 10), (ch.FOREST, 9, 1))        # clear
        self.assertEqual(self.triple("Build", -1, 9, 14), (ch.FOREST, 9, 2))        # grow
        self.assertEqual(self.triple("Build", -1, 9, 46), (ch.CAPTURE, 9, 0))       # starfish
        self.assertEqual(self.triple("CityReward", -1, 60, 3), (ch.REWARD, 60, 3))
        self.assertEqual(self.triple("Capture", 60), (ch.CAPTURE, 60, 0))
        self.assertEqual(self.triple("ExamineRuins", 61), (ch.CAPTURE, 61, 0))
        self.assertEqual(self.triple("Recover", 5), (ch.RECOVER, 5, 0))
        self.assertEqual(self.triple("Disembark", 5), (ch.RECOVER, 5, 1))
        self.assertEqual(self.triple("Promote", 5), (ch.PROMOTE, 5, 0))
        self.assertEqual(self.triple("Disband", 5), (ch.DISBAND, 5, 0))
        self.assertEqual(self.triple("HealOthers", 5), (ch.HEAL, 5, 0))
        self.assertEqual(self.triple("Destroy", -1, 8), (ch.DESTROY, 8, 0))
        self.assertEqual(self.triple("BreakPeace"), (ch.DIPLOMATIC, 0, 0))
        self.assertEqual(self.triple("PeaceRequestResponse", o=0), (ch.DIPLOMATIC, 0, 1))  # decline
        self.assertEqual(self.triple("PeaceRequestResponse", o=1), (ch.DIPLOMATIC, 0, 2))  # accept
        self.assertEqual(self.triple("EstablishEmbassy", -1, 40), (ch.DIPLOMATIC, 0, 3))
        self.assertEqual(self.triple("PeaceTreaty"), (ch.DIPLOMATIC, 0, 4))
        self.assertEqual(self.triple("EndTurn"), (ch.END, 0, 0))
        for kind in ("Resign", "EndMatch", "Boost"):  # never in the champion's training, or another tribe's
            self.assertIsNone(self.triple(kind))

    def test_catalog_masks_and_unmapped(self):
        moves = [[KINDS["Move"], 3, 4, -1, -1, -1], [KINDS["Move"], 3, 5, -1, -1, -1],
                 [KINDS["Research"], -1, -1, 6, -1, 5], [KINDS["EndTurn"], -1, -1, -1, -1, -1],
                 [KINDS["Resign"], -1, -1, -1, -1, -1]]
        turn, _ = blank_turn(moves=moves)
        cat = ch.catalog(turn)
        self.assertEqual(cat.entries, {(ch.MOVE, 3, 4): 0, (ch.MOVE, 3, 5): 1, (ch.RESEARCH, 0, 6): 2,
                                       (ch.END, 0, 0): 3})
        self.assertEqual(cat.unmapped, {"Resign": 1})
        self.assertEqual(list(np.flatnonzero(cat.family_mask())), [ch.MOVE, ch.RESEARCH, ch.END])
        self.assertEqual(list(np.flatnonzero(cat.source_mask(ch.MOVE, 121))), [3])
        self.assertEqual(list(np.flatnonzero(cat.target_mask(ch.MOVE, 3, 121))), [4, 5])
        self.assertEqual(len(cat.target_mask(ch.RESEARCH, 0, 121)), 128)


class EncoderTest(unittest.TestCase):
    def test_shapes_and_channels(self):
        turn, P = blank_turn()
        turn.tiles[P["unit_kind"], 13] = 2
        turn.tiles[P["unit_owner"], 13] = 1
        turn.tiles[P["unit_health"], 13] = 10
        turn.tiles[P["unit_home"], 13] = 12
        v = ch.build_view(turn, None, ch.Memory())
        self.assertEqual(v["own_unit_home"][13], 13)  # theirs: tile + 1
        board, glob = ch.encode(v, 11)
        self.assertEqual(board.shape, (11, 11, 138))
        self.assertEqual(glob.shape, (397,))
        self.assertAlmostEqual(float(board[1, 2, 16 + len(ch.STRUCTURES) + ch.UNITS.index(2)]), 1.0)  # warrior
        self.assertAlmostEqual(float(glob[0]), 0.03)  # turn / 100

    def test_city_levels_and_rewards(self):
        turn, P = blank_turn()
        t = 60
        for name, value in (("improvement", 1), ("improvement_level", 4), ("owner", 1), ("capital_of", 0),
                            ("city_wall", 1), ("city_parks", 0), ("city_super_units", 0), ("ruling_city", t),
                            ("city_population", 3), ("city_progress", 1), ("city_connected", 1)):
            turn.tiles[P[name], t] = value
        v = ch.build_view(turn, None, ch.Memory(), city_work=np.where(np.arange(121) == t, 5, -1))
        self.assertEqual(v["structure_level"][t], 3)  # their city structure_level is the level - 1
        self.assertEqual(v["own_city_level"][t], 4)
        r = v["own_city_rewards"][t]
        self.assertEqual(r.tolist(), [0, 1, 0, 1, 0, 0, 0, 0, 1])  # workshop (5 = 4 + 1), wall, population growth
        self.assertEqual(v["own_city_production"][t], 5)
        mem = ch.Memory()
        mem.played([KINDS["CityReward"], -1, t, 4, -1, 0], KIND_NAMES, 2)  # it chose the explorer itself
        self.assertEqual(ch.build_view(turn, None, mem)["own_city_rewards"][t][3:5].tolist(), [0, 1])

    def test_structure_levels(self):
        size = 11
        imp = np.zeros(121, np.int32)
        owner = np.ones(121, np.int32)
        imp[[0, 1, 11]] = (6, 5, 5)          # a windmill with two farms
        imp[50], imp[51] = 50, 6             # a market next to the second windmill (no farm: level 0 -> counts 1)
        imp[100] = 17                        # a temple built at turn 4
        imp[110] = 2                         # a ruin
        levels = ch.structure_levels(imp, np.zeros(121, np.int32), owner, np.ones(121, bool), 10, {100: 4}, size)
        self.assertEqual(levels[0], 2)
        self.assertEqual(levels[1], 1)
        self.assertEqual(levels[51], 0)
        self.assertEqual(levels[50], 1)
        self.assertEqual(levels[100], 4)
        self.assertEqual(levels[110], 0)

    def test_resource_under_improvement_and_hiding(self):
        turn, P = blank_turn()
        mem = ch.Memory()
        turn.tiles[P["resource"], 20] = 1     # game, seen before a lumber hut is built
        turn.tiles[P["resource"], 21] = 2     # crop, hidden without Organization
        ch.build_view(turn, None, mem)
        turn.tiles[P["resource"], 20] = 0
        turn.tiles[P["improvement"], 20] = 12
        turn.tiles[P["improvement"], 22] = 5  # a farm stands on a crop
        v = ch.build_view(turn, None, mem)
        self.assertEqual(v["resource"][20], 1)
        self.assertEqual(v["resource"][21], 0)
        self.assertEqual(v["resource"][22], 0)
        turn.tech = np.array([0, 1, 6], np.int16)
        v = ch.build_view(turn, None, mem)
        self.assertEqual((v["resource"][21], v["resource"][22]), (2, 2))

    def test_progression(self):
        turn, _ = blank_turn()
        row = np.full(73, -1, np.int32)
        row[3] = 23                            # Altar of Peace built
        row[11:14] = [2, 1, -1]                # task 2 (genius) completed -> monument2 earned
        row[-8:-4] = [0, 0, 1, 1]              # seat 2: has an embassy with us, we with it
        v = ch.build_view(turn, None, ch.Memory(), progression=row)
        self.assertEqual(sorted(np.flatnonzero(v["own_built"])), [23])
        self.assertEqual(sorted(np.flatnonzero(v["own_monuments"])), [23, 24])
        self.assertEqual(v["embassies_received"].tolist(), [0, 1])
        self.assertEqual(v["embassies_sent"].tolist(), [0, 1])


class NetworkTest(unittest.TestCase):
    def test_policy_picks_a_legal_entry(self):
        moves = [[KINDS["Move"], 3, 4, -1, -1, -1], [KINDS["Research"], -1, -1, 6, -1, 5],
                 [KINDS["EndTurn"], -1, -1, -1, -1, -1]]
        turn, _ = blank_turn(moves=moves)
        policy = ch.ChampionPolicy(params=random_params())
        board, glob = ch.encode(ch.build_view(turn, None, ch.Memory()), 11)
        cat = ch.catalog(turn)
        triple, logp, value = policy.act(board, glob, cat, 11)
        self.assertIn(triple, cat.entries)
        lps = policy.log_probs(board, glob, cat, 11)
        self.assertAlmostEqual(sum(np.exp(list(lps.values()))), 1.0, places=5)
        self.assertAlmostEqual(lps[triple], logp, places=5)
        self.assertEqual(triple, max(lps, key=lps.get) if len({f for f, _, _ in lps}) == 1 else triple)
        self.assertTrue(np.isfinite(value))

    def test_spec(self):
        self.assertEqual(ch.parse_spec("champion_polybots"), {"sample": False})
        self.assertEqual(ch.parse_spec("champion_polybots:sample"), {"sample": True})
        with self.assertRaises(ValueError):
            ch.parse_spec("champion_polybots:search")
        from pol_env.Tribes.py import polybots_env as pe

        self.assertTrue(pe.is_frozen_bot("champion_polybots") and pe.is_frozen_bot("kevinz:champion"))
        self.assertFalse(pe.is_frozen_bot("rush"))
        pe.PolybotsConfig(opponent="champion_polybots").validate()
        given = {"POLYVISION_COMBAT_LEAGUE_SCRIPTED": "champion_polybots"}
        self.assertNotIn("POLYVISION_COMBAT_LEAGUE_SCRIPTED", pe.league_environ(given))

    def test_scripted_mix(self):
        from pol_env.Tribes.py import polybots_env as pe

        self.assertEqual(pe.parse_scripted_mix("champion_polybots:sample"), [])  # one spec: drawn as before
        self.assertEqual(pe.parse_scripted_mix(None), [])
        mix = pe.parse_scripted_mix("champion_polybots:sample, champion_polybots", "3,1")
        self.assertEqual([s for s, _ in mix], ["champion_polybots:sample", "champion_polybots"])
        self.assertAlmostEqual(mix[0][1], 0.75)
        self.assertAlmostEqual(mix[1][1], 1.0)
        self.assertAlmostEqual(pe.parse_scripted_mix("champion_polybots,champion_polybots:sample")[0][1], 0.5)
        with self.assertRaises(ValueError):
            pe.parse_scripted_mix("champion_polybots,kevinz:champion")
        with self.assertRaises(ValueError):
            pe.parse_scripted_mix("champion_polybots,champion_polybots:sample", "1")
        mixed = {"POLYVISION_COMBAT_LEAGUE_SCRIPTED": "champion_polybots:sample,champion_polybots"}
        self.assertNotIn("POLYVISION_COMBAT_LEAGUE_SCRIPTED", pe.league_environ(mixed))


@unittest.skipUnless(HAVE_CLONE, "their clone (KEVINZ_BOT_SRC) with the champion's weights")
class TheirCloneTest(unittest.TestCase):
    def test_ids_match_their_rule_table(self):
        root = ch.weights_path().parents[2] / "src/polytopia_bot/gpu/rules.json"
        rules = json.loads(root.read_text())
        self.assertEqual(ch.STRUCTURES, tuple(sorted({r["id"] for r in rules["structures"]})))
        self.assertEqual(ch.UNITS, tuple(sorted({r["id"] for r in rules["units"]})))

    def test_weights_load_and_checksum(self):
        params = ch.load_params()
        self.assertEqual(sum(v.size for v in params.values()), 519_267)


@unittest.skipUnless(HAVE_THEIR_ENGINE, "their engine (polytopia_engine_rs) and clone")
class AgainstTheirEngineTest(unittest.TestCase):
    def test_short_validation(self):
        import contextlib
        import io
        import tempfile

        from tools.kevinz_bot import validate_champion as vc

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "v.json"
            with contextlib.redirect_stdout(io.StringIO()):
                vc.main(["--games", "1", "--max-decisions", "300", "--seed", "11", "--out", str(out)])
            report = json.loads(out.read_text())
        self.assertEqual(report["catalog"]["positions_different"], 0)
        self.assertGreaterEqual(report["decisions"]["share_same"], 0.95)
        exact = ("terrain", "unit_type", "unit_owner", "unit_health", "owner", "structure", "tech", "stars", "turn",
                 "own_unit_moved", "own_unit_attacked", "own_unit_home", "known_players", "peace", "explored")
        for name in exact:
            self.assertEqual(report["fields"][name]["different"], 0, name)


@unittest.skipUnless(HAVE_ENGINE_FAST, "engine_fast and their clone")
class OnPolybotsEngineTest(unittest.TestCase):
    def test_champion_plays_a_game_against_oumaji_rush(self):
        import engine_fast as ef

        from pol_env.Tribes.py import polybots_env as pe

        game = pe.EngineGame(pe.make_batch(ef, 11), ef)
        seat = pe.make_kevinz_seat("champion_polybots", ef, 11)
        game.reset(3, [pe.TRIBE_BARDUR, pe.TRIBE_OUMAJI], 1, pe.MODE_MIGHT, 3000)
        seat.reset(3)
        rng = np.random.default_rng(0)
        while game.playing() and max(game.turns_ended.values()) < 20:
            turn = game.turn()
            index = seat.move_game(game) if game.mover() == 1 else pe.rush_move(turn, rng)
            game.play(index)
        self.assertGreater(seat.counts["policy"], 20)
        self.assertEqual(game.status, pe.STATUS_ENDED)
        self.assertEqual(game.winner(), 1)  # the champion beats the rush bot


if __name__ == "__main__":
    unittest.main()
