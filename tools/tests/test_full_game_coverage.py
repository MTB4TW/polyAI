"""Coverage of the full game's action translation (POLYVISION_FULL_GAME=1, CHANGELOG 185) beyond
tools/tests/test_full_game.py, and engine checks of the temple / monument naming. Diagnostic, dev seeds only.

Pure tests (no engine, no JVM):
- every branch of tools/arena_bot.full_game_move on hand-made moves: which family, which tile (source first, the target
  as a fallback), which raw id, and _NO_FAMILY / None where the move is not the full game's to carry;
- each resulting action through the wrapper's own canonicaliser (TribesGymWrapper._canonicalize_action_to_global_id
  on a full-game catalog, no JVM needed), the any-size decode and encode, and the integer columns'
  (any_size.full_game_tiles) tile, at sizes 11 / 14 / 16 / 30.

Engine tests (engine_fast; skipped otherwise):
- DISEMBARK and FREEZE_AREA on real positions: special-tribe games on water maps (dev seeds 61-100) steered towards
  boats and research until the engine offers the move; every such move is translated onto the moving unit's tile,
  canonicalises to that tile's id of its family, decodes back to it, and the engine's own result of playing it acts on
  that tile (Disembark turns the boat on that tile into its passenger; FreezeArea freezes tiles next to it);
- BOOST: the engine never offered it in about 200k steered decisions over all 16 tribes (every tech researched and
  every trainable unit trained; see docs/tribes-maps/changelog/fullgame.md). Its translation is checked on a real
  position with an engine-shaped Boost row appended (the move format the engine uses for every unit-tile ability:
  source = the unit's tile, target / option -1), and on any real position where the engine does offer it;
- the whole legal set of every visited position canonicalises to distinct ids with the same canonicaliser
  (collisions would silently drop moves);
- temple naming by the terrain the engine offers each Build on (17 field, 18 forest, 19 water, 20 mountain), and the
  monument naming 23-26 by the state at each monument's first offer (24 right after the last tech, 25 when the fifth
  city is connected, 26 with at least 100 stars, 23 with Meditation researched). No rule data is read: these are
  engine observations only.
"""

import collections
import os
import unittest
from types import SimpleNamespace

import numpy as np

EXTRA = ("BUILD_ROAD", "DISBAND", "BURN_FOREST", "DESTROY", "MAKE_VETERAN", "HEAL_OTHERS", "CONVERT")
SPECIAL = (3, 5, 16, 17)
WATER_MAPS = (2, 4, 5)  # lakes, archipelago, water world
UNIT_TILE_KINDS = ("Disembark", "FreezeArea", "BreakIce", "Explode", "Boost", "Decompose", "Swarm")


def _have_engine():
    try:
        import engine_fast  # noqa: F401
    except ImportError:
        return False
    return True


_CATALOGS = {}


def _catalog(size):
    if size not in _CATALOGS:
        from py_rl.cleanrl.cleanrl.action_types import build_global_action_catalog
        _CATALOGS[size] = build_global_action_catalog(size, size, True, "polytopia_2_15", EXTRA, full_game=True)
    return _CATALOGS[size]


def _canonicaliser(size):
    """The wrapper's own canonicaliser on a full-game catalog of `size`, without starting a JVM (it reads only the
    catalog)."""
    from pol_env.Tribes.py.register_env import TribesGymWrapper
    w = TribesGymWrapper.__new__(TribesGymWrapper)
    w._catalog = _catalog(size)
    return w


def _spec(size):
    from pol_env.Tribes.py import any_size as AS
    return AS.size_spec(_catalog(size))


class _FakePlanes:
    """What full_game_move reads of arena_bot.Planes: xy() (engine tile y * size + x) and ruling_city[x, y]."""

    def __init__(self, size, ruling=None):
        self.size = size
        self._ruling = np.full((size, size), -1, dtype=np.int64)
        for (x, y), r in (ruling or {}).items():
            self._ruling[x, y] = r

    def __getitem__(self, name):
        assert name == "ruling_city", name
        return self._ruling

    def xy(self, tile):
        return int(tile) % self.size, int(tile) // self.size


def _round_trip(test, action, size, family, tile_xy=None, variant=None, seat=None):
    """`action` canonicalises (the wrapper's canonicaliser) to the id of `family` at `tile_xy` / `variant` / `seat`,
    whose decode is that row and tile, whose encode is the id again, and whose integer columns carry the tile."""
    from pol_env.Tribes.py import any_size as AS
    from pol_env.Tribes.py import environment_contract as C
    w, spec, cat = _canonicaliser(size), _spec(size), _catalog(size)
    gid, why = w._canonicalize_action_to_global_id(action, {})
    test.assertIsNotNone(gid, (action, why))
    kind, ids = C.FULL_GAME_FAMILIES[family]
    tile = None if tile_xy is None else tile_xy[0] * size + tile_xy[1]   # catalog tiles are x * H + y
    test.assertEqual(gid, cat.id_full_game(family, variant=variant, tile=tile, target_tribe=seat))
    t, a, b = spec.decode(gid)
    if kind == "tribe":
        want = f"{family}/T{seat}"
    elif ids is None:
        want = family
    else:
        want = f"{family}/{C.full_game_variant_label(family, variant)}"
    test.assertEqual(spec.type_names[t], want)
    test.assertEqual(bool(spec.full_game_tile[t]), kind == "tile")
    test.assertEqual(spec.encode(t, a, b), gid)
    if kind == "tile":
        test.assertEqual(a, tile)
        ints = np.full((1, 3), -1.0, dtype=np.float32)
        AS.full_game_tiles(spec, [gid], [True], ints)
        test.assertEqual(ints[0].tolist(), [-1.0, float(tile), float(tile)])
    return gid


# --- pure: every branch of full_game_move ----------------------------------------------------------------------------

class FullGameMoveBranchTest(unittest.TestCase):
    """tools/arena_bot.full_game_move on hand-made engine moves (kind, source, target, option, opponent, price)."""

    def fg(self, kind, src=-1, dst=-1, option=-1, opponent=-1, price=-1, size=11, me=1, n_seats=2, ruling=None):
        from tools import arena_bot as ab
        return ab.full_game_move(kind, src, dst, option, opponent, price, _FakePlanes(size, ruling), me, n_seats, size)

    def test_unit_tile_families_use_the_source_tile_then_the_target(self):
        from pol_env.Tribes.py import environment_contract as C
        from tools import arena_bot as ab
        self.assertEqual(set(C.FULL_GAME_KIND_FAMILIES), set(UNIT_TILE_KINDS))
        for size in (11, 14, 16, 30):
            for kind, family in C.FULL_GAME_KIND_FAMILIES.items():
                src, dst = 3 * size + 7, 5 * size + 2       # engine tiles: (7, 3) and (2, 5)
                a = self.fg(kind, src=src, size=size)
                self.assertEqual((a["type"], a["target_x"], a["target_y"], a["src_x"], a["src_y"]),
                                 (family, 7, 3, 7, 3))
                self.assertNotIn("game_id", a)
                self.assertEqual(a["star_cost"], 0)          # the engine's price -1 is no cost
                _round_trip(self, a, size, family, (7, 3))
                b = self.fg(kind, src=src, dst=dst, size=size)  # a source always wins over a target
                self.assertEqual((b["target_x"], b["target_y"]), (7, 3))
                c = self.fg(kind, dst=dst, size=size)          # no source: the target
                self.assertEqual((c["target_x"], c["target_y"]), (2, 5))
                _round_trip(self, c, size, family, (2, 5))
                self.assertIs(self.fg(kind, size=size), ab._NO_FAMILY)   # no tile at all: noted, left out
            corner = self.fg("Boost", src=size * size - 1, size=size)
            self.assertEqual((corner["target_x"], corner["target_y"]), (size - 1, size - 1))
            _round_trip(self, corner, size, "BOOST", (size - 1, size - 1))
            origin = self.fg("Disembark", src=0, size=size)
            _round_trip(self, origin, size, "DISEMBARK", (0, 0))

    def test_upgrade_and_clear_tile_effect_variants(self):
        from pol_env.Tribes.py import environment_contract as C
        from tools import arena_bot as ab
        for opt in C.UPGRADE_IDS:
            a = self.fg("Upgrade", src=13, option=opt, price=5)
            self.assertEqual((a["type"], a["game_id"], a["star_cost"], a["target_x"], a["target_y"]),
                             ("UPGRADE", opt, 5, 2, 1))
            _round_trip(self, a, 11, "UPGRADE", (2, 1), variant=opt)
        for opt in (38, 47, 0, -1, 64):
            self.assertIs(self.fg("Upgrade", src=13, option=opt), ab._NO_FAMILY)
        self.assertIs(self.fg("Upgrade", option=41), ab._NO_FAMILY)
        self.assertEqual(self.fg("Upgrade", dst=13, option=41)["target_x"], 2)  # no source: the target
        for opt in C.TILE_EFFECT_OPTIONS:
            a = self.fg("ClearTileEffect", src=40, option=opt)
            self.assertEqual((a["type"], a["game_id"], a["target_x"], a["target_y"]), ("CLEAR_TILE_EFFECT", opt, 7, 3))
            _round_trip(self, a, 11, "CLEAR_TILE_EFFECT", (7, 3), variant=opt)
        for opt in (-1, max(C.TILE_EFFECT_OPTIONS) + 1):
            self.assertIs(self.fg("ClearTileEffect", src=40, option=opt), ab._NO_FAMILY)

    def test_train_research_and_build_by_raw_id(self):
        from pol_env.Tribes.py import environment_contract as C
        from tools import arena_bot as ab
        for opt in C.FULL_GAME_TRAINABLE_UNIT_IDS:
            self.assertIsNone(self.fg("Train", dst=30, option=opt))      # TRAIN/<name>: the ordinary branch
        for opt in (1, 12, 20, 37, 43, 63):                               # scout, giant, special, dagger, naval
            a = self.fg("Train", dst=30, option=opt, price=3)
            self.assertEqual((a["type"], a["game_id"], a["star_cost"], a["target_x"], a["target_y"]),
                             ("GAME_TRAIN", opt, 3, 8, 2))
            _round_trip(self, a, 11, "GAME_TRAIN", (8, 2), variant=opt)
        self.assertEqual(self.fg("Train", src=31, option=20)["target_x"], 9)  # no target: the source (the city)
        self.assertEqual(self.fg("Train", src=31, dst=30, option=20)["target_x"], 8)  # the target first for Train
        for opt in (64, 0, -1):
            self.assertIs(self.fg("Train", dst=30, option=opt), ab._NO_FAMILY)
        self.assertIs(self.fg("Train", option=20), ab._NO_FAMILY)
        for opt in list(ab.TECH_TO_OURS) + [ab.TECH_BASIC, -1]:
            self.assertIsNone(self.fg("Research", option=opt))            # RESEARCH_TECH, or nothing (basic)
        for opt in (11, 25, 26, 44, 63):
            a = self.fg("Research", option=opt, price=7)
            self.assertEqual((a["type"], a["game_id"], a["star_cost"]), ("GAME_RESEARCH", opt, 7))
            _round_trip(self, a, 11, "GAME_RESEARCH", variant=opt)
        self.assertIs(self.fg("Research", option=64), ab._NO_FAMILY)
        for opt in C.FULL_GAME_MAPPED_BUILD_IDS:
            if opt not in (C.FULL_GAME_CLEAR_FOREST_BUILD, C.FULL_GAME_GROW_FOREST_BUILD):
                self.assertIsNone(self.fg("Build", dst=30, option=opt))   # the ordinary Build branches
        for opt in (4, 16, 30, 47, 48, 63):
            a = self.fg("Build", dst=30, option=opt, price=2)
            self.assertEqual((a["type"], a["game_id"], a["target_x"], a["target_y"]), ("GAME_BUILD", opt, 8, 2))
            _round_trip(self, a, 11, "GAME_BUILD", (8, 2), variant=opt)
        for opt in (1, 2, 64):                                            # city, ruin, out of range
            self.assertIs(self.fg("Build", dst=30, option=opt), ab._NO_FAMILY)
        self.assertIsNone(self.fg("Build", option=48))                    # no target: not the full game's
        self.assertIsNone(self.fg("Build", src=30, option=48))

    def test_clear_and_grow_forest_with_and_without_a_ruling_city(self):
        from tools import arena_bot as ab
        size = 11
        w = _canonicaliser(size)
        for opt, our in ((10, "CLEAR_FOREST"), (14, "GROW_FOREST")):
            ruled = self.fg("Build", dst=3 * size + 4, option=opt, price=-1, ruling={(4, 3): 5 * size + 5})
            self.assertEqual((ruled["type"], ruled["target_x"], ruled["target_y"], ruled["city_x"], ruled["city_y"],
                              ruled["city_id"], ruled["star_cost"]),
                             (our, 4, 3, 5, 5, ab.city_id_at(5, 5, size), 0))
            bare = self.fg("Build", dst=3 * size + 4, option=opt)
            self.assertEqual((bare["type"], bare["target_x"], bare["target_y"]), (our, 4, 3))
            self.assertNotIn("city_id", bare)
            ids = {w._canonicalize_action_to_global_id(a, {})[0] for a in (ruled, bare)}
            want = getattr(_catalog(size), "id_clear_forest" if opt == 10 else "id_grow_forest")(4 * size + 3)
            self.assertEqual(ids, {want})  # the city fields do not change the id

    def test_per_seat_actions(self):
        from tools import arena_bot as ab
        cases = [  # (me, opponent, seats) -> seat offset (None: _NO_FAMILY)
            (1, 2, 2, 1), (2, 1, 2, 1), (1, 3, 3, 2), (2, 1, 3, 2), (3, 1, 3, 1), (1, 4, 4, 3), (4, 1, 4, 1),
            (2, 1, 4, 3), (1, 1, 2, None), (1, -1, 2, None), (1, 0, 2, None)]
        for me, opp, seats, k in cases:
            for kind, option, fam in (("BreakPeace", -1, "BREAK_PEACE"), ("PeaceTreaty", -1, "OFFER_PEACE"),
                                      ("PeaceRequestResponse", 1, "ACCEPT_PEACE"),
                                      ("PeaceRequestResponse", 0, "DECLINE_PEACE"),
                                      ("PeaceRequestResponse", 2, "DECLINE_PEACE"),
                                      ("EstablishEmbassy", -1, "BUILD_EMBASSY")):
                a = self.fg(kind, option=option, opponent=opp, me=me, n_seats=seats, price=-3)
                if k is None:
                    self.assertIs(a, ab._NO_FAMILY, (kind, me, opp, seats))
                    continue
                self.assertEqual((a["type"], a["target_tribe_id"], a["tribe_id"]), (fam, k, 0), (kind, me, opp))
                if fam == "BUILD_EMBASSY":
                    self.assertEqual(a["star_cost"], 0)
                gid, why = _canonicaliser(11)._canonicalize_action_to_global_id(a, {})
                self.assertIsNotNone(gid, why)
                if fam == "DECLINE_PEACE":
                    _round_trip(self, a, 11, "DECLINE_PEACE", seat=k)
                else:
                    t, _, _ = _spec(11).decode(gid)
                    self.assertEqual(_spec(11).type_names[t], f"{fam}/T{k}")

    def test_other_kinds_are_not_the_full_game(self):
        for kind in ("Move", "Attack", "EndTurn", "Capture", "Recover", "Promote", "ExamineRuins", "CityReward",
                     "Destroy", "Disband", "HealOthers", "Resign", "EndMatch", "kind_99"):
            self.assertIsNone(self.fg(kind, src=12, dst=13, option=1, opponent=2), kind)


# --- engine ----------------------------------------------------------------------------------------------------------

def _game(size, seed, tribes, map_preset, action_limit=6000):
    import engine_fast as ef

    from pol_env.Tribes.py import polybots_env as pe
    g = pe.EngineGame(pe.make_batch(ef, size), ef)
    g.reset(seed, tribes, map_preset=map_preset, action_limit=action_limit)
    return g, ef


def _kinds(ef):
    return {int(v): k for k, v in dict(ef.KINDS).items()}


def _frozen(t):
    """A copy of turn `t` that later engine steps cannot change."""
    return SimpleNamespace(**{**vars(t), "tiles": np.array(t.tiles, copy=True), "moves": np.array(t.moves, copy=True),
                              "previews": np.array(t.previews, copy=True), "scalars": np.array(t.scalars, copy=True),
                              "players": np.array(t.players, copy=True), "tech": np.array(t.tech, copy=True)})


def _steer(seeds, want, rng, max_steps=4000, on_found=None, on_turn=None, size=11):
    """Special-tribe games on water maps where seat 1 favours research, training, upgrades and building (and the
    wanted kinds) and the other seat only ends its turns, so seat 1 reaches boats and special abilities. Calls
    on_found(g, frozen turn, move index, kind) where a wanted kind is legal for seat 1, then plays that move; and
    on_turn(frozen turn) for every seat-1 decision. Returns once on_found has returned True."""
    for seed in seeds:
        tribes = [SPECIAL[seed % 4], 7]
        g, ef = _game(size, seed, tribes, WATER_MAPS[seed % 3])
        kinds = _kinds(ef)
        for _ in range(max_steps):
            if not g.playing():
                break
            t = g.turn()
            cols = {n: i for i, n in enumerate(t.names["move_fields"])}
            names = [kinds.get(int(m[cols["kind"]])) for m in t.moves]
            ok = [i for i, n in enumerate(names) if n not in ("Resign", "EndMatch")]
            if not ok:
                break
            if int(t.scalars[0]) != 1:
                g.play(names.index("EndTurn") if "EndTurn" in names else int(rng.choice(ok)))
                continue
            ft = None
            if on_turn is not None:
                ft = _frozen(t)
                on_turn(ft)
            hit = [i for i in ok if names[i] in want]
            if hit and on_found is not None:
                i = int(rng.choice(hit))
                done = on_found(g, ft if ft is not None else _frozen(t), i, names[i])
                if done:
                    return
                continue  # on_found played the move
            pref = [i for i in ok if names[i] in ("Research", "Train", "Upgrade", "Build")]
            moves = [i for i in ok if names[i] == "Move"]
            r = rng.random()
            g.play(int(rng.choice(pref)) if pref and r < .5 else int(rng.choice(moves)) if moves and r < .9
                   else int(rng.choice(ok)))


@unittest.skipUnless(_have_engine(), "needs engine_fast")
class RealPositionCoverageTest(unittest.TestCase):
    """DISEMBARK, FREEZE_AREA (and BOOST wherever the engine offers it) on real positions, dev seeds 61-100."""

    def check_position(self, t, kind_name):
        """Every legal move of `kind_name` in turn `t`: translated onto its unit's tile, round trip through the
        canonicaliser, decode and integer columns. Returns {engine move index: action}."""
        from pol_env.Tribes.py import environment_contract as C
        from tools import arena_bot as ab
        size = int(t.size)
        tr = ab.translate(t, 0, full_game=True)
        self.assertLessEqual(set(tr.unmapped), set(ab.NEVER), tr.unmapped)
        by_index = dict(zip(tr.arena_index, tr.legal))
        cols = {n: i for i, n in enumerate(t.names["move_fields"])}
        kind_id = int(t.names["kinds"][kind_name])
        family = C.FULL_GAME_KIND_FAMILIES[kind_name]
        p = ab.planes(t)
        me = int(t.scalars[0])
        out = {}
        for i, m in enumerate(t.moves):
            if int(m[cols["kind"]]) != kind_id:
                continue
            src = int(m[cols["source"]])
            self.assertGreaterEqual(src, 0)  # the engine names the unit's tile as the source
            x, y = p.xy(src)
            self.assertEqual(int(p["unit_owner"][x, y]), me)  # our unit stands there
            a = by_index[i]
            self.assertEqual((a["type"], a["target_x"], a["target_y"]), (family, x, y))
            _round_trip(self, a, size, family, (x, y))
            out[i] = a
        return out

    def test_disembark_and_freeze_area_on_real_positions(self):
        """Steered until each kind has been offered in 3 positions; plays the move each time and checks the engine
        acted on the translated tile."""
        rng = np.random.default_rng(61)
        found = collections.Counter()
        effects = collections.Counter()

        def on_found(g, t, i, kind):
            from tools import arena_bot as ab
            acts = self.check_position(t, kind)
            self.assertIn(i, acts)
            found[kind] += 1
            P = {n: k for k, n in enumerate(t.names["tile_planes"])}
            src = int(t.moves[i][list(t.names["move_fields"]).index("source")])
            before = np.array(t.tiles, copy=True)
            g.play(i)
            if not g.playing() or int(g.turn().scalars[0]) != int(t.scalars[0]):
                return found["Disembark"] >= 3 and found["FreezeArea"] >= 3
            after = np.asarray(g.turn().tiles)
            size = int(t.size)
            a = acts[i]
            self.assertEqual(ab.planes(t).xy(src), (a["target_x"], a["target_y"]))
            if kind == "Disembark":
                # the boat on that tile becomes the unit it carried, on the same tile
                passenger = int(before[P["unit_passenger"]][src])
                self.assertGreater(passenger, 0)
                self.assertEqual(int(after[P["unit_kind"]][src]), passenger)
                self.assertEqual(int(after[P["unit_passenger"]][src]), 0)
                effects[kind] += 1
            elif kind == "FreezeArea":
                changed = np.flatnonzero(before[P["terrain"]] != after[P["terrain"]])
                sx, sy = src % size, src // size
                for k in changed:   # only tiles next to the unit freeze, into ice (6)
                    self.assertLessEqual(max(abs(int(k) % size - sx), abs(int(k) // size - sy)), 1)
                    self.assertEqual(int(after[P["terrain"]][k]), 6)
                effects[kind] += int(len(changed) > 0)
            return found["Disembark"] >= 3 and found["FreezeArea"] >= 3

        _steer(range(61, 101), ("Disembark", "FreezeArea", "Boost"), rng, on_found=on_found)
        self.assertGreaterEqual(found["Disembark"], 3, found)
        self.assertGreaterEqual(found["FreezeArea"], 3, found)
        self.assertGreater(effects["Disembark"], 0, effects)
        self.assertGreater(effects["FreezeArea"], 0, effects)

    def test_boost_row_on_a_real_position(self):
        """The engine never offered Boost (see the module docstring): an engine-shaped Boost row (source = one of
        our units' tile, target / option / opponent / price -1) appended to a real position translates onto that
        tile and round-trips. Nothing else in the position changes."""
        from tools import arena_bot as ab
        g, ef = _game(14, 63, [17, 7], 2)
        rng = np.random.default_rng(63)
        kinds = _kinds(ef)
        for _ in range(60):  # a few turns in, so there are units
            t = g.turn()
            cols = {n: i for i, n in enumerate(t.names["move_fields"])}
            names = [kinds.get(int(m[cols["kind"]])) for m in t.moves]
            g.play(int(rng.choice([i for i, n in enumerate(names) if n not in ab.NEVER])))
        while int(g.turn().scalars[0]) != 1:
            t = g.turn()
            names = [kinds.get(int(m[0])) for m in t.moves]
            g.play(names.index("EndTurn"))
        t = _frozen(g.turn())
        size, me = int(t.size), int(t.scalars[0])
        P = {n: k for k, n in enumerate(t.names["tile_planes"])}
        ours = [k for k in range(size * size)
                if int(t.tiles[P["unit_owner"]][k]) == me and int(t.tiles[P["unit_kind"]][k]) > 0]
        self.assertTrue(ours)
        mf = list(t.names["move_fields"])
        rows = [list(m) for m in np.asarray(t.moves)]
        boost_rows = {}
        for src in ours:
            row = [-1] * len(mf)
            row[mf.index("kind")], row[mf.index("source")] = int(t.names["kinds"]["Boost"]), src
            boost_rows[len(rows)] = src
            rows.append(row)
        base = ab.translate(t, 0, full_game=True)
        t2 = SimpleNamespace(**{**vars(t), "moves": np.asarray(rows, dtype=np.asarray(t.moves).dtype),
                                "previews": np.zeros((len(rows), 4), dtype=np.int16)})
        tr = ab.translate(t2, 0, full_game=True)
        self.assertEqual(tr.legal[:len(base.legal)], base.legal)          # the real moves translate as before
        self.assertEqual(tr.arena_index[:len(base.legal)], base.arena_index)
        by_index = dict(zip(tr.arena_index, tr.legal))
        p = ab.planes(t2)
        for i, src in boost_rows.items():
            x, y = p.xy(src)
            a = by_index[i]
            self.assertEqual((a["type"], a["target_x"], a["target_y"]), ("BOOST", x, y))
            _round_trip(self, a, size, "BOOST", (x, y))
        self.assertEqual(len(self.check_position(t2, "Boost")), len(boost_rows))

    def test_moves_without_an_opponent_column(self):
        """A turn whose move rows have no "opponent" column (the field the per-seat moves read) translates under the
        full game as with one, except the per-seat moves, which have no seat and are left out (noted)."""
        from tools import arena_bot as ab
        g, ef = _game(11, 64, [3, 7, 16], 4)
        rng = np.random.default_rng(64)
        kinds = _kinds(ef)
        checked = with_seat_moves = 0
        for _ in range(400):
            if not g.playing():
                break
            t = _frozen(g.turn())
            mf = list(t.names["move_fields"])
            j = mf.index("opponent")
            names = dict(t.names, move_fields=mf[:j] + mf[j + 1:])
            t2 = SimpleNamespace(**{**vars(t), "names": names, "moves": np.delete(np.asarray(t.moves), j, axis=1)})
            t2.__dict__.pop("_planes", None)
            full, bare = ab.translate(t, 0, full_game=True), ab.translate(t2, 0, full_game=True)
            seat_kinds = ("BreakPeace", "PeaceTreaty", "PeaceRequestResponse", "EstablishEmbassy")
            def strip(a):
                return {k: v for k, v in a.items() if k != "idx"}   # idx: the position in the legal list
            keep = [(i, strip(a)) for i, a in zip(full.arena_index, full.legal)
                    if kinds.get(int(t.moves[i][0])) not in seat_kinds]
            self.assertEqual([(i, strip(a)) for i, a in zip(bare.arena_index, bare.legal)], keep)
            n_seat = sum(1 for m in t.moves if kinds.get(int(m[0])) in seat_kinds)
            self.assertEqual(sum(bare.unmapped.get(k, 0) for k in seat_kinds), n_seat)
            checked += 1
            with_seat_moves += n_seat > 0
            if checked % 25 == 1:  # without the full game the column is never read: the same translation
                off, off2 = ab.translate(t, 0, full_game=False), ab.translate(t2, 0, full_game=False)
                self.assertEqual((off2.legal, off2.arena_index, off2.unmapped),
                                 (off.legal, off.arena_index, off.unmapped))
            ok = [i for i, m in enumerate(t.moves) if kinds.get(int(m[0])) not in ab.NEVER]
            if not ok:
                break
            g.play(int(rng.choice(ok)))
        self.assertGreater(checked, 100)
        self.assertGreater(with_seat_moves, 0)

    def test_whole_legal_sets_canonicalise_to_distinct_ids(self):
        """Every visited seat-1 position (steered special-tribe water games, dev seeds 81-84): every translated
        action canonicalises, no two to one id, every tile family's id decodes to the action's tile, and that tile is
        the engine's: the source (where our unit stands) for the unit abilities, upgrades and flood / algae clearing,
        the target for Decompose, one of our cities for GAME_TRAIN."""
        from pol_env.Tribes.py import environment_contract as C
        from tools import arena_bot as ab
        rng = np.random.default_rng(81)
        seen = collections.Counter()

        def on_turn(t):
            size = int(t.size)
            w, spec = _canonicaliser(size), _spec(size)
            tr = ab.translate(t, 0, full_game=True)
            self.assertLessEqual(set(tr.unmapped), set(ab.NEVER), tr.unmapped)
            p = ab.planes(t)
            me = int(t.scalars[0])
            src_col, dst_col = (list(t.names["move_fields"]).index(c) for c in ("source", "target"))
            # the engine's action table (engine_fast.TABLE_SCHEMA) has Decompose in its per-tile block (target tile)
            # and the other abilities, the clearing of flood / algae and the upgrades in its per-unit block (source)
            unit_families = (set(C.FULL_GAME_KIND_FAMILIES.values()) - {"DECOMPOSE"}) | {"UPGRADE", "CLEAR_TILE_EFFECT"}
            gids = {}
            for a, mi in zip(tr.legal, tr.arena_index):
                gid, why = w._canonicalize_action_to_global_id(a, tr.obs)
                self.assertIsNotNone(gid, (a, why))
                self.assertNotIn(gid, gids, (a, gids.get(gid)))
                gids[gid] = a
                fam = a["type"]
                if fam not in C.FULL_GAME_FAMILIES:
                    continue
                seen[fam] += 1
                if C.FULL_GAME_FAMILIES[fam][0] != "tile":
                    continue
                _, x, _ = spec.decode(gid)
                tx, ty = a["target_x"], a["target_y"]
                self.assertEqual(x, tx * size + ty)
                if fam in unit_families:   # a unit ability: the tile of the engine's source, where our unit stands
                    self.assertEqual(p.xy(int(t.moves[mi][src_col])), (tx, ty), a)
                    self.assertEqual(int(p["unit_owner"][tx, ty]), me, a)
                elif fam == "DECOMPOSE":
                    self.assertEqual(int(t.moves[mi][src_col]), -1, a)
                    self.assertEqual(p.xy(int(t.moves[mi][dst_col])), (tx, ty), a)
                elif fam == "GAME_TRAIN":  # one of our cities
                    self.assertEqual(int(p["improvement"][tx, ty]), ab.IMPROVEMENT_CITY, a)
                    self.assertEqual(int(p["owner"][tx, ty]), me, a)

        for seed in range(81, 85):
            _steer([seed], (), rng, max_steps=600, on_turn=on_turn)
        for fam in ("GAME_TRAIN", "GAME_BUILD", "GAME_RESEARCH", "UPGRADE", "CLEAR_TILE_EFFECT", "BREAK_ICE", "SWARM",
                    "DECOMPOSE"):
            self.assertGreater(seen[fam], 0, (fam, seen))


# --- engine checks of the temple / monument naming -----------------------------------------------------------------

def _builder_games(seeds, max_steps, on_turn, rng):
    """Base-tribe games (dry, lakes and archipelago maps) where seat 1 never attacks, researches eagerly, builds,
    trains and captures villages, and seat 2 only ends its turns: every tech, temple and economic monument comes up.
    Calls on_turn(turn, names, stats) for every seat-1 decision."""
    for seed in seeds:
        tribe = (2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)[seed % 12]
        g, ef = _game(11, seed, [tribe, 4], (2, 1, 4)[seed % 3], action_limit=max_steps + 10)
        kinds = _kinds(ef)
        prev = None
        for _ in range(max_steps):
            if not g.playing():
                break
            t = g.turn()
            cols = {n: i for i, n in enumerate(t.names["move_fields"])}
            names = [kinds.get(int(m[cols["kind"]])) for m in t.moves]
            ok = [i for i, n in enumerate(names)
                  if n not in ("Resign", "EndMatch", "Attack", "Disband", "Destroy", "BreakPeace")]
            if int(t.scalars[0]) != 1 or not ok:
                rest = [i for i, n in enumerate(names) if n not in ("Resign", "EndMatch")]
                if not rest:
                    break
                g.play(names.index("EndTurn") if "EndTurn" in names else int(rng.choice(rest)))
                continue
            P = {n: k for k, n in enumerate(t.names["tile_planes"])}
            n = t.size * t.size
            own = [k for k in range(n) if int(t.tiles[P["improvement"]][k]) == 1
                   and int(t.tiles[P["owner"]][k]) == 1 and int(t.tiles[P["ruling_city"]][k]) == k]
            stats = {"stars": int(t.scalars[2]), "research_left": names.count("Research"),
                     "techs": {int(x) for x in t.tech if x >= 0}, "cities": len(own),
                     "connected": sum(int(t.tiles[P["city_connected"]][k]) > 0 for k in own)}
            on_turn(t, cols, names, stats, prev)
            prev = stats
            c = [i for i in ok if names[i] == "Capture"]
            if not c and rng.random() < .8:
                c = [i for i in ok if names[i] == "Research"]
            if not c and rng.random() < .6:
                c = [i for i in ok if names[i] in ("Build", "CityReward", "Train")]
            if not c and rng.random() < .6:
                c = [i for i in ok if names[i] == "Move"]
            if not c:
                c = [i for i in ok if names[i] == "EndTurn"] or ok
            g.play(int(rng.choice(c)))


@unittest.skipUnless(_have_engine(), "needs engine_fast")
class TempleAndMonumentNamingTest(unittest.TestCase):
    """The names tools/arena_bot gives Build options 17-20 (temples) and 23-26 (monuments), checked against what
    the engine shows, not against rule data. Dev seeds 1-4, diagnostic."""

    @classmethod
    def setUpClass(cls):
        cls.terrain = collections.defaultdict(collections.Counter)
        cls.first = collections.defaultdict(list)   # option -> [(stats at the first offer, stats one decision earlier)]
        cls.every = collections.defaultdict(list)   # option -> stats at every decision it is offered
        rng = np.random.default_rng(1)

        def on_turn(t, cols, names, stats, prev):
            P = {n: k for k, n in enumerate(t.names["tile_planes"])}
            offered = set()
            for i, n in enumerate(names):
                if n != "Build":
                    continue
                opt, dst = int(t.moves[i][cols["option"]]), int(t.moves[i][cols["target"]])
                if 17 <= opt <= 26:
                    cls.terrain[opt][int(t.tiles[P["terrain"]][dst])] += 1
                    offered.add(opt)
            for opt in offered:
                cls.every[opt].append(stats)
            for opt in offered - cls._seen:
                cls.first[opt].append((stats, prev))
            cls._seen |= offered

        for seed in range(1, 5):
            cls._seen = set()
            _builder_games([seed], 7000, on_turn, rng)

    def test_temples_by_the_terrain_they_are_offered_on(self):
        from tools import arena_bot as ab
        # our engine's temples and the terrain each is built on (TERRAIN_TO_OURS keys of the game's terrain)
        on = {"TEMPLE": {ab.OUR_PLAIN}, "FOREST_TEMPLE": {ab.OUR_FOREST}, "WATER_TEMPLE": {ab.OUR_SHALLOW, ab.OUR_DEEP},
              "MOUNTAIN_TEMPLE": {ab.OUR_MOUNTAIN}}
        for opt in (17, 18, 19, 20):
            self.assertTrue(self.terrain[opt], opt)
            name = ab.IMPROVEMENT_TO_BUILDING[opt]
            ours = {ab.TERRAIN_TO_OURS[k] for k in self.terrain[opt]}
            self.assertLessEqual(ours, on[name], (opt, name, dict(self.terrain[opt])))
            # the game's raw terrain ids: 1 water, 2 ocean, 3 field, 4 mountain, 5 forest
            self.assertLessEqual(set(self.terrain[opt]), {17: {3}, 18: {5}, 19: {1, 2}, 20: {4}}[opt], opt)

    def test_monuments_by_the_state_when_offered(self):
        """Each condition holds at every decision the monument is offered, and its first offer follows the
        condition becoming true at least once (an offer can also wait for a free tile, so not always)."""
        from tools import arena_bot as ab
        meditation = next(k for k, v in ab.TECH_TO_OURS.items() if v == "MEDITATION")
        for opt in (23, 24, 25, 26):
            self.assertTrue(self.first[opt], f"monument {opt} never offered")
        self.assertEqual(ab.MONUMENT_TO_BUILDING[24], "TOWER_OF_WISDOM")   # every tech
        self.assertTrue(all(s["research_left"] == 0 for s in self.every[24]))
        self.assertTrue(all(prev is not None and prev["research_left"] > 0 for _, prev in self.first[24]))
        self.assertEqual(ab.MONUMENT_TO_BUILDING[25], "GRAND_BAZAR")       # five cities connected to the capital
        self.assertTrue(all(s["connected"] >= 5 for s in self.every[25]))
        self.assertTrue(any(prev is not None and prev["connected"] < 5 for _, prev in self.first[25]))
        self.assertEqual(ab.MONUMENT_TO_BUILDING[26], "EMPERORS_TOMB")     # 100 stars
        self.assertTrue(all(s["stars"] >= 100 for s in self.every[26]))
        self.assertEqual(ab.MONUMENT_TO_BUILDING[23], "ALTAR_OF_PEACE")    # meditation (+ peace: seat 1 never attacks)
        self.assertTrue(all(meditation in s["techs"] for s in self.every[23]))

if __name__ == "__main__":
    unittest.main()
