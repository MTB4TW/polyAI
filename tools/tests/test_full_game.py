"""The full game (POLYVISION_FULL_GAME=1, CHANGELOG 185, docs/tribes-maps/DESIGN.md section 3).

Pure tests (no engine, no JVM): the full game's catalog families and their action-type rows (raw ids, size-free names)
and the global-id decode round trip at sizes 11/14/16/30, the catalog and layout with the flag off (unchanged), the
layout with it, the flag's requirements, the version suffix, the id tables against tools/arena_bot's, init_from's
version handling, and the observation block insert / remove round trip.

Engine tests (engine_fast; skipped otherwise):
- Build 10 / 14 change the target tile forest -> field / field -> forest (the engine-side check behind mapping them
  to CLEAR_FOREST / GROW_FOREST);
- the observation block on special-tribe water maps.

Engine + JVM wrapper tests (econ11's interface; skipped otherwise):
- translator coverage on special-tribe games on water maps (dev seeds 1-60, sizes 11/14/16, 2-4 seats): no move kind
  is left out except Resign / EndMatch, and every translated action canonicalises to a distinct global id whose
  decode names the action's family, raw id, tile or seat (canonicaliser round trip);
- city overflow: a position with more than 9 of our cities keeps their actions legal and draws them on the overflow
  planes (without the flag they are hidden, as before);
- Fishing is offered on a lakes map;
- econ11 warm-started into spatial_resnet_any with the full game on (new planes, scalars and type rows at zero) gives
  econ11's value on every 11x11 position and its logits wherever the legal set is econ11's; full-game rows carry
  their tile in the integer columns; the fast encoder matches the slow one.
Dev seeds 1-100 / 5001-5200 only (diagnostic).
"""

import collections
import copy
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ECON11 = os.environ.get(
    "ECON11_CHECKPOINT",
    "/Users/kevinlai/repos/polyAI-wt-f3/runs/play/lev_econ11_5002k/model_checkpoint_5002649.cleanrl_model")
COMBAT = {"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
EXTRA = ("BUILD_ROAD", "DISBAND", "BURN_FOREST", "DESTROY", "MAKE_VETERAN", "HEAL_OTHERS", "CONVERT")
SPECIAL = (3, 5, 16, 17)
WATER_MAPS = (2, 4, 5)  # lakes, archipelago, water world


def _clean_env(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("POLYVISION_")}
    env.update(extra)
    return patch.dict(os.environ, env, clear=True)


def _have_engine():
    try:
        import engine_fast  # noqa: F401
    except ImportError:
        return False
    return True


def _catalog(size, full_game):
    from py_rl.cleanrl.cleanrl.action_types import build_global_action_catalog
    return build_global_action_catalog(size, size, True, "polytopia_2_15", EXTRA, full_game=full_game)


class CatalogTest(unittest.TestCase):
    def test_flags_off_catalog_unchanged(self):
        self.assertEqual(_catalog(11, False).total_size, 108821)  # econ11's action_space_n
        self.assertEqual(_catalog(11, False).full_game_families, ())

    def test_full_game_families_appended_and_decode_round_trip(self):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import environment_contract as C
        from py_rl.cleanrl.cleanrl.action_types import action_type_table
        off_table = action_type_table(_catalog(11, False))
        for size in (11, 14, 16, 30):
            base, cat = _catalog(size, False), _catalog(size, True)
            for k, v in base.offsets.items():
                self.assertEqual(cat.offsets[k], v)  # every existing id keeps its meaning
            self.assertEqual(min(cat.offsets[f] for f in C.FULL_GAME_FAMILIES), base.total_size)
            spec = AS.SizeSpec(cat)
            names = spec.type_names
            self.assertEqual(names[:len(off_table)], [n for n, _, _ in off_table])  # econ11's rows keep their index
            n = cat.n_tiles
            rng = np.random.default_rng(size)
            for fam, (kind, ids) in C.FULL_GAME_FAMILIES.items():
                for v in (ids if ids is not None else (None,)):
                    tile = int(rng.integers(n)) if kind == "tile" else None
                    seat = int(rng.integers(1, C.DIPLOMACY_MAX_TRIBES)) if kind == "tribe" else None
                    gid = cat.id_full_game(fam, variant=v, tile=tile, target_tribe=seat)
                    t, a, b = spec.decode(gid)
                    want = fam if ids is None and kind != "tribe" else \
                        f"{fam}/T{seat}" if kind == "tribe" else f"{fam}/{C.full_game_variant_label(fam, v)}"
                    self.assertEqual(names[t], want)
                    self.assertEqual(spec.has_tile[t], kind == "tile")
                    self.assertEqual(spec.full_game_tile[t], kind == "tile")
                    if kind == "tile":
                        self.assertEqual(a, tile)
                    self.assertEqual(spec.encode(t, a, b), gid)
            # raw ids a family does not carry, missing tiles or seats: no id
            self.assertIsNone(cat.id_full_game("GAME_TRAIN", variant=2, tile=0))  # warriors have TRAIN/WARRIOR
            self.assertIsNone(cat.id_full_game("GAME_TRAIN", variant=20, tile=None))
            self.assertIsNone(cat.id_full_game("DECLINE_PEACE", target_tribe=4))
            self.assertIsNone(base.id_full_game("SWARM", tile=0))
            self.assertFalse(spec.full_game_tile[:len(off_table)].any())

    def test_type_table_for_action_space_finds_the_full_game(self):
        from py_rl.cleanrl.cleanrl.action_types import action_type_table, action_type_table_for_action_space
        for size in (11, 14):
            cat = _catalog(size, True)
            got = action_type_table_for_action_space(cat.total_size, size, size, "polytopia_2_15", EXTRA)
            self.assertEqual(got, action_type_table(cat))

    def test_id_tables_match_the_adapter(self):
        from pol_env.Tribes.py import environment_contract as C
        from tools import arena_bot as ab
        self.assertEqual(set(C.FULL_GAME_MAPPED_UNIT_IDS), set(ab.UNIT_TO_OURS))
        self.assertEqual(set(C.FULL_GAME_MAPPED_TECH_IDS), set(ab.TECH_TO_OURS))
        trainable = {k for k, v in ab.UNIT_TO_OURS.items() if v in _catalog(11, False).train_unit_types}
        self.assertEqual(set(C.FULL_GAME_TRAINABLE_UNIT_IDS), trainable)
        mapped_builds = set(ab.IMPROVEMENT_TO_BUILDING_WITH_MONUMENTS) | set(ab.HARVEST_TO_RESOURCE) | {
            ab.IMPROVEMENT_ROAD, ab.IMPROVEMENT_BURN_FOREST, C.FULL_GAME_CLEAR_FOREST_BUILD, C.FULL_GAME_GROW_FOREST_BUILD}
        self.assertEqual(set(C.FULL_GAME_MAPPED_BUILD_IDS), mapped_builds)
        self.assertFalse(set(C.FULL_GAME_UNIT_IDS) & set(ab.UNIT_TO_OURS))
        self.assertEqual(set(C.FULL_GAME_UNIT_IDS) | set(ab.UNIT_TO_OURS), set(ab.UNIT_STATS))
        self.assertFalse(set(C.FULL_GAME_IMPROVEMENT_IDS) & mapped_builds)
        self.assertEqual(len(set(C.FULL_GAME_PLANES)), C.FULL_GAME_PLANE_DIM)


class LayoutAndFlagTest(unittest.TestCase):
    def test_layout_off_and_on(self):
        from pol_env.Tribes.py import environment_contract as C
        a = C.observation_layout(11, 11, "polytopia_2_15", False, True, True)
        self.assertEqual(a.expected_obs_dim, 22423)
        self.assertFalse(a.full_game)
        with _clean_env(dict(COMBAT, POLYVISION_ANY_SIZE="1", POLYVISION_FULL_GAME="1")):
            # the wrapper's own layout never has it; an any-size layout follows the flag
            self.assertEqual(C.observation_layout(11, 11, "polytopia_2_15", False, True, True).expected_obs_dim, 22423)
            on = C.observation_layout(14, 14, "polytopia_2_15", False, True, True, any_size=True)
        off = C.observation_layout(14, 14, "polytopia_2_15", False, True, True, any_size=True)
        self.assertTrue(on.full_game)
        self.assertEqual(on.spatial_channels, off.spatial_channels + C.FULL_GAME_PLANE_DIM)
        self.assertEqual(on.scalar_dim, off.scalar_dim + C.FULL_GAME_SCALAR_DIM)
        self.assertEqual(on.full_game_end, on.board_mask_start)        # the mask plane stays last
        self.assertEqual(on.full_game_scalar_end, on.any_size_scalar_start)

    def test_flag_requirements_and_version(self):
        from pol_env.Tribes.py import environment_contract as C
        self.assertFalse(C.resolve_full_game({}))
        for env in ({"POLYVISION_FULL_GAME": "1"}, dict(COMBAT, POLYVISION_FULL_GAME="1"),
                    dict(COMBAT, POLYVISION_FULL_GAME="1", POLYVISION_ANY_SIZE="1", POLYVISION_ENGINE="tribes"),
                    dict(COMBAT, POLYVISION_FULL_GAME="2", POLYVISION_ANY_SIZE="1")):
            with self.assertRaises(ValueError):
                C.resolve_full_game(env)
        self.assertTrue(C.resolve_full_game(dict(COMBAT, POLYVISION_FULL_GAME="1", POLYVISION_ANY_SIZE="1")))
        v = "combat_v5_scaled_scalars_horizon_20+unit_status_v1+wrapper_rules_off_city_wall_mask+rules_polytopia_2_15_r2"
        fv = C.full_game_version(v)
        self.assertEqual(fv, "combat_v5_scaled_scalars_horizon_20+unit_status_v1+full_game_v1"
                             "+wrapper_rules_off_city_wall_mask+rules_polytopia_2_15_r2")
        self.assertEqual(C.full_game_version(fv), fv)
        self.assertTrue(C.full_game_of_version(fv) and not C.full_game_of_version(v))
        self.assertEqual(sorted(C.rules_off_of_version(fv)), ["city_wall_mask"])

    def test_checkpoint_interface(self):
        from pol_env.Tribes.py import polybots_env as pe
        old = {"phase1_environment_version": "combat_v5_scaled_scalars_horizon_20+unit_status_v1"}
        new = {"phase1_environment_version": "combat_v5_scaled_scalars_horizon_20+unit_status_v1+full_game_v1"}
        self.assertNotIn("POLYVISION_FULL_GAME", pe.checkpoint_interface(old))
        self.assertEqual(pe.checkpoint_interface(new)["POLYVISION_FULL_GAME"], "1")
        with self.assertRaises(SystemExit):  # an old checkpoint is refused by the full game ...
            pe.use_checkpoint_interface(old, {"POLYVISION_FULL_GAME": "1"})
        env = {"POLYVISION_FULL_GAME": "1"}   # ... except by a warm start
        pe.use_checkpoint_interface(old, env, growable=("POLYVISION_FULL_GAME",))
        env = {}
        pe.use_checkpoint_interface(new, env)
        self.assertEqual(env["POLYVISION_FULL_GAME"], "1")

    def test_monuments_required_and_diplomacy_in_the_version(self):
        """Review of CHANGELOG 185: the full game translates the monuments and DIPLOMACY research always, so it
        needs POLYVISION_POLYBOTS_MONUMENTS=1 (an observation change) and its polybots version carries
        +diplomacy_tech_v1 (what is legal); a version without the full game is unchanged."""
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import full_game as FG
        from pol_env.Tribes.py import polybots_env as pe
        w = SimpleNamespace(RULES_VERSION="polytopia_2_15", EXTRA_ACTIONS=EXTRA, ALLOWED_ACTION_TYPES=set(),
                            PHASE1_ENVIRONMENT_VERSION="combat_v5+rules_polytopia_2_15_r2")
        off = dict(COMBAT, POLYVISION_POLYBOTS_MONUMENTS="0", POLYVISION_POLYBOTS_DIPLOMACY_TECH="0")
        with patch.dict(os.environ, off):
            with self.assertRaises(ValueError):
                FG.enable_full_game(w)
            self.assertFalse(getattr(w, "FULL_GAME", False))
            v = "combat_v5+unit_status_v1+rules_polytopia_2_15_r2"
            self.assertFalse(C.diplomacy_tech_of_version(pe.polybots_environment_version(v)))
            self.assertTrue(C.diplomacy_tech_of_version(pe.polybots_environment_version(C.full_game_version(v))))
            self.assertFalse(C.diplomacy_tech_of_version(
                pe.polybots_environment_version(C.full_game_version(v), diplomacy_tech=False)))
        with patch.dict(os.environ, dict(COMBAT, POLYVISION_POLYBOTS_MONUMENTS="1")):
            FG.enable_full_game(w)
            self.assertTrue(w.FULL_GAME)
            self.assertTrue(C.full_game_of_version(w.PHASE1_ENVIRONMENT_VERSION))

    def test_init_from_keeps_the_critic_and_maps_blocks(self):
        from pol_env.Tribes.py import environment_contract as C
        from py_rl.cleanrl.cleanrl import init_from as I
        v = "combat_v5_scaled_scalars_horizon_20+unit_status_v1+polybots_extra_v1+rules_polytopia_2_15_r2"
        self.assertEqual(I._resolve_reset("auto", v, C.full_game_version(v)), [])
        src = C.observation_layout(11, 11, "polytopia_2_15", False, True, True)
        dst = C.observation_layout(14, 14, "polytopia_2_15", False, True, True, any_size=True, full_game=True)
        imap = I.observation_index_map(src, dst)
        self.assertIsNotNone(imap)
        fg = set(range(dst.full_game_start, dst.full_game_end)) | set(range(dst.full_game_scalar_start,
                                                                            dst.full_game_scalar_end))
        self.assertFalse(fg & set(imap))  # nothing of the source lands on the full game's inputs

    def test_insert_remove_round_trip(self):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import full_game as FG
        src = C.observation_layout(11, 11, "polytopia_2_15", False, True, True, tribe_inputs=True)
        dst = C.observation_layout(11, 11, "polytopia_2_15", False, True, True, tribe_inputs=True, full_game=True)
        rng = np.random.default_rng(0)
        vec = rng.standard_normal(src.expected_obs_dim).astype(np.float32)
        block = {"planes": rng.standard_normal((C.FULL_GAME_PLANE_DIM, 11, 11)).astype(np.float32),
                 "scalars": rng.standard_normal(C.FULL_GAME_SCALAR_DIM).astype(np.float32)}
        out = FG.insert_block(vec, src, dst, {C.FULL_GAME_OBS_KEY: block})
        self.assertEqual(out.shape, (dst.expected_obs_dim,))
        np.testing.assert_array_equal(out[dst.full_game_start:dst.full_game_end], block["planes"].reshape(-1))
        np.testing.assert_array_equal(out[dst.full_game_scalar_start:dst.full_game_scalar_end], block["scalars"])
        np.testing.assert_array_equal(FG.remove_block(out, src, dst), vec)
        with self.assertRaises(ValueError):
            FG.insert_block(vec, src, dst, {})


# --- engine ----------------------------------------------------------------------------------------------------------

def _game(size, seed, tribes, map_preset):
    import engine_fast as ef

    from pol_env.Tribes.py import polybots_env as pe
    g = pe.EngineGame(pe.make_batch(ef, size), ef)
    g.reset(seed, tribes, map_preset=map_preset)
    return g, ef


def _kind_names(ef):
    return {int(v): k for k, v in dict(ef.KINDS).items()}


@unittest.skipUnless(_have_engine(), "needs engine_fast")
class EngineCheckTest(unittest.TestCase):
    def test_build_10_and_14_clear_and_grow_forest(self):
        """Build 10 turns the target forest (5) into field (3); Build 14 field into forest: CLEAR_FOREST / GROW_FOREST."""
        seen = collections.defaultdict(collections.Counter)
        rng = np.random.default_rng(1)
        for seed in range(1, 7):
            g, ef = _game(11, seed, [4, 7] if seed % 2 else [8, 10], 1 + seed % 6)
            kinds = _kind_names(ef)
            for _ in range(1200):
                if not g.playing() or (seen[10].total() > 10 and seen[14].total() > 10):
                    break
                t = g.turn()
                cols = {n: i for i, n in enumerate(t.names["move_fields"])}
                names = [kinds.get(int(m[cols["kind"]])) for m in t.moves]
                cand = [i for i, m in enumerate(t.moves) if names[i] == "Build" and int(m[cols["option"]]) in (10, 14)]
                if cand and rng.random() < 0.5:
                    i = int(rng.choice(cand))
                    opt, tgt = int(t.moves[i][cols["option"]]), int(t.moves[i][cols["target"]])
                    ti = t.names["tile_planes"].index("terrain")
                    before = int(t.tiles[ti][tgt])
                    g.play(i)
                    seen[opt][(before, int(g.turn().tiles[ti][tgt]))] += 1
                    continue
                g.play(int(rng.choice([i for i, n in enumerate(names) if n not in ("Resign", "EndMatch")])))
        self.assertGreater(seen[10].total(), 0)
        self.assertGreater(seen[14].total(), 0)
        self.assertEqual(set(seen[10]), {(5, 3)})
        self.assertEqual(set(seen[14]), {(3, 5)})

    def test_observation_block_on_special_tribes(self):
        from pol_env.Tribes.py import environment_contract as C
        from tools import arena_bot as ab
        g, ef = _game(14, 7, [3, 16, 17], 4)
        kinds = _kind_names(ef)
        rng = np.random.default_rng(7)
        hit = collections.Counter()
        for _ in range(600):
            if not g.playing():
                break
            t = g.turn()
            tr = ab.translate(t, 0, full_game=True)
            block = tr.obs[C.FULL_GAME_OBS_KEY]
            self.assertEqual(block["planes"].shape, (C.FULL_GAME_PLANE_DIM, 14, 14))
            self.assertEqual(block["scalars"].shape, (C.FULL_GAME_SCALAR_DIM,))
            ix = {n: i for i, n in enumerate(C.FULL_GAME_PLANES)}
            for name in ("fg_unit_46", "fg_unit_22", "fg_unit_36", "fg_climate_3", "fg_climate_16"):
                hit[name] += int(np.abs(block["planes"][ix[name]]).sum() > 0)
            self.assertNotIn(C.FULL_GAME_OBS_KEY, ab.translate(t, 0, full_game=False).obs)
            cols = {n: i for i, n in enumerate(t.names["move_fields"])}
            ok = [i for i, m in enumerate(t.moves) if kinds.get(int(m[cols["kind"]])) not in ("Resign", "EndMatch")]
            g.play(int(rng.choice(ok)))
        for name, n in hit.items():
            self.assertGreater(n, 0, name)  # Aquarion 46, Polaris 22, Cymanti 36 starting units; their climates


# --- engine + wrapper ------------------------------------------------------------------------------------------------

def _real_env(extra=None):
    env = dict(COMBAT, POLYVISION_COMBAT_LEAGUE="0", POLYVISION_POLYBOTS_OPPONENT="rush", POLYVISION_MAX_TURNS="20",
               POLYVISION_PRIVILEGED_OBS="1", POLYVISION_TRIBE_INPUTS="1", POLYVISION_COMPACT_LEGAL_INFO="0",
               POLYVISION_MAX_LEGAL_ACTIONS="512", POLYVISION_ANY_SIZE="1", POLYVISION_LEGAL_CEILING="16384",
               POLYVISION_RULES="polytopia_2_15")
    env.update(extra or {})
    return env


REAL_OK = os.path.isfile(ECON11) and os.path.isfile(ECON11 + ".action_interface.json") and _have_engine()


class _WrapperCase(unittest.TestCase):
    """One JVM wrapper started on econ11's interface with the full game OFF (econ11's own encoder), and the full
    game switched on afterwards (POLYVISION_FULL_GAME=1: the any-size encoder converts the wrapper)."""

    SIZES = "11,14,16"
    EXTRA_ENV = {}

    @classmethod
    def setUpClass(cls):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe

        cls._env = _clean_env(_real_env(dict({"POLYVISION_POLYBOTS_SIZES": cls.SIZES}, **cls.EXTRA_ENV)))
        cls._env.start()
        cls.meta = C.read_checkpoint_metadata(ECON11)
        pe.use_checkpoint_interface(cls.meta, source="--init-from checkpoint",
                                    growable=(C.TRIBE_INPUTS_ENV_VAR, C.FULL_GAME_ENV_VAR))
        cls.base = pe.WrapperEncoder(pe.start_tribes_wrapper(max_turns=20))
        assert not cls.base.wrapper.FULL_GAME
        os.environ[C.FULL_GAME_ENV_VAR] = "1"

    @classmethod
    def tearDownClass(cls):
        cls._env.stop()

    def encoder(self, size):
        from pol_env.Tribes.py import any_size as AS
        return AS.wrap_encoder(self.base.copy(), size)


@unittest.skipUnless(REAL_OK, "needs the econ11 checkpoint (for its interface) and engine_fast")
class TranslatorCoverageTest(_WrapperCase):
    """Special-tribe games on water maps, dev seeds 1-60: every kind but Resign / EndMatch is translated, and every
    translated action canonicalises to its own global id whose decode is the action."""

    def test_coverage_and_canonicaliser_round_trip(self):
        from pol_env.Tribes.py import environment_contract as C
        from tools import arena_bot as ab

        encs = {s: self.encoder(s) for s in (11, 14, 16)}
        for e in encs.values():
            self.assertTrue(e.wrapper.FULL_GAME)
        dropped, kinds_seen, fams = collections.Counter(), collections.Counter(), collections.Counter()
        rng = np.random.default_rng(0)
        for seed in range(1, 61):
            size = (11, 14, 16)[seed % 3]
            seats = 2 + seed % 3
            tribes = [SPECIAL[(seed + k) % 4] if k < 2 else int(rng.integers(2, 18)) for k in range(seats)]
            g, ef = _game(size, seed, tribes, WATER_MAPS[seed % 3])
            kinds = _kind_names(ef)
            enc = encs[size]
            w, spec = enc.wrapper, enc.spec
            for step in range(500):  # boat upgrades first appear after 150-800 random moves
                if not g.playing():
                    break
                t = g.turn()
                tr = ab.translate(t, 0, full_game=True)
                for k, n in tr.unmapped.items():
                    dropped[k] += n
                cols = {n: i for i, n in enumerate(t.names["move_fields"])}
                names = [kinds.get(int(m[cols["kind"]])) for m in t.moves]
                kinds_seen.update(names)
                gids = {}
                for a, mi in zip(tr.legal, tr.arena_index):
                    gid, why = w._canonicalize_action_to_global_id(a, tr.obs)
                    self.assertIsNotNone(gid, (a, why))
                    self.assertNotIn(gid, gids, (a, tr.legal[gids.get(gid, 0)]))  # no collision: nothing dropped
                    gids[gid] = mi
                    ti, x, _ = spec.decode(gid)
                    name = spec.type_names[ti]
                    fam = a["type"]
                    if fam in C.FULL_GAME_FAMILIES:
                        fams[fam] += 1
                        kind, ids = C.FULL_GAME_FAMILIES[fam]
                        if kind == "tile":
                            self.assertEqual(x, a["target_x"] * size + a["target_y"])
                            want = fam if ids is None else f"{fam}/{C.full_game_variant_label(fam, a['game_id'])}"
                        elif kind == "tribe":
                            want = f"{fam}/T{a['target_tribe_id']}"
                        else:
                            want = f"{fam}/{C.full_game_variant_label(fam, a['game_id'])}"
                        self.assertEqual(name, want)
                    elif fam in C.DIPLOMACY_TRIBE_ACTION_TYPES:
                        fams[fam] += 1
                        self.assertEqual(name, f"{fam}/T{a['target_tribe_id']}")
                        self.assertTrue(1 <= a["target_tribe_id"] < seats)
                    elif fam in ("CLEAR_FOREST", "GROW_FOREST"):
                        fams[fam] += 1
                        self.assertEqual(name, fam)
                        self.assertEqual(x, a["target_x"] * size + a["target_y"])
                # each engine move is offered once (Resign / EndMatch never)
                self.assertEqual(len(set(tr.arena_index)), len(tr.arena_index))
                never = sum(1 for n in names if n in ab.NEVER)
                self.assertEqual(len(tr.legal), len(names) - never)
                ok = [i for i, n in enumerate(names) if n not in ab.NEVER]
                if not ok:
                    break
                rare = [i for i in ok if names[i] not in ("Move", "EndTurn", "Build", "Disband")]
                g.play(int(rng.choice(rare) if rare and rng.random() < 0.6 else rng.choice(ok)))
        self.assertLessEqual(set(dropped), set(ab.NEVER), dropped)
        for k in ("Upgrade", "PeaceTreaty", "PeaceRequestResponse", "EstablishEmbassy", "BreakPeace", "ClearTileEffect",
                  "BreakIce", "Decompose", "Swarm", "Explode"):
            self.assertGreater(kinds_seen[k], 0, k)
        for f in ("GAME_TRAIN", "GAME_BUILD", "GAME_RESEARCH", "UPGRADE", "OFFER_PEACE", "ACCEPT_PEACE", "DECLINE_PEACE",
                  "BUILD_EMBASSY", "BREAK_PEACE", "CLEAR_TILE_EFFECT", "DECOMPOSE", "CLEAR_FOREST"):
            self.assertGreater(fams[f], 0, f)


def _overflow_turn(g, n_cities=12):
    """A copy of g's turn with `n_cities` cities of the viewer (improvement 1, ruling itself) on its explored land,
    a unit of ours homed on the last one, and a Train move for every one of them."""
    t = g.turn()
    names = list(t.names["tile_planes"])
    tiles = np.array(t.tiles, copy=True)
    size = t.size
    me = int(t.scalars[0])
    P = {n: i for i, n in enumerate(names)}
    picks = [y * size + x for x in range(1, size, 3) for y in range(1, size, 3)
             if tiles[P["unit_kind"]][y * size + x] <= 0 and tiles[P["improvement"]][y * size + x] <= 0][:n_cities]
    assert len(picks) == n_cities, len(picks)
    tiles[P["explored"]] = 1
    for k, i in enumerate(picks):
        tiles[P["terrain"]][i] = 3
        tiles[P["improvement"]][i] = 1
        tiles[P["improvement_level"]][i] = 1 + (k == 0)
        tiles[P["owner"]][i] = me
        tiles[P["ruling_city"]][i] = i
        tiles[P["capital_of"]][i] = me if k == 0 else 0
    home = picks[-1]
    unit_tile = home
    tiles[P["unit_kind"]][unit_tile] = 2
    tiles[P["unit_owner"]][unit_tile] = me
    tiles[P["unit_health"]][unit_tile] = 10
    tiles[P["unit_home"]][unit_tile] = home
    mf = list(t.names["move_fields"])
    kinds = {k: int(v) for k, v in t.names["kinds"].items()}
    moves = [list(m) for m in np.asarray(t.moves)]
    for i in picks:
        row = [0] * len(mf)
        row[mf.index("kind")], row[mf.index("source")], row[mf.index("target")] = kinds["Train"], -1, i
        row[mf.index("option")], row[mf.index("opponent")], row[mf.index("price")] = 2, -1, 2
        moves.append(row)
    return SimpleNamespace(**{**vars(t), "tiles": tiles, "moves": np.asarray(moves, dtype=np.asarray(t.moves).dtype),
                              "previews": np.zeros((len(moves), 4), dtype=np.int16)}), picks


@unittest.skipUnless(REAL_OK, "needs the econ11 checkpoint (for its interface) and engine_fast")
class CityOverflowTest(_WrapperCase):
    def test_more_than_nine_cities(self):
        from pol_env.Tribes.py import environment_contract as C
        from tools import arena_bot as ab

        g, _ = _game(16, 11, [4, 7], 1)
        t, picks = _overflow_turn(g, 12)
        off = ab.translate(t, 3, full_game=False)
        on = ab.translate(t, 3, full_game=True)
        n_hidden = off.notes.get("owned_city_over_cap", 0)
        self.assertGreaterEqual(n_hidden, 3)  # 12 placed cities (+ the real capital) over the 9 slots
        mine = [c for c in on.obs["city"].values() if c["tribeID"] == 0]
        self.assertEqual(len(mine), C.MAX_OWNED_CITIES)  # the slots and territory planes are as before
        spawns = lambda tr: {(a["city_x"], a["city_y"]) for a in tr.legal if a["type"] == "SPAWN"}  # noqa: E731
        placed = {(i % 16, i // 16) for i in picks}
        self.assertLessEqual(placed, spawns(on))              # every city's actions stay legal
        self.assertEqual(len(spawns(on)) - len(spawns(off)), n_hidden)  # (hidden without the full game)
        block = on.obs[C.FULL_GAME_OBS_KEY]
        ix = {n: i for i, n in enumerate(C.FULL_GAME_PLANES)}
        terr, home = block["planes"][ix["fg_overflow_city_territory"]], block["planes"][ix["fg_overflow_city_home"]]
        shown = {(c["x"], c["y"]) for c in mine}
        hidden = sorted(spawns(on) - shown)
        self.assertEqual(len(hidden), n_hidden)
        for x, y in hidden:
            self.assertEqual(terr[x, y], 1.0)
        for c in mine:
            self.assertEqual(terr[c["x"], c["y"]], 0.0)
        hx, hy = picks[-1] % 16, picks[-1] // 16
        self.assertEqual(home[hx, hy], 1.0 if (hx, hy) in hidden else 0.0)
        self.assertAlmostEqual(float(block["scalars"][0]), n_hidden / 10, places=6)
        self.assertAlmostEqual(float(block["scalars"][1]), (9 + n_hidden) / 20, places=6)
        # the env's encoder encodes it: the hidden cities' TRAIN ids are legal
        enc = self.encoder(16)
        e = enc.encode(on.obs, on.legal, 3)
        legal = set(np.asarray(e.ids)[np.asarray(e.valid)].tolist())
        cat = enc.wrapper._catalog
        for x, y in hidden:
            self.assertIn(cat.id_train("WARRIOR", cat.tile_id(x, y)), legal)
        self.assertEqual(e.vec.shape, (enc.layout.expected_obs_dim,))


@unittest.skipUnless(REAL_OK, "needs the econ11 checkpoint (for its interface) and engine_fast")
class FishingTest(_WrapperCase):
    SIZES = "11"
    EXTRA_ENV = {"POLYVISION_POLYBOTS_LEARNER_TRIBES": "4", "POLYVISION_POLYBOTS_OPPONENT_TRIBES": "7",
                 "POLYVISION_POLYBOTS_MAP": "2"}

    def test_fishing_offered_on_lakes(self):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import polybots_env as pe
        from tools import arena_bot as ab

        env = pe.PolybotsCombatEnv(encoder=self.base.copy(),
                                   config=AS.config_for_size(pe.PolybotsConfig.from_environ(), 11))
        cat = env.encoder.wrapper._catalog
        fishing = cat.id_research("FISHING")
        found = 0
        for seed in (5001, 5002, 5003):
            obs, info = env.reset(seed=seed, options={"map_seed": seed})
            self.assertEqual(env.episode_info.get("polybots_map"), 2)
            turn = env.game.turn()
            fish_moves = [m for m in turn.moves if ab._kind_names(turn).get(int(m[0])) == "Research"
                          and int(m[3]) == 10]
            ids = np.asarray(info["legal_global_ids_padded"])[np.asarray(info["legal_action_valid_mask"], bool)]
            if fish_moves:
                self.assertIn(fishing, set(ids.tolist()))
                found += 1
            # econ11's own encoder (the full game off) masks it, as before
            tr = ab.translate(turn, 0, full_game=False)
            e = self.base.encode(tr.obs, tr.legal, 0)
            self.assertNotIn(fishing, set(np.asarray(e.ids)[np.asarray(e.valid)].tolist()))
        self.assertGreater(found, 0)


def _same_legal(r):
    """True when the full game offers exactly econ11's legal actions at this position."""
    return set(r["ids"][r["valid"]].tolist()) == set(r["old_ids"][r["old_valid"]].tolist())


@unittest.skipUnless(REAL_OK, "needs the econ11 checkpoint and engine_fast")
class Econ11FullGameWarmStartTest(_WrapperCase):
    """econ11 warm-started into spatial_resnet_any with the full game on (sizes 11 + 14, P = 14)."""

    SIZES = "11,14"
    ARCH = "spatial_resnet_any+nseat_value+tribe_guess"
    EXTRA_ENV = {"POLYVISION_POLYBOTS_LEARNER_TRIBES": "8,10", "POLYVISION_POLYBOTS_OPPONENT_TRIBES": "4,7",
                 "POLYVISION_POLYBOTS_MAP": "1", "POLYVISION_FAST_ENCODER_EXTRA": "1"}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe
        from tools import arena_bot as ab

        cls.envs, cls.rows = {}, []
        for size in (11, 14):
            cls.envs[size] = pe.PolybotsCombatEnv(encoder=cls.base.copy(),
                                                  config=AS.config_for_size(pe.PolybotsConfig.from_environ(), size))
        env = cls.envs[11]
        old_enc = cls.base.copy()
        rng = np.random.default_rng(11)
        cls.fast_slow = []
        for seed in (5001, 5002, 5003, 5004):
            memory = {}  # the learner's extra-input memory before each observation (polybots_env resets it to {})
            obs, info = env.reset(seed=seed, options={"map_seed": seed})
            for step in range(200):
                if step % 3 == 0:
                    turns = env.game.turns_ended[env.learner_seat]
                    tr = ab.translate(env._turn, turns, full_game=False,
                                      game_tribes=env.game.tribe_pair(env.learner_seat))
                    pe.attach_extra(old_enc, tr, env._turn, turns, copy.deepcopy(memory))
                    e_old = old_enc.encode(tr.obs, tr.legal, turns)
                    cls.rows.append(dict(
                        obs=obs.copy(), ids=np.asarray(info["legal_global_ids_padded"]).astype(np.int64).copy(),
                        valid=np.asarray(info["legal_action_valid_mask"], bool).copy(),
                        feats=np.asarray(info["legal_action_features_padded"], np.float32).copy(),
                        old_vec=np.asarray(e_old.vec, np.float32), old_ids=np.asarray(e_old.ids, np.int64),
                        old_valid=np.asarray(e_old.valid, bool), old_feats=np.asarray(e_old.feats, np.float32)))
                    if step % 30 == 0:
                        cls.fast_slow.append((env._tr, turns))
                ids, valid = info["legal_global_ids_padded"], np.flatnonzero(info["legal_action_valid_mask"])
                memory = copy.deepcopy(env._pbx_memory)
                obs, _r, te, tr_, info = env.step(int(ids[int(rng.choice(valid))]))
                if te or tr_:
                    break
        enc = cls.envs[11].encoder
        cls.env_meta = dict(enc.metadata(actor_mode="legal_features", max_legal_actions=512), network_arch=cls.ARCH)
        cls.layout = enc.layout
        cls.src_layout = enc.src_layout
        cls.fg_layout = enc.fg_layout

    def models(self):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.init_from import apply_init_from

        n = int(self.meta["action_space_n"])
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "0", "POLYVISION_ANY_SIZE": "0",
                                     "POLYVISION_FULL_GAME": "0"}):
            src = make_agent(SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=n)),
                             network_arch="spatial_resnet_composed", actor_mode="legal_features",
                             max_legal_actions=512, legal_action_feature_dim=161)
        src.load_state_dict(torch.load(ECON11, map_location="cpu", weights_only=True))
        env = self.envs[14]
        spaces = SimpleNamespace(single_observation_space=env.observation_space, single_action_space=env.action_space)
        torch.manual_seed(7)
        tgt = make_agent(spaces, network_arch=self.ARCH, actor_mode="legal_features", max_legal_actions=16384,
                         legal_action_feature_dim=164)
        report = apply_init_from(tgt, ECON11, target_meta=self.env_meta, network_arch=self.ARCH)
        return src.eval(), tgt.eval(), report

    def econ11_obs(self, r):
        """econ11's own observation of the row (no tribe block): from the flags-off encoder."""
        v = r["old_vec"]
        a, b = self.src_layout.tribe_scalar_start, self.src_layout.tribe_scalar_end
        return np.concatenate([v[:a], v[b:]])

    def test_wrapper_part_of_the_observation_is_econ11s(self):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import full_game as FG
        from pol_env.Tribes.py import polybots_extra as PBX
        # Positions where no new action is legal: identical. Elsewhere only the extra inputs that summarise the
        # legal set (actions.*: n_legal_log, only_end_turn, the per-family counts) may differ, since the full game
        # offers more actions (special tribes on lakes maps change only_end_turn too; review of CHANGELOG 185).
        s0 = self.src_layout.polybots_extra_scalar_start
        legal_summary = {s0 + i for i, nm in enumerate(PBX.scalar_names()) if nm.startswith("actions.")}
        same = 0
        for r in self.rows:
            fg = AS.unpad_observation(r["obs"], self.fg_layout, self.layout)
            got = FG.remove_block(fg, self.src_layout, self.fg_layout)
            if _same_legal(r):
                np.testing.assert_array_equal(got, r["old_vec"])
                same += 1
            else:
                diff = set(np.flatnonzero(got != r["old_vec"]).tolist())
                self.assertLessEqual(diff, legal_summary)
        self.assertGreater(same, 10)

    def test_new_inputs_and_types_start_at_zero(self):
        from pol_env.Tribes.py import environment_contract as C
        _, tgt, rep = self.models()
        stem = tgt.spatial_backbone.stem[0].weight
        lay = self.layout
        n = lay.n_tiles
        fg_ch = range(lay.full_game_start // n, lay.full_game_end // n)
        self.assertEqual(float(stem[:, list(fg_ch)].abs().sum()), 0.0)
        s0 = lay.legacy_scalar_start
        sc = tgt.scalar_backbone[0].weight[:, lay.full_game_scalar_start - s0:lay.full_game_scalar_end - s0]
        self.assertEqual(float(sc.abs().sum()), 0.0)
        names = tgt.action_type_names
        new = [i for i, nm in enumerate(names) if nm.split("/")[0] in C.FULL_GAME_FAMILIES]
        self.assertGreater(len(new), 100)
        self.assertEqual(float(tgt.action_type_embedding.weight[new].abs().sum()), 0.0)
        self.assertEqual(rep["reset"], [])

    def test_value_and_logits_equal_econ11(self):
        src, tgt, _ = self.models()
        rows = [r for r in self.rows if _same_legal(r)]  # positions where no new action is legal
        self.assertGreater(len(rows), 10)
        x_old = torch.as_tensor(np.stack([self.econ11_obs(r) for r in rows]))
        x_new = torch.as_tensor(np.stack([r["obs"] for r in rows]))
        with torch.no_grad():
            torch.testing.assert_close(src.get_value(x_old), tgt.get_value(x_new), rtol=0, atol=1e-5)
        same = list(range(len(rows)))
        sub = rows
        with torch.no_grad():
            a = src.get_action_distribution(
                x_old[same], legal_global_ids=torch.as_tensor(np.stack([r["old_ids"] for r in sub])),
                legal_action_valid_mask=torch.as_tensor(np.stack([r["old_valid"] for r in sub])),
                legal_action_features=torch.as_tensor(np.stack([r["old_feats"] for r in sub]))).logits
            b = tgt.get_action_distribution(
                x_new[same], legal_global_ids=torch.as_tensor(np.stack([r["ids"] for r in sub])),
                legal_action_valid_mask=torch.as_tensor(np.stack([r["valid"] for r in sub])),
                legal_action_features=torch.as_tensor(np.stack([r["feats"] for r in sub]))).logits
        for k, r in enumerate(sub):
            old = dict(zip(r["old_ids"][r["old_valid"]].tolist(), a[k][torch.as_tensor(r["old_valid"])].tolist()))
            new = dict(zip(r["ids"][r["valid"]].tolist(), b[k][torch.as_tensor(r["valid"])].tolist()))
            self.assertEqual(set(old), set(new))
            for gid, v in old.items():
                self.assertAlmostEqual(v, new[gid], delta=1e-5)

    def test_full_game_rows_carry_their_tile(self):
        enc = self.envs[11].encoder
        spec = enc.spec
        n = 0
        for r in self.rows:
            for k in np.flatnonzero(r["valid"]):
                t, a, _ = spec.decode(int(r["ids"][k]))
                if spec.full_game_tile[t]:
                    self.assertEqual((int(r["feats"][k, -2]), int(r["feats"][k, -1])), (a, a))
                    n += 1
        self.assertGreater(n, 0)

    def test_fast_encoder_matches_slow(self):
        enc = self.envs[11].encoder.inner
        for tr, turns in self.fast_slow:
            fast = enc.copy().encode(tr.obs, tr.legal, turns)
            with patch.dict(os.environ, {"POLYVISION_FAST_ENCODER": "0"}):
                slow = enc.copy().encode(tr.obs, tr.legal, turns)
            np.testing.assert_array_equal(fast.ids, slow.ids)
            np.testing.assert_array_equal(fast.valid, slow.valid)
            np.testing.assert_array_equal(fast.feats, slow.feats)
            np.testing.assert_array_equal(fast.vec, slow.vec)
        self.assertGreater(len(self.fast_slow), 3)



@unittest.skipUnless(REAL_OK, "needs the econ11 checkpoint and engine_fast")
class Econ11SpecialTribesMixedBatchTest(Econ11FullGameWarmStartTest):
    """Review of CHANGELOG 185: the warm start on special tribes (Aquarion, Polaris vs Elyrion, Cymanti: the full
    game's unit, terrain and climate planes are set) on a lakes map, scored in one batch with 14x14 rows (P = 14,
    rows with new actions and more legal slots): the 11x11 rows where no new action is legal keep econ11's value and
    logits."""

    EXTRA_ENV = {"POLYVISION_POLYBOTS_LEARNER_TRIBES": "3,16", "POLYVISION_POLYBOTS_OPPONENT_TRIBES": "5,17",
                 "POLYVISION_POLYBOTS_MAP": "2", "POLYVISION_FAST_ENCODER_EXTRA": "1"}

    @classmethod
    def setUpClass(cls):
        _WrapperCase.setUpClass.__func__(cls)
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import polybots_env as pe
        from tools import arena_bot as ab

        cls.envs, cls.rows, cls.big, cls.fast_slow = {}, [], [], []
        for size in (11, 14):
            cls.envs[size] = pe.PolybotsCombatEnv(encoder=cls.base.copy(),
                                                  config=AS.config_for_size(pe.PolybotsConfig.from_environ(), size))
        old_enc = cls.base.copy()
        rng = np.random.default_rng(5)
        for size, seeds in ((11, range(5011, 5017)), (14, range(5011, 5013))):
            env = cls.envs[size]
            for seed in seeds:
                memory = {}
                obs, info = env.reset(seed=seed, options={"map_seed": seed})
                for step in range(150):
                    if step % 4 == 0:
                        row = dict(obs=obs.copy(),
                                   ids=np.asarray(info["legal_global_ids_padded"]).astype(np.int64).copy(),
                                   valid=np.asarray(info["legal_action_valid_mask"], bool).copy(),
                                   feats=np.asarray(info["legal_action_features_padded"], np.float32).copy())
                        if size == 11:
                            turns = env.game.turns_ended[env.learner_seat]
                            tr = ab.translate(env._turn, turns, full_game=False,
                                              game_tribes=env.game.tribe_pair(env.learner_seat))
                            pe.attach_extra(old_enc, tr, env._turn, turns, copy.deepcopy(memory))
                            e = old_enc.encode(tr.obs, tr.legal, turns)
                            row.update(old_vec=np.asarray(e.vec, np.float32), old_ids=np.asarray(e.ids, np.int64),
                                       old_valid=np.asarray(e.valid, bool), old_feats=np.asarray(e.feats, np.float32))
                            cls.rows.append(row)
                        else:
                            cls.big.append(row)
                    ids, valid = info["legal_global_ids_padded"], np.flatnonzero(info["legal_action_valid_mask"])
                    memory = copy.deepcopy(env._pbx_memory)
                    obs, _r, te, tr_, info = env.step(int(ids[int(rng.choice(valid))]))
                    if te or tr_:
                        break
        enc = cls.envs[11].encoder
        cls.env_meta = dict(enc.metadata(actor_mode="legal_features", max_legal_actions=512), network_arch=cls.ARCH)
        cls.layout, cls.src_layout, cls.fg_layout = enc.layout, enc.src_layout, enc.fg_layout

    def test_fast_encoder_matches_slow(self):
        self.skipTest("covered by Econ11FullGameWarmStartTest")

    def test_full_game_rows_carry_their_tile(self):
        self.skipTest("covered by Econ11FullGameWarmStartTest")

    def test_mixed_batch_value_and_logits_equal_econ11(self):
        src, tgt, _ = self.models()
        rows = [r for r in self.rows if _same_legal(r)]
        self.assertGreater(len(rows), 10)
        lay = self.layout
        self.assertTrue(any(np.abs(r["obs"][lay.full_game_start:lay.full_game_end]).sum() > 0 for r in rows))
        self.assertGreater(len(self.big), 5)
        allr = rows + self.big
        K = max(len(r["ids"]) for r in allr)

        def pad(a, fill):
            out = np.full((K,) + a.shape[1:], fill, dtype=a.dtype)
            out[:len(a)] = a
            return out

        x_old = torch.as_tensor(np.stack([self.econ11_obs(r) for r in rows]))
        x_new = torch.as_tensor(np.stack([r["obs"] for r in allr]))
        with torch.no_grad():
            torch.testing.assert_close(src.get_value(x_old), tgt.get_value(x_new)[:len(rows)], rtol=0, atol=1e-5)
            a = src.get_action_distribution(
                x_old, legal_global_ids=torch.as_tensor(np.stack([r["old_ids"] for r in rows])),
                legal_action_valid_mask=torch.as_tensor(np.stack([r["old_valid"] for r in rows])),
                legal_action_features=torch.as_tensor(np.stack([r["old_feats"] for r in rows]))).logits
            b = tgt.get_action_distribution(
                x_new, legal_global_ids=torch.as_tensor(np.stack([pad(r["ids"], -1) for r in allr])),
                legal_action_valid_mask=torch.as_tensor(np.stack([pad(r["valid"], False) for r in allr])),
                legal_action_features=torch.as_tensor(np.stack([pad(r["feats"], 0) for r in allr]))).logits
        for k, r in enumerate(rows):
            old = dict(zip(r["old_ids"][r["old_valid"]].tolist(), a[k][torch.as_tensor(r["old_valid"])].tolist()))
            vk = pad(r["valid"], False)
            new = dict(zip(pad(r["ids"], -1)[vk].tolist(), b[k][torch.as_tensor(vk)].tolist()))
            self.assertEqual(set(old), set(new))
            for gid, v in old.items():
                self.assertAlmostEqual(v, new[gid], delta=1e-5)


if __name__ == "__main__":
    unittest.main()
