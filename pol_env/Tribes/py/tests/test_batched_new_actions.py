"""The batched kernels follow the opt-in action flags POLYVISION_POLYBOTS_MONUMENTS (CHANGELOG 155) and
POLYVISION_POLYBOTS_DIPLOMACY_TECH (CHANGELOG 157), bitwise against the reference code (tools/arena_bot.translate and
the polybots_extra groups), with each flag off and on. No JVM: the states are committed golden-trace boards with
planted monuments and extra move rows (monument Build options 23-29 on ruled tiles, the DIPLOMACY Research move).

The end-to-end check (batched vec env vs legacy envs, every component, both flags) is
test_batched_wiring.WiredVecEnvParityTest.test_l3_random_full_comprehension_all_vec (JVM)."""
from __future__ import annotations

import importlib
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
BATCHED_ENV = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
FLAGS = ("POLYVISION_POLYBOTS_MONUMENTS", "POLYVISION_POLYBOTS_DIPLOMACY_TECH")
_SAVED_ENV = None


def setUpModule():
    # combat mode for this module's tests only (restored afterwards, so Phase 1 tests are unaffected)
    global _SAVED_ENV
    _SAVED_ENV = dict(os.environ)
    os.environ.update(BATCHED_ENV)
    for k in FLAGS:
        os.environ.pop(k, None)


def tearDownModule():
    if _SAVED_ENV is not None:
        os.environ.clear()
        os.environ.update(_SAVED_ENV)


def _engine_ok():
    try:
        import engine_fast  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _imp(name):
    with mock.patch.dict(os.environ, BATCHED_ENV):
        return importlib.import_module(name)


def _flags(mon: bool, dip: bool) -> dict:
    return {**BATCHED_ENV, FLAGS[0]: "1" if mon else "0", FLAGS[1]: "1" if dip else "0"}


def _states(n: int = 24):
    """(turn, names) of the first states of the committed smoke traces, every few states."""
    from tools.batched import traces as T

    out = []
    for tr in T.iter_traces(T.FIXTURE_ROOT / "smoke"):
        for s in range(0, tr.n_states, max(1, tr.n_states // 6)):
            out.append(tr.turn(s))
            if len(out) >= n:
                return out
    return out


def _plant(turn, rng):
    """A copy of `turn` with built monuments on explored non-city tiles and extra move rows: a Build row of every
    monument option on tiles ruled by one of the viewer's cities (and one on an unruled tile), and a DIPLOMACY
    Research row."""
    from tools import arena_bot as ab

    names = turn.names
    P = {n: i for i, n in enumerate(names["tile_planes"])}
    MF = {n: i for i, n in enumerate(names["move_fields"])}
    kinds = {str(k): int(v) for k, v in names["kinds"].items()}
    tiles = np.array(turn.tiles, copy=True)
    imp, expl, rul = tiles[P["improvement"]], tiles[P["explored"]], tiles[P["ruling_city"]]
    free = np.flatnonzero((expl == 1) & (imp == 0))
    for k, t in zip(sorted(ab.MONUMENT_TO_BUILDING), rng.permutation(free)[:7]):
        tiles[P["improvement"], t] = k
    ruled = np.flatnonzero(rul >= 0)
    unruled = np.flatnonzero(rul < 0)
    rows = []
    width = len(names["move_fields"])
    for k in sorted(ab.MONUMENT_TO_BUILDING):
        for t in (rng.permutation(ruled)[:2].tolist() + rng.permutation(unruled)[:1].tolist()):
            r = [-1] * width
            r[MF["kind"]], r[MF["target"]], r[MF["option"]] = kinds["Build"], int(t), int(k)
            rows.append(r)
    r = [-1] * width
    r[MF["kind"]], r[MF["option"]] = kinds["Research"], 38
    rows.append(r)
    moves = np.concatenate([np.asarray(turn.moves, np.int32).reshape(-1, width), np.asarray(rows, np.int32)])
    for c in ("price",):
        if c in MF:
            moves[len(turn.moves):, MF[c]] = 5
    prev = np.concatenate([np.asarray(turn.previews, np.int16).reshape(-1, 4), np.zeros((len(rows), 4), np.int16)])
    return SimpleNamespace(game=turn.game, seat=turn.seat, size=turn.size, tiles=tiles, scalars=np.array(turn.scalars),
                           players=np.array(turn.players), tech=np.array(turn.tech), moves=moves, previews=prev,
                           names=names)


def _stack(turns):
    n = [len(t.moves) for t in turns]
    off = np.zeros(len(turns) + 1, np.int64)
    np.cumsum(n, out=off[1:])
    w = len(turns[0].names["move_fields"])
    return SimpleNamespace(
        tiles=np.stack([np.asarray(t.tiles, np.int16) for t in turns]),
        scalars=np.stack([np.asarray(t.scalars, np.int32) for t in turns]),
        players=np.stack([np.asarray(t.players, np.int64) for t in turns]),
        tech=np.stack([np.asarray(t.tech, np.int16) for t in turns]), moves_off=off,
        moves=np.concatenate([np.asarray(t.moves, np.int32).reshape(-1, w) for t in turns]),
        previews=np.concatenate([np.asarray(t.previews, np.int16).reshape(-1, 4) for t in turns]))


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


@unittest.skipUnless(_engine_ok(), "needs engine_fast")
class NewActionKernelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(55)
        cls.turns = [_plant(t, rng) for t in _states()]
        cls.tick = _stack(cls.turns)

    def _each_setting(self):
        for mon in (False, True):
            for dip in (False, True):
                with self.subTest(monuments=mon, diplomacy_tech=dip), mock.patch.dict(os.environ, _flags(mon, dip)):
                    yield mon, dip

    def test_translate_offers_the_rows_only_with_their_flag(self):
        from tools import arena_bot as ab

        names = self.turns[0].names
        MF = {n: i for i, n in enumerate(names["move_fields"])}
        build, research = int(names["kinds"]["Build"]), int(names["kinds"]["Research"])
        for mon, dip in self._each_setting():
            n_mon = n_dip = 0
            for t in self.turns:
                tr = ab.translate(t, 0)
                for i in tr.arena_index:
                    k, o = int(t.moves[i][MF["kind"]]), int(t.moves[i][MF["option"]])
                    n_mon += k == build and o in ab.MONUMENT_TO_BUILDING
                    n_dip += k == research and o == 38
            self.assertEqual(n_mon > 0, mon)
            self.assertEqual(n_dip > 0, dip)

    def test_pbx_actions_vec_equals_reference(self):
        A = _imp("pol_env.Tribes.py.batched.kernels.pbx.actions")
        names = self.turns[0].names
        for _ in self._each_setting():
            res = A.compute_arrays(self.tick.tiles, self.tick.scalars, self.tick.moves_off, self.tick.moves,
                                   np.arange(len(self.turns)), names)
            for j, t in enumerate(self.turns):
                if not res.ok[j]:
                    continue
                planes, scalars, legal, arena = A.legacy_turn(t)
                a, b = int(res.legal_off[j]), int(res.legal_off[j + 1])
                self.assertTrue(_same(res.legal_row[a:b], arena), j)
                self.assertTrue(_same(res.planes[j], np.asarray(planes, np.float32)), j)
                self.assertTrue(_same(res.scalars[j], np.asarray(scalars, np.float32)), j)
                self.assertTrue(_same(res.legal[a:b], np.asarray(legal, np.float32).reshape(-1, A.N_LEGAL)), j)
            self.assertGreater(int(res.ok.sum()), len(self.turns) // 2)

    def test_pbx_cities_vec_equals_reference(self):
        C = _imp("pol_env.Tribes.py.batched.kernels.pbx.cities")
        names = self.turns[0].names
        for _ in self._each_setting():
            res = C.compute_batch(self.tick, np.arange(len(self.turns)), names)
            for j, t in enumerate(self.turns):
                if not res.ok[j]:
                    continue
                want, tr = C.legacy_slot(t)
                arena = np.asarray(tr.arena_index, np.int64)
                rows = res.legal[res.legal_off[j]:res.legal_off[j + 1]]
                got_legal = rows[arena] if len(arena) else np.zeros((0, C.N_LEGAL), np.float32)
                self.assertTrue(_same(res.planes[j], np.asarray(want["planes"], np.float32)), j)
                self.assertTrue(_same(res.scalars[j], np.asarray(want["scalars"], np.float32)), j)
                self.assertTrue(_same(got_legal, np.asarray(want["legal"], np.float32).reshape(-1, C.N_LEGAL)), j)

    def test_catalog_tables_follow_the_flags(self):
        from tools import arena_bot as ab

        Cat = _imp("pol_env.Tribes.py.batched.kernels.catalog")
        spec_mod = _imp("pol_env.Tribes.py.batched.spec")
        from tools.batched.record_traces import COACH_ENV

        names = self.turns[0].names
        kinds = {str(k): int(v) for k, v in names["kinds"].items()}
        for mon, dip in self._each_setting():
            sp = Cat.CatalogSpec.from_env({**COACH_ENV, **_flags(mon, dip)})
            self.assertEqual((sp.monuments, sp.diplomacy_tech), (mon, dip))
            # the catalog itself does not change
            self.assertEqual(sp.fingerprint, spec_mod.EXPECTED_INTERFACE["action_catalog_fingerprint"])
            self.assertEqual(sp.action_n, spec_mod.EXPECTED_INTERFACE["action_space_n"])
            tb = Cat.tables_for(sp, names)
            fam = tb.ko_fam
            for o in ab.MONUMENT_TO_BUILDING:
                self.assertEqual(fam[kinds["Build"], o] == Cat.F["BUILD"], mon, o)
            self.assertEqual(fam[kinds["Research"], 38] == Cat.F["RESEARCH_TECH"], dip)

    def test_base_obs_building_channels_show_monuments_with_the_flag(self):
        from tools import arena_bot as ab

        B = _imp("pol_env.Tribes.py.batched.kernels.base_obs")
        T = B.gather_planes(self.tick.tiles, np.arange(len(self.turns)))
        sc = self.tick.scalars
        me, stars = sc[:, 0], sc[:, 2]   # as base_obs() reads them
        turns = np.zeros(len(self.turns), np.int64)
        for mon, dip in self._each_setting():
            cfg = B.BaseObsConfig.from_env()
            self.assertEqual(cfg.monuments, mon)
            P, _S, ok = B.compute(T, me, stars, self.tick.players, self.tick.tech, turns, cfg)
            for j, t in enumerate(self.turns):
                if not ok[j]:
                    continue
                want = np.asarray(ab.translate(t, 0, with_moves=False).obs["board"]["building"])  # [x][y]
                got = np.full(want.shape, -1)
                chans = P[j, B.CH_BLD:B.CH_BLD + len(ab.SUPPORTED_BUILDINGS)].reshape(len(ab.SUPPORTED_BUILDINGS), -1)
                for b in range(chans.shape[0]):
                    got.reshape(-1)[chans[b] > 0] = b
                np.testing.assert_array_equal(got, want, err_msg=f"slot {j}")
                shown = set(np.unique(want).tolist()) & {ab.SUPPORTED_BUILDINGS.index(n)
                                                         for n in ab.MONUMENT_TO_BUILDING.values()}
                if not mon:
                    self.assertEqual(shown, set())


class InterfaceTest(unittest.TestCase):
    def test_expected_interface_variants(self):
        sp = _imp("pol_env.Tribes.py.batched.spec")
        base = sp.EXPECTED_INTERFACE["phase1_environment_version"]
        self.assertEqual(sp.expected_interface()["phase1_environment_version"], base)
        both = sp.expected_interface(True, True)["phase1_environment_version"]
        self.assertIn("+polybots_r124_v1+monuments_v1+diplomacy_tech_v1+wrapper_rules_off", both)
        sp.assert_interface(dict(sp.EXPECTED_INTERFACE, phase1_environment_version=both))
        with self.assertRaises(ValueError):
            sp.assert_interface(dict(sp.EXPECTED_INTERFACE, phase1_environment_version=both), monuments=False)

    def test_version_and_checkpoint_interface(self):
        from pol_env.Tribes.py import polybots_env as pe
        from pol_env.Tribes.py.environment_contract import DIPLOMACY_TECH_ENV_VAR, MONUMENTS_ENV_VAR

        sp = _imp("pol_env.Tribes.py.batched.spec")
        base = sp.EXPECTED_INTERFACE["phase1_environment_version"]
        tribes = pe.tribes_base_version(base)
        both = pe.polybots_environment_version(tribes, monuments=True, diplomacy_tech=True)
        self.assertEqual(both, sp.expected_interface(True, True)["phase1_environment_version"])
        self.assertEqual(pe.polybots_environment_version(both, monuments=True, diplomacy_tech=True), both)
        self.assertEqual(pe.polybots_environment_version(both, monuments=False, diplomacy_tech=False), base)
        ci = pe.checkpoint_interface({"phase1_environment_version": both})
        self.assertEqual((ci[MONUMENTS_ENV_VAR], ci[DIPLOMACY_TECH_ENV_VAR]), ("1", "1"))
        ci = pe.checkpoint_interface({"phase1_environment_version": base})
        self.assertEqual((ci[MONUMENTS_ENV_VAR], ci[DIPLOMACY_TECH_ENV_VAR]), ("0", "0"))

    def test_init_from_keeps_the_critic_and_ppo_lists_the_flags_as_growable(self):
        from py_rl.cleanrl.cleanrl import init_from

        sp = _imp("pol_env.Tribes.py.batched.spec")
        base = sp.EXPECTED_INTERFACE["phase1_environment_version"]
        both = sp.expected_interface(True, True)["phase1_environment_version"]
        self.assertEqual(init_from._reward_version(both), init_from._reward_version(base))
        src = (REPO_ROOT / "py_rl/cleanrl/cleanrl/ppo.py").read_text()
        body = src[src.index("def _polybots_interface_from_init"):src.index("\ndef _configure_polybots_engine")]
        self.assertIn("MONUMENTS_ENV_VAR", body)
        self.assertIn("DIPLOMACY_TECH_ENV_VAR", body)

    def test_warm_start_may_add_both_flags(self):
        import contextlib
        import io

        from pol_env.Tribes.py import polybots_env as pe
        from pol_env.Tribes.py.environment_contract import DIPLOMACY_TECH_ENV_VAR, MONUMENTS_ENV_VAR

        sp = _imp("pol_env.Tribes.py.batched.spec")
        meta = {"phase1_environment_version": sp.EXPECTED_INTERFACE["phase1_environment_version"]}
        env = {MONUMENTS_ENV_VAR: "1", DIPLOMACY_TECH_ENV_VAR: "1"}
        with contextlib.redirect_stdout(io.StringIO()):
            pe.use_checkpoint_interface(meta, environ=env, growable=(MONUMENTS_ENV_VAR, DIPLOMACY_TECH_ENV_VAR))
            self.assertEqual((env[MONUMENTS_ENV_VAR], env[DIPLOMACY_TECH_ENV_VAR]), ("1", "1"))
            with self.assertRaises(SystemExit):  # an evaluator never adds them to an old checkpoint
                pe.use_checkpoint_interface(meta, environ={DIPLOMACY_TECH_ENV_VAR: "1"})

    def test_old_snapshot_never_researches_diplomacy(self):
        from pol_env.Tribes.py import polybots_env as pe

        cat = SimpleNamespace(total_size=50, id_research=lambda name: 7 if name == "DIPLOMACY" else None)
        mask = pe.diplomacy_research_mask(SimpleNamespace(_catalog=cat))
        self.assertEqual(np.flatnonzero(mask).tolist(), [7])
        snap = pe.hide_ids(SimpleNamespace(id_map=None), mask)
        ids, keep = snap.id_map(np.array([3, 7, 9]))
        np.testing.assert_array_equal(keep, [True, False, True])


    def test_opponent_kernel_credits_diplomacy_research_only_with_the_flag(self):
        """pbx opponent legal feature 0 (research of a tech the enemy is known to have) follows the reference's
        _OURS_TO_ARENA for DIPLOMACY when the flag is on (review finding, CHANGELOG 157)."""
        from pol_env.Tribes.py.batched.kernels.pbx import opponent as K

        self.assertEqual(int(K._RESEARCH_AID[38]), -1)
        self.assertEqual(int(K._RESEARCH_AID_DIPLO[38]), int(K.O._OURS_TO_ARENA["DIPLOMACY"]))
        diff = np.flatnonzero(K._RESEARCH_AID != K._RESEARCH_AID_DIPLO).tolist()
        self.assertEqual(diff, [38])

if __name__ == "__main__":
    unittest.main()
