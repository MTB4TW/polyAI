"""L1 (batched-pipeline plan, M2): the slot machine on one shared engine Batch reproduces legacy games exactly.

All games of a trace set run at once, one per slot of ONE EngineBatch, in lockstep (one batched engine step per
round), with each trace's learner actions, opponent (rush, champion, champion:sample, league snapshot), seat,
seed, config overrides and fault injection. Every engine decision of both seats (seat, row, source), every learner
row (reward, done flags, outcome, turn_count, decisions_this_turn, counters), every observation point (obs, ids,
feats, id_to_raw, arena index, valid.any), every returned privileged obs, end_info and episode_info must be equal
(bitwise for floats). See tools/batched/slot_replay.py.

- smoke: the committed fixture (8 games, all opponent kinds x both seats);
- edge: runs/positions/batched/edge (16 games: the per-turn cap, decision / turn limits for both seats, games the
  opponent ends, economy play, and the E8 cases: the auto-EndTurn carry-over of decisions_this_turn and the
  `:1585` break); skipped if not recorded;
- POLYVISION_BATCHED_L1_SETS="full" (space separated) adds more recorded sets; POLYVISION_BATCHED_L1_LIVE=N records
  N fresh legacy games (seeds >= 31000) and replays them.

Needs engine_fast, JDK 11 on PATH and POLYVISION_RUN_JAVA_TESTS=1; champion games need KEVINZ_CHAMPION_WEIGHTS
(skipped without).

    POLYVISION_RUN_JAVA_TESTS=1 POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots \\
        .venv/bin/python -m pytest pol_env/Tribes/py/tests/test_batched_slot_machine.py
"""

import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
FIXTURE_SMOKE = Path(__file__).resolve().parent / "data/batched/smoke"


def _engine_ok():
    try:
        import engine_fast
        return int(getattr(engine_fast, "RULES", 0)) == 124
    except ImportError:
        return False


class OraclePinTest(unittest.TestCase):
    """SlotEnv re-expresses four PolybotsCombatEnv methods line for line, and the L1 fixtures were recorded from
    the oracle as it was then: a later oracle change would leave those replays green. The pin catches it."""

    def test_reexpressed_oracle_methods_are_unchanged(self):
        saved = dict(os.environ)
        os.environ.update(POLYVISION_COMBAT_MODE="1", POLYVISION_ENGINE="polybots")
        try:
            from pol_env.Tribes.py.batched import slot_machine as SM
            now = SM.oracle_source_hashes()
        finally:
            os.environ.clear()
            os.environ.update(saved)
        changed = sorted(m for m in SM.ORACLE_METHODS if now[m] != SM.ORACLE_SOURCE_SHA256[m])
        self.assertEqual(changed, [], "PolybotsCombatEnv methods changed since SlotEnv was derived: re-derive "
                                      "slot_machine.SlotEnv's generators, re-record the L1 traces, then update "
                                      f"ORACLE_SOURCE_SHA256 to {now}")

    def test_reset_gen_redraws_a_refused_start_like_the_oracle(self):
        """CHANGELOG 224: SlotEnv.reset_gen shares the oracle's attempt bound and refusal note."""
        import inspect

        saved = dict(os.environ)
        os.environ.update(POLYVISION_COMBAT_MODE="1", POLYVISION_ENGINE="polybots")
        try:
            from pol_env.Tribes.py.batched import slot_machine as SM
            cls = SM.slot_env_class()
        finally:
            os.environ.clear()
            os.environ.update(saved)
        for method in (cls.reset_gen, cls.__mro__[1].reset):
            src = inspect.getsource(method)
            self.assertIn("self.RESET_ATTEMPTS", src)
            self.assertIn("self._note_refused_start(map_seed, attempt)", src)
        self.assertEqual(cls.RESET_ATTEMPTS, 25)


@unittest.skipUnless(RUN_JAVA and _engine_ok(), "needs engine_fast, the JVM and POLYVISION_RUN_JAVA_TESTS=1")
class SlotMachineL1Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._environ = dict(os.environ)
        cls._cwd = os.getcwd()
        os.environ.update(POLYVISION_COMBAT_MODE="1", POLYVISION_ENGINE="polybots")
        from tools.batched import slot_replay as S
        from tools.batched import traces as T

        cls.S, cls.T = S, T
        cls.have_champion = S.setup_coach_process()
        cls.sr = S.SlotReplay(24)

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls._environ)
        os.chdir(cls._cwd)

    def _replay(self, traces):
        rep = self.S.replay_traces(traces, have_champion=self.have_champion, sr=self.sr)
        self.assertTrue(rep.ok, str(rep))
        return rep

    def test_smoke_fixture_exact(self):
        traces = list(self.T.iter_traces(FIXTURE_SMOKE))
        self.assertEqual(len(traces), 8)
        rep = self._replay(traces)
        self.assertEqual(rep.traces + len(rep.skipped), 8)
        # every learner row, play and observation point was compared
        self.assertGreater(rep.checked, 1000)

    def test_edge_traces_exact_including_e8(self):
        from tools.batched.record_traces import edge_case_reached

        root = self.T.TRACE_ROOT / "edge"
        if not root.exists():
            self.skipTest("runs/positions/batched/edge not recorded (tools/batched/record_traces.py --set edge)")
        traces = list(self.T.iter_traces(root))
        tags = {t.meta.get("tag") for t in traces}
        for tag in ("small_cap_carry_seat1", "small_cap_carry_seat2", "turn_limit_break_seat1",
                    "turn_limit_break_snapshot_seat1", "decision_cap_seat1", "decision_cap_seat2",
                    "opponent_ends_seat1", "opponent_ends_seat2"):
            self.assertIn(tag, tags)
        for t in traces:
            self.assertTrue(edge_case_reached(t), t.meta.get("tag"))
        self._replay(traces)

    def test_more_sets_and_live(self):
        sets = os.environ.get("POLYVISION_BATCHED_L1_SETS", "").split()
        live = int(os.environ.get("POLYVISION_BATCHED_L1_LIVE", "0") or 0)
        if not sets and not live:
            self.skipTest("set POLYVISION_BATCHED_L1_SETS / POLYVISION_BATCHED_L1_LIVE for the long L1 runs")
        traces = [t for s in sets for t in self.T.iter_traces(s)]
        if live:
            traces += self.S.record_live(self.S.live_specs(live))
            self.S.setup_coach_process()
        self._replay(traces)

    def test_negative_control_detects_a_change(self):
        traces = list(self.T.iter_traces(FIXTURE_SMOKE))[:2]
        t = traces[0]
        t.data["k_reward"] = t["k_reward"].copy()
        t.data["k_reward"][3] = np.nextafter(t["k_reward"][3], np.inf)
        rep = self.S.replay_traces(traces, have_champion=self.have_champion, sr=self.sr)
        self.assertFalse(rep.ok)
        self.assertIn("k_reward", rep.mismatches[0])

    def test_slots_share_one_engine_batch_and_step_together(self):
        traces = list(self.T.iter_traces(FIXTURE_SMOKE))
        m = self.sr.machine
        before = dict(m.stats)
        self._replay(traces)
        plays = m.stats["plays"] - before["plays"]
        steps = m.stats["engine_steps"] - before["engine_steps"]
        self.assertGreater(plays, 1.5 * steps)  # many slots' decisions per engine step
        envs = [m.slots[i] for i in range(8)]
        self.assertTrue(all(e.game.engine_batch is m.eb for e in envs))
        self.assertEqual(len({id(e.encoder) for e in envs}), 8)  # one encoder copy per slot

    def test_legacy_kernels_reproduce_the_slot_encoding(self):
        from pol_env.Tribes.py.batched import spec
        from pol_env.Tribes.py.batched.kernels import COMPONENTS, KernelOut, KernelSet, TickContext, STATS
        from pol_env.Tribes.py.batched.kernels import legacy  # noqa: F401  (registers)

        traces = list(self.T.iter_traces(FIXTURE_SMOKE))[:4]
        self._replay(traces)  # leaves each slot at its last observation point
        sel = np.arange(4, dtype=np.int64)
        m = self.sr.machine
        ks = KernelSet.from_flag("all=legacy")
        ctx = TickContext(tick=m.eb.fetch(), games=m.slots)
        out = KernelOut.for_selection(m.G, sel)
        ks.run("catalog", ctx, sel, out)
        legal = out.extras["legal"]
        ctx.legal = legal
        R = int(legal.offsets[-1])
        out.obs = np.full((4, spec.OBS_DIM), np.nan, np.float32)
        out.feats = np.full((R, spec.LEGAL_FEAT_DIM), np.nan, np.float32)
        out.priv = np.full((4, spec.OBS_DIM), np.nan, np.float32)
        for c in COMPONENTS:
            if c.startswith("pbx.") or c in ("base_obs", "legal_features", "privileged"):
                ks.run(c, ctx, sel, out)
        for r, slot in enumerate(sel):
            env = m.slots[slot]
            n = int(env._enc.valid.sum())
            self.assertTrue(np.array_equal(out.obs[r].view(np.uint32), env._enc.vec.view(np.uint32)))  # full cover
            a, b = int(legal.offsets[r]), int(legal.offsets[r + 1])
            self.assertEqual(b - a, n)
            self.assertTrue(np.array_equal(out.feats[a:b].view(np.uint32), env._enc.feats[:n].view(np.uint32)))
            self.assertTrue(np.array_equal(legal.gid[a:b], env._enc.ids[:n].astype(np.int32)))
        self.assertEqual(STATS["base_obs"]["fallback"], 0)

    def test_legacy_rng_state_round_trip(self):
        from pol_env.Tribes.py.batched.rng import LegacyRng

        m = self.sr.machine
        rng = LegacyRng(30000, m.G).attach(m.slots)
        st = rng.state()
        a = [e._rng.random() for e in m.slots]
        rng.load(st)
        b = [e._rng.random() for e in m.slots]
        self.assertEqual(a, b)
        self.assertEqual(rng.env_seed(3), 30003)
        self.assertEqual(rng.league_rng(2).random(), LegacyRng(30000, m.G).league_rng(2).random())


if __name__ == "__main__":
    unittest.main()
