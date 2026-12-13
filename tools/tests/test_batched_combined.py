"""Combined gates (docs/batched-pipeline/benchmark.md): every batched switch on at once.

The "all-on" configuration: `--kernels all=vec`, `--champion-batch pairsafe`, `--snapshot-batch stacked`,
`--snapshot-pool` and POLYVISION_FAST_ENCODER_EXTRA=1, under the lockstep scheduler and the ragged scheduler, with 1
and 2 shards. Each piece was gated alone before; these tests gate them together.

- L3 (`tools/batched/opponents_parity.py`): the lockstep batched vector env, all-on, against AsyncVectorEnv over
  legacy envs, step by step (obs, rewards, flags, whole info dict, global RNG leak check), coach league mix and the
  fixed champion:sample opponent with privileged rows through shared memory, 1 and 2 shards.
- T1 (`tools/batched/train_equivalence_batched.py`): ppo.py (async) vs ppo_batched.py all-on, bitwise
  (checkpoints, resume bundle, sidecar, scalars), with the snapshot-only league (the M5h T1 setting) and with the
  champion:sample opponent, 1 and 2 shards.
- T3 (`tools/batched/ragged_invariance.py`): the ragged scheduler all-on gives, per slot, the same learner rows as
  lockstep in the reference configuration (legacy kernels, exact champion, batch-1 snapshots, no pool), league mix
  and champion, 1 and 2 shards.

Opt-in. L3 and T3 need POLYVISION_RUN_JAVA_TESTS=1, JDK 11 on PATH, engine_fast, KEVINZ_CHAMPION_WEIGHTS and the
allfeat 1M checkpoint; T1 needs POLYVISION_RUN_BATCHED_EQUIV=1 as well (two short training runs per test).
POLYVISION_COMBAT_MODE=1 / POLYVISION_ENGINE=polybots must be set by the caller (tools/batched/run_suite.sh does).
The environment is set per test and restored afterwards (nothing changes at import time).
"""
import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.tests import test_train_equivalence_batched as _t1base  # noqa: E402  (module import: not re-collected)

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
RUN_EQUIV = os.environ.get("POLYVISION_RUN_BATCHED_EQUIV") == "1"
CHAMPION = bool(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"))
INIT = REPO / "runs" / "init" / "allfeat_1m" / "model_checkpoint_1000000.cleanrl_model"
COMBAT = os.environ.get("POLYVISION_COMBAT_MODE") == "1" and os.environ.get("POLYVISION_ENGINE") == "polybots"

ALL_ON_FLAGS = "--champion-batch=pairsafe --snapshot-batch=stacked --snapshot-pool"
ALL_ON_OPP = {"champion_batch": "pairsafe", "snapshot_batch": "stacked", "snapshot_pool": True}
FE = {"POLYVISION_FAST_ENCODER_EXTRA": "1"}


def _engine_ok():
    try:
        import engine_fast
        return int(getattr(engine_fast, "RULES", 0)) == 124
    except ImportError:
        return False


class _EnvRestore(unittest.TestCase):
    def setUp(self):
        self._environ = dict(os.environ)
        self._cwd = os.getcwd()
        os.environ.update(FE)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._environ)
        os.chdir(self._cwd)

    def _no_fallbacks(self, reports, where):
        reports = [r for r in reports if r is not None]
        self.assertTrue(reports, where)
        for rep in reports:
            self.assertTrue(rep.get("vec"), where)
            fb = rep["fallback"] if "fallback" in rep and isinstance(rep["fallback"], dict) else None
            if fb is not None:
                self.assertGreater(sum(v["slots"] for v in fb.values()), 0, where)
                self.assertEqual(sum(v["fallback"] for v in fb.values()), 0, where)
            else:
                self.assertGreater(rep["component_slots"], 0, where)
                self.assertEqual(rep["fallbacks"], 0, where)


@unittest.skipUnless(RUN_JAVA and COMBAT and CHAMPION and _engine_ok() and INIT.exists(),
                     "needs POLYVISION_RUN_JAVA_TESTS=1, combat mode, engine_fast, champion weights, allfeat 1M")
class CombinedL3Test(_EnvRestore):
    """Lockstep all-on vs legacy envs, step by step."""

    def _l3(self, config, shards, steps=150):
        from tools.batched import opponents_parity as OP
        os.environ["POLYVISION_BATCHED_KERNELS"] = "all=vec"
        r = OP.run(config, 8, steps, {"champion": "pairsafe", "snapshot": "stacked"}, True, shards=shards)
        stats = r.pop("batched_stats", [])
        self.assertIsNone(r["mismatch"], r)
        self.assertIsNone(r.get("rng_leak"), r)
        self.assertGreaterEqual(r["episodes"], 20, r)
        self.assertEqual(len(stats), shards, r)
        self._no_fallbacks([st.get("kernels") for st in stats], r)
        paths = r["opponent_paths"] if shards > 1 else [r["opponent_paths"]]
        states = sum(int((p or {}).get("champion_slots", {}).get("states", 0)) for p in paths)
        self.assertGreater(states, 0, f"pairsafe never ran: {paths}")
        if config == "league":
            dec = sum(int((p or {}).get("snapshot_stacked" if shards == 1 else "snapshot_pool", {})
                          .get("decisions", 0)) for p in paths)
            self.assertGreater(dec, 0, f"stacked snapshots never ran: {paths}")
        return r

    def test_league_one_shard(self):
        self._l3("league", 1)

    def test_league_two_shards(self):
        self._l3("league", 2)

    def test_champion_shm_one_shard(self):
        self._l3("champion_shm", 1)

    def test_champion_shm_two_shards(self):
        self._l3("champion_shm", 2)


@unittest.skipUnless(RUN_JAVA and COMBAT and CHAMPION and _engine_ok() and INIT.exists(),
                     "needs POLYVISION_RUN_JAVA_TESTS=1, combat mode, engine_fast, champion weights, allfeat 1M")
class CombinedRaggedT3Test(_EnvRestore):
    """Ragged all-on == lockstep in the reference configuration, per slot."""

    def _t3(self, config, shards, min_gae):
        from tools.batched import ragged_invariance as RI
        r = RI.run(config, n=6, rows=150, rollouts=3, verbose=False, kernels="all=vec", shards=shards,
                   lock_kernels="all=legacy", opp=dict(ALL_ON_OPP), lock_opp={})
        self.assertIsNone(r["mismatch"], r)
        self.assertGreaterEqual(r["compared"], 400, r)
        self.assertGreaterEqual(r["gae_rows_checked"], min_gae, r)
        self.assertGreater(r["ragged_stats"]["drain_ticks"], 0, r)
        reps = r["ragged_kernel_report"] if shards > 1 else [r["ragged_kernel_report"]]
        self._no_fallbacks(reps, r)
        self.assertFalse(r["lock_kernel_report"] and r["lock_kernel_report"].get("vec"), r)
        # the batched opponent paths really ran on the ragged side: in-process counters with 1 shard (the reference
        # lockstep side uses exact / batch-1 modes, so it adds nothing to these two), the shard processes' with 2
        paths = [r["opponent_paths"]] if shards == 1 else list(r["ragged_shard_opponent_paths"] or [])
        self.assertEqual(len(paths), shards, r)
        states = sum(int((p or {}).get("champion_slots", {}).get("states", 0)) for p in paths)
        self.assertGreater(states, 0, f"pairsafe never ran: {paths}")
        if config == "league":
            dec = sum(int((p or {}).get("snapshot_pool", {}).get("decisions", 0)) for p in paths)
            self.assertGreater(dec, 0, f"stacked snapshots never ran: {paths}")
        return r

    def test_league_one_shard(self):
        self._t3("league", 1, 20)

    def test_league_two_shards(self):
        self._t3("league", 2, 20)

    def test_champion_one_shard(self):
        self._t3("champion", 1, 100)

    def test_champion_two_shards(self):
        self._t3("champion", 2, 100)


@unittest.skipUnless(RUN_EQUIV and CHAMPION and INIT.exists(),
                     "opt-in: POLYVISION_RUN_BATCHED_EQUIV=1, champion weights and the allfeat 1M checkpoint")
class CombinedLockstepT1Test(_EnvRestore):
    """ppo.py (async) vs ppo_batched.py all-on, bitwise."""

    _equiv = _t1base.BatchedTrainEquivalenceTest._equiv
    _want_paths = ()   # set per test: which batched opponent paths must have run in the candidate

    def _check_kernels_ran(self, stdout, batched_args):
        """The base check (every slot on the kernel pipeline, 0 fallbacks), plus: the batched opponent paths ran in
        every candidate process ([BATCHED] opponent paths, one line per shard, printed at env close)."""
        import re
        _t1base.BatchedTrainEquivalenceTest._check_kernels_ran(self, stdout, batched_args)
        log = Path(re.search(r"\[EQUIV\] candidate log: (.+)", stdout).group(1).strip()).read_text()
        shards = int((re.search(r"--shards=(\d+)", batched_args or "") or [None, 1])[1])
        lines = re.findall(r"\[BATCHED\] opponent paths: champion_states=(\d+) stacked_snapshot_decisions=(\d+)", log)
        self.assertEqual(len(lines), shards, log[-3000:])
        champ = sum(int(c) for c, _ in lines)
        stacked = sum(int(d) for _, d in lines)
        if "pairsafe" in self._want_paths:
            self.assertGreater(champ, 0, f"pairsafe never ran: {lines}")
        if "stacked" in self._want_paths:
            self.assertGreater(stacked, 0, f"stacked snapshots never ran: {lines}")

    # The league tests need 20-turn games: the snapshot (allfeat 1M) was trained at horizon 20, and the base test's
    # 4-turn games change phase1_environment_version, so the league rejects the snapshot as incompatible and no
    # snapshot game is ever played (the stacked path would then be vacuous). 20-turn games need a longer run to
    # finish MIN_GAMES games.
    LEAGUE_ARGS = ["--async-update", "--total-timesteps", "1536"]

    def _league(self):
        from tools.tests.test_train_equivalence_m5h import league_env
        return dict(league_env(), POLYVISION_MAX_TURNS="20", **FE)

    def test_t1_league_snapshot_all_on(self):
        self._want_paths = ("stacked",)
        self._equiv(self.LEAGUE_ARGS, batched_args=ALL_ON_FLAGS, env=self._league(), kernels="all=vec")

    def test_t1_league_snapshot_all_on_two_shards(self):
        self._want_paths = ("stacked",)
        self._equiv(self.LEAGUE_ARGS, batched_args=f"--shards=2 {ALL_ON_FLAGS}", env=self._league(),
                    kernels="all=vec")

    def test_t1_champion_all_on(self):
        self._want_paths = ("pairsafe",)
        self._equiv(["--async-update"], batched_args=ALL_ON_FLAGS, kernels="all=vec",
                    env=dict(FE, POLYVISION_POLYBOTS_OPPONENT="champion_polybots:sample"))

    def test_t1_champion_all_on_two_shards(self):
        self._want_paths = ("pairsafe",)
        self._equiv(["--async-update"], batched_args=f"--shards=2 {ALL_ON_FLAGS}", kernels="all=vec",
                    env=dict(FE, POLYVISION_POLYBOTS_OPPONENT="champion_polybots:sample"))


if __name__ == "__main__":
    unittest.main()
