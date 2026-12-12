"""T1 with the M5h opponent modes (docs/batched-pipeline/m5h-opponents.md): ppo.py (async) vs ppo_batched.py with
batched exact opponents, bitwise (checkpoints, resume bundle, sidecar, scalars), via
tools/tests/test_train_equivalence_batched.py's harness.

- league on, snapshot only: the allfeat 1M snapshot as the only league opponent (simple and scripted prob 0, no self
  snapshots, no league seat swap), so the unseeded legacy league rng cannot change any game; the batched side runs
  `--snapshot-batch stacked --snapshot-pool` (with legacy and with all=vec kernels);
- champion: `--champion-batch pairsafe` (champion_slots + champion_fast, the one-GEMM trunk) against
  champion_polybots:sample, together with the stacked snapshot flags (unused there: no league).

Opt-in like the base file: POLYVISION_RUN_BATCHED_EQUIV=1, JDK 11 on PATH, runs/init/allfeat_1m present; the
champion variant needs KEVINZ_CHAMPION_WEIGHTS.
"""
import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.tests import test_train_equivalence_batched as base  # noqa: E402  (module import: not re-collected)

INIT, RUN = base.INIT, base.RUN

STACKED = "--snapshot-batch=stacked --snapshot-pool"


def league_env() -> dict:
    return {"POLYVISION_COMBAT_LEAGUE": "1", "POLYVISION_COMBAT_LEAGUE_GLOB": str(INIT),
            "POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB": "0", "POLYVISION_COMBAT_LEAGUE_MAX_SNAPSHOTS": "1",
            "POLYVISION_COMBAT_LEAGUE_SWAP_PROB": "0", "POLYVISION_COMBAT_LEAGUE_SELF": "0"}


@unittest.skipUnless(RUN and INIT.exists(), "opt-in: POLYVISION_RUN_BATCHED_EQUIV=1 and the allfeat 1M checkpoint")
class M5hTrainEquivalenceTest(unittest.TestCase):
    _equiv = base.BatchedTrainEquivalenceTest._equiv
    _check_kernels_ran = base.BatchedTrainEquivalenceTest._check_kernels_ran

    # 20-turn games: the snapshot (allfeat 1M) was trained at horizon 20, and the base test's 4-turn games change
    # phase1_environment_version, so the league would reject the snapshot and never play it (these tests were
    # vacuous before; docs/batched-pipeline/benchmark.md). Longer runs to finish MIN_GAMES 20-turn games.
    LEAGUE_ARGS = ["--async-update", "--total-timesteps", "1536"]

    def test_t1_league_snapshot_stacked(self):
        self._equiv(self.LEAGUE_ARGS, batched_args=STACKED, env=dict(league_env(), POLYVISION_MAX_TURNS="20"))

    def test_t1_league_snapshot_stacked_vec_kernels(self):
        self._equiv(self.LEAGUE_ARGS, batched_args=STACKED, env=dict(league_env(), POLYVISION_MAX_TURNS="20"),
                    kernels="all=vec")

    @unittest.skipUnless(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"), "champion weights not set")
    def test_t1_champion_pairsafe_m5h(self):
        self._equiv(["--async-update"], batched_args=f"--champion-batch=pairsafe {STACKED}",
                    env={"POLYVISION_POLYBOTS_OPPONENT": "champion_polybots:sample"}, kernels="all=vec")


if __name__ == "__main__":
    unittest.main()
