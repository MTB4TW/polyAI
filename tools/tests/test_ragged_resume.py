"""Resume support under the ragged scheduler (batched-pipeline M3 follow-up): resume.py's batched structural
arguments and the scheduler's resume state. No JVM needed (the end-to-end resume run is in test_ragged_trainer.py).
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

OPTS = {"scheduler": "ragged", "slots": 8, "rows_per_rollout": 128, "rng": "counter", "shards": 1,
        "kernels": "all=legacy", "champion_batch": "exact", "snapshot_batch": "batch1", "snapshot_pool": False,
        "engine_workers": 1, "minibatch": "ceil", "update_rows": 0, "observe_min": 0.0, "per_row": False}


class BatchedResumeArgsTest(unittest.TestCase):
    def test_opts_round_trip_and_informational(self):
        from py_rl.cleanrl.cleanrl import resume as R

        saved = R.batched_resume_opts(OPTS)
        self.assertEqual(saved["scheduler"], "ragged")
        self.assertEqual(R.check_batched_resume_args(saved, OPTS), [])
        # shards, kernels, update padding: scheduling only, reported
        now = dict(OPTS, shards=2, kernels="all=vec", update_rows=136)
        notes = R.check_batched_resume_args(saved, now)
        self.assertEqual(len(notes), 3, notes)
        self.assertTrue(all("informational" in n for n in notes))

    def test_structural_differences_are_refused(self):
        from py_rl.cleanrl.cleanrl import resume as R

        saved = R.batched_resume_opts(OPTS)
        for k, v in (("slots", 16), ("rows_per_rollout", 256), ("rng", "legacy"), ("scheduler", "lockstep")):
            with self.assertRaises(SystemExit, msg=k):
                R.check_batched_resume_args(saved, dict(OPTS, **{k: v}))

    def test_bundle_without_batched_options(self):
        from py_rl.cleanrl.cleanrl import resume as R

        with self.assertRaises(SystemExit):  # a ppo.py / lockstep bundle cannot be resumed by the ragged loop
            R.check_batched_resume_args(None, OPTS)
        self.assertEqual(R.check_batched_resume_args(None, {"scheduler": "lockstep"}), [])


class RaggedSchedulerStateTest(unittest.TestCase):
    def test_load_state_gives_fresh_episode_counters(self):
        try:
            from pol_env.Tribes.py.batched.scheduler import RaggedScheduler, _RaggedSlots
        except ImportError as e:  # the batched package needs the combat env variables
            self.skipTest(str(e))
        import gymnasium as gym

        slot = SimpleNamespace(observation_space=gym.spaces.Box(-1, 1, (4,), np.float32),
                               action_space=gym.spaces.Discrete(3), privileged_obs=False)
        machine = SimpleNamespace(G=3, slots=[slot] * 3, observer=None)
        sched = RaggedScheduler(machine, feat_dim=2)
        # a resumed run starts every slot's next game with the episode counter after the saved one
        sched.load_state({"episode": [4, 0, 7], "decision": [3, 9, 1]})
        def driver(i, seed, options):  # no engine needed: every slot waits at a learner decision
            while True:
                yield ("learner",)

        sched.core._driver = driver
        sched.reset(seed=30000)
        self.assertEqual(sched.state()["episode"].tolist(), [5, 1, 8])
        self.assertEqual(sched.state()["decision"].tolist(), [0, 0, 0])
        # a later reset (no load_state) keeps the counters (they only advance)
        sched.reset(seed=30001)
        self.assertEqual(sched.state()["episode"].tolist(), [5, 1, 8])
        self.assertIsInstance(sched.core, _RaggedSlots)


if __name__ == "__main__":
    unittest.main()
