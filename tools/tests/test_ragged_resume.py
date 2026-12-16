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

    def test_decoupled_and_vtrace_options_are_recorded_and_reported(self):
        from py_rl.cleanrl.cleanrl import resume as R

        vt = dict(OPTS, rollout_queue=2, vtrace=True, vtrace_rho_bar=1.0, vtrace_c_bar=0.5, vtrace_ratio="target")
        saved = R.batched_resume_opts(vt)
        for k in ("rollout_queue", "vtrace", "vtrace_rho_bar", "vtrace_c_bar", "vtrace_ratio"):
            self.assertIn(k, saved)
        self.assertEqual(R.check_batched_resume_args(saved, vt), [])
        notes = R.check_batched_resume_args(saved, dict(vt, vtrace_c_bar=1.0))
        self.assertEqual(len(notes), 1, notes)
        self.assertIn("training objective", notes[0])
        # turning V-trace or the queue on across a resume is reported although the old bundle has no such key
        plain = R.batched_resume_opts(OPTS)
        notes = R.check_batched_resume_args(plain, vt)
        self.assertEqual(sorted(n.split(":")[0] for n in notes),
                         ["rollout_queue", "vtrace", "vtrace_c_bar", "vtrace_ratio", "vtrace_rho_bar"], notes)
        self.assertTrue(all("training objective" in n for n in notes if n.startswith("vtrace")), notes)
        self.assertIn("informational", [n for n in notes if n.startswith("rollout_queue")][0])
        self.assertEqual(R.check_batched_resume_args(saved, dict(vt)), [])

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

    def test_state_is_cached_at_the_end_of_collect(self):
        # a SIGTERM save calls state() from the signal handler, possibly mid-collect: it must return the counters
        # cached at the end of the last reset/collect (not the mid-collect ones, not by talking to the shards)
        try:
            from pol_env.Tribes.py.batched.scheduler import ShardedRaggedScheduler
        except ImportError as e:
            self.skipTest(str(e))

        class _NoTalk:
            def send(self, _m):
                raise AssertionError("state() must not talk to a shard (a tick reply may be in flight)")

            def recv(self):
                raise AssertionError("state() must not talk to a shard")

        sched = ShardedRaggedScheduler.__new__(ShardedRaggedScheduler)
        sched._pipes, sched.S, sched._state_cache = [_NoTalk(), _NoTalk()], 2, None
        with self.assertRaises(RuntimeError):
            sched.state()
        sched._state_cache = {"episode": np.array([2, 3, 4, 5]), "decision": np.array([0, 1, 2, 3])}
        st = sched.state()
        self.assertEqual(st["episode"].tolist(), [2, 3, 4, 5])
        st["episode"][0] = 99  # a copy
        self.assertEqual(sched.state()["episode"].tolist(), [2, 3, 4, 5])


class BatchedResumeRowsDefaultTest(unittest.TestCase):
    def test_derived_rows_per_rollout_is_recorded(self):
        # ppo_ragged records the derived rows_per_rollout (num_envs * num_steps), so resuming with the explicit
        # flag equal to the default is accepted
        from py_rl.cleanrl.cleanrl import resume as R

        saved = R.batched_resume_opts(dict(OPTS, rows_per_rollout=128))
        self.assertEqual(R.check_batched_resume_args(saved, dict(OPTS, rows_per_rollout=128)), [])


if __name__ == "__main__":
    unittest.main()
