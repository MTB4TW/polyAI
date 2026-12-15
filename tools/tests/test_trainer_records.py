"""Checkpoint sidecar records (CHANGELOG 163) and the CPU speed-limit field (CHANGELOG 164): fast unit tests."""
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from py_rl.cleanrl.cleanrl import run_config as rc_mod  # noqa: E402
from py_rl.cleanrl.cleanrl import training_records as tr  # noqa: E402
from py_rl.cleanrl.cleanrl.run_config import RunConfig  # noqa: E402

PMSET = """Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
2026-12-14 22:16:57 -0800 CPU Power notify
\tCPU_Scheduler_Limit \t= 100
\tCPU_Available_CPUs \t= 16
\tCPU_Speed_Limit \t= 54
"""


class RunConfigTest(unittest.TestCase):
    ENV = {"POLYVISION_ENGINE": "polybots", "POLYVISION_POLYBOTS_MONUMENTS": "1", "HOME": "/x",
           "POLYVISION_WANDB_API_KEY": "s3cret", "POLYVISION_HF_TOKEN": "t", "POLYVISION_DB_PASSWORD": "p",
           "POLYVISION_CLIENT_SECRET": "c", "WANDB_API_KEY": "not-polyvision"}

    def test_secret_filtering(self):
        args = SimpleNamespace(seed=1, learning_rate=2.5e-4, wandb_key="k", api_token="t", total_timesteps=10)
        rc = RunConfig.capture(args, environ=self.ENV, extra={"slots": 32, "secret_thing": 1})
        dumped = json.dumps(rc.to_dict())
        for value in ("s3cret", '"t"', '"p"', '"c"', "not-polyvision", '"k"'):
            self.assertNotIn(value, dumped)
        self.assertEqual(sorted(rc.env), ["POLYVISION_ENGINE", "POLYVISION_POLYBOTS_MONUMENTS"])
        self.assertNotIn("HOME", rc.env)
        self.assertEqual(rc.args, {"learning_rate": 2.5e-4, "seed": 1, "total_timesteps": 10})
        self.assertEqual(rc.extra, {"slots": 32})
        self.assertEqual(set(rc.skipped_secret_names),
                         {"POLYVISION_WANDB_API_KEY", "POLYVISION_HF_TOKEN", "POLYVISION_DB_PASSWORD",
                          "POLYVISION_CLIENT_SECRET", "args.wandb_key", "args.api_token", "extra.secret_thing"})

    def test_sha_stable_and_order_independent(self):
        a = RunConfig.capture({"b": 2, "a": (1, 2)}, environ={"POLYVISION_B": "1", "POLYVISION_A": "2"})
        b = RunConfig.capture({"a": [1, 2], "b": 2}, environ={"POLYVISION_A": "2", "POLYVISION_B": "1"})
        self.assertEqual(a.sha256(), b.sha256())
        self.assertEqual(a.sha256(), RunConfig.from_dict(json.loads(json.dumps(a.to_dict()))).sha256())
        c = RunConfig.capture({"a": [1, 2], "b": 3}, environ={"POLYVISION_A": "2", "POLYVISION_B": "1"})
        self.assertNotEqual(a.sha256(), c.sha256())
        self.assertEqual(rc_mod.diff(a, c), ["args.b: 2 -> 3"])
        # a pinned value: the canonical JSON (and so the hash) must not drift across versions of this module
        self.assertEqual(RunConfig.capture({}, environ={}).sha256(),
                         rc_mod.sha256_of({"version": "run_config_v1", "env": {}, "args": {}, "extra": {},
                                           "skipped_secret_names": []}))

    def test_diff_cli(self):
        with tempfile.TemporaryDirectory() as d:
            for name, env, scale in (("a", {"POLYVISION_X": "1"}, None), ("b", {"POLYVISION_X": "2"}, "0.5")):
                meta = {"action_space_n": 7}
                renv = {} if scale is None else {"POLYVISION_COMBAT_REWARD_SHAPING_SCALE": scale}
                meta.update(tr.resolved_reward_weights(renv))
                meta.update(RunConfig.capture({"seed": 1}, environ=env).sidecar_fields())
                Path(d, f"{name}.cleanrl_model.action_interface.json").write_text(json.dumps(meta))
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = rc_mod.main(["diff", os.path.join(d, "a.cleanrl_model"), os.path.join(d, "b.cleanrl_model")])
            out = buf.getvalue()
            self.assertEqual(code, 1, out)
            self.assertIn("env.POLYVISION_X: '1' -> '2'", out)
            self.assertIn("reward_weights.city:", out)  # shaping scaled by 0.5
            with redirect_stdout(io.StringIO()):
                self.assertEqual(rc_mod.main(["diff", os.path.join(d, "a.cleanrl_model"),
                                              os.path.join(d, "a.cleanrl_model.action_interface.json")]), 0)
                self.assertEqual(rc_mod.main(["show", os.path.join(d, "b.cleanrl_model")]), 0)


class RewardWeightsTest(unittest.TestCase):
    def test_hash_matches_loader_and_scale(self):
        from pol_env.Tribes.py.polybots_env import load_combat_reward_weights
        base = tr.resolved_reward_weights({})
        self.assertEqual(base["training_reward_weights"], dict(sorted(load_combat_reward_weights({}).items())))
        self.assertEqual(base["training_reward_weights_sha256"], rc_mod.sha256_of(base["training_reward_weights"]))
        self.assertEqual(base, tr.resolved_reward_weights({}))
        scaled = tr.resolved_reward_weights({"POLYVISION_COMBAT_REWARD_SHAPING_SCALE": "0.5"})
        self.assertNotEqual(scaled["training_reward_weights_sha256"], base["training_reward_weights_sha256"])
        self.assertEqual(scaled["training_reward_weights"]["win"], base["training_reward_weights"]["win"])
        self.assertEqual(scaled["training_reward_weights"]["city"], 0.5 * base["training_reward_weights"]["city"])

    def test_invalid_setting_is_recorded_not_raised(self):
        bad = tr.resolved_reward_weights({"POLYVISION_COMBAT_REWARD_WIN": "nope"})
        self.assertIn("error", bad["training_reward_weights"])


class WallClockTest(unittest.TestCase):
    def test_accumulates_across_simulated_resume(self):
        t = [100.0]
        leg1 = tr.WallClock(None, now=lambda: t[0])
        t[0] += 3600.0
        bundle = {"global_step": 5, **leg1.bundle_fields()}  # what save_resume_bundle(records=...) stores
        self.assertAlmostEqual(leg1.sidecar_fields()["training_wallclock_seconds"], 3600.0)
        started = leg1.started_at
        t[0] = 9_000_000.0  # a later process (monotonic clock unrelated to the first leg's)
        leg2 = tr.WallClock(bundle, now=lambda: t[0])
        t[0] += 60.0
        self.assertAlmostEqual(leg2.seconds(), 3660.0)
        self.assertEqual(leg2.sidecar_fields()["training_started_at"], started)
        self.assertAlmostEqual(tr.WallClock({}, now=lambda: 0.0).seconds(), 0.0)  # an older bundle

    def test_bundle_round_trip_and_compare_skip(self):
        import torch
        from py_rl.cleanrl.cleanrl import resume as resume_lib
        from tools.batched.train_equivalence import RESUME_SKIP, SIDECAR_SKIP
        with tempfile.TemporaryDirectory() as d:
            ckpt = os.path.join(d, "model_checkpoint_8.cleanrl_model")
            opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(2))])
            w = tr.WallClock(None)
            resume_lib.save_resume_bundle(ckpt, global_step=8, iteration=1, optimizer=opt, args=SimpleNamespace(a=1),
                                          records=w.bundle_fields())
            state = resume_lib.load_resume_bundle(ckpt)
            self.assertIn("training_wallclock_seconds", state)
            self.assertEqual(tr.WallClock(state).started_at, w.started_at)
            self.assertTrue(set(w.bundle_fields()) <= RESUME_SKIP)
            self.assertEqual(set(tr.VOLATILE_SIDECAR_KEYS), SIDECAR_SKIP)


class CpuSpeedLimitTest(unittest.TestCase):
    def test_parser(self):
        self.assertEqual(tr.parse_cpu_speed_limit(PMSET), 54)
        self.assertEqual(tr.parse_cpu_speed_limit("CPU_Speed_Limit=100"), 100)
        self.assertIsNone(tr.parse_cpu_speed_limit("Note: nothing here"))
        self.assertIsNone(tr.parse_cpu_speed_limit(""))

    def test_bench_combined_uses_shared_parser(self):
        import re
        from tools.batched import bench_combined
        line = "[RAGGED] it=2 ... recompute_max=1.0e-07 wait_s=0.100 overlap_s=0.200 lag=1 cpu_limit=54"
        m = bench_combined.RAG_ASYNC_RE.search(line)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(2), "0.200")
        self.assertTrue(re.search(r"cpu_limit", line))

    def test_monitor_never_blocks(self):
        gate = threading.Event()

        def hung():
            gate.wait(5)
            return 77
        m = tr.CpuSpeedLimitMonitor(interval=0.01, sampler=hung, enabled=True).start()
        t0 = time.perf_counter()
        self.assertIsNone(m.latest)
        self.assertEqual(m.suffix(), "")
        self.assertLess(time.perf_counter() - t0, 0.1)
        gate.set()
        for _ in range(200):
            if m.latest is not None:
                break
            time.sleep(0.01)
        m.stop()
        self.assertEqual(m.latest, 77)
        self.assertEqual(m.suffix(), " cpu_limit=77")

    def test_disabled_off_macos(self):
        m = tr.CpuSpeedLimitMonitor(enabled=False).start()
        self.assertIsNone(m._thread)
        self.assertEqual(m.suffix(), "")


if __name__ == "__main__":
    unittest.main()
