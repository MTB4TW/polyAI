"""The three opt-in ideas together (CHANGELOG 148): pipelined inference (--ragged-pipeline, 144), the decoupled learner
with V-trace (--rollout-queue, --vtrace, 146/147) and the all-on batched paths whose opponents are exact on Linux
(145), on one ragged run against champion_polybots:sample.

Gate (opt-in like tools/tests/test_ragged_decoupled.py: POLYVISION_RUN_BATCHED_EQUIV=1, JDK 11 on PATH,
runs/init/allfeat_1m and KEVINZ_CHAMPION_WEIGHTS; about 3 minutes), all under POLYVISION_RAGGED_SHARD_BARRIER=1:
- `--shards 2 --ragged-pipeline 2` + all-on + `--async-update --rollout-queue 2 --vtrace`, threaded, is bitwise equal
  to the same flags with `--shards 4` (the pipeline's trainer gate, now with the decoupled learner on): only the
  recorded shards / pipeline options differ.
- The same pipelined run is bitwise equal to its serial reference (POLYVISION_RAGGED_ASYNC_SERIAL=1): the decoupled
  schedule stays exact when the rollouts come from lanes.
- The run really used each idea: lag reaches 2, V-trace's log rho is non-zero once the lag is, the champion pairsafe
  path and the vec kernels ran in both shard processes with no kernel fallback, and the sidecar records the pipeline,
  the queue and V-trace.
"""
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.tests.test_ragged_async import (ALL_ON, CHAMPION, FE, INIT, PATHS_LINE, RUN, _args,  # noqa: E402
                                           _cmd, _environ, _run_dir)

LAG = re.compile(r"\[RAGGED\] it=(\d+) .* lag=(\d+)")
_ALLOWED = re.compile(r"(\bshards\b|\bpipeline\b)")
FLAGS = ["--rollout-queue", "2", "--vtrace"]


@unittest.skipUnless(RUN and INIT.exists() and CHAMPION,
                     "opt-in: POLYVISION_RUN_BATCHED_EQUIV=1, the allfeat 1M checkpoint and KEVINZ_CHAMPION_WEIGHTS")
class RaggedIdeasCombinedGateTest(unittest.TestCase):
    def _train(self, cwd, name, batched, env, serial=False, args=None):
        p = subprocess.run(_cmd(name, batched, args, extra=FLAGS), cwd=cwd, env=_environ(env, serial),
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        self.assertNotIn("Traceback", p.stdout + p.stderr)
        run_dir = _run_dir(cwd, name)
        self.assertIsNotNone(run_dir, p.stdout[-2000:])
        return p.stdout, run_dir

    def test_pipeline_queue2_vtrace_all_on(self):
        from tools.batched.train_equivalence import _scalars, compare_runs
        env = dict(FE, POLYVISION_POLYBOTS_OPPONENT="champion_polybots:sample")
        args = _args(total=1024)
        piped = ["--shards", "2", "--ragged-pipeline", "2", *ALL_ON]
        with tempfile.TemporaryDirectory() as tmp:
            out_p, dir_p = self._train(tmp, "ideas_pipe", piped, env, args=args)
            _out_s, dir_s = self._train(tmp, "ideas_pipe_ser", piped, env, serial=True, args=args)
            _out_r, dir_r = self._train(tmp, "ideas_plain", ["--shards", "4", *ALL_ON], env, args=args)

            n, diffs = compare_runs(dir_p, dir_s, verbose=False)  # decoupled schedule exact under the pipeline
            self.assertEqual(diffs, [], "\n".join(diffs[:20]))
            self.assertGreaterEqual(n, 100)
            n, diffs = compare_runs(dir_p, dir_r, verbose=False)  # lanes = virtual shards, decoupled learner on
            real = [d for d in diffs if not _ALLOWED.search(d)]
            self.assertEqual(real, [], "\n".join(real[:20]))
            self.assertGreaterEqual(n, 100)
            self.assertTrue(any("pipeline" in d for d in diffs), diffs[:10])

            lags = [int(lg) for _, lg in LAG.findall(out_p)]
            self.assertGreaterEqual(len(lags), 6, out_p[-3000:])
            self.assertTrue(all(lg <= 2 for lg in lags) and 2 in lags, lags)
            self.assertIn("[RAGGED] --vtrace", out_p)
            lr = [v for _, v in _scalars(dir_p)["vtrace/abs_log_rho_max"]]
            self.assertLess(lr[0], 1e-4, lr)
            self.assertTrue(all(v > 1e-3 for v in lr[2:]), lr)
            rep = PATHS_LINE.findall(out_p)
            self.assertEqual(len(rep), 2, out_p[-2000:])
            self.assertTrue(all(int(c) > 0 for _, c, *_ in rep), rep)  # champion pairsafe states
            self.assertTrue(all(int(k) > 0 and int(f) == 0 for *_, k, f in rep), rep)  # vec kernels, no fallback

            ck = sorted(glob.glob(os.path.join(dir_p, "model_checkpoint_*.cleanrl_model")))[-1]
            meta = json.load(open(ck + ".action_interface.json"))
            self.assertEqual(meta["training_batched_scheduler"].get("pipeline"), 2, meta)
            self.assertEqual(meta["training_vtrace"]["ppo_ratio"], "target")
            self.assertIn("training_async_update", meta)


if __name__ == "__main__":
    unittest.main()
