"""`--ragged-pipeline K` (pipelined inference, PipelinedShardedRaggedScheduler) and the opt-in rollout-forward flags.

Gates:
- T3 with the pipeline (`tools/batched/ragged_invariance.py --pipeline K`): per slot, the pipelined ragged rows equal
  the lockstep reference rows field by field (observation and privileged bytes, CSR legal ids and features, selected
  slot, action, logprob, value, reward, done, done_next, episode, decision, turn count) and the ragged GAE equals the
  lockstep GAE. The unpipelined ragged scheduler passes the same gate (test_batched_combined.py), so pipelined and
  unpipelined give the same per-slot trajectories. All-on (all=vec, pairsafe, stacked + pool, FE=1) against the
  league and the champion, 1 shard x 2 lanes and 2 shards x 2 lanes; rush with legacy kernels at 3 lanes; rush with
  vec kernels and --ragged-observe-min 0.9 at 1 shard x 3 lanes (held observe requests across the drain). Each run
  must really overlap: forwards started while another lane was still stepping (overlapped_forwards > 0, counted by
  the trainer) and engine steps taken outside the drain while another lane waited for the trainer
  (pipeline_partial_ticks > 0). --ragged-pipeline-min-lanes 3 must run fewer forwards per learner row than 1.
- Trainer, bitwise: `ppo_batched.py --scheduler ragged --async-update` with `--shards S --ragged-pipeline K` equals the
  same run with `--shards S*K` and no pipeline (the lanes are numbered like plain shards), both under
  POLYVISION_RAGGED_SHARD_BARRIER=1 (sharded runs are otherwise not reproducible run to run). Every checkpoint
  (weights, critic, resume bundle with Adam and RNG states and scheduler counters) and every TensorBoard scalar but
  timings are compared; the only allowed differences are the recorded scheduling options (`shards`, `pipeline`).
  Plain recipe at 1 shard x 2 lanes vs 2 shards; all-on champion at 2 shards x 2 lanes vs 4 shards.
- A pipelined run without the barrier (the production mode) trains to the end and records the pipeline in its
  sidecar.
- Always on: flag parsing (off by default: no new key in the options, so the resume bundle and the sidecar of a
  default run are unchanged), and the --rollout-pin-memory / --rollout-autocast policy options.

Opt-in like the other gates: POLYVISION_RUN_JAVA_TESTS=1 (T3) / POLYVISION_RUN_BATCHED_EQUIV=1 (trainer), combat mode,
runs/init/allfeat_1m, KEVINZ_CHAMPION_WEIGHTS for the champion and all-on cases.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
RUN_EQUIV = os.environ.get("POLYVISION_RUN_BATCHED_EQUIV") == "1"
CHAMPION = bool(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"))
INIT = REPO / "runs" / "init" / "allfeat_1m" / "model_checkpoint_1000000.cleanrl_model"
COMBAT = os.environ.get("POLYVISION_COMBAT_MODE") == "1" and os.environ.get("POLYVISION_ENGINE") == "polybots"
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

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._environ)
        os.chdir(self._cwd)


@unittest.skipUnless(RUN_JAVA and COMBAT and _engine_ok() and INIT.exists(),
                     "needs POLYVISION_RUN_JAVA_TESTS=1, combat mode, engine_fast and allfeat 1M")
class PipelineT3Test(_EnvRestore):
    """Pipelined ragged rows == lockstep reference rows, per slot."""

    def _t3(self, config, shards, lanes, all_on=True, n=6, min_compared=350, min_gae=20, min_lanes=1,
            observe_min=0.0, rows=None, rollouts=3):
        from tools.batched import ragged_invariance as RI
        if observe_min:
            r = RI.run(config, n=n, rows=rows or 300, rollouts=rollouts, verbose=False, kernels="all=vec",
                       shards=shards, lock_kernels="all=legacy", observe_min=observe_min, pipeline=lanes,
                       pipeline_min_lanes=min_lanes)
            all_on = False
        elif all_on:
            os.environ.update(FE)
            r = RI.run(config, n=n, rows=150, rollouts=3, verbose=False, kernels="all=vec", shards=shards,
                       lock_kernels="all=legacy", opp=dict(ALL_ON_OPP), lock_opp={}, pipeline=lanes,
                       pipeline_min_lanes=min_lanes)
        else:
            r = RI.run(config, n=n, rows=120, rollouts=3, verbose=False, kernels="all=legacy", shards=shards,
                       pipeline=lanes, pipeline_min_lanes=min_lanes)
        self.assertIsNone(r["mismatch"], r)
        self.assertEqual(r["pipeline"], lanes, r)
        self.assertGreaterEqual(r["compared"], min_compared, r)
        self.assertGreaterEqual(r["gae_rows_checked"], min_gae, r)
        st = r["ragged_stats"]
        self.assertGreater(st["drain_ticks"], 0, r)
        # the lanes really overlapped: forwards that started while another lane was still stepping (trainer side),
        # and engine steps outside the drain while another lane waited for the trainer (shard side)
        self.assertGreater(st.get("overlapped_forwards", 0), 0, st)
        self.assertGreater(st.get("pipeline_partial_ticks", 0), 0, st)
        self.assertEqual(st.get("lanes"), lanes, st)
        if all_on:
            for rep in r["ragged_kernel_report"]:
                fb = rep["fallback"]
                self.assertGreater(sum(v["slots"] for v in fb.values()), 0, rep)
                self.assertEqual(sum(v["fallback"] for v in fb.values()), 0, rep)
            paths = list(r["ragged_shard_opponent_paths"] or [])
            self.assertEqual(len(paths), shards, r)
            self.assertGreater(sum(int((p or {}).get("champion_slots", {}).get("states", 0)) for p in paths), 0,
                               f"pairsafe never ran: {paths}")
            if config == "league":
                self.assertGreater(sum(int((p or {}).get("snapshot_pool", {}).get("decisions", 0)) for p in paths),
                                   0, f"stacked snapshots never ran: {paths}")
        return r

    @unittest.skipUnless(CHAMPION, "needs KEVINZ_CHAMPION_WEIGHTS")
    def test_league_all_on_one_shard_two_lanes(self):
        self._t3("league", 1, 2)

    @unittest.skipUnless(CHAMPION, "needs KEVINZ_CHAMPION_WEIGHTS")
    def test_league_all_on_two_shards_two_lanes(self):
        self._t3("league", 2, 2, n=8)

    @unittest.skipUnless(CHAMPION, "needs KEVINZ_CHAMPION_WEIGHTS")
    def test_champion_all_on_one_shard_two_lanes(self):
        self._t3("champion", 1, 2, min_gae=100)

    @unittest.skipUnless(CHAMPION, "needs KEVINZ_CHAMPION_WEIGHTS")
    def test_champion_all_on_two_shards_two_lanes(self):
        self._t3("champion", 2, 2, n=8, min_gae=100)

    def test_rush_legacy_two_shards_three_lanes(self):
        self._t3("rush", 2, 3, all_on=False, n=12, min_gae=50)

    @unittest.skipUnless(CHAMPION, "needs KEVINZ_CHAMPION_WEIGHTS")
    def test_champion_all_on_two_shards_two_lanes_min_lanes_three(self):
        r3 = self._t3("champion", 2, 2, n=8, min_gae=100, min_lanes=3)
        r1 = self._t3("champion", 2, 2, n=8, min_gae=100, min_lanes=1)
        # min lanes really acted: fewer, larger forwards per learner row than without it
        per = [r["ragged_stats"]["forwards"] / r["ragged_stats"]["learner_plays"] for r in (r3, r1)]
        self.assertLess(per[0], per[1], (r3["ragged_stats"], r1["ragged_stats"]))

    def test_rush_vec_one_shard_three_lanes_observe_min(self):
        # the configuration that crashed before the fix ("rows still open after the drain"): a lane whose slots
        # waited at held observe requests replied as drained
        r = self._t3("rush", 1, 3, n=12, min_gae=50, observe_min=0.9, rows=300, rollouts=6)
        st = r["ragged_stats"]
        self.assertGreater(st["observes"], st["observe_calls"], st)  # observe requests really were batched


# --- trainer gate ---------------------------------------------------------------------------------------------------

def _trainer_helpers():
    from tools.tests import test_ragged_async as RA
    return RA


# Differences the comparison allows: the scheduling options recorded in the resume bundle and the sidecar.
_ALLOWED = re.compile(r"(\bshards\b|\bpipeline\b)")


@unittest.skipUnless(RUN_EQUIV and INIT.exists(), "opt-in: POLYVISION_RUN_BATCHED_EQUIV=1 and the allfeat 1M checkpoint")
class PipelineTrainerGateTest(unittest.TestCase):
    def _train(self, cwd, name, batched, env=None, barrier=True):
        RA = _trainer_helpers()
        e = RA._environ(env)
        if not barrier:
            e.pop("POLYVISION_RAGGED_SHARD_BARRIER", None)
        p = subprocess.run(RA._cmd(name, batched), cwd=cwd, env=e, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        self.assertNotIn("Traceback", p.stdout + p.stderr)
        run_dir = RA._run_dir(cwd, name)
        self.assertIsNotNone(run_dir, p.stdout[-2000:])
        return p.stdout, run_dir

    def _gate(self, pipelined, plain, env=None, lanes=2):
        from tools.batched.train_equivalence import compare_runs
        RA = _trainer_helpers()
        with tempfile.TemporaryDirectory() as tmp:
            out_p, dir_p = self._train(tmp, "pipe_on", pipelined, env)
            out_r, dir_r = self._train(tmp, "pipe_ref", plain, env)
            its = RA.IT_LINE.findall(out_p)
            self.assertEqual([int(i) for i, *_ in its], [1, 2, 3, 4], out_p[-3000:])
            self.assertEqual(len(RA.IT_LINE.findall(out_r)), 4, out_r[-3000:])
            n, diffs = compare_runs(dir_p, dir_r, verbose=False)
            real = [d for d in diffs if not _ALLOWED.search(d)]
            self.assertEqual(real, [], "\n".join(real[:20]))
            self.assertGreaterEqual(n, 100)
            # the allowed differences are really there (the comparison saw both runs' options)
            self.assertTrue(any("pipeline" in d for d in diffs), diffs[:10])
            ckpts = sorted(Path(dir_p).glob("model_checkpoint_*.cleanrl_model"))
            meta = json.load(open(str(ckpts[-1]) + ".action_interface.json"))
            self.assertEqual(meta["training_batched_scheduler"].get("pipeline"), lanes, meta)
            return out_p

    def test_one_shard_two_lanes_equals_two_shards(self):
        self._gate(["--shards", "1", "--ragged-pipeline", "2"], ["--shards", "2"])

    @unittest.skipUnless(CHAMPION, "needs KEVINZ_CHAMPION_WEIGHTS")
    def test_all_on_champion_two_shards_two_lanes_equals_four_shards(self):
        RA = _trainer_helpers()
        env = dict(FE, POLYVISION_POLYBOTS_OPPONENT="champion_polybots:sample")
        out = self._gate(["--shards", "2", "--ragged-pipeline", "2", *RA.ALL_ON], ["--shards", "4", *RA.ALL_ON],
                         env)
        rep = RA.PATHS_LINE.findall(out)
        self.assertEqual(len(rep), 2, out[-2000:])
        self.assertTrue(all(int(c) > 0 for _, c, *_ in rep), rep)
        self.assertTrue(all(int(k) > 0 and int(f) == 0 for *_, k, f in rep), rep)

    def test_unbarriered_pipeline_trains(self):
        with tempfile.TemporaryDirectory() as tmp:
            RA = _trainer_helpers()
            out, run_dir = self._train(tmp, "pipe_free", ["--shards", "2", "--ragged-pipeline", "2"], barrier=False)
            self.assertEqual(len(RA.IT_LINE.findall(out)), 4, out[-3000:])
            ckpts = sorted(Path(run_dir).glob("model_checkpoint_*.cleanrl_model"))
            meta = json.load(open(str(ckpts[-1]) + ".action_interface.json"))
            self.assertEqual(meta["training_batched_scheduler"]["pipeline"], 2)
            self.assertEqual(meta["training_batched_scheduler"]["shards"], 2)


# --- always on --------------------------------------------------------------------------------------------------------

class PipelineFlagTest(_EnvRestore):
    def _prepare(self, argv):
        from py_rl.cleanrl.cleanrl import ppo_batched
        return ppo_batched.prepare(argv)

    def test_off_by_default(self):
        _rest, opts = self._prepare(["--scheduler", "ragged", "--num-envs", "8", "--shards", "2"])
        keys = ("pipeline", "pipeline_min_lanes", "rollout_pin_memory", "rollout_autocast")
        for k in keys:
            self.assertNotIn(k, opts)
        from py_rl.cleanrl.cleanrl import resume
        rec = resume.batched_resume_opts(opts)
        for k in keys:
            self.assertNotIn(k, rec)
        _rest, opts1 = self._prepare(["--scheduler", "ragged", "--num-envs", "8", "--ragged-pipeline", "1",
                                      "--rollout-autocast", "off"])
        self.assertNotIn("pipeline", opts1)
        self.assertNotIn("rollout_autocast", opts1)

    def test_flags(self):
        _rest, opts = self._prepare(["--scheduler", "ragged", "--num-envs", "8", "--shards", "2",
                                     "--ragged-pipeline", "2", "--ragged-pipeline-min-lanes", "3",
                                     "--rollout-pin-memory", "--rollout-autocast", "bf16"])
        self.assertEqual((opts["pipeline"], opts["pipeline_min_lanes"], opts["rollout_pin_memory"],
                          opts["rollout_autocast"]), (2, 3, True, "bf16"))
        from py_rl.cleanrl.cleanrl import resume
        notes = resume.check_batched_resume_args(resume.batched_resume_opts(opts),
                                                 dict(opts, pipeline=4))
        self.assertTrue(any(n.startswith("pipeline:") for n in notes), notes)  # informational, not refused

    def test_rejected(self):
        for argv in (["--num-envs", "8", "--ragged-pipeline", "2"],              # lockstep
                     ["--num-envs", "8", "--rollout-pin-memory"],
                     ["--scheduler", "ragged", "--num-envs", "8", "--shards", "2", "--ragged-pipeline", "3"],
                     ["--scheduler", "ragged", "--num-envs", "8", "--ragged-pipeline", "0"],
                     ["--scheduler", "ragged", "--num-envs", "8", "--ragged-pipeline-min-lanes", "2"],
                     ["--scheduler", "ragged", "--num-envs", "8", "--shards", "2", "--ragged-pipeline", "2",
                      "--ragged-pipeline-min-lanes", "5"]):                              # M > V = S x K
            with self.assertRaises(SystemExit, msg=argv):
                self._prepare(argv)

    def test_scheduler_rejects_bad_lanes(self):
        from pol_env.Tribes.py.batched.scheduler import PipelinedShardedRaggedScheduler
        with self.assertRaises(ValueError):
            PipelinedShardedRaggedScheduler(8, 2, 1)
        with self.assertRaises(ValueError):
            PipelinedShardedRaggedScheduler(8, 2, 3)
        with self.assertRaises(ValueError):
            PipelinedShardedRaggedScheduler(8, 2, 2, min_lanes=5)

    def test_forward_options(self):
        import torch
        from py_rl.cleanrl.cleanrl.ppo_ragged import rollout_forward_options
        self.assertEqual(rollout_forward_options({}, torch.device("cpu")), {})
        self.assertEqual(rollout_forward_options({"rollout_pin_memory": True}, torch.device("cpu")), {})
        self.assertEqual(rollout_forward_options({"rollout_pin_memory": True}, torch.device("cuda")),
                         {"pin_memory": True})
        self.assertEqual(rollout_forward_options({"rollout_autocast": "bf16"}, torch.device("cpu")),
                         {"autocast": "bf16"})


@unittest.skipUnless(COMBAT, "the batched package is combat-only (POLYVISION_COMBAT_MODE=1, POLYVISION_ENGINE=polybots)")
class PipelinedShardLoopTest(unittest.TestCase):
    """_pipelined_shard_loop with fake games (no JVM): a lane whose slots wait at observe requests that observe_min
    holds back (another lane still has engine moves) must not reply as drained, or its learner rows stay open
    ("rows still open after the drain")."""

    def _run(self, observe_min):
        from pol_env.Tribes.py.batched import scheduler as SC

        class Env:
            def __init__(self, i):
                self.i = i

            def reset_gen(self, seed=None, options=None):
                if False:
                    yield
                return np.zeros(3, np.float32), {"turn_count": 0}

            def step_gen(self, a):
                if self.i < 2:  # lane 0: one observe request, then the step ends
                    yield ("observe", None)
                else:  # lane 1: several engine moves
                    for _ in range(5):
                        yield ("play", 0)
                return np.zeros(3, np.float32), 0.0, False, False, {"turn_count": 1}

        class Observer:
            def __call__(self, reqs):
                return [None] * len(reqs)

            def report(self):
                return {}

        class EB:
            def step(self, rows):
                return np.asarray(rows)

        class Machine:
            G = 4

            def __init__(self):
                self.slots = [Env(i) for i in range(4)]
                self.observer, self.eb = Observer(), EB()
                self.stats = {"kernels": None, "seconds_observe": 0.0, "observe_calls": 0, "observes": 0}

        class Stop(Exception):
            pass

        class Pipe:
            def __init__(self, cmds):
                self.cmds, self.out = list(cmds), []

            def poll(self):
                return bool(self.cmds)

            def recv(self):
                if not self.cmds:
                    raise Stop
                return self.cmds.pop(0)

            def send(self, m):
                self.out.append(m)

        legal = SC.slot_legal
        SC.slot_legal = lambda info: (0, None, None)
        try:
            machine = Machine()
            core = SC._RaggedSlots(machine, observe_min=observe_min)
            mine = np.zeros((4, 3), np.float32)
            pipe = Pipe([("reset", ([None] * 4, None, None))])
            with self.assertRaises(Stop):
                SC._pipelined_shard_loop(pipe, core, machine, mine, None, None, None, 0, 4, 2)
            self.assertEqual([m[1][0] for m in pipe.out], [0, 1])
            # every slot acts, then both lanes drain (the trainer's drain ticks)
            pipe.out, pipe.cmds = [], [("tick", (0, [0, 1], np.zeros(2, np.int64), True)),
                                       ("tick", (1, [2, 3], np.zeros(2, np.int64), True))]
            with self.assertRaises(Stop):
                SC._pipelined_shard_loop(pipe, core, machine, mine, None, None, None, 0, 4, 2)
        finally:
            SC.slot_legal = legal
        closed = sorted(e[0] for m in pipe.out for e in m[1][1])
        return closed, {i: r[0] for i, r in core.pending.items()}, core.stats

    def test_drained_lanes_close_every_row_with_observe_min(self):
        closed, pending, st = self._run(0.9)
        self.assertEqual(closed, [0, 1, 2, 3])
        self.assertEqual(pending, {i: "learner" for i in range(4)})
        self.assertEqual(st["observes"], 2)
        self.assertEqual(st.get("pipeline_partial_ticks", 0), 0)  # drain ticks are not overlap

    def test_drained_lanes_close_every_row_without_observe_min(self):
        closed, pending, _st = self._run(0.0)
        self.assertEqual(closed, [0, 1, 2, 3])
        self.assertEqual(pending, {i: "learner" for i in range(4)})


class _TinyAgent:
    """A stand-in for the agent's get_action_and_value (logits from a linear map of obs and features)."""

    def __init__(self, D=6, F=3):
        import torch
        g = torch.Generator().manual_seed(0)
        self.w = torch.randn(D, generator=g)
        self.u = torch.randn(F, generator=g)

    def get_action_and_value(self, x, legal_global_ids=None, legal_action_valid_mask=None,
                             legal_action_features=None, selected_slot=None, return_distribution=False):
        import torch
        from torch.distributions.categorical import Categorical
        h = torch.nn.functional.linear(x, self.w.unsqueeze(0).to(x.dtype)).squeeze(-1)
        f = legal_action_features
        logits = h.unsqueeze(1) + torch.nn.functional.linear(f, self.u.unsqueeze(0).to(f.dtype)).squeeze(-1)
        dist = Categorical(logits=logits.float().masked_fill(~legal_action_valid_mask.bool(), -1e8))
        value = h.unsqueeze(-1)
        gid = legal_global_ids.long().gather(1, selected_slot.long().unsqueeze(1)).squeeze(1)
        out = (gid, selected_slot, dist.log_prob(selected_slot), dist.entropy(), value)
        return out + (dist,) if return_distribution else out


class RolloutForwardOptionTest(unittest.TestCase):
    def _batch(self, rng, L, K=8, D=6, F=3):
        obs = rng.random((L, D), dtype=np.float32)
        cnt = rng.integers(1, K + 1, size=L)
        valid = np.arange(K)[None, :] < cnt[:, None]
        ids = np.where(valid, rng.integers(1, 100, size=(L, K)), 0).astype(np.int64)
        feats = rng.random((L, K, F), dtype=np.float32)
        keys = (np.arange(L), np.zeros(L, np.int64), np.arange(L))
        return obs, (ids, valid, feats), keys

    def _policy(self, **kw):
        from pol_env.Tribes.py.batched.rng import CounterRng
        from py_rl.cleanrl.cleanrl.batched_sampler import GumbelSampler, TorchRowPolicy
        return TorchRowPolicy(_TinyAgent(), "cpu", GumbelSampler(CounterRng(5)), features=True, **kw)

    def test_staged_inputs_are_bitwise_the_default(self):
        rng = np.random.default_rng(3)
        ref, staged = self._policy(), self._policy(pin_memory=True)
        for L in (5, 3, 9, 9, 2):  # grows, shrinks and reuses the staging buffers
            b = self._batch(rng, L)
            for x, y in zip(ref(*b), staged(*b)):
                self.assertEqual(np.asarray(x).tobytes(), np.asarray(y).tobytes())
        self.assertEqual(set(staged._staging), {"obs", "ids", "valid", "feats"})

    def test_autocast_runs_and_is_close(self):
        rng = np.random.default_rng(4)
        b = self._batch(rng, 16)
        ref, bf = self._policy(), self._policy(autocast="bf16")
        r, o = ref(*b), bf(*b)
        self.assertEqual(o[2].dtype, np.float32)
        same = r[0] == o[0]
        self.assertGreater(same.mean(), 0.5)
        self.assertLess(float(np.abs(r[2][same] - o[2][same]).max()), 0.2)
        with self.assertRaises(ValueError):
            self._policy(autocast="fp16")


if __name__ == "__main__":
    unittest.main()
