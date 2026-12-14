"""network_arch spatial_transformer_kq end to end (CHANGELOG 150): ragged trainer, evaluator, league snapshot.

  I1   ppo_batched.py --scheduler ragged trains the transformer from scratch (no --init-from; the interface comes
       from the coach env) for 2 iterations: zero recompute difference on the CPU, a two-file checkpoint whose
       sidecar names the new arch, a privileged critic, and a checkpoint that reloads from its sidecar.
  I1b  the same with --async-update.
  I1c  2 more iterations with --init-from the I1 checkpoint (apply_init_from + load_privileged_critic_for_init).
  I2   tools/evaluate_polybots.py plays 4 games (rush, 2 seeds, both seats) with the checkpoint, argmax and sampled.
  I3   polybots_env.load_snapshot plays act / act_batch; the batched snapshot pool's stacked mode counts the
       transformer as ineligible and falls back to batch 1 with valid ids.

Opt-in like the other trainer gates: POLYVISION_RUN_BATCHED_EQUIV=1 and JDK 11 on PATH (tools/batched/run_suite.sh
combat sets both). The evaluator test also needs nothing else (rush is scripted).
"""
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from tools.tests.test_ragged_trainer import ARGS as RAGGED_ARGS, _env  # noqa: E402

RUN = os.environ.get("POLYVISION_RUN_BATCHED_EQUIV") == "1"
ARCH = "spatial_transformer_kq"


def _args(total=256, init=None):
    a = list(RAGGED_ARGS)
    i = a.index("--init-from")
    del a[i:i + 2]
    a[a.index("spatial_resnet_composed")] = ARCH
    a[a.index("--total-timesteps") + 1] = str(total)
    if init:
        a += ["--init-from", str(init)]
    return a


@unittest.skipUnless(RUN, "opt-in: POLYVISION_RUN_BATCHED_EQUIV=1 (JDK 11 on PATH)")
class TransformerBatchedIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = cls._tmp.name
        cls.out1, cls.ck = cls._train([], 30620, "tkq_i1")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @classmethod
    def _train(cls, extra, seed, name, init=None):
        cmd = [sys.executable, "-W", "ignore", str(REPO / "py_rl/cleanrl/cleanrl/ppo_batched.py"), "--scheduler",
               "ragged", "--slots", "8", "--rows-per-rollout", "128", *extra, *_args(init=init), "--seed", str(seed),
               "--exp-name", name]
        p = subprocess.run(cmd, cwd=cls.tmp, env=_env(), capture_output=True, text=True)
        if p.returncode != 0:
            raise AssertionError(p.stdout[-3000:] + p.stderr[-3000:])
        ckpts = sorted(glob.glob(os.path.join(cls.tmp, "runs", f"*__{name}__*", "model_checkpoint_*.cleanrl_model")),
                       key=lambda s: int(re.search(r"_(\d+)\.cleanrl_model$", s).group(1)))
        if not ckpts:
            raise AssertionError(p.stdout[-2000:])
        return p.stdout, ckpts[-1]

    def _check_run(self, out, ck):
        its = re.findall(r"\[RAGGED\] it=(\d+) .*games=(\d+) .*recompute_max=([0-9.e+-]+)", out)
        self.assertEqual(len(its), 2, out[-2000:])
        self.assertTrue(all(float(r) == 0.0 for *_, r in its), its)
        meta = json.load(open(ck + ".action_interface.json"))
        self.assertEqual(meta["network_arch"], ARCH)
        self.assertTrue(os.path.isfile(ck + ".privileged_critic.pt"))
        return meta

    def test_i1_ragged_from_scratch_and_reload(self):
        meta = self._check_run(self.out1, self.ck)
        code = textwrap.dedent(f"""
            import json, sys, torch
            from types import SimpleNamespace
            import gymnasium as gym
            sys.path.insert(0, {str(REPO)!r})
            from py_rl.cleanrl.cleanrl.agent_factory import make_agent
            from py_rl.cleanrl.cleanrl.transformer_agent import SpatialTransformerKQAgent
            a = json.load(open({self.ck + '.action_interface.json'!r}))
            sp = SimpleNamespace(single_observation_space=gym.spaces.Box(-1e9, 1e9, (int(a["observation_dim"]),)),
                                 single_action_space=gym.spaces.Discrete(int(a["action_space_n"])))
            ag = make_agent(sp, network_arch=a["network_arch"], actor_mode=a["actor_mode"],
                            max_legal_actions=int(a["max_legal_actions"]),
                            legal_action_feature_dim=int(a["legal_action_feature_dim"]))
            ag.load_state_dict(torch.load({self.ck!r}, map_location="cpu", weights_only=True))
            assert isinstance(ag, SpatialTransformerKQAgent)
            print("RELOAD_OK")
        """)
        p = subprocess.run([sys.executable, "-c", code], env=_env(), capture_output=True, text=True)
        self.assertIn("RELOAD_OK", p.stdout, p.stderr[-3000:])
        self.assertEqual(meta["actor_mode"], "legal_features")

    def test_i1b_ragged_async_update(self):
        out, ck = self._train(["--async-update"], 30621, "tkq_i1b")
        meta = self._check_run(out, ck)
        self.assertTrue(meta.get("training_async_update"))

    def test_i1c_init_from_transformer_checkpoint(self):
        out, ck = self._train([], 30622, "tkq_i1c", init=self.ck)
        meta = self._check_run(out, ck)
        self.assertIn("init_from", meta)

    def _evaluate(self, policy):
        root = os.path.join(self.tmp, f"evals_{policy}")
        cmd = [sys.executable, "-W", "ignore", str(REPO / "tools/evaluate_polybots.py"), "--model-path", self.ck,
               "--opponents", "rush", "--seeds", "2", "--seats", "1", "2", "--output-root", root, "--eval-id",
               f"tkq_smoke_{policy}", "--policy", policy]
        env = {k: v for k, v in os.environ.items() if not k.startswith("POLYVISION_")}
        p = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        rows = []
        for f in glob.glob(os.path.join(root, f"tkq_smoke_{policy}", "**", "*.jsonl"), recursive=True):
            rows += [json.loads(line) for line in open(f) if line.strip()]
        return rows, p.stdout

    def test_i2_evaluator_smoke(self):
        for policy in ("argmax", "sampled"):
            rows, out = self._evaluate(policy)
            games = [r for r in rows if "outcome" in r]
            self.assertEqual(len(games), 4, out[-2000:])
            self.assertTrue(all(r["outcome"] in ("win", "loss", "timeout") for r in games), games)

    def test_i3_league_snapshot_and_stacked_fallback(self):
        code = textwrap.dedent(f"""
            import sys, numpy as np, torch
            sys.path.insert(0, {str(REPO)!r})
            from pol_env.Tribes.py import polybots_env as pe
            from pol_env.Tribes.py.batched.opponents import snapshot_pool as SP
            enc = pe.WrapperEncoder(pe.start_tribes_wrapper(max_turns=4))
            snap = pe.load_snapshot({self.ck!r}, enc)
            from pol_env.Tribes.py.environment_contract import observation_layout
            obs_dim = observation_layout(11, 11).expected_obs_dim  # follows the layout (review finding 9)
            rng = np.random.default_rng(0)
            K, D = 40, int(snap.agent.legal_action_feature_dim)
            items = []
            for _ in range(3):
                vec = rng.random(obs_dim).astype(np.float32)
                ids = rng.integers(0, 108821, K).astype(np.int64)
                valid = np.zeros(K, dtype=bool); valid[:25] = True
                feats = rng.random((K, D)).astype(np.float32)
                items.append((vec, ids, valid, feats))
            a = [snap.act(*it) for it in items]
            b = snap.act_batch(items)
            for g, it in zip(list(a) + list(b), items + items):
                assert int(g) in set(it[1][it[2]].tolist()), g
            pool = SP.SnapshotPool(enc)
            copies = [pool.slot_copy({self.ck!r}) for _ in items]
            assert not SP.stacked_eligible(pool.shared({self.ck!r}))
            for k in SP.STACKED_STATS: SP.STACKED_STATS[k] = 0
            obs = np.stack([it[0] for it in items]); legal = tuple(np.stack([it[i] for it in items]) for i in (1, 2, 3))
            gens = [torch.Generator().manual_seed(i) for i in range(len(items))]
            out = pool.act([{self.ck!r}] * len(items), obs, legal, gens, mode="stacked", snapshots=copies)
            for g, it in zip(out, items):
                assert int(g) in set(it[1][it[2]].tolist()), g
            print("STACKED", dict(SP.STACKED_STATS), "OK_I3")
        """)
        p = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=str(REPO), env=_env(),
                           capture_output=True, text=True)
        self.assertIn("OK_I3", p.stdout, p.stdout[-2000:] + p.stderr[-3000:])
        m = re.search(r"'ineligible': (\d+)", p.stdout)
        self.assertEqual(int(m.group(1)), 3, p.stdout)


if __name__ == "__main__":
    unittest.main()
