"""Policy distillation from one of our checkpoints (tools/policy_distill + tools/kevinz_distill/train.py).

Fast and JVM-free: the generator's pure pieces and its Recorder (with the engine views patched out), the shard
format, and train.py's architecture-agnostic loss (locked to the old ResNet arithmetic), value standardisation,
privileged-critic copy, EMA and per-opponent held-out agreement, end to end on synthetic coach-v1 shards.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.kevinz_distill import train as T  # noqa: E402
from tools.kevinz_distill.generate import SHARD_FIELDS, ShardWriter  # noqa: E402
from tools.policy_distill import generate as G  # noqa: E402

# The coach-v1 interface (s11's environment version): 182 channels x 121 tiles + 401 scalars, 161 legal features.
COACH_VERSION = ("combat_v5_scaled_scalars_horizon_20+unit_status_v1+polybots_extra_v1+extra_actions_build_road-"
                 "disband-burn_forest-destroy-make_veteran-heal_others-convert+polybots_r124_v1+wrapper_rules_off_"
                 "city_wall_mask-unit2_backtrack-village_capture_freeze-village_forced_moves-village_progress_moves+"
                 "rules_polytopia_2_15_r2")
COACH_META = {"phase1_environment_version": COACH_VERSION, "observation_dim": "22423", "action_space_n": "108821",
              "global_action_space_n": "108821", "actor_mode": "legal_features", "max_legal_actions": "512",
              "legal_action_feature_dim": 161, "network_arch": "spatial_resnet_composed", "map_width": "11",
              "map_height": "11", "privileged_critic": "privileged_critic_v2",
              "resumed_from": {"checkpoint": "x", "global_step": 1}}
INTERFACE_VARS = ("POLYVISION_UNIT_STATUS", "POLYVISION_POLYBOTS_EXTRA", "POLYVISION_COMBAT_RULES_OFF",
                  "POLYVISION_COMBAT_EXTRA_ACTIONS", "POLYVISION_FOG_MEMORY", "POLYVISION_RULES")


def coach_environ():
    """os.environ patched to exactly the coach interface (restored when the context exits)."""
    from pol_env.Tribes.py.polybots_env import checkpoint_interface

    env = {k: v for k, v in os.environ.items() if k not in INTERFACE_VARS}
    env.update(checkpoint_interface(COACH_META))
    env.update({"POLYVISION_COMBAT_MODE": "1", "POLYVISION_RULES": "polytopia_2_15"})
    return mock.patch.dict(os.environ, env, clear=True)


def coach_agent(arch="spatial_resnet_composed", seed=0):
    import gymnasium as gym
    import torch
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent

    torch.manual_seed(seed)
    ad = SimpleNamespace(single_observation_space=gym.spaces.Box(-1, 1, (22423,)),
                         single_action_space=gym.spaces.Discrete(108821))
    return make_agent(ad, network_arch=arch, actor_mode="legal_features", max_legal_actions=512,
                      legal_action_feature_dim=161)


def synthetic_positions(n, rng, game_base=3_000_000, opponents=(0, 1, 2, 3)):
    """Rows as tools/policy_distill.Recorder writes them (sparse observations, a few legal slots each)."""
    rows = []
    for i in range(n):
        k = int(rng.integers(2, 9))
        obs = np.zeros(22423, np.float32)
        hot = rng.choice(22423, size=300, replace=False)
        obs[hot] = rng.random(300).astype(np.float32)
        feats = rng.random((k, 161)).astype(np.float32)
        feats[:, 43:47] = rng.integers(0, 11, (k, 4)) / 10.0
        p = rng.random(k).astype(np.float64) ** 3
        p = (p / p.sum()).astype(np.float32)
        rows.append({"obs": obs, "priv": obs.copy(), "value": float(rng.normal(5, 40)), "unexpressed": 0.0,
                     "outcome": int(rng.choice([-1, 0, 1])), "seat": 1 + i % 2, "role": 0, "turn": i % 20,
                     "round": i % 20, "game": game_base + i // 5, "chosen": int(np.argmax(p)),
                     "ids": np.sort(rng.choice(np.arange(1, 108821), size=k, replace=False)).astype(np.int32),
                     "feats": feats, "teacher": p, "actor_value": 0.0, "opponent": int(opponents[i % len(opponents)]),
                     "teacher_top_prob": float(p.max())})
    return rows


def write_shards(folder: Path, rows, meta: dict, extra=True):
    w = ShardWriter(folder, 0, 10_000, meta, extra_fields=G.EXTRA_FIELDS if extra else None)
    if not extra:
        rows = [{k: v for k, v in r.items() if k not in G.EXTRA_FIELDS} for r in rows]
    w.add(rows)
    w.flush()


def old_losses(agent, critic, b, args, torch):
    """train.losses as it was before the architecture-agnostic refactor (ResNet internals): the golden reference."""
    F = torch.nn.functional
    h, combined, grid = agent.encode_state(b.obs, return_grid=True)
    dist = agent._distribution(h, grid, b.ids, b.valid, b.feats)
    logp = torch.log_softmax(dist.logits, dim=-1)
    q = b.teacher / b.teacher.sum(-1, keepdim=True).clamp_min(1e-8)
    ce = -(q * torch.where(b.valid, logp, torch.zeros_like(logp))).sum(-1)
    ent_q = -(q * torch.log(q.clamp_min(1e-12))).sum(-1)
    w = b.expressed * torch.where(b.role == 1, args.student_weight, 1.0)
    target = args.value_scale * (args.value_mix * b.value + (1 - args.value_mix) * b.outcome)
    v = agent.critic(combined).view(-1)
    out = {"ce": (w * ce).sum() / w.sum(), "kl": (w * (ce - ent_q)).sum() / w.sum(),
           "value_mse": F.mse_loss(v, target),
           "top1": ((dist.logits.argmax(-1) == q.argmax(-1)).float() * w).sum() / w.sum()}
    out["total"] = out["ce"] + args.value_coef * out["value_mse"]
    return out


class GeneratorHelpersTest(unittest.TestCase):
    def test_opponent_weights(self):
        w = G.parse_opponent_weights(G.DEFAULT_OPPONENT_WEIGHTS)
        self.assertEqual(set(w), set(G.OPPONENT_CODES))
        self.assertAlmostEqual(sum(w.values()), 1.0)
        self.assertAlmostEqual(w["snapshot"], 0.325)
        self.assertEqual(G.parse_opponent_weights("rush=2,snapshot=0"), {"rush": 1.0})
        for bad in ("polyfish=1", "rush=1,rush=1", "rush=0", "rush=-1"):
            with self.assertRaises(ValueError):
                G.parse_opponent_weights(bad)

    def test_seeds_are_training_seeds_only(self):
        self.assertEqual(G.game_seed(3_000_000, 2, 7), 3_200_007)
        with self.assertRaises(ValueError):
            G.game_seed(3_000_000, 0, G.SEEDS_PER_WORKER)
        self.assertEqual(G.check_seed(1_000_000), 1_000_000)
        for bad in (1, 100, 5001, 5100, 20000, 29999, 999_999, 30000):
            with self.assertRaises(ValueError):
                G.check_seed(bad)
        with self.assertRaises(SystemExit):  # parse_args refuses a seed base that reaches evaluation seeds
            G.parse_args(["--teacher", "x", "--out", "y", "--seed-base", "1"])
        with self.assertRaises(SystemExit):
            G.parse_args(["--teacher", "x", "--out", "y", "--mode", "student"])  # needs --student
        args = G.parse_args(["--teacher", "x", "--out", "y"])
        self.assertEqual((args.learner_tribe, args.max_turns, args.mode), ("oumaji", 20, "teacher"))

    def test_opponent_tribe(self):
        from pol_env.Tribes.py import polybots_env as pe

        self.assertEqual(G.opponent_tribe("champion_polybots:sample", 3_000_005), pe.TRIBE_BARDUR)
        tribes = [G.opponent_tribe("rush", s) for s in (3_000_001, 3_000_002, 3_000_003)]
        self.assertEqual(tribes, [pe.TRIBE_IMPERIUS, pe.TRIBE_XIN_XI, pe.TRIBE_OUMAJI])

    def test_valid_slot_probs_and_sampling(self):
        probs = np.array([0.1, 0.0, 0.6, 0.3, 1e-9], np.float32)
        valid = np.array([True, False, True, True, False])
        p = G.valid_slot_probs(probs, valid)
        np.testing.assert_allclose(p, [0.1, 0.6, 0.3], rtol=1e-6)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=6)
        draws = [G.sample_slot(p, np.random.default_rng(s)) for s in range(400)]
        self.assertAlmostEqual(np.mean(np.array(draws) == 1), 0.6, delta=0.08)
        self.assertEqual({G.sample_slot(p, np.random.default_rng(s), temperature=1e-3) for s in range(20)}, {1})
        with self.assertRaises(RuntimeError):
            G.valid_slot_probs(np.zeros(3, np.float32), np.array([True, False, True]))


class FakeTeacher:
    """get_action_distribution / get_value of a fixed-logit policy (the Recorder's teacher interface)."""

    def __init__(self, logits):
        import torch

        self.logits = torch.tensor(logits, dtype=torch.float32)

    def get_action_distribution(self, x, legal_global_ids=None, legal_action_valid_mask=None, legal_action_features=None):
        import torch

        lg = self.logits[: legal_global_ids.shape[1]].unsqueeze(0).masked_fill(~legal_action_valid_mask, -1e8)
        return torch.distributions.Categorical(logits=lg)

    def get_value(self, x):
        return x[:, :1] * 0 + 0.25


class RecorderTest(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.teacher = FakeTeacher([0.0, 2.0, 1.0, 5.0])  # slot 3 is padded below: the valid argmax is slot 1
        self.critic = lambda x: x[:, :1] * 0 + 7.5
        self.vec = np.arange(6, dtype=np.float32)
        self.ids = np.array([11, 12, 13, 0])
        self.valid = np.array([True, True, True, False])
        self.feats = np.ones((4, 3), np.float32)
        self.game = SimpleNamespace(other_turn=lambda: "other", turns_ended={1: 4, 2: 3})
        enc = SimpleNamespace(array=lambda obs, turns: np.full(6, 9.0, np.float32))
        self.seat = SimpleNamespace(ctx=("turn", 4), encoder=enc)

    def _recorder(self, **kw):
        args = SimpleNamespace(mode="teacher", teacher_greedy_prob=1.0, temperature=1.0, beta=0.0)
        vars(args).update(kw)
        return G.Recorder(self.teacher, self.critic, kw.pop("student", None), args, self.torch)

    def _decide(self, rec):
        from pol_env.Tribes.py import polybots_env as pe

        with mock.patch.object(pe, "merge_views", lambda a, b: (a, b)), \
                mock.patch.object(pe.ab, "translate", lambda merged, turns, with_moves=True: SimpleNamespace(obs={})):
            return rec.decide(self.seat, self.vec, self.ids, self.valid, self.feats)

    def test_teacher_greedy_row(self):
        rec = self._recorder()
        rec.start_game(self.game, 2, 3_000_123, "rush", np.random.default_rng(0))
        gid = self._decide(rec)
        self.assertEqual(gid, 12)
        (row,) = rec.finish_game("loss")
        p = np.exp([0.0, 2.0, 1.0]) / np.exp([0.0, 2.0, 1.0]).sum()
        np.testing.assert_allclose(row["teacher"], p, rtol=1e-5)
        self.assertEqual((row["chosen"], row["role"], row["seat"], row["game"], row["turn"], row["round"]),
                         (1, G.TEACHER, 2, 3_000_123, 4, 4))
        self.assertEqual((row["value"], row["actor_value"], row["outcome"], row["opponent"]), (7.5, 0.25, -1, 2))
        np.testing.assert_array_equal(row["ids"], [11, 12, 13])
        self.assertEqual(row["feats"].shape, (3, 3))
        np.testing.assert_array_equal(row["priv"], np.full(6, 9.0))
        np.testing.assert_array_equal(row["obs"], self.vec)

    def test_teacher_samples_in_sampled_games(self):
        rec = self._recorder(teacher_greedy_prob=0.0)
        picks = []
        for s in range(300):
            rec.start_game(self.game, 1, 3_000_000 + s, "snapshot", np.random.default_rng(s))
            picks.append(self._decide(rec))
            rec.finish_game("win")
        p = np.exp([0.0, 2.0, 1.0]) / np.exp([0.0, 2.0, 1.0]).sum()
        self.assertAlmostEqual(np.mean(np.array(picks) == 12), p[1], delta=0.08)
        self.assertNotIn(0, picks)

    def test_student_mode_and_beta(self):
        student = SimpleNamespace(act=lambda vec, ids, valid, feats: 13)
        rec = self._recorder(mode="student", student=student)
        rec.student = student
        rec.start_game(self.game, 1, 4_000_000, "champion_polybots", np.random.default_rng(0))
        self.assertEqual(self._decide(rec), 13)
        (row,) = rec.finish_game("win")
        self.assertEqual((row["chosen"], row["role"], row["outcome"]), (2, G.STUDENT, 1))
        self.assertEqual(rec.stats["student_moves"], 1)
        rec.args.beta = 1.0  # every decision plays the teacher's sample, still labelled as the student's seat
        rec.start_game(self.game, 1, 4_000_001, "rush", np.random.default_rng(1))
        self._decide(rec)
        (row,) = rec.finish_game("timeout")
        self.assertEqual((row["role"], row["outcome"]), (G.STUDENT, 0))
        self.assertEqual(rec.stats["beta_moves"], 1)


class SlotProbsTest(unittest.TestCase):
    def test_matches_the_snapshot_distribution(self):
        import torch

        with coach_environ():
            agent = coach_agent().eval()
            rng = np.random.default_rng(3)
            (r,) = synthetic_positions(1, rng)
            k = len(r["ids"])
            ids = np.zeros(12, np.int64)
            ids[:k] = r["ids"]
            valid = np.arange(12) < k
            feats = np.zeros((12, 161), np.float32)
            feats[:k] = r["feats"]
            probs, top = G.slot_probs(agent, r["obs"], ids, valid, feats, torch)
            d = agent.get_action_distribution(torch.as_tensor(r["obs"]).reshape(1, -1),
                                              legal_global_ids=torch.as_tensor(ids).reshape(1, -1),
                                              legal_action_valid_mask=torch.as_tensor(valid).reshape(1, -1),
                                              legal_action_features=torch.as_tensor(feats).unsqueeze(0))
        np.testing.assert_array_equal(probs, d.probs[0].detach().numpy())
        self.assertEqual(top, int(np.argmax(d.logits[0].detach().numpy())))
        self.assertLess(top, k)
        self.assertLess(float(probs[k:].sum()), 1e-6)


class ShardFormatTest(unittest.TestCase):
    def test_extra_fields_round_trip_and_default_unchanged(self):
        rng = np.random.default_rng(0)
        rows = synthetic_positions(12, rng)
        with tempfile.TemporaryDirectory() as tmp:
            write_shards(Path(tmp) / "pd", rows, {"schema": "kevinz_distill_v1", "phase1_environment_version": "v",
                                                  "opponent_codes": G.OPPONENT_CODES})
            write_shards(Path(tmp) / "kz", rows, {"schema": "kevinz_distill_v1", "phase1_environment_version": "v"},
                         extra=False)
            pd = np.load(next((Path(tmp) / "pd").glob("*.npz")))
            kz = np.load(next((Path(tmp) / "kz").glob("*.npz")))
            self.assertEqual(set(kz.files), set(SHARD_FIELDS) | {"meta"})  # the kevinz format, unchanged
            self.assertEqual(set(pd.files), set(SHARD_FIELDS) | {"meta"} | set(G.EXTRA_FIELDS))
            np.testing.assert_array_equal(pd["opponent"], [r["opponent"] for r in rows])
            d = T.Data([str(Path(tmp) / "pd")])
            self.assertEqual(d.n, 12)
            np.testing.assert_array_equal(d.opponent, [r["opponent"] for r in rows])
            np.testing.assert_allclose(d.expressed, 1.0, rtol=1e-6)  # every legal action is expressible
            np.testing.assert_array_equal(d.obs.dense(np.array([3])), rows[3]["obs"][None])
            self.assertIsNone(T.Data([str(Path(tmp) / "kz")]).opponent)


class LossTest(unittest.TestCase):
    def _batch(self, n=6):
        import torch

        rng = np.random.default_rng(5)
        rows = synthetic_positions(n, rng)
        with tempfile.TemporaryDirectory() as tmp:
            write_shards(Path(tmp), rows, {"schema": "kevinz_distill_v1", "phase1_environment_version": "v"})
            data = T.Data([tmp])
        b = data.batch(np.arange(n), torch, torch.device("cpu"))
        b.role = torch.tensor([0, 1, 0, 1, 0, 0])
        return b

    def test_arch_agnostic_loss_equals_the_old_resnet_arithmetic(self):
        import torch

        args = SimpleNamespace(student_weight=0.5, value_scale=1.0, value_mix=0.5, value_coef=0.5)
        with coach_environ():
            agent = coach_agent()
            b = self._batch()
            new = T.losses(agent, None, b, args, torch)
            old = old_losses(agent, None, b, args, torch)
        for k in ("ce", "kl", "value_mse", "top1", "total"):
            self.assertTrue(torch.equal(new[k], old[k]), (k, float(new[k].detach()), float(old[k].detach())))

    def test_value_norm_standardises_the_value_loss(self):
        import torch

        with coach_environ():
            agent = coach_agent()
            b = self._batch()
            args = SimpleNamespace(student_weight=1.0, value_scale=1.0, value_mix=1.0, value_coef=0.25,
                                   value_norm=(5.0, 40.0))
            out = T.losses(agent, None, b, args, torch)
            v = agent.get_value(b.obs).view(-1)
        torch.testing.assert_close(out["value_mse"], (((v - b.value) / 40.0) ** 2).mean())
        torch.testing.assert_close(out["total"], out["ce"] + 0.25 * out["value_mse"])
        with tempfile.TemporaryDirectory() as tmp:
            torch.save({"return_mean": torch.tensor(5.0), "return_sq_mean": torch.tensor(2525.0)}, Path(tmp) / "pc.pt")
            mean, std = T.value_norm_from(Path(tmp) / "pc.pt", torch)
            self.assertAlmostEqual(mean, 5.0)
            self.assertAlmostEqual(std, 50.0, places=4)
            torch.save({"return_mean": torch.tensor(2.0), "return_sq_mean": torch.tensor(4.1)}, Path(tmp) / "flat.pt")
            self.assertEqual(T.value_norm_from(Path(tmp) / "flat.pt", torch)[1], 1.0)  # floored as the critic's

    def test_unknown_arch_refused_via_agent_factory(self):
        args = T.parse_args(["--data", "d", "--out", "o", "--interface", "i", "--network-arch", "nonsense"])
        with coach_environ(), self.assertRaises(SystemExit):
            T.make_networks(args, COACH_META, __import__("torch"))
        self.assertEqual(T.parse_args(["--data", "d", "--out", "o", "--interface", "i"]).network_arch,
                         "spatial_resnet_composed")


class HeldOutTest(unittest.TestCase):
    def test_stable_across_rounds(self):
        r0 = np.arange(3_000_000, 3_004_000)
        both = np.concatenate([r0, np.arange(4_000_000, 4_001_000)])
        h0, h1 = set(T.stable_held_out(r0).tolist()), set(T.stable_held_out(both).tolist())
        self.assertAlmostEqual(len(h0) / len(r0), 0.05, delta=0.015)
        self.assertEqual(h1 & set(r0.tolist()), h0)  # adding a round never moves an earlier game into held-out


    def test_no_fallback_game_for_small_rounds(self):
        """Review finding 3: a small round where nothing hashes in held out games[:1], which became training data once
        combined with a bigger round. Now each game is held out in every data set containing it, or in none."""
        small = np.arange(4_000_000, 4_000_012)
        big = np.arange(3_000_000, 3_004_000)
        hashed = set(T.stable_held_out(np.concatenate([small, big])).tolist())
        alone = set(T.stable_held_out(small).tolist())
        self.assertEqual(alone, hashed & set(small.tolist()))
        lone = next(g for g in range(4_000_000, 4_100_000) if g not in set(T.stable_held_out(np.array([g])).tolist()))
        self.assertEqual(len(T.stable_held_out(np.array([lone]))), 0)

    def test_missing_held_out_groups_reported(self):
        data = SimpleNamespace(role=np.array([0, 0, 1, 1, 0]), opponent=np.array([0, 1, 2, 2, 0]),
                               meta={"opponent_codes": G.OPPONENT_CODES})
        out = T.held_out_missing(data, np.array([0, 1, 2, 3]), np.array([4]))
        self.assertEqual(out, {"roles": ["student"], "opponents": ["champion_polybots:sample", "rush"]})
        self.assertEqual(T.held_out_missing(data, np.array([0]), np.array([4])), {})


class TrainEndToEndTest(unittest.TestCase):
    def test_distil_into_a_fresh_resnet(self):
        """train.main on synthetic coach-v1 shards: copied privileged critic, EMA, per-opponent agreement, a
        checkpoint that loads back through make_agent from its own sidecar."""
        import torch
        from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
        from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic

        rng = np.random.default_rng(11)
        rows = synthetic_positions(120, rng)
        with tempfile.TemporaryDirectory() as tmp, coach_environ():
            tmp = Path(tmp)
            iface = tmp / "teacher.cleanrl_model"
            iface.write_bytes(b"")
            Path(str(iface) + ".action_interface.json").write_text(json.dumps(COACH_META))
            pc = PrivilegedCritic(22423, value_norm=True)
            pc.return_mean.fill_(5.0)
            pc.return_sq_mean.fill_(2300.0)
            pc_path = tmp / "teacher.cleanrl_model.privileged_critic.pt"
            torch.save(pc.state_dict(), pc_path)
            meta = {"schema": "kevinz_distill_v1", "phase1_environment_version": COACH_VERSION, "engine": "polybots",
                    "interface_env": "checkpoint", "teacher": "teacher", "teacher_credit": "PolyAI checkpoint (ours)",
                    "teacher_sha256": "abc", "opponent_codes": G.OPPONENT_CODES}
            write_shards(tmp / "data", rows, meta)
            out = tmp / "student"
            with mock.patch.dict(os.environ, {k: "" for k in INTERFACE_VARS[:4]}):  # train.py sets the interface
                for k in INTERFACE_VARS[:4]:
                    os.environ.pop(k)
                T.main(["--data", str(tmp / "data"), "--out", str(out), "--interface", str(iface),
                        "--network-arch", "spatial_resnet_composed", "--epochs", "0.5", "--batch-size", "16",
                        "--value-mix", "1.0", "--value-coef", "0.25", "--value-norm-from", str(pc_path),
                        "--min-expressed", "0.0", "--no-priv-critic", "--copy-privileged-critic", str(pc_path),
                        "--ema-decay", "0.9", "--eval-every", "0.25", "--threads", "1", "--seed", "3"])
                model = Path(str(out) + ".cleanrl_model")
                side = read_checkpoint_metadata(str(model))
                self.assertEqual(side["network_arch"], "spatial_resnet_composed")
                self.assertEqual(side["phase1_environment_version"], COACH_VERSION)
                self.assertEqual(side["privileged_critic"], "privileged_critic_v2")
                self.assertEqual(side["privileged_critic_init"], "copied:" + T.file_sha256(pc_path))
                self.assertNotIn("resumed_from", side)  # the teacher's own training record is not the student's
                dist = side["distillation"]
                self.assertEqual(dist["teacher_credit"], "PolyAI checkpoint (ours)")
                self.assertIn(dist["weights"], ("raw", "ema"))
                self.assertEqual(Path(str(model) + ".privileged_critic.pt").read_bytes(), pc_path.read_bytes())
                report = json.loads(Path(str(out) + ".train.json").read_text())
                self.assertTrue(all("ema" in h for h in report["history"][1:]))
                self.assertEqual(set(report["held_out_top1_groups"]["by_role"]), {"teacher"})
                self.assertTrue(set(report["held_out_top1_groups"]["by_opponent"]) <= set(G.OPPONENT_CODES))
                agent = coach_agent(side["network_arch"])
                agent.load_state_dict(torch.load(model, map_location="cpu", weights_only=True))


def policy_meta(**kw):
    meta = {"schema": "kevinz_distill_v1", "phase1_environment_version": COACH_VERSION, "engine": "polybots",
            "interface_env": "checkpoint", "teacher": "teacher", "teacher_sha256": "abc",
            "opponent_codes": G.OPPONENT_CODES, "worker": 0}
    meta.update(kw)
    return meta


class ValueDefaultsTest(unittest.TestCase):
    """Review finding 1: kevinz value defaults (--value-mix 0.5, no standardisation) on return-unit targets."""

    def _args(self, *extra):
        return T.parse_args(["--data", "d", "--out", "o", "--interface", "i", *extra])

    def test_kevinz_default_unchanged(self):
        self.assertEqual(T.resolve_value_args(self._args(), {"schema": "kevinz_distill_v1"}).value_mix, 0.5)
        self.assertEqual(T.resolve_value_args(self._args("--value-mix", "0.3"), {}).value_mix, 0.3)

    def test_policy_distill_data(self):
        ours = {"interface_env": "checkpoint"}
        with self.assertRaises(SystemExit):  # the default value loss in return units, unstandardised
            T.resolve_value_args(self._args(), ours)
        with self.assertRaises(SystemExit):  # mixing return units with +-1 outcomes
            T.resolve_value_args(self._args("--value-mix", "0.5", "--value-norm-from", "pc.pt"), ours)
        self.assertEqual(T.resolve_value_args(self._args("--value-norm-from", "pc.pt"), ours).value_mix, 1.0)
        self.assertEqual(T.resolve_value_args(self._args("--value-coef", "0"), ours).value_mix, 1.0)

    def test_main_refuses_before_training(self):
        rows = synthetic_positions(10, np.random.default_rng(1))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            iface = tmp / "teacher.cleanrl_model"
            iface.write_bytes(b"")
            Path(str(iface) + ".action_interface.json").write_text(json.dumps(COACH_META))
            write_shards(tmp / "data", rows, policy_meta())
            with self.assertRaises(SystemExit) as cm:
                T.main(["--data", str(tmp / "data"), "--out", str(tmp / "s"), "--interface", str(iface)])
            self.assertIn("--value-norm-from", str(cm.exception))
            self.assertFalse(Path(str(tmp / "s") + ".cleanrl_model").exists())

    def test_privileged_critic_loss_standardised_too(self):
        import torch

        with coach_environ():
            agent = coach_agent()
            b = LossTest()._batch()
            critic = torch.nn.Linear(22423, 1)
            args = SimpleNamespace(student_weight=1.0, value_scale=1.0, value_mix=1.0, value_coef=0.25,
                                   value_norm=(5.0, 40.0))
            out = T.losses(agent, critic, b, args, torch)
            pv = critic(b.priv).view(-1)
        torch.testing.assert_close(out["priv_value_mse"], (((pv - b.value) / 40.0) ** 2).mean())


class StaleShardsTest(unittest.TestCase):
    """Review finding 2 (and 8: overlapping seed ranges): stale or foreign shards are refused, not silently mixed."""

    def test_generator_refuses_a_folder_with_this_workers_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            G.prepare_out(out / "missing", 0, False)  # a new folder is fine
            (out / "w000_s0005.npz").write_bytes(b"")
            (out / "w001_s0000.npz").write_bytes(b"")
            with self.assertRaises(SystemExit):
                G.prepare_out(out, 0, False)
            G.prepare_out(out, 2, False)  # another worker's files are not this worker's
            G.prepare_out(out, 0, True)
            self.assertEqual(sorted(f.name for f in out.iterdir()), ["w001_s0000.npz"])

    def test_data_refuses_two_runs_of_one_worker(self):
        rng = np.random.default_rng(2)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "r0"
            w = ShardWriter(folder, 0, 10_000, policy_meta(run_id="new"), extra_fields=G.EXTRA_FIELDS)
            w.add(synthetic_positions(10, rng)); w.flush()
            stale = ShardWriter(folder, 0, 10_000, policy_meta(run_id="old"), extra_fields=G.EXTRA_FIELDS)
            stale.index = 5
            stale.add(synthetic_positions(10, rng, game_base=3_000_050)); stale.flush()
            with self.assertRaises(SystemExit) as cm:
                T.Data([str(folder)])
            self.assertIn("stale", str(cm.exception))

    def test_data_refuses_mixed_teachers_and_overlapping_games(self):
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_shards(tmp / "a", synthetic_positions(10, rng), policy_meta(run_id="a"))
            write_shards(tmp / "b", synthetic_positions(10, rng, game_base=4_000_000),
                         policy_meta(run_id="b", teacher_sha256="other"))
            write_shards(tmp / "c", synthetic_positions(10, rng), policy_meta(run_id="c"))  # same map seeds as a
            write_shards(tmp / "d", synthetic_positions(10, rng, game_base=5_000_000), policy_meta(run_id="d"))
            with self.assertRaises(SystemExit) as cm:
                T.Data([str(tmp / "a"), str(tmp / "b")])
            self.assertIn("teacher", str(cm.exception))
            with self.assertRaises(SystemExit) as cm:
                T.Data([str(tmp / "a"), str(tmp / "c")])
            self.assertIn("game", str(cm.exception))
            self.assertEqual(T.Data([str(tmp / "a"), str(tmp / "d")]).n, 20)

    def test_shards_without_run_id_still_load(self):
        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as tmp:
            meta = policy_meta()
            meta.pop("worker")
            write_shards(Path(tmp), synthetic_positions(10, rng), meta)
            self.assertEqual(T.Data([tmp]).n, 10)

    def test_kevinz_data_unchecked(self):
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rows = synthetic_positions(10, rng)
            for d in ("a", "b"):  # the same game ids twice: kevinz data keeps its old (unchecked) behaviour
                write_shards(tmp / d, rows, {"schema": "kevinz_distill_v1", "phase1_environment_version": "v",
                                             "teacher_sha256": d}, extra=False)
            self.assertEqual(T.Data([str(tmp / "a"), str(tmp / "b")]).n, 20)


class SeedBoundTest(unittest.TestCase):
    def test_seed_must_fit_int32(self):
        """Review finding 8: a seed base past int32 failed only at the first flush, after the games were played."""
        self.assertEqual(G.check_seed(2**31 - 1), 2**31 - 1)
        with self.assertRaises(ValueError):
            G.check_seed(2**31)
        with self.assertRaises(SystemExit):
            G.parse_args(["--teacher", "t", "--out", "o", "--seed-base", str(2**31 - 5), "--games", "10"])


class EmaTest(unittest.TestCase):
    """Review finding 4: EMA warm-up and the sidecar's metrics of the weights actually written."""

    def test_decay_warm_up(self):
        self.assertAlmostEqual(T.ema_decay_at(0.999, 1), 2 / 11)
        self.assertAlmostEqual(T.ema_decay_at(0.999, 100_000), 0.999)
        init_share = np.prod([T.ema_decay_at(0.999, s) for s in range(1, 375)])
        self.assertLess(init_share, 1e-3)  # a plain EMA keeps 0.999**374 ~ 0.69 on the random init
        self.assertGreater(0.999 ** 374, 0.68)

    def test_held_out_of_written_weights(self):
        h = [{"step": 10, "epoch": 0.5, "kl": 0.9, "top1": 0.4, "ema": {"kl": 0.8, "top1": 0.45}}]
        self.assertEqual(T.held_out_of(h, "raw"), h[-1])
        ema = T.held_out_of(h, "ema")
        self.assertEqual((ema["kl"], ema["top1"], ema["step"]), (0.8, 0.45, 10))
        self.assertEqual(ema["raw"], {"kl": 0.9, "top1": 0.4})
        self.assertIsNone(T.held_out_of([], "raw"))


class FeatsDtypeTest(unittest.TestCase):
    def test_float32_keeps_teacher_features(self):
        """Review finding 5: float16 storage rounds the features the teacher labelled; --feats-dtype float32 keeps them."""
        rows = synthetic_positions(6, np.random.default_rng(6))
        for r in rows:
            r["feats"][:, 0] = 1.0 + 1e-3 * np.arange(len(r["feats"]))  # not representable in float16
        with tempfile.TemporaryDirectory() as tmp:
            write_shards(Path(tmp), rows, policy_meta())
            exact = np.concatenate([r["feats"] for r in rows])
            self.assertGreater(np.abs(T.Data([tmp]).feats.astype(np.float32) - exact).max(), 1e-4)  # default: float16
            np.testing.assert_array_equal(T.Data([tmp], feats_dtype="float32").feats, exact)
        self.assertEqual(T.parse_args(["--data", "d", "--out", "o", "--interface", "i"]).feats_dtype, "float16")


class AgentInterfaceTest(unittest.TestCase):
    def test_architecture_without_the_trainer_interface_refused(self):
        """Review finding 10: an architecture without the calls train.py makes is refused when built, not mid-run."""
        class NoDistribution:
            def get_action_and_value(self, x, action=None, selected_slot=None):
                return None

        with self.assertRaises(SystemExit) as cm:
            T.check_agent_interface(NoDistribution(), "toy")
        self.assertIn("return_distribution", str(cm.exception))
        self.assertIn("get_action_distribution", str(cm.exception))
        with coach_environ():
            T.check_agent_interface(coach_agent(), "spatial_resnet_composed")  # the ResNet passes


class SnapshotParityTest(unittest.TestCase):
    def test_slot_probs_match_snapshot_opponent_act(self):
        """Review finding 6: the labels against SnapshotOpponent.act itself (argmax, and a sample with the same
        generator state), not against a copy of the same call."""
        import torch
        from pol_env.Tribes.py.combat_selfplay import SnapshotOpponent

        with coach_environ():
            agent = coach_agent(seed=4).eval()
            snap = SnapshotOpponent.__new__(SnapshotOpponent)
            snap.agent, snap._torch, snap.strip, snap.id_map = agent, torch, None, None
            snap.temperature, snap.pick_rank = 1.0, 0
            snap.generator = torch.Generator().manual_seed(0)
            rng = np.random.default_rng(8)
            for r in synthetic_positions(5, rng):
                k = len(r["ids"])
                ids = np.zeros(12, np.int64); ids[:k] = r["ids"]
                valid = np.arange(12) < k
                feats = np.zeros((12, 161), np.float32); feats[:k] = r["feats"]
                probs, top = G.slot_probs(agent, r["obs"], ids, valid, feats, torch)
                snap.deterministic = True
                self.assertEqual(snap.act(r["obs"], ids, valid, feats), int(ids[top]))
                snap.deterministic = False
                snap.reseed(77)
                sampled = snap.act(r["obs"], ids, valid, feats)
                expect = int(torch.multinomial(torch.as_tensor(probs), 1,
                                               generator=torch.Generator().manual_seed(77)).item())
                self.assertEqual(sampled, int(ids[expect]))


@unittest.skipUnless(os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1", "set POLYVISION_RUN_JAVA_TESTS=1 (starts the JVM)")
class GenerateJavaTest(unittest.TestCase):
    """Two real games (teacher s11 vs rush, JDK 11 on PATH): shards train.Data loads, labels well formed."""

    def test_two_games(self):
        import subprocess

        from tools.batched.record_traces import S11_DEFAULT

        if not Path(S11_DEFAULT).exists():
            self.skipTest(f"no s11 checkpoint at {S11_DEFAULT} (POLYVISION_BATCHED_S11)")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "data"
            subprocess.run([sys.executable, "-W", "ignore::RuntimeWarning", str(REPO_ROOT / "tools/policy_distill/generate.py"),
                            "--teacher", str(S11_DEFAULT), "--out", str(out), "--games", "2", "--seed-base", "3990000",
                            "--opponent-weights", "rush=1", "--teacher-greedy-prob", "0.5"],
                           check=True, cwd=REPO_ROOT, capture_output=True, text=True, timeout=600)
            data = T.Data([str(out)])
            self.assertGreater(data.n, 10)
            self.assertEqual(data.meta["interface_env"], "checkpoint")
            sums = np.add.reduceat(data.teacher.astype(np.float64), data.start)
            np.testing.assert_allclose(sums, 1.0, atol=1e-5)
            self.assertTrue(((data.chosen >= 0) & (data.chosen < data.count)).all())
            self.assertTrue(np.isfinite(data.value).all())
            self.assertIsNotNone(data.priv)
            self.assertEqual(data.priv.dim, data.obs.dim)
            self.assertEqual(set(np.unique(data.game).tolist()), {3_990_000, 3_990_001})
            self.assertEqual(set(np.unique(data.opponent).tolist()), {G.OPPONENT_CODES["rush"]})
            stats = json.loads((out / "w000_stats.json").read_text())
            self.assertEqual(stats["games"], 2)


if __name__ == "__main__":
    unittest.main()
