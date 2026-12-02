"""Distillation of kevinz917's bots (tools/kevinz_distill): the pure pieces. Their engine is not needed."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.kevinz_distill.generate import ChampionTeacher, greedy_row, parse_args, seat_tribes, teacher_over_slots  # noqa: E402
from tools.kevinz_distill.train import CSR  # noqa: E402


class CSRTest(unittest.TestCase):
    def test_rows_round_trip(self):
        rng = np.random.default_rng(0)
        a = rng.random((50, 30)).astype(np.float32)
        a[a < 0.9] = 0
        b = rng.random((20, 30)).astype(np.float32)
        b[b < 0.8] = 0
        c = CSR(30)
        c.add(a)
        c.add(b)
        c.finish()
        full = np.concatenate([a, b])
        rows = np.array([0, 69, 3, 50, 3])
        np.testing.assert_array_equal(c.dense(rows), full[rows])


class TeacherSlotsTest(unittest.TestCase):
    def test_mass_and_unexpressed(self):
        # four move rows; our three legal actions translate rows 2, 0 and 3 (row 1 is a kind we cannot express)
        p_rows = np.array([0.1, 0.3, 0.4, 0.2])
        tr = SimpleNamespace(arena_index=[2, 0, 3])
        enc = SimpleNamespace(valid=np.array([True, True, False, True]), ids=np.array([7, 5, 0, 9]),
                              id_to_raw={7: 0, 5: 1, 9: 2})
        p, unexpressed, by_kind, rows = teacher_over_slots(np.log(p_rows), tr, enc, ["Move", "ClearForest", "Attack", "End"])
        np.testing.assert_allclose(p, [0.4, 0.1, 0.2], rtol=1e-6)
        np.testing.assert_array_equal(rows, [2, 0, 3])
        self.assertAlmostEqual(unexpressed, 0.3, places=6)
        self.assertEqual(list(by_kind), ["ClearForest"])

    def test_greedy_is_sequential(self):
        # family 0 has more total mass (0.55) than family 1 (0.45) though family 1 holds the single largest move
        fam = np.array([0, 0, 0, 1])
        src = np.array([0, 1, 1, 0])
        lp = np.log(np.array([0.15, 0.2, 0.2, 0.45]))
        self.assertIn(greedy_row(fam, src, lp), (1, 2))  # source 1 (0.4) beats source 0 (0.15)

    def test_greedy_never_picks_an_unlabelled_row(self):
        # rows outside the champion's catalog (Resign, a duplicate) have log p -inf and family -1
        fam = np.array([-1, 0, 0])
        src = np.array([-1, 3, 4])
        lp = np.array([-np.inf, np.log(0.3), np.log(0.7)])
        self.assertEqual(greedy_row(fam, src, lp), 2)


class PolybotsSeatsTest(unittest.TestCase):
    def test_learner_tribe_alternates_seats_against_bardur(self):
        args = parse_args(["--out", "x", "--interface", "y", "--engine", "polybots"])
        self.assertEqual((args.learner_tribe, args.record), ("oumaji", "learner"))
        self.assertEqual(seat_tribes(args, 0), (1, (10, 4)))
        self.assertEqual(seat_tribes(args, 1), (2, (4, 10)))

    def test_their_engine_stays_a_bardur_mirror(self):
        args = parse_args(["--out", "x", "--interface", "y"])
        self.assertEqual(seat_tribes(args, 1), (2, (4, 4)))

    def test_polybots_needs_the_champion(self):
        with self.assertRaises(SystemExit):
            parse_args(["--out", "x", "--interface", "y", "--engine", "polybots", "--teacher", "hero-1v1"])


class ChampionTeacherTest(unittest.TestCase):
    def test_label_maps_catalog_entries_to_move_rows(self):
        from tools.kevinz_bot import champion as kc

        teacher = ChampionTeacher.__new__(ChampionTeacher)
        teacher.views = {}
        cat = kc.Catalog({(0, 1, 2): 2, (0, 1, 3): 0}, {"Resign": 1}, 0)
        teacher._view = lambda game, turn: ({"turn": 5}, None, None, cat)
        teacher.policy = SimpleNamespace(label=lambda b, g, c, n: ({(0, 1, 2): np.log(0.25), (0, 1, 3): np.log(0.75)}, 0.4))
        game = SimpleNamespace(mover=lambda: 2)
        turn = SimpleNamespace(moves=np.zeros((3, 4)), size=11)
        row_logp, value, fam, src, rnd = teacher.label(game, turn)
        np.testing.assert_allclose(np.exp(row_logp), [0.75, 0.0, 0.25])
        np.testing.assert_array_equal(fam, [0, -1, 0])
        self.assertEqual((value, rnd, teacher.views), (0.4, 5, {2: 5}))


class NetworkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("POLYVISION_RULES", "polytopia_2_15")

    def _agent(self, arch):
        import gymnasium as gym
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.spatial_agent import observation_sizes

        ch, sc = observation_sizes()
        ad = SimpleNamespace(single_observation_space=gym.spaces.Box(-1, 1, (ch * 121 + sc,)),
                             single_action_space=gym.spaces.Discrete(93454))
        return make_agent(ad, network_arch=arch, actor_mode="legal_features", max_legal_actions=512,
                          legal_action_feature_dim=47), ch * 121 + sc

    def test_default_keys_unchanged_and_wide_runs(self):
        import torch

        small, dim = self._agent("spatial_resnet_composed")
        self.assertEqual(sum(p.numel() for p in small.parameters()), 331682)  # the 4M checkpoints' network
        self.assertIn("spatial_backbone.res3.conv2.weight", small.state_dict())
        wide, _ = self._agent("spatial_resnet_composed_wide")
        self.assertIn("spatial_backbone.res6.conv2.weight", wide.state_dict())
        x = torch.zeros(2, dim)
        ids = torch.tensor([[0, 5, 0], [1, 2, 3]])
        valid = torch.tensor([[True, True, False], [True, True, True]])
        feats = torch.rand(2, 3, 47)
        for agent in (small, wide):
            d = agent.get_action_distribution(x, legal_global_ids=ids, legal_action_valid_mask=valid,
                                              legal_action_features=feats)
            self.assertEqual(tuple(d.logits.shape), (2, 3))


if __name__ == "__main__":
    unittest.main()



class SetupEncoderTest(unittest.TestCase):
    def test_interface_settings_come_from_the_checkpoint(self):
        # setup_encoder with the JVM stubbed out. It once called a polybots_env helper that does not exist
        # (checkpoint_wrapper_settings), which only failed when real data generation started.
        import json
        import shutil
        import tempfile
        from unittest import mock
        from pol_env.Tribes.py import polybots_env as pe
        from pol_env.Tribes.py.environment_contract import (
            COMBAT_EXTRA_ACTIONS_ENV_VAR, COMBAT_RULES_OFF_ENV_VAR, UNIT_STATUS_ENV_VAR,
        )
        from tools.kevinz_distill import generate

        sidecar = Path(__file__).resolve().parent / "data" / "riders8m_action_interface.json"
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch.object(pe, "start_tribes_wrapper", return_value="wrapper") as start, \
                mock.patch.object(pe, "WrapperEncoder", side_effect=lambda w: ("encoder", w)):
            model = Path(d) / "riders.cleanrl_model"
            shutil.copy(sidecar, str(model) + ".action_interface.json")
            encoder, meta, settings, horizon = generate.setup_encoder(model)
            self.assertEqual(encoder, ("encoder", "wrapper"))
            self.assertEqual(start.call_count, 1)
            self.assertEqual(settings[UNIT_STATUS_ENV_VAR], "1")
            self.assertIn("BUILD_ROAD", settings[COMBAT_EXTRA_ACTIONS_ENV_VAR])
            self.assertEqual(len(settings[COMBAT_RULES_OFF_ENV_VAR].split(",")), 6)
            self.assertEqual(os.environ[UNIT_STATUS_ENV_VAR], "1")
        self.assertEqual(meta["phase1_environment_version"], json.loads(sidecar.read_text())["phase1_environment_version"])


class RidersInterfaceNetworkTest(unittest.TestCase):
    def test_make_networks_builds_the_riders_8m_network(self):
        # The riders 8M's observation has unit-status planes (7,300 values); make_networks once applied only the
        # rules, so the network expected the default layout and refused it.
        import json
        import torch
        from unittest import mock
        from tools.kevinz_distill import train

        meta = json.loads((Path(__file__).resolve().parent / "data" / "riders8m_action_interface.json").read_text())
        args = SimpleNamespace(network_arch="spatial_resnet_composed", init_from=None, no_priv_critic=True)
        with mock.patch.dict(os.environ, {}, clear=False):
            agent, critic = train.make_networks(args, meta, torch)
        self.assertEqual(agent.spatial_channels * 121, int(meta["observation_dim"]) - 161)  # 161 scalars (2.15 rules)
        obs = torch.zeros(2, int(meta["observation_dim"]))
        self.assertEqual(agent.encode_state(obs, return_grid=True)[0].shape[0], 2)
        self.assertIsNone(critic)


class PairAfterTheFactTest(unittest.TestCase):
    def test_pairs_two_folders(self):
        import json
        import tempfile
        from tools import pair_polybots_evals

        def write(folder, wins):
            folder.mkdir()
            with open(folder / "episodes.jsonl", "w") as fh:
                for seed, win in enumerate(wins, 1):
                    fh.write(json.dumps({"opponent": "kevinz:champion", "seed": seed, "seat": 1, "map": 1,
                                         "win": win}) + "\n")

        with tempfile.TemporaryDirectory() as d:
            cand, base = Path(d) / "cand", Path(d) / "base"
            write(cand, [1, 1, 0, 0])
            write(base, [0, 1, 0, 0])
            out = pair_polybots_evals.main([str(cand), str(base)])["by_opponent"]["kevinz:champion"]
            self.assertEqual((out["games"], out["candidate_only_wins"], out["baseline_only_wins"]), (4, 1, 0))
            self.assertAlmostEqual(out["difference"], 0.25)
            self.assertTrue((cand / "paired.json").is_file())
            (base / "config.json").write_text(json.dumps({"engine": "polybots", "learner_tribe": "imperius"}))
            with self.assertRaises(SystemExit):
                pair_polybots_evals.main([str(cand), str(base), "--no-write"])
