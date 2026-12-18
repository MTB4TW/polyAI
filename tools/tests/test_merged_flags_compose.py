"""The tribes12 builder branches composed (merger check; docs/tribes-maps/REPORT.md).

- every contract / arch suffix is distinct and none is a substring of another (the checks use `in`);
- every map-scaled env flag with any-size, N players and all-opponent views gives one version holding every suffix;
- spatial_resnet_any with every new head at once (+nseat_value +factored_scorer +coord_planes_v1 +stratz_v1
  +seat_rank), 7 relative legal-feature columns and the 3 any-size int columns: a CPU forward and one PPO update
  (seat-placement loss on) run and change the weights while staying finite; the same without z under the
  per-channel observation normaliser (strategy z refuses --norm-obs);
- flags off: the plain arch builds none of the new modules and draws the same initial weights as a direct build.
Pure (no engine, no JVM). All numbers here are diagnostics of the code, not results.
"""

import copy
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

PHASE1_N = 63913
B, K, F = 24, 16, 47
ALL_HEADS = "spatial_resnet_any+nseat_value+factored_scorer+coord_planes_v1+stratz_v1+seat_rank"


def _clean_env(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("POLYVISION_")}
    env.update(extra)
    return patch.dict(os.environ, env, clear=True)


def _all_suffixes():
    from pol_env.Tribes.py import environment_contract as EC
    from py_rl.cleanrl.cleanrl import agent_factory as AF
    from py_rl.cleanrl.cleanrl import privileged_critic as PC
    from py_rl.cleanrl.cleanrl import spatial_any as SA
    from py_rl.cleanrl.cleanrl import strategy_z as SZ

    out = {}
    for mod in (EC, AF, PC, SA, SZ):
        for name in dir(mod):
            v = getattr(mod, name)
            if name.endswith("_SUFFIX") and isinstance(v, str) and v.startswith("+"):
                out.setdefault(v, set()).add(f"{mod.__name__.rsplit('.', 1)[-1]}.{name}")
    return out


class SuffixTest(unittest.TestCase):
    def test_suffixes_distinct_and_not_nested(self):
        sufs = _all_suffixes()
        for need in ("+episode_caps_v1", "+uncapped_cities_v1", "+game_turns_v1", "+relative_features_v1",
                     "+factored_scorer", "+coord_planes_v1", "+stratz_v1", "+seat_rank", "+all_opp_views_v1"):
            self.assertIn(need, sufs)
        values = sorted(sufs)
        for a in values:
            for b in values:
                if a != b:
                    self.assertNotIn(a, b, f"{a} ({sufs[a]}) is inside {b} ({sufs[b]})")

    def test_every_env_flag_folds_into_one_version(self):
        from pol_env.Tribes.py import environment_contract as EC
        from pol_env.Tribes.py import map_scaling as MS

        env = {"POLYVISION_ENGINE": "polybots", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_PHASE": "2",
               "POLYVISION_ANY_SIZE": "1", "POLYVISION_N_PLAYERS": "1", "POLYVISION_ALL_OPPONENT_VIEWS": "1",
               "POLYVISION_SCALE_EPISODE_CAPS": "1", "POLYVISION_AREA_SHAPING": "1",
               "POLYVISION_UNCAPPED_CITIES": "1", "POLYVISION_GAME_TURNS": "side", "POLYVISION_RELATIVE_FEATURES": "1"}
        with _clean_env(env):
            self.assertTrue(EC.resolve_all_opponent_views())
            self.assertEqual(EC.resolve_area_shaping(), 1.0)
            base = "phase1_v9+any_size_v1+rules_x"
            v = EC.n_players_version(MS.version_suffixes(base))
            for s in (EC.EPISODE_CAPS_VERSION_SUFFIX, EC.UNCAPPED_CITIES_VERSION_SUFFIX, EC.GAME_TURNS_VERSION_SUFFIX,
                      EC.RELATIVE_FEATURES_VERSION_SUFFIX, EC.N_PLAYERS_VERSION_SUFFIX):
                self.assertEqual(v.count(s), 1, v)
            self.assertTrue(v.endswith("+rules_x"), v)  # every suffix goes before "+rules_"
            self.assertEqual(EC.n_players_version(MS.version_suffixes(v)), v)  # idempotent
        with _clean_env({}):
            self.assertEqual(MS.version_suffixes("phase1_v9+rules_x"), "phase1_v9+rules_x")


class _S:
    def scale(self, loss):
        return loss

    def unscale_(self, o):
        pass

    def step(self, o):
        o.step()

    def update(self):
        pass


class _P:
    def add(self, *a):
        pass


def _make(arch, feat, observation_normalization=None, seed=0):
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent

    torch.manual_seed(seed)
    envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=PHASE1_N))
    return make_agent(envs, network_arch=arch, observation_normalization=observation_normalization,
                      max_legal_actions=512, legal_action_feature_dim=feat + 3, legal_int_columns=True,
                      board_size=11)


class ComposedNetworkTest(unittest.TestCase):
    def setUp(self):
        self._env = _clean_env({"POLYVISION_RULES": "tribes_2020"})
        self._env.start()

    def tearDown(self):
        self._env.stop()

    def _batch(self, pol, feat, z_dim):
        from py_rl.cleanrl.cleanrl.spatial_any import append_legal_int_columns

        rng = np.random.default_rng(1)
        D = pol.spatial_dim + pol.scalar_dim
        obs = torch.as_tensor(rng.random((B, D)) * 0.5, dtype=torch.float32)
        col = pol.scalar_dim - 1
        pol.n_seats_index = col
        seats = torch.as_tensor(rng.integers(2, 5, size=B))
        obs[:, pol.spatial_dim + col] = seats / 4.0
        if z_dim:
            z = torch.as_tensor(rng.random((B, z_dim)) < 0.2, dtype=torch.float32)
            obs = torch.cat([obs, z], dim=1)
        n_types = pol.action_type_embedding.num_embeddings
        f = torch.as_tensor(rng.random((B, K, feat)), dtype=torch.float32)
        feats = append_legal_int_columns(f, torch.as_tensor(rng.integers(0, n_types, (B, K))),
                                         torch.as_tensor(rng.integers(-1, 121, (B, K))),
                                         torch.as_tensor(rng.integers(-1, 121, (B, K))))
        ids = torch.as_tensor(rng.integers(0, PHASE1_N, size=(B, K)), dtype=torch.long)
        valid = torch.ones(B, K, dtype=torch.bool)
        places = torch.full((B, 4), float("nan"))
        for i in range(B):
            if i % 5 == 4:
                continue
            n = int(seats[i])
            places[i, :n] = torch.as_tensor(rng.permutation(n) + 1.0, dtype=torch.float32)
            places[i, n:] = 0.0
        return obs, ids, valid, feats, places

    def _forward_and_update(self, agent, feat, z_dim):
        from py_rl.cleanrl.cleanrl.agent_factory import unwrap_policy
        from py_rl.cleanrl.cleanrl.ppo import Args
        from py_rl.cleanrl.cleanrl.ppo_update import UpdateBatch, UpdateState, run_ppo_update

        pol = unwrap_policy(agent)
        obs, ids, valid, feats, places = self._batch(pol, feat, z_dim)
        slots = torch.zeros(B, dtype=torch.long)
        with torch.no_grad():
            _, slot, logp, ent, v = agent.get_action_and_value(obs, legal_global_ids=ids, legal_action_valid_mask=valid,
                                                               legal_action_features=feats)
            self.assertTrue(torch.isfinite(logp).all() and torch.isfinite(v).all() and torch.isfinite(ent).all())
            _, _, logp, _, v = agent.get_action_and_value(obs, legal_global_ids=ids, legal_action_valid_mask=valid,
                                                          legal_action_features=feats, selected_slot=slots)
        before = copy.deepcopy(agent.state_dict())
        opt = torch.optim.Adam(agent.parameters(), lr=1e-3, eps=1e-5)
        st = UpdateState(agent=agent, optimizer=opt, device=torch.device("cpu"), obs_shape=(obs.shape[1],),
                         action_shape=(), action_n=PHASE1_N, legal_trim=0, grad_scaler=_S(),
                         update_autocast_dtype=None, non_critic_params=[], profiler=_P(), privileged_critic=None,
                         privileged_critic_guard=None)
        a = Args()
        a.num_steps, a.num_envs, a.batch_size, a.minibatch_size, a.update_epochs = B, 1, B, B // 2, 1
        a.max_legal_actions, a.legal_action_feature_dim, a.actor_mode = K, feat + 3, "legal_features"
        a.anneal_lr, a.trim_legal_padding, a.target_kl = False, False, None
        a.seat_placement_coef = 0.5
        R = {"obs": obs.view(B, 1, -1), "actions": ids[:, 0].view(B, 1), "logprobs": logp.view(B, 1),
             "rewards": torch.as_tensor(np.random.default_rng(2).normal(size=(B, 1)), dtype=torch.float32),
             "dones": torch.zeros(B, 1), "values": v.view(B, 1), "priv_obs": None,
             "selected_slots": slots.view(B, 1), "teacher_slots": None, "seat_place": places,
             "legal_global_ids": ids.view(B, 1, K), "legal_action_valid_mask": valid.view(B, 1, K),
             "legal_action_features": feats.view(B, 1, K, feat + 3)}
        boot = {"next_obs": obs[-1:].clone(), "next_done": torch.zeros(1), "next_priv_obs": None}
        np.random.seed(3)
        stats = run_ppo_update(st, UpdateBatch(R=R, boot=boot, it=1, rollout_step=B, teacher_coef_now=0.0,
                                               behaviour_net=agent), a)
        after = agent.state_dict()
        for k, t in after.items():
            if t.is_floating_point():
                self.assertTrue(torch.isfinite(t).all(), k)
        changed = [k for k in after if after[k].is_floating_point() and not torch.equal(after[k], before[k])]
        self.assertTrue(changed)
        return dict(stats.logs), changed

    def test_every_new_head_together(self):
        from py_rl.cleanrl.cleanrl.strategy_z import STRATZ_DIM
        from pol_env.Tribes.py.environment_contract import RELATIVE_FEATURE_DIM

        feat = F + RELATIVE_FEATURE_DIM
        agent = _make(ALL_HEADS, feat)
        for attr in ("factored_scorer", "coord_planes", "seat_rank", "nseat_value"):
            self.assertTrue(getattr(agent, attr), attr)
        self.assertEqual(agent.strategy_z_dim, STRATZ_DIM)
        logs, changed = self._forward_and_update(agent, feat, STRATZ_DIM)
        self.assertTrue(any(k.startswith("seat_placement/") for k in logs), sorted(logs))
        for prefix in ("source_scorer.", "seat_rank_head.", "spatial_backbone.coord_stem."):
            self.assertTrue(any(k.startswith(prefix) for k in changed), prefix)

    def test_heads_with_channel_obs_normalisation(self):
        from py_rl.cleanrl.cleanrl.obs_normalization import CHANNEL_OBS_NORMALIZATION_VERSION
        from pol_env.Tribes.py.environment_contract import RELATIVE_FEATURE_DIM

        feat = F + RELATIVE_FEATURE_DIM
        arch = ALL_HEADS.replace("+stratz_v1", "")
        agent = _make(arch, feat, observation_normalization=CHANNEL_OBS_NORMALIZATION_VERSION)
        self._forward_and_update(agent, feat, 0)

    def test_critic_reset_covers_every_value_head(self):
        # POLYVISION_LEAGUE_RESET_CRITIC (CHANGELOG 202) with "+seat_rank" (CHANGELOG 216): the ranking head gives the
        # value above two seats, so an exploiter's critic reset takes it from the start weights too
        from py_rl.cleanrl.cleanrl import league_roles as LR

        start = _make(ALL_HEADS, F, seed=1).state_dict()
        latest = _make(ALL_HEADS, F, seed=2).state_dict()
        out, n = LR.with_start_value_heads(latest, start)
        heads = [k for k in latest if k.startswith(("critic.", "seat_value_head.", "seat_rank_head."))]
        self.assertTrue(any(k.startswith("seat_rank_head.") for k in heads))
        self.assertEqual(n, len(heads))
        for k in latest:
            torch.testing.assert_close(out[k], start[k] if k in heads else latest[k], rtol=0, atol=0, msg=k)

    def test_flags_off_builds_nothing_new(self):
        from py_rl.cleanrl.cleanrl.spatial_any import SpatialAnyAgent

        agent = _make("spatial_resnet_any", F)
        names = list(agent.state_dict())
        for new in ("source_scorer", "seat_rank_head", "coord_stem", "stratz_input"):
            self.assertFalse(any(new in n for n in names), new)
        torch.manual_seed(0)
        envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=PHASE1_N))
        direct = SpatialAnyAgent(envs, max_legal_actions=512, legal_action_feature_dim=F + 3, legal_int_columns=True,
                                 board_size=11)
        self.assertEqual(list(direct.state_dict()), names)
        for (k, p), (_, q) in zip(agent.state_dict().items(), direct.state_dict().items()):
            torch.testing.assert_close(p, q, rtol=0, atol=0, msg=k)


if __name__ == "__main__":
    unittest.main()
