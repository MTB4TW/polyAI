"""nplayers: the per-seat heads' placement loss, the tribe guess on every opponent slot, and every opponent on the
training side (docs/tribes-maps/changelog/nplayers.md).

Pure (no engine, no JVM):
- seat_placement: labels from final infos (N-player keys and the 2-seat outcome fallback), soft ranking / winner
  targets with ties, each rollout row labelled with its own game (several games per slot, a game still running at
  the rollout's end unlabelled, a slot whose counts disagree left unlabelled);
- spatial_resnet_any "+seat_rank": built last (every other parameter equals the "+nseat_value" net of the same seed),
  2-seat positions keep econ11's critic bit for bit, above two seats the value is our expected placement reward;
- init_from: "+seat_rank" may be added, never dropped;
- run_ppo_update: --seat-placement-coef 0 leaves the update bit-identical whatever labels the rollout carries; > 0
  trains the seat heads, also with a privileged critic (whose value replaces the policy's: the heads were frozen);
- --opponent-tribe-aux-all-slots: off is the slot-0 loss exactly; on adds slots 1.. with their own accuracies;
- merge_views / the reward's state: unchanged without the new attributes; with further opponents' views the
  privileged view fills tiles from each of them, names every seat's tribe in the opponent slots, and the enemy side
  is every opponent (kills summed, best score), a stale view patched with the learner's view where it has explored.
Engine (engine_fast; skipped otherwise; dev seeds only): in 3- and 4-seat games EngineGame keeps each seat's last
view only with POLYVISION_ALL_OPPONENT_VIEWS=1, other_turn carries the further seats (never the mover or the next
seat), and a 2-seat game gets no extra views (so 2-seat play is the same with the flag on).
All numbers here are diagnostics of the code, not results.
"""

import copy
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

PHASE1_N = 63913
BASE_ENV = {"POLYVISION_RULES": "tribes_2020"}


def _clean_env(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("POLYVISION_")}
    env.update(extra)
    return patch.dict(os.environ, env, clear=True)


def _have_engine():
    try:
        import engine_fast  # noqa: F401
    except ImportError:
        return False
    return True


def _any_agent(board_size=11, feat=47, n=PHASE1_N, **kw):
    from py_rl.cleanrl.cleanrl.spatial_any import SpatialAnyAgent
    envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=n))
    return SpatialAnyAgent(envs, max_legal_actions=512, legal_action_feature_dim=feat + 3, legal_int_columns=True,
                           board_size=board_size, **kw)


# --- labels ------------------------------------------------------------------------------------------------------------

class PlacementLabelTest(unittest.TestCase):
    def test_places_from_info(self):
        from py_rl.cleanrl.cleanrl.seat_placement import places_from_info
        info = {"polybots_place_off0": 1.5, "polybots_place_off1": 3.0, "polybots_place_off2": 1.5,
                "polybots_place_off3": 0.0, "polybots_n_seats": 3}
        np.testing.assert_array_equal(places_from_info(info), [1.5, 3.0, 1.5, 0.0])
        np.testing.assert_array_equal(places_from_info({"combat_outcome": "win"}), [1, 2, 0, 0])
        np.testing.assert_array_equal(places_from_info({"combat_outcome": "loss"}), [2, 1, 0, 0])
        np.testing.assert_array_equal(places_from_info({"combat_outcome": "timeout"}), [1.5, 1.5, 0, 0])
        self.assertIsNone(places_from_info({"combat_outcome": "ongoing"}))
        self.assertIsNone(places_from_info(None))

    def test_rank_and_win_targets_with_ties(self):
        from py_rl.cleanrl.cleanrl.seat_placement import rank_targets, win_targets
        places = torch.tensor([[1.0, 3.0, 2.0, 0.0],      # a clean ranking of 3
                               [3.0, 1.5, 1.5, 0.0],      # scenario B of REPORT 4.6 (two survivors tie)
                               [4.0, 2.0, 2.0, 2.0],      # 4 seats: one dies, three survive the timeout
                               [1.5, 1.5, 0.0, 0.0]])     # a 2-seat timeout
        t = rank_targets(places)
        torch.testing.assert_close(t[0, 0], torch.tensor([1.0, 0, 0, 0]))
        torch.testing.assert_close(t[0, 1], torch.tensor([0, 0, 1.0, 0]))
        torch.testing.assert_close(t[1, 1], torch.tensor([0.5, 0.5, 0, 0]))
        torch.testing.assert_close(t[1, 0], torch.tensor([0, 0, 1.0, 0]))
        torch.testing.assert_close(t[2, 1], torch.tensor([1 / 3, 1 / 3, 1 / 3, 0]))
        torch.testing.assert_close(t[2, 0], torch.tensor([0, 0, 0, 1.0]))
        torch.testing.assert_close(t[3, 0], torch.tensor([0.5, 0.5, 0, 0]))
        self.assertEqual(float(t[0, 3].sum()), 0.0)  # absent seat
        # every present seat's target sums to 1, and every place of a game is held exactly once in total
        present = places > 0
        torch.testing.assert_close(t.sum(-1)[present], torch.ones(int(present.sum())))
        for i in range(4):
            n = int(present[i].sum())
            torch.testing.assert_close(t[i].sum(0)[:n], torch.ones(n))
        w = win_targets(places)
        torch.testing.assert_close(w[0], torch.tensor([1.0, 0, 0, 0]))
        torch.testing.assert_close(w[1], torch.tensor([0, 0.5, 0.5, 0]))
        torch.testing.assert_close(w[2], torch.tensor([0, 1 / 3, 1 / 3, 1 / 3]))

    def test_rows_take_their_own_games_places(self):
        from py_rl.cleanrl.cleanrl.seat_placement import row_place_targets
        # slot 4: two games end (rows 1 and 4), row 5 is a third game still running; slot 9: one game, its final
        # info has no outcome (unlabelled); slot 7: one ended row but no final info (mismatch: left unlabelled)
        slots = np.array([4, 4, 4, 4, 4, 4, 7, 7, 9, 9])
        done_next = np.array([0, 1, 0, 0, 1, 0, 0, 1, 0, 1], dtype=bool)
        seg_off = np.array([0, 6, 8, 10])
        seg_slots = np.array([4, 7, 9])
        finals = [(4, {"combat_outcome": "win"}), (9, {"combat_outcome": "ongoing"}),
                  (4, {"polybots_place_off0": 2.0, "polybots_place_off1": 1.0, "polybots_place_off2": 3.0,
                       "polybots_place_off3": 0.0, "polybots_n_seats": 3})]
        out, stats = row_place_targets(slots, done_next, seg_off, seg_slots, finals)
        np.testing.assert_array_equal(out[0], [1, 2, 0, 0])
        np.testing.assert_array_equal(out[1], [1, 2, 0, 0])
        for r in (2, 3, 4):
            np.testing.assert_array_equal(out[r], [2, 1, 3, 0])
        for r in (5, 6, 7, 8, 9):
            self.assertTrue(np.isnan(out[r]).all(), r)
        self.assertEqual(stats, {"games": 2, "mismatched_slots": 1})


class LabelPlumbingTest(unittest.TestCase):
    def test_end_info_places_by_offset(self):
        from pol_env.Tribes.py import polybots_env as pe
        fake = SimpleNamespace(game=SimpleNamespace(seats=[1, 2, 3, 4], eliminated=[3], eliminated_turns={3: 2}),
                               learner_seat=2, placements={1: 2.0, 2: 2.0, 3: 4.0, 4: 2.0},
                               _multi_seat=lambda: True)
        info = pe.PolybotsCombatEnv._n_players_end_info(fake, "timeout")
        # offsets from seat 2: 2, 3, 4, 1
        self.assertEqual([info[f"polybots_place_off{k}"] for k in range(4)], [2.0, 4.0, 2.0, 2.0])
        two = SimpleNamespace(game=SimpleNamespace(seats=[1, 2], eliminated=[], eliminated_turns={}),
                              learner_seat=1, placements=None, _multi_seat=lambda: False)
        for outcome, want in (("win", [1.0, 2.0]), ("loss", [2.0, 1.0]), ("timeout", [1.5, 1.5])):
            info = pe.PolybotsCombatEnv._n_players_end_info(two, outcome)
            self.assertEqual([info[f"polybots_place_off{k}"] for k in range(4)], want + [0.0, 0.0])

    def test_ragged_host_labels_padding_unlabelled(self):
        from py_rl.cleanrl.cleanrl.ppo_ragged import ragged_update_host
        from py_rl.cleanrl.cleanrl.rollout_store import LearnerRows, RolloutStore
        st = RolloutStore(obs_dim=3, feat_dim=None, capacity=8)
        for t in range(3):  # slots 0 and 1, three decisions each; slot 0's game ends at t = 1
            n = 2
            rows = LearnerRows(obs=np.zeros((n, 3), np.float32), legal_offsets=np.arange(n + 1, dtype=np.int64),
                               legal_gid=np.zeros(n, np.int32), legal_feats=None,
                               selected_slot=np.zeros(n), action=np.ones(n), logprob=np.zeros(n),
                               value=np.zeros(n), done=np.zeros(n, bool), turn_count=np.zeros(n),
                               slot=np.array([0, 1]), episode=np.zeros(n), decision=np.full(n, t),
                               forward_group_id=np.full(n, t), group_width=np.ones(n))
            idx = st.append(rows)
            st.set_reward(idx, np.zeros(n), np.array([t == 1, False]))
        batch = SimpleNamespace(store=st, final_infos=[(0, {"combat_outcome": "win"})], boot_obs=np.zeros((2, 3)),
                                boot_done=np.zeros(2, bool), boot_priv=None)
        args = SimpleNamespace(max_legal_actions=8, actor_mode="legal_only", seat_placement_coef=0.5)
        h = ragged_update_host(batch, args, 0, pad_rows=8)
        sp = h["seat_place"]
        self.assertEqual(sp.shape, (8, 4))
        np.testing.assert_array_equal(sp[0], [1, 2, 0, 0])   # slot 0, t = 0
        np.testing.assert_array_equal(sp[1], [1, 2, 0, 0])   # slot 0, t = 1 (the game's last row)
        self.assertTrue(np.isnan(sp[2:]).all())              # slot 0's next game, slot 1, padding
        args.seat_placement_coef = 0.0
        self.assertIsNone(ragged_update_host(batch, args, 0, pad_rows=8)["seat_place"])


# --- network -----------------------------------------------------------------------------------------------------------

class SeatRankHeadTest(unittest.TestCase):
    def setUp(self):
        self._env = _clean_env(BASE_ENV)
        self._env.start()

    def tearDown(self):
        self._env.stop()

    def test_built_last_and_two_seats_unchanged(self):
        torch.manual_seed(5)
        base = _any_agent(nseat_value=True)
        torch.manual_seed(5)
        rank = _any_agent(nseat_value=True, seat_rank=True)
        sb, sr = base.state_dict(), rank.state_dict()
        self.assertEqual(set(sr) - set(sb), {"seat_rank_head.0.weight", "seat_rank_head.0.bias",
                                             "seat_rank_head.2.weight", "seat_rank_head.2.bias"})
        for k in sb:
            torch.testing.assert_close(sb[k], sr[k], rtol=0, atol=0)
        B = 6
        x = torch.rand(B, rank.spatial_dim + rank.scalar_dim)
        col = rank.scalar_dim - 1
        seats = torch.tensor([2, 2, 3, 4, 3, 2])
        x[:, rank.spatial_dim + col] = seats / 4.0
        torch.nn.init.normal_(rank.seat_rank_head[2].weight)
        with torch.no_grad():
            no_seat = rank.get_value(x)  # no n_seats scalar: the critic, as without the head
            torch.testing.assert_close(no_seat, base.get_value(x), rtol=0, atol=0)
            rank.n_seats_index = base.n_seats_index = col
            v = rank.get_value(x)
            vb = base.get_value(x)
            _, combined = rank.encode_state(x)
            logits = rank.seat_rank_logits(combined, seats)
            exp_r = rank.seat_expected_rewards(combined, seats)
        two = seats == 2
        torch.testing.assert_close(v[two], vb[two], rtol=0, atol=0)  # 2 seats: econ11's critic
        torch.testing.assert_close(v[~two].view(-1), exp_r[~two, 0])
        p = torch.softmax(logits[2, 0], -1)  # a 3-seat row: places 1..3, the 4th masked
        self.assertTrue(torch.isinf(logits[2, 0, 3]) and not torch.isinf(logits[3, 0, 3]))
        torch.testing.assert_close(exp_r[2, 0], p[0] * 1.0 + p[1] * 0.0 + p[2] * -1.0)
        self.assertTrue(((v >= -1) & (v <= 1)).all())
        self.assertEqual(tuple(rank.last_seat_rank_logits.shape), (B, 4, 4))
        self.assertEqual(tuple(rank.last_seat_win_logits.shape), (B, 4))

    def test_factory_suffix_and_init_from(self):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.init_from import InitFromError, apply_init_from
        from py_rl.cleanrl.cleanrl.spatial_any import has_seat_rank, strip_arch_suffix
        self.assertTrue(has_seat_rank("spatial_resnet_any+nseat_value+seat_rank+tribe_guess"))
        self.assertFalse(has_seat_rank("spatial_resnet_any+nseat_value"))
        self.assertEqual(strip_arch_suffix("spatial_resnet_any+seat_rank+nseat_value", "+seat_rank"),
                         ("spatial_resnet_any+nseat_value", True))
        envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=PHASE1_N))
        kw = dict(actor_mode="legal_features", legal_action_feature_dim=47)
        ag = make_agent(envs, network_arch="spatial_resnet_any+nseat_value+seat_rank", **kw)
        self.assertTrue(ag.seat_rank and ag.nseat_value)
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            src = make_agent(envs, network_arch="spatial_resnet_any+nseat_value", **kw)
            path = os.path.join(d, "a.cleanrl_model")
            torch.save(src.state_dict(), path)
            meta = {"network_arch": "spatial_resnet_any+nseat_value", "actor_mode": "legal_features",
                    "legal_action_feature_dim": 47, "map_width": 11, "map_height": 11}
            import json
            with open(path + ".action_interface.json", "w") as fh:
                json.dump(meta, fh)
            rep = apply_init_from(ag, path, target_meta=dict(meta, network_arch="spatial_resnet_any+nseat_value+seat_rank"),
                                  network_arch="spatial_resnet_any+nseat_value+seat_rank")
            self.assertIn("seat_rank_head.2.weight", rep["kept_fresh"])
            # dropping the ranking head is refused
            torch.save(ag.state_dict(), path)
            with open(path + ".action_interface.json", "w") as fh:
                json.dump(dict(meta, network_arch="spatial_resnet_any+nseat_value+seat_rank"), fh)
            with self.assertRaises(InitFromError):
                apply_init_from(src, path, target_meta=meta, network_arch="spatial_resnet_any+nseat_value")


# --- the update ----------------------------------------------------------------------------------------------------------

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


B, K, F = 24, 16, 47


class SeatPlacementUpdateTest(unittest.TestCase):
    def setUp(self):
        self._env = _clean_env(BASE_ENV)
        self._env.start()
        torch.manual_seed(0)
        self.agent = _any_agent(nseat_value=True, seat_rank=True)
        self.col = self.agent.scalar_dim - 1
        self.agent.n_seats_index = self.col

    def tearDown(self):
        self._env.stop()

    def rollout(self, labels=True):
        rng = np.random.default_rng(1)
        ag = self.agent
        D = ag.spatial_dim + ag.scalar_dim
        obs = torch.as_tensor(rng.random((B, D)) * 0.5, dtype=torch.float32)
        seats = torch.as_tensor(rng.integers(2, 5, size=B))
        obs[:, ag.spatial_dim + self.col] = seats / 4.0
        n_types = ag.action_type_embedding.num_embeddings
        f = torch.as_tensor(rng.random((B, K, F)), dtype=torch.float32)
        from py_rl.cleanrl.cleanrl.spatial_any import append_legal_int_columns
        feats = append_legal_int_columns(f, torch.as_tensor(rng.integers(0, n_types, (B, K))),
                                         torch.as_tensor(rng.integers(-1, 121, (B, K))),
                                         torch.as_tensor(rng.integers(-1, 121, (B, K))))
        ids = torch.as_tensor(rng.integers(0, PHASE1_N, size=(B, K)), dtype=torch.long)
        valid = torch.ones(B, K, dtype=torch.bool)
        slots = torch.zeros(B, dtype=torch.long)
        with torch.no_grad():
            _, _, logp, _, v = ag.get_action_and_value(obs, legal_global_ids=ids, legal_action_valid_mask=valid,
                                                       legal_action_features=feats, selected_slot=slots)
        places = torch.full((B, 4), float("nan"))
        for i in range(B):
            if i % 5 == 4:
                continue  # unlabelled rows (game still running)
            n = int(seats[i])
            perm = rng.permutation(n) + 1.0
            places[i, :n] = torch.as_tensor(perm, dtype=torch.float32)
            places[i, n:] = 0.0
        R = {"obs": obs.view(B, 1, -1), "actions": ids[:, 0].view(B, 1), "logprobs": logp.view(B, 1),
             "rewards": torch.as_tensor(rng.normal(size=(B, 1)), dtype=torch.float32),
             "dones": torch.zeros(B, 1), "values": v.view(B, 1), "priv_obs": obs.clone().view(B, 1, -1),
             "selected_slots": slots.view(B, 1), "teacher_slots": None,
             "seat_place": places if labels else None,
             "legal_global_ids": ids.view(B, 1, K), "legal_action_valid_mask": valid.view(B, 1, K),
             "legal_action_features": feats.view(B, 1, K, F + 3)}
        boot = {"next_obs": obs[-1:].clone(), "next_done": torch.zeros(1), "next_priv_obs": obs[-1:].clone()}
        return R, boot

    def update(self, coef, labels=True, privileged=False):
        from py_rl.cleanrl.cleanrl.ppo import Args
        from py_rl.cleanrl.cleanrl.ppo_update import UpdateBatch, UpdateState, run_ppo_update

        torch.manual_seed(11)
        agent = copy.deepcopy(self.agent)
        critic, guard = None, None
        params = list(agent.parameters())
        if privileged:
            critic = _TinyCritic(agent.spatial_dim + agent.scalar_dim)
            params += list(critic.parameters())
            from py_rl.cleanrl.cleanrl.privileged_critic import FlatCriticGuard
            guard = FlatCriticGuard(1000)
        opt = torch.optim.Adam(params, lr=1e-3, eps=1e-5)
        st = UpdateState(agent=agent, optimizer=opt, device=torch.device("cpu"),
                         obs_shape=(agent.spatial_dim + agent.scalar_dim,), action_shape=(), action_n=PHASE1_N,
                         legal_trim=0, grad_scaler=_S(), update_autocast_dtype=None, non_critic_params=[],
                         profiler=_P(), privileged_critic=critic, privileged_critic_guard=guard)
        a = Args()
        a.num_steps, a.num_envs, a.batch_size, a.minibatch_size, a.update_epochs = B, 1, B, B // 2, 2
        a.max_legal_actions, a.legal_action_feature_dim, a.actor_mode = K, F + 3, "legal_features"
        a.anneal_lr, a.trim_legal_padding, a.target_kl = False, False, None
        a.seat_placement_coef = coef
        R, boot = self.rollout(labels)
        np.random.seed(3)
        stats = run_ppo_update(st, UpdateBatch(R=R, boot=boot, it=1, rollout_step=B, teacher_coef_now=0.0,
                                               behaviour_net=agent), a)
        return agent, dict(stats.logs)

    def test_off_is_bit_identical_with_or_without_labels(self):
        a1, l1 = self.update(0.0, labels=True)
        a2, l2 = self.update(0.0, labels=False)
        self.assertFalse(any(k.startswith("seat_placement/") for k in l1))
        for (k, p), (_, q) in zip(a1.state_dict().items(), a2.state_dict().items()):
            torch.testing.assert_close(p, q, rtol=0, atol=0, msg=k)

    def test_on_trains_the_heads_and_logs(self):
        a0, _ = self.update(0.0)
        a1, logs = self.update(1.0)
        for key in ("seat_placement/ce_win", "seat_placement/ce_rank", "seat_placement/win_acc",
                    "seat_placement/rank0_acc", "seat_placement/rows_labelled_frac"):
            self.assertIn(key, logs)
            self.assertTrue(np.isfinite(logs[key]), key)
        self.assertAlmostEqual(logs["seat_placement/rows_labelled_frac"], 20 / 24)
        diff = float((a1.seat_rank_head[2].weight - a0.seat_rank_head[2].weight).detach().abs().max())
        self.assertGreater(diff, 1e-4)

    def test_needs_labels(self):
        with self.assertRaises(RuntimeError):
            self.update(1.0, labels=False)

    def test_privileged_critic_heads_frozen_without_and_trained_with_the_loss(self):
        """Under --privileged-critic the policy's value is not in any loss: the seat heads got no gradient at all
        (REPORT 4.10 4b). The placement loss trains them whatever critic is used."""
        before = copy.deepcopy(self.agent)
        off, _ = self.update(0.0, privileged=True)
        on, logs = self.update(1.0, privileged=True)
        for name in ("seat_rank_head.2.weight", "seat_value_head.2.weight"):
            b = before.state_dict()[name]
            torch.testing.assert_close(off.state_dict()[name], b, rtol=0, atol=0)
            self.assertGreater(float((on.state_dict()[name] - b).abs().max()), 1e-4, name)
        self.assertIn("seat_placement/ce_rank", logs)


class _TinyCritic(torch.nn.Module):
    """The privileged critic's interface run_ppo_update reads (no value normalisation)."""
    value_norm = False

    def __init__(self, d):
        super().__init__()
        self.lin = torch.nn.Linear(d, 1)

    def forward(self, x):
        return self.lin(x)

    def values(self, x):
        with torch.no_grad():
            return self.lin(x).view(-1)

    def update_return_stats(self, returns):
        pass

    def diagnostics(self, x):
        with torch.no_grad():
            v = self.lin(x)
        return {"value_std": float(v.std())}

    def return_std(self):
        return torch.tensor(1.0)


# --- tribe guess on every slot -------------------------------------------------------------------------------------------

class TribeGuessAllSlotsTest(unittest.TestCase):
    ENV = {"POLYVISION_RULES": "tribes_2020", "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1",
           "POLYVISION_ENGINE": "polybots", "POLYVISION_TRIBE_INPUTS": "1", "POLYVISION_ANY_SIZE": "1",
           "POLYVISION_N_PLAYERS": "1", "POLYVISION_POLYBOTS_SIZES": "11", "POLYVISION_MAX_TURNS": "20"}

    def setUp(self):
        self._env = _clean_env(self.ENV)
        self._env.start()

    def tearDown(self):
        self._env.stop()

    def batch(self):
        from pol_env.Tribes.py import environment_contract as EC
        lay = EC.observation_layout(11, 11, any_size=True)
        self.assertGreater(lay.opponent_slot_scalar_end, lay.opponent_slot_scalar_start)
        rng = np.random.default_rng(2)
        N, D = 40, int(lay.expected_obs_dim)
        obs = torch.zeros(N, D)
        priv = torch.zeros(N, D)
        t0, o0 = lay.tribe_scalar_start, lay.opponent_slot_scalar_start
        for i in range(N):
            opp = int(rng.integers(0, 16))
            priv[i, t0 + EC.TRIBE_OPPONENT_OFFSET + opp] = 1.0
            met = i % 2 == 1
            obs[i, t0 + EC.TRIBE_MET_OFFSET] = float(met)
            n = 2 + i % 3
            for k in range(n - 1):
                base = o0 + k * EC.OPPONENT_SLOT_DIM
                obs[i, base + EC.OPP_SEAT_OFFSET + k] = 1.0
                tribe = opp if k == 0 else int(rng.integers(0, 16))
                priv[i, base + EC.OPP_TRIBE_OFFSET + tribe] = 1.0
                obs[i, base + EC.OPP_MET_OFFSET] = float(met and k == 0)
        return obs, priv, N

    def test_off_equals_slot_zero_and_on_adds_slots(self):
        from py_rl.cleanrl.cleanrl.tribe_guess import TribeGuessAux
        obs, priv, N = self.batch()
        torch.manual_seed(1)
        logits = torch.randn(N, 3, 16, requires_grad=True)
        inds = np.arange(N)
        off = TribeGuessAux(obs, priv)
        ref = off.loss(logits[:, 0], inds, record=True)
        off2 = TribeGuessAux(obs, priv)  # off: slot logits are ignored even if passed
        same = off2.loss(logits[:, 0], inds, record=True, slot_logits=logits)
        torch.testing.assert_close(ref, same, rtol=0, atol=0)
        on = TribeGuessAux(obs, priv, all_slots=True)
        self.assertEqual(int(on.slot_labelled[:, 0].sum()), sum(1 for i in range(N) if 2 + i % 3 >= 3))
        self.assertEqual(int(on.slot_labelled[:, 1].sum()), sum(1 for i in range(N) if 2 + i % 3 >= 4))
        ce = on.loss(logits[:, 0], inds, record=True, slot_logits=logits)
        self.assertFalse(torch.allclose(ce, ref))
        ce.backward()
        self.assertGreater(float(logits.grad[:, 1:].abs().sum()), 0.0)  # slots 1.. get gradient now
        keys = dict(on.scalars())
        self.assertIn("tribe_guess/acc_slots12_precontact", keys)
        self.assertEqual(dict(off.scalars())["tribe_guess/acc_precontact"], keys["tribe_guess/acc_precontact"])

    def test_all_slots_needs_the_n_player_layout(self):
        from py_rl.cleanrl.cleanrl.tribe_guess import TribeGuessAux
        with _clean_env({"POLYVISION_RULES": "tribes_2020", "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1",
                         "POLYVISION_TRIBE_INPUTS": "1"}):
            from pol_env.Tribes.py import environment_contract as EC
            lay = EC.observation_layout(11, 11)
            x = torch.zeros(2, int(lay.expected_obs_dim))
            TribeGuessAux(x, x)
            with self.assertRaises(RuntimeError):
                TribeGuessAux(x, x, all_slots=True)


# --- every opponent on the training side -----------------------------------------------------------------------------------

TILE_PLANES = ["explored", "unit_kind", "unit_owner", "unit_health", "unit_veteran", "owner", "improvement", "improvement_level",
               "capital_of", "city_population", "ruling_city", "road"]


def _turn(seat, size=5, explored=None, units=(), names=None):
    """A minimal engine turn: units [(x, y, owner, kind, hp)]; tile index y * size + x."""
    names = names or {"tile_planes": TILE_PLANES, "scalar_fields": ["viewer", "turn", "stars"],
                      "player_fields": ["seat", "tribe", "relation", "score"], "move_fields": ["kind", "src", "dst"]}
    tiles = np.zeros((len(TILE_PLANES), size * size), dtype=np.int16)
    tiles[TILE_PLANES.index("ruling_city")] = -1
    tiles[TILE_PLANES.index("capital_of")] = -1
    if explored is None:
        tiles[0] = 1
    else:
        for x, y in explored:
            tiles[0, y * size + x] = 1
    for x, y, owner, kind, hp in units:
        c = y * size + x
        tiles[TILE_PLANES.index("unit_kind"), c] = kind
        tiles[TILE_PLANES.index("unit_owner"), c] = owner
        tiles[TILE_PLANES.index("unit_health"), c] = hp
    players = np.full((4, 4), -1, dtype=np.int64)
    players[0] = [seat, 4 + seat, 0, 100 * seat]
    return SimpleNamespace(game="t", seat=seat, size=size, tiles=tiles, scalars=np.array([seat, 3, 5]),
                           players=players, tech=np.full(4, -1), moves=np.zeros((0, 3), dtype=np.int32),
                           previews=np.zeros((0, 4), dtype=np.int16), names=names)


class AllOpponentViewsPureTest(unittest.TestCase):
    def test_flag_needs_n_players(self):
        from pol_env.Tribes.py import environment_contract as EC
        self.assertFalse(EC.resolve_all_opponent_views({}))
        with self.assertRaises(ValueError):
            EC.resolve_all_opponent_views({"POLYVISION_ALL_OPPONENT_VIEWS": "1"})
        ok = {"POLYVISION_ALL_OPPONENT_VIEWS": "1", "POLYVISION_N_PLAYERS": "1", "POLYVISION_COMBAT_MODE": "1",
              "POLYVISION_ENGINE": "polybots", "POLYVISION_ANY_SIZE": "1"}
        self.assertTrue(EC.resolve_all_opponent_views(ok))
        from py_rl.cleanrl.cleanrl.privileged_critic import all_opponent_views_suffix
        self.assertEqual(all_opponent_views_suffix(ok), "+all_opp_views_v1")
        self.assertEqual(all_opponent_views_suffix({}), "")

    def test_merge_views_unchanged_without_attributes_and_fills_from_every_opponent(self):
        from pol_env.Tribes.py import polybots_env as pe
        size = 5
        me = _turn(1, explored=[(0, 0), (1, 0)], units=[(0, 0, 1, 2, 10)])
        o1 = _turn(2, explored=[(2, 2), (3, 3)], units=[(2, 2, 2, 2, 9)])
        o2 = _turn(3, explored=[(4, 4), (3, 3)], units=[(4, 4, 3, 2, 8), (3, 3, 3, 2, 7)])
        plain = pe.merge_views(me, o1)
        torch.testing.assert_close(torch.as_tensor(plain.tiles), torch.as_tensor(pe._merge_one_view(me, o1).tiles))
        self.assertFalse(hasattr(plain, "reveal_seat_tribes"))
        o1x = SimpleNamespace(**vars(o1), extra_views=[o2], seat_tribes={1: 5, 2: 6, 3: 7})
        m = pe.merge_views(me, o1x)
        kind, owner = TILE_PLANES.index("unit_kind"), TILE_PLANES.index("unit_owner")
        self.assertEqual(int(m.tiles[owner, 4 * size + 4]), 3)   # only o2 saw (4, 4)
        self.assertEqual(int(m.tiles[owner, 2 * size + 2]), 2)   # o1's unit
        self.assertEqual(int(m.tiles[0, 4 * size + 4]), 1)
        # (3, 3): o1 explored it first (its view shows no unit there); o2's unit is added as one o1 did not show
        self.assertEqual(int(m.tiles[kind, 3 * size + 3]), 2)
        self.assertEqual(m.reveal_seat_tribes, {1: 5, 2: 6, 3: 7})
        np.testing.assert_array_equal(me.tiles, _turn(1, explored=[(0, 0), (1, 0)], units=[(0, 0, 1, 2, 10)]).tiles)

    def test_reward_state_every_opponent_and_stale_patch(self):
        from pol_env.Tribes.py import polybots_env as pe
        me = _turn(1, explored=[(0, 0), (1, 1), (2, 2)], units=[(0, 0, 1, 2, 10), (2, 2, 3, 2, 4)])
        o1 = _turn(2, units=[(1, 1, 2, 2, 9)])
        # o2's last own view is stale: its unit on (2, 2) had 9 hp then; the learner sees it with 4 now
        o2 = _turn(3, units=[(2, 2, 3, 2, 9), (4, 4, 3, 2, 8)])
        o2.live = False
        kills = {1: 0, 2: 2, 3: 1}
        one = pe.combat_states_from_views(me, o1, kills, 3)[0]
        same = pe.combat_states_from_seat_views(me, [o1], kills, 3)[0]
        self.assertEqual(one, same)
        both = pe.combat_states_from_seat_views(me, [o1, o2], kills, 3)[0]
        enemy = sorted((u["x"], u["y"], u["hp"]) for u in both["units"] if u["tribe"] == 1)
        self.assertEqual(enemy, [(1, 1, 9), (2, 2, 4), (4, 4, 8)])  # (2, 2) from the learner's current view
        self.assertEqual(both["tribes"]["1"]["kills"], 3)
        self.assertEqual(both["tribes"]["1"]["score"], 300)  # the best opponent score
        self.assertEqual(one["tribes"]["1"]["kills"], 2)

    def test_observation_block_reveal_only_with_the_attribute(self):
        with _clean_env({"POLYVISION_RULES": "tribes_2020"}):
            from pol_env.Tribes.py import environment_contract as EC
            from pol_env.Tribes.py import n_players as NP
            turn = _turn(1)
            p = SimpleNamespace(size=5, _grids={"explored": np.ones((5, 5)), "unit_kind": np.zeros((5, 5)),
                                                "unit_owner": np.zeros((5, 5)), "owner": np.zeros((5, 5)),
                                                "climate": np.zeros((5, 5))})
            mask = np.zeros((5, 5), dtype=bool)
            plain = NP.observation_block(turn, p, 1, 3, city_mask=mask)["scalars"].reshape(3, -1)
            self.assertEqual(float(plain[:, :16].sum()), 0.0)  # nobody met: no tribe
            rev = SimpleNamespace(**vars(turn), reveal_seat_tribes={1: 2, 2: 7, 3: 13})
            out = NP.observation_block(rev, p, 1, 3, city_mask=mask)["scalars"].reshape(3, -1)
            idx = {t: i for i, t in enumerate(EC.GAME_TRIBE_IDS)}
            self.assertEqual(float(out[0, idx[7]]), 1.0)
            self.assertEqual(float(out[1, idx[13]]), 1.0)
            self.assertEqual(float(out[2].sum()), 0.0)  # no third opponent
            self.assertEqual(float(out[0, EC.OPP_MET_OFFSET]), 0.0)  # met stays the learner's own


@unittest.skipUnless(_have_engine(), "needs engine_fast")
class AllOpponentViewsEngineTest(unittest.TestCase):
    """Scripted seats (dev seeds 3-6)."""

    FLAG = {"POLYVISION_ALL_OPPONENT_VIEWS": "1", "POLYVISION_N_PLAYERS": "1", "POLYVISION_COMBAT_MODE": "1",
            "POLYVISION_ENGINE": "polybots", "POLYVISION_ANY_SIZE": "1"}

    def play(self, n, seed, flag):
        from pol_env.Tribes.py import polybots_env as pe
        ef = pe.import_engine()
        batch = pe.make_batch(ef, 11)
        with _clean_env(self.FLAG if flag else {}):
            g = pe.EngineGame(batch, ef)
        g.reset(seed, [4, 7, 13, 10][:n], 1, pe.MODE_MIGHT, 6000)
        rng = np.random.default_rng(seed)
        checked = 0
        while g.playing() and g.decisions < 1500:
            mover = g.mover()
            other = g.other_turn()
            extra = getattr(other, "extra_views", None)
            if not flag or n == 2:
                self.assertIsNone(extra)
                self.assertEqual(g._seat_views, {})
            else:
                seats = [v.seat for v in extra]
                self.assertNotIn(mover, seats)
                self.assertNotIn(int(other.seat), seats)
                self.assertEqual(len(seats), len(set(seats)))
                for v in extra:  # live only with an engine that has Batch.seat_views (not 0.2.0)
                    self.assertEqual(v.live, hasattr(batch, "seat_views"))
                    self.assertEqual(int(v.scalars[0]), v.seat)
                    self.assertNotIn(v.seat, g.eliminated)
                checked += len(extra)
            g.play(pe.rush_move(g.turn(), rng))
        return checked

    def test_three_and_four_seats_keep_every_seat(self):
        self.assertGreater(self.play(3, 3, True), 50)
        self.assertGreater(self.play(4, 4, True), 50)

    def test_off_and_two_seats_keep_nothing(self):
        self.play(3, 5, False)
        self.play(2, 6, True)


if __name__ == "__main__":
    unittest.main()
