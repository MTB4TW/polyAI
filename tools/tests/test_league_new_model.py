"""CHANGELOG 191: the league roles (CHANGELOG 190) on the new model (spatial_resnet_any, POLYVISION_ANY_SIZE,
POLYVISION_FULL_GAME, POLYVISION_N_PLAYERS).

Pure tests: the pairing sampler picks the seat count and every extra opponent from its own list, the env's
`_pairing_pick` hands them to the seat setup, N-seat games are recorded by place against every opponent tribe, the
tribe labels cover all 16 tribes, the launcher's new-model options (and their refusals), POLYVISION_RUNS_DIR and the
ancestor rule under any-size.

Engine tests (econ11's interface and engine_fast; skipped otherwise): an any-size spatial_resnet_any checkpoint
loads as a league snapshot at 11 and 14 (it was refused before: the snapshot check used the 11x11 wrapper), and the
batched scheduler plays a league-exploiter role with the pairing sampler on 2-4 seat games against that snapshot.
Dev seeds 5001-5200 only (diagnostic).

    PYTHONPATH=<engine_fast>:. .venv/bin/python -m pytest -q tools/tests/test_league_new_model.py
"""

import argparse
import contextlib
import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

# combat mode for this module only (imports below, and its tests via setUpModule): restored afterwards so the Phase 1
# tests collected after it in the same process see the environment they expect
_COMBAT_ENV = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
_SAVED_ENV = {k: os.environ.get(k) for k in _COMBAT_ENV}


def _restore_env():
    for k, v in _SAVED_ENV.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def setUpModule():
    for k, v in _COMBAT_ENV.items():
        os.environ.setdefault(k, v)


def tearDownModule():
    _restore_env()


setUpModule()

from pol_env.Tribes.py import combat_selfplay as S  # noqa: E402
from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from py_rl.cleanrl.cleanrl import league_roles as LR  # noqa: E402
from tools.tests import test_n_players as NPT  # noqa: E402  (fixtures only; its tests are collected there)

_restore_env()

ECON11 = NPT.ECON11


class SamplerSeatTests(unittest.TestCase):
    def test_seat_lists_and_seat_counts(self):
        sp = S.PairingSampler(rng=np.random.default_rng(0))
        seen = set()
        for _ in range(200):
            pick = sp.sample([10, 4], [7, 13], sizes=(14,), seats=(2, 3, 4), seat_lists=[(16,), (17, 5)])
            n = pick["seats"]
            seen.add(n)
            self.assertEqual(pick["size"], 14)
            self.assertEqual(len(pick["opponent_tribes"]), n - 1)
            self.assertIn(pick["opponent_tribes"][0], (7, 13))
            if n >= 3:
                self.assertEqual(pick["opponent_tribes"][1], 16)
            if n == 4:
                self.assertIn(pick["opponent_tribes"][2], (17, 5))
        self.assertEqual(seen, {2, 3, 4})
        # without lists every extra opponent draws from opponent_tribes (CHANGELOG 190 behaviour)
        pick = S.PairingSampler(rng=np.random.default_rng(1)).sample([10], [7], seats=(4,))
        self.assertEqual(pick["opponent_tribes"], [7, 7, 7])

    def test_weak_seat_count_is_sampled_more(self):
        sp = S.PairingSampler(rng=np.random.default_rng(2), eps=0.0)
        for _ in range(20):
            sp.table.record(10, [7], 1.0, size=11, seats=2)   # 2 seats: strong
            sp.table.record(10, [7, 7], 0.0, size=11, seats=3)  # 3 seats: weak
        counts = {2: 0, 3: 0}
        for _ in range(300):
            counts[sp.sample([10], [7], seats=(2, 3))["seats"]] += 1
        self.assertGreater(counts[3], 3 * counts[2])

    def test_sixteen_tribe_labels(self):
        self.assertEqual(sorted(S.TRIBE_LABELS), list(S.TRIBE_IDS))
        self.assertEqual(len(set(S.TRIBE_LABELS.values())), 16)
        for t, name in {4: "bardur", 7: "imperius", 13: "xinxi", 10: "oumaji", 2: "aimo"}.items():
            self.assertEqual(S.TRIBE_LABELS[t], name)


class PairingPickTests(unittest.TestCase):
    def env(self, n_players, seats=((2, 1.0), (3, 1.0), (4, 1.0)), seat_tribes=(), kevinz=False):
        league = SimpleNamespace(pairing=S.PairingSampler(rng=np.random.default_rng(0)))
        cfg = pe.PolybotsConfig(learner_tribes=(10, 4), opponent_tribes=(7, 13))
        cfg.seats, cfg.seat_tribes = seats, seat_tribes
        return SimpleNamespace(league=league, config=cfg, n_players=n_players, kevinz_game=kevinz)

    def pick(self, env, options=None):
        return pe.PolybotsCombatEnv._pairing_pick(env, dict(options or {}))

    def test_two_seats_without_n_players(self):
        mine, theirs, options = self.pick(self.env(False))
        self.assertIn(mine, (10, 4))
        self.assertIn(theirs, (7, 13))
        self.assertEqual(options, {})  # the 1v1 setup as before

    def test_seat_count_and_tribes_reach_the_seat_setup(self):
        env = self.env(True, seat_tribes=((7, 13), (16,), (17,)))
        counts = set()
        for _ in range(60):
            mine, theirs, options = self.pick(env)
            n = options["n_seats"]
            counts.add(n)
            if n > 2:
                self.assertEqual(options["seat_tribes"][0], theirs)
                self.assertEqual(options["seat_tribes"][1:], [16, 17][:n - 2])
            else:
                self.assertNotIn("seat_tribes", options)
        self.assertEqual(counts, {2, 3, 4})

    def test_seat_counts_follow_the_configured_mix_only(self):
        env = self.env(True, seats=((3, 1.0),))
        self.assertEqual({self.pick(env)[2]["n_seats"] for _ in range(10)}, {3})

    def test_caller_and_champion_keep_control(self):
        self.assertIsNone(self.pick(self.env(True), {"learner_tribe": 4}))
        self.assertEqual(self.pick(self.env(True, kevinz=True))[2], {})  # kevinz917's bots play 1v1
        _m, _t, options = self.pick(self.env(True), {"n_seats": 3})
        self.assertEqual(options, {"n_seats": 3})  # an explicit seat count is the caller's
        env = self.env(True)
        env.league = None
        self.assertIsNone(self.pick(env))


class TrackerSeatTests(unittest.TestCase):
    def test_n_seat_rows_count_every_opponent_by_place(self):
        tr = S.LeagueStatsTracker()
        row = {"combat_league_opponent": "simple", "combat_league_learner_won": 0.0, "combat_outcome": "loss",
               "polybots_learner_tribe": 10, "polybots_opponent_tribe": 7, "league_pair_size": 14,
               "league_pair_seats": 4, "league_pair_score": 1.0 / 3.0, "league_pair_opponent_tribes": "7,13,16"}
        tr.add(row)
        for o in (7, 13, 16):
            self.assertEqual(tr.pairs.cell_games(10, o), 1)
            self.assertAlmostEqual(tr.pairs.score[S._tribe_index(10), S._tribe_index(o)], 1.0 / 3.0)
        self.assertEqual(tr.pairs.seats[4], [1.0, 1.0 / 3.0])
        sc = tr.scalars()
        self.assertAlmostEqual(sc["league/pair_win_rate/oumaji_v_polaris"], 1.0 / 3.0)


class LauncherNewModelTests(unittest.TestCase):
    def ns(self, init, root, **kw):
        base = dict(name="t", init=init, steps=1000, root=root, roles="main,main_exploiter,league_exploiter",
                    econ=4, focus=None, main_teacher=False, main_teacher_decay_frac=0.5, critic_actor_pbx=True,
                    elo_anchors=None, publish_every=1000, cycle_steps=1000, novelty_beta=0.1, lr_warmup_updates=0,
                    exploiter_lr_floor=0.1, snapshot_pool_max=4, learner_tribes=None, opponent_tribes=None,
                    shape="2,8,256", exploiter_shape="2,8,256", save=1000, torch_threads=2, seed=1_000_001,
                    no_track=True, arch=None, sizes=None, full_game=False, seats=None, tribe_inputs=False,
                    runs_dir=None, extra=[], cpu=False)
        base.update(kw)
        return argparse.Namespace(**base)

    def test_overlay_off_is_unchanged_and_on_sets_everything(self):
        from tools.batched import launch_league as LL

        with tempfile.TemporaryDirectory() as tmp:
            init = os.path.join(tmp, "m.cleanrl_model")
            for f in (init, init + ".action_interface.json"):
                open(f, "w").close()
            root = os.path.join(os.path.realpath(tmp), "league")
            with mock.patch.dict(os.environ, {"KEVINZ_CHAMPION_WEIGHTS": "/w.npz"}):
                _, off = LL.build_all(self.ns(init, root))
                _, plain = LL.build_all(SimpleNamespace(**{k: v for k, v in vars(self.ns(init, root)).items()
                                                           if k not in LL.NEW_MODEL_KEYS + ("cpu",)}))
                self.assertEqual([(r, a, e) for r, a, e in off], [(r, a, e) for r, a, e in plain])
                _, on = LL.build_all(self.ns(init, root, arch="spatial_resnet_any", sizes="11,14", full_game=True,
                                             seats="2:3,3,4", tribe_inputs=True, runs_dir=os.path.join(tmp, "runs"),
                                             extra=["--target-kl", "0.03"], cpu=True))
            for role, argv, env in on:
                self.assertEqual(argv[argv.index("--network-arch") + 1], "spatial_resnet_any")
                self.assertNotIn("--max-legal-actions", argv)
                self.assertEqual(argv[argv.index("--snapshot-batch") + 1], "batch1")
                self.assertNotIn("--mps", argv)
                self.assertIn("--no-cuda", argv)
                last = len(argv) - 1 - argv[::-1].index("--target-kl")  # the extra flag comes last (argparse: it wins)
                self.assertEqual(argv[last + 1], "0.03")
                self.assertLess(last, argv.index("--total-timesteps"))
                for k, v in {"POLYVISION_ANY_SIZE": "1", "POLYVISION_POLYBOTS_SIZES": "11,14",
                             "POLYVISION_FULL_GAME": "1", "POLYVISION_POLYBOTS_MONUMENTS": "1",
                             "POLYVISION_N_PLAYERS": "1", "POLYVISION_POLYBOTS_SEATS": "2:3,3,4",
                             "POLYVISION_TRIBE_INPUTS": "1", "POLYVISION_LEAGUE_PAIRING": "1"}.items():
                    self.assertEqual(env[k], v, (role, k))
                self.assertEqual(env["POLYVISION_RUNS_DIR"], os.path.realpath(os.path.join(tmp, "runs")))
                self.assertNotIn(os.path.realpath(init), env["POLYVISION_COMBAT_LEAGUE_GLOB"])  # an 11x11 init
                self.assertNotIn("POLYVISION_COMBAT_LEAGUE_ANCESTOR", env)

    def test_refusals(self):
        from tools.batched import launch_league as LL

        with tempfile.TemporaryDirectory() as tmp:
            init = os.path.join(tmp, "m.cleanrl_model")
            for f in (init, init + ".action_interface.json"):
                open(f, "w").close()
            with mock.patch.dict(os.environ, {"KEVINZ_CHAMPION_WEIGHTS": "/w.npz"}):
                for kw in ({"sizes": "11,14"},  # no any arch
                           {"arch": "spatial_resnet_any", "sizes": "11,14,16"},  # 3 sizes, 2 shards
                           {"arch": "spatial_resnet_any", "seats": "3"},  # seats without any-size
                           {"arch": "spatial_resnet_any", "sizes": "11", "seats": "5"}):
                    with self.assertRaises((SystemExit, ValueError), msg=str(kw)):
                        LL.build_all(self.ns(init, tmp, **kw))


class TrainerPathTests(unittest.TestCase):
    def test_runs_dir_and_ancestor_rule(self):
        from py_rl.cleanrl.cleanrl import ppo_ragged as P

        src = open(P.__file__).read()
        self.assertIn('os.environ.get("POLYVISION_RUNS_DIR", "").strip() or "runs"', src)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.cleanrl_model")
            open(path, "w").close()
            for version, want in (("combat_v5+tribe_inputs_v3", False), ("combat_v5+any_size_v1", True)):
                with open(path + ".action_interface.json", "w") as f:
                    json.dump({"phase1_environment_version": version, "actor_mode": "legal_features"}, f)
                env = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ANY_SIZE": "1"}
                self.assertEqual(P._ancestor_playable(path, env), want, version)
                self.assertTrue(P._ancestor_playable(path, {"POLYVISION_COMBAT_MODE": "1"}))
            args = SimpleNamespace(init_from=path)
            env = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ANY_SIZE": "1", "POLYVISION_COMBAT_LEAGUE": "1",
                   S.LEAGUE_MIX_ENV_VAR: "0.35,0.5,0.15"}
            with contextlib.redirect_stdout(io.StringIO()):
                P.league_mix_setup(args, {"league_latest_every": 2}, tmp, environ=env)
            self.assertEqual(env[S.LEAGUE_ANCESTOR_ENV_VAR], os.path.abspath(path))  # the any-size version above


# --- engine ------------------------------------------------------------------------------------------------------------

def _save_any_checkpoint(encoder, path):
    """A spatial_resnet_any checkpoint (random weights) with the sidecar the trainer would write for `encoder`."""
    import torch

    agent = NPT._agent(SimpleNamespace(observation_space=encoder.observation_space,
                                       action_space=encoder.action_space), arch="spatial_resnet_any")
    torch.save(agent.state_dict(), path)
    meta = dict(encoder.metadata(actor_mode="legal_features", max_legal_actions=16384),
                network_arch="spatial_resnet_any", actor_mode="legal_features", max_legal_actions=16384)
    with open(path + ".action_interface.json", "w") as f:
        json.dump(meta, f, default=str)
    return path


@unittest.skipUnless(NPT.REAL_OK, "needs the econ11 checkpoint (for its interface) and engine_fast")
class AnySizeSnapshotTest(NPT._WrapperCase):
    EXTRA_ENV = {"POLYVISION_POLYBOTS_SIZES": "11,14"}

    def test_any_size_checkpoint_loads_as_a_snapshot_at_each_size(self):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py.environment_contract import CheckpointCompatibilityError

        with tempfile.TemporaryDirectory() as tmp:
            path = _save_any_checkpoint(AS.wrap_encoder(self.base.copy(), 14),
                                        os.path.join(tmp, "main_1.cleanrl_model"))
            with self.assertRaises(CheckpointCompatibilityError):  # the plain 11x11 encoder refuses it (as before)
                pe.load_snapshot(path, self.base, memo=False)
            for size in (11, 14):
                env = self.make_env(False, size=size)
                snap = pe.load_snapshot(path, env.encoder, memo=False)
                with mock.patch.dict(os.environ, env._test_vars):
                    obs, info = env.reset(seed=5030 + size, options={"map_seed": 5030 + size})
                ids = np.asarray(info["legal_global_ids_padded"])
                valid = np.asarray(info["legal_action_valid_mask"], bool)
                feats = np.asarray(info["legal_action_features_padded"], np.float32)
                gid = snap.act(obs, ids, valid, feats)
                self.assertIn(int(gid), set(ids[valid].tolist()))


@unittest.skipUnless(NPT.REAL_OK, "needs the econ11 checkpoint (for its interface) and engine_fast")
class RolePairingNSeatSchedulerTest(unittest.TestCase):
    """League exploiter + pairing on the batched scheduler: 2 shards (11 and 14), 2-4 seats, an any-size snapshot."""

    def test_rollout(self):
        import torch

        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import environment_contract as C

        with tempfile.TemporaryDirectory() as tmp:
            extra = {"POLYVISION_N_PLAYERS": "1", "POLYVISION_POLYBOTS_SEATS": "2,3,4", "POLYVISION_MAX_TURNS": "5",
                     "POLYVISION_POLYBOTS_SIZES": "11,14", "POLYVISION_COMBAT_LEAGUE": "1",
                     S.LEAGUE_ROLE_ENV_VAR: "league_exploiter", LR.ROOT_ENV_VAR: tmp,
                     "POLYVISION_LEAGUE_PAIRING": "1", "POLYVISION_COMBAT_LEAGUE_SHARE": "process",
                     "POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB": "0.2",
                     "POLYVISION_COMBAT_LEAGUE_GLOB": os.path.join(tmp, "pool", "*.cleanrl_model"),
                     "POLYVISION_POLYBOTS_LEARNER_TRIBES": "2,4,6,7,8,9,10,11,12,13,14,15"}
            with NPT._clean_env(NPT._real_env(extra)):
                meta = C.read_checkpoint_metadata(ECON11)
                pe.use_checkpoint_interface(meta, source="--init-from checkpoint",
                                            growable=(C.TRIBE_INPUTS_ENV_VAR, C.N_PLAYERS_ENV_VAR))
                base = pe.WrapperEncoder(pe.start_tribes_wrapper(max_turns=5))
                os.makedirs(os.path.join(tmp, "pool"))
                _save_any_checkpoint(AS.wrap_encoder(base.copy(), 11),
                                                 os.path.join(tmp, "pool", "main_7.cleanrl_model"))
                from pol_env.Tribes.py.batched.scheduler import ShardedRaggedScheduler

                sched = ShardedRaggedScheduler(8, 2, {"privileged": True}, legal_trim=32, max_legal=16384, priv=True)
                try:
                    sched.reset(seed=5060)
                    sched.settle()
                    torch.manual_seed(3)
                    agent = NPT._agent(SimpleNamespace(observation_space=sched.observation_space,
                                                       action_space=sched.action_space))

                    def policy(obs, legal, keys):
                        ids, valid, feats = legal
                        with torch.no_grad():
                            gid, sel, logp, _e, value = agent.get_action_and_value(
                                torch.as_tensor(obs), legal_global_ids=torch.as_tensor(ids).long(),
                                legal_action_valid_mask=torch.as_tensor(valid),
                                legal_action_features=torch.as_tensor(feats))
                        return sel.numpy(), gid.numpy(), logp.numpy(), value.numpy().reshape(-1)

                    finals = []
                    for _ in range(12):
                        finals += sched.collect(policy, 128).final_infos
                        if len(finals) >= 10:
                            break
                finally:
                    sched.close()
            self.assertGreaterEqual(len(finals), 6)
            infos = [i for _s, i in finals]
            seats = {int(i["league_pair_seats"]) for i in infos}
            sizes = {int(i["league_pair_size"]) for i in infos}
            self.assertTrue(seats <= {2, 3, 4} and len(seats) >= 2, seats)
            self.assertEqual(sizes, {11, 14})
            for i in infos:
                self.assertIn(int(i["polybots_learner_tribe"]), (2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15))
                self.assertIn("combat_league_score", i)
                n = int(i["league_pair_seats"])
                self.assertEqual(int(i.get("polybots_n_seats", 2)), n)
                if n > 2:
                    opps = [int(x) for x in i["league_pair_opponent_tribes"].split(",")]
                    self.assertEqual(len(opps), n - 1)
                    self.assertAlmostEqual(i["league_pair_score"], (n - i["combat_end_placement"]) / (n - 1))
            # the any-size snapshot was played (not rejected) in some game
            self.assertTrue(any("main_7" in str(i.get("combat_league_opponent", "")) for i in infos),
                            [i.get("combat_league_opponent") for i in infos])


if __name__ == "__main__":
    unittest.main()
