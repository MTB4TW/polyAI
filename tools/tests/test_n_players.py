"""N players (POLYVISION_N_PLAYERS=1, CHANGELOG 186, docs/tribes-maps/DESIGN.md section 4).

Pure tests (no engine, no JVM): the seat mix and per-seat tribe lists, elimination by skipped turns, placements and
the placement reward, the layout with the flag off (unchanged) and on (block order), the flag's requirements, the
version suffix and checkpoint interface, the block insert / remove round trip, init_from's index map from an any-size
layout without the block, and CombatReward's placement payout.

Engine tests (engine_fast; skipped otherwise): 3- and 4-seat games played by scripted seats to the end: every seat
eliminated by the engine is recorded once, in order, and never moves again; the places are a ranking.

Engine + JVM wrapper tests (econ11's interface; skipped otherwise):
- 3- and 4-seat envs (random learner, rush / heuristic / random seats) run to completion with consistent placement
  rewards, outcome rewards and end info, the learner's elimination ending its episode;
- a 2-seat game is identical with the flag on (seat mix 2,3,4 drawing 2) and off: rewards, legal sets, and the
  observation once the N-player block is taken out;
- the opponent set encoder of spatial_resnet_any sees 1, 2 and 3 opponents (and the seat count) from real
  observations; the per-seat value head is used above two seats;
- econ11 warm-started into spatial_resnet_any with the flag on gives econ11's value and logits on 2-seat 11x11
  positions padded to 16x16 (new inputs at zero weight);
- the batched slot machine plays 3- and 4-seat games to completion.
Dev seeds 1-100 / 5001-5200 only (diagnostic).
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ECON11 = os.environ.get(
    "ECON11_CHECKPOINT",
    "/Users/kevinlai/repos/polyAI-wt-f3/runs/play/lev_econ11_5002k/model_checkpoint_5002649.cleanrl_model")
COMBAT = {"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}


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


REAL_OK = os.path.isfile(ECON11) and os.path.isfile(ECON11 + ".action_interface.json") and _have_engine()


def _real_env(extra=None):
    env = dict(COMBAT, POLYVISION_COMBAT_LEAGUE="0", POLYVISION_POLYBOTS_OPPONENT="rush", POLYVISION_MAX_TURNS="30",
               POLYVISION_PRIVILEGED_OBS="1", POLYVISION_TRIBE_INPUTS="1", POLYVISION_COMPACT_LEGAL_INFO="0",
               POLYVISION_MAX_LEGAL_ACTIONS="512", POLYVISION_ANY_SIZE="1", POLYVISION_LEGAL_CEILING="16384",
               POLYVISION_RULES="polytopia_2_15", POLYVISION_POLYBOTS_SIZES="11")
    env.update(extra or {})
    return env


# --- pure ----------------------------------------------------------------------------------------------------------

class ConfigTest(unittest.TestCase):
    def test_seat_mix_and_tribes(self):
        from pol_env.Tribes.py import n_players as NP
        self.assertEqual(NP.parse_seats("2,3:2,4"), [(2, 1.0), (3, 2.0), (4, 1.0)])
        self.assertEqual(NP.seat_mix({}), [(2, 1.0)])
        for bad in ("5", "1", "3,3", "3:0"):
            with self.assertRaises(ValueError):
                NP.parse_seats(bad)
        self.assertEqual(NP.parse_seat_tribes("4,7;10,13;2"), ((4, 7), (10, 13), (2,)))
        self.assertEqual(NP.parse_seat_tribes(";10"), ((), (10,)))
        with self.assertRaises(ValueError):
            NP.parse_seat_tribes("1")
        with self.assertRaises(ValueError):
            NP.parse_seat_tribes("4;4;4;4")
        self.assertEqual(NP.opponent_tribe_lists(4, 7, ((), (10, 13)), (4, 5)), [(7,), (10, 13), (4, 5)])
        self.assertEqual(NP.seat_order(3, 4), [4, 1, 2])
        self.assertEqual(NP.seat_order(1, 2), [2])
        # the seat generator depends on the map seed only
        a, b = NP.seat_rng(5001), NP.seat_rng(5001)
        self.assertEqual(a.integers(0, 1000, 5).tolist(), b.integers(0, 1000, 5).tolist())
        self.assertEqual({NP.draw_seat_count([(3, 1.0)], NP.seat_rng(s)) for s in range(1, 20)}, {3})
        self.assertEqual({NP.draw_seat_count([(2, 1.0), (4, 1.0)], NP.seat_rng(s)) for s in range(1, 40)}, {2, 4})

    def test_config_reads_the_mix_only_with_the_flag(self):
        from pol_env.Tribes.py import polybots_env as pe
        base = dict(COMBAT, POLYVISION_POLYBOTS_SEATS="3,4", POLYVISION_POLYBOTS_SEAT_TRIBES="4;5")
        with _clean_env(base):
            self.assertEqual(pe.PolybotsConfig.from_environ().seats, ((2, 1.0),))
        with _clean_env(dict(base, POLYVISION_ANY_SIZE="1", POLYVISION_N_PLAYERS="1")):
            c = pe.PolybotsConfig.from_environ()
            self.assertEqual(c.seats, ((3, 1.0), (4, 1.0)))
            self.assertEqual(c.seat_tribes, ((4,), (5,)))
            # opponent 1's list is the existing opponent-tribe draw's (it used to be ignored silently)
            self.assertEqual(c.opponent_tribes, (4,))
        with _clean_env(dict(base, POLYVISION_ANY_SIZE="1", POLYVISION_N_PLAYERS="1",
                             POLYVISION_POLYBOTS_SEAT_TRIBES=";5")):
            self.assertEqual(pe.PolybotsConfig.from_environ().opponent_tribes, pe.PolybotsConfig.opponent_tribes)
        with _clean_env(dict(base, POLYVISION_ANY_SIZE="1", POLYVISION_N_PLAYERS="1",
                             POLYVISION_POLYBOTS_OPPONENT_TRIBES="4")):
            self.assertEqual(pe.PolybotsConfig.from_environ().opponent_tribes, (4,))
        with _clean_env(dict(base, POLYVISION_ANY_SIZE="1", POLYVISION_N_PLAYERS="1",
                             POLYVISION_POLYBOTS_OPPONENT_TRIBES="7")):
            with self.assertRaises(ValueError):
                pe.PolybotsConfig.from_environ()

    def test_flag_requirements(self):
        from pol_env.Tribes.py import environment_contract as C
        self.assertFalse(C.resolve_n_players({}))
        self.assertFalse(C.resolve_n_players({"POLYVISION_N_PLAYERS": "0"}))
        with self.assertRaises(ValueError):
            C.resolve_n_players({"POLYVISION_N_PLAYERS": "1"})  # not combat
        with self.assertRaises(ValueError):
            C.resolve_n_players(dict(COMBAT, POLYVISION_N_PLAYERS="1"))  # no any-size
        with self.assertRaises(ValueError):
            C.resolve_n_players(dict(COMBAT, POLYVISION_N_PLAYERS="1", POLYVISION_ANY_SIZE="1",
                                     POLYVISION_ENGINE="tribes"))
        self.assertTrue(C.resolve_n_players(dict(COMBAT, POLYVISION_N_PLAYERS="1", POLYVISION_ANY_SIZE="1")))


class PlacementTest(unittest.TestCase):
    def test_skipped_seats(self):
        from pol_env.Tribes.py.n_players import skipped_seats
        self.assertEqual(skipped_seats(1, 2, [1, 2, 3], []), [])
        self.assertEqual(skipped_seats(1, 3, [1, 2, 3], []), [2])
        self.assertEqual(skipped_seats(3, 2, [1, 2, 3, 4], []), [4, 1])
        self.assertEqual(skipped_seats(3, 2, [1, 2, 3, 4], [4]), [1])
        self.assertEqual(skipped_seats(4, 2, [1, 2, 3, 4], [1]), [])

    def test_placements(self):
        from pol_env.Tribes.py.n_players import placement_reward, placements
        # 1v1: the existing win / loss
        p = placements([1, 2], [], winner=2)
        self.assertEqual(p, {2: 1.0, 1: 2.0})
        self.assertEqual((placement_reward(p[2], 2), placement_reward(p[1], 2)), (1.0, -1.0))
        self.assertEqual(placement_reward(placements([1, 2], [])[1], 2), 0.0)  # a timeout: shared
        # 4 seats: 3 then 1 eliminated, 2 wins (4 was beaten at the very end)
        p = placements([1, 2, 3, 4], [3, 1], winner=2)
        self.assertEqual(p, {3: 4.0, 1: 3.0, 2: 1.0, 4: 2.0})
        np.testing.assert_allclose([placement_reward(p[s], 4) for s in (2, 4, 1, 3)], [1.0, 1.0 / 3, -1.0 / 3, -1.0])
        # a timeout after one elimination: the survivors share places 1-3
        p = placements([1, 2, 3, 4], [3])
        self.assertEqual(p, {3: 4.0, 1: 2.0, 2: 2.0, 4: 2.0})
        self.assertAlmostEqual(placement_reward(2.0, 4), 1.0 / 3)
        # 3 seats, the learner out first while two play on
        p = placements([1, 2, 3], [2])
        self.assertEqual(p[2], 3.0)
        self.assertEqual(placement_reward(p[2], 3), -1.0)
        self.assertEqual(sum(placements([1, 2, 3, 4], [4], winner=1).values()), 10.0)


class LayoutTest(unittest.TestCase):
    def test_off_unchanged_and_on_order(self):
        from pol_env.Tribes.py import environment_contract as C
        with _clean_env(dict(COMBAT, POLYVISION_ANY_SIZE="1")):
            off = C.observation_layout(14, 14, "polytopia_2_15", False, True, True, tribe_inputs=True, any_size=True)
        explicit = C.observation_layout(14, 14, "polytopia_2_15", False, True, True, tribe_inputs=True, any_size=True,
                                        full_game=False, n_players=False)
        self.assertEqual(off, explicit)
        self.assertFalse(off.n_players)
        for fg in (False, True):
            on = C.observation_layout(14, 14, "polytopia_2_15", False, True, True, tribe_inputs=True, any_size=True,
                                      full_game=fg, n_players=True)
            ref = C.observation_layout(14, 14, "polytopia_2_15", False, True, True, tribe_inputs=True, any_size=True,
                                       full_game=fg, n_players=False)
            n = on.n_tiles
            self.assertEqual(on.expected_obs_dim, ref.expected_obs_dim + 6 * n + 120)
            self.assertEqual(on.n_players_start, ref.full_game_end)
            self.assertEqual(on.n_players_end, on.board_mask_start)
            self.assertEqual(on.opponent_slot_scalar_start, on.full_game_scalar_end)
            self.assertEqual(on.opponent_slot_scalar_end, on.any_size_scalar_start)
            self.assertEqual(on.opponent_slot_scalar_end - on.opponent_slot_scalar_start,
                             C.OPPONENT_SLOTS * C.OPPONENT_SLOT_DIM)
        with _clean_env(dict(COMBAT, POLYVISION_ANY_SIZE="1", POLYVISION_N_PLAYERS="1")):
            self.assertTrue(C.observation_layout(11, 11, any_size=True).n_players)
            self.assertFalse(C.observation_layout(11, 11).n_players)  # the wrapper's own encoding never has it

    def test_version_and_interface(self):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe
        v = "combat_v5+any_size_v1+rules_polytopia_2_15"
        nv = C.n_players_version(v)
        self.assertEqual(nv, "combat_v5+any_size_v1+n_players_v1+rules_polytopia_2_15")
        self.assertEqual(C.n_players_version(nv), nv)
        self.assertTrue(C.n_players_of_version(nv) and not C.n_players_of_version(v))
        self.assertNotIn(C.N_PLAYERS_ENV_VAR, pe.checkpoint_interface({"phase1_environment_version": v}))
        self.assertEqual(pe.checkpoint_interface({"phase1_environment_version": nv})[C.N_PLAYERS_ENV_VAR], "1")
        # a checkpoint without N players refuses the flag unless a warm start grows it
        meta = {"phase1_environment_version": v}
        with _clean_env(dict(COMBAT, POLYVISION_N_PLAYERS="1")):
            with self.assertRaises(SystemExit):
                pe.use_checkpoint_interface(meta, environ=dict(os.environ))
            pe.use_checkpoint_interface(meta, environ=dict(os.environ), growable=(C.N_PLAYERS_ENV_VAR,))

    def test_block_round_trip_and_init_from_map(self):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import n_players as NP
        from py_rl.cleanrl.cleanrl.init_from import observation_index_map
        src = C.observation_layout(11, 11, "polytopia_2_15", False, True, True, tribe_inputs=True)
        dst = C.observation_layout(11, 11, "polytopia_2_15", False, True, True, tribe_inputs=True, n_players=True)
        rng = np.random.default_rng(1)
        vec = rng.normal(size=src.expected_obs_dim).astype(np.float32)
        block = {"planes": rng.normal(size=(6, 11, 11)).astype(np.float32),
                 "scalars": rng.normal(size=120).astype(np.float32)}
        out = NP.insert_block(vec, src, dst, {C.N_PLAYERS_OBS_KEY: block})
        self.assertEqual(out.shape, (dst.expected_obs_dim,))
        np.testing.assert_array_equal(NP.remove_block(out, dst), vec)
        np.testing.assert_array_equal(out[dst.n_players_start:dst.n_players_end], block["planes"].reshape(-1))
        np.testing.assert_array_equal(out[dst.opponent_slot_scalar_start:dst.opponent_slot_scalar_end],
                                      block["scalars"])
        with self.assertRaises(ValueError):
            NP.insert_block(vec, src, dst, {})
        # an any-size source without the block maps into the N-player target (and the econ11 layout too)
        a_src = C.observation_layout(14, 14, "polytopia_2_15", False, True, True, tribe_inputs=True, any_size=True,
                                     full_game=False, n_players=False)
        a_dst = C.observation_layout(14, 14, "polytopia_2_15", False, True, True, tribe_inputs=True, any_size=True,
                                     full_game=False, n_players=True)
        m = observation_index_map(a_src, a_dst)
        self.assertIsNotNone(m)
        self.assertEqual(len(set(m)), a_src.expected_obs_dim)
        self.assertFalse(set(m) & set(range(a_dst.n_players_start, a_dst.n_players_end)))
        self.assertFalse(set(m) & set(range(a_dst.opponent_slot_scalar_start, a_dst.opponent_slot_scalar_end)))
        self.assertEqual(m[a_src.board_mask_start], a_dst.board_mask_start)
        self.assertEqual(m[a_src.any_size_scalar_start], a_dst.any_size_scalar_start)
        e11 = C.observation_layout(11, 11, "polytopia_2_15", False, True, True)
        self.assertIsNotNone(observation_index_map(e11, a_dst))


class RewardTest(unittest.TestCase):
    def test_placement_payout(self):
        from pol_env.Tribes.py import polybots_env as pe
        from pol_env.Tribes.py.register_env import TribesGymWrapper  # noqa: F401  (the reward host's methods)
        w = dict(pe.load_combat_reward_weights())
        r = pe.CombatReward(w, 20)
        state = {"units": [], "cities": [], "tiles": [], "tribes": {"0": {"cities": 0, "score": 0, "kills": 0},
                                                                   "1": {"cities": 0, "score": 0, "kills": 0}}}
        try:
            r.reset(state)
        except Exception as exc:  # the reward host needs a richer state on this branch: covered by the env tests
            self.skipTest(f"reward host: {exc}")
        cases = [(1.0, True, False, w["win"]), (-1.0, True, False, w["loss"]),
                 (1.0 / 3, True, False, w["win"] / 3), (-1.0 / 3, True, False, w["loss"] / 3),
                 (0.0, False, True, w["timeout"])]
        for value, te, tr, want in cases:
            r.reset(state)
            r.pending_placement = value
            got = r.step(state, {"type": "END_TURN"}, [], {}, "ongoing", te, tr, 5)["outcome_reward"]
            self.assertAlmostEqual(got, want)
            self.assertIsNone(r.pending_placement)
        r.reset(state)
        self.assertEqual(r.step(state, {"type": "END_TURN"}, [], {}, "win", True, False, 5)["outcome_reward"],
                         w["win"])


# --- engine only ---------------------------------------------------------------------------------------------------

@unittest.skipUnless(_have_engine(), "needs engine_fast")
class EngineEliminationTest(unittest.TestCase):
    """Scripted seats play 3- and 4-seat games to the end (dev seeds 1-12)."""

    def test_eliminations_and_places(self):
        from pol_env.Tribes.py import n_players as NP
        from pol_env.Tribes.py import polybots_env as pe
        ef = pe.import_engine()
        batch = pe.make_batch(ef, 11)
        seen_elim = 0
        for seed in range(1, 13):
            n = 3 + seed % 2
            g = pe.EngineGame(batch, ef)
            g.reset(seed, [4, 7, 13, 10][:n], 1, pe.MODE_MIGHT, 6000)
            rng = np.random.default_rng(seed)
            moved_after = {}
            while g.playing() and g.decisions < 20000:
                mover = g.mover()
                self.assertNotIn(mover, g.eliminated)  # an eliminated seat never moves again
                g.play(pe.rush_move(g.turn(), rng))
                moved_after[mover] = len(g.eliminated)
            self.assertEqual(g.status, pe.STATUS_ENDED, seed)
            w = g.winner()
            self.assertIn(w, g.seats)
            self.assertNotIn(w, g.eliminated)
            self.assertEqual(len(g.eliminated), len(set(g.eliminated)))
            self.assertGreaterEqual(len(g.eliminated), n - 2)  # the last loser falls with the game's end
            for s in g.eliminated:
                self.assertEqual(g.eliminated_turns[s], g.turns_ended[s])
            seen_elim += len(g.eliminated)
            p = NP.placements(g.seats, g.eliminated, w)
            self.assertEqual(p[w], 1.0)
            self.assertAlmostEqual(sum(p.values()), n * (n + 1) / 2)
            for k, s in enumerate(g.eliminated):
                self.assertEqual(p[s], n - k)
        self.assertGreater(seen_elim, 6)


class OpponentBlockSeatTest(unittest.TestCase):
    """polybots_extra.opponent before contact reads the next seat in turn order, never seat 0 or -1 (the 1v1
    fallback 3 - me named no seat for seats 3 and 4, so every unowned explored tile counted as the enemy's)."""

    def test_unmet_enemy_is_the_next_seat(self):
        from pol_env.Tribes.py import polybots_env as pe
        from pol_env.Tribes.py.polybots_extra import Ctx
        from pol_env.Tribes.py.polybots_extra import opponent as op
        from tools import arena_bot as ab
        ef = pe.import_engine()
        batch = pe.make_batch(ef, 11)
        sides = []
        real = op.evidence_bits
        for n in (2, 3, 4):
            g = pe.EngineGame(batch, ef)
            g.reset(7, [4, 7, 13, 10][:n], 1, pe.MODE_MIGHT, 6000)
            rng = np.random.default_rng(7)
            seen = set()
            while g.playing() and len(seen) < n and g.decisions < 400:
                me = g.mover()
                turn = g.turn()
                if me not in seen:
                    seen.add(me)
                    ctx = Ctx(turn=turn, tr=ab.translate(turn, g.turns_ended[me]), turns_ended=g.turns_ended[me],
                              memory={})
                    sides.clear()
                    with patch.object(op, "evidence_bits",
                                      lambda p, e, side, *a, **k: sides.append(side) or real(p, e, side, *a, **k)):
                        op.compute(ctx)
                    rows = [r for r in np.asarray(turn.players).tolist() if 0 < int(r[0]) != me]
                    if not rows:  # unmet: the next seat (3 - me in a 1v1)
                        self.assertEqual(sides, [me % n + 1], (n, me))
                g.play(pe.end_turn_index(turn))
            self.assertEqual(len(seen), n)


# --- engine + JVM wrapper --------------------------------------------------------------------------------------------

class _WrapperCase(unittest.TestCase):
    """One JVM wrapper on econ11's interface (tribe inputs grown); envs built with POLYVISION_N_PLAYERS set or not."""

    EXTRA_ENV = {}

    @classmethod
    def setUpClass(cls):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe

        cls._env = _clean_env(_real_env(cls.EXTRA_ENV))
        cls._env.start()
        cls.meta = C.read_checkpoint_metadata(ECON11)
        pe.use_checkpoint_interface(cls.meta, source="--init-from checkpoint",
                                    growable=(C.TRIBE_INPUTS_ENV_VAR, C.N_PLAYERS_ENV_VAR))
        cls.base = pe.WrapperEncoder(pe.start_tribes_wrapper(max_turns=int(os.environ["POLYVISION_MAX_TURNS"])))

    @classmethod
    def tearDownClass(cls):
        cls._env.stop()

    def make_env(self, n_players: bool, seats: str = "2", opponent: str = "rush", size: int = 11, **extra):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import polybots_env as pe
        env_vars = {"POLYVISION_N_PLAYERS": "1" if n_players else "0", "POLYVISION_POLYBOTS_SEATS": seats,
                    "POLYVISION_POLYBOTS_OPPONENT": opponent}
        env_vars.update(extra)
        with patch.dict(os.environ, env_vars):
            env = pe.PolybotsCombatEnv(encoder=self.base.copy(),
                                       config=AS.config_for_size(pe.PolybotsConfig.from_environ(), size))
        env._test_vars = env_vars
        return env

    @staticmethod
    def play(env, seed, rng, options=None, record=None):
        """One game with a random learner (under the env's own flags); returns the last step's (reward, te, tr,
        info) and the step count."""
        with patch.dict(os.environ, env._test_vars):
            obs, info = env.reset(seed=seed, options=dict({"map_seed": seed}, **(options or {})))
            steps = 0
            while True:
                ids, valid = info["legal_global_ids_padded"], np.flatnonzero(info["legal_action_valid_mask"])
                action = int(ids[int(rng.choice(valid))])
                if record is not None:
                    record.append((obs.copy(), np.asarray(ids)[valid].copy(), action))
                obs, r, te, tr, info = env.step(action)
                steps += 1
                if record is not None:
                    record.append((r, te, tr))
                if te or tr:
                    return r, te, tr, info, steps, obs


@unittest.skipUnless(REAL_OK, "needs the econ11 checkpoint (for its interface) and engine_fast")
class NSeatEnvTest(_WrapperCase):
    def test_three_and_four_seat_games_finish_with_placements(self):
        from pol_env.Tribes.py import n_players as NP
        rng = np.random.default_rng(0)
        out = []
        w = None
        for seats, opponent in (("3", "rush"), ("4", "rush"), ("3", "heuristic"), ("4", "random")):
            env = self.make_env(True, seats, opponent)
            w = env.reward.weights
            for seed in range(5001, 5004):
                r, te, tr, info, steps, obs = self.play(env, seed, rng)
                n = int(seats)
                self.assertTrue(te or tr)
                self.assertEqual(info["polybots_n_seats"], n)
                self.assertEqual(len(env.game.seats), n)
                self.assertEqual(sorted(int(t) > 0 for t in info["polybots_seat_tribes"].split(",")), [True] * n)
                place = info["combat_end_placement"]
                v = NP.placement_reward(place, n)
                self.assertAlmostEqual(info["combat_end_placement_reward"], v)
                want = v * w["win"] if v >= 0 else -v * w["loss"]
                if tr and not te:
                    want += w["timeout"]
                self.assertAlmostEqual(info["combat_outcome_reward"], want, places=5)
                elim = [int(s) for s in info["polybots_eliminated_seats"].split(",") if s]
                self.assertEqual(elim, env.game.eliminated)
                if env.learner_seat in elim:  # its episode ended there, as a loss at its place
                    self.assertTrue(te)
                    self.assertEqual(info["combat_outcome"], "loss")
                    self.assertEqual(place, n - elim.index(env.learner_seat))
                    self.assertTrue(env.game.playing() or env.game.status == 2)
                elif te:
                    self.assertEqual(place, 1.0 if env.game.winner() == env.learner_seat else place)
                    self.assertEqual(info["combat_outcome"],
                                     "win" if env.game.winner() == env.learner_seat else "loss")
                else:  # timeout: the survivors share the top places
                    alive = n - len(elim)
                    self.assertAlmostEqual(place, (1 + alive) / 2.0)
                # the opponent slots: one per other seat, alive flags from the eliminations seen so far
                lay = env.encoder.layout
                o = obs[lay.opponent_slot_scalar_start:lay.opponent_slot_scalar_end].reshape(3, 40)
                self.assertEqual(int(o[:, 20:23].sum()), n - 1)
                out.append((n, te, tr, place, env.learner_seat in elim))
        self.assertEqual({n for n, *_ in out}, {3, 4})
        self.assertTrue(any(lost for *_, lost in out))  # a learner eliminated mid-game was seen

    def test_learner_seat_and_tribes_by_option(self):
        env = self.make_env(True, "4")
        rng = np.random.default_rng(3)
        with patch.dict(os.environ, env._test_vars):
            env.reset(seed=5010, options={"map_seed": 5010, "learner_seat": 3, "seat_tribes": [5, 16, 3],
                                          "learner_tribe": 17})
        self.assertEqual(env.learner_seat, 3)
        self.assertEqual(env.opponent_seat, 4)
        self.assertEqual(env.game.tribes, {1: 16, 2: 3, 3: 17, 4: 5})
        self.assertEqual(env.game.tribe_pair(3), (17, 5))
        self.assertEqual(set(env.seat_policies), {4, 1, 2})
        r, te, tr, info, steps, obs = self.play(env, 5010, rng, {"learner_seat": 3, "seat_tribes": [5, 16, 3]})
        self.assertTrue(te or tr)

    def test_two_seats_identical_with_the_flag_on_and_off(self):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import n_players as NP
        env_off = self.make_env(False)
        env_on = self.make_env(True, "2,3,4")
        seeds = [s for s in range(5001, 5040) if NP.draw_seat_count(env_on.config.seats, NP.seat_rng(s)) == 2][:3]
        self.assertGreaterEqual(len(seeds), 2)
        enc_on = env_on.encoder
        for seed in seeds:
            rec_off, rec_on = [], []
            self.play(env_off, seed, np.random.default_rng(seed), record=rec_off)
            self.play(env_on, seed, np.random.default_rng(seed), record=rec_on)
            self.assertEqual(len(env_on.game.seats), 2)
            self.assertEqual(len(rec_off), len(rec_on))
            for a, b in zip(rec_off, rec_on):
                if len(a) == 3 and not isinstance(a[0], np.ndarray):  # (reward, terminated, truncated)
                    self.assertEqual(a, b)
                    continue
                obs_off, ids_off, act_off = a
                obs_on, ids_on, act_on = b
                np.testing.assert_array_equal(ids_off, ids_on)
                self.assertEqual(act_off, act_on)
                # take the N-player block out of the padded vector: the rest is the flag-off observation
                from pol_env.Tribes.py import n_players as NPm
                unpadded = AS.unpad_observation(obs_on, enc_on.np_layout, enc_on.layout)
                scalars_on = obs_on[enc_on.layout.any_size_scalar_start:]
                inner = NPm.remove_block(unpadded, enc_on.np_layout)
                off_inner = AS.unpad_observation(obs_off, env_off.encoder.np_layout, env_off.encoder.layout)
                np.testing.assert_array_equal(inner, off_inner)
                np.testing.assert_array_equal(scalars_on, obs_off[env_off.encoder.layout.any_size_scalar_start:])


def _agent(env, arch="spatial_resnet_any+nseat_value"):
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    spaces = SimpleNamespace(single_observation_space=env.observation_space, single_action_space=env.action_space)
    return make_agent(spaces, network_arch=arch, actor_mode="legal_features", max_legal_actions=16384,
                      legal_action_feature_dim=164).eval()


@unittest.skipUnless(REAL_OK, "needs the econ11 checkpoint (for its interface) and engine_fast")
class OpponentSetEncoderTest(_WrapperCase):
    def test_one_two_and_three_opponents(self):
        rows = {}
        rng = np.random.default_rng(5)
        envs = {}
        for n in (2, 3, 4):
            env = envs[n] = self.make_env(True, str(n))
            with patch.dict(os.environ, env._test_vars):
                obs, info = env.reset(seed=5020 + n, options={"map_seed": 5020 + n})
                got = [obs.copy()]
                for _ in range(40):
                    ids, valid = info["legal_global_ids_padded"], np.flatnonzero(info["legal_action_valid_mask"])
                    obs, _r, te, tr, info = env.step(int(ids[int(rng.choice(valid))]))
                    if te or tr:
                        break
                    got.append(obs.copy())
            rows[n] = np.stack(got)
        with patch.dict(os.environ, envs[2]._test_vars):
            torch.manual_seed(0)
            agent = _agent(envs[2])
        self.assertIsNotNone(agent.opponent_slice)
        # the zero-initialised projection and seat head made non-trivial, so the set encoder's output shows
        with torch.no_grad():
            agent.opponent_encoder.proj.weight.normal_(0, 0.3)
        values = {}
        for n, x in rows.items():
            xt = torch.as_tensor(x)
            scal = agent.scalars_of(xt) if hasattr(agent, "scalars_of") else xt[:, agent.spatial_dim:]
            o, present = agent.opponent_slots(scal)
            self.assertEqual(present.sum(dim=1).tolist(), [n - 1] * len(x))
            self.assertEqual(agent.n_seats(scal).tolist(), [n] * len(x))
            with torch.no_grad():
                proj, phi = agent.opponent_encoder(o, present)
                values[n] = agent.get_value(xt).view(-1)
                _, combined = agent.encode_state(xt)
                p = torch.softmax(agent.seat_win_logits(combined, agent.n_seats(scal)), dim=-1)
            self.assertTrue(torch.isfinite(proj).all())
            self.assertEqual(float(p[:, n:].sum()), 0.0)  # seats past the game's count get no probability
            if n > 2:  # the per-seat head is the baseline above two seats
                torch.testing.assert_close(values[n], 2.0 * p[:, 0].to(values[n].dtype) - 1.0)
            else:
                torch.testing.assert_close(values[n], agent.critic(combined).view(-1))
        # permuting the present slots changes nothing (the same phi on each, pooled)
        x = torch.as_tensor(rows[4][:4])
        scal = agent.scalars_of(x) if hasattr(agent, "scalars_of") else x[:, agent.spatial_dim:]
        o, present = agent.opponent_slots(scal)
        with torch.no_grad():
            a, _ = agent.opponent_encoder(o, present)
            b, _ = agent.opponent_encoder(o[:, [2, 0, 1]], present[:, [2, 0, 1]])
        torch.testing.assert_close(a, b)


@unittest.skipUnless(REAL_OK, "needs the econ11 checkpoint and engine_fast")
class Econ11WarmStartTest(_WrapperCase):
    """econ11 warm-started into spatial_resnet_any with POLYVISION_N_PLAYERS=1 on 2-seat 11x11 positions."""

    ARCH = "spatial_resnet_any+nseat_value+tribe_guess"
    EXTRA_ENV = {"POLYVISION_POLYBOTS_LEARNER_TRIBES": "10", "POLYVISION_POLYBOTS_OPPONENT_TRIBES": "4,7",
                 "POLYVISION_MAX_TURNS": "20",  # econ11's horizon (its version names it)
                 "POLYVISION_POLYBOTS_SIZES": "11,16"}  # 11x11 games padded to 16x16

    def test_value_and_logits_equal_econ11(self):
        import copy

        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import n_players as NP
        from pol_env.Tribes.py import polybots_env as pe
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.init_from import apply_init_from
        from tools import arena_bot as ab

        env = self.make_env(True, "2")
        old_enc = self.base.copy()
        rows = []
        rng = np.random.default_rng(11)
        with patch.dict(os.environ, env._test_vars):
            for seed in (5031, 5032, 5033, 5034):
                memory = {}
                obs, info = env.reset(seed=seed, options={"map_seed": seed})
                for step in range(120):
                    if step % 3 == 0:
                        turns = env.game.turns_ended[env.learner_seat]
                        with patch.dict(os.environ, {"POLYVISION_N_PLAYERS": "0"}):
                            tr = ab.translate(env._turn, turns, game_tribes=env.game.tribe_pair(env.learner_seat))
                            pe.attach_extra(old_enc, tr, env._turn, turns, copy.deepcopy(memory))
                            e_old = old_enc.encode(tr.obs, tr.legal, turns)
                        ids_ = np.asarray(info["legal_global_ids_padded"]).astype(np.int64)
                        rows.append(dict(obs=obs.copy(), ids=ids_,
                                         valid=np.asarray(info["legal_action_valid_mask"], bool).copy(),
                                         feats=np.asarray(info["legal_action_features_padded"], np.float32).copy(),
                                         old_vec=np.asarray(e_old.vec, np.float32),
                                         old_ids=np.asarray(e_old.ids, np.int64),
                                         old_valid=np.asarray(e_old.valid, bool),
                                         old_feats=np.asarray(e_old.feats, np.float32)))
                    ids, valid = info["legal_global_ids_padded"], np.flatnonzero(info["legal_action_valid_mask"])
                    memory = copy.deepcopy(env._pbx_memory)
                    obs, _r, te, tr_, info = env.step(int(ids[int(rng.choice(valid))]))
                    if te or tr_:
                        break
            enc = env.encoder
            env_meta = dict(enc.metadata(actor_mode="legal_features", max_legal_actions=512), network_arch=self.ARCH)
            self.assertTrue("+n_players_v1" in env_meta["phase1_environment_version"])
            n = int(self.meta["action_space_n"])
            with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "0", "POLYVISION_ANY_SIZE": "0",
                                         "POLYVISION_N_PLAYERS": "0"}):
                src = make_agent(SimpleNamespace(single_observation_space=None,
                                                 single_action_space=SimpleNamespace(n=n)),
                                 network_arch="spatial_resnet_composed", actor_mode="legal_features",
                                 max_legal_actions=512, legal_action_feature_dim=161)
            src.load_state_dict(torch.load(ECON11, map_location="cpu", weights_only=True))
            torch.manual_seed(7)
            tgt = _agent(env, self.ARCH)
            report = apply_init_from(tgt, ECON11, target_meta=env_meta, network_arch=self.ARCH)
        self.assertEqual(report["reset"], [])
        lay = enc.layout
        self.assertEqual((enc.size, lay.width), (11, 16))
        stem = tgt.spatial_backbone.stem[0].weight.detach()
        ch = list(range(lay.n_players_start // lay.n_tiles, lay.n_players_end // lay.n_tiles))
        self.assertEqual(float(stem[:, ch].abs().sum()), 0.0)
        s0 = lay.legacy_scalar_start
        a0, a1 = lay.opponent_slot_scalar_start - s0, lay.opponent_slot_scalar_end - s0
        sc = tgt.scalar_backbone[0].weight.detach()[:, a0:a1]
        self.assertEqual(float(sc.abs().sum()), 0.0)
        # the flags-off wrapper vector equals the env's once its blocks are removed; econ11 reads it without tribes
        src_l = enc.src_layout
        x_old, x_new = [], []
        for r in rows:
            inner = NP.remove_block(AS.unpad_observation(r["obs"], enc.np_layout, enc.layout), enc.np_layout)
            np.testing.assert_array_equal(inner, r["old_vec"])
            v = r["old_vec"]
            x_old.append(np.concatenate([v[:src_l.tribe_scalar_start], v[src_l.tribe_scalar_end:]]))
            x_new.append(r["obs"])
        self.assertGreater(len(rows), 15)
        x_old, x_new = torch.as_tensor(np.stack(x_old)), torch.as_tensor(np.stack(x_new))
        with torch.no_grad():
            torch.testing.assert_close(src.get_value(x_old), tgt.get_value(x_new), rtol=0, atol=1e-5)
            a = src.get_action_distribution(
                x_old, legal_global_ids=torch.as_tensor(np.stack([r["old_ids"] for r in rows])),
                legal_action_valid_mask=torch.as_tensor(np.stack([r["old_valid"] for r in rows])),
                legal_action_features=torch.as_tensor(np.stack([r["old_feats"] for r in rows]))).logits
            b = tgt.get_action_distribution(
                x_new, legal_global_ids=torch.as_tensor(np.stack([r["ids"] for r in rows])),
                legal_action_valid_mask=torch.as_tensor(np.stack([r["valid"] for r in rows])),
                legal_action_features=torch.as_tensor(np.stack([r["feats"] for r in rows]))).logits
        for k, r in enumerate(rows):
            old = dict(zip(r["old_ids"][r["old_valid"]].tolist(), a[k][torch.as_tensor(r["old_valid"])].tolist()))
            new = dict(zip(r["ids"][r["valid"]].tolist(), b[k][torch.as_tensor(r["valid"])].tolist()))
            self.assertEqual(set(old), set(new))
            for gid, val in old.items():
                self.assertAlmostEqual(val, new[gid], delta=1e-5)


@unittest.skipUnless(REAL_OK, "needs the econ11 checkpoint (for its interface) and engine_fast")
class SlotMachineNSeatTest(unittest.TestCase):
    """The ragged trainer's scheduler (batched slot machine, legacy kernels) on 3- and 4-seat games."""

    def test_rollout_finishes_games(self):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe

        with _clean_env(_real_env({"POLYVISION_N_PLAYERS": "1", "POLYVISION_POLYBOTS_SEATS": "3,4",
                                   "POLYVISION_MAX_TURNS": "6"})):
            meta = C.read_checkpoint_metadata(ECON11)
            pe.use_checkpoint_interface(meta, source="--init-from checkpoint",
                                        growable=(C.TRIBE_INPUTS_ENV_VAR, C.N_PLAYERS_ENV_VAR))
            from pol_env.Tribes.py.batched.scheduler import ShardedRaggedScheduler

            sched = ShardedRaggedScheduler(4, 1, {"privileged": True}, legal_trim=32, max_legal=16384, priv=True)
            try:
                sched.reset(seed=5050)
                sched.settle()
                torch.manual_seed(2)
                agent = _agent(SimpleNamespace(observation_space=sched.observation_space,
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
                for _ in range(4):
                    batch = sched.collect(policy, 128)
                    finals += batch.final_infos
                    if len(finals) >= 4:
                        break
            finally:
                sched.close()
            lay = C.observation_layout(11, 11, any_size=True)
            self.assertTrue(lay.n_players)
            self.assertEqual(batch.store.obs.shape[1], lay.expected_obs_dim)
            self.assertGreaterEqual(len(finals), 2)
            seats = {int(i["polybots_n_seats"]) for _s, i in finals}
            self.assertLessEqual(seats, {3, 4})
            for _slot, i in finals:
                self.assertIn("combat_end_placement", i)
                self.assertAlmostEqual(i["combat_end_placement_reward"],
                                       1.0 - 2.0 * (i["combat_end_placement"] - 1) / (i["polybots_n_seats"] - 1))


if __name__ == "__main__":
    unittest.main()
