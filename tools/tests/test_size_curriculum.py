"""Board-size curriculum (POLYVISION_SIZE_CURRICULUM, pol_env/Tribes/py/size_curriculum.py; CHANGELOG 213).

Pure tests (no engine): the mode switch and its requirements, game scores, the deficit scheduler (time shares follow
the weights, also with fewer shards than sizes), the bounded weak-size multipliers, the placement (at most max_moves
shards move, only movable ones), the per-shard progress gate, the launcher flag, flags off = the fixed split
unchanged, and the --resume restore of the state file (CHANGELOG 226: atomic write, round trip, fallbacks).

Real games (engine_fast + the JVM wrapper + the econ11 interface; skipped otherwise): a 2-shard ShardedRaggedScheduler
on an 11 + 14 mix; shard 0 is resized 11 -> 14 between collects: its games restart at 14x14 with episode counters
after the old ones, the next collect's rows carry the new size, and the other shard is untouched. Dev map seeds only
(5001+), diagnostic.
"""

import os
import unittest
from unittest.mock import patch

import numpy as np

from pol_env.Tribes.py import size_curriculum as SC

COMBAT = {"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}


def _clean_env(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("POLYVISION_")}
    env.update(extra)
    return patch.dict(os.environ, env, clear=True)


def _win(size, outcome="win", **kw):
    return dict(polybots_board_size=size, combat_outcome=outcome, **kw)


class ModeTest(unittest.TestCase):
    def test_off_by_default_and_requirements(self):
        self.assertIsNone(SC.resolve_mode({}))
        self.assertIsNone(SC.resolve_mode({SC.CURRICULUM_ENV_VAR: "0"}))
        with self.assertRaises(ValueError):
            SC.resolve_mode({SC.CURRICULUM_ENV_VAR: "weak"})  # no any-size
        with self.assertRaises(ValueError):
            SC.resolve_mode(dict(COMBAT, POLYVISION_ANY_SIZE="1", **{SC.CURRICULUM_ENV_VAR: "harder"}))
        env = dict(COMBAT, POLYVISION_ANY_SIZE="1", POLYVISION_POLYBOTS_SIZES="11,14:2,16")
        self.assertEqual(SC.resolve_mode(dict(env, **{SC.CURRICULUM_ENV_VAR: "rotate"})), "rotate")
        self.assertIsNone(SC.SizeCurriculum.from_env(4, 8, env))
        cur = SC.SizeCurriculum.from_env(4, 8, dict(env, **{SC.CURRICULUM_ENV_VAR: "weak",
                                                             "POLYVISION_SIZE_CURRICULUM_BOUNDS": "0.25,3"}))
        self.assertEqual((cur.mode, cur.sizes, cur.lo, cur.hi), ("weak", [11, 14, 16], 0.25, 3.0))

    def test_build_scheduler_hook_is_none_when_off(self):
        with _clean_env({}):
            self.assertIsNone(SC.build_scheduler_with_curriculum(None, {"slots": 4}, 32, {}))

    def test_scores(self):
        self.assertEqual(SC.game_score({"combat_outcome": "win"}), 1.0)
        self.assertEqual(SC.game_score({"combat_outcome": "loss"}), 0.0)
        self.assertEqual(SC.game_score({"combat_outcome": "timeout"}, 0.25), 0.25)
        self.assertIsNone(SC.game_score({}))
        # N seats: the placement score
        self.assertEqual(SC.game_score({"combat_outcome": "loss", "combat_league_score": 0.5, "league_pair_seats": 3}),
                         0.5)


class SchedulerTest(unittest.TestCase):
    def test_initial_split_matches_fixed_split_when_shards_suffice(self):
        from pol_env.Tribes.py import any_size as AS

        for mix, S in (([(11, 1.0), (14, 2.0), (16, 1.0)], 8), ([(11, 1.0), (14, 1.0)], 2),
                       ([(11, 1.0), (14, 1.0), (16, 1.0)], 3)):
            cur = SC.SizeCurriculum(mix, S)
            self.assertEqual(sorted(cur.initial()), sorted(AS.assign_shard_sizes(mix, S)), (mix, S))

    def test_time_shares_follow_weights_with_few_shards(self):
        # 2 shards, 11:3,14:1: the fixed split can only be [11, 14] (50/50); over time the shares are 75/25
        for mix, S in (([(11, 3.0), (14, 1.0)], 2), ([(11, 1.0), (14, 1.0), (16, 2.0)], 1),
                       ([(11, 1.0), (20, 1.0), (30, 1.0)], 2)):
            cur = SC.SizeCurriculum(mix, S, slots_per_shard=4, games_per_slot=0.0, max_moves=S)
            sizes = cur.initial()
            for _ in range(399):
                sizes = cur.plan(sizes)
            share = cur.slot_rollouts / cur.slot_rollouts.sum()
            np.testing.assert_allclose(share, cur.base, atol=0.01, err_msg=str((mix, S)))

    def test_realised_counts_are_the_rollouts_played(self):
        """The trainer builds the shards with initial() and then calls plan() before every rollout, the first
        included: slot_rollouts must count exactly the planned (played) rollouts, no phantom period for initial()."""
        cur = SC.SizeCurriculum([(11, 3.0), (14, 1.0)], 2, slots_per_shard=4, games_per_slot=0.0, max_moves=2)
        sizes = cur.initial()
        self.assertEqual(int(cur.slot_rollouts.sum()), 0)
        played = np.zeros(2, dtype=np.int64)
        for _ in range(5):
            sizes = cur.plan(sizes)
            for x in sizes:
                played[cur.sizes.index(x)] += 1
        np.testing.assert_array_equal(cur.slot_rollouts, played)

    def test_deficit_debt_stays_bounded(self):
        debt = np.zeros(3)
        total = np.zeros(3)
        w = [0.2, 0.3, 0.5]
        for t in range(1, 500):
            total += SC.deficit_assign(w, debt, 3)
            self.assertTrue(np.all(np.abs(total - np.array(w) * 3 * t) <= 1.0 + 1e-9))

    def test_place_moves_at_most_max_moves_and_only_movable(self):
        cur = [11, 11, 11, 14]
        out = SC.place(cur, [11, 14], [1, 3], movable=[True] * 4, max_moves=1)
        self.assertEqual(sum(a != b for a, b in zip(cur, out)), 1)
        self.assertEqual(out, [11, 11, 14, 14])  # the highest-numbered over-count shard moves
        out = SC.place(cur, [11, 14], [1, 3], movable=[True] * 4, max_moves=5)
        self.assertEqual(sorted(out), [11, 14, 14, 14])
        out = SC.place(cur, [11, 14], [1, 3], movable=[False, False, False, True], max_moves=5)
        self.assertEqual(out, cur)

    def test_progress_gate_and_debt_kept_while_immovable(self):
        cur = SC.SizeCurriculum([(11, 3.0), (14, 1.0)], 2, slots_per_shard=4, games_per_slot=2.0)
        sizes = cur.initial()
        self.assertEqual(sizes, [11, 11])
        for _ in range(5):  # no games finished: nothing may move
            sizes = cur.plan(sizes)
            self.assertEqual(sizes, [11, 11])
        cur.observe([(k, _win(11)) for k in range(4, 8)] * 2, lambda s: s // 4)  # shard 1: 8 games = 2 per slot
        sizes = cur.plan(sizes)
        self.assertEqual(sizes, [11, 14])
        cur.resized([1])
        self.assertEqual(cur.games_since.tolist(), [0, 0])


class WeakTest(unittest.TestCase):
    def _cur(self, **kw):
        return SC.SizeCurriculum([(11, 1.0), (14, 1.0), (16, 1.0)], 6, mode="weak", min_games=10, **kw)

    def test_no_games_keeps_configured_weights(self):
        cur = self._cur()
        np.testing.assert_allclose(cur.weights(), [1 / 3] * 3)
        np.testing.assert_allclose(SC.SizeCurriculum([(11, 1.0), (14, 1.0)], 2, mode="rotate").multipliers(), [1, 1])

    def test_leans_toward_weak_size_within_bounds(self):
        cur = self._cur()
        cur.observe([(0, _win(11))] * 50 + [(0, _win(14, "loss"))] * 50 + [(0, _win(16, "timeout"))] * 50,
                    lambda s: 0)
        w, m = cur.weights(), cur.multipliers()
        self.assertTrue(w[1] > w[2] > w[0], w)
        self.assertTrue(np.all(m >= 0.5 - 1e-12) and np.all(m <= 2.0 + 1e-12), m)
        self.assertAlmostEqual(m[0], 0.5)  # 11 is won: its multiplier sits at the lower bound

    def test_min_games_and_unknown_sizes(self):
        cur = self._cur()
        n = cur.observe([(0, _win(11, "loss"))] * 5 + [(0, {"combat_outcome": "win"}), (0, _win(30))], lambda s: 0)
        self.assertEqual(n, 5)
        self.assertEqual(cur.unknown_size_games, 2)
        np.testing.assert_allclose(cur.multipliers(), [1, 1, 1])  # 5 < min_games

    def test_weak_curriculum_shifts_shards(self):
        cur = SC.SizeCurriculum([(11, 1.0), (14, 1.0)], 4, mode="weak", slots_per_shard=2, min_games=10,
                                games_per_slot=0.0, max_moves=1)
        sizes = cur.initial()
        self.assertEqual(sorted(sizes), [11, 11, 14, 14])
        cur.observe([(0, _win(11))] * 100 + [(2, _win(14, "loss"))] * 100, lambda s: s // 2)
        for _ in range(20):
            sizes = cur.plan(sizes)
        self.assertGreaterEqual(sizes.count(14), 3)
        sc = cur.scalars(sizes)
        self.assertIn("size_curriculum/weight/14", sc)
        self.assertGreater(sc["size_curriculum/weight/14"], sc["size_curriculum/weight/11"])
        self.assertIn("[SIZE_CURRICULUM] weak", cur.line(sizes))


class LauncherTest(unittest.TestCase):
    def test_flag_sets_env_and_allows_fewer_shards(self):
        import argparse
        from pathlib import Path

        from tools.batched import launch_league as LL

        a = argparse.Namespace(arch="spatial_resnet_any", sizes="11,14,16", full_game=False, seats=None,
                               tribe_inputs=False, runs_dir=None, extra=None, size_curriculum="weak")
        argv = ["--network-arch", "x", "--shards", "2", "--max-legal-actions", "512", "--total-timesteps", "10"]
        with _clean_env({}):
            argv2, env = LL.new_model_overlay(a, argv, {}, Path("/nonexistent/league"))
            self.assertEqual(env[SC.CURRICULUM_ENV_VAR], "weak")
            a.size_curriculum = None
            with self.assertRaises(SystemExit):  # 3 sizes on 2 shards without the curriculum
                LL.new_model_overlay(a, argv, {}, Path("/nonexistent/league"))
            a.size_curriculum, a.sizes = "rotate", None
            with self.assertRaises(SystemExit):
                LL.new_model_overlay(a, argv, {}, Path("/nonexistent/league"))



class _FakeSched:
    def __init__(self, sizes, Gs=4):
        self.board_sizes, self.Gs = list(sizes), Gs


class ResumeTest(unittest.TestCase):
    """CHANGELOG 226: the state file is written atomically and a --resume restores the curriculum and shard sizes;
    a missing / corrupt / mismatched file falls back to the first split."""

    MIX = [(11, 1.0), (14, 1.0), (16, 2.0)]

    def _run(self, tmp, rollouts=7):
        cur = SC.SizeCurriculum(self.MIX, 2, mode="weak", slots_per_shard=4, games_per_slot=0.0, max_moves=2,
                                min_games=1)
        sched = _FakeSched(cur.initial())
        drv = SC.CurriculumDriver(cur, sched, 0, tmp)
        for it in range(rollouts):
            sched.board_sizes = cur.plan(sched.board_sizes)
            drv.after_rollout([(0, _win(sched.board_sizes[0], "loss")), (5, _win(sched.board_sizes[1]))], step=it)
        return cur, sched

    def _fresh(self, **kw):
        cur = SC.SizeCurriculum(self.MIX, 2, mode=kw.pop("mode", "weak"), slots_per_shard=4, games_per_slot=0.0,
                                max_moves=2, min_games=1)
        return cur, cur.initial()

    def test_atomic_write_and_round_trip(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            cur, sched = self._run(tmp)
            self.assertEqual(sorted(os.listdir(tmp)), [SC.CurriculumDriver.STATE_FILE])  # no temporary left
            saved = SC.read_state_file(tmp)
            self.assertEqual(saved["shard_sizes"], sched.board_sizes)
            new, first = self._fresh()
            sizes = SC.restore(new, saved, first)
            self.assertEqual(sizes, sched.board_sizes)
            np.testing.assert_allclose(new.debt, cur.debt)
            np.testing.assert_array_equal(new.slot_rollouts, cur.slot_rollouts)
            self.assertEqual((new.periods, new.resizes), (cur.periods, cur.resizes))
            for s in cur.sizes:
                self.assertEqual(list(new.recent[s]), list(cur.recent[s]))
            np.testing.assert_allclose(new.weights(), cur.weights())
            self.assertEqual(new.games_since.tolist(), [0, 0])
            # the restored run plans what the uninterrupted one would (same debt, weights and sizes)
            self.assertEqual(new.plan(sizes), cur.plan(sched.board_sizes))
            json.dumps(new.state())

    def test_missing_corrupt_or_mismatched_falls_back(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(SC.read_state_file(tmp))  # no file
            self.assertIsNone(SC.read_state_file(None))
            with open(os.path.join(tmp, SC.CurriculumDriver.STATE_FILE), "w") as f:
                f.write('{"mode": "weak", "sizes": [11')  # torn
            self.assertIsNone(SC.read_state_file(tmp))
            self._run(tmp)
            good = SC.read_state_file(tmp)
        bad = [None, [], dict(good, mode="rotate"), dict(good, sizes=[11, 14]), dict(good, shards=3),
               dict(good, shard_sizes=[11, 20]), dict(good, shard_sizes=[11]), dict(good, debt=[0.0]),
               dict(good, slot_rollouts="x"), {k: v for k, v in good.items() if k != "periods"},
               dict(good, recent={"11": ["nan"]})]
        for b in bad:
            cur, first = self._fresh()
            before = json.dumps(cur.state())
            self.assertEqual(SC.restore(cur, b, first), first, b if not isinstance(b, dict) else "")
            self.assertEqual(json.dumps(cur.state()), before)  # unchanged
        # an older file without "recent" / "shards": counts and sizes restored, recent scores empty
        cur, first = self._fresh()
        old = {k: v for k, v in good.items() if k not in ("recent", "shards")}
        self.assertEqual(SC.restore(cur, old, first), good["shard_sizes"])
        self.assertEqual(sum(len(r) for r in cur.recent.values()), 0)

    def test_build_hook_restores_only_with_restore_dir(self):
        import argparse
        import tempfile

        built = []

        class FakeSharded:
            def __init__(self, slots, S, spec, legal_trim, max_legal, priv, board_sizes):
                built.append(list(board_sizes))

        env = dict(COMBAT, POLYVISION_ANY_SIZE="1", POLYVISION_POLYBOTS_SIZES="11,14,16:2",
                   **{SC.CURRICULUM_ENV_VAR: "weak", "POLYVISION_SIZE_CURRICULUM_MIN_GAMES": "1",
                      "POLYVISION_SIZE_CURRICULUM_GAMES_PER_SLOT": "0", "POLYVISION_SIZE_CURRICULUM_MAX_MOVES": "2"})
        args = argparse.Namespace(max_legal_actions=512, privileged_critic=False)
        with tempfile.TemporaryDirectory() as tmp, _clean_env(env), \
                patch("pol_env.Tribes.py.batched.scheduler.ShardedRaggedScheduler", FakeSharded):
            _cur, sched = self._run(tmp)
            first = SC.SizeCurriculum.from_env(2, 4).initial()
            self.assertNotEqual(sched.board_sizes, first)  # else the test proves nothing
            SC.build_scheduler_with_curriculum(args, {"slots": 8, "shards": 2}, 32, {})
            SC.build_scheduler_with_curriculum(args, {"slots": 8, "shards": 2}, 32, {}, restore_dir=None)
            SC.build_scheduler_with_curriculum(args, {"slots": 8, "shards": 2}, 32, {}, restore_dir=tmp)
            with tempfile.TemporaryDirectory() as empty:
                SC.build_scheduler_with_curriculum(args, {"slots": 8, "shards": 2}, 32, {}, restore_dir=empty)
        self.assertEqual(built, [first, first, sched.board_sizes, first])


# --- real games ------------------------------------------------------------------------------------------------------

ECON11 = os.environ.get(
    "ECON11_CHECKPOINT",
    "/Users/kevinlai/repos/polyAI-wt-f3/runs/play/lev_econ11_5002k/model_checkpoint_5002649.cleanrl_model")


def _have_engine():
    try:
        import engine_fast  # noqa: F401
    except ImportError:
        return False
    return True


REAL_OK = os.path.isfile(ECON11 + ".action_interface.json") and _have_engine()


def _random_policy(seed=0):
    rng = np.random.default_rng(seed)

    def policy(obs, legal, keys):
        ids, valid, _feats = legal
        n = obs.shape[0]
        sel = np.zeros(n, dtype=np.int64)
        for i in range(n):
            k = np.flatnonzero(valid[i])
            sel[i] = int(rng.choice(k)) if len(k) else 0
        gid = ids[np.arange(n), sel]
        return sel, gid, np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    return policy


@unittest.skipUnless(REAL_OK, "needs the econ11 interface sidecar and engine_fast")
class RealResizeTest(unittest.TestCase):
    def test_resize_between_collects(self):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe

        env = dict(COMBAT, POLYVISION_COMBAT_LEAGUE="0", POLYVISION_POLYBOTS_OPPONENT="rush", POLYVISION_MAX_TURNS="8",
                   POLYVISION_TRIBE_INPUTS="1", POLYVISION_COMPACT_LEGAL_INFO="0", POLYVISION_MAX_LEGAL_ACTIONS="512",
                   POLYVISION_ANY_SIZE="1", POLYVISION_LEGAL_CEILING="16384", POLYVISION_POLYBOTS_SIZES="11,14",
                   POLYVISION_POLYBOTS_MAP="1", POLYVISION_RULES="polytopia_2_15")
        with _clean_env(env):
            meta = C.read_checkpoint_metadata(ECON11)
            pe.use_checkpoint_interface(meta, source="--init-from checkpoint", growable=(C.TRIBE_INPUTS_ENV_VAR,))
            from pol_env.Tribes.py.batched.scheduler import ShardedRaggedScheduler

            sched = ShardedRaggedScheduler(4, 2, {}, legal_trim=32, max_legal=16384, board_sizes=[11, 14])
            try:
                self.assertEqual(sched.board_sizes, [11, 14])
                sched.reset(seed=5001)
                infos = sched.settle()
                self.assertEqual(sorted(int(i["polybots_board_size"]) for i in infos), [11, 14])
                lay = C.observation_layout(14, 14, any_size=True)

                def masks(b):  # read before the next collect (it reuses the store)
                    n = len(b.store)
                    return set(np.unique(b.store.obs[:n, lay.board_mask_start:lay.board_mask_end].sum(axis=1)).tolist())

                self.assertEqual(masks(sched.collect(_random_policy(1), 24)), {121.0, 196.0})
                ep_before = sched.state()["episode"].copy()
                changed = sched.resize_shards([14, 14], seed=5101)
                self.assertEqual(changed, [0])
                self.assertEqual(sched.board_sizes, [14, 14])
                ep_after = sched.state()["episode"]
                np.testing.assert_array_equal(ep_after[:2], ep_before[:2] + 1)  # shard 0: fresh sampler keys
                np.testing.assert_array_equal(ep_after[2:], ep_before[2:])      # shard 1 untouched
                self.assertEqual(sched.resize_shards([14, 14]), [])             # nothing changes: no message
                self.assertEqual(masks(sched.collect(_random_policy(2), 24)), {196.0})
            finally:
                sched.close()


if __name__ == "__main__":
    unittest.main()
