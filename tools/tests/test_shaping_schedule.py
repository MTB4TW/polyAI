"""ppo_batched --shaping-scale-schedule (CHANGELOG 159): the schedule, the reward's dynamic shaping scale
(CombatReward.shaping_scale / PolybotsCombatEnv.set_shaping_scale), the flag, the resume record and the shard
command (no JVM, no engine: a stub machine)."""
import os
import unittest

import numpy as np

from py_rl.cleanrl.cleanrl.shaping_schedule import parse_schedule, scale_at, schedule_meta


class ScheduleTest(unittest.TestCase):
    def test_piecewise_linear(self):
        pts = parse_schedule("0:1.0,0.6:1.0,1.0:0.0")
        self.assertEqual(pts, [(0.0, 1.0), (0.6, 1.0), (1.0, 0.0)])
        T = 1000
        self.assertEqual(scale_at(pts, 0, T), 1.0)
        self.assertEqual(scale_at(pts, 600, T), 1.0)
        self.assertAlmostEqual(scale_at(pts, 800, T), 0.5)
        self.assertEqual(scale_at(pts, 1000, T), 0.0)
        self.assertEqual(scale_at(pts, 5000, T), 0.0)  # past the end: the last value

    def test_clamps_before_first_point(self):
        pts = parse_schedule("0.5:0.2,1:0.4")
        self.assertEqual(scale_at(pts, 0, 100), 0.2)
        self.assertAlmostEqual(scale_at(pts, 75, 100), 0.3)

    def test_rejects_bad_schedules(self):
        for bad in ("", "0.5", "0:1,0:0.5", "0.6:1,0.2:0", "-0.1:1", "1.5:1", "0:-1", "0:nan", "a:b"):
            with self.assertRaises(ValueError, msg=bad):
                parse_schedule(bad)

    def test_meta(self):
        m = schedule_meta(parse_schedule("0:1,1:0"), 1000, "0:1,1:0")
        self.assertEqual(m["points"], [[0.0, 1.0], [1.0, 0.0]])
        self.assertEqual(m["total_timesteps"], 1000)


def _reward(scale, outcome="ongoing", terminated=False):
    from pol_env.Tribes.py import polybots_env as pe

    w = pe.load_combat_reward_weights({"POLYVISION_COMBAT_REWARD_EARLY_WIN": "10"})
    cr = pe.CombatReward(w, 20)
    cr.host._combat_phi_terms = lambda s: {"city": float(s["phi"])}
    cr.host._combat_event_rewards = lambda pre, post, a, at, legal, so: {"turn_penalty": -0.25, "level_up": 2.0}
    cr.reset({"phi": 1.0})
    cr.shaping_scale = scale
    return cr.step({"phi": 3.0}, {"type": "END_TURN"}, [], {}, outcome, terminated, False, 3), cr


class RewardScaleTest(unittest.TestCase):
    def test_scale_one_is_the_old_expression(self):
        r, _ = _reward(1.0)
        self.assertEqual(r["reward"], float(0.0 + 0.0 + 2.0 + (-0.25 + 2.0)))

    def test_outcome_terms_unscaled(self):
        r, cr = _reward(0.5)
        self.assertEqual(r["reward"], -0.25 + 0.5 * (2.0 + 2.0))  # turn_penalty kept, phi + level_up halved
        self.assertEqual(r["shaping"], 2.0)  # logged parts stay unscaled
        self.assertEqual(cr.components["level_up"], 2.0)
        r, _ = _reward(0.0, outcome="win", terminated=True)
        early = 10.0 * (1.0 - 3.0 / 20.0)
        self.assertAlmostEqual(r["reward"], 30.0 + early - 0.25)  # win + early_win + turn_penalty only

    def test_set_shaping_scale_validates(self):
        from pol_env.Tribes.py import polybots_env as pe

        env = pe.PolybotsCombatEnv.__new__(pe.PolybotsCombatEnv)
        env.reward = pe.CombatReward(pe.load_combat_reward_weights({}), 20)
        self.assertEqual(env.set_shaping_scale(0.25), 0.25)
        self.assertEqual(env.reward.shaping_scale, 0.25)
        for bad in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                env.set_shaping_scale(bad)

    def test_terminal_potential_zero_is_honoured(self):
        from pol_env.Tribes.py import polybots_env as pe

        w = pe.load_combat_reward_weights({"POLYVISION_COMBAT_REWARD_TERMINAL_POTENTIAL": "0"})
        self.assertEqual(w["terminal_potential"], 0.0)
        cr = pe.CombatReward(w, 20)
        cr.host._combat_phi_terms = lambda s: {"city": float(s["phi"])}
        cr.host._combat_event_rewards = lambda *a: {}
        cr.reset({"phi": 1.0})
        r = cr.step({"phi": 3.0}, {"type": "END_TURN"}, [], {}, "loss", True, False, 3)
        self.assertEqual(r["shaping"], -1.0)  # 0 x 3 - 1: the potential is taken back at game end
        self.assertEqual(r["reward"], w["loss"] - 1.0)


class _Slot:
    def __init__(self):
        self.scale = 1.0

    def set_shaping_scale(self, s):
        self.scale = s
        return s


class ShardCommandTest(unittest.TestCase):
    def test_every_slot_gets_the_scale(self):
        saved = dict(os.environ)
        try:
            os.environ.update({"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"})
            from pol_env.Tribes.py.batched.scheduler import set_slots_shaping_scale
        finally:
            os.environ.clear()
            os.environ.update(saved)
        machine = type("M", (), {})()
        machine.slots = [_Slot() for _ in range(5)]
        self.assertEqual(set_slots_shaping_scale(machine, 0.3), 5)
        self.assertEqual([s.scale for s in machine.slots], [0.3] * 5)

    def test_resized_shard_keeps_the_scale(self):
        # CHANGELOG 227: a size-curriculum resize rebuilds the slot envs (at 1.0); the trainer re-sends the scale only
        # when it changes, so _resize_shard carries the old slots' scale over (1.0: nothing is sent)
        from unittest import mock
        saved = dict(os.environ)
        try:
            os.environ.update({"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"})
            from pol_env.Tribes.py.batched import scheduler as S
        finally:
            os.environ.clear()
            os.environ.update(saved)

        class _Env(_Slot):
            def __init__(self, scale=1.0):
                super().__init__()
                self.reward = type("R", (), {"shaping_scale": scale})()
                self.league = None

            def set_shaping_scale(self, s):
                self.reward.shaping_scale = s
                return super().set_shaping_scale(s)

        def machine(scale):
            m = type("M", (), {})()
            m.slots, m.G, m.stats = [_Env(scale) for _ in range(3)], 3, {}
            return m

        for old, want in ((0.4, [0.4] * 3), (1.0, [1.0] * 3)):
            new = machine(1.0)
            with mock.patch.object(S, "build_ragged_machine", return_value=(new, None)), \
                    mock.patch.object(S, "_RaggedSlots", return_value=type("C", (), {"stats": {}})()):
                got, _, _ = S._resize_shard(machine(old), None, 3, 0, {"board_size": 11}, 14, 1)
            self.assertIs(got, new)
            self.assertEqual([e.reward.shaping_scale for e in got.slots], want)


class FlagTest(unittest.TestCase):
    def _prepare(self, extra, scheduler="ragged"):
        from py_rl.cleanrl.cleanrl.ppo_batched import prepare
        saved = dict(os.environ)
        try:
            os.environ.update({"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"})
            return prepare(["--scheduler", scheduler, "--num-envs", "4", *extra])
        finally:
            os.environ.clear()
            os.environ.update(saved)

    def test_recorded_only_when_given(self):
        argv0, base = self._prepare([])
        argv1, on = self._prepare(["--shaping-scale-schedule", "0:1.0,0.6:1.0,1.0:0.0"])
        self.assertNotIn("shaping_scale_schedule", base)
        self.assertEqual(on, dict(base, shaping_scale_schedule="0:1.0,0.6:1.0,1.0:0.0"))
        self.assertEqual(argv0, argv1)
        with self.assertRaises(SystemExit):
            self._prepare(["--shaping-scale-schedule", "0:1,1:0"], scheduler="lockstep")
        with self.assertRaises(SystemExit):
            self._prepare(["--shaping-scale-schedule", "0:1,0:0"])

    def test_resume_record(self):
        from py_rl.cleanrl.cleanrl import resume as R
        base = {"scheduler": "ragged", "slots": 8, "rows_per_rollout": 128, "rng": "counter"}
        self.assertEqual(R.batched_resume_opts(base), base)  # default bundles unchanged
        on = dict(base, shaping_scale_schedule="0:1,1:0")
        self.assertEqual(R.batched_resume_opts(on)["shaping_scale_schedule"], "0:1,1:0")
        self.assertEqual(R.check_batched_resume_args(R.batched_resume_opts(on), on), [])
        notes = R.check_batched_resume_args(R.batched_resume_opts(base), on)
        self.assertTrue(any("shaping_scale_schedule" in n for n in notes))


if __name__ == "__main__":
    unittest.main()
