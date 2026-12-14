"""ppo_ragged --async-update on MPS (CHANGELOG 156): the rollout forwards (TorchRowPolicy) take turns on the device with
the learner thread (ppo_update.DeviceTurn), as ppo.py does since CHANGELOG 154."""
import re
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from py_rl.cleanrl.cleanrl.batched_sampler import TorchRowPolicy  # noqa: E402
from py_rl.cleanrl.cleanrl.ppo_update import DeviceTurn  # noqa: E402


def _policy(turn, act):
    p = TorchRowPolicy.__new__(TorchRowPolicy)
    p.device_turn = turn
    p._act = act
    return p


class RowPolicyTurnTest(unittest.TestCase):
    def test_default_has_no_turn(self):
        p = TorchRowPolicy(torch.nn.Identity(), "cpu", sampler=None)
        self.assertIsNone(p.device_turn)

    def test_call_holds_the_turn_and_hands_it_back(self):
        turn = DeviceTurn("cpu")
        seen = []
        p = _policy(turn, lambda o, l, k: seen.append(turn.held()) or (1, 2, 3, 4))
        self.assertEqual(p(None, None, None), (1, 2, 3, 4))
        self.assertEqual(seen, [True])
        self.assertFalse(turn.held())

    def test_reentrant_call_does_not_acquire_twice(self):
        turn = DeviceTurn("cpu")
        turn.acquire()
        p = _policy(turn, lambda o, l, k: turn.held())
        self.assertTrue(p(None, None, None))
        self.assertTrue(turn.held())  # still the caller's
        turn.release()

    def test_released_on_error(self):
        turn = DeviceTurn("cpu")

        def boom(*_a):
            raise ValueError("x")

        with self.assertRaises(ValueError):
            _policy(turn, boom)(None, None, None)
        self.assertFalse(turn.held())
        turn.acquire()  # free
        turn.release()

    def test_forwards_never_overlap_a_learner_that_yields(self):
        """A learner thread holding the turn and yielding between 'minibatches', and rollout forwards on the main
        thread: never both inside their device sections, and the forwards get through while the learner runs."""
        turn = DeviceTurn("cpu")
        inside = [0]
        overlap = []
        forwards_during = [0]
        learner_on = threading.Event()
        done = threading.Event()

        def section(tag):
            inside[0] += 1
            if inside[0] > 1:
                overlap.append(tag)
            time.sleep(0.001)
            inside[0] -= 1

        def learner():
            turn.acquire()
            learner_on.set()
            try:
                for _ in range(40):
                    section("learner")
                    turn.yield_()
            finally:
                turn.release()
                done.set()

        def act(*_a):
            section("forward")
            if not done.is_set():
                forwards_during[0] += 1
            return ()

        p = _policy(turn, act)
        t = threading.Thread(target=learner)
        t.start()
        learner_on.wait()
        while not done.is_set():
            p(None, None, None)
        t.join()
        self.assertEqual(overlap, [])
        self.assertGreater(forwards_during[0], 0)

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_mps_forward_through_the_turn(self):
        turn = DeviceTurn("mps")
        net = torch.nn.Linear(4, 2).to("mps")
        out = []

        def act(o, legal, keys):
            x = torch.as_tensor(np.asarray(o, np.float32)).to("mps")
            out.append(net(x).detach().cpu().numpy())
            return out[-1]

        _policy(turn, act)(np.ones((3, 4)), None, None)
        self.assertEqual(out[0].shape, (3, 2))
        self.assertFalse(turn.held())


class RaggedWiringTest(unittest.TestCase):
    """ppo_ragged.main builds the turn only for --async-update (threaded) on MPS, gives it to the update state and
    the rollout policy, and takes it around the main thread's device sections."""

    @classmethod
    def setUpClass(cls):
        cls.src = (REPO / "py_rl/cleanrl/cleanrl/ppo_ragged.py").read_text()

    def test_turn_only_on_mps_async(self):
        self.assertRegex(self.src, r'if async_update and not async_serial and device\.type == "mps":\s*\n\s*from '
                                   r'py_rl\.cleanrl\.cleanrl\.ppo_update import DeviceTurn')
        self.assertIn("device_turn=device_turn)", self.src)  # UpdateState
        self.assertIn("policy.device_turn = device_turn", self.src)

    def test_device_sections_are_guarded(self):
        for call in ("ragged_update_inputs(batch, device", "ragged_vtrace_fn(batch, device", "nets.acquire(bv)",
                     "params_digest(policy_net.state_dict())", "ub_.build(device)", "sn = take_snapshot(it_k, step_k)"):
            i = self.src.index(call, self.src.index("device_turn = None"))
            window = self.src[max(0, i - 400):i]
            self.assertIn("with on_device():", window, call)

    def test_sigterm_hands_the_turn_over(self):
        body = self.src[self.src.index("def _save_on_terminate():"):self.src.index("def learner_job(")]
        self.assertIn("device_turn.release()", body)
        self.assertIn("_wait_learner(fut)", body)
        self.assertIsNone(re.search(r"fut\.exception\(\)\s+# waits", body))


if __name__ == "__main__":
    unittest.main()
