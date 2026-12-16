"""ppo_update.DeviceTurn: one thread at a time on the device (ppo.py --async-update on MPS)."""

import threading
import time
import unittest

import torch

from py_rl.cleanrl.cleanrl.ppo_update import DeviceTurn


class DeviceTurnTest(unittest.TestCase):
    def test_mutual_exclusion(self):
        turn = DeviceTurn("cpu")
        inside = []
        overlaps = []

        def worker(n):
            for _ in range(n):
                turn.acquire()
                inside.append(1)
                if len(inside) > 1:
                    overlaps.append(1)
                time.sleep(0.0005)
                inside.pop()
                turn.release()

        threads = [threading.Thread(target=worker, args=(50,)) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(overlaps, [])

    def test_held_and_misuse(self):
        turn = DeviceTurn("cpu")
        self.assertFalse(turn.held())
        turn.acquire()
        self.assertTrue(turn.held())
        with self.assertRaises(RuntimeError):
            turn.acquire()
        turn.release()
        self.assertFalse(turn.held())
        with self.assertRaises(RuntimeError):
            turn.release()

    def test_yield_without_waiters_keeps_the_device(self):
        turn = DeviceTurn("cpu")
        turn.acquire()
        turn.yield_()
        self.assertTrue(turn.held())
        turn.release()

    def test_yield_hands_over_to_a_waiter(self):
        """The learner (holder) yields between minibatches: a waiting rollout gets its turn before the learner goes on."""
        turn = DeviceTurn("cpu")
        order = []
        turn.acquire()
        got = threading.Event()

        def rollout():
            turn.acquire()
            order.append("rollout")
            got.set()
            turn.release()

        t = threading.Thread(target=rollout)
        t.start()
        while turn._waiters == 0:
            time.sleep(0.001)
        turn.yield_()
        order.append("learner")
        self.assertTrue(got.is_set())
        self.assertEqual(order, ["rollout", "learner"])
        turn.release()
        t.join()

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS only")
    def test_mps_sync_on_release(self):
        turn = DeviceTurn("mps")
        turn.acquire()
        x = torch.ones(256, 256, device="mps") @ torch.ones(256, 256, device="mps")
        turn.release()
        self.assertEqual(float(x[0, 0].cpu()), 256.0)


if __name__ == "__main__":
    unittest.main()
