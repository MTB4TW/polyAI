"""The trainer's side of run B's crash (CHANGELOG 127): an empty legal row is named with its env before the device,
and --async-update on MPS runs the update in the main thread.

    .venv/bin/python -m unittest tools.tests.test_trainer_no_legal_action
"""
import threading
import unittest

import numpy as np
import torch

from py_rl.cleanrl.cleanrl.ppo import (
    _InlineExecutor,
    _extract_policy_legal_tensors,
    _extract_vector_legal_tensors,
)

SLOTS, ACTIONS = 64, 900


def infos_of(counts, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for n in counts:
        ids = np.zeros(SLOTS, dtype=np.int64)
        valid = np.zeros(SLOTS, dtype=bool)
        ids[:n] = rng.choice(ACTIONS, size=n, replace=False)
        valid[:n] = True
        info = {"legal_global_ids_padded": ids, "legal_action_valid_mask": valid, "legal_action_count": n,
                "turn_count": 7, "engine": "polybots"}
        rows.append(info)
    keys = rows[0].keys()
    out = {}
    for k in keys:
        vals = [r[k] for r in rows]
        try:
            out[k] = np.stack(vals) if isinstance(vals[0], np.ndarray) else np.asarray(vals)
        except ValueError:
            out[k] = np.asarray(vals, dtype=object)
        out[f"_{k}"] = np.ones(len(rows), dtype=bool)
    return out


class PolicyLegalTensorsTest(unittest.TestCase):
    def test_same_tensors_as_before_when_every_row_has_an_action(self):
        for trim in (0, 32):
            infos = infos_of([3, 40, 1, 17])
            a = _extract_vector_legal_tensors(infos, 4, SLOTS, ACTIONS, "cpu", trim=trim)
            b = _extract_policy_legal_tensors(infos, 4, SLOTS, ACTIONS, "cpu", trim=trim)
            for x, y in zip(a, b):
                self.assertTrue(torch.equal(x, y))
                self.assertEqual((x.dtype, x.shape), (y.dtype, y.shape))

    def test_an_empty_row_is_named_with_its_env(self):
        infos = infos_of([3, 0, 5])
        with self.assertRaisesRegex(RuntimeError, r"env\(s\) \[1\] sent a policy decision with no valid legal action"):
            _extract_policy_legal_tensors(infos, 3, SLOTS, ACTIONS, "cpu", trim=32)
        try:
            _extract_policy_legal_tensors(infos, 3, SLOTS, ACTIONS, "cpu")
        except RuntimeError as err:
            self.assertIn("'turn_count': 7", str(err))


class InlineExecutorTest(unittest.TestCase):
    def test_runs_in_the_calling_thread_and_keeps_the_exception(self):
        ex = _InlineExecutor()
        fut = ex.submit(lambda a, b: (a + b, threading.current_thread()), 2, 3)
        self.assertEqual(fut.result(), (5, threading.current_thread()))
        fut = ex.submit(lambda: 1 / 0)
        self.assertTrue(fut.done())
        with self.assertRaises(ZeroDivisionError):
            fut.result()
        ex.shutdown()


if __name__ == "__main__":
    unittest.main()
