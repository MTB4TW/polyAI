"""Evaluation-only legal-action overflow (CHANGELOG 181): widen instead of raising when the env var is set."""
import numpy as np
import pytest

from pol_env.Tribes.py import polybots_env as pe


def test_overflow_raises_without_the_flag(monkeypatch):
    monkeypatch.delenv(pe.LEGAL_OVERFLOW_ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match="exceeded max_legal_actions"):
        pe.legal_slot_tensors({g: g for g in range(6)}, 100, 4)


def test_overflow_widens_with_the_flag(monkeypatch):
    monkeypatch.setenv(pe.LEGAL_OVERFLOW_ENV_VAR, "1")
    ids, valid = pe.legal_slot_tensors({g: g for g in (9, 3, 7, 1, 5, 200)}, 100, 4)  # 200 is out of range
    assert ids.tolist() == [1, 3, 5, 7, 9] and valid.all()


def test_under_the_cap_is_unchanged(monkeypatch):
    monkeypatch.setenv(pe.LEGAL_OVERFLOW_ENV_VAR, "1")
    ids, valid = pe.legal_slot_tensors({2: 0, 1: 1}, 100, 4)
    assert ids.tolist() == [1, 2, 0, 0] and valid.tolist() == [True, True, False, False]
