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


def test_training_truncation_keeps_end_turn_and_is_deterministic(monkeypatch):
    monkeypatch.delenv(pe.LEGAL_OVERFLOW_ENV_VAR, raising=False)
    monkeypatch.setenv(pe.LEGAL_TRUNCATE_ENV_VAR, "1")
    mapping = {g: g for g in [0] + list(range(10, 70))}  # 61 legal ids, END_TURN is 0
    ids, valid = pe.legal_slot_tensors(mapping, 100, 8)
    again, _ = pe.legal_slot_tensors(dict(reversed(list(mapping.items()))), 100, 8)
    assert len(ids) == 8 and valid.all() and ids[0] == 0 and ids[-1] == 69
    assert len(set(ids.tolist())) == 8 and ids.tolist() == again.tolist() == sorted(ids.tolist())


def test_evaluation_widening_wins_over_truncation(monkeypatch):
    monkeypatch.setenv(pe.LEGAL_OVERFLOW_ENV_VAR, "1")
    monkeypatch.setenv(pe.LEGAL_TRUNCATE_ENV_VAR, "1")
    ids, _ = pe.legal_slot_tensors({g: g for g in range(6)}, 100, 4)
    assert len(ids) == 6
