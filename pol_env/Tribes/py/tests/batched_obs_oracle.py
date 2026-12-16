"""Shared helpers of test_batched_base_obs / test_batched_privileged (batched-pipeline plan, M5c).

- `kernels()`: the batched modules, imported with the combat-on-polybots switches set for the import only.
- `StubEncoder`: the legacy oracle without a JVM. It is a TribesGymWrapper made with `__new__` and given exactly
  the settings `_dict_to_array` reads (the coach-v1 values), so the wrapper's own `_dict_to_array` runs unchanged.
  `test_stub_equals_traces` checks it against the real env's recorded vectors, and the live fuzz
  (tools/batched/fuzz_base_obs.py) checks the kernels against the real wrapper.
- `golden()`: the committed golden traces' observation points as stacked tick arrays.
- `random_states()`: perturbed engine states for the random-state tests (values inside and outside every id table).
"""

from __future__ import annotations

import glob
import importlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
BATCHED_ENV = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
FIXTURE_DIR = Path(__file__).resolve().parent / "data/batched"
TRACE_GLOB = str(FIXTURE_DIR / "smoke" / "*.npz")


def kernels():
    with mock.patch.dict(os.environ, BATCHED_ENV):
        K = importlib.import_module("pol_env.Tribes.py.batched.kernels")
        B = importlib.import_module("pol_env.Tribes.py.batched.kernels.base_obs")
        PV = importlib.import_module("pol_env.Tribes.py.batched.kernels.privileged")
        spec = importlib.import_module("pol_env.Tribes.py.batched.spec")
    return K, B, PV, spec


class StubEncoder:
    """WrapperEncoder.array on a JVM-free TribesGymWrapper carrying the coach-v1 observation settings."""

    def __init__(self, max_turns: int = 20):
        from pol_env.Tribes.py.register_env import TribesGymWrapper
        from tools.arena_bot import OUR_TECH_ORDER

        w = TribesGymWrapper.__new__(TribesGymWrapper)
        w.__dict__.update(
            RULES_VERSION="polytopia_2_15", FOG_MEMORY=False, UNIT_STATUS=True, POLYBOTS_EXTRA=True,
            _is_combat_mode=True, _controlled_tribe_id=0, MAX_TURNS=int(max_turns),
            COMBAT_LEGACY_SCALAR_SCALES=(50.0, 1000.0, 6.0, 10.0, float(max_turns), 1.0), _turn_count=0,
            _obs_idx_to_tech_name={i: n for i, n in enumerate(OUR_TECH_ORDER)}, _researched_techs_t10=set())
        self.wrapper = w

    def array(self, obs, turns_ended):
        self.wrapper._turn_count = int(turns_ended)
        return np.asarray(self.wrapper._dict_to_array(obs), dtype=np.float32)


def trace_files():
    return sorted(glob.glob(TRACE_GLOB))


def golden():
    """[(trace, ta, other, o_state, o_turns)] for every committed trace."""
    from tools.batched import traces as T

    out = []
    for f in trace_files():
        tr = T.load_trace(f)
        d = tr.data
        ta = SimpleNamespace(tiles=d["s_tiles"], scalars=d["s_scalars"], players=d["s_players"], tech=d["s_tech"])
        other = SimpleNamespace(tiles=d["s_other_tiles"], scalars=d["s_other_scalars"],
                                players=d["s_other_players"], tech=d["s_other_tech"])
        out.append((tr, ta, other, d["o_state"].astype(np.int64), d["o_turns"].astype(np.int64)))
    return out


def names():
    from tools.batched import traces as T

    return T.load_trace(trace_files()[0]).names()


def stacked_states():
    """Every state of every committed trace, stacked: (ta, other, turns) with turns = the mover's turns_ended."""
    t, s, p, te, ot, os_, op, ote, turns = [], [], [], [], [], [], [], [], []
    for tr, ta, other, _o, _t in golden():
        d = tr.data
        keep = np.flatnonzero(d["s_other_present"] & (d["s_status"] == 0))
        if len(keep) == 0:
            keep = np.flatnonzero(d["s_other_present"])
        t.append(ta.tiles[keep]); s.append(ta.scalars[keep]); p.append(ta.players[keep]); te.append(ta.tech[keep])
        ot.append(other.tiles[keep]); os_.append(other.scalars[keep]); op.append(other.players[keep])
        ote.append(other.tech[keep])
        viewer = ta.scalars[keep, 0].astype(np.int64)
        turns.append(d["s_turns_ended"][keep, viewer].astype(np.int64))
    cat = np.concatenate
    return (SimpleNamespace(tiles=cat(t), scalars=cat(s), players=cat(p), tech=cat(te)),
            SimpleNamespace(tiles=cat(ot), scalars=cat(os_), players=cat(op), tech=cat(ote)), cat(turns))


_IMP = np.array([0, 0, 0, 1, 1, 1, 2, 3, 5, 6, 8, 11, 12, 13, 17, 18, 19, 20, 21, 22, 23, 50, 99, -1])


def perturb(tiles: np.ndarray, rng, city_rate: float = 0.08, far_ruling: bool = False, own_cities: int = 0,
            me: int = 1) -> np.ndarray:
    """A randomly perturbed copy of engine tiles [29,121]: ids inside and outside every id table, cities by the
    ruling-city rule, units of every kind (unknown ones too), homes on and off the board."""
    t = np.array(tiles, dtype=np.int16, copy=True)
    n = t.shape[1]
    P = {k: i for i, k in enumerate(("explored", "terrain", "climate", "resource", "improvement",
                                     "improvement_level", "owner", "capital_of", "ruling_city", "road"))}
    t[0] = np.where(rng.random(n) < 0.15, 1 - (t[0] == 1), t[0])
    t[0] = np.where(rng.random(n) < 0.03, rng.integers(-1, 3, n), t[0])
    t[P["terrain"]] = np.where(rng.random(n) < 0.3, rng.integers(0, 11, n), t[P["terrain"]])
    t[P["resource"]] = np.where(rng.random(n) < 0.3, rng.integers(-1, 11, n), t[P["resource"]])
    imp = np.where(rng.random(n) < 0.3, rng.choice(_IMP, n), t[P["improvement"]])
    imp = np.where(rng.random(n) < city_rate, 1, imp)
    t[P["improvement"]] = imp
    t[P["improvement_level"]] = np.where(rng.random(n) < 0.3, rng.integers(-1, 8, n), t[P["improvement_level"]])
    t[P["owner"]] = np.where(rng.random(n) < 0.3, rng.integers(-1, 4, n), t[P["owner"]])
    t[P["capital_of"]] = np.where(rng.random(n) < 0.2, rng.integers(-1, 4, n), t[P["capital_of"]])
    own_tile = np.arange(n)
    rul = t[P["ruling_city"]].astype(np.int64)
    r = rng.random(n)
    rul = np.where(r < 0.15, own_tile, np.where(r < 0.25, rng.integers(-1, n, n), rul))
    if far_ruling:
        rul = np.where(rng.random(n) < 0.02, rng.integers(n, n + 20, n), rul)
    t[P["ruling_city"]] = rul
    t[P["road"]] = np.where(rng.random(n) < 0.2, rng.integers(0, 3, n), t[P["road"]])
    # units: unit_kind 13, owner 14, health 15, veteran 16, moved 19, attacked 20, kills 21, home 22, population 23
    has = rng.random(n) < 0.25
    t[13] = np.where(has, rng.choice(np.r_[np.arange(1, 63), [0, 0, 200, 255, 300]], n), np.where(
        rng.random(n) < 0.3, 0, t[13]))
    t[14] = np.where(rng.random(n) < 0.5, rng.integers(0, 4, n), t[14])
    t[15] = np.where(rng.random(n) < 0.5, rng.integers(-2, 45, n), t[15])
    t[16] = np.where(rng.random(n) < 0.3, rng.integers(0, 3, n), t[16])
    t[19] = np.where(rng.random(n) < 0.5, rng.integers(0, 3, n), t[19])
    t[20] = np.where(rng.random(n) < 0.5, rng.integers(0, 3, n), t[20])
    t[21] = np.where(rng.random(n) < 0.3, rng.integers(-2, 7, n), t[21])
    t[22] = np.where(rng.random(n) < 0.4, rng.choice(np.r_[np.arange(-1, n), [n, n + 5, 300]], n), t[22])
    t[23] = np.where(rng.random(n) < 0.4, rng.integers(-2, 9, n), t[23])
    if own_cities:  # `own_cities` explored tiles become cities of seat `me` (ruling their own tile)
        c = rng.choice(n, int(own_cities), replace=False)
        t[0, c], t[P["improvement"], c], t[P["owner"], c], t[P["ruling_city"], c] = 1, 1, me, c
    return t


def perturb_meta(scalars, players, tech, rng, keep_viewer: bool = True):
    s = np.array(scalars, dtype=np.int32, copy=True)
    p = np.array(players, dtype=np.int64, copy=True)
    te = np.array(tech, dtype=np.int16, copy=True)
    if not keep_viewer and rng.random() < 0.5:
        s[0] = 3 - s[0] if s[0] in (1, 2) else 1
    s[2] = rng.integers(0, 120)
    me = int(s[0])
    rows = rng.permutation(4)
    p[:] = -1
    p[rows[0]] = (me, rng.integers(1, 16), rng.integers(-1, 3), rng.integers(0, 4000))
    if rng.random() < 0.8:
        p[rows[1]] = (3 - me if me in (1, 2) else 2, rng.integers(1, 16), rng.integers(-1, 3), rng.integers(0, 4000))
    if rng.random() < 0.2:
        p[rows[2]] = (rng.integers(3, 6), rng.integers(1, 16), rng.integers(0, 2), rng.integers(0, 4000))
    k = rng.integers(0, 30)
    te[:] = -1
    te[:k] = rng.choice(np.r_[np.arange(0, 50), [60, 120, 400]], k, replace=False)
    return s, p, te
