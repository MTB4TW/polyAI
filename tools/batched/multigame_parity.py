"""Gate P1 (batched pipeline M1): MultiGameVectorEnv returns, column by column, exactly what AsyncVectorEnv returns.

One run drives a vector env with forced actions and records, for every vector step and every column i, a digest of
everything the trainer receives for that column: the observation bytes, the float64 reward, both flags, and the
column's slice of the batched infos (every key whose `_key` mask is set for i, recursively through final_info,
with the batched array's dtype). Forced actions are a pure function of (column, column step, legal ids), so two
backends that agree stay in lockstep and any divergence shows up at its first step. When both runs have the same
N, a per-step digest of the whole info structure (key order, masks, dtypes, shapes) is compared too.

It also derives the trainer's logged episode metrics from the same step results (ppo.py's
`_normalize_final_infos`, combat outcomes, shaped returns, combat_selfplay.LeagueStatsTracker) and compares them.

    # record each backend, then compare
    python tools/batched/multigame_parity.py run --backend async --num-envs 64 --out A.npz
    python tools/batched/multigame_parity.py run --backend multigame --num-envs 64 --games-per-worker 16 --out B.npz
    python tools/batched/multigame_parity.py compare A.npz B.npz

`--env toy` uses a small deterministic gym env (no engine) for the fast unit test. `--env polybots` builds
ppo.py's own env thunks (CompactLegalInfoWrapper and, with POLYVISION_SHM_PRIVILEGED_OBS=1, SharedInfoRowWrapper)
with the interface of `--init-from`. Under POLYVISION_COMBAT_LEAGUE=1 the polybots env's CombatLeague draws from an
unseeded generator (`np.random.default_rng()`), which no backend can reproduce; the harness therefore reseeds each
game's league generator from (seed, column) right after the env is built, identically for both backends.
Seeds must be >= 30000 (20000-29999 are reserved).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import gymnasium as gym  # noqa: E402

DIGEST_BYTES = 16


# -- a deterministic toy env (fast unit test; no engine) --------------------------------------------------------

class ToyEnv(gym.Env):
    """Variable-length episodes, a seeded own RNG, and infos with keys that come and go, mixed types, nested dicts
    and per-step variable-length tuples (like ppo.py's compact legal rows)."""

    metadata = {"render_modes": []}

    def __init__(self, n_actions: int = 7, obs_dim: int = 12):
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(n_actions)
        self._rng = np.random.default_rng()
        self._t = 0
        self._len = 1
        self._ep = 0

    def _obs(self):
        return self._rng.standard_normal(self.observation_space.shape).astype(np.float32)

    def _info(self):
        n = int(self._rng.integers(1, 6))
        info = {"turn_count": self._t, "legal_compact": (np.sort(self._rng.choice(self.action_space.n, n, False)),
                                                         self._rng.random((n, 3)).astype(np.float32), 8)}
        if self._t % 3 == 0:
            info["every_third"] = float(self._rng.random())
        if self._ep % 2:
            info["odd_episode"] = np.int32(self._ep)
        return info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        self._t = 0
        self._ep += 1
        self._len = int(self._rng.integers(2, 25))
        return self._obs(), {**self._info(), "reset": True}

    def step(self, action):
        assert self.action_space.contains(action), action
        self._t += 1
        reward = float(self._rng.standard_normal()) + 0.01 * int(action)
        terminated = self._t >= self._len and bool(self._rng.random() < 0.7)
        truncated = (not terminated) and self._t >= self._len + 3
        info = self._info()
        if terminated or truncated:
            info["episode_summary"] = {"len": self._t, "outcome": "win" if reward > 0 else "loss",
                                       "combat_outcome": 1 if reward > 0 else -1}
            info["combat_outcome"] = 1 if reward > 0 else -1
        return self._obs(), reward if self._t % 2 else np.float32(reward), terminated, truncated, info

    def tag(self):
        return ("toy", self._ep)


def make_toy(_col):
    return ToyEnv()


class ToyThunk:
    def __init__(self, col):
        self.col = col

    def __call__(self):
        return gym.wrappers.RecordEpisodeStatistics(ToyEnv())


# -- the polybots env, exactly as ppo.py builds it ---------------------------------------------------------------

class SeededLeagueThunk:
    """ppo.make_env's thunk, then (only when the env has a CombatLeague) reseed that league's generator."""

    def __init__(self, inner, col: int, seed: int):
        self.inner, self.col, self.seed = inner, int(col), int(seed)

    def __call__(self):
        env = self.inner()
        league = getattr(env.unwrapped, "league", None)
        if league is not None:
            league.rng = np.random.default_rng([self.seed, self.col])
        return env


def polybots_env_fns(num_envs: int, seed: int, init_from: str | None):
    from types import SimpleNamespace

    from py_rl.cleanrl.cleanrl import ppo

    if init_from:
        ppo._polybots_interface_from_init(SimpleNamespace(resume=None, init_from=init_from))
    return [SeededLeagueThunk(ppo.make_env(ppo.POLYBOTS_ENV_ID, i, False, "multigame_p1", 0.0, 0.0), i, seed)
            for i in range(num_envs)]


def env_fns_for(kind: str, num_envs: int, seed: int, init_from: str | None):
    if kind == "toy":
        return [ToyThunk(i) for i in range(num_envs)]
    return polybots_env_fns(num_envs, seed, init_from)


def build_vector_env(backend: str, env_fns, games_per_worker: int):
    if backend == "async":
        from py_rl.cleanrl.cleanrl.vector_env_factory import make_async_vector_env

        return make_async_vector_env(env_fns)
    from py_rl.cleanrl.cleanrl.multigame_vector_env import MultiGameVectorEnv

    return MultiGameVectorEnv(env_fns, games_per_worker)


# -- canonical bytes --------------------------------------------------------------------------------------------

def _feed(h, x):
    """Feed a canonical, type-tagged encoding of x into hash h (exact: floats by bit pattern, arrays by dtype,
    shape and bytes, dicts in sorted key order)."""
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            h.update(b"O" + repr(x.shape).encode())
            for v in x.reshape(-1):
                _feed(h, v)
        else:
            h.update(b"A" + x.dtype.str.encode() + repr(x.shape).encode())
            h.update(np.ascontiguousarray(x).tobytes())
    elif isinstance(x, np.generic):
        h.update(b"S" + x.dtype.str.encode() + x.tobytes())
    elif isinstance(x, bool):
        h.update(b"b1" if x else b"b0")
    elif isinstance(x, int):
        h.update(b"i" + str(x).encode())
    elif isinstance(x, float):
        h.update(b"f" + float(x).hex().encode())
    elif isinstance(x, str):
        h.update(b"s" + str(len(x)).encode() + b":" + x.encode())
    elif isinstance(x, bytes):
        h.update(b"y" + str(len(x)).encode() + b":" + x)
    elif x is None:
        h.update(b"N")
    elif isinstance(x, dict):
        h.update(b"D" + str(len(x)).encode())
        for k in sorted(x, key=lambda k: (type(k).__name__, str(k))):
            _feed(h, k)
            _feed(h, x[k])
    elif isinstance(x, (list, tuple)):
        h.update((b"L" if isinstance(x, list) else b"T") + str(len(x)).encode())
        for v in x:
            _feed(h, v)
    else:
        h.update(b"R" + type(x).__name__.encode() + repr(x).encode())


# Wall-clock values that differ between any two runs (RecordEpisodeStatistics' episode time): present-ness and
# dtype are still compared, the value is not.
WALL_CLOCK_KEYS = {("episode", "t")}


def column_info(infos: dict, i: int, parent: str = "") -> dict:
    """Column i's slice of gymnasium-batched infos: every key whose mask is set for i, with the batched dtype."""
    out = {}
    for k, v in infos.items():
        if isinstance(k, str) and k.startswith("_"):
            continue
        mask = infos.get("_" + k)
        if mask is not None and not bool(np.asarray(mask)[i]):
            continue
        if (parent, k) in WALL_CLOCK_KEYS:
            out[k] = ("wall_clock", v.dtype.str if isinstance(v, np.ndarray) else type(v).__name__)
            continue
        if isinstance(v, dict):
            out[k] = ("dict", column_info(v, i, str(k)))
        elif isinstance(v, np.ndarray):
            out[k] = (v.dtype.str, v[i])
        else:
            out[k] = ("raw", v)
    return out


def info_structure(infos) -> list:
    """Key order, masks, dtypes and shapes of the whole batched info (no values)."""
    out = []
    for k, v in infos.items():
        if isinstance(v, dict):
            out.append((k, "dict", info_structure(v)))
        elif isinstance(v, np.ndarray):
            out.append((k, v.dtype.str, v.shape, v.tobytes() if k.startswith("_") else b""))
        else:
            out.append((k, type(v).__name__))
    return out


def digest(*parts) -> bytes:
    h = hashlib.blake2b(digest_size=DIGEST_BYTES)
    for p in parts:
        _feed(h, p)
    return h.digest()


def legal_ids(infos: dict, i: int, n_actions: int) -> np.ndarray:
    if "legal_compact" in infos and (("_legal_compact" not in infos) or infos["_legal_compact"][i]):
        return np.asarray(infos["legal_compact"][i][0])
    if "legal_global_ids_padded" in infos:
        ids = np.asarray(infos["legal_global_ids_padded"][i])
        valid = np.asarray(infos["legal_action_valid_mask"][i], dtype=bool)
        return ids[valid]
    return np.arange(n_actions)


END_TURN_PROB = 0.1


def forced_action(col: int, col_step: int, ids: np.ndarray, seed: int, end_turn_prob: float = END_TURN_PROB) -> int:
    """A pure function of (seed, column, column step, legal ids). Global id 0 (END_TURN) is chosen with probability
    `end_turn_prob` when anything else is legal, so turns hold several decisions and games run longer than under a
    uniform policy (which mostly ends its turns at once and loses to the rush bot in a few turns)."""
    rng = np.random.default_rng([seed, col, col_step])
    ids = np.asarray(ids)
    others = ids[ids != 0]
    if len(others) and len(others) < len(ids):
        if rng.random() < end_turn_prob:
            return 0
        return int(others[int(rng.integers(len(others)))])
    return int(ids[int(rng.integers(len(ids)))])


# -- the logged metrics, as ppo.py derives them --------------------------------------------------------------

class Metrics:
    def __init__(self, num_envs: int):
        from pol_env.Tribes.py.combat_selfplay import LeagueStatsTracker

        self.n = num_envs
        self.league = LeagueStatsTracker()
        self.outcomes = {}
        self.returns = []
        self.finished = 0
        self.ep_return = np.zeros(num_envs, dtype=np.float64)

    def add(self, reward, term, trunc, infos):
        from py_rl.cleanrl.cleanrl.ppo import _normalize_final_infos

        infos = _normalize_final_infos(infos, self.n)
        self.ep_return += reward
        final = infos.get("final_info", [])
        for i in range(self.n):
            if not (term[i] or trunc[i]):
                continue
            self.finished += 1
            self.returns.append(float(self.ep_return[i]))
            self.ep_return[i] = 0.0
            row = final[i] if i < len(final) and isinstance(final[i], dict) else {}
            key = str(row.get("combat_outcome", "none"))
            self.outcomes[key] = self.outcomes.get(key, 0) + 1
            self.league.add(row)

    def as_dict(self):
        return {"finished": self.finished, "outcomes": self.outcomes,
                "return_sum_hex": float(np.sum(np.asarray(self.returns, dtype=np.float64))).hex(),
                "league": {k: float(v).hex() for k, v in sorted(self.league.scalars().items())},
                "league_table": json.loads(json.dumps(self.league.table(), default=str))}


# -- one recorded run ---------------------------------------------------------------------------------------------

def run(backend: str, env_kind: str, num_envs: int, games_per_worker: int, episodes: int, seed: int,
        max_steps: int, init_from: str | None = None, columns: int | None = None) -> dict:
    if seed < 30000 and env_kind != "toy":
        raise SystemExit("seeds below 30000 are not allowed here (20000-29999 are reserved)")
    env_fns = env_fns_for(env_kind, num_envs, seed, init_from)
    t0 = time.perf_counter()
    envs = build_vector_env(backend, env_fns, games_per_worker)
    build_s = time.perf_counter() - t0
    n_actions = int(envs.single_action_space.n)
    col_digests, struct_digests = [], []
    col_steps = np.zeros(num_envs, dtype=np.int64)
    finished = np.zeros(num_envs, dtype=np.int64)
    metrics = Metrics(num_envs)
    walls = []
    try:
        obs, infos = envs.reset(seed=seed)
        col_digests.append([digest(obs[i], column_info(infos, i)) for i in range(num_envs)])
        struct_digests.append(digest(info_structure(infos)))
        steps = 0
        while steps < max_steps and finished.min() < episodes:
            actions = np.asarray([forced_action(i, int(col_steps[i]), legal_ids(infos, i, n_actions), seed)
                                  for i in range(num_envs)], dtype=np.int64)
            t1 = time.perf_counter()
            obs, reward, term, trunc, infos = envs.step(actions)
            walls.append(time.perf_counter() - t1)
            col_digests.append([digest(obs[i], reward[i], term[i], trunc[i], column_info(infos, i))
                                for i in range(num_envs)])
            struct_digests.append(digest(info_structure(infos), reward.dtype.str, term.dtype.str, obs.dtype.str))
            metrics.add(reward, term, trunc, infos)
            done = np.logical_or(term, trunc)
            finished += done
            col_steps += 1
            steps += 1
    finally:
        envs.close()
    return {
        "backend": backend, "env": env_kind, "num_envs": num_envs, "games_per_worker": games_per_worker,
        "seed": seed, "episodes": episodes, "steps": steps, "build_s": build_s,
        "finished_per_column": finished, "col_digests": np.frombuffer(b"".join(b"".join(r) for r in col_digests),
                                                                       dtype=np.uint8).reshape(len(col_digests), num_envs, DIGEST_BYTES),
        "struct_digests": np.frombuffer(b"".join(struct_digests), dtype=np.uint8).reshape(-1, DIGEST_BYTES),
        "metrics": metrics.as_dict(), "step_wall_s": np.asarray(walls),
    }


def save(result: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in result.items() if not isinstance(v, np.ndarray)}
    np.savez_compressed(path, col_digests=result["col_digests"], struct_digests=result["struct_digests"],
                        finished_per_column=result["finished_per_column"], step_wall_s=result["step_wall_s"],
                        meta=np.frombuffer(json.dumps(meta, default=str).encode(), dtype=np.uint8))


def load(path: str) -> dict:
    z = np.load(path)
    out = json.loads(bytes(z["meta"]).decode())
    for k in ("col_digests", "struct_digests", "finished_per_column", "step_wall_s"):
        out[k] = z[k]
    return out


def compare(a: dict, b: dict, columns=None) -> dict:
    """Per-column comparison over the columns both runs have (or `columns`); returns a report dict."""
    da, db = a["col_digests"], b["col_digests"]
    n = min(da.shape[1], db.shape[1]) if columns is None else int(columns)
    steps = min(da.shape[0], db.shape[0])
    report = {"columns": n, "steps_a": int(da.shape[0]), "steps_b": int(db.shape[0]), "compared_steps": steps,
              "column_steps_compared": int(steps * n), "first_divergence": None, "struct_equal": None,
              "metrics_equal": None}
    neq = np.any(da[:steps, :n] != db[:steps, :n], axis=2)
    if neq.any():
        t, i = np.argwhere(neq)[0]
        report["first_divergence"] = {"step": int(t), "column": int(i), "diverging_columns": int(neq.any(0).sum())}
    if da.shape[1] == db.shape[1] and columns is None:
        report["steps_equal"] = da.shape[0] == db.shape[0]
        report["struct_equal"] = bool(np.array_equal(a["struct_digests"], b["struct_digests"]))
        report["metrics_equal"] = a["metrics"] == b["metrics"]
    report["episodes_finished_min"] = int(min(np.min(a["finished_per_column"][:n]), np.min(b["finished_per_column"][:n])))
    report["episodes_total"] = int(np.sum(a["finished_per_column"][:n]))
    report["pass"] = (report["first_divergence"] is None
                      and report.get("steps_equal", True) is not False
                      and report["struct_equal"] is not False and report["metrics_equal"] is not False)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--backend", choices=("async", "multigame"), required=True)
    r.add_argument("--env", choices=("toy", "polybots"), default="polybots")
    r.add_argument("--num-envs", type=int, default=64)
    r.add_argument("--games-per-worker", type=int, default=16)
    r.add_argument("--episodes", type=int, default=3)
    r.add_argument("--seed", type=int, default=30000)
    r.add_argument("--max-steps", type=int, default=20000)
    r.add_argument("--init-from", default=str(REPO / "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model"))
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--columns", type=int, default=None)
    ns = ap.parse_args(argv)
    if ns.cmd == "run":
        res = run(ns.backend, ns.env, ns.num_envs, ns.games_per_worker, ns.episodes, ns.seed, ns.max_steps,
                  ns.init_from if ns.env == "polybots" else None)
        save(res, ns.out)
        w = res["step_wall_s"]
        print(json.dumps({"backend": res["backend"], "num_envs": res["num_envs"], "M": res["games_per_worker"],
                          "steps": res["steps"], "build_s": round(res["build_s"], 1),
                          "episodes_min": int(res["finished_per_column"].min()),
                          "episodes_total": int(res["finished_per_column"].sum()),
                          "step_p50_ms": float(np.percentile(w, 50) * 1e3) if len(w) else None,
                          "metrics": {k: v for k, v in res["metrics"].items() if k != "league_table"}}))
        return 0
    rep = compare(load(ns.a), load(ns.b), ns.columns)
    print(json.dumps(rep, indent=1))
    print("[P1] PASS" if rep["pass"] else "[P1] FAIL")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
