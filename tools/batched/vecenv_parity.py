"""L3 (batched-pipeline plan M2): BatchedPolybotsVecEnv vs AsyncVectorEnv of legacy envs, step by step.

Both vector envs get the same seeds and, every step, the same actions (a seeded random legal choice per column,
read from the legacy env's infos). Per step everything must be equal: obs (bitwise), reward (float64),
terminated, truncated, and the whole batched info dict (every key and mask, the compact legal rows, final_obs,
final_info with end-of-game infos, the privileged obs or its shared-memory rows), except the wall-clock
`episode.t`.

The legacy side is ppo.make_env's thunk (gym.make + RecordEpisodeStatistics + CompactLegalInfoWrapper +
SharedInfoRowWrapper) in spawned AsyncVectorEnv workers (one JVM each). The league, when on, is the legacy
per-env CombatLeague; its rng (unseeded in the legacy env) is seeded identically on both sides
(`LegacyRng.league_rng`).

    PATH=<jdk11>/bin:$PATH POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots \\
        .venv/bin/python tools/batched/vecenv_parity.py --num-envs 8 --steps 200 --config league
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CONFIGS = {
    # the coach mix: league (rush, champion, allfeat 1M snapshot), both seats, privileged obs; compact legal rows
    "league": {"POLYVISION_COMBAT_LEAGUE": "1", "POLYVISION_POLYBOTS_MAX_DECISIONS": "60"},  # horizon 20: snapshots load
    # no league: champion:sample as the fixed opponent, swap 0.5; privileged obs through shared memory
    "champion_shm": {"POLYVISION_COMBAT_LEAGUE": "0", "POLYVISION_POLYBOTS_OPPONENT": "champion_polybots:sample",
                     "POLYVISION_SHM_PRIVILEGED_OBS": "1", "POLYVISION_MAX_TURNS": "5"},
    # rush, padded legal tensors (compact off)
    "rush_padded": {"POLYVISION_COMBAT_LEAGUE": "0", "POLYVISION_POLYBOTS_OPPONENT": "rush",
                    "POLYVISION_COMPACT_LEGAL_INFO": "0", "POLYVISION_MAX_TURNS": "4"},
    # the wrapper's village rules and the unit-2 backtrack rule ON (coach v1 has them off): exercises the queued
    # village captures (deferred captures at END_TURN) and the catalog's per-slot refusals (kernel wiring)
    "rush_villages": {"POLYVISION_COMBAT_LEAGUE": "0", "POLYVISION_POLYBOTS_OPPONENT": "rush",
                      "POLYVISION_MAX_TURNS": "8", "POLYVISION_COMBAT_RULES_OFF": "city_wall_mask"},
    # monuments on (POLYVISION_POLYBOTS_MONUMENTS=1, CHANGELOG 155), full 20-turn games so monument Build moves
    # (first offered around turn 11-14) are reached: the vec catalog / base_obs / pbx tables follow the flag
    "random_monuments": {"POLYVISION_COMBAT_LEAGUE": "0", "POLYVISION_POLYBOTS_OPPONENT": "random",
                         "POLYVISION_MAX_TURNS": "20", "POLYVISION_POLYBOTS_MONUMENTS": "1"},
    # monuments and DIPLOMACY research on (CHANGELOG 155, 157): the A/B's "full comprehension" settings
    "random_full": {"POLYVISION_COMBAT_LEAGUE": "0", "POLYVISION_POLYBOTS_OPPONENT": "random",
                    "POLYVISION_MAX_TURNS": "20", "POLYVISION_POLYBOTS_MONUMENTS": "1",
                    "POLYVISION_POLYBOTS_DIPLOMACY_TECH": "1"},
    # random_monuments + every winter reward weight of cluster/winter/long_b.sh (CHANGELOG 158, winter_rewards.py) on
    # top of the coach-v1 weights, and the terminal potential off (0): the reward and its components must match
    "winter_long_b": {"POLYVISION_COMBAT_LEAGUE": "0", "POLYVISION_POLYBOTS_OPPONENT": "random",
                      "POLYVISION_MAX_TURNS": "20", "POLYVISION_POLYBOTS_MONUMENTS": "1",
                      "POLYVISION_COMBAT_REWARD_TERMINAL_POTENTIAL": "0",
                      **{f"POLYVISION_COMBAT_REWARD_{k}": v for k, v in (
                          ("LEVEL_UP", "1.0"), ("STAR_HOARD", "0.05"), ("STAR_HOARD_THRESHOLD", "8"),
                          ("GIANT", "5"), ("MONUMENT", "2.0"), ("MONUMENT_CITY_LEVEL", "0.5"),
                          ("EXPLORER_WASTE", "1.0"), ("UNIT_DIVERSITY", "0.5"), ("UNIT_TYPES", "0.2"),
                          ("GIANT_USE", "0.05"), ("GIANT_KILL", "0.5"), ("STAR_SPEND", "0.015"),
                          ("FRONTLINE_ROAD", "0.1"), ("UNIT_EXPOSED", "1.5"), ("EXPOSED_LOSS", "1.0"))}},
    # combat tribe inputs (POLYVISION_TRIBE_INPUTS=1, CHANGELOG 182): learner and opponent tribes varied (special
    # tribes included), both seats, privileged obs; the vec tribe block (kernels/tribe.py) must match bitwise
    "rush_tribes": {"POLYVISION_COMBAT_LEAGUE": "0", "POLYVISION_POLYBOTS_OPPONENT": "rush",
                    "POLYVISION_MAX_TURNS": "8", "POLYVISION_TRIBE_INPUTS": "1",
                    "POLYVISION_POLYBOTS_LEARNER_TRIBES": "10,4,3",
                    "POLYVISION_POLYBOTS_OPPONENT_TRIBES": "7,13,16,17,5"},
    # the league with tribe inputs: the allfeat 1M snapshot (no tribe inputs) plays through the strip adapter
    "league_tribes": {"POLYVISION_COMBAT_LEAGUE": "1", "POLYVISION_POLYBOTS_MAX_DECISIONS": "60",
                      "POLYVISION_TRIBE_INPUTS": "1", "POLYVISION_POLYBOTS_LEARNER_TRIBES": "10,4",
                      "POLYVISION_POLYBOTS_OPPONENT_TRIBES": "7,13,10"},
}


def setup(config: str) -> None:
    from tools.batched import slot_replay as S
    from tools.batched.record_traces import ALLFEAT_1M

    S.setup_coach_process()
    os.environ["POLYVISION_COMBAT_LEAGUE_GLOB"] = str(ALLFEAT_1M)
    os.environ["POLYVISION_COMBAT_LEAGUE_REFRESH_EVERY"] = "20"
    os.environ.update(CONFIGS[config])
    if not os.environ.get("KEVINZ_CHAMPION_WEIGHTS"):
        if "champion" in config:
            raise SystemExit("config needs KEVINZ_CHAMPION_WEIGHTS")


class _LegacyThunk:
    """ppo.make_env's thunk, plus a seeded league rng (picklable for spawned workers)."""

    def __init__(self, i: int, league_seed: Optional[int]):
        self.i, self.league_seed = int(i), league_seed

    def __call__(self):
        from py_rl.cleanrl.cleanrl import ppo
        env = ppo.make_env(ppo.POLYBOTS_ENV_ID, self.i, False, "l3", 0.0, 0.01)()
        if self.league_seed is not None:
            league = env.unwrapped.league
            if league is not None:
                from pol_env.Tribes.py.batched.rng import LegacyRng
                league.rng = LegacyRng(self.league_seed, self.i + 1).league_rng(self.i)
        return env


def make_legacy(n: int, league_seed: Optional[int]):
    from py_rl.cleanrl.cleanrl.vector_env_factory import make_async_vector_env
    return make_async_vector_env([_LegacyThunk(i, league_seed) for i in range(n)])


def make_batched(n: int, league_seed: Optional[int], **kw):
    from pol_env.Tribes.py.batched.rng import LegacyRng
    from pol_env.Tribes.py.batched.vector_env import BatchedPolybotsVecEnv

    rngs = None
    if league_seed is not None:
        rngs = [LegacyRng(league_seed, i + 1).league_rng(i) for i in range(n)]
    return BatchedPolybotsVecEnv(n, league_rngs=rngs, **kw)


SHM_KEY = "privileged_obs_shm"


def _resolve_shm(info: dict) -> dict:
    """Replace the shared-memory row references (segment names differ between processes) by the rows."""
    if not isinstance(info, dict) or SHM_KEY not in info:
        return info
    from py_rl.cleanrl.cleanrl.shared_rows import read_shared_rows

    out = dict(info)
    refs = info[SHM_KEY]
    mask = info.get("_" + SHM_KEY, np.ones(len(refs), bool))
    out[SHM_KEY] = [read_shared_rows([r])[0] if (m and r is not None) else None for r, m in zip(refs, mask)]
    if isinstance(out.get("final_info"), dict):
        # The end-of-game privileged rows: resolved and compared like the step-level ones.
        out["final_info"] = _resolve_shm(out["final_info"])
    return out


def global_rng_state():
    """The trainer-process global streams an in-process batched env must not touch (python, numpy, torch)."""
    import random
    import torch
    return random.getstate(), np.random.get_state()[1].copy(), np.random.get_state()[2], \
        torch.random.get_rng_state().clone()


def rng_changed(a, b) -> Optional[str]:
    import torch
    names = ("python random", "numpy global", "numpy global pos", "torch global")
    for name, x, y in zip(names, a, b):
        same = torch.equal(x, y) if isinstance(x, torch.Tensor) else (
            np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y)
        if not same:
            return name
    return None


def diff(a: Any, b: Any, path: str = "") -> Optional[str]:
    """The first difference between two values (None if equal; floats bitwise; episode.t skipped)."""
    if path.endswith("episode.t") or path.endswith("episode/t"):
        return None
    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)):
            return f"{path}: dict vs {type(b).__name__}"
        if set(a) != set(b):
            return f"{path}: keys differ: only legacy {sorted(set(a) - set(b))}, only batched {sorted(set(b) - set(a))}"
        for k in a:
            d = diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            return f"{path}: {type(a).__name__}[{len(a) if hasattr(a, '__len__') else '?'}] vs " \
                   f"{type(b).__name__}[{len(b) if hasattr(b, '__len__') else '?'}]"
        for k, (x, y) in enumerate(zip(a, b)):
            d = diff(x, y, f"{path}[{k}]")
            if d:
                return d
        return None
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
            return f"{path}: ndarray vs {type(b).__name__}"
        if a.dtype != b.dtype or a.shape != b.shape:
            return f"{path}: {a.dtype}{a.shape} vs {b.dtype}{b.shape}"
        if a.dtype == object:
            for k in range(a.size):
                d = diff(a.flat[k], b.flat[k], f"{path}[{k}]")
                if d:
                    return d
            return None
        if a.tobytes() != b.tobytes():
            n = int(np.count_nonzero(a != b)) if a.dtype.kind != "V" else -1
            return f"{path}: values differ ({n} elements)"
        return None
    if type(a) is not type(b):
        return f"{path}: {type(a).__name__} {a!r} vs {type(b).__name__} {b!r}"
    if isinstance(a, float):
        return None if np.float64(a).tobytes() == np.float64(b).tobytes() else f"{path}: {a!r} vs {b!r}"
    return None if a == b else f"{path}: {a!r} vs {b!r}"


class PolicyProbe:
    """L6 (design_parity.md): a checkpoint's policy evaluated the way ppo.py's rollout evaluates it, on one side's
    batched (obs, infos): ppo._extract_vector_legal_tensors with --trim-legal-padding (multiple 32), the legal
    features at that width, one forward over every slot in column order. Returns (logits, value); the selected slot
    is fixed at 0 so nothing draws from any RNG."""

    def __init__(self, path, env, trim: int = 32):
        import torch
        from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.obs_normalization import observation_normalization_from_metadata

        meta = read_checkpoint_metadata(str(path))
        self.path, self.trim = str(path), int(trim)
        self.max_legal = int(meta["max_legal_actions"])
        self.feat_dim = int(meta["legal_action_feature_dim"])
        self.features = meta["actor_mode"] == "legal_features"
        with torch.random.fork_rng(devices=[]):
            self.agent = make_agent(env, network_arch=meta.get("network_arch", "mlp"), actor_mode=meta["actor_mode"],
                                    max_legal_actions=self.max_legal, legal_action_feature_dim=self.feat_dim,
                                    observation_normalization=observation_normalization_from_metadata(meta))
        self.agent.load_state_dict(torch.load(self.path, map_location="cpu", weights_only=True))
        self.agent.eval()
        self.action_n = int(env.single_action_space.n)

    def __call__(self, obs, infos, n: int):
        import torch
        from py_rl.cleanrl.cleanrl.ppo import _extract_vector_legal_feature_tensors, _extract_vector_legal_tensors

        infos = _resolve_shm(infos)
        ids, valid = _extract_vector_legal_tensors(infos, n, self.max_legal, self.action_n, "cpu", trim=self.trim)
        feats = None
        if self.features:
            feats = _extract_vector_legal_feature_tensors(infos, n, self.max_legal, self.feat_dim, "cpu",
                                                          width=int(ids.shape[1]))
        with torch.no_grad():
            out = self.agent.get_action_and_value(torch.as_tensor(np.asarray(obs), dtype=torch.float32),
                                                  legal_global_ids=ids, legal_action_valid_mask=valid,
                                                  legal_action_features=feats,
                                                  selected_slot=torch.zeros(n, dtype=torch.long),
                                                  return_distribution=True)
        return out[5].logits.numpy(), out[4].numpy()


def _probe(probes, lo, li, bo, bi, n, where: str, out: dict) -> Optional[str]:
    for pr in probes:
        (la, va), (lb, vb) = pr(lo, li, n), pr(bo, bi, n)
        d = diff(la, lb, f"{where}.L6[{os.path.basename(pr.path)}].logits") or \
            diff(va, vb, f"{where}.L6[{os.path.basename(pr.path)}].value")
        if d:
            return d
        out["policy_states"] += n
    return None


def legal_ids(infos: dict, n: int) -> list:
    if "legal_compact" in infos:
        rows = infos["legal_compact"]
        return [np.asarray(rows[i][0]) for i in range(n)]
    return [np.asarray(infos["legal_global_ids_padded"][i])[np.asarray(infos["legal_action_valid_mask"][i])]
            for i in range(n)]


def choose_actions(infos: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    ids = legal_ids(infos, n)
    return np.array([int(x[int(rng.integers(0, len(x)))]) for x in ids], dtype=np.int64)


def _new_action_masks() -> dict:
    """Per global id, for each opt-in action flag that is on: monument BUILDs (POLYVISION_POLYBOTS_MONUMENTS=1,
    "monument_builds") and RESEARCH_TECH DIPLOMACY (POLYVISION_POLYBOTS_DIPLOMACY_TECH=1, "diplomacy_research")."""
    from tools import arena_bot as ab

    if not (ab.monuments_enabled() or ab.diplomacy_tech_enabled()):
        return {}
    from types import SimpleNamespace

    from pol_env.Tribes.py.batched.kernels.catalog import CatalogSpec
    from pol_env.Tribes.py.polybots_env import diplomacy_research_mask, monument_build_mask

    w = SimpleNamespace(_catalog=CatalogSpec.from_env().catalog())
    out = {}
    if ab.monuments_enabled():
        out["monument_builds"] = monument_build_mask(w)
    if ab.diplomacy_tech_enabled():
        out["diplomacy_research"] = diplomacy_research_mask(w)
    return out


def run(config: str, n: int = 8, steps: int = 200, seed: int = 30400, league_seed: int = 30401,
        verbose: bool = True, shards: int = 1, policies: Sequence = (), sharded_kw: Optional[dict] = None) -> dict:
    """shards > 1: the batched side is shards.ShardedVecEnv (S shard processes, obs through shared memory);
    sharded_kw: extra ShardedVecEnv arguments (modes, snapshot_pool; tools/batched/opponents_parity.py).
    policies: checkpoint paths for L6 (PolicyProbe): at every reset and step, each policy's logits and values on
    the legacy side's batched inputs must equal those on the batched side's, bitwise."""
    setup(config)
    t0 = time.perf_counter()
    legacy = make_legacy(n, league_seed)
    t_leg = time.perf_counter() - t0
    t0 = time.perf_counter()
    if shards > 1:
        from pol_env.Tribes.py.batched.shards import ShardedVecEnv
        batched = ShardedVecEnv(n, shards=shards, league_seed=league_seed, **dict(sharded_kw or {}))
    else:
        batched = make_batched(n, league_seed)
    t_bat = time.perf_counter() - t0
    out = {"config": config, "num_envs": n, "shards": shards, "steps": 0, "episodes": 0, "mismatch": None, "kinds": {},
           "seats": {}, "startup_s": {"legacy": round(t_leg, 1), "batched": round(t_bat, 1)},
           "step_s": {"legacy": 0.0, "batched": 0.0}, "policy_states": 0}
    probes = [PolicyProbe(p, batched) for p in policies]
    out["rng_leak"] = None
    masks = _new_action_masks()
    for name in masks:
        out[name] = {"offered": 0, "chosen": 0}
    try:
        lo, li = legacy.reset(seed=seed)
        g0 = global_rng_state()
        bo, bi = batched.reset(seed=seed)
        if shards <= 1 and out["rng_leak"] is None and rng_changed(g0, global_rng_state()):
            out["rng_leak"] = f"reset: {rng_changed(g0, global_rng_state())}"
        d = diff(lo, bo, "reset.obs") or diff(_resolve_shm(li), _resolve_shm(bi), "reset.info") or \
            _probe(probes, lo, li, bo, bi, n, "reset", out)
        if d:
            out["mismatch"] = d
            return out
        rng = np.random.default_rng([seed, 3])
        for t in range(steps):
            acts = choose_actions(li, n, rng)
            for name, mask in masks.items():
                out[name]["offered"] += int(sum(mask[x].sum() for x in legal_ids(li, n)))
                out[name]["chosen"] += int(mask[acts].sum())
            t1 = time.perf_counter()
            lr = legacy.step(acts)
            t2 = time.perf_counter()
            g0 = global_rng_state()
            br = batched.step(acts)
            t3 = time.perf_counter()
            if shards <= 1 and out["rng_leak"] is None and rng_changed(g0, global_rng_state()):
                out["rng_leak"] = f"step{t}: {rng_changed(g0, global_rng_state())}"
            out["step_s"]["legacy"] += t2 - t1
            out["step_s"]["batched"] += t3 - t2
            for k, name in enumerate(("obs", "reward", "terminated", "truncated")):
                d = diff(lr[k], br[k], f"step{t}.{name}")
                if d:
                    out["mismatch"] = d
                    return out
            d = diff(_resolve_shm(lr[4]), _resolve_shm(br[4]), f"step{t}.info") or \
                _probe(probes, lr[0], lr[4], br[0], br[4], n, f"step{t}", out)
            if d:
                out["mismatch"] = d
                return out
            li = lr[4]
            out["steps"] += 1
            done = lr[2] | lr[3]
            out["episodes"] += int(done.sum())
            if "final_info" in li:
                fi = li["final_info"]
                for i in np.flatnonzero(done):
                    kind = "?"
                    if "combat_league_opponent" in fi and fi["_combat_league_opponent"][i]:
                        lab = str(fi["combat_league_opponent"][i])
                        kind = "champion" if "champion" in lab else ("snapshot" if lab != "simple" else "rush")
                    elif "polybots_opponent" in fi and fi["_polybots_opponent"][i]:
                        kind = str(fi["polybots_opponent"][i])
                    else:
                        kind = os.environ.get("POLYVISION_POLYBOTS_OPPONENT", "rush")
                    out["kinds"][kind] = out["kinds"].get(kind, 0) + 1
                    seat = int(fi["polybots_learner_seat"][i]) if "polybots_learner_seat" in fi else 0
                    out["seats"][seat] = out["seats"].get(seat, 0) + 1
        return out
    finally:
        try:
            stats = [batched.machine.stats] if shards <= 1 else batched.stats()
        except Exception:
            stats = []
        legacy.close()
        batched.close()
        out["step_s"] = {k: round(v, 2) for k, v in out["step_s"].items()}
        out["batched_stats"] = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in st.items()}
                                for st in stats]
        if verbose:
            print(out, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=30400)
    p.add_argument("--shards", type=int, default=1, help="batched side in S shard processes (shards.py)")
    p.add_argument("--kernels", default=None, help="batched side's kernel flag (POLYVISION_BATCHED_KERNELS), e.g. "
                   "all=vec: every available vec kernel (batched/wiring.py)")
    a = p.parse_args(argv)
    if a.kernels is not None:
        os.environ["POLYVISION_BATCHED_KERNELS"] = a.kernels
    saved = dict(os.environ)
    bad = 0
    for c in a.config:
        r = run(c, a.num_envs, a.steps, a.seed, shards=a.shards)
        bad += r["mismatch"] is not None
        os.environ.clear()
        os.environ.update(saved)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
