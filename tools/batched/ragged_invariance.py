"""Gate T3 (batched-pipeline plan, M3): the ragged scheduler gives the same per-slot learner rows as lockstep.

Two shards with the same settings and seeds: one driven by `scheduler.lockstep_rows` (every step all N slots act in
one forward, the opponent turns run in the lockstep inner loop), one by `RaggedScheduler.collect` (one engine
decision per slot per tick, learner forwards over whichever slots are to move, a drain at every rollout end).
Both sample with `GumbelSampler(CounterRng(run_seed))` keyed by (slot, episode, decision), and the policy runs one
forward per row (`per_row=True`) so its logits do not depend on the batch composition. Per slot, the ragged rows
must equal the first rows of the lockstep run field by field: observation and privileged observation bytes, CSR
legal ids and features, selected slot, action, logprob, value, reward (float32), done, done_next, episode, decision,
turn count. Also checked: compute_gae_ragged on the ragged rollouts equals compute_gae on the lockstep [T, N]
buffers for every row whose episode ended inside both runs (same rows, same values, so the same advantages).

    python tools/batched/ragged_invariance.py --config rush --slots 6 --rows 120 --rollouts 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CONFIGS = {
    "rush": {"POLYVISION_COMBAT_LEAGUE": "0", "POLYVISION_POLYBOTS_OPPONENT": "rush", "POLYVISION_MAX_TURNS": "4"},
    "champion": {"POLYVISION_COMBAT_LEAGUE": "0", "POLYVISION_POLYBOTS_OPPONENT": "champion_polybots:sample",
                 "POLYVISION_MAX_TURNS": "4"},
    # the coach mix (rush, champion, allfeat 1M snapshot, both seats) with seeded per-slot league rngs
    "league": {"POLYVISION_COMBAT_LEAGUE": "1", "POLYVISION_POLYBOTS_MAX_DECISIONS": "60"},  # horizon 20: snapshots load
}

FIELDS = ("selected_slot", "action", "logprob", "value", "reward", "done", "done_next", "episode", "decision",
          "turn_count")


def setup(config: str) -> None:
    from tools.batched import slot_replay as S
    from tools.batched.record_traces import ALLFEAT_1M

    S.setup_coach_process()
    os.environ["POLYVISION_COMBAT_LEAGUE_GLOB"] = str(ALLFEAT_1M)
    os.environ["POLYVISION_COMBAT_LEAGUE_REFRESH_EVERY"] = "20"
    os.environ.update(CONFIGS[config])
    if config != "rush" and not os.environ.get("KEVINZ_CHAMPION_WEIGHTS"):
        raise SystemExit(f"config {config} needs KEVINZ_CHAMPION_WEIGHTS")


def load_agent(path, obs_space, act_space):
    import torch
    from types import SimpleNamespace

    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.obs_normalization import observation_normalization_from_metadata

    meta = read_checkpoint_metadata(str(path))
    env = SimpleNamespace(single_observation_space=obs_space, single_action_space=act_space)
    with torch.random.fork_rng(devices=[]):
        agent = make_agent(env, network_arch=meta.get("network_arch", "mlp"), actor_mode=meta["actor_mode"],
                           max_legal_actions=int(meta["max_legal_actions"]),
                           legal_action_feature_dim=int(meta["legal_action_feature_dim"]),
                           observation_normalization=observation_normalization_from_metadata(meta))
    agent.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True))
    agent.eval()
    return agent, meta


def build(config: str, n: int, league_seed: int, kernels=None, opp: dict | None = None):
    """opp: the ppo_batched opponent options {"champion_batch", "snapshot_batch", "snapshot_pool"} (default: the
    exact modes, no pool)."""
    from pol_env.Tribes.py.batched import slot_machine as SM
    from pol_env.Tribes.py.batched.rng import LegacyRng
    from pol_env.Tribes.py.batched.vector_env import isolated_global_rngs

    leagues = None
    if config == "league":
        lr = LegacyRng(league_seed, n)
        leagues = [("auto", lr.league_rng(i)) for i in range(n)]
    opp = dict(opp or {})
    modes = {"champion": opp.get("champion_batch", "exact"), "snapshot": opp.get("snapshot_batch", "batch1")}
    deciders = None
    if modes["champion"] != "exact" or modes["snapshot"] != "batch1":
        from pol_env.Tribes.py.batched.opponents import deciders as make_deciders
        deciders = make_deciders(modes)
    with isolated_global_rngs():
        machine, _ = SM.build_shard(n, leagues=leagues, privileged_obs=True, kernels=kernels, modes=modes,
                                    deciders=deciders, snapshot_pool=bool(opp.get("snapshot_pool")))
    return machine


def _opponent_paths(reset: bool = False) -> dict:
    """In-process counters of the batched opponent paths (both sides of an in-process run add up here; shard
    processes of a sharded ragged side are not included). reset: zero them first."""
    import sys as _sys
    out = {}
    for mod, attr in (("champion_slots", "STATS"), ("snapshot_pool", "STACKED_STATS"), ("snapshot_exact", "STATS"),
                      ("champion_fast", "STATS")):
        m = _sys.modules.get("pol_env.Tribes.py.batched.opponents." + mod)
        d = getattr(m, attr, None) if m is not None else None
        if isinstance(d, dict):
            if reset:
                for k, v in d.items():
                    if isinstance(v, int) and not isinstance(v, bool):
                        d[k] = 0
            out[mod] = {k: v for k, v in d.items() if isinstance(v, (int, float, bool))}
    return out


def per_slot(store):
    """{slot: row indices in time order}"""
    slot = store.col("slot")
    return {int(s): np.flatnonzero(slot == s) for s in np.unique(slot)}


def compare_rows(a, ia, b, ib, where):
    """Field-by-field equality of store a row ia and store b row ib; returns a message or None."""
    for f in FIELDS:
        va, vb = a.col(f)[ia], b.col(f)[ib]
        if np.asarray(va).dtype != np.asarray(vb).dtype or np.asarray(va).tobytes() != np.asarray(vb).tobytes():
            return f"{where}: {f} {va!r} != {vb!r}"
    if not np.array_equal(a.obs[ia].view(np.uint32), b.obs[ib].view(np.uint32)):
        return f"{where}: obs differs"
    if a.priv and not np.array_equal(a.priv_obs[ia].view(np.uint32), b.priv_obs[ib].view(np.uint32)):
        return f"{where}: priv_obs differs"
    sa, ea = a.legal_offsets[ia], a.legal_offsets[ia + 1]
    sb, eb = b.legal_offsets[ib], b.legal_offsets[ib + 1]
    if not np.array_equal(a.legal_gid[sa:ea], b.legal_gid[sb:eb]):
        return f"{where}: legal ids differ"
    if a.feat_dim is not None and not np.array_equal(a.legal_feats[sa:ea].view(np.uint32),
                                                     b.legal_feats[sb:eb].view(np.uint32)):
        return f"{where}: legal features differ"
    return None


def run(config: str = "rush", n: int = 6, rows: int = 120, rollouts: int = 3, seed: int = 30500,
        run_seed: int = 30501, league_seed: int = 30502, per_row: bool = True, verbose: bool = True,
        policy_path=None, kernels=None, shards: int = 1, lock_kernels=None, observe_min: float = 0.0,
        opp: dict | None = None, lock_opp: dict | None = None, pipeline: int = 1, pipeline_min_lanes: int = 1) -> dict:
    """kernels: the ragged side's --kernels flag (default: POLYVISION_BATCHED_KERNELS, else all=legacy);
    lock_kernels: the lockstep side's (default: the same). shards > 1: the ragged side runs
    ShardedRaggedScheduler over that many shard processes. opp / lock_opp: the ragged / lockstep side's opponent
    options (champion_batch, snapshot_batch, snapshot_pool; default exact modes, no pool; lock_opp defaults to
    opp). pipeline K > 1: the ragged side runs PipelinedShardedRaggedScheduler (K lanes per shard process, also with
    shards=1)."""
    import torch

    setup(config)
    from pol_env.Tribes.py.batched.rng import CounterRng
    from pol_env.Tribes.py.batched.scheduler import LockstepScheduler, RaggedScheduler, lockstep_rows
    from py_rl.cleanrl.cleanrl.batched_sampler import GumbelSampler, TorchRowPolicy
    from py_rl.cleanrl.cleanrl.gae import compute_gae, compute_gae_ragged
    from py_rl.cleanrl.cleanrl.rollout_store import RolloutStore
    from tools.batched.record_traces import ALLFEAT_1M

    from pol_env.Tribes.py.batched.wiring import flag_from_env

    torch.set_num_threads(1)
    _opponent_paths(reset=True)
    kernels = kernels or flag_from_env()
    lock_kernels = lock_kernels or kernels
    t0 = time.time()
    sharded = int(shards) > 1 or int(pipeline) > 1
    if sharded:
        from pol_env.Tribes.py.batched.scheduler import PipelinedShardedRaggedScheduler, ShardedRaggedScheduler
        spec = {"kernels": kernels, "league_seed": league_seed if config == "league" else None,
                "observe_min": observe_min, **dict(opp or {})}
        if int(pipeline) > 1:
            ragged = PipelinedShardedRaggedScheduler(n, int(shards), int(pipeline), spec, legal_trim=32, priv=True,
                                                     min_lanes=int(pipeline_min_lanes))
        else:
            ragged = ShardedRaggedScheduler(n, int(shards), spec, legal_trim=32, priv=True)
        obs_space, act_space = ragged.observation_space, ragged.action_space
    else:
        m_r = build(config, n, league_seed, kernels, opp)
        ragged = RaggedScheduler(m_r, legal_trim=32, priv=True, observe_min=observe_min)
        obs_space, act_space = m_r.slots[0].observation_space, m_r.slots[0].action_space
    agent, meta = load_agent(policy_path or ALLFEAT_1M, obs_space, act_space)
    features = meta["actor_mode"] == "legal_features"
    policy = TorchRowPolicy(agent, "cpu", GumbelSampler(CounterRng(run_seed)), features=features, per_row=per_row)

    ragged.reset(seed=seed)
    batches = []
    opponents = {}
    for _ in range(int(rollouts)):
        b = ragged.collect(policy, rows)
        for _slot, info in b.final_infos:
            o = str(info.get("combat_league_opponent") or info.get("polybots_opponent") or "fixed")
            o = "snapshot" if o.endswith(".cleanrl_model") or "model_checkpoint" in o else o
            opponents[o] = opponents.get(o, 0) + 1
        # copy out: the store is reused by the next collect
        st = RolloutStore(b.store.obs_dim, b.store.feat_dim, priv=True, capacity=len(b.store))
        from py_rl.cleanrl.cleanrl.rollout_store import LearnerRows
        n_rows = len(b.store)
        idx = np.arange(n_rows)
        lr = LearnerRows(obs=b.store.obs[:n_rows].copy(), legal_offsets=b.store.legal_offsets[:n_rows + 1].copy(),
                         legal_gid=b.store.legal_gid[:b.store.r].copy(),
                         legal_feats=None if b.store.feat_dim is None else b.store.legal_feats[:b.store.r].copy(),
                         selected_slot=b.store.col("selected_slot").copy(), action=b.store.col("action").copy(),
                         logprob=b.store.col("logprob").copy(), value=b.store.col("value").copy(),
                         done=b.store.col("done").copy(), turn_count=b.store.col("turn_count").copy(),
                         slot=b.store.col("slot").copy(), episode=b.store.col("episode").copy(),
                         decision=b.store.col("decision").copy(),
                         forward_group_id=b.store.col("forward_group_id").copy(),
                         group_width=b.store.col("group_width").copy(), priv_obs=b.store.priv_obs[:n_rows].copy())
        st.append(lr)
        st.set_reward(idx, b.store.col("reward"), b.store.col("done_next"))
        batches.append((st, b.boot_obs.copy(), b.boot_done.copy(), dict(b.stats)))
    t_ragged = time.time() - t0
    ragged_kernels = None
    shard_paths = None
    if sharded:
        sst = ragged.shard_stats()
        ragged_kernels = [x.get("kernels") for x in sst]
        shard_paths = [x.get("opponent_paths") for x in sst]
        ragged.close()
    else:
        ragged_kernels = ragged.stats.get("kernels")
    # per slot, the ragged rows across rollouts in time order
    seq = {i: [] for i in range(n)}
    for k, (st, _, _, _) in enumerate(batches):
        for s, ix in per_slot(st).items():
            seq[s] += [(k, int(r)) for r in ix]
    T = max(len(v) for v in seq.values())

    t1 = time.time()
    lock_opp = dict(opp or {}) if lock_opp is None else dict(lock_opp)
    m_l = build(config, n, league_seed, lock_kernels, lock_opp)
    lock_store, _, _ = lockstep_rows(LockstepScheduler(m_l), policy, T, seed, legal_trim=32, priv=True)
    t_lock = time.time() - t1
    lseq = per_slot(lock_store)
    out = {"config": config, "slots": n, "rows_per_rollout": rows, "rollouts": rollouts, "per_row": per_row,
           "ragged_rows": int(sum(len(v) for v in seq.values())), "lockstep_rows": int(len(lock_store)),
           "compared": 0, "mismatch": None, "episodes_ragged": int(sum(int(b[3]["episodes"]) for b in batches[-1:])),
           "ragged_stats": batches[-1][3], "kernels": kernels, "lock_kernels": lock_kernels, "shards": int(shards),
           "ragged_kernel_report": ragged_kernels, "lock_kernel_report": m_l.stats.get("kernels"),
           "games_by_opponent": opponents, "opp": dict(opp or {}), "lock_opp": lock_opp,
           "opponent_paths": _opponent_paths(),
           # sharded ragged side: each shard process's own counters (the in-process ones above miss them)
           "ragged_shard_opponent_paths": shard_paths,
           "seconds": {"ragged": round(t_ragged, 2), "lockstep": round(t_lock, 2)}}
    if int(pipeline) > 1:
        out["pipeline"] = int(pipeline)
    for s in range(n):
        for t, (k, r) in enumerate(seq[s]):
            msg = compare_rows(batches[k][0], r, lock_store, int(lseq[s][t]), f"slot {s} row {t} (rollout {k})")
            if msg:
                out["mismatch"] = msg
                return out
            out["compared"] += 1
    # GAE: rows whose episode ended inside both runs
    gamma, lam = 0.99, 0.95
    lock_TN = lock_store.as_TN(T, n)
    import torch as _t
    a_l, _ = compute_gae(_t.as_tensor(lock_TN["reward"]), _t.as_tensor(lock_TN["value"]),
                         _t.as_tensor(lock_TN["done"].astype(np.float32)), _t.zeros(1, n), _t.ones(n), gamma, lam,
                         (_t.as_tensor(lock_TN["ended_turn"]) * gamma + (1 - _t.as_tensor(lock_TN["ended_turn"]) * 1.0)).float())
    a_l = a_l.numpy()
    gae_checked = 0
    for k, (st, bo, bd, _) in enumerate(batches):
        order, off, seg_slots = st.segment_order()
        a, _ = compute_gae_ragged(st.col("reward")[order], st.col("value")[order],
                                  st.col("done")[order].astype(np.float32), st.col("ended_turn")[order], gamma, lam,
                                  off, np.zeros(len(seg_slots), np.float32), bd[seg_slots].astype(np.float32))
        adv = np.empty_like(a)
        adv[order] = a
        for s, ix in per_slot(st).items():
            dn = st.col("done_next")[ix]
            ends = np.flatnonzero(dn)
            if not len(ends):
                continue
            ok_rows = ix[: ends[-1] + 1]  # rows up to the last game end inside this rollout
            for r in ok_rows:
                t = seq[s].index((k, int(r)))
                if not np.array_equal(np.float32(adv[r]).view(np.uint32), np.float32(a_l[t, s]).view(np.uint32)):
                    # ragged and lockstep sum in the same order per game, so they must agree to the bit
                    out["mismatch"] = f"GAE slot {s} row {t}: {adv[r]!r} != {a_l[t, s]!r}"
                    return out
                gae_checked += 1
    out["gae_rows_checked"] = gae_checked
    if verbose:
        print(json.dumps(out, indent=1, default=str))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="rush", choices=list(CONFIGS))
    p.add_argument("--slots", type=int, default=6)
    p.add_argument("--rows", type=int, default=120)
    p.add_argument("--rollouts", type=int, default=3)
    p.add_argument("--seed", type=int, default=30500)
    p.add_argument("--batched-forward", action="store_true", help="one forward per group (report only)")
    p.add_argument("--kernels", default=None, help="ragged side --kernels (default POLYVISION_BATCHED_KERNELS)")
    p.add_argument("--lock-kernels", default=None, help="lockstep side --kernels (default: --kernels)")
    p.add_argument("--shards", type=int, default=1, help="ragged side: ShardedRaggedScheduler over S processes")
    p.add_argument("--observe-min", type=float, default=0.0)
    p.add_argument("--pipeline", type=int, default=1, help="ragged side: --ragged-pipeline K lanes per shard")
    p.add_argument("--pipeline-min-lanes", type=int, default=1, help="ragged side: --ragged-pipeline-min-lanes")
    p.add_argument("--champion-batch", default="exact", help="ragged side (and lockstep side unless --lock-plain)")
    p.add_argument("--snapshot-batch", default="batch1")
    p.add_argument("--snapshot-pool", action="store_true")
    p.add_argument("--lock-plain", action="store_true",
                   help="lockstep side: exact / batch1 opponents, no pool (the reference configuration)")
    a = p.parse_args(argv)
    opp = {"champion_batch": a.champion_batch, "snapshot_batch": a.snapshot_batch, "snapshot_pool": a.snapshot_pool}
    r = run(a.config, a.slots, a.rows, a.rollouts, a.seed, per_row=not a.batched_forward, kernels=a.kernels,
            shards=a.shards, lock_kernels=a.lock_kernels, observe_min=a.observe_min, opp=opp,
            lock_opp={} if a.lock_plain else None, pipeline=a.pipeline, pipeline_min_lanes=a.pipeline_min_lanes)
    print("[T3]", "PASS" if r["mismatch"] is None else "FAIL " + r["mismatch"], f"compared={r['compared']}",
          f"gae_rows={r.get('gae_rows_checked')}")
    return 0 if r["mismatch"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
