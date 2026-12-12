#!/usr/bin/env python
"""Opponent cost in the batched slot machine (batched-pipeline plan M5h, docs/batched-pipeline/m5h-opponents.md).

    capture   play the coach mix (or the fixed champion) through the slot machine in the exact modes and save every
              champion decision's inputs (its turn, other view, progression, city work, memory, rng state, chosen
              row) and every league-snapshot decision's network inputs (obs, legal ids / mask / features, Generator
              state, chosen id) under runs/positions/batched/opponents/ (never committed; no weights in them)
    champion  on captured champion states: the exact per-state move vs champion_slots pairsafe (M5h stacked) and
              batched, at k states per call: chosen rows, memories, net outputs and every head's logits bitwise,
              and (batched) the largest logit difference; plus offline µs per state for each phase
    snapshot  on captured snapshot states: `stacked` probabilities vs batch 1 bitwise at several k (and torch
              thread counts), `grouped` differences (max |logit| over legal entries, max |p|, sampled agreement
              from the same Generator state); µs per state
    live      the slot machine on the coach mix with random legal learner actions (as bench_vecenv.py): env steps/s
              and ms of opponent work per learner row (champion decisions, snapshot forwards, snapshot loads),
              per mode configuration
    trainer   trainer SPS (tools/batched/bench_wiring.py's ppo.py runs: coach mix from allfeat 1M, --mps
              --async-update) per opponent configuration; a configuration is MODES[@m2] with MODES = champion/
              snapshot, @m2 = the M2 opponent code (POLYVISION_BATCHED_CHAMPION_STACKED=0 GEMM=0
              SHARE_NAMES=0), @nopool = without
              --snapshot-pool (the default ppo_batched configuration)

Diagnostic only (shared machine: expect 10-30% noise between runs).

    export PATH=<jdk11>/bin:$PATH POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots KEVINZ_CHAMPION_WEIGHTS=...
    python tools/batched/bench_opponents.py capture --config league --num-envs 32 --steps 250
    python tools/batched/bench_opponents.py champion --states runs/positions/batched/opponents/champion_league.pkl
    python tools/batched/bench_opponents.py snapshot --states runs/positions/batched/opponents/snapshot_league.pkl
    python tools/batched/bench_opponents.py live --num-envs 128 --steps 15 \\
        --modes exact/batch1 pairsafe/stacked batched/grouped --pool
    python tools/batched/bench_opponents.py trainer --slots 128 512 --kernels all=vec \\
        --configs exact/batch1@nopool pairsafe/grouped@m2 pairsafe/stacked
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

OUT_DIR = REPO / "runs" / "positions" / "batched" / "opponents"   # never committed


# --- capture -------------------------------------------------------------------------------------------------------

def _copy_turn(t):
    if t is None:
        return None
    d = dict(vars(t))
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            d[k] = v.copy()
    return SimpleNamespace(**d)


def capture(config: str, n: int, steps: int, seed: int, limit: int = 20000, kernels: str = "all=legacy"):
    """(champion states, snapshot states) from `steps` vector steps of n slots (exact modes, snapshot pool)."""
    import torch

    from tools.batched import vecenv_parity as V
    V.setup(config)
    os.environ["POLYVISION_BATCHED_KERNELS"] = kernels
    from pol_env.Tribes.py import combat_selfplay as CS
    from pol_env.Tribes.py.batched.rng import LegacyRng
    from pol_env.Tribes.py.batched.vector_env import make_vec_env
    from tools.kevinz_bot import champion as C

    champ, snap = [], []
    orig_move, orig_act = C.ChampionSeat.move_game, CS.SnapshotOpponent.act

    def move_game(self, game):
        if len(champ) >= limit:
            return orig_move(self, game)
        prog, work = C.progression_row(game), C._output_row(game, "city_work")
        item = dict(turn=_copy_turn(game.turn()), other=_copy_turn(game.other_turn()),
                    prog=None if prog is None else np.array(prog), work=None if work is None else np.array(work),
                    memory=self.memory.copy(), rng=copy.deepcopy(self.policy.rng.bit_generator.state),
                    sample=bool(self.policy.sample))
        item["index"] = int(orig_move(self, game))
        item["memory_after"] = self.memory.copy()
        champ.append(item)
        return item["index"]

    def act(self, vec, ids, valid, feats):
        if len(snap) >= limit:
            return orig_act(self, vec, ids, valid, feats)
        st = self.generator.get_state().clone()
        out = orig_act(self, vec, ids, valid, feats)
        snap.append(dict(vec=np.array(vec, np.float32), ids=np.array(ids), valid=np.array(valid, bool),
                         feats=np.array(feats, np.float32), gen=st, out=int(out),
                         path=str(getattr(getattr(self, "_pool_base", self), "path", ""))))
        return out

    C.ChampionSeat.move_game, CS.SnapshotOpponent.act = move_game, act
    try:
        env = make_vec_env(n, modes={"champion": "exact", "snapshot": "batch1"}, snapshot_pool=True,
                           league_rngs=[LegacyRng(seed, i + 1).league_rng(i) for i in range(n)])
        rng = np.random.default_rng([seed, 7])
        _, infos = env.reset(seed=seed)
        for _ in range(steps):
            _, _, _, _, infos = env.step(V.choose_actions(infos, n, rng))
        env.close()
    finally:
        C.ChampionSeat.move_game, CS.SnapshotOpponent.act = orig_move, orig_act
    # the pickled turns would each get their own copy of the engine names: share one (the fast paths check identity)
    names, other_names = {}, {}
    for it in champ:
        it["turn"].names = names.setdefault(json.dumps(it["turn"].names, sort_keys=True, default=str),
                                            it["turn"].names)
        it["other"].names = other_names.setdefault(json.dumps(it["other"].names, sort_keys=True, default=str),
                                                   it["other"].names)
    del torch
    return champ, snap


# --- champion checks -----------------------------------------------------------------------------------------------

def _mem_eq(a, b) -> bool:
    return (a.embassy == b.embassy and a.temple_turn == b.temple_turn and a.built == b.built
            and a.monuments == b.monuments and a.resource == b.resource and a.rewards.keys() == b.rewards.keys()
            and all(np.array_equal(a.rewards[k], b.rewards[k]) for k in a.rewards))


def _seat(C, net, it):
    pol = C.ChampionPolicy.__new__(C.ChampionPolicy)
    pol.net, pol.sample = net, bool(it["sample"])
    pol.rng = np.random.default_rng()
    pol.rng.bit_generator.state = copy.deepcopy(it["rng"])
    s = C.ChampionSeat(pol)
    s.memory = it["memory"].copy()
    return s


def check_champion(states, ks=(1, 8, 32, 128), modes=("pairsafe", "batched")) -> dict:
    """Every captured state decided again through champion_slots' prepared path in calls of k states."""
    from pol_env.Tribes.py.batched.opponents import champion_fast as CF
    from pol_env.Tribes.py.batched.opponents import champion_slots as CS
    from tools.kevinz_bot import champion as C

    net = C.Network(C.load_params())
    rep = {"states": len(states), "sample_states": int(sum(it["sample"] for it in states)),
           "selftest": CF.selftest(net, 11, 11, C.BOARD_CHANNELS, C.GLOBAL_ENTRIES)}
    t0 = time.perf_counter()
    for it in states:
        if _seat(C, net, it).move(it["turn"], it["other"], it["prog"], it["work"]) != it["index"]:
            raise SystemExit("the captured states do not replay with the champion's own move (stale capture?)")
    rep["exact_move_us"] = round(1e6 * (time.perf_counter() - t0) / len(states), 1)
    for mode in modes:
        for k in ks:
            r = {"rows_equal": 0, "memory_equal": 0, "prepared": 0, "net_bitwise": 0, "logits_bitwise": 0,
                 "max_abs_logit_diff": 0.0, "max_abs_g_diff": 0.0}
            secs = dict(prepare=0.0, net=0.0, heads=0.0, finish=0.0)
            for a in range(0, len(states), k):
                chunk = states[a:a + k]
                seats = [_seat(C, net, it) for it in chunk]
                t0 = time.perf_counter()
                prep = C.ChampionSeat.prepare_many([(s, it["turn"], it["other"], it["prog"], it["work"])
                                                    for s, it in zip(seats, chunk)])
                t1 = time.perf_counter()
                todo = [j for j, p in enumerate(prep) if not isinstance(p, int)]
                rows = {j: prep[j] for j in range(len(chunk)) if isinstance(prep[j], int)}
                if todo:
                    B = np.stack([prep[j][1] for j in todo])
                    G = np.stack([prep[j][2] for j in todo])
                    cats = [prep[j][3] for j in todo]
                    pols = [seats[j].policy for j in todo]
                    with np.errstate(all="ignore"):
                        stacked = CS.STACKED[0] and CF.fast_ok(net, B, G)
                        if mode == "pairsafe":
                            tiles, g, _ = (CF.encode_stacked(net, B, G) if stacked else CS.encode_pairsafe(net, B, G))
                        else:
                            tiles, g, _ = CS.encode_batched(net, B, G)
                        t2 = time.perf_counter()
                        if stacked:
                            tri = CF.heads_stacked(pols, net, tiles, g, cats, 11)
                        else:
                            tri = [CS.heads(p, net, tiles[i], g[i], cats[i], 11) for i, p in enumerate(pols)]
                        t3 = time.perf_counter()
                    for i, j in enumerate(todo):
                        rows[j] = seats[j].finish(chunk[j]["turn"], prep[j][0], prep[j][3], tri[i])
                    t4 = time.perf_counter()
                    secs["prepare"] += t1 - t0
                    secs["net"] += t2 - t1
                    secs["heads"] += t3 - t2
                    secs["finish"] += t4 - t3
                    # network outputs and head logits vs the per-state network (family/source/target at the
                    # per-state picks)
                    with np.errstate(all="ignore"):
                        fam = np.array([t[0] for t in tri])
                        src = np.array([t[1] for t in tri])
                        fl = CF.family_logits(net, g)
                        sl = CF.source_logits(net, tiles, fam)
                        tl = CF.target_logits(net, tiles, g, fam, src)
                        for i, j in enumerate(todo):
                            t1_, g1, v1 = net.encode(prep[j][1][None], prep[j][2][None])
                            r["prepared"] += 1
                            r["net_bitwise"] += int(t1_[0].tobytes() == tiles[i].tobytes()
                                                    and g1[0].tobytes() == g[i].tobytes())
                            r["max_abs_g_diff"] = max(r["max_abs_g_diff"], float(np.max(np.abs(g1[0] - g[i]))))
                            refs = (net.family_logits(g1[0]), net.source_logits(t1_[0], int(fam[i])),
                                    net.target_logits(t1_[0], g1[0], int(fam[i]), int(src[i])))
                            mine = (fl[i], sl[i], tl[i])
                            r["logits_bitwise"] += int(all(x.tobytes() == y.tobytes() for x, y in zip(refs, mine)))
                            r["max_abs_logit_diff"] = max(r["max_abs_logit_diff"],
                                                          max(float(np.max(np.abs(x - y))) for x, y in zip(refs, mine)))
                for j, it in enumerate(chunk):
                    r["rows_equal"] += int(rows[j] == it["index"])
                    r["memory_equal"] += int(_mem_eq(seats[j].memory, it["memory_after"]))
            r["us_per_state"] = {kk: round(1e6 * v / len(states), 1) for kk, v in secs.items()}
            r["us_per_state"]["total"] = round(sum(r["us_per_state"].values()), 1)
            rep[f"{mode}@{k}"] = r
    return rep


# --- snapshot checks -----------------------------------------------------------------------------------------------

def load_model(path: str):
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.batched import slot_machine as SM
    from tools.batched import vecenv_parity as V
    V.setup("league")
    return pe.load_snapshot(path, SM.base_encoder(), memo=False)


def check_snapshot(states, model, ks=(1, 3, 8, 17, 32, 64), threads=(None,), grouped_ks=(8, 32)) -> dict:
    import torch

    from pol_env.Tribes.py.batched.opponents import snapshot_pool as SP

    rep = {"states": len(states), "eligible": SP.stacked_eligible(model),
           "mean_legal": round(float(np.mean([s["valid"].sum() for s in states])), 1)}
    saved = torch.get_num_threads()
    try:
        for nt in threads:
            if nt:
                torch.set_num_threads(int(nt))
            tag = f"threads{torch.get_num_threads()}"
            t0 = time.perf_counter()
            ref = [SP.batch1_probs(model, s["vec"], s["ids"], s["valid"], s["feats"]) for s in states]
            rep[f"batch1_us_{tag}"] = round(1e6 * (time.perf_counter() - t0) / len(states), 1)
            for k in ks:
                eq = 0
                t0 = time.perf_counter()
                for a in range(0, len(states), k):
                    ch = states[a:a + k]
                    p = SP.stacked_probs(model, [s["vec"] for s in ch], [s["ids"] for s in ch],
                                         [s["valid"] for s in ch], [s["feats"] for s in ch])
                    eq += sum(int(torch.equal(p[i], ref[a + i])) for i in range(len(ch)))
                rep[f"stacked@{k}_{tag}"] = {"bitwise": f"{eq}/{len(states)}",
                                            "us_per_state": round(1e6 * (time.perf_counter() - t0) / len(states), 1)}
            for k in grouped_ks:
                r = {"prob_bitwise": 0, "agree": 0, "max_abs_prob_diff": 0.0, "max_abs_logit_diff": 0.0,
                     "max_abs_normalized_logit_diff": 0.0}
                t0 = time.perf_counter()
                for a in range(0, len(states), k):
                    ch = states[a:a + k]
                    SP.grouped_probs(model, [s["vec"] for s in ch], [s["ids"] for s in ch], [s["valid"] for s in ch],
                                     [s["feats"] for s in ch])
                r["us_per_state"] = round(1e6 * (time.perf_counter() - t0) / len(states), 1)
                for a in range(0, len(states), k):
                    ch = states[a:a + k]
                    lg = _grouped_logits(model, ch)
                    pg = SP.grouped_probs(model, [s["vec"] for s in ch], [s["ids"] for s in ch],
                                          [s["valid"] for s in ch], [s["feats"] for s in ch])
                    for i, s in enumerate(ch):
                        v = s["valid"]
                        l1 = _batch1_logits(model, s)
                        n = int(v.sum())
                        r["max_abs_logit_diff"] = max(r["max_abs_logit_diff"],
                                                      float((lg[0][i, :n] - l1[0][:n]).abs().max()))
                        r["max_abs_normalized_logit_diff"] = max(r["max_abs_normalized_logit_diff"],
                                                                 float((lg[1][i, :n] - l1[1][:n]).abs().max()))
                        r["prob_bitwise"] += int(torch.equal(pg[i], ref[a + i]))
                        r["max_abs_prob_diff"] = max(r["max_abs_prob_diff"], float((pg[i] - ref[a + i]).abs().max()))
                        g1, g2 = torch.Generator(), torch.Generator()
                        g1.set_state(s["gen"])
                        g2.set_state(s["gen"])
                        r["agree"] += int(SP.sample_slot(model, pg[i], g1, v) == SP.sample_slot(model, ref[a + i], g2, v))
                r["prob_bitwise"] = f"{r['prob_bitwise']}/{len(states)}"
                r["agree"] = f"{r['agree']}/{len(states)}"
                rep[f"grouped@{k}_{tag}"] = r
    finally:
        torch.set_num_threads(saved)
    return rep


def _batch1_logits(model, s):
    """(raw masked logits, normalized logits) of the batch-1 distribution, legal entries first (valid is a
    prefix)."""
    d = SP_dist(model, s["vec"][None], s["ids"][None], s["valid"][None], s["feats"][None])
    return d.logits_raw[0], d.logits[0]


def _grouped_logits(model, ch):
    import numpy as np  # noqa: F811
    W = ch[0]["ids"].shape[0]
    n = max(int(s["valid"].sum()) for s in ch)
    w = min(W, max(32, ((n + 31) // 32) * 32))
    d = SP_dist(model, np.stack([s["vec"] for s in ch]), np.stack([s["ids"][:w] for s in ch]),
                np.stack([s["valid"][:w] for s in ch]), np.stack([s["feats"][:w] for s in ch]))
    return d.logits_raw, d.logits


def SP_dist(model, vec, ids, valid, feats):
    """snapshot_pool._dist plus the scorer's raw masked logits (Categorical keeps only the normalized ones)."""
    import torch
    import torch.distributions.categorical as Cat

    raw = {}
    orig = Cat.Categorical.__init__

    def init(self, probs=None, logits=None, validate_args=None):
        raw["l"] = logits
        return orig(self, probs=probs, logits=logits, validate_args=validate_args)

    Cat.Categorical.__init__ = init
    try:
        from pol_env.Tribes.py.batched.opponents.snapshot_pool import _dist
        d = _dist(model, vec, ids, valid, feats)
    finally:
        Cat.Categorical.__init__ = orig
    d.logits_raw = raw["l"].detach() if isinstance(raw["l"], torch.Tensor) else raw["l"]
    return d


# --- live ----------------------------------------------------------------------------------------------------------

class _Timers:
    """Inclusive seconds of the opponent entry points (outermost call only)."""

    def __init__(self):
        self.sec = {"champion": 0.0, "snapshot_forward": 0.0, "snapshot_load": 0.0}
        self.calls = {k: 0 for k in self.sec}
        self.depth = {k: 0 for k in self.sec}
        self.undo = []

    def wrap(self, owner, name, key):
        orig = getattr(owner, name)
        timers = self

        def wrapped(*a, **kw):
            if timers.depth[key]:
                return orig(*a, **kw)
            timers.depth[key] += 1
            t0 = time.perf_counter()
            try:
                return orig(*a, **kw)
            finally:
                timers.sec[key] += time.perf_counter() - t0
                timers.calls[key] += 1
                timers.depth[key] -= 1

        setattr(owner, name, wrapped)
        self.undo.append((owner, name, orig))

    def restore(self):
        for owner, name, orig in reversed(self.undo):
            setattr(owner, name, orig)

    def zero(self):
        for k in self.sec:
            self.sec[k], self.calls[k] = 0.0, 0


def live(config: str, n: int, steps: int, warmup: int, modes: dict, pool: bool, seed: int = 30500) -> dict:
    from tools.batched import vecenv_parity as V
    V.setup(config)
    from pol_env.Tribes.py import combat_selfplay as CS
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.batched.opponents import champion_slots, snapshot_pool
    from pol_env.Tribes.py.batched.rng import LegacyRng
    from pol_env.Tribes.py.batched.vector_env import make_vec_env
    from tools.kevinz_bot import champion as C

    tm = _Timers()
    tm.wrap(C.ChampionSeat, "move_game", "champion")
    tm.wrap(champion_slots, "act_many", "champion")
    tm.wrap(CS.SnapshotOpponent, "act", "snapshot_forward")
    tm.wrap(snapshot_pool.SnapshotPool, "act", "snapshot_forward")
    tm.wrap(pe, "load_snapshot", "snapshot_load")
    try:
        t0 = time.perf_counter()
        env = make_vec_env(n, modes=modes, snapshot_pool=pool,
                           league_rngs=[LegacyRng(seed + 1, i + 1).league_rng(i) for i in range(n)])
        startup = time.perf_counter() - t0
        rng = np.random.default_rng([seed, 7])
        _, infos = env.reset(seed=seed)
        m = env.machine
        t_run, t_mach0, episodes = 0.0, 0.0, 0
        for t in range(warmup + steps):
            if t == warmup:
                tm.zero()
                t_mach0 = m.stats["seconds_total"]
                obs0 = m.stats.get("seconds_observe", 0.0)
            acts = V.choose_actions(infos, n, rng)
            t1 = time.perf_counter()
            _, _, te, tr, infos = env.step(acts)
            if t >= warmup:
                t_run += time.perf_counter() - t1
                episodes += int((te | tr).sum())
        rows = n * steps
        out = {"config": config, "num_envs": n, "modes": modes, "pool": pool, "steps": steps,
               "kernels": os.environ.get("POLYVISION_BATCHED_KERNELS", "all=legacy"),
               "startup_s": round(startup, 1), "env_steps_per_s": round(rows / t_run, 1), "episodes": episodes,
               "ms_per_row": {"machine": round(1e3 * (m.stats["seconds_total"] - t_mach0) / rows, 3),
                              "observe": round(1e3 * (m.stats.get("seconds_observe", 0.0) - obs0) / rows, 3),
                              **{k: round(1e3 * v / rows, 3) for k, v in tm.sec.items()}},
               "opponent_calls": dict(tm.calls),
               "champion_batch_views_fast": list(C._GATE_STATS.get("_fast_views_ok", [0, 0]))}
        out["ms_per_row"]["opponents"] = round(sum(out["ms_per_row"][k] for k in tm.sec), 3)
        env.close()
        return out
    finally:
        tm.restore()


# --- trainer -------------------------------------------------------------------------------------------------------

def trainer(slots, shards, kernels, configs, iterations, batch, seed, log_dir, pool=True):
    from tools.batched import bench_wiring as BW

    out = []
    for n in slots:
        for spec in configs:
            base, *tags = spec.split("@")
            m2 = "m2" in tags
            c, sm = base.split("/")
            use_pool = pool and "nopool" not in tags
            extra = ["--champion-batch", c, "--snapshot-batch", sm] + (["--snapshot-pool"] if use_pool else [])
            saved = dict(os.environ)
            if m2:
                os.environ.update(POLYVISION_BATCHED_CHAMPION_STACKED="0", POLYVISION_BATCHED_CHAMPION_GEMM="0",
                                  POLYVISION_BATCHED_CHAMPION_SHARE_NAMES="0")
            try:
                r = BW.run(n, shards, kernels, iterations, batch, seed, Path(log_dir) / spec.replace("/", "-"),
                           extra=extra)
            finally:
                os.environ.clear()
                os.environ.update(saved)
            r.update(config=spec, snapshot_pool=use_pool)
            r.pop("per_iteration", None)
            print(json.dumps(r), flush=True)
            out.append(r)
    return out


# --- main ----------------------------------------------------------------------------------------------------------

def _modes(spec: str) -> dict:
    c, s = spec.split("@")[0].split("/")
    return {"champion": c, "snapshot": s}


def _live_spec(spec: str, pool: bool):
    """(modes, pool) for a live configuration MODES[@m2][@nopool]; @m2 switches the M5h champion code off."""
    from pol_env.Tribes.py.batched.opponents import champion_fast, champion_slots
    tags = spec.split("@")[1:]
    champion_slots.STACKED[0] = "m2" not in tags
    champion_fast.GEMM[0] = "m2" not in tags
    champion_slots.SHARE_NAMES[0] = "m2" not in tags
    return _modes(spec), pool and "nopool" not in tags


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--config", default="league")
    c.add_argument("--num-envs", type=int, default=32)
    c.add_argument("--steps", type=int, default=250)
    c.add_argument("--seed", type=int, default=30777)
    c.add_argument("--out-dir", type=Path, default=OUT_DIR)
    h = sub.add_parser("champion")
    h.add_argument("--states", type=Path, required=True)
    h.add_argument("--limit", type=int, default=0)
    h.add_argument("--ks", type=int, nargs="+", default=[1, 8, 32, 128])
    h.add_argument("--modes", nargs="+", default=["pairsafe", "batched"])
    s = sub.add_parser("snapshot")
    s.add_argument("--states", type=Path, required=True)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--threads", type=int, nargs="+", default=[0])
    s.add_argument("--ks", type=int, nargs="+", default=[1, 3, 8, 17, 32, 64])
    s.add_argument("--grouped-ks", type=int, nargs="+", default=[8, 32])
    lv = sub.add_parser("live")
    lv.add_argument("--config", default="league")
    lv.add_argument("--num-envs", type=int, default=128)
    lv.add_argument("--steps", type=int, default=15)
    lv.add_argument("--warmup", type=int, default=3)
    lv.add_argument("--modes", nargs="+", default=["exact/batch1", "pairsafe/stacked", "batched/grouped"])
    lv.add_argument("--pool", action="store_true", help="one snapshot model per checkpoint (--snapshot-pool)")
    lv.add_argument("--kernels", default=None)
    t = sub.add_parser("trainer")
    t.add_argument("--slots", type=int, nargs="+", default=[128, 512])
    t.add_argument("--shards", type=int, default=1)
    t.add_argument("--kernels", default="all=vec")
    t.add_argument("--configs", nargs="+", default=["exact/batch1", "pairsafe/grouped@m2", "pairsafe/stacked"])
    t.add_argument("--iterations", type=int, default=4)
    t.add_argument("--batch", type=int, default=4096)
    t.add_argument("--seed", type=int, default=30650)
    t.add_argument("--no-pool", action="store_true")
    t.add_argument("--log-dir", type=Path, default=REPO / "runs" / "bench_opponents")
    a = ap.parse_args(argv)
    if a.cmd == "trainer":
        trainer(a.slots, a.shards, a.kernels, a.configs, a.iterations, a.batch, a.seed, a.log_dir, not a.no_pool)
        return
    if a.cmd == "capture":
        champ, snap = capture(a.config, a.num_envs, a.steps, a.seed)
        a.out_dir.mkdir(parents=True, exist_ok=True)
        for name, rec in (("champion", champ), ("snapshot", snap)):
            if rec:
                p = a.out_dir / f"{name}_{a.config}.pkl"
                with open(p, "wb") as f:
                    pickle.dump(rec, f)
                print(json.dumps({"saved": str(p), "states": len(rec)}), flush=True)
    elif a.cmd == "champion":
        states = pickle.load(open(a.states, "rb"))
        states = states[:a.limit] if a.limit else states
        print(json.dumps(check_champion(states, tuple(a.ks), tuple(a.modes))), flush=True)
    elif a.cmd == "snapshot":
        states = pickle.load(open(a.states, "rb"))
        states = states[:a.limit] if a.limit else states
        from tools.batched.record_traces import ALLFEAT_1M
        paths = {s.get("path") or str(ALLFEAT_1M) for s in states}
        if len(paths) != 1:
            raise SystemExit(f"states from {len(paths)} snapshots; capture one at a time")
        model = load_model(paths.pop())
        print(json.dumps(check_snapshot(states, model, tuple(a.ks), tuple(t or None for t in a.threads),
                                        tuple(a.grouped_ks))), flush=True)
    else:
        if a.kernels is not None:
            os.environ["POLYVISION_BATCHED_KERNELS"] = a.kernels
        saved = dict(os.environ)
        for spec in a.modes:
            os.environ["POLYVISION_COMBAT_MODE"], os.environ["POLYVISION_ENGINE"] = "1", "polybots"
            modes, pool = _live_spec(spec, a.pool)
            r = live(a.config, a.num_envs, a.steps, a.warmup, modes, pool)
            r["spec"] = spec
            print(json.dumps(r), flush=True)
            os.environ.clear()
            os.environ.update(saved)


if __name__ == "__main__":
    main()
