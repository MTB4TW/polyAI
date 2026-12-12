"""Parity harness and benchmark of the M5f `pbx.threat` vec kernel (batched-pipeline plan, section 4 M5;
docs/batched-pipeline/m5f-threat.md).

  reach     per-unit flood fill masks: kernels/pbx/threat.reach (uint64[g, U, 2]) vs the legacy Board.reach, both
            sides, on golden and live states
  golden    every attach point of the committed golden traces (both roles), in lockstep ticks across the traces:
            planes / scalars / legal vs the recorded arrays and vs the live legacy compute (np.array_equal and bitwise)
  fuzz      live engine games (tools/batched/pbx_m5e.fuzz): random / rush / champion seats, both seats, data seeds
            >= 30000; legacy per slot vs vec on all playing slots, plus the reach masks of every state
  hygiene   tools/batched/pbx_m5e.hygiene: 1 slot of G=1024 == G=1, permutation, subset, 0 / 1 / 512 legal rows,
            ten own cities (falls back: counted), no capital
  blas      the residue model of features 13 / 14 against the real legacy matrix product, every (d, s) pair, every
            column, N = 1..max_n
  bench     microseconds per learner row, legacy compute vs vec, at G in {1, 64, 1024}

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python tools/batched/pbx_threat_check.py fuzz \\
        --decisions 100000 --seed0 70000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GROUP = "threat"
SMOKE = REPO_ROOT / "pol_env/Tribes/py/tests/data/batched/smoke"


def _imports():
    from pol_env.Tribes.py.batched import kernels as K
    from pol_env.Tribes.py.batched.kernels.pbx import threat as V
    from tools.batched import pbx_m5e as H
    return K, V, H


# --- per-unit reach masks -------------------------------------------------------------------------------------------

def legacy_reach_tiles(st, enemy_side: bool):
    """Legacy Board.reach of one state as (unit tiles, stands bool[U, 121], covers bool[U, 121]) (tile y*11+x)."""
    from pol_env.Tribes.py import polybots_extra as pbx
    from pol_env.Tribes.py.polybots_extra import threat as TH

    ctx = pbx.Ctx(turn=st.turn, tr=st.tr, turns_ended=st.te, memory=None)
    b = TH.Board(ctx)
    stands, covers = b.reach(enemy_side=enemy_side)
    side = b.enemy if enemy_side else b.own
    g = b.g

    def tiles_of(m):
        out = np.zeros(121, bool)
        for bit in TH._bits(m):
            out[g.tile(bit)] = True
        return out

    return (np.array(side.tiles, np.int64), np.array([tiles_of(m) for m in stands]).reshape(-1, 121),
            np.array([tiles_of(m) for m in covers]).reshape(-1, 121))


def check_reach(states, tally, where_fn=lambda i: ""):
    """Compare the vec reach of all `states` (one tick) with the legacy one per state; returns units compared."""
    K, V, H = _imports()
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.batched.kernels import bitboard as bb

    names = pe.engine_names(pe.import_engine())
    tick = H.make_tick(states)
    sel = np.arange(len(states))
    units = 0
    for side in ("enemy", "own"):
        stand, cover, tiles = V.reach(tick, sel, side, names=names)
        sb, cb = bb.to_bool(stand), bb.to_bool(cover)
        for i, st in enumerate(states):
            lt, ls, lc = legacy_reach_tiles(st, side == "enemy")
            n = len(lt)
            got_t = tiles[i][tiles[i] >= 0]
            tally.cmp(GROUP, f"reach_{side}_tiles", lt, got_t, where_fn(i))
            tally.cmp(GROUP, f"reach_{side}_stand", ls, sb[i, :n], where_fn(i))
            tally.cmp(GROUP, f"reach_{side}_cover", lc, cb[i, :n], where_fn(i))
            # padding boards are empty
            tally.cmp(GROUP, f"reach_{side}_pad", np.zeros((tiles.shape[1] - n, 2), np.uint64), stand[i, n:])
            units += n
    return units


# --- unit_safety.exposed_units -------------------------------------------------------------------------------------

_US_FIELDS = ("x", "y", "kind", "hp", "max_hp", "damage", "lethal", "exempt", "moved")


def check_unit_safety(states, tally, where_fn=lambda i: "") -> dict:
    """kernels/unit_safety.exposed_units_batch on one tick of `states` vs tools/unit_safety.exposed_units per state
    (every field of every own unit, in order). Returns {units, lethal}."""
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.batched.kernels import unit_safety as VU
    from tools import unit_safety as US
    _, _, H = _imports()

    names = pe.engine_names(pe.import_engine())
    tick = H.make_tick(states)
    ex = VU.exposed_units_batch(tick, np.arange(len(states)), names=names)
    units = lethal = 0
    for i, st in enumerate(states):
        want = US.exposed_units(st.turn)
        got = VU.to_dicts(ex, i)
        w = np.array([[u[f] for f in _US_FIELDS] for u in want], np.int64).reshape(-1, len(_US_FIELDS))
        gt = np.array([[u[f] for f in _US_FIELDS] for u in got], np.int64).reshape(-1, len(_US_FIELDS))
        tally.cmp(GROUP, "exposed_units", w, gt, where_fn(i))
        tally.cmp(GROUP, "exposed_units_ok", np.array([True]), ex["ok"][i:i + 1], where_fn(i))
        units += len(want)
        lethal += sum(1 for u in want if u["lethal"] and not u["exempt"])
    return {"units": units, "lethal": lethal}


# --- golden traces --------------------------------------------------------------------------------------------------

def golden(trace_dirs: Sequence, check_live: bool = True, reach: bool = True) -> dict:
    K, V, H = _imports()
    from tools import arena_bot as ab
    from tools.batched import traces as T
    from tools.batched.replay_parity import TurnCache, _pbx_slices

    traces = [t for d in trace_dirs for t in T.iter_traces(d)]
    names = traces[0].names()
    K.reset_stats()
    tally = H.Tally()
    caches = [TurnCache(t) for t in traces]
    n_pts = [len(t["a_state"]) for t in traces]
    ps, ss, ls = _pbx_slices(GROUP)
    units = us_units = us_lethal = 0
    for k in range(max(n_pts)):
        live = [i for i in range(len(traces)) if k < n_pts[i]]
        states, roles = [], []
        for i in live:
            tr = traces[i]
            s, role, te = int(tr["a_state"][k]), int(tr["a_role"][k]), int(tr["a_turns"][k])
            turn = caches[i].turn(s)
            states.append(H.State(turn, ab.translate(turn, te), te))
            roles.append(role)
        tick = H.make_tick(states)
        sel = np.arange(len(states))
        planes, scalars, legal, _ = H.run_kernel(GROUP, "vec", tick, states, sel, [None] * len(states), names)
        for j, i in enumerate(live):
            tr = traces[i]
            where = tr.where(attach=k, role=roles[j])
            rec_planes = tr.sparse_vec("a_planes", k, 123 * 121).reshape(123, 11, 11)[ps]
            tally.cmp(GROUP, "planes", rec_planes, planes[j], where)
            tally.cmp(GROUP, "scalars", tr["a_scalars"][k][ss], scalars[j], where)
            inv = {int(v): q for q, v in enumerate(states[j].tr.arena_index)}
            rec_legal = tr.csr("a_legal", k)[:, ls][[inv[int(v)] for v in states[j].rows]] \
                if len(states[j].rows) else np.zeros((0, ls.stop - ls.start), np.float32)
            tally.cmp(GROUP, "legal", rec_legal, legal[j], where)
            if check_live:
                ref = H.legacy_group(GROUP, states[j], None)
                tally.cmp(GROUP, "live_planes", ref["planes"], planes[j], where)
                tally.cmp(GROUP, "live_scalars", ref["scalars"], scalars[j], where)
                tally.cmp(GROUP, "live_legal", ref["legal"], legal[j], where)
            tally.count(GROUP, decisions=1, rows=len(states[j].rows))
        if reach:
            units += check_reach(states, tally, lambda q: f"trace {live[q]} attach {k}")
            us = check_unit_safety(states, tally, lambda q: f"trace {live[q]} attach {k}")
            us_units += us["units"]
            us_lethal += us["lethal"]
    H._fold_stats(tally, (GROUP,))
    out = tally.summary()
    out.update(traces=len(traces), attach_points=int(sum(n_pts)), reach_units=units, cover=dict(V.COVER),
               exposed_units={"units": us_units, "lethal_not_exempt": us_lethal})
    return out


# --- live fuzz ------------------------------------------------------------------------------------------------------

def fuzz(decisions: int, seed0: int, G: int = 48, reach_every: int = 1, progress: bool = False, collect: int = 0,
         max_turn: int = 30, max_game_decisions: int = 500):
    """pbx_m5e.fuzz on the threat group (legacy per slot vs vec through KernelSet.run, every playing slot of every
    tick), plus the per-unit reach masks of every `reach_every`-th tick's states."""
    K, V, H = _imports()
    reach_tally = H.Tally()
    counter = {"ticks": 0, "units": 0, "us_units": 0, "us_lethal": 0}
    orig = H.run_kernel

    def run_kernel(group, impl, tick, states, sel, memory, names, kset=None):
        if reach_every and counter["ticks"] % reach_every == 0 and impl == "vec" and memory and memory[0] is not None:
            counter["units"] += check_reach(list(states), reach_tally)
            us = check_unit_safety(list(states), reach_tally)
            counter["us_units"] += us["units"]
            counter["us_lethal"] += us["lethal"]
        if memory and memory[0] is not None:
            counter["ticks"] += 1
        return orig(group, impl, tick, states, sel, memory, names, kset)

    for k in V.COVER:
        V.COVER[k] = 0
    H.run_kernel = run_kernel
    try:
        res = H.fuzz(decisions, seed0=seed0, G=G, groups=(GROUP,), nomem_every=0, progress=progress, collect=collect,
                     max_turn=max_turn, max_game_decisions=max_game_decisions)
    finally:
        H.run_kernel = orig
    rs = reach_tally.summary()
    res["reach"] = {"ok": rs["ok"], "units": counter["units"], "ticks_checked": counter["ticks"],
                    "exposed_units": counter["us_units"], "exposed_lethal_not_exempt": counter["us_lethal"],
                    "arrays": rs["groups"].get(GROUP, {}).get("arrays", 0),
                    "mismatch": rs["groups"].get(GROUP, {}).get("mismatch", 0), "first": rs["first"]}
    res["ok"] = bool(res["ok"] and rs["ok"])
    res["cover"] = dict(V.COVER)
    return res


# --- synthetic boards -----------------------------------------------------------------------------------------------

_KINDS = (2, 3, 4, 5, 8, 9, 10, 11, 12, 37, 38, 40, 41, 42, 43, 44, 45, 1, 13, 17, 22, 300)


def perturb(st, rng, mode: str):
    """A copy of a real state with the board changed in a way the live games rarely reach (the legal list is the
    original engine rows, translated again): `peace` / `truce` (every other seat at relation 1 / 3), `units`
    (random own and enemy units of every kind on random tiles, random moved / attacked flags), `terrain` (random
    roads, walls, ports, forests, mountains, water), `tech` (random climbing / archery / aquatism), `all`."""
    from types import SimpleNamespace
    from tools import arena_bot as ab

    names = list(st.turn.names["tile_planes"])
    ix = {n: names.index(n) for n in names}
    tiles = np.array(st.turn.tiles, copy=True)
    players = np.array(st.turn.players, copy=True)
    tech = np.array(st.turn.tech, copy=True)
    me = int(st.turn.scalars[0])
    pf = list(st.turn.names["player_fields"])
    seat_i, rel_i = pf.index("seat"), pf.index("relation")
    other = (players[:, seat_i] > 0) & (players[:, seat_i] != me)
    if mode in ("peace", "truce", "all") and not other.any():   # the rival is not listed yet: list it
        empty = np.flatnonzero(players[:, seat_i] <= 0)
        if len(empty):
            players[empty[0], seat_i] = me % 2 + 1
            players[empty[0], rel_i] = 0
            other = (players[:, seat_i] > 0) & (players[:, seat_i] != me)
    modes = ("peace", "truce", "units", "terrain", "tech") if mode == "all" else (mode,)
    for m in modes:
        if m == "peace" and (mode != "all" or rng.random() < 0.3):
            players[other, rel_i] = ab.RELATION_PEACE
        elif m == "truce" and (mode != "all" or rng.random() < 0.3):
            players[other, rel_i] = 3
        elif m == "units":
            n = int(rng.integers(1, 30))
            t = rng.choice(121, size=n, replace=False)
            foe = me % 2 + 1
            tiles[ix["unit_kind"], t] = rng.choice(_KINDS, size=n)
            tiles[ix["unit_owner"], t] = np.where(rng.random(n) < 0.5, me, foe)
            tiles[ix["unit_moved"], t] = rng.random(n) < 0.3
            tiles[ix["unit_attacked"], t] = rng.random(n) < 0.2
            tiles[ix["unit_health"], t] = rng.integers(1, 41, size=n)
            tiles[ix["unit_veteran"], t] = rng.random(n) < 0.3
            tiles[ix["explored"], t[rng.random(n) < 0.8]] = 1
        elif m == "terrain":
            for plane, val, p in (("road", 1, 0.2), ("city_wall", 1, 0.3), ("improvement", 8, 0.04),
                                  ("terrain", 4, 0.08), ("terrain", 5, 0.08), ("terrain", 8, 0.04),
                                  ("terrain", 1, 0.08), ("terrain", 2, 0.05), ("explored", 1, 0.2)):
                hit = rng.random(121) < p
                tiles[ix[plane], hit] = val
        elif m == "tech":
            for tid in (20, 18, 12):
                if rng.random() < 0.5:
                    free = np.flatnonzero(tech < 0)
                    if len(free):
                        tech[free[0]] = tid
                else:
                    tech[tech == tid] = -1
    turn = SimpleNamespace(**{k: v for k, v in vars(st.turn).items() if not k.startswith("_")})
    turn.tiles, turn.players, turn.tech = tiles, players, tech
    from tools.batched.pbx_m5e import State
    return State(turn, ab.translate(turn, st.te), st.te)


def synthetic(samples, per_mode: int = 400, seed: int = 0, G: int = 64) -> dict:
    """vec vs legacy (outputs and reach masks) on perturbed copies of `samples`, in ticks of G states."""
    K, V, H = _imports()
    from pol_env.Tribes.py import polybots_env as pe

    names = pe.engine_names(pe.import_engine())
    rng = np.random.default_rng(seed)
    tally = H.Tally()
    K.reset_stats()
    for k in V.COVER:
        V.COVER[k] = 0
    units = us_units = us_lethal = 0
    per = {}
    for mode in ("peace", "truce", "units", "terrain", "tech", "all"):
        states = [perturb(samples[int(i)][0], rng, mode) for i in rng.integers(0, len(samples), size=per_mode)]
        per[mode] = len(states)
        for a in range(0, len(states), G):
            chunk = states[a:a + G]
            tick = H.make_tick(chunk)
            sel = np.arange(len(chunk))
            planes, scalars, legal, _ = H.run_kernel(GROUP, "vec", tick, chunk, sel, [None] * len(chunk), names)
            for j, st in enumerate(chunk):
                ref = H.legacy_group(GROUP, st, None)
                where = f"synthetic {mode} #{a + j}"
                tally.cmp(GROUP, "planes", ref["planes"], planes[j], where)
                tally.cmp(GROUP, "scalars", ref["scalars"], scalars[j], where)
                tally.cmp(GROUP, "legal", ref["legal"], legal[j], where)
                tally.count(GROUP, decisions=1, rows=len(st.rows))
            units += check_reach(chunk, tally, lambda q: f"synthetic {mode} #{a + q}")
            us = check_unit_safety(chunk, tally, lambda q: f"synthetic {mode} #{a + q}")
            us_units += us["units"]
            us_lethal += us["lethal"]
    H._fold_stats(tally, (GROUP,))
    out = tally.summary()
    out.update(states=per, reach_units=units, cover=dict(V.COVER),
               exposed_units={"units": us_units, "lethal_not_exempt": us_lethal})
    return out


# --- the BLAS residue model -----------------------------------------------------------------------------------------

def blas_model(max_n: int = 300, extra=(511, 512, 513, 700)) -> dict:
    """For every N in 1..max_n (and `extra`), every column and every distance pair (d, s) in 0..10: the legacy
    `_LEGAL_MAP @ x` features 13 and 14 after clip / round(6) (and the sign of zero) equal the kernel's model."""
    K, V, H = _imports()
    from pol_env.Tribes.py.polybots_extra import threat as TH

    bad, checked = [], 0
    ds = np.arange(11)
    D, S = np.meshgrid(ds, ds, indexing="ij")
    D, S = D.reshape(-1), S.reshape(-1)
    for n in list(range(1, max_n + 1)) + list(extra):
        p13, p14 = V._residue_pattern(n)
        for d, s in zip(D.tolist(), S.tolist()):
            # the legacy expressions (gathers from a [21, 121] array): the operand's layout matters to the BLAS
            flat = np.zeros((TH._N_ROWS, 121), np.float32)
            flat[19, 0], flat[19, 1], flat[20, 0], flat[20, 1] = s, d, d, s
            pa = np.zeros((n, 4), np.int64)
            pa[:, 0], pa[:, 2] = 1, 1
            fs, fd = flat[:, pa[:, 1]], flat[:, pa[:, 2]]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                col = TH._LEGAL_MAP @ np.concatenate((fs, fd, pa[None, :, 3].astype(np.float32)))
            for f, pat, dd, ss in ((13, p13, d, s), (14, p14, s, d)):
                want = np.clip(col[f], -1.0, 1.0).round(6)
                got = np.clip(V._third_feature(np.full(n, dd, np.float32), np.full(n, ss, np.float32), pat),
                              -1.0, 1.0).round(6)
                checked += n
                if want.tobytes() != got.tobytes():
                    bad.append((n, f, d, s))
    return {"ok": not bad, "checked": checked, "bad": bad[:20], "n_max": max_n}


# --- benchmark ------------------------------------------------------------------------------------------------------

def bench(samples, Gs=(1, 64, 1024), repeats: int = 5, legacy_slots: int = 256) -> dict:
    """us per learner row: the legacy compute alone (translate done beforehand) and the vec kernel through its
    Kernel call (writing the obs slices and legal columns) at G slots per call, best of `repeats`."""
    K, V, H = _imports()
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py import polybots_extra as pbx
    from pol_env.Tribes.py.polybots_extra import threat as TH

    names = pe.engine_names(pe.import_engine())
    rng = np.random.default_rng(0)
    r = {}
    best = None
    for _ in range(repeats):
        idx = rng.integers(0, len(samples), size=legacy_slots)
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for i in idx.tolist():
                st = samples[i][0]
                TH.compute(pbx.Ctx(turn=st.turn, tr=st.tr, turns_ended=st.te, memory=None))
        dt = (time.perf_counter() - t0) / legacy_slots
        best = dt if best is None else min(best, dt)
    r["legacy_compute_us"] = round(best * 1e6, 1)
    # unit_safety.exposed_units: legacy per state vs exposed_units_batch
    from pol_env.Tribes.py.batched.kernels import unit_safety as VU
    from tools import unit_safety as US
    best = None
    for _ in range(repeats):
        idx = rng.integers(0, len(samples), size=legacy_slots)
        t0 = time.perf_counter()
        for i in idx.tolist():
            US.exposed_units(samples[i][0].turn)
        dt = (time.perf_counter() - t0) / legacy_slots
        best = dt if best is None else min(best, dt)
    r["exposed_legacy_us"] = round(best * 1e6, 1)
    for G in Gs:
        idx = rng.integers(0, len(samples), size=G)
        tick = H.make_tick([samples[i][0] for i in idx])
        best = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            VU.exposed_units_batch(tick, np.arange(G), names=names)
            dt = time.perf_counter() - t0
            best = dt if best is None else min(best, dt)
        r[f"exposed_vec_G{G}_us"] = round(best / G * 1e6, 2)
    kern = K.KernelSet.from_flag("pbx.threat=vec").get("pbx.threat")
    for G in Gs:
        idx = rng.integers(0, len(samples), size=G)
        states = [samples[i][0] for i in idx]
        tick = H.make_tick(states)
        sel = np.arange(G)
        csr = H.make_csr(states, sel)
        best = None
        for _ in range(repeats):
            out = K.KernelOut.for_selection(G, sel, obs=np.zeros((G, 22423), np.float32),
                                            feats=np.zeros((len(csr.raw_row), 161), np.float32))
            ctx = K.TickContext(tick=tick, legal=csr, extras={"engine_names": names})
            t0 = time.perf_counter()
            kern(ctx, sel, out)
            dt = time.perf_counter() - t0
            best = dt if best is None else min(best, dt)
        r[f"vec_G{G}_us"] = round(best / G * 1e6, 2)
        r[f"rows_per_slot_G{G}"] = round(len(csr.raw_row) / G, 1)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("golden", "fuzz", "hygiene", "synthetic", "blas", "bench"))
    ap.add_argument("--traces", nargs="*", default=[str(SMOKE)])
    ap.add_argument("--decisions", type=int, default=2000)
    ap.add_argument("--seed0", type=int, default=70000)
    ap.add_argument("--G", type=int, default=48)
    ap.add_argument("--samples", type=int, default=600)
    ap.add_argument("--reach-every", type=int, default=1)
    ap.add_argument("--max-turn", type=int, default=30)
    ap.add_argument("--max-game-decisions", type=int, default=500)
    ap.add_argument("--max-n", type=int, default=300)
    ap.add_argument("--source", choices=("fuzz", "golden"), default="fuzz")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    K, V, H = _imports()
    if args.mode == "golden":
        res = golden(args.traces)
    elif args.mode == "fuzz":
        res = fuzz(args.decisions, args.seed0, args.G, reach_every=args.reach_every, progress=True,
                   max_turn=args.max_turn, max_game_decisions=args.max_game_decisions)
    elif args.mode == "blas":
        res = blas_model(args.max_n)
    else:
        if args.source == "golden":
            samples = H.golden_samples(args.traces, groups=())
            src = {"traces": args.traces, "states": len(samples)}
        else:
            f = fuzz(max(args.samples * 12, 480), args.seed0, args.G, reach_every=0, collect=args.samples)
            samples = f.pop("samples")
            src = {k: f[k] for k in ("seeds", "pairs", "champion")}
        if args.mode == "hygiene":
            res = H.hygiene(samples, groups=(GROUP,))
        elif args.mode == "synthetic":
            res = synthetic(samples, per_mode=args.samples)
        else:
            res = bench(samples)
        res["source"] = src
    s = json.dumps(res, indent=1, default=str)
    print(s)
    if args.json:
        Path(args.json).write_text(s)
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
