"""Parity harness and benchmark of the M5e vec kernels `pbx.terrain`, `pbx.territory`, `pbx.opponent`
(batched-pipeline plan, section 4 M5; docs/batched-pipeline/m5e-f6.md).

Every check runs the kernel through the frozen contract (`KernelSet.run`, `KernelOut`, `LegalCSR`) and compares
the obs slices and legal columns it wrote with the legacy group's `compute` (np.array_equal, plus a bitwise check),
and the group's memory digest after every call with the legacy one.

  golden    every attach point of the committed golden traces (both roles), replayed in ticks across all traces at
            once (one slot per trace), each (trace, role) with its own memory dict; compared with the recorded
            legacy arrays and memory digests, and with the live legacy code
  fuzz      live engine games in one EngineBatch (lockstep, one decision per playing slot per tick), both seats,
            random / rush / champion seats (champion needs KEVINZ_CHAMPION_WEIGHTS), data seeds >= 30000; legacy per
            slot vs vec on all playing slots; every 10th tick also without memory
  hygiene   embedding (1 slot of G=1024 == G=1), permutation, subset, ragged legal counts (0, 1, 512)
  bench     microseconds per learner row (one slot's call), legacy vs vec, at G in {1, 64, 1024}

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python tools/batched/pbx_m5e.py fuzz \\
        --decisions 40000 --seed0 31000
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GROUPS = ("terrain", "territory", "opponent")
MIN_SEED = 30000


def _imports():
    from pol_env.Tribes.py.batched import kernels as K
    from pol_env.Tribes.py.batched.kernels.pbx import m5e_common as C
    from pol_env.Tribes.py.batched.kernels.pbx import opponent, terrain, territory  # noqa: F401 (registers)
    return K, C


def check_seed(seed: int) -> int:
    seed = int(seed)
    if seed < MIN_SEED or 20000 <= seed < 30000:
        raise ValueError(f"seed {seed}: data seeds >= {MIN_SEED} only")
    return seed


# --- one state (a slot's raw arrays) and ticks built from many -----------------------------------------------------

class State:
    """One decision: the mover's raw arrays, its translation's engine rows, turns_ended, and (for comparisons) the
    turn object the legacy code reads."""
    __slots__ = ("turn", "tr", "te", "rows")

    def __init__(self, turn, tr, te: int, rows: Optional[np.ndarray] = None):
        self.turn, self.tr, self.te = turn, tr, int(te)
        self.rows = np.asarray(tr.arena_index, np.int64) if rows is None else np.asarray(rows, np.int64)


def make_tick(states: Sequence[State]):
    from pol_env.Tribes.py.batched.engine_batch import TickArrays

    G = len(states)
    off = np.zeros(G + 1, np.int64)
    off[1:] = np.cumsum([len(s.turn.moves) for s in states])
    moves = np.concatenate([np.asarray(s.turn.moves, np.int32).reshape(-1, 6) for s in states]) if G else \
        np.zeros((0, 6), np.int32)
    prev = np.concatenate([np.asarray(s.turn.previews, np.int16).reshape(-1, 4) for s in states]) if G else \
        np.zeros((0, 4), np.int16)
    return TickArrays(tiles=np.stack([s.turn.tiles for s in states]).astype(np.int16),
                      scalars=np.stack([s.turn.scalars for s in states]).astype(np.int32),
                      players=np.stack([s.turn.players for s in states]).astype(np.int64),
                      tech=np.stack([s.turn.tech for s in states]).astype(np.int16),
                      moves_off=off, moves=moves, previews=prev, status=np.zeros(G, np.uint8),
                      winner=np.zeros(G, np.int32))


def make_csr(states: Sequence[State], sel: np.ndarray):
    """LegalCSR over output rows (= positions in sel): each slot's rows (State.rows, engine move rows)."""
    from pol_env.Tribes.py.batched.kernels import LegalCSR

    rows = [states[int(s)].rows for s in sel]
    off = np.zeros(len(sel) + 1, np.int64)
    off[1:] = np.cumsum([len(r) for r in rows])
    raw = np.concatenate(rows).astype(np.int32) if len(sel) and off[-1] else np.zeros(0, np.int32)
    R = int(off[-1])
    return LegalCSR(offsets=off, gid=np.zeros(R, np.int32), type_idx=np.zeros(R, np.int16), raw_row=raw,
                    ok=np.ones(len(sel), bool))


def run_kernel(group: str, impl: str, tick, states, sel, memory, names, kset=None):
    """Run pbx.<group> (impl) on `sel` through KernelSet.run; returns (planes [g,C,11,11], scalars [g,S],
    legal per selected slot, ok)."""
    K, C = _imports()
    import importlib

    m = importlib.import_module(f"pol_env.Tribes.py.polybots_extra.{group}")
    sel = np.asarray(sel, np.int64)
    G = len(tick.scalars)
    csr = make_csr(states, sel)
    out = K.KernelOut.for_selection(G, sel, obs=np.full((len(sel), 22423), np.nan, np.float32),
                                    feats=np.full((len(csr.raw_row), 161), np.nan, np.float32))
    ctx = K.TickContext(tick=tick, legal=csr,
                        extras={"pbx_memory": memory, "turns_ended": [states[i].te for i in range(G)],
                                "engine_names": names})
    kset = kset or K.KernelSet.from_flag(f"pbx.{group}={impl}")
    ok = kset.run(f"pbx.{group}", ctx, sel, out)
    ps, ss, ls = C.group_slices(group)
    planes = out.obs[:, ps].reshape(len(sel), len(m.PLANES), 11, 11)
    scalars = out.obs[:, ss]
    legal = [out.feats[csr.offsets[k]:csr.offsets[k + 1], ls] for k in range(len(sel))]
    return planes, scalars, legal, ok


def legacy_group(group: str, st: State, memory) -> dict:
    from pol_env.Tribes.py import polybots_extra as pbx
    import importlib

    m = importlib.import_module(f"pol_env.Tribes.py.polybots_extra.{group}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = m.compute(pbx.Ctx(turn=st.turn, tr=st.tr, turns_ended=st.te, memory=memory))
    C = len(m.PLANES)
    inv = {int(v): k for k, v in enumerate(st.tr.arena_index)}
    lg = np.asarray(r.get("legal"), np.float32).reshape(len(st.tr.legal), len(m.LEGAL))
    return {"planes": np.asarray(r.get("planes", np.zeros((0, 11, 11))), np.float32).reshape(C, 11, 11),
            "scalars": np.asarray(r["scalars"], np.float32).reshape(-1),
            "legal": lg[[inv[int(v)] for v in st.rows]] if len(st.rows) else np.zeros((0, len(m.LEGAL)), np.float32)}


# --- comparison bookkeeping -------------------------------------------------------------------------------------

class Tally:
    def __init__(self):
        self.d: Dict[str, Dict[str, int]] = {}
        self.first: List[str] = []

    def _g(self, group):
        return self.d.setdefault(group, {"decisions": 0, "arrays": 0, "mismatch": 0, "bitwise_only": 0,
                                         "nonfinite": 0, "digest_checked": 0, "digest_mismatch": 0, "rows": 0,
                                         "fallback": 0, "slots": 0})

    def cmp(self, group, what, want, got, where=""):
        t = self._g(group)
        want, got = np.asarray(want), np.asarray(got)
        t["arrays"] += 1
        if not np.isfinite(got).all():
            t["nonfinite"] += 1
        if want.shape != got.shape or not np.array_equal(want, got):
            t["mismatch"] += 1
            if len(self.first) < 20:
                if want.shape == got.shape:
                    idx = np.argwhere(want != got)[:5].tolist()
                    self.first.append(f"{group}.{what} {where}: {len(np.argwhere(want != got))} differ, first "
                                      f"{idx} want {[want[tuple(i)] for i in idx]} got {[got[tuple(i)] for i in idx]}")
                else:
                    self.first.append(f"{group}.{what} {where}: shape {want.shape} != {got.shape}")
        elif want.astype(np.float32).tobytes() != got.astype(np.float32).tobytes():
            t["bitwise_only"] += 1

    def digest(self, group, want: bytes, got: bytes, where=""):
        t = self._g(group)
        t["digest_checked"] += 1
        if want != got:
            t["digest_mismatch"] += 1
            if len(self.first) < 20:
                self.first.append(f"{group} memory digest differs {where}")

    def count(self, group, decisions=0, rows=0):
        t = self._g(group)
        t["decisions"] += decisions
        t["rows"] += rows

    @property
    def ok(self) -> bool:
        return all(t["mismatch"] == 0 and t["nonfinite"] == 0 and t["digest_mismatch"] == 0
                   for t in self.d.values())

    def summary(self) -> dict:
        return {"ok": self.ok, "groups": self.d, "first": self.first}


def _cover(groups) -> dict:
    import importlib

    return {g: dict(importlib.import_module(f"pol_env.Tribes.py.batched.kernels.pbx.{g}").COVER) for g in groups}


def _reset_cover(groups):
    import importlib

    for g in groups:
        c = importlib.import_module(f"pol_env.Tribes.py.batched.kernels.pbx.{g}").COVER
        for k in c:
            c[k] = 0


def _fold_stats(tally: Tally, groups):
    from pol_env.Tribes.py.batched import kernels as K

    for g in groups:
        s = K.STATS.get(f"pbx.{g}")
        if s:
            t = tally._g(g)
            t["fallback"] += int(s["fallback"])
            t["slots"] += int(s["slots"])


# --- golden traces ----------------------------------------------------------------------------------------------

def golden(trace_dirs: Sequence, groups=GROUPS, check_live: bool = True) -> dict:
    """All attach points of the traces, replayed in lockstep ticks (one slot per trace)."""
    K, C = _imports()
    from tools import arena_bot as ab
    from tools.batched import traces as T
    from tools.batched.replay_parity import TurnCache, _pbx_slices

    traces = [t for d in trace_dirs for t in T.iter_traces(d)]
    names = traces[0].names()
    K.reset_stats()
    _reset_cover(groups)
    tally = Tally()
    caches = [TurnCache(t) for t in traces]
    n_pts = [len(t["a_state"]) for t in traces]
    vec_mem = {(i, r, g): {} for i in range(len(traces)) for r in (0, 1) for g in groups}
    leg_mem = {(i, r, g): {} for i in range(len(traces)) for r in (0, 1) for g in groups}
    slices = {g: _pbx_slices(g) for g in groups}
    for k in range(max(n_pts)):
        live = [i for i in range(len(traces)) if k < n_pts[i]]
        states, roles = [], []
        for i in live:
            tr = traces[i]
            s, role, te = int(tr["a_state"][k]), int(tr["a_role"][k]), int(tr["a_turns"][k])
            turn = caches[i].turn(s)
            states.append(State(turn, ab.translate(turn, te), te))
            roles.append(role)
        tick = make_tick(states)
        sel = np.arange(len(states))
        for g in groups:
            mem = [vec_mem[(i, r, g)] for i, r in zip(live, roles)]
            planes, scalars, legal, _ = run_kernel(g, "vec", tick, states, sel, mem, names)
            ps, ss, ls = slices[g]
            for j, i in enumerate(live):
                tr = traces[i]
                where = tr.where(attach=k, role=roles[j])
                rec_planes = tr.sparse_vec("a_planes", k, 123 * 121).reshape(123, 11, 11)[ps]
                tally.cmp(g, "planes", rec_planes, planes[j], where)
                tally.cmp(g, "scalars", tr["a_scalars"][k][ss], scalars[j], where)
                inv = {int(v): q for q, v in enumerate(states[j].tr.arena_index)}
                rec_legal = tr.csr("a_legal", k)[:, ls][[inv[int(v)] for v in states[j].rows]] \
                    if len(states[j].rows) else np.zeros((0, ls.stop - ls.start), np.float32)
                tally.cmp(g, "legal", rec_legal, legal[j], where)
                want = bytes(tr["a_group_digest"][k][T.MEMORY_GROUPS.index(g)])
                tally.digest(g, want, T.digest(mem[j].get(g)), where)
                if check_live:
                    lm = leg_mem[(i, roles[j], g)]
                    ref = legacy_group(g, states[j], lm)
                    tally.cmp(g, "live_planes", ref["planes"], planes[j], where)
                    tally.cmp(g, "live_scalars", ref["scalars"], scalars[j], where)
                    tally.cmp(g, "live_legal", ref["legal"], legal[j], where)
                    tally.digest(g, T.digest(lm.get(g)), T.digest(mem[j].get(g)), where)
                tally.count(g, decisions=1, rows=len(states[j].rows))
    _fold_stats(tally, groups)
    out = tally.summary()
    out.update(traces=len(traces), attach_points=int(sum(n_pts)), cover=_cover(groups))
    return out


# --- live fuzz --------------------------------------------------------------------------------------------------

PAIRS = (("random", "rush"), ("rush", "random"), ("champion", "random"), ("random", "champion"),
         ("rush", "champion"), ("champion", "rush"), ("random", "random"), ("rush", "rush"))
TRIBE_BARDUR = 4


def _attack_random(turn, rng):
    from pol_env.Tribes.py import polybots_env as pe

    kinds = pe.move_kinds(turn)
    attacks = [i for i, k in enumerate(kinds) if k in ("Attack", "Capture")]
    if attacks and rng.random() < 0.5:
        return int(rng.choice(attacks))
    if rng.random() < 0.08:
        return pe.end_turn_index(turn)
    return pe.random_move(turn, rng)


def fuzz(decisions: int, seed0: int = 31000, G: int = 48, groups=GROUPS, max_game_decisions: int = 500,
         max_turn: int = 30, nomem_every: int = 10, champion: Optional[bool] = None, progress: bool = False,
         collect: int = 0) -> dict:
    """Live lockstep games; legacy per slot vs vec on all playing slots. `collect` > 0 keeps that many (State,
    memory copy) samples for hygiene tests (returned under "samples", not JSON)."""
    K, C = _imports()
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.batched.engine_batch import EngineBatch
    from tools import arena_bot as ab
    from tools.batched import traces as T

    check_seed(seed0)
    if champion is None:
        champion = bool(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"))
    pairs = [p for p in PAIRS if champion or "champion" not in p]
    champ_policy = None
    if champion:
        from tools.kevinz_bot.champion import ChampionPolicy, ChampionSeat
        champ_policy = ChampionPolicy()
    eb = EngineBatch(G, 1)
    names = pe.engine_names(eb.ef)
    rng = np.random.default_rng(seed0)
    K.reset_stats()
    _reset_cover(groups)
    tally = Tally()
    next_seed = [seed0]
    games = [None] * G
    samples = []
    pair_counts: Dict[str, int] = {}
    seat_counts = {1: 0, 2: 0}

    def new_game(slot):
        seed = check_seed(next_seed[0])
        next_seed[0] += 1
        pair = pairs[int(rng.integers(len(pairs)))]
        tribes = [TRIBE_BARDUR if p == "champion" else int(rng.integers(2, 18)) for p in pair]
        if tribes[0] == tribes[1]:
            tribes[1 if pair[1] != "champion" else 0] = 10 if tribes[0] != 10 else 7
        eb.reset(np.array([slot]), np.array([seed]), [tribes], map=1, mode=pe.MODE_MIGHT, action_limit=3000)
        seats = {}
        for s, p in zip((1, 2), pair):
            if p == "champion":
                cs = ChampionSeat(policy=champ_policy)
                cs.reset(seed)
                seats[s] = cs
            else:
                seats[s] = p
        games[slot] = {"seed": seed, "pair": pair, "seats": seats, "te": {1: 0, 2: 0}, "n": 0,
                       "rng": np.random.default_rng(seed),
                       "vec": {1: {}, 2: {}}, "leg": {1: {}, 2: {}}}
        key = "/".join(pair)
        pair_counts[key] = pair_counts.get(key, 0) + 1

    for slot in range(G):
        new_game(slot)
    done = 0
    tick_no = 0
    t0 = time.perf_counter()
    while done < decisions:
        tick = eb.fetch()
        status = np.asarray(tick.status)
        turn_col = names["scalar_fields"].index("turn")
        for slot in range(G):
            gm = games[slot]
            if (status[slot] != pe.STATUS_PLAYING or gm["n"] >= max_game_decisions
                    or int(tick.scalars[slot][turn_col]) > max_turn):
                new_game(slot)
        tick = eb.fetch()
        states = []
        for slot in range(G):
            turn = C.slot_turn(tick, slot, names)
            mover = int(turn.scalars[0])
            te = games[slot]["te"][mover]
            states.append(State(turn, ab.translate(turn, te), te))
        sel = np.arange(G)
        movers = [int(st.turn.scalars[0]) for st in states]
        if collect and len(samples) < collect and tick_no % 3 == 0:
            for slot in range(0, G, 4):
                samples.append((states[slot], copy.deepcopy(games[slot]["vec"][movers[slot]])))
        for g in groups:
            mem = [games[s]["vec"][movers[s]] for s in range(G)]
            planes, scalars, legal, _ = run_kernel(g, "vec", tick, states, sel, mem, names)
            for s in range(G):
                lm = games[s]["leg"][movers[s]]
                ref = legacy_group(g, states[s], lm)
                where = f"seed {games[s]['seed']} pair {games[s]['pair']} decision {games[s]['n']} seat {movers[s]}"
                tally.cmp(g, "planes", ref["planes"], planes[s], where)
                tally.cmp(g, "scalars", ref["scalars"], scalars[s], where)
                tally.cmp(g, "legal", ref["legal"], legal[s], where)
                tally.digest(g, T.digest(lm.get(g)), T.digest(mem[s].get(g)), where)
                tally.count(g, decisions=1, rows=len(states[s].rows))
            if nomem_every and tick_no % nomem_every == 0:
                planes, scalars, legal, _ = run_kernel(g, "vec", tick, states, sel, [None] * G, names)
                for s in range(G):
                    ref = legacy_group(g, states[s], None)
                    where = f"seed {games[s]['seed']} no memory"
                    tally.cmp(g, "planes_nomem", ref["planes"], planes[s], where)
                    tally.cmp(g, "scalars_nomem", ref["scalars"], scalars[s], where)
                    tally.cmp(g, "legal_nomem", ref["legal"], legal[s], where)
        # moves
        rows = np.full(G, -1, np.int64)
        kinds = []
        for s in range(G):
            gm, st = games[s], states[s]
            pol = gm["seats"][movers[s]]
            if pol == "random":
                idx = _attack_random(st.turn, gm["rng"])
            elif pol == "rush":
                idx = pe.rush_move(st.turn, gm["rng"])
            else:
                idx = pol.move(st.turn, None, np.asarray(tick.progression())[s], np.asarray(tick.city_work())[s])
            rows[s] = idx
            kinds.append(pe.move_kind(st.turn, idx))
            seat_counts[movers[s]] += 1
        applied = eb.step(rows)
        for s in range(G):
            gm = games[s]
            gm["n"] += 1
            if int(applied[s]) != 1:
                raise RuntimeError(f"engine rejected a move in slot {s}")
            if kinds[s] == "EndTurn":
                gm["te"][movers[s]] += 1
        done += G
        tick_no += 1
        if progress and tick_no % 50 == 0:
            print(f"[fuzz {seed0}] {done} decisions, {time.perf_counter() - t0:.0f} s, ok={tally.ok}", flush=True)
    _fold_stats(tally, groups)
    out = tally.summary()
    out.update(decisions_per_group=done, games=next_seed[0] - seed0, seeds=[seed0, next_seed[0] - 1],
               pairs=pair_counts, seat_decisions=seat_counts, champion=champion, G=G,
               seconds=round(time.perf_counter() - t0, 1), cover=_cover(groups))
    if collect:
        out["samples"] = samples
    return out


# --- batch hygiene ----------------------------------------------------------------------------------------------

def _run_states(group, states, mems, sel=None, G_pad: int = 0, impl="vec"):
    """Run on `states` (sel defaults to all); G_pad > len(states) embeds them in a tick padded with copies."""
    from pol_env.Tribes.py import polybots_env as pe

    names = pe.engine_names(pe.import_engine())
    states = list(states)
    mems = list(mems)
    if G_pad > len(states):
        k = len(states)
        states = states + [states[i % k] for i in range(G_pad - k)]
        mems = mems + [None] * (G_pad - k)
    tick = make_tick(states)
    sel = np.arange(len(states)) if sel is None else np.asarray(sel)
    mem_sel = [None] * len(states)
    for i in sel:
        mem_sel[int(i)] = mems[int(i)]
    return run_kernel(group, impl, tick, states, sel, mem_sel, names)


def hygiene(samples, groups=GROUPS, G_big: int = 1024, seed: int = 0) -> dict:
    """samples: (State, memory snapshot) pairs. Every comparison is against G=1 vec on a fresh memory copy, which
    itself equals the legacy code (checked here too)."""
    rng = np.random.default_rng(seed)
    tally = Tally()
    _reset_cover(groups)
    n = len(samples)
    for g in groups:
        def single(i, rows=None):
            st, mem = samples[i]
            st2 = State(st.turn, st.tr, st.te, rows)
            m = copy.deepcopy(mem)
            r = _run_states(g, [st2], [m])
            return (r[0][0], r[1][0], r[2][0]), m

        ref = []
        for i in range(n):
            (p, s, l), m = single(i)
            leg = legacy_group(g, samples[i][0], copy.deepcopy(samples[i][1]))
            tally.cmp(g, "g1_vs_legacy_planes", leg["planes"], p)
            tally.cmp(g, "g1_vs_legacy_scalars", leg["scalars"], s)
            tally.cmp(g, "g1_vs_legacy_legal", leg["legal"], l)
            ref.append((p, s, l))
            tally.count(g, decisions=1, rows=len(l))
        # embedding: one slot of a G_big tick (the others copies, not selected)
        for i in rng.choice(n, size=min(n, 24), replace=False).tolist():
            st, mem = samples[i]
            others = [samples[int(j)][0] for j in rng.integers(0, n, size=G_big - 1)]
            pos = int(rng.integers(G_big))
            states = others[:pos] + [st] + others[pos:]
            mems = [None] * G_big
            mems[pos] = copy.deepcopy(mem)
            r = _run_states(g, states, mems, sel=[pos])
            tally.cmp(g, "embed_planes", ref[i][0], r[0][0])
            tally.cmp(g, "embed_scalars", ref[i][1], r[1][0])
            tally.cmp(g, "embed_legal", ref[i][2], r[2][0])
        # permutation and subset of one tick holding every sample
        states = [s for s, _ in samples]
        perm = rng.permutation(n)
        r = _run_states(g, [states[i] for i in perm], [copy.deepcopy(samples[i][1]) for i in perm])
        for k, i in enumerate(perm.tolist()):
            tally.cmp(g, "perm_planes", ref[i][0], r[0][k])
            tally.cmp(g, "perm_scalars", ref[i][1], r[1][k])
            tally.cmp(g, "perm_legal", ref[i][2], r[2][k])
        sub = np.sort(rng.choice(n, size=max(1, n // 3), replace=False))
        r = _run_states(g, states, [copy.deepcopy(m) for _, m in samples], sel=sub)
        for k, i in enumerate(sub.tolist()):
            tally.cmp(g, "subset_planes", ref[i][0], r[0][k])
            tally.cmp(g, "subset_scalars", ref[i][1], r[1][k])
            tally.cmp(g, "subset_legal", ref[i][2], r[2][k])
        # ragged: 0 rows, 1 row, 512 rows (the slot's rows repeated) in one tick
        picks = rng.choice(n, size=min(n, 12), replace=False).tolist()
        rag_states, expect = [], []
        for q, i in enumerate(picks):
            st = samples[i][0]
            full = st.rows
            if len(full) == 0:
                continue
            kind = q % 3
            rows = full[:0] if kind == 0 else full[:1] if kind == 1 else np.resize(full, 512)
            rag_states.append(State(st.turn, st.tr, st.te, rows))
            leg = legacy_group(g, State(st.turn, st.tr, st.te, rows), copy.deepcopy(samples[i][1]))
            expect.append((leg, copy.deepcopy(samples[i][1])))
        r = _run_states(g, rag_states, [m for _, m in expect])
        for k, (leg, _) in enumerate(expect):
            tally.cmp(g, "ragged_planes", leg["planes"], r[0][k])
            tally.cmp(g, "ragged_scalars", leg["scalars"], r[1][k])
            tally.cmp(g, "ragged_legal", leg["legal"], r[2][k])
        # synthetic extreme: ten owned cities (each ruling its own tile, one our capital) written into real states
        cities = [many_cities(samples[i][0], 10, seed + q) for q, i in enumerate(picks[:6])]
        cities = [c for c in cities if c is not None]
        if cities:
            mems = [copy.deepcopy(samples[i][1]) for i in picks[:len(cities)]]
            expect = [legacy_group(g, st, copy.deepcopy(m)) for st, m in zip(cities, mems)]
            r = _run_states(g, cities, mems)
            for k, leg in enumerate(expect):
                tally.cmp(g, "cities_planes", leg["planes"], r[0][k])
                tally.cmp(g, "cities_scalars", leg["scalars"], r[1][k])
                tally.cmp(g, "cities_legal", leg["legal"], r[2][k])
            tally.count(g, decisions=len(cities))
        # synthetic: no capital (territory's reference falls back to own territory, own units, the board centre)
        nocap = [no_capital(samples[i][0], lvl) for i in picks[:9] for lvl in (1, 2, 3)]
        mems = [copy.deepcopy(samples[i][1]) for i in picks[:9] for _ in (1, 2, 3)]
        expect = [legacy_group(g, st, copy.deepcopy(m)) for st, m in zip(nocap, mems)]
        r = _run_states(g, nocap, mems)
        for k, leg in enumerate(expect):
            tally.cmp(g, "nocap_planes", leg["planes"], r[0][k])
            tally.cmp(g, "nocap_scalars", leg["scalars"], r[1][k])
            tally.cmp(g, "nocap_legal", leg["legal"], r[2][k])
        tally.count(g, decisions=len(nocap))
    out = tally.summary()
    out["samples"] = n
    out["synthetic_city_states"] = len(cities) if groups else 0
    out["cover"] = _cover(groups)
    out["zero_enemy_samples"] = int(sum(1 for st, _ in samples if not _has_enemy(st)))
    out["max_rows"] = int(max(len(st.rows) for st, _ in samples))
    out["max_own_cities"] = int(max(_own_cities(st) for st, _ in samples))
    return out


def many_cities(st: State, n: int, seed: int) -> Optional[State]:
    """A copy of a real state with `n` explored land tiles turned into cities we own, each ruling its own tile (the
    first one our capital): the '9 cities' ragged extreme, which 20-turn games do not reach. None if the state has
    too few explored land tiles."""
    from types import SimpleNamespace
    from tools import arena_bot as ab

    names = list(st.turn.names["tile_planes"])
    tiles = np.array(st.turn.tiles, copy=True)
    me = int(st.turn.scalars[0])
    ix = {k: names.index(k) for k in ("explored", "terrain", "improvement", "owner", "ruling_city", "capital_of",
                                       "improvement_level")}
    land = np.flatnonzero((tiles[ix["explored"]] == 1) & np.isin(tiles[ix["terrain"]], (3, 5)))
    if len(land) < n:
        return None
    pick = np.random.default_rng(seed).choice(land, size=n, replace=False)
    tiles[ix["improvement"], pick] = ab.IMPROVEMENT_CITY
    tiles[ix["owner"], pick] = me
    tiles[ix["ruling_city"], pick] = pick
    tiles[ix["improvement_level"], pick] = 1
    tiles[ix["capital_of"], pick] = 0
    tiles[ix["capital_of"], pick[0]] = me
    turn = SimpleNamespace(**{k: v for k, v in vars(st.turn).items() if not k.startswith("_")})
    turn.tiles = tiles
    return State(turn, ab.translate(turn, st.te), st.te)


def no_capital(st: State, level: int) -> State:
    """A copy of a real state without our capital (level 1), also without our territory (2), also without our units
    (3): the reference-tile fallbacks of territory.py, which games that end when a capital falls never reach."""
    from types import SimpleNamespace
    from tools import arena_bot as ab

    names = list(st.turn.names["tile_planes"])
    tiles = np.array(st.turn.tiles, copy=True)
    me = int(st.turn.scalars[0])
    cap = names.index("capital_of")
    tiles[cap][tiles[cap] == me] = 0
    if level >= 2:
        own = names.index("owner")
        tiles[own][tiles[own] == me] = 0
    if level >= 3:
        uo, uk = names.index("unit_owner"), names.index("unit_kind")
        mine = tiles[uo] == me
        tiles[uk][mine] = 0
        tiles[uo][mine] = 0
    turn = SimpleNamespace(**{k: v for k, v in vars(st.turn).items() if not k.startswith("_")})
    turn.tiles = tiles
    return State(turn, ab.translate(turn, st.te), st.te)


def _has_enemy(st: State) -> bool:
    names = list(st.turn.names["tile_planes"])
    t = np.asarray(st.turn.tiles)
    me = int(st.turn.scalars[0])
    ex = t[names.index("explored")] == 1
    own_ = t[names.index("owner")]
    uo = t[names.index("unit_owner")]
    return bool((ex & (((own_ > 0) & (own_ != me)) | ((uo > 0) & (uo != me)))).any())


def _own_cities(st: State) -> int:
    from tools import arena_bot as ab

    p = ab.planes(st.turn)
    me = int(st.turn.scalars[0])
    return int(np.count_nonzero(ab.city_grid_mask(p) & (p["owner"] == me) & (p["explored"] == 1)))


# --- benchmark --------------------------------------------------------------------------------------------------

def bench(samples, groups=GROUPS, Gs=(1, 64, 1024), repeats: int = 5, legacy_slots: int = 256) -> dict:
    """us per learner row (one slot's kernel call incl. writing its outputs) of legacy and vec, at G slots per call.
    The legacy kernel runs per slot, so its cost per row does not depend on G (measured on `legacy_slots` slots;
    it includes arena_bot.translate, which the legacy env pays once per decision for all groups, so the table also
    gives the group's compute alone)."""
    K, C = _imports()
    from pol_env.Tribes.py import polybots_env as pe
    import importlib

    names = pe.engine_names(pe.import_engine())
    rng = np.random.default_rng(0)
    res = {}
    for g in groups:
        m = importlib.import_module(f"pol_env.Tribes.py.polybots_extra.{g}")
        r = {}
        # legacy compute alone (translate done beforehand, as the env shares it across groups); best of `repeats`
        from pol_env.Tribes.py import polybots_extra as pbx
        best = None
        for _ in range(repeats):
            idx = rng.integers(0, len(samples), size=legacy_slots)
            mems = [copy.deepcopy(samples[i][1]) for i in idx]
            t0 = time.perf_counter()
            for k, i in enumerate(idx.tolist()):
                st = samples[i][0]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    m.compute(pbx.Ctx(turn=st.turn, tr=st.tr, turns_ended=st.te, memory=mems[k]))
            dt = (time.perf_counter() - t0) / legacy_slots
            best = dt if best is None else min(best, dt)
        r["legacy_compute_us"] = round(best * 1e6, 1)
        for G in Gs:
            idx = rng.integers(0, len(samples), size=G)
            states = [samples[i][0] for i in idx]
            tick = make_tick(states)
            sel = np.arange(G)
            best = None
            for _ in range(repeats):
                mems = [copy.deepcopy(samples[i][1]) for i in idx]
                csr = make_csr(states, sel)
                out = K.KernelOut.for_selection(G, sel, obs=np.zeros((G, 22423), np.float32),
                                                feats=np.zeros((len(csr.raw_row), 161), np.float32))
                ctx = K.TickContext(tick=tick, legal=csr, extras={"pbx_memory": mems,
                                                                  "turns_ended": [s.te for s in states],
                                                                  "engine_names": names})
                kern = K.KernelSet.from_flag(f"pbx.{g}=vec").get(f"pbx.{g}")
                t0 = time.perf_counter()
                kern(ctx, sel, out)
                dt = time.perf_counter() - t0
                best = dt if best is None else min(best, dt)
            r[f"vec_G{G}_us"] = round(best / G * 1e6, 2)
            r[f"rows_per_slot_G{G}"] = round(len(make_csr(states, sel).raw_row) / G, 1)
        res[g] = r
    return res


# --- unittest mixin (pol_env/Tribes/py/tests/test_batched_pbx_<group>.py) -------------------------------------------

FALLBACK_CEILING = 0.001
SMOKE = REPO_ROOT / "pol_env/Tribes/py/tests/data/batched/smoke"


class PbxKernelTestMixin:
    """Gates of one M5e group (set GROUP). Fuzz size: POLYVISION_PBX_FUZZ_DECISIONS (default 1536 per run here;
    the committed record of the >= 100k run is in docs/batched-pipeline/m5e-f6.md)."""

    GROUP = ""

    def _ok(self, res, min_decisions=1):
        t = res["groups"][self.GROUP]
        self.assertTrue(res["ok"], json.dumps({k: v for k, v in res.items() if k != "samples"}, default=str)[:4000])
        self.assertGreaterEqual(t["decisions"], min_decisions)
        self.assertEqual(t["nonfinite"], 0)
        if t.get("slots"):
            self.assertLessEqual(t["fallback"] / t["slots"], FALLBACK_CEILING)
        return t

    def test_registered(self):
        K, _ = _imports()
        ks = K.KernelSet.from_flag(f"pbx.{self.GROUP}=vec")
        self.assertEqual(ks.get(f"pbx.{self.GROUP}").impl, "vec")
        self.assertEqual(K.KernelSet.from_flag("all=legacy").choice[f"pbx.{self.GROUP}"], "legacy")
        self.assertTrue(K.registered(f"pbx.{self.GROUP}", "legacy"))

    def test_golden_traces(self):
        dirs = [str(SMOKE)] + [d for d in os.environ.get("POLYVISION_BATCHED_TRACES", "").split(",") if d]
        res = golden(dirs, groups=(self.GROUP,))
        t = self._ok(res, min_decisions=700)
        self.assertEqual(t["digest_mismatch"], 0)
        self.assertEqual(t["fallback"], 0)

    def test_fuzz_live(self):
        n = int(os.environ.get("POLYVISION_PBX_FUZZ_DECISIONS", "1536"))
        res = fuzz(n, seed0=int(os.environ.get("POLYVISION_PBX_FUZZ_SEED", "33000")), G=48, groups=(self.GROUP,))
        self._ok(res, min_decisions=n)
        self.assertGreater(res["seat_decisions"][1], 0)
        self.assertGreater(res["seat_decisions"][2], 0)

    def test_batch_hygiene(self):
        f = fuzz(1200, seed0=34000, G=48, groups=(self.GROUP,), collect=80, nomem_every=0)
        res = hygiene(f["samples"], groups=(self.GROUP,), G_big=1024)
        self._ok(res, min_decisions=60)
        self.assertGreater(res["zero_enemy_samples"], 0)

    def test_legacy_fallback_path(self):
        """Slots the vec kernel refuses are redone by the legacy kernel, counted, and their memory is updated once."""
        K, C = _imports()
        import importlib

        mod = importlib.import_module(f"pol_env.Tribes.py.batched.kernels.pbx.{self.GROUP}")
        orig = mod.compute_batch

        def refuse_odd(inp):
            inp.ok[1::2] = False      # as an input check would: before any memory is touched
            return orig(inp)

        K._REGISTRY[(f"pbx.{self.GROUP}", "vec")] = lambda: C.VecGroupKernel(self.GROUP, refuse_odd)
        try:
            res = golden([str(SMOKE)], groups=(self.GROUP,))
        finally:
            C.register_group(self.GROUP, orig)
        t = res["groups"][self.GROUP]
        self.assertTrue(res["ok"], res["first"][:3])
        self.assertGreater(t["fallback"], 0)
        self.assertEqual(t["digest_mismatch"], 0)


def golden_samples(trace_dirs: Sequence, groups=GROUPS) -> list:
    """(State, memory snapshot before the call) for every attach point of the traces (the memory replayed in order
    with the legacy code), for hygiene / bench on recorded mid-game states."""
    from tools import arena_bot as ab
    from tools.batched import traces as T
    from tools.batched.replay_parity import TurnCache

    out = []
    for d in trace_dirs:
        for tr in T.iter_traces(d):
            cache = TurnCache(tr)
            mem = {0: {}, 1: {}}
            for k in range(len(tr["a_state"])):
                s, role, te = int(tr["a_state"][k]), int(tr["a_role"][k]), int(tr["a_turns"][k])
                turn = cache.turn(s)
                st = State(turn, ab.translate(turn, te), te)
                out.append((st, copy.deepcopy(mem[role])))
                for g in groups:
                    legacy_group(g, st, mem[role])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("golden", "fuzz", "hygiene", "bench"))
    ap.add_argument("--traces", nargs="*", default=[str(REPO_ROOT / "pol_env/Tribes/py/tests/data/batched/smoke")])
    ap.add_argument("--decisions", type=int, default=2000)
    ap.add_argument("--seed0", type=int, default=31000)
    ap.add_argument("--G", type=int, default=48)
    ap.add_argument("--samples", type=int, default=600)
    ap.add_argument("--json", default=None)
    ap.add_argument("--source", choices=("fuzz", "golden"), default="fuzz", help="hygiene / bench states")
    args = ap.parse_args(argv)
    if args.mode == "golden":
        res = golden(args.traces)
    elif args.mode == "fuzz":
        res = fuzz(args.decisions, args.seed0, args.G, progress=True)
    elif args.source == "golden":
        samples = golden_samples(args.traces)
        res = hygiene(samples) if args.mode == "hygiene" else bench(samples)
        res["source"] = {"traces": args.traces, "states": len(samples)}
    else:
        f = fuzz(max(args.samples * 12, 480), args.seed0, args.G, collect=args.samples, nomem_every=0)
        samples = f.pop("samples")
        res = hygiene(samples) if args.mode == "hygiene" else bench(samples)
        res["source"] = {k: f[k] for k in ("seeds", "pairs", "champion")}
    s = json.dumps(res, indent=1, default=str)
    print(s)
    if args.json:
        Path(args.json).write_text(s)
    return 0 if (not isinstance(res, dict) or res.get("ok", True)) else 1


if __name__ == "__main__":
    sys.exit(main())
