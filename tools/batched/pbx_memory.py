"""Parity harness and benchmark of the M5g memory bank and the stateful pbx kernels (batched-pipeline plan,
section 4 M5g; docs/batched-pipeline/m5g-memory.md).

The bank (`kernels/pbx/memory_bank.MemoryBank`) replaces the seat memory dicts. Every check runs the four stateful
groups' vec kernels (`pbx.memory`, `pbx.territory`, `pbx.opponent`, `pbx.terrain`) through the frozen contract
(`KernelSet.run`, `KernelOut`, `LegalCSR`) with `ctx.extras["pbx_bank"]` and `ctx.role`, and compares

- each group's obs plane slice, obs scalar slice and legal columns with the legacy group's `compute` on the slot's
  own legacy memory dict (np.array_equal plus a bitwise check), and
- the memory digest of every (role, slot) observed, after every observation point: `MemoryBank.digest` (the bank
  exported to the legacy dict format, hashed with tools/batched/traces.digest) against the legacy dict's digest,
  the whole seat memory and each group (and, on golden traces, against the digests the legacy env recorded).

Modes:
  golden    every attach point of the golden traces (both roles), replayed in ticks across the traces (one bank slot
            per trace, role = the attach role); explicit `observe` on even ticks, the kernels' own observation on odd
  fuzz      live engine games in one EngineBatch (lockstep, one decision per slot per tick), both seats with memory
            (role = seat - 1), random / rush / champion seats, data seeds >= 30000; every 10th tick also without memory
  hygiene   embedding (1 slot of a G=1024 bank/tick == G=1), permutation, subset, ragged legal counts (0, 1, 512),
            all four groups, outputs and digests
  bench     microseconds per learner row, legacy (`compute` per slot) vs vec (observe + kernel) at G in {1, 64, 1024}

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python tools/batched/pbx_memory.py fuzz \\
        --decisions 100000 --seed0 70000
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
from typing import Dict, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.batched import pbx_m5e as H  # noqa: E402

GROUPS = ("memory", "territory", "opponent", "terrain")
SMOKE = H.SMOKE
FALLBACK_CEILING = 0.001


def _imports():
    from pol_env.Tribes.py.batched import kernels as K
    from pol_env.Tribes.py.batched.kernels.pbx import m5e_common as C
    from pol_env.Tribes.py.batched.kernels.pbx import memory_bank as MB
    from pol_env.Tribes.py.batched.kernels.pbx import memory, opponent, terrain, territory  # noqa: F401
    return K, C, MB


def _flag(impl: Dict[str, str]) -> str:
    return ",".join(f"pbx.{g}={impl.get(g, 'vec')}" for g in GROUPS)


def run_groups(tick, states, sel, bank, roles_G, names, groups=GROUPS, kset=None, observe=False):
    """Run the groups' kernels (bank mode) on `sel`; returns {group: (planes, scalars, legal list)}."""
    K, C, MB = _imports()
    import importlib

    sel = np.asarray(sel, np.int64)
    G = len(tick.scalars)
    csr = H.make_csr(states, sel)
    kset = kset or K.KernelSet.from_flag(_flag({}))
    ctx = K.TickContext(tick=tick, legal=csr, role=np.asarray(roles_G, np.int64),
                        extras={"pbx_bank": bank, "turns_ended": [states[i].te for i in range(G)],
                                "engine_names": names})
    if observe and bank is not None:
        bank.observe(ctx, sel)
    res = {}
    for g in groups:
        m = importlib.import_module(f"pol_env.Tribes.py.polybots_extra.{g}")
        out = K.KernelOut.for_selection(G, sel, obs=np.full((len(sel), 22423), np.nan, np.float32),
                                        feats=np.full((len(csr.raw_row), 161), np.nan, np.float32))
        kset.run(f"pbx.{g}", ctx, sel, out)
        ps, ss, ls = C.group_slices(g)
        planes = out.obs[:, ps].reshape(len(sel), len(m.PLANES), 11, 11)
        legal = [out.feats[csr.offsets[k]:csr.offsets[k + 1], ls] for k in range(len(sel))]
        res[g] = (planes, out.obs[:, ss], legal)
    return res


def legacy_all(st, root, groups=GROUPS) -> dict:
    return {g: H.legacy_group(g, st, root) for g in groups}


def _cmp(tally, g, res_g, k, ref, where, tag=""):
    tally.cmp(g, tag + "planes", ref["planes"], res_g[0][k], where)
    tally.cmp(g, tag + "scalars", ref["scalars"], res_g[1][k], where)
    tally.cmp(g, tag + "legal", ref["legal"], res_g[2][k], where)


def _digests(tally, bank, r, slot, want_whole: bytes, want_groups, where):
    whole, groups = bank.digest(r, slot)
    tally.digest("bank", want_whole, whole, where)
    for g, w, got in zip(GROUPS, want_groups, groups):
        tally.digest(g, w, got, where)


def _fold(tally):
    from pol_env.Tribes.py.batched import kernels as K

    for g in GROUPS:
        s = K.STATS.get(f"pbx.{g}")
        if s:
            t = tally._g(g)
            t["fallback"] += int(s["fallback"])
            t["slots"] += int(s["slots"])


def _cover():
    import importlib

    out = {g: dict(importlib.import_module(f"pol_env.Tribes.py.batched.kernels.pbx.{g}").COVER) for g in GROUPS}
    out["bank"] = dict(importlib.import_module("pol_env.Tribes.py.batched.kernels.pbx.memory_bank").COVER)
    return out


def _reset_cover():
    import importlib

    for g in GROUPS + ("memory_bank",):
        c = importlib.import_module(f"pol_env.Tribes.py.batched.kernels.pbx.{g}").COVER
        for k in c:
            c[k] = 0


# --- golden traces ----------------------------------------------------------------------------------------------

def golden(trace_dirs: Sequence, impl: Optional[Dict[str, str]] = None, check_live: bool = True,
           observe_every: int = 2) -> dict:
    K, C, MB = _imports()
    from tools import arena_bot as ab
    from tools.batched import traces as T
    from tools.batched.replay_parity import TurnCache, _pbx_slices

    traces = [t for d in trace_dirs for t in T.iter_traces(d)]
    names = traces[0].names()
    K.reset_stats()
    _reset_cover()
    tally = H.Tally()
    kset = K.KernelSet.from_flag(_flag(impl or {}))
    caches = [TurnCache(t) for t in traces]
    n_pts = [len(t["a_state"]) for t in traces]
    G = len(traces)
    bank = MB.MemoryBank(G, roles=2)
    leg = {(i, r): {} for i in range(G) for r in (0, 1)}
    slices = {g: _pbx_slices(g) for g in GROUPS}
    last = [None] * G
    for k in range(max(n_pts)):
        live = [i for i in range(G) if k < n_pts[i]]
        roles = np.full(G, -1, np.int64)
        states = []
        for i in range(G):
            if k < n_pts[i]:
                tr = traces[i]
                s, role, te = int(tr["a_state"][k]), int(tr["a_role"][k]), int(tr["a_turns"][k])
                turn = caches[i].turn(s)
                last[i] = H.State(turn, ab.translate(turn, te), te)
                roles[i] = role
            states.append(last[i])
        tick = H.make_tick(states)
        sel = np.array(live, np.int64)
        res = run_groups(tick, states, sel, bank, roles, names, kset=kset,
                         observe=bool(observe_every) and k % observe_every == 0)
        for j, i in enumerate(live):
            tr, r, st = traces[i], int(roles[i]), states[i]
            where = tr.where(attach=k, role=r)
            inv = {int(v): q for q, v in enumerate(st.tr.arena_index)}
            ref_live = legacy_all(st, leg[(i, r)]) if check_live else None
            for g in GROUPS:
                ps, ss, ls = slices[g]
                rec = {"planes": tr.sparse_vec("a_planes", k, 123 * 121).reshape(123, 11, 11)[ps],
                       "scalars": tr["a_scalars"][k][ss],
                       "legal": tr.csr("a_legal", k)[:, ls][[inv[int(v)] for v in st.rows]] if len(st.rows)
                       else np.zeros((0, ls.stop - ls.start), np.float32)}
                _cmp(tally, g, res[g], j, rec, where)
                if check_live:
                    _cmp(tally, g, res[g], j, ref_live[g], where, "live_")
                tally.count(g, decisions=1, rows=len(st.rows))
            _digests(tally, bank, r, i, bytes(tr["a_digest"][k]),
                     [bytes(tr["a_group_digest"][k][q]) for q in range(len(GROUPS))], where)
            if check_live:
                dg, groups = T.memory_digest(leg[(i, r)])
                _digests(tally, bank, r, i, dg, groups, where + " live")
    _fold(tally)
    out = tally.summary()
    out.update(traces=G, attach_points=int(sum(n_pts)), cover=_cover(), kernels=kset.flag())
    return out


# --- live fuzz --------------------------------------------------------------------------------------------------

def fuzz(decisions: int, seed0: int = 70000, G: int = 48, max_game_decisions: int = 500, max_turn: int = 30,
         nomem_every: int = 10, observe_every: int = 2, champion: Optional[bool] = None, progress: bool = False,
         collect: int = 0, max_turn_choices=None) -> dict:
    """Live lockstep games, both seats with memory (role = seat - 1); legacy per slot (own dicts) vs the bank.
    `max_turn_choices`: per game, the turn limit is drawn from these (longer games reach more ghosts / losses)."""
    K, C, MB = _imports()
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.batched.engine_batch import EngineBatch
    from tools import arena_bot as ab
    from tools.batched import traces as T

    H.check_seed(seed0)
    if champion is None:
        champion = bool(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"))
    pairs = [p for p in H.PAIRS if champion or "champion" not in p]
    champ_policy = None
    if champion:
        from tools.kevinz_bot.champion import ChampionPolicy, ChampionSeat
        champ_policy = ChampionPolicy()
    eb = EngineBatch(G, 1)
    names = pe.engine_names(eb.ef)
    rng = np.random.default_rng(seed0)
    K.reset_stats()
    _reset_cover()
    tally = H.Tally()
    kset = K.KernelSet.from_flag(_flag({}))
    bank = MB.MemoryBank(G, roles=2)
    next_seed = [seed0]
    games = [None] * G
    samples = []
    pair_counts: Dict[str, int] = {}
    seat_counts = {1: 0, 2: 0}
    turns = tuple(max_turn_choices or (max_turn,))

    def new_game(slot):
        seed = H.check_seed(next_seed[0])
        next_seed[0] += 1
        pair = pairs[int(rng.integers(len(pairs)))]
        tribes = [H.TRIBE_BARDUR if p == "champion" else int(rng.integers(2, 18)) for p in pair]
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
                       "rng": np.random.default_rng(seed), "leg": {1: {}, 2: {}},
                       "max_turn": int(turns[int(rng.integers(len(turns)))])}
        bank.reset([slot])
        pair_counts["/".join(pair)] = pair_counts.get("/".join(pair), 0) + 1

    for slot in range(G):
        new_game(slot)
    done = tick_no = 0
    t0 = time.perf_counter()
    turn_col = names["scalar_fields"].index("turn")
    while done < decisions:
        tick = eb.fetch()
        status = np.asarray(tick.status)
        for slot in range(G):
            gm = games[slot]
            if (status[slot] != pe.STATUS_PLAYING or gm["n"] >= max_game_decisions
                    or int(tick.scalars[slot][turn_col]) > gm["max_turn"]):
                new_game(slot)
        tick = eb.fetch()
        states = []
        for slot in range(G):
            turn = C.slot_turn(tick, slot, names)
            mover = int(turn.scalars[0])
            states.append(H.State(turn, ab.translate(turn, games[slot]["te"][mover]), games[slot]["te"][mover]))
        sel = np.arange(G)
        movers = [int(st.turn.scalars[0]) for st in states]
        roles = np.array([m - 1 for m in movers], np.int64)
        if collect and len(samples) < collect and tick_no % 3 == 0:
            for slot in range(0, G, 4):
                samples.append((states[slot], copy.deepcopy(games[slot]["leg"][movers[slot]])))
        res = run_groups(tick, states, sel, bank, roles, names, kset=kset,
                         observe=bool(observe_every) and tick_no % observe_every == 0)
        for s in range(G):
            gm = games[s]
            root = gm["leg"][movers[s]]
            ref = legacy_all(states[s], root)
            where = f"seed {gm['seed']} pair {gm['pair']} decision {gm['n']} seat {movers[s]}"
            for g in GROUPS:
                _cmp(tally, g, res[g], s, ref[g], where)
                tally.count(g, decisions=1, rows=len(states[s].rows))
            dg, groups = T.memory_digest(root)
            _digests(tally, bank, int(roles[s]), s, dg, groups, where)
        if nomem_every and tick_no % nomem_every == 0:
            res = run_groups(tick, states, sel, bank, np.full(G, -1, np.int64), names, kset=kset)
            for s in range(G):
                ref = legacy_all(states[s], None)
                for g in GROUPS:
                    _cmp(tally, g, res[g], s, ref[g], f"seed {games[s]['seed']} no memory", "nomem_")
        rows = np.full(G, -1, np.int64)
        kinds = []
        for s in range(G):
            gm, st = games[s], states[s]
            pol = gm["seats"][movers[s]]
            if pol == "random":
                idx = H._attack_random(st.turn, gm["rng"])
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
        if progress and tick_no % 100 == 0:
            print(f"[fuzz {seed0}] {done} decisions, {time.perf_counter() - t0:.0f} s, ok={tally.ok}", flush=True)
    _fold(tally)
    out = tally.summary()
    out.update(decisions=done, games=next_seed[0] - seed0, seeds=[seed0, next_seed[0] - 1], pairs=pair_counts,
               seat_decisions=seat_counts, champion=champion, G=G, seconds=round(time.perf_counter() - t0, 1),
               cover=_cover())
    if collect:
        out["samples"] = samples
    return out


# --- batch hygiene ----------------------------------------------------------------------------------------------

def _bank_run(states, mems, sel=None, G_bank=None, roles=None):
    """Run all groups on `states` with each mems[i] (a legacy root dict snapshot, or None) imported into bank slot
    i (role 0); returns (results, bank)."""
    K, C, MB = _imports()
    from pol_env.Tribes.py import polybots_env as pe

    names = pe.engine_names(pe.import_engine())
    G = len(states)
    bank = MB.MemoryBank(G if G_bank is None else G_bank, roles=2)
    rl = np.full(G, -1, np.int64)
    for i, m in enumerate(mems):
        if m is not None:
            r = 0 if roles is None else int(roles[i])
            bank.import_root(r, i, copy.deepcopy(m))
            rl[i] = r
    tick = H.make_tick(states)
    sel = np.arange(G) if sel is None else np.asarray(sel, np.int64)
    return run_groups(tick, states, sel, bank, rl, names), bank, rl


def hygiene(samples, G_big: int = 1024, seed: int = 0) -> dict:
    from tools.batched import traces as T

    rng = np.random.default_rng(seed)
    tally = H.Tally()
    _reset_cover()
    n = len(samples)
    ref = []
    for i in range(n):
        st, mem = samples[i]
        res, bank, _ = _bank_run([st], [mem])
        root = copy.deepcopy(mem)
        leg = legacy_all(st, root)
        for g in GROUPS:
            _cmp(tally, g, res[g], 0, leg[g], f"sample {i}", "g1_vs_legacy_")
            tally.count(g, decisions=1, rows=len(st.rows))
        dg, groups = T.memory_digest(root)
        _digests(tally, bank, 0, 0, dg, groups, f"sample {i}")
        ref.append(({g: (res[g][0][0], res[g][1][0], res[g][2][0]) for g in GROUPS}, bank.digest(0, 0)))

    def check(tag, res, bank, k, i, slot, role):
        for g in GROUPS:
            want = {"planes": ref[i][0][g][0], "scalars": ref[i][0][g][1], "legal": ref[i][0][g][2]}
            _cmp(tally, g, res[g], k, want, f"{tag} sample {i}", tag + "_")
        whole, groups = ref[i][1]
        _digests(tally, bank, role, slot, whole, groups, f"{tag} sample {i}")

    # embedding: one selected slot of a G_big tick / bank (other slots: other states, half with memories, unselected)
    for i in rng.choice(n, size=min(n, 24), replace=False).tolist():
        st, mem = samples[i]
        pos = int(rng.integers(G_big))
        others = rng.integers(0, n, size=G_big)
        states = [samples[int(j)][0] for j in others]
        mems = [samples[int(j)][1] if q % 2 else None for q, j in enumerate(others)]
        states[pos], mems[pos] = st, mem
        roles = rng.integers(0, 2, size=G_big)
        roles[pos] = 1
        res, bank, _ = _bank_run(states, mems, sel=[pos], roles=roles)
        check("embed", res, bank, 0, i, pos, 1)
    # permutation of one tick holding every sample, and a subset
    perm = rng.permutation(n)
    res, bank, _ = _bank_run([samples[i][0] for i in perm], [samples[i][1] for i in perm])
    for k, i in enumerate(perm.tolist()):
        check("perm", res, bank, k, i, k, 0)
    sub = np.sort(rng.choice(n, size=max(1, n // 3), replace=False))
    res, bank, _ = _bank_run([s for s, _ in samples], [m for _, m in samples], sel=sub)
    for k, i in enumerate(sub.tolist()):
        check("subset", res, bank, k, i, i, 0)
    # ragged: 0, 1, 512 rows (the slot's rows repeated) in one tick
    picks = [i for i in rng.choice(n, size=min(n, 15), replace=False).tolist() if len(samples[i][0].rows)]
    rag, mems, expect = [], [], []
    for q, i in enumerate(picks):
        st, mem = samples[i]
        rows = st.rows[:0] if q % 3 == 0 else st.rows[:1] if q % 3 == 1 else np.resize(st.rows, 512)
        s2 = H.State(st.turn, st.tr, st.te, rows)
        rag.append(s2)
        mems.append(mem)
        root = copy.deepcopy(mem)
        expect.append((legacy_all(s2, root), T.memory_digest(root)))
    if rag:
        res, bank, _ = _bank_run(rag, mems)
        for k, (leg, (dg, groups)) in enumerate(expect):
            for g in GROUPS:
                _cmp(tally, g, res[g], k, leg[g], f"ragged {k}", "ragged_")
            _digests(tally, bank, 0, k, dg, groups, f"ragged {k}")
    out = tally.summary()
    out.update(samples=n, ragged=len(rag), cover=_cover(),
               zero_enemy_samples=int(sum(1 for st, _ in samples if not H._has_enemy(st))),
               max_rows=int(max(len(st.rows) for st, _ in samples)),
               ghost_samples=int(sum(1 for _, m in samples if m.get("memory") and m["memory"]["ghosts"])),
               max_ghosts=int(max((len(m["memory"]["ghosts"]) for _, m in samples if m.get("memory")), default=0)))
    return out


# --- synthetic memory states (branch coverage the short fuzz games rarely reach) ----------------------------------

def _near_count(mask: np.ndarray, r: int) -> np.ndarray:
    p = np.pad(mask.astype(np.int32), r)
    n = mask.shape[0]
    return sum(p[i:i + n, j:j + n] for i in range(2 * r + 1) for j in range(2 * r + 1))


def mutate(st, mem, rng):
    """A legacy root memory dict for `st` whose memory group was perturbed: the previous view (moves, losses, enemy
    arrivals / departures near the clouds, damage, retaliation kills, peace, captures), 1-16 ghosts, damage in C or
    Fortran layout with up to 8 damaged units, death / seen turns, former cities, and the other groups' state (temple
    turns, a territory turn shift, a game turn that went back). Returns (root, mode) or None."""
    from pol_env.Tribes.py.polybots_extra import memory as M

    root = copy.deepcopy(mem)
    legacy_all(st, root)                    # now root["memory"]["prev"] is this view
    sm = root["memory"]
    t = int(st.te)
    mode = "boundary" if (t >= 1 and rng.random() < 0.5) else "within"
    if mode == "boundary":
        sm["turn"] = t - 1
    sm["turn_obj"] = None
    pv = sm["prev"]
    snap = object.__new__(M._Snap)
    for k in M._Snap.__slots__:
        v = getattr(pv, k)
        setattr(snap, k, np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
    me = int(st.turn.scalars[0])
    enemy_seat = 3 - me
    ex = snap.explored
    flat = lambda m: np.flatnonzero(m.reshape(-1))  # noqa: E731
    xy = lambda k: (k // 11, k % 11)  # noqa: E731
    own_t, empty_t = flat(snap.own), flat(ex & (snap.kind == 0))
    # moves of own units (prev at another empty tile): arrived / own_lost / damage transfer
    moved_from = []
    for _ in range(int(rng.integers(0, 3))):
        if len(own_t) and len(empty_t):
            a, b = int(rng.choice(own_t)), int(rng.choice(empty_t))
            moved_from.append(b)
            for f in ("kind", "owner", "hp", "kills", "vet"):
                getattr(snap, f)[xy(b)] = getattr(snap, f)[xy(a)]
            snap.kind[xy(a)] = 0
            snap.owner[xy(a)] = 0
    # an extra own unit in prev (a loss)
    if rng.random() < 0.4 and len(empty_t):
        b = int(rng.choice(empty_t))
        snap.kind[xy(b)], snap.owner[xy(b)], snap.hp[xy(b)] = 1, me, 10
    # enemies in prev that are gone now (vacated / killed), preferably next to the clouds
    fog = ~ex
    near_fog = flat(ex & (snap.kind == 0) & (_near_count(fog, 2) > 0)) if fog.any() else empty_t
    for _ in range(int(rng.integers(0, 5))):
        pool = near_fog if len(near_fog) else empty_t
        if len(pool):
            b = int(rng.choice(pool))
            snap.kind[xy(b)], snap.owner[xy(b)], snap.hp[xy(b)] = int(rng.choice([1, 2, 3, 4, 5, 6, 38, 41])), \
                enemy_seat, 10
    # enemies now that were not in prev (moved to / sighted)
    en_t = flat(snap.enemy)
    for k in en_t[rng.random(len(en_t)) < 0.4]:
        snap.kind[xy(int(k))] = 0
        snap.owner[xy(int(k))] = 0
    # damage and retaliation on own units still in place
    own_t = flat((snap.kind > 0) & (snap.owner == me) & ex)
    for k in own_t[rng.random(len(own_t)) < 0.5]:
        snap.hp[xy(int(k))] += int(rng.integers(1, 9))
        if rng.random() < 0.3:
            snap.kills[xy(int(k))] = max(0, int(snap.kills[xy(int(k))]) - 1)
    # cities changing hands
    city_t = flat(snap.city)
    for k in city_t[rng.random(len(city_t)) < 0.3]:
        x = xy(int(k))
        if snap.tile_owner[x] == me:
            snap.tile_owner[x] = enemy_seat
        else:
            snap.tile_owner[x] = me
            if rng.random() < 0.5:
                snap.city[x] = False      # a village then
    snap.peace = bool(rng.random() < 0.2) or snap.peace
    unit = ex & (snap.kind > 0)
    snap.own = unit & (snap.owner == me)
    snap.enemy = unit & (snap.owner > 0) & (snap.owner != me)
    snap.n_own, snap.n_enemy = int(snap.own.sum()), int(snap.enemy.sum())
    sm["prev"] = snap
    # ghosts
    gh = []
    for _ in range(M.MAX_GHOSTS if rng.random() < 0.25 else int(rng.integers(0, M.MAX_GHOSTS + 1))):
        gh.append((int(rng.integers(11)), int(rng.integers(11)), int(rng.integers(1, 4)), int(t - rng.integers(0, 5))))
    if gh or rng.random() < 0.5:
        sm["ghosts"] = gh
    # damage since our last turn (C or Fortran layout)
    dmg = np.zeros((11, 11), np.float32)
    cur_own = flat(np.asarray(pv.own))
    pick = cur_own[rng.random(len(cur_own)) < 0.6][:8]
    for k in pick:
        dmg[xy(int(k))] = np.float32(rng.integers(1, 15) / rng.choice([10.0, 15.0, 20.0, 25.0, 3.0]))
    for k in moved_from:            # a damaged unit that moved this turn (its damage goes with it)
        if rng.random() < 0.7:
            dmg[xy(int(k))] = np.float32(rng.integers(1, 9) / 10.0)
    since = dict(sm["since"])
    since["own_damage"] = np.asfortranarray(dmg) if rng.random() < 0.5 else dmg
    sm["since"] = since
    for key in ("seen_turn", "own_death_turn", "enemy_death_turn"):
        a = np.array(sm[key], copy=True)
        a.reshape(-1)[rng.integers(0, 121, size=6)] = t - rng.integers(0, 13, size=6)
        sm[key] = a
    fc = np.array(sm["former_city"], copy=True)
    fc.reshape(-1)[rng.integers(0, 121, size=2)] = True
    sm["former_city"] = fc
    for k in ("own_lost", "enemy_killed", "cities_taken"):
        sm[k] = int(sm[k]) + int(rng.integers(0, 4))
    if rng.random() < 0.3:
        sm["last_kill"] = t - int(rng.integers(0, 25))
    # the other groups
    tm = root.setdefault("terrain", {})
    seen = dict(tm.get("temple_seen", {}))
    for k in rng.integers(0, 121, size=int(rng.integers(0, 4))):
        seen[int(k)] = int(tm.get("last_turn", t)) - int(rng.integers(0, 12))
    tm["temple_seen"] = seen
    if rng.random() < 0.15:
        tm["last_turn"] = int(tm.get("last_turn", 0)) + 3          # the game turn went back
    tt = root.setdefault("territory", {})
    if "te" in tt and rng.random() < 0.5:
        tt["te"] = int(tt["te"]) - 1
        tt["cur"] = tuple(int(v) + int(rng.integers(-3, 4)) for v in tt["cur"])
    elif "te" in tt and rng.random() < 0.15:
        tt["te"] = int(tt["te"]) + 3                                # a dict reused for a new game: cleared
    if rng.random() < 0.05:
        sm["turn"] = t + 2                                          # the memory group starts afresh
        mode = "reused"
    return root, mode


def with_temples(st, rng):
    """A copy of a real state with 1-4 explored tiles turned into temples (improvements 17-20), owned by either
    seat or nobody: the temple-level path, which short games rarely reach."""
    from types import SimpleNamespace
    from tools import arena_bot as ab

    names = list(st.turn.names["tile_planes"])
    tiles = np.array(st.turn.tiles, copy=True)
    ex = np.flatnonzero(tiles[names.index("explored")] == 1)
    if not len(ex):
        return st
    pick = rng.choice(ex, size=min(len(ex), int(rng.integers(1, 5))), replace=False)
    tiles[names.index("improvement"), pick] = rng.integers(17, 21, size=len(pick))
    me = int(st.turn.scalars[0])
    tiles[names.index("owner"), pick] = rng.choice([0, me, 3 - me], size=len(pick))
    turn = SimpleNamespace(**{k: v for k, v in vars(st.turn).items() if not k.startswith("_")})
    turn.tiles = tiles
    return H.State(turn, ab.translate(turn, st.te), st.te)


def synthetic(samples, per_sample: int = 2, seed: int = 0) -> dict:
    """Bank vs legacy on mutated memory states (`mutate`), all groups, outputs and digests."""
    from tools.batched import traces as T

    rng = np.random.default_rng(seed)
    tally = H.Tally()
    _reset_cover()
    states, roots, modes = [], [], {}
    for st0, mem in samples:
        for _ in range(per_sample):
            st = with_temples(st0, rng) if rng.random() < 0.3 else st0
            if rng.random() < 0.1:   # the "9 cities" extreme: ten owned cities ruling their own tiles
                st = H.many_cities(st, 10, int(rng.integers(1 << 30))) or st
                modes["ten_cities"] = modes.get("ten_cities", 0) + 1
            r = mutate(st, mem, rng)
            if r is None:
                continue
            states.append(st)
            roots.append(r[0])
            modes[r[1]] = modes.get(r[1], 0) + 1
    expect = []
    for st, root in zip(states, roots):
        rc = copy.deepcopy(root)
        expect.append((legacy_all(st, rc), T.memory_digest(rc)))
    res, bank, _ = _bank_run(states, roots)
    for k, (leg, (dg, groups)) in enumerate(expect):
        for g in GROUPS:
            _cmp(tally, g, res[g], k, leg[g], f"synthetic {k}", "syn_")
            tally.count(g, decisions=1, rows=len(states[k].rows))
        _digests(tally, bank, 0, k, dg, groups, f"synthetic {k}")
    out = tally.summary()
    out.update(states=len(states), modes=modes, cover=_cover())
    return out


# --- legacy fallback path -----------------------------------------------------------------------------------------

def fallback_golden(trace_dirs: Sequence, group: str) -> dict:
    """The group's vec kernel refuses every second selected slot (before touching the bank); the legacy kernel redoes
    them through export / compute / import. Outputs and digests must stay equal."""
    K, C, MB = _imports()
    import importlib

    mod = importlib.import_module(f"pol_env.Tribes.py.batched.kernels.pbx.{group}")
    orig = mod.compute_batch

    def refuse_odd(inp):
        inp.ok[1::2] = False
        return orig(inp)

    K._REGISTRY[(f"pbx.{group}", "vec")] = lambda: C.VecGroupKernel(group, refuse_odd)
    try:
        return golden(trace_dirs)
    finally:
        C.register_group(group, orig)


# --- benchmark --------------------------------------------------------------------------------------------------

def bench(samples, Gs=(1, 64, 1024), repeats: int = 5, legacy_slots: int = 256) -> dict:
    """us per learner row. legacy: the group's `compute` on a translated turn with the slot's dict (per slot, so
    independent of G). vec: one call over G slots / G, with the bank already holding each slot's memory; "observe"
    is the bank update alone, "<group>" the kernel call including its observation (the first kernel of a tick that
    observes pays it), "read" the kernel on slots already observed this tick."""
    K, C, MB = _imports()
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py import polybots_extra as pbx
    import importlib

    names = pe.engine_names(pe.import_engine())
    rng = np.random.default_rng(0)
    res = {}
    for g in GROUPS:
        m = importlib.import_module(f"pol_env.Tribes.py.polybots_extra.{g}")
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
        res.setdefault(g, {})["legacy_us"] = round(best * 1e6, 1)
    kset = K.KernelSet.from_flag(_flag({}))
    for G in Gs:
        idx = rng.integers(0, len(samples), size=G)
        states = [samples[i][0] for i in idx]
        tick = H.make_tick(states)
        sel = np.arange(G)
        csr = H.make_csr(states, sel)
        roles = np.zeros(G, np.int64)
        times: Dict[str, list] = {}
        for _ in range(repeats):
            bank = MB.MemoryBank(G, roles=2)
            for k, i in enumerate(idx.tolist()):
                bank.import_root(0, k, copy.deepcopy(samples[i][1]))
            snap = copy.deepcopy(bank.__dict__)

            def ctx_():
                return K.TickContext(tick=tick, legal=csr, role=roles,
                                     extras={"pbx_bank": bank, "turns_ended": [s.te for s in states],
                                             "engine_names": names})

            def out_():
                return K.KernelOut.for_selection(G, sel, obs=np.zeros((G, 22423), np.float32),
                                                 feats=np.zeros((len(csr.raw_row), 161), np.float32))
            # observe alone
            t0 = time.perf_counter()
            bank.observe(ctx_(), sel)
            times.setdefault("observe", []).append(time.perf_counter() - t0)
            for g in GROUPS:   # read (already observed)
                kern = kset.get(f"pbx.{g}")
                o = out_()
                t0 = time.perf_counter()
                kern(ctx_(), sel, o)
                times.setdefault(f"{g}_read", []).append(time.perf_counter() - t0)
            for g in GROUPS:   # observe + read of one group, from the same starting state
                bank.__dict__.update(copy.deepcopy(snap))
                bank.forget_ticks()
                kern = kset.get(f"pbx.{g}")
                o = out_()
                t0 = time.perf_counter()
                kern(ctx_(), sel, o)
                times.setdefault(f"{g}_vec", []).append(time.perf_counter() - t0)
        for key, v in times.items():
            grp, _, what = key.partition("_")
            dest = res.setdefault(grp if grp in GROUPS else "all", {})
            dest[f"{what or key}_G{G}_us"] = round(min(v) / G * 1e6, 2)
        res.setdefault("all", {})[f"rows_per_slot_G{G}"] = round(len(csr.raw_row) / G, 1)
    return res


def golden_samples(trace_dirs: Sequence) -> list:
    """(State, root memory snapshot before the call) for every attach point of the traces."""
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
                st = H.State(turn, ab.translate(turn, te), te)
                out.append((st, copy.deepcopy(mem[role])))
                legacy_all(st, mem[role])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("golden", "fuzz", "hygiene", "bench", "fallback", "synthetic"))
    ap.add_argument("--traces", nargs="*", default=[str(SMOKE)])
    ap.add_argument("--decisions", type=int, default=2000)
    ap.add_argument("--seed0", type=int, default=70000)
    ap.add_argument("--G", type=int, default=48)
    ap.add_argument("--max-turn", type=int, nargs="*", default=[30])
    ap.add_argument("--samples", type=int, default=600)
    ap.add_argument("--source", choices=("fuzz", "golden"), default="fuzz")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    if args.mode == "golden":
        res = golden(args.traces)
    elif args.mode == "fallback":
        res = {g: fallback_golden(args.traces, g) for g in GROUPS}
        res = {"ok": all(r["ok"] for r in res.values()),
               "groups": {g: {k: r[k] for k in ("ok", "groups", "first")} for g, r in res.items()}}
    elif args.mode == "fuzz":
        res = fuzz(args.decisions, args.seed0, args.G, progress=True, max_turn_choices=args.max_turn)
    else:
        if args.source == "golden":
            samples = golden_samples(args.traces)
            src = {"traces": args.traces, "states": len(samples)}
        else:
            f = fuzz(max(args.samples * 12, 480), args.seed0, args.G, collect=args.samples, nomem_every=0,
                     max_turn_choices=args.max_turn)
            samples = f.pop("samples")
            src = {k: f[k] for k in ("seeds", "pairs", "champion", "ok")}
        if args.mode == "hygiene":
            res = hygiene(samples)
        elif args.mode == "synthetic":
            res = synthetic(samples, per_sample=3, seed=args.seed0)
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
