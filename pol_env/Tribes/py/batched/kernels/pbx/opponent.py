"""`pbx.opponent` vec kernel (plan M5e): polybots_extra/opponent.py for many slots at once.

Array code over the selected slots: the players-table reads (own / enemy row, scores, relation, tribes), contact,
the tech evidence bits (unit kinds, passengers, terrain under enemy units, improvements and roads on enemy
territory: a uint64 OR-reduction per slot), the own tech count, the inferred enemy tech one-hot and the
`research_enemy_has` legal column.

The sticky state (`memory["opponent"]`: first contact and its turn, the last listed tribe, the accumulated
evidence, the tiles that were ever ours, roads seen off enemy land) stays the legacy bookkeeping, run per slot on
the slot's own memory dict with the legacy code's exact steps (M5g replaces it with a memory bank). The tree
closure is the legacy `close_bits` (memoised by (evidence, tribe)); scores go through `math.log1p` / `math.tanh`
(memoised) exactly as the legacy code calls them, so no numpy transcendental can differ by an ulp.

A slot whose memory holds an `ours` grid of another shape (a dict reused across board sizes) is `ok=False`: the
legacy code clears and recomputes it.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from pol_env.Tribes.py import polybots_extra as _pbx  # noqa: F401  (package import before the group module)
from pol_env.Tribes.py.batched import spec
from pol_env.Tribes.py.batched.kernels.pbx import m5e_common as C
from pol_env.Tribes.py.polybots_extra import opponent as O

GROUP = "opponent"
N, SIZE = C.N, C.SIZE
_SI = O._SI
_S = len(O.SCALARS)
_TRANSPOSE = spec.TRANSPOSE            # [x][y] flat (x*11+y) -> engine tile
_U64 = np.uint64
_ENEMY_TECH_AID = np.array(O._ENEMY_TECH_ARENA, np.int64)
_N_ENEMY_TECH = len(_ENEMY_TECH_AID)
# Research option (arena tech id) -> the arena id its tech_type maps back to (-1 / 0: never credited)
_RESEARCH_AID = np.full(64, -1, np.int64)
for _opt, _name in O.ab.TECH_TO_OURS.items():
    if _name != "DIPLOMACY" and 0 <= _opt < 64:
        _RESEARCH_AID[_opt] = O._OURS_TO_ARENA.get(_name, -1)
_ROADS_BIT = _U64(1) << _U64(O.T_ROADS)
COVER = {"slots": 0, "met": 0, "listed": 0, "special_enemy_tribe": 0, "road_evidence": 0, "known_nonzero": 0,
         "research_hits": 0, "memory": 0, "peace": 0}


@lru_cache(maxsize=1 << 16)
def _close(evidence: int, tribe: int) -> int:
    return O.close_bits(evidence, tribe)


@lru_cache(maxsize=1 << 16)
def _log1p(v: int) -> float:
    return math.log1p(v)


@lru_cache(maxsize=1 << 16)
def _lead(own: int, enemy: int) -> float:
    return math.tanh((own - enemy) / O.SCORE_LEAD_SCALE)


def _fresh_mem():
    return {"contact": False, "contact_turn": -1, "tribe": -1, "evidence": 0,
            "ours": np.zeros((SIZE, SIZE), dtype=bool), "road_other": np.zeros((SIZE, SIZE), dtype=bool)}


def _first_row(mask: np.ndarray):
    has = mask.any(axis=1)
    return has, np.argmax(mask, axis=1)


def compute_batch(inp: C.PbxInputs):
    g = inp.g
    ok = inp.ok.copy()
    ar = np.arange(g)
    me = inp.me
    pf = inp.tb.pf
    pl = inp.players.astype(np.int64)
    seat, tribe_col = pl[:, :, pf["seat"]], pl[:, :, pf["tribe"]]
    has_own, own_i = _first_row(seat == me[:, None])
    has_enemy, en_i = _first_row((seat > 0) & (seat != me[:, None]))
    enemy_seat = np.where(has_enemy, seat[ar, en_i], 3 - me)
    tribe_now = np.where(has_enemy, tribe_col[ar, en_i], -1)

    # planes in [x][y] flat order (the memory grids' layout)
    def P(name):
        return inp.plane(name)[:, _TRANSPOSE].astype(np.int64)

    explored = inp.plane("explored")[:, _TRANSPOSE] == 1
    owner, kind, uo = P("owner"), P("unit_kind"), P("unit_owner")
    contact_now = has_enemy | (explored & (((owner > 0) & (owner != me[:, None]))
                                           | ((kind > 0) & (uo > 0) & (uo != me[:, None])))).any(axis=1)
    es = enemy_seat[:, None]
    road = P("road")
    imp = P("improvement")

    # evidence that does not depend on memory: enemy units, passengers, the terrain they stand on
    units = explored & (kind > 0) & (uo == es)
    ub = (O.UNIT_BITS[np.clip(kind, 0, O._TABLE - 1)] | O.UNIT_BITS[np.clip(P("unit_passenger"), 0, O._TABLE - 1)]
          | O.TERRAIN_BITS[np.clip(P("terrain"), 0, O._TABLE - 1)])
    unit_bits = np.bitwise_or.reduce(np.where(units, ub, _U64(0)), axis=1)

    # sticky memory: ours / road_other updated in place (legacy order), then read back as exclusion masks
    ours_now = explored & (owner == me[:, None])
    road_now = explored & (road > 0) & (owner != es)
    has_mem = np.array([isinstance(m, dict) for m in inp.memory], bool) & ok
    excl = np.zeros((g, N), bool)
    rexcl = np.zeros((g, N), bool)
    mems = [None] * g
    for i in np.flatnonzero(has_mem).tolist():
        root = inp.memory[i]
        mem = root.get("opponent")
        if mem is None:
            mem = root.setdefault("opponent", _fresh_mem())
        elif mem["ours"].shape != (SIZE, SIZE):
            ok[i] = False
            has_mem[i] = False
            continue
        mem["ours"] |= ours_now[i].reshape(SIZE, SIZE)
        mem["road_other"] |= road_now[i].reshape(SIZE, SIZE)
        excl[i] = mem["ours"].reshape(-1)
        rexcl[i] = mem["road_other"].reshape(-1)
        mems[i] = mem
    owned = explored & (owner == es) & ~excl
    imp_bits = np.bitwise_or.reduce(np.where(owned, O.IMPROVEMENT_BITS[np.clip(imp, 0, O._TABLE - 1)], _U64(0)),
                                    axis=1)
    roads = (owned & (road > 0) & (imp != O.ab.IMPROVEMENT_CITY) & ~rexcl).any(axis=1)
    evidence_now = unit_bits | imp_bits | np.where(roads, _ROADS_BIT, _U64(0))

    sc = np.zeros((g, _S), np.float64)
    met = contact_now.copy()
    tribe = tribe_now.copy()
    known = np.zeros(g, _U64)
    ev_list = evidence_now.tolist()
    te = inp.turns_ended
    for i in range(g):
        if not ok[i]:
            continue
        mem = mems[i]
        if mem is not None:
            if contact_now[i] and not mem["contact"]:
                mem["contact"], mem["contact_turn"] = True, int(te[i])
            if tribe_now[i] >= 0:
                mem["tribe"] = int(tribe_now[i])
            mem["evidence"] = int(mem["evidence"]) | int(ev_list[i])
            met[i], tribe[i], ev = bool(mem["contact"]), int(mem["tribe"]), int(mem["evidence"])
            if met[i]:
                sc[i, _SI["contact_age"]] = min(2.0, max(0, int(te[i]) - int(mem["contact_turn"])) / O.AGE_SCALE)
        else:
            ev = int(ev_list[i])
        if met[i]:
            known[i] = _U64(_close(ev, int(tribe[i])))

    sc[:, _SI["seat_first"]] = me == 1
    sc[:, _SI["seat_second"]] = me == 2
    sc[:, _SI["met"]] = met
    sc[:, _SI["opponent_listed"]] = has_enemy
    t0 = O.TRIBE_IDS[0]
    own_tribe = np.where(has_own, tribe_col[ar, own_i], -1)
    oi = own_tribe - t0
    v = has_own & (oi >= 0) & (oi < len(O.TRIBE_IDS))
    sc[ar[v], _SI["own_tribe_" + O.TRIBE_NAMES[0]] + oi[v]] = 1.0
    ei = tribe - t0
    v = met & (tribe >= 0) & (ei >= 0) & (ei < len(O.TRIBE_IDS))
    sc[ar[v], _SI["enemy_tribe_" + O.TRIBE_NAMES[0]] + ei[v]] = 1.0

    score = pl[:, :, pf["score"]]
    own_score = np.where(has_own, np.maximum(0, score[ar, own_i]), 0)
    enemy_score = np.maximum(0, score[ar, en_i])
    rel = pl[ar, en_i, pf["relation"]]
    for i in range(g):
        os_ = int(own_score[i])
        sc[i, _SI["own_score_log"]] = min(2.0, _log1p(os_) / O._LOG_SCORE)
        if has_enemy[i]:
            es_ = int(enemy_score[i])
            sc[i, _SI["enemy_score_log"]] = min(2.0, _log1p(es_) / O._LOG_SCORE)
            diff = (_log1p(os_) - _log1p(es_)) / math.log(10.0)
            sc[i, _SI["score_diff_log"]] = max(-1.0, min(1.0, diff))
            sc[i, _SI["score_lead"]] = _lead(os_, es_)
    sc[:, _SI["relation_peace"]] = has_enemy & (rel == O.ab.RELATION_PEACE)
    sc[:, _SI["relation_other"]] = has_enemy & (rel != 0) & (rel != O.ab.RELATION_PEACE)

    tech = inp.tech.astype(np.int64).reshape(g, -1)
    n_own_tech = np.count_nonzero(tech > O.ab.TECH_BASIC, axis=1)
    sc[:, _SI["own_tech_count"]] = np.minimum(2.0, n_own_tech / O.TECH_SCALE)
    sc[:, _SI["own_tech_ramming"]] = ((tech == O.T_RAMMING) & (tech > O.ab.TECH_BASIC)).any(axis=1)

    aid = _ENEMY_TECH_AID
    bits = np.where(aid[None, :] > 0, (known[:, None] >> np.maximum(aid, 0).astype(_U64)[None, :]) & _U64(1), _U64(0))
    bits = bits.astype(np.int64)
    sc[:, O._ENEMY_TECH_SLOT:O._ENEMY_TECH_SLOT + _N_ENEMY_TECH] = bits
    ram = ((known >> _U64(O.T_RAMMING)) & _U64(1)).astype(np.int64)
    sc[:, _SI["enemy_tech_ramming"]] = ram
    sc[:, _SI["enemy_tech_count"]] = np.minimum(2.0, (bits.sum(axis=1) + ram) / O.TECH_SCALE)

    lg = np.zeros((inp.R, len(O.LEGAL)), np.float32)
    if inp.R:
        res = inp.kind == inp.tb.k_research
        opt = inp.option
        raid = np.where(res & (opt >= 0) & (opt < 64), _RESEARCH_AID[np.clip(opt, 0, 63)], -1)
        kr = known[inp.row_pos]
        hit = (raid > 0) & (((kr >> np.maximum(raid, 0).astype(_U64)) & _U64(1)) == 1)
        lg[:, 0] = hit
    COVER["slots"] += g
    COVER["met"] += int(met.sum())
    COVER["listed"] += int(has_enemy.sum())
    COVER["special_enemy_tribe"] += int((met & np.isin(tribe, (3, 5, 16, 17))).sum())
    COVER["road_evidence"] += int(roads.sum())
    COVER["known_nonzero"] += int((known != 0).sum())
    COVER["research_hits"] += int(lg[:, 0].sum()) if inp.R else 0
    COVER["memory"] += int(has_mem.sum())
    COVER["peace"] += int(sc[:, _SI["relation_peace"]].sum())
    return np.zeros((g, 0, SIZE, SIZE), np.float32), sc.astype(np.float32), lg, ok


C.register_group(GROUP, compute_batch)
