"""`pbx.opponent` vec kernel (plan M5e): polybots_extra/opponent.py for many slots at once.

Array code over the selected slots: the players-table reads (own / enemy row, scores, relation, tribes), contact,
the tech evidence bits (unit kinds, passengers, terrain under enemy units, improvements and roads on enemy
territory: a uint64 OR-reduction per slot), the own tech count, the inferred enemy tech one-hot and the
`research_enemy_has` legal column.

The sticky state (`memory["opponent"]`: first contact and its turn, the last listed tribe, the accumulated
evidence, the tiles that were ever ours, roads seen off enemy land) lives in the memory bank
(`memory_bank.MemoryBank`, M5g), which updates it with this module's `parts` / `evidence` as array code. The tree
closure is the legacy `close_bits` (memoised by (evidence, tribe)); scores go through `math.log1p` / `math.tanh`
(memoised) exactly as the legacy code calls them, so no numpy transcendental can differ by an ulp.

A memory dict holding an `ours` grid of another shape (a dict reused across board sizes) imports as absent, which
is what the legacy code's clear-and-recompute gives.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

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
# (with POLYVISION_POLYBOTS_DIPLOMACY_TECH=1, CHANGELOG 157, DIPLOMACY is a legal RESEARCH_TECH and is credited
# like the reference's _OURS_TO_ARENA[tech_type]; without it no DIPLOMACY row exists)
def _research_aid(diplomacy_tech: bool) -> np.ndarray:
    aid = np.full(64, -1, np.int64)
    for opt, name in O.ab.research_options(diplomacy_tech).items():
        if 0 <= opt < 64:
            aid[opt] = O._OURS_TO_ARENA.get(name, -1)
    return aid


_RESEARCH_AID = _research_aid(False)
_RESEARCH_AID_DIPLO = _research_aid(True)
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


class _Parts:
    pass


def parts(inp: C.PbxInputs) -> _Parts:
    """What does not depend on memory (cached on the inputs): the players-table reads, contact, the evidence of
    visible enemy units, and the xy planes the sticky masks and the territory evidence read."""
    p = inp.cache.get("opponent_parts")
    if p is not None:
        return p
    p = inp.cache["opponent_parts"] = _Parts()
    g = inp.g
    ar = np.arange(g)
    me = inp.me
    pf = inp.tb.pf
    pl = inp.players.astype(np.int64)
    seat, tribe_col = pl[:, :, pf["seat"]], pl[:, :, pf["tribe"]]
    p.pl, p.tribe_col = pl, tribe_col
    p.has_own, p.own_i = _first_row(seat == me[:, None])
    p.has_enemy, p.en_i = _first_row((seat > 0) & (seat != me[:, None]))
    p.enemy_seat = np.where(p.has_enemy, seat[ar, p.en_i], 3 - me)
    p.tribe_now = np.where(p.has_enemy, tribe_col[ar, p.en_i], -1)

    _TRANSPOSE = C.spec.Spec(inp.side).transpose   # the board side's (veckernel); spec.TRANSPOSE at 11x11

    def P(name):  # planes in [x][y] flat order (the memory grids' layout)
        return inp.plane(name)[:, _TRANSPOSE].astype(np.int64)

    explored = inp.plane("explored")[:, _TRANSPOSE] == 1
    owner, kind, uo = P("owner"), P("unit_kind"), P("unit_owner")
    p.contact_now = p.has_enemy | (explored & (((owner > 0) & (owner != me[:, None]))
                                               | ((kind > 0) & (uo > 0) & (uo != me[:, None])))).any(axis=1)
    es = p.enemy_seat[:, None]
    road = P("road")
    p.imp = P("improvement")
    units = explored & (kind > 0) & (uo == es)
    ub = (O.UNIT_BITS[np.clip(kind, 0, O._TABLE - 1)] | O.UNIT_BITS[np.clip(P("unit_passenger"), 0, O._TABLE - 1)]
          | O.TERRAIN_BITS[np.clip(P("terrain"), 0, O._TABLE - 1)])
    p.unit_bits = np.bitwise_or.reduce(np.where(units, ub, _U64(0)), axis=1)
    p.ours_now = explored & (owner == me[:, None])
    p.road_now = explored & (road > 0) & (owner != es)
    p.owned = explored & (owner == es)
    p.road_pos = road > 0
    return p


def evidence(p: _Parts, rows: np.ndarray, excl, rexcl) -> np.ndarray:
    """uint64 evidence bits of `rows` (opponent.evidence_bits) with the tiles in excl / rexcl left out (None: none)."""
    owned = p.owned[rows]
    if excl is not None:
        owned = owned & ~excl
    imp = p.imp[rows]
    imp_bits = np.bitwise_or.reduce(np.where(owned, O.IMPROVEMENT_BITS[np.clip(imp, 0, O._TABLE - 1)], _U64(0)),
                                    axis=1)
    roads = owned & p.road_pos[rows] & (imp != O.ab.IMPROVEMENT_CITY)
    if rexcl is not None:
        roads = roads & ~rexcl
    roads = roads.any(axis=1)
    p.cover_roads = getattr(p, "cover_roads", 0) + int(roads.sum())
    return p.unit_bits[rows] | imp_bits | np.where(roads, _ROADS_BIT, _U64(0))


def _first_row(mask: np.ndarray):
    has = mask.any(axis=1)
    return has, np.argmax(mask, axis=1)


def compute_batch(inp: C.PbxInputs):
    g = inp.g
    ok = inp.ok.copy()
    ar = np.arange(g)
    me = inp.me
    p = parts(inp)
    pf = inp.tb.pf
    pl, tribe_col = p.pl, p.tribe_col
    has_own, own_i, has_enemy, en_i = p.has_own, p.own_i, p.has_enemy, p.en_i

    # sticky memory from the bank (M5g); slots without memory use the current view only
    sc = np.zeros((g, _S), np.float64)
    met = p.contact_now.copy()
    tribe = p.tribe_now.copy()
    ev = np.zeros(g, _U64)
    bank = inp.bank
    has_mem = np.zeros(g, bool)
    if bank is not None:
        bank.observe_inputs(inp, inp.bank_role, inp.bank_slot, inp.tick, ("opponent",))
        has_mem = (inp.bank_role >= 0) & ok
    m = np.flatnonzero(has_mem)
    if len(m):
        rr, ss = inp.bank_role[m], inp.bank_slot[m]
        met[m] = bank.o_contact[rr, ss]
        tribe[m] = bank.o_tribe[rr, ss]
        ev[m] = bank.o_evidence[rr, ss]
        age = np.minimum(2.0, np.maximum(0, inp.turns_ended[m] - bank.o_contact_turn[rr, ss]) / O.AGE_SCALE)
        sc[m, _SI["contact_age"]] = np.where(met[m], age, 0.0)
    nm = np.flatnonzero(~has_mem)
    if len(nm):
        ev[nm] = evidence(p, nm, None, None)
    known = np.zeros(g, _U64)
    ev_list, tribe_list = ev.tolist(), tribe.tolist()
    for i in np.flatnonzero(met & ok).tolist():
        known[i] = _U64(_close(int(ev_list[i]), int(tribe_list[i])))
    roads = getattr(p, "cover_roads", 0)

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
        raid = np.where(res & (opt >= 0) & (opt < 64), (_RESEARCH_AID_DIPLO if O.ab.diplomacy_tech_enabled() else _RESEARCH_AID)[np.clip(opt, 0, 63)], -1)
        kr = known[inp.row_pos]
        hit = (raid > 0) & (((kr >> np.maximum(raid, 0).astype(_U64)) & _U64(1)) == 1)
        lg[:, 0] = hit
    COVER["slots"] += g
    COVER["met"] += int(met.sum())
    COVER["listed"] += int(has_enemy.sum())
    COVER["special_enemy_tribe"] += int((met & np.isin(tribe, (3, 5, 16, 17))).sum())
    COVER["road_evidence"] += roads
    COVER["known_nonzero"] += int((known != 0).sum())
    COVER["research_hits"] += int(lg[:, 0].sum()) if inp.R else 0
    COVER["memory"] += int(has_mem.sum())
    COVER["peace"] += int(sc[:, _SI["relation_peace"]].sum())
    return np.zeros((g, 0, inp.side, inp.side), np.float32), sc.astype(np.float32), lg, ok


C.register_group(GROUP, compute_batch)
