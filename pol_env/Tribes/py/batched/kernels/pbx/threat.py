"""`vec` kernel for the polybots_extra `threat` group (batched-pipeline plan, milestone M5f).

    stands, covers, tiles = reach(ta, sel, units="enemy")          # the flood fill alone, uint64[g, U, 2]
    planes, scalars, legal, ok = compute_batch(ta, sel, rows)       # the group's outputs for many slots

`compute_batch` computes for every selected slot exactly what `polybots_extra.threat.compute(Ctx(turn,
translate(turn), ...))` computes for that slot's turn (the oracle, which is not edited):

- `planes`  float32[g, 9, 11, 11]  ([x][y], as the legacy group)
- `scalars` float32[g, 12]
- `legal`   float32[R', 16], one row per requested engine move row (`rows`)
- `ok`      bool[g], False only where this code does not reproduce the legacy code (the dispatcher's legacy kernel
            then redoes the slot): an engine tile index outside the board, a requested row the translation does not
            express, or more than 9 own city tiles (the translation then hides some city actions, which changes the
            legal list's length and order; see "Legal list position" below)

Inputs read: `ta.tiles / scalars / players / tech / moves_off / moves` and the engine's names. The group keeps no
memory, so `ctx.extras["pbx_memory"]` and `turns_ended` are not read.

Bitboards are `kernels/bitboard.py` uint64[..., 2] lanes (bit y*11+x). The flood fill (`_reach`) runs one board
per (slot, unit) pair at once: at most 6 half steps, each a few lane-wise operations on uint64[g, U, 2], with the
per-unit budget, road and stop masks of the legacy `Board.reach` applied as masks.

Exactness
- Every per-tile output is an integer count, a 0/1 mask, or one of a few float32 constants (`att / 50`, the
  defence bonuses). The legacy code forms them as a float32 matrix product of bitboard rows with weights. The
  weights of one output row either are dyadic (counts / 4, Chebyshev distances), or at most two of them are non-zero
  on one tile (attack layers are disjoint; city and terrain bonus are disjoint, the wall adds one term), so the BLAS
  sum is the same in any order and with or without fused multiply-adds. This code writes the same float32 values,
  then applies the legacy `np.minimum(.., caps).round(6)`.
- Legal features: the legacy `_LEGAL_MAP @ [rows at src, rows at dst, near]` is again exact for every feature but
  13 and 14 (`(distance to a capital from dst - from src) / 3`). There the two products `+-float32(1/3) * d` are
  not exact, and Accelerate's sgemm sums them either with a fused multiply-add chain (leaving a residue of about
  3e-8 when the distances are equal) or not (an exact 0), depending on the number of legal actions N and the column
  j (measured: N = 1 never; 8 <= N < 16 not for j < 8; otherwise always). After `.round(6)` the residue becomes
  +0.0 or -0.0, so the sign of zero of those features depends on (N, j). The kernel asks the BLAS itself: for every
  N it meets, it runs the legacy call once on a probe matrix (`_residue_pattern`) and uses the pattern it sees.
  Distinct distances round to the same float32 value under both summations (checked exhaustively by the tests).
- The masked features are `value * mask` as in the legacy code, so a negative value of a non-applying feature
  gives -0.0, bitwise as in the legacy code.
- The legacy matrix products raise spurious "divide by zero / overflow / invalid value encountered in matmul"
  RuntimeWarnings on Accelerate (threat.py:558 and :598); their results are finite. This kernel does no BLAS call on
  the data (only the probe, under `warnings.catch_warnings`), so it raises none, and every output is finite.
- Scalars are Python float expressions in the legacy code: computed in float64 here and cast once to float32.

Legal list position: features 13 and 14 need, for each requested row, its index j in the translation's legal list
and that list's length N. The translation expresses an engine row by the rules of `arena_bot.translate_moves`
(kind, option, source / target present, `ruling_city` at the target), which `_classify` reproduces, in engine row
order. With more than 9 own cities the translation also hides city actions: such slots are not ok.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import Optional

import numpy as np

from pol_env.Tribes.py.batched import kernels as K
from pol_env.Tribes.py.batched import spec
from pol_env.Tribes.py.batched.kernels import bitboard as BB
from pol_env.Tribes.py.batched.kernels import bitboard as bb  # the 11x11 functions; any side: BB.boards(side)
from pol_env.Tribes.py.polybots_extra import threat as TH

NAME = "pbx.threat"
GROUP = "threat"
SIZE = spec.BOARD
NT = spec.NT
N_PLANES, N_SCALARS, N_LEGAL = len(TH.PLANES), len(TH.SCALARS), len(TH.LEGAL)
N_ROWS = TH._N_ROWS
_SI = TH._SI
_BIG = 1 << 14

# branch coverage counters (per process; the harness reports them)
COVER = {"slots": 0, "enemy_units": 0, "own_units": 0, "peace": 0, "blocked": 0, "move_rows": 0, "attack_rows": 0,
         "other_unit_rows": 0, "zero_sign_rows": 0, "walls": 0, "enemy_capital": 0, "no_enemy": 0, "probe_N": 0}

# --- unit profiles as tables ----------------------------------------------------------------------------------------
_PK = 256
_P_MOVE = np.array([TH._PROFILE[k][0] for k in range(_PK)], np.int64)
_P_RNG = np.array([TH._PROFILE[k][1] for k in range(_PK)], np.int64)
_P_DASH = np.array([TH._PROFILE[k][2] for k in range(_PK)], bool)
_P_ATT = np.array([TH._PROFILE[k][3] for k in range(_PK)], np.float64)
_P_THREAT = np.array([TH._PROFILE[k][4] for k in range(_PK)], bool)


def _profile(kind: np.ndarray):
    """(move, range, dash, attack, threat) per unit kind, `_PROFILE.get(kind, _NO_UNIT)` (kinds > 255: no unit)."""
    k = np.where((kind >= 0) & (kind < _PK), kind, 0).astype(np.int64)
    return _P_MOVE[k], _P_RNG[k], _P_DASH[k], _P_ATT[k], _P_THREAT[k]


# float32 constants exactly as the legacy weight matrix holds them
_W_QUARTER = np.float32(1.0 / TH.COUNT_SCALE)
_W_CITY = np.float32(TH.CITY_BONUS / 3.0)
_W_WALL = np.float32((TH.WALL_BONUS - TH.CITY_BONUS) / 3.0)
_W_TERR = np.float32(TH.TERRAIN_BONUS / 3.0)
_THIRD = np.float32(1.0 / 3.0)
_ROW_CAPS = TH._ROW_CAPS.reshape(-1)                       # float32[21]
_LEGAL_HI = TH._LEGAL_HI.reshape(-1)                       # float32[16]
_LEGAL_MASKS_T = np.ascontiguousarray(TH._LEGAL_MASKS.T)   # float32[4, 16]


# --- engine names ---------------------------------------------------------------------------------------------------

class _Names:
    def __init__(self, names: dict):
        from tools import arena_bot as ab

        self.names = names
        pi = {n: i for i, n in enumerate(names["tile_planes"])}
        self.pi = pi
        self.viewer = list(names["scalar_fields"]).index("viewer")
        pf = list(names["player_fields"])
        self.seat, self.relation = pf.index("seat"), pf.index("relation")
        mf = list(names["move_fields"])
        self.mk, self.ms, self.mt, self.mo = (mf.index(n) for n in ("kind", "source", "target", "option"))
        kinds = {str(k): int(v) for k, v in names["kinds"].items()}
        self.kinds = kinds
        top = max(kinds.values()) + 1
        # per engine kind: translate_moves' branch (a small enum)
        self.branch = np.zeros(top + 1, np.int8)            # 0: never expressed
        for nm, b in (("EndTurn", 1), ("Move", 2), ("Attack", 3), ("Disband", 4), ("HealOthers", 4),
                      ("BreakPeace", 5), ("Build", 6), ("Destroy", 7), ("Capture", 4), ("Train", 8),
                      ("Research", 9), ("Recover", 4), ("Promote", 4), ("ExamineRuins", 4), ("CityReward", 10)):
            if nm in kinds:
                self.branch[kinds[nm]] = b
        self.opt_train = np.array(sorted(ab.UNIT_TO_OURS), np.int64)
        self.opt_research = np.array(sorted(o for o, n in ab.TECH_TO_OURS.items() if n != "DIPLOMACY"), np.int64)
        self.opt_research_diplo = np.array(sorted(ab.TECH_TO_OURS), np.int64)  # CHANGELOG 157
        self.opt_reward = np.array(sorted(ab.REWARD_TO_OURS), np.int64)
        self.opt_harvest = np.array(sorted(ab.HARVEST_TO_RESOURCE), np.int64)
        self.opt_building = np.array(sorted(ab.IMPROVEMENT_TO_BUILDING), np.int64)
        # POLYVISION_POLYBOTS_MONUMENTS=1 (CHANGELOG 155): monument builds are expressed rows too
        self.opt_building_mon = np.array(sorted(ab.IMPROVEMENT_TO_BUILDING_WITH_MONUMENTS), np.int64)
        self.road, self.burn = int(ab.IMPROVEMENT_ROAD), int(ab.IMPROVEMENT_BURN_FOREST)
        self.mind_bender = int(ab.UNIT_MIND_BENDER)
        self.city = int(ab.IMPROVEMENT_CITY)


_NAMES_CACHE: dict = {}


def _diplomacy_tech() -> bool:
    """POLYVISION_POLYBOTS_DIPLOMACY_TECH (arena_bot.diplomacy_tech_enabled; CHANGELOG 157)."""
    from tools import arena_bot as ab

    return ab.diplomacy_tech_enabled()


def _monuments() -> bool:
    """POLYVISION_POLYBOTS_MONUMENTS (arena_bot.monuments_enabled, what translate's default reads)."""
    from tools import arena_bot as ab

    return ab.monuments_enabled()


def _names(names: Optional[dict]) -> _Names:
    if names is None:
        from pol_env.Tribes.py.batched.kernels.pbx.m5e_common import default_names

        names = default_names()
    key = id(names)
    t = _NAMES_CACHE.get(key)
    if t is None or t.names is not names:
        t = _NAMES_CACHE[key] = _Names(names)
    return t


# --- the board (Board.__init__) -------------------------------------------------------------------------------------

def _board(ta, sel: np.ndarray, nm: _Names) -> SimpleNamespace:
    tiles = np.asarray(ta.tiles)
    g = len(sel)
    side = spec.side_of(tiles.shape[-1])   # the board side (veckernel): its own bitboards; 11 on the coach board
    NT = side * side
    bb = BB.boards(side)
    full = g == len(tiles) and bool((sel == np.arange(g)).all())

    def plane(name):
        k = nm.pi[name]
        return tiles[:, k] if full else tiles[sel, k]

    me = np.asarray(ta.scalars)[sel, nm.viewer].astype(np.int64)
    me_c = me[:, None]
    ex = plane("explored") == 1
    terrain, improvement = plane("terrain"), plane("improvement")
    owner, uowner, cap, ukind = plane("owner"), plane("unit_owner"), plane("capital_of"), plane("unit_kind")
    ruling = plane("ruling_city")

    def pos(a):
        return (a >= 1) & (a <= _BIG) & ex

    t_sh, t_oc = (terrain == TH.TERRAIN_SHALLOW) & ex, (terrain == TH.TERRAIN_OCEAN) & ex
    t_mo = (terrain == TH.TERRAIN_MOUNTAIN) & ex
    t_fo, t_ma = (terrain == TH.TERRAIN_FOREST) & ex, (terrain == TH.TERRAIN_MANGROVE) & ex
    i_city, i_port = (improvement == nm.city) & ex, (improvement == TH.IMPROVEMENT_PORT) & ex
    road, wall = (plane("road") == 1) & ex, (plane("city_wall") == 1) & ex
    moved, attacked = (plane("unit_moved") == 1) & ex, (plane("unit_attacked") == 1) & ex
    own_tile, uown_me, cap_me = (owner == me_c) & ex, (uowner == me_c) & ex, (cap == me_c) & ex
    owner_pos, kind_pos, uown_pos, cap_pos = pos(owner), pos(ukind), pos(uowner), pos(cap)
    rul_self = ((ruling == np.arange(NT)) | ((ruling >= -_BIG) & (ruling <= -1))) & ex

    B = SimpleNamespace(g=g, me=me, ex=ex, ukind=ukind.astype(np.int64), side=side, bb=bb)
    B.water = t_sh | t_oc
    B.mountain = t_mo
    B.forest = t_fo | t_ma
    city = i_city & owner_pos & rul_self
    B.city = city
    B.wall = city & wall
    B.port = i_port
    B.roadlike = road | i_city
    B.owner_me = own_tile
    B.owner_enemy = owner_pos & ~own_tile
    B.own_capital = city & cap_me
    B.enemy_capital = city & cap_pos & ~cap_me
    B.own_city = city & own_tile
    B.enemy_city = city & ~own_tile
    B.own = kind_pos & uown_me
    B.enemy = kind_pos & uown_pos & ~uown_me
    B.moved, B.attacked = moved, attacked
    tech = np.asarray(ta.tech)[sel]
    B.climbing = (tech == TH.TECH_CLIMBING).any(axis=1)
    B.archery = (tech == TH.TECH_ARCHERY).any(axis=1)
    B.aquatism = (tech == TH.TECH_AQUATISM).any(axis=1)
    # relations (_at_peace / _attacks_blocked): the other seats the players table lists
    players = np.asarray(ta.players)[sel]
    seat, rel = players[:, :, nm.seat], players[:, :, nm.relation]
    other = (seat > 0) & (seat != me_c)
    B.has_other = other.any(axis=1)
    B.peace = B.has_other & np.all(~other | (rel == TH.ab.RELATION_PEACE), axis=1)
    B.not_at_war = B.has_other & np.all(~other | (rel != 0), axis=1)
    B.terrain_any = (B.forest | B.mountain | B.water) & ~B.enemy_city
    B.terrain_own = ((B.forest & B.archery[:, None]) | (B.mountain & B.climbing[:, None])
                     | (B.water & B.aquatism[:, None])) & ~B.own_city
    # bitboards of the masks the flood fill reads
    for name in ("ex", "water", "mountain", "forest", "port", "roadlike", "owner_me", "owner_enemy", "own", "enemy"):
        setattr(B, name + "_b", bb.from_bool(getattr(B, name)))
    B.own_zoc_b = bb.dil(B.own_b)
    B.enemy_zoc_b = bb.dil(B.enemy_b)
    B.zoc_on = ~B.peace
    return B


def _units(mask: np.ndarray):
    """(tiles int64[g, U] ascending, -1 padded; valid bool[g, U]) of a bool[g, 121] unit mask."""
    n = mask.sum(axis=1)
    U = int(n.max()) if len(n) else 0
    tiles = np.full((len(mask), U), -1, np.int64)
    valid = np.arange(U)[None, :] < n[:, None]
    if U:
        r, t = np.nonzero(mask)
        tiles[valid] = t
    return tiles, valid


def _reach(B, enemy_side: bool, climb: Optional[np.ndarray] = None):
    """Board.reach for every slot: (stands uint64[g, U, 2], covers uint64[g, U, 2], tiles int64[g, U], valid
    bool[g, U]). Padded units have empty boards."""
    g = B.g
    bb = B.bb                              # the board side's bitboards (veckernel)
    if enemy_side:
        side_m, side_b, opp_b = B.enemy, B.enemy_b, B.own_b
        zoc = bb.where(B.zoc_on, B.own_zoc_b, bb.ZERO)
        road = B.roadlike_b & ~B.owner_me_b
        climb = np.ones(g, bool) if climb is None else np.asarray(climb, bool)
        known = np.broadcast_to(bb.BOARD, (g, bb.LANES))
    else:
        side_m, side_b, opp_b = B.own, B.own_b, B.enemy_b
        zoc = bb.where(B.zoc_on, B.enemy_zoc_b, bb.ZERO)
        road = B.roadlike_b & ~B.owner_enemy_b
        climb = B.climbing if climb is None else np.asarray(climb, bool)
        known = B.ex_b
    tiles, valid = _units(side_m)
    U = tiles.shape[1]
    if U == 0:
        z = np.zeros((g, 0, bb.LANES), np.uint64)
        return z, z, tiles, valid
    land = bb.BOARD & ~B.water_b
    pass_land = (land | B.port_b) & ~opp_b & known
    pass_land = bb.where(climb, pass_land, pass_land & ~B.mountain_b)
    pass_water = bb.BOARD & ~opp_b & known
    stop_land = zoc | B.forest_b | B.mountain_b | B.port_b
    stop_water = zoc | (land & B.ex_b)
    road_land = road & pass_land

    t0 = np.where(valid, tiles, 0)
    rows = np.arange(g)[:, None]
    kind = np.where(valid, B.ukind[rows, t0], 0)
    move, rng, dash, _, threat = _profile(kind)
    on_water = B.water[rows, t0] & valid
    src = bb.where(valid, bb.single(t0), bb.ZERO)                       # [g, U, 2]
    passable = bb.where(on_water, pass_water[:, None], pass_land[:, None])
    stop = bb.where(on_water, stop_water[:, None], stop_land[:, None])
    rd = bb.where(on_water, bb.ZERO, road_land[:, None])
    zoc_u = np.broadcast_to(zoc[:, None], (g, U, bb.LANES))
    budget = np.where(valid, 2 * move, 0)
    reached = src.copy()
    cont = [src]
    for h in range(1, int(budget.max()) + 1):
        act = (h <= budget)
        c1 = cont[h - 1]
        c2 = cont[h - 2] if h >= 2 else np.zeros_like(src)
        c2 = bb.where(h == budget, c2 | c1, c2)
        normal = bb.dil(c2) & passable & ~reached
        c1r = c1 & rd
        along = bb.dil(c1r) & rd & ~reached
        normal = bb.where(act, normal, bb.ZERO)
        along = bb.where(act, along, bb.ZERO)
        reached = reached | normal | along
        cont.append((normal & ~stop) | (along & ~zoc_u))
    stand = reached & ~(side_b[:, None] & ~src)
    base = bb.where(dash, stand, src)
    cover = bb.dil_n(base, np.where(threat & valid, rng, 0))
    cover = bb.where(threat & valid, cover, bb.ZERO)
    stand = bb.where(valid, stand, bb.ZERO)
    return stand, cover, tiles, valid


def reach(ta, sel, units: str = "enemy", names: Optional[dict] = None, climb=None):
    """The legacy `Board(ctx).reach(enemy_side=units == "enemy")` for the selected slots of a tick: (stands, covers)
    as uint64[g, U, 2] bitboards (bit y*11+x; units in ascending tile order, padded with empty boards) and the
    units' tiles int64[g, U] (-1: padding)."""
    if units not in ("enemy", "own"):
        raise ValueError(f"units must be 'enemy' or 'own', not {units!r}")
    sel = np.asarray(sel, np.int64)
    B = _board(ta, sel, _names(names))
    stand, cover, tiles, _ = _reach(B, units == "enemy", climb)
    return stand, cover, tiles


# --- legal rows: translate_moves' expressibility, codes, positions --------------------------------------------------

def _slot_rows(moves_off: np.ndarray, sel: np.ndarray):
    starts = moves_off[sel]
    counts = moves_off[sel + 1] - starts
    pos = np.repeat(np.arange(len(sel), dtype=np.int64), counts)
    first = np.cumsum(counts) - counts
    local = np.arange(len(pos), dtype=np.int64) - first[pos]
    return starts[pos] + local, pos, local, counts


def _classify(ta, sel, nm: _Names, B):
    """Every engine move row of the selected slots: whether translate expresses it, its threat code (0 none,
    1 MOVE, 2 ATTACK, 3 other unit action), source / destination tiles, its index in the translation's legal list,
    and per slot the legal count, the acting tiles and whether a fight can start."""
    moves_off = np.asarray(ta.moves_off, np.int64)
    gidx, pos, local, counts = _slot_rows(moves_off, sel)
    mv = np.asarray(ta.moves)[gidx].astype(np.int64)
    k, s, t, o = mv[:, nm.mk], mv[:, nm.ms], mv[:, nm.mt], mv[:, nm.mo]
    R = len(k)
    g = len(sel)
    NT = B.side * B.side                   # the board side (veckernel)
    bad_tile = (s >= NT) | (t >= NT)
    br = np.where((k >= 0) & (k < len(nm.branch)), nm.branch[np.clip(k, 0, len(nm.branch) - 1)], 0)
    sg, tg = s >= 0, t >= 0
    c = np.where(tg, t, s)
    s0, t0, c0 = np.clip(s, 0, NT - 1), np.clip(t, 0, NT - 1), np.clip(c, 0, NT - 1)
    tiles = np.asarray(ta.tiles)
    sl = sel[pos]
    rul = tiles[:, nm.pi["ruling_city"]]
    rul_c = rul[sl, c0]
    rul_t = rul[sl, t0]
    uk_s = tiles[sl, nm.pi["unit_kind"], s0]
    e = np.zeros(R, bool)
    e |= br == 1
    move = (br == 2) & sg & tg
    attack = (br == 3) & sg & tg
    convert = attack & (uk_s == nm.mind_bender)
    attack &= ~convert
    other_unit = (br == 4) & sg
    brk = br == 5
    build = br == 6
    e |= move | attack | convert | other_unit | brk
    e |= build & tg & (o == nm.road)
    e |= ((build & (o == nm.burn)) | (br == 7)) & (c >= 0) & (rul_c >= 0)
    e |= (br == 8) & np.isin(o, nm.opt_train) & (sg | tg)
    e |= (br == 9) & np.isin(o, nm.opt_research_diplo if _diplomacy_tech() else nm.opt_research)
    e |= (br == 10) & np.isin(o, nm.opt_reward) & (c >= 0)
    opt_building = nm.opt_building_mon if _monuments() else nm.opt_building  # CHANGELOG 155
    e |= build & tg & (rul_t >= 0) & (np.isin(o, nm.opt_harvest) | np.isin(o, opt_building))
    code = np.zeros(R, np.int64)
    code[move] = 1
    code[attack] = 2
    code[convert | other_unit] = 3
    acting_row = move | attack | convert
    hostile_row = attack | convert | brk
    # index in the translation's legal list
    ei = e.astype(np.int64)
    cum = np.cumsum(ei) - ei
    first = np.zeros(g + 1, np.int64)
    np.cumsum(np.bincount(pos, weights=ei, minlength=g).astype(np.int64), out=first[1:])
    j = cum - first[pos]
    n_legal = np.diff(first)
    hostile = np.bincount(pos, weights=hostile_row, minlength=g) > 0
    any_unit = np.bincount(pos, weights=(code > 0), minlength=g) > 0
    acting = np.zeros((g, NT), bool)
    acting[pos[acting_row], s0[acting_row]] = True
    ok = np.ones(g, bool)
    if bad_tile.any():
        ok[np.unique(pos[bad_tile])] = False
    return SimpleNamespace(pos=pos, local=local, counts=counts, kind=k, src=s0, dst=t0, expressed=e, code=code,
                           j=j, n_legal=n_legal, hostile=hostile, acting=acting, ok=ok, move=move,
                           any_unit=any_unit)


# --- the BLAS residue pattern of features 13 / 14 -------------------------------------------------------------------

_RESIDUE: dict = {}


def _residue_pattern(n: int, NT: int = NT):
    """(bool[n], bool[n]): for a legal list of n actions, the columns where the legacy `_LEGAL_MAP @ x` leaves the
    fused multiply-add residue in feature 13 / 14 when both distances are 3 (see the module docstring). NT: the
    board's tile count (the legacy operand is [N_ROWS, NT]; 121 on the coach board)."""
    key = n if NT == 121 else (n, NT)
    r = _RESIDUE.get(key)
    if r is None:
        # the legacy expressions, so the operand has the legacy shape, dtype and memory layout (the gathers below
        # give a non-C-contiguous operand, and Accelerate picks its kernel by layout as well as by size)
        flat = np.zeros((N_ROWS, NT), np.float32)
        flat[19] = flat[20] = 3.0
        pa = np.zeros((n, 4), np.int64)
        pa[:, 0] = 1
        pa[:, 2] = 1
        ps, pd = pa[:, 1], pa[:, 2]
        fs, fd = flat[:, ps], flat[:, pd]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            col = TH._LEGAL_MAP @ np.concatenate((fs, fd, pa[None, :, 3].astype(np.float32)))
        r = (col[13] != 0, col[14] != 0)
        for v in (col[13], col[14]):
            want = np.float32(np.float64(_THIRD) * 3 - np.float64(np.float32(np.float64(_THIRD) * 3)))
            if not np.all((v == 0) | (v == want)):
                raise RuntimeError("pbx.threat: this BLAS sums _LEGAL_MAP differently from the residue model")
        _RESIDUE[key] = r
        COVER["probe_N"] += 1
    return r


def _third_feature(d: np.ndarray, s: np.ndarray, residue: np.ndarray) -> np.ndarray:
    """float32 value of the legacy feature 13 / 14 before clipping: float32(1/3) * d - float32(1/3) * s as
    Accelerate sums it (residue: a fused chain, the source term rounded first; else both products rounded)."""
    t = np.float64(_THIRD)
    d64, s64 = d.astype(np.float64), s.astype(np.float64)
    ps = np.float32(t * s64).astype(np.float64)
    fused = (t * d64 - ps).astype(np.float32)
    plain = np.float32(t * d64) - np.float32(t * s64)
    return np.where(residue, fused, plain).astype(np.float32)


def _box_counts(mask: np.ndarray, radii) -> list:
    """[g, 121] bool -> per radius r: int32 [g, 121], the set tiles within Chebyshev distance r (off-board 0), from
    one summed-area table."""
    g, NT = mask.shape[0], mask.shape[1]
    SIZE = spec.side_of(NT)
    R = max(radii)
    w = SIZE + 2 * R
    integ = np.zeros((g, w + 1, w + 1), np.int32)
    integ[:, R + 1:R + 1 + SIZE, R + 1:R + 1 + SIZE] = mask.reshape(g, SIZE, SIZE)
    np.cumsum(integ, axis=1, out=integ)
    np.cumsum(integ, axis=2, out=integ)
    out = []
    for r in radii:
        lo, hi = R - r, R + r + 1
        c = (integ[:, hi:hi + SIZE, hi:hi + SIZE] - integ[:, lo:lo + SIZE, hi:hi + SIZE]
             - integ[:, hi:hi + SIZE, lo:lo + SIZE] + integ[:, lo:lo + SIZE, lo:lo + SIZE])
        out.append(c.reshape(g, NT))
    return out


# --- the kernel computation -----------------------------------------------------------------------------------------

def compute_batch(ta, sel, rows=None, names: Optional[dict] = None, rows_pos=None):
    """(planes f32[g, 9, 11, 11], scalars f32[g, 12], legal f32[R', 16], ok bool[g]) for the selected slots.

    `rows`: int64[R'] engine move rows (within each slot) to compute legal features for, with `rows_pos` int64[R']
    the position in `sel` of each row's slot. None: every move row of the selected slots, in order."""
    nm = _names(names)
    sel = np.asarray(sel, np.int64)
    g = len(sel)
    tiles_all = np.asarray(ta.tiles)
    ok = np.ones(g, bool)
    if tiles_all.ndim != 3:
        raise ValueError(f"pbx.threat vec: tiles of shape {tiles_all.shape}")
    SIZE = spec.side_of(tiles_all.shape[2])   # the board side (veckernel); 11 on the coach board
    NT = SIZE * SIZE
    bb = BB.boards(SIZE)
    B = _board(ta, sel, nm)
    rws = np.arange(g)[:, None]
    COVER["slots"] += g

    # more than 9 own cities: translate hides city actions (legal list positions differ) -> legacy
    imp = tiles_all[sel, nm.pi["improvement"]]
    own_ = tiles_all[sel, nm.pi["owner"]]
    ok &= ((imp == nm.city) & (own_ == B.me[:, None])).sum(axis=1) <= 9

    cl = _classify(ta, sel, nm, B)
    ok &= cl.ok
    blocked = ~cl.hostile & B.not_at_war
    COVER["peace"] += int(B.peace.sum())
    COVER["blocked"] += int(blocked.sum())

    # the visible enemy's next turn
    e_stand, e_cover, e_tiles, e_valid = _reach(B, enemy_side=True)
    e_t0 = np.where(e_valid, e_tiles, 0)
    e_kind = np.where(e_valid, B.ukind[rws, e_t0], 0)
    _, _, _, e_att, e_threat = _profile(e_kind)
    e_threat &= e_valid
    cover_bool = bb.to_bool(e_cover)                                   # [g, Ue, 121]
    threat_c = cover_bool.sum(axis=1, dtype=np.int32)
    reach_c = bb.counts(e_stand)
    threat_any = cover_bool.any(axis=1)
    reach_any = bb.to_bool(np.bitwise_or.reduce(e_stand, axis=1)) if e_stand.shape[1] else np.zeros((g, NT), bool)
    # strongest attack among the units that cover a tile: one layer per distinct attack value, strongest first
    att_max = np.full((g, NT), -1.0)
    if cover_bool.shape[1]:
        for a in np.unique(e_att[e_threat])[::-1].tolist():
            layer = np.bitwise_or.reduce(bb.where(e_threat & (e_att == a), e_cover, bb.ZERO), axis=1)
            att_max[bb.to_bool(layer) & (att_max < 0)] = a
    COVER["enemy_units"] += int(e_valid.sum())
    COVER["no_enemy"] += int((~e_valid.any(axis=1)).sum()) if e_valid.shape[1] else g

    # own units: this turn from the exact legal MOVE destinations, next turn from the model
    o_tiles, o_valid = _units(B.own)
    Uo = o_tiles.shape[1]
    o_t0 = np.where(o_valid, o_tiles, 0)
    o_kind = np.where(o_valid, B.ukind[rws, o_t0], 0)
    o_move, o_rng, o_dash, _, o_threat = _profile(o_kind)
    o_threat &= o_valid
    o_attacked = B.attacked[rws, o_t0] & o_valid
    o_moved = B.moved[rws, o_t0] & o_valid
    COVER["own_units"] += int(o_valid.sum())
    now_c = np.zeros((g, NT), np.int32)
    now_any = np.zeros((g, NT), bool)
    fresh = np.zeros((g, NT), bool)
    range_is = np.zeros((3, g, NT), bool)
    if Uo:
        unit_at = np.full((g, NT), -1, np.int64)
        unit_at[np.nonzero(o_valid)[0], o_tiles[o_valid]] = np.nonzero(o_valid)[1]
        pos_bool = np.zeros((g, Uo, NT), bool)
        vg, vu = np.nonzero(o_valid)
        pos_bool[vg, vu, o_tiles[o_valid]] = True
        mv = cl.move
        mu = unit_at[cl.pos[mv], cl.src[mv]]
        hit = mu >= 0
        pos_bool[cl.pos[mv][hit], mu[hit], cl.dst[mv][hit]] = True
        acts = cl.acting[rws, o_t0]
        q = (~blocked[:, None] & o_threat & ~o_attacked & ~(o_moved & ~o_dash) & acts & o_valid)
        base = bb.where(o_dash, bb.from_bool(pos_bool), bb.single(o_t0))
        now_cov = bb.where(q, bb.dil_n(base, np.where(q, o_rng, 0)), bb.ZERO)
        nb = bb.to_bool(now_cov)
        now_c = nb.sum(axis=1, dtype=np.int32)
        now_any = nb.any(axis=1)
        vt = o_tiles[vg, vu]
        range_is[np.minimum(o_rng[vg, vu], 3) - 1, vg, vt] = True
        fr = (o_dash & o_threat & ~o_attacked & ~blocked[:, None])[vg, vu]
        fresh[vg[fr], vt[fr]] = True
    _, o_cover, _, _ = _reach(B, enemy_side=False)
    ob = bb.to_bool(o_cover)
    next_c = ob.sum(axis=1, dtype=np.int32)
    next_any = ob.any(axis=1)

    # the per-tile rows (the legacy weight matrix product), as float32
    f = np.zeros((g, N_ROWS, NT), np.float32)
    f[:, 0] = threat_c.astype(np.float32) * _W_QUARTER
    f[:, 1] = np.where(att_max >= 0, (att_max / TH.ATTACK_SCALE).astype(np.float32), np.float32(0))
    f[:, 2] = reach_c.astype(np.float32) * _W_QUARTER
    f[:, 3] = bb.to_bool(B.enemy_zoc_b)
    f[:, 4] = now_c.astype(np.float32) * _W_QUARTER
    f[:, 5] = next_c.astype(np.float32) * _W_QUARTER
    f[:, 6] = bb.to_bool(B.own_zoc_b)
    for r, terr, cities in ((7, B.terrain_own, B.own_city), (8, B.terrain_any, B.enemy_city)):
        walled = cities & B.wall
        v = np.where(walled, _W_CITY + _W_WALL, np.where(cities, _W_CITY, np.float32(0)))
        f[:, r] = np.where(terr, _W_TERR, v).astype(np.float32)
    COVER["walls"] += int(B.wall.any(axis=1).sum())
    e1, e2, e3 = _box_counts(B.enemy, (1, 2, 3))
    f[:, 9] = e1
    f[:, 10] = _box_counts(B.own, (1,))[0]
    f[:, 11] = B.own_city & reach_any
    f[:, 12], f[:, 13], f[:, 14] = range_is[0], range_is[1], range_is[2]
    f[:, 15] = fresh
    e_thr_mask = np.zeros((g, NT), bool)
    if e_valid.shape[1]:
        eg, eu = np.nonzero(e_threat)
        e_thr_mask[eg, e_tiles[eg, eu]] = True
    f[:, 16] = e_thr_mask
    f[:, 17] = e2
    f[:, 18] = e3
    for r, mask in ((19, B.enemy_capital), (20, B.own_capital)):
        has = mask.any(axis=1)
        if has.any():
            dist = bb.chebyshev_field(bb.from_bool(mask))
            f[:, r] = np.where(has[:, None], dist, 0)
    COVER["enemy_capital"] += int(B.enemy_capital.any(axis=1).sum())
    flat = np.minimum(f, _ROW_CAPS[None, :, None]).round(6)            # [g, 21, 121]
    planes = np.ascontiguousarray(flat[:, :N_PLANES].reshape(g, N_PLANES, SIZE, SIZE).transpose(0, 1, 3, 2))

    # scalars (Python float expressions in the legacy code: float64, one cast)
    sc = np.zeros((g, N_SCALARS), np.float64)
    n_own = B.own.sum(axis=1)
    n_enemy = B.enemy.sum(axis=1)
    has_own, has_enemy = n_own > 0, n_enemy > 0
    threatened = (B.own & threat_any).sum(axis=1)
    safe_own = np.where(has_own, n_own, 1)
    sc[:, _SI["own_units_threatened_frac"]] = np.where(has_own, threatened / safe_own, 0.0)
    sc[:, _SI["own_units_threatened"]] = np.where(has_own, np.minimum(threatened / TH.UNITS_SCALE, 2.0), 0.0)
    sc[:, _SI["own_units_in_enemy_territory"]] = np.where(
        has_own, np.minimum((B.own & B.owner_enemy).sum(axis=1) / TH.COUNT_SCALE, 2.0), 0.0)
    sc[:, _SI["own_cities_enemy_reachable"]] = np.minimum((B.own_city & reach_any).sum(axis=1) / TH.COUNT_SCALE, 2.0)
    sc[:, _SI["own_capital_enemy_reachable"]] = (B.own_capital & reach_any).any(axis=1).astype(np.float64)
    if has_enemy.any():
        dist_e = bb.chebyshev_field(B.enemy_b)                         # [g, 121], 11 where no enemy
    else:
        dist_e = np.full((g, NT), SIZE, np.int32)
    for name, mask in (("nearest_enemy_to_own_unit", B.own), ("nearest_enemy_to_own_city", B.own_city),
                       ("nearest_enemy_to_own_capital", B.own_capital)):
        dmin = np.where(mask, dist_e, 10 ** 6).min(axis=1)
        val = np.minimum(dmin / SIZE, 1.0)
        sc[:, _SI[name]] = np.where(has_enemy & mask.any(axis=1) & (dmin < SIZE), val, 1.0)
    safe_enemy = np.where(has_enemy, n_enemy, 1)
    sc[:, _SI["enemy_units_attackable_now"]] = np.where(
        has_enemy, np.minimum((B.enemy & now_any).sum(axis=1) / TH.UNITS_SCALE, 2.0), 0.0)
    sc[:, _SI["enemy_units_threatened_next"]] = np.where(has_enemy, (B.enemy & next_any).sum(axis=1) / safe_enemy, 0.0)
    sc[:, _SI["enemy_units_in_own_territory"]] = np.where(
        has_enemy, np.minimum((B.enemy & B.owner_me).sum(axis=1) / TH.COUNT_SCALE, 2.0), 0.0)
    sc[:, _SI["enemy_visible"]] = has_enemy.astype(np.float64)
    scalars = sc.astype(np.float32)

    # legal rows
    if rows is None:
        ridx = np.arange(len(cl.pos), dtype=np.int64)
    else:
        rows = np.asarray(rows, np.int64)
        rows_pos = np.asarray(rows_pos, np.int64)
        first = np.zeros(g + 1, np.int64)
        np.cumsum(cl.counts, out=first[1:])
        bad = (rows < 0) | (rows >= cl.counts[rows_pos])
        ridx = first[rows_pos] + np.where(bad, 0, rows)
        if bad.any():
            ok[np.unique(rows_pos[bad])] = False
            ridx = np.where(bad, first[rows_pos], ridx)
    Rr = len(ridx)
    legal = np.zeros((Rr, N_LEGAL), np.float32)
    if Rr and len(cl.pos) == 0:          # rows asked for slots without moves (all flagged bad above)
        return planes, scalars, legal, ok
    if Rr:
        rp = cl.pos[ridx]
        unexpressed = ~cl.expressed[ridx]
        if unexpressed.any():
            ok[np.unique(rp[unexpressed])] = False
        code = np.where(unexpressed, 0, cl.code[ridx])
        ps = np.where(code > 0, cl.src[ridx], 0)
        pd = np.where((code == 1) | (code == 2), cl.dst[ridx], 0)
        sx, sy, dx, dy = ps % SIZE, ps // SIZE, pd % SIZE, pd // SIZE
        near = ((code == 1) & (np.abs(dx - sx) <= 1) & (np.abs(dy - sy) <= 1)).astype(np.float32)
        flat_t = np.ascontiguousarray(flat.transpose(0, 2, 1))          # [g, 121, 21]: one row per tile
        fs = flat_t[rp, ps]                                             # [R, 21]
        fd = flat_t[rp, pd]
        col = np.zeros((Rr, N_LEGAL), np.float32)
        col[:, 0], col[:, 1], col[:, 2], col[:, 3] = fs[:, 0], fs[:, 1], fd[:, 0], fd[:, 1]
        col[:, 4] = fd[:, 0] - fs[:, 0]
        col[:, 5] = fd[:, 9] * _W_QUARTER
        col[:, 7] = fd[:, 7]
        col[:, 8] = fd[:, 7] - fs[:, 7]
        col[:, 9] = fs[:, 11]
        col[:, 12] = fd[:, 10] * _W_QUARTER - near * _W_QUARTER
        col[:, 15] = fd[:, 0] - fd[:, 16] * _W_QUARTER
        # features 13 / 14: the BLAS residue pattern of each slot's legal count, at each row's list position
        res13 = np.zeros(Rr, bool)
        res14 = np.zeros(Rr, bool)
        jr = cl.j[ridx]
        nr = cl.n_legal[rp]
        for n in np.unique(nr[~unexpressed]).tolist():
            m = (nr == n) & ~unexpressed
            p13, p14 = _residue_pattern(int(n), NT)
            res13[m], res14[m] = p13[jr[m]], p14[jr[m]]
        col[:, 13] = _third_feature(fd[:, 19], fs[:, 19], res13)
        col[:, 14] = _third_feature(fd[:, 20], fs[:, 20], res14)
        COVER["zero_sign_rows"] += int(((fd[:, 19] == fs[:, 19]) & res13).sum())
        targets = (fs[:, 12:15] * fd[:, TH._WITHIN_ROWS]).sum(axis=1)
        col[:, 6] = fd[:, 3] * (1.0 - fs[:, 3])
        col[:, 10] = targets / TH.COUNT_SCALE
        col[:, 11] = (targets > 0) * fs[:, 15]
        legal = np.clip(col, -1.0, _LEGAL_HI[None, :]).round(6) * _LEGAL_MASKS_T[code]
        # the legacy code computes the features only when the slot's legal list has a unit action; else zeros
        legal = np.where(cl.any_unit[rp][:, None], legal, np.float32(0))
        legal = np.ascontiguousarray(legal, np.float32)
        COVER["move_rows"] += int((code == 1).sum())
        COVER["attack_rows"] += int((code == 2).sum())
        COVER["other_unit_rows"] += int((code == 3).sum())
    return planes, scalars, legal, ok


# --- the kernel under the frozen contract ---------------------------------------------------------------------------

class ThreatVecKernel:
    """`pbx.threat` vec: writes the group's obs plane slice, obs scalar slice and legal columns of the selected
    slots (legal rows per output row from `ctx.legal`, a LegalCSR; None: no legal features)."""

    name = NAME
    impl = "vec"

    def __call__(self, ctx, sel, out) -> np.ndarray:
        from pol_env.Tribes.py.batched.kernels.pbx import m5e_common as C

        sel = np.asarray(sel, np.int64)
        out_rows = out.rows(sel)
        fidx, pos, raw, _ = C.csr_rows(ctx, sel, out_rows)
        extras = getattr(ctx, "extras", None) or {}
        planes, scalars, legal, ok = compute_batch(ctx.tick, sel, rows=raw, rows_pos=pos,
                                                   names=extras.get("engine_names"))
        C.write_outputs(GROUP, out, out_rows, fidx, planes, scalars, legal, planes.shape[-1])
        return ok


def register() -> None:
    """Register ("pbx.threat", "vec"), and the per-slot legacy kernel unless another module registered one."""
    K.register(NAME, "vec", ThreatVecKernel)
    if not K.registered(NAME, "legacy"):
        from pol_env.Tribes.py.batched.kernels.pbx.m5e_common import LegacyGroupKernel

        K.register(NAME, "legacy", lambda: LegacyGroupKernel(GROUP))


register()
