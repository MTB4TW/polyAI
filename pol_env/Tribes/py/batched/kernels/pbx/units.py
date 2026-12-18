"""`vec` kernel for the polybots_extra `units` group (batched-pipeline plan, milestone M5e).

    planes, scalars, legal, ok = compute_batch(ctx, sel, bank=None)

computes, for every selected slot at once, exactly what `polybots_extra.units.compute(Ctx(turn, translate(turn),
...))` computes for that slot's turn (the oracle; nothing here edits it):

- `planes`  float32[g, 21, 11, 11]  ([x][y], as the legacy group)
- `scalars` float32[g, 42]
- `legal`   float32[R', 20]  -- see "Legal rows" below
- `ok`      bool[g]          -- False only where the vec code cannot prove it matches (the dispatcher reruns those
                                slots with the legacy kernel)

Inputs read (and nothing else): `ctx.tick.tiles / scalars / moves_off / moves / previews` (engine_batch.TickArrays
or any object with those arrays) and the engine's names (`ctx.extras["engine_names"]`, else the batch's engine,
else `polybots_env.import_engine()`). The group is stateless, so `bank` is accepted and ignored.

Legal rows
- The units group's per-action features are a function of the arena translation's legal list (`tr.legal`), which is
  one entry per expressible engine move row (`translate_moves`). Only unit-sourced entries (those with a
  `unit_id`: Move / Attack / Convert / Disband / HealOthers / Capture / Recover / Promote / ExamineRuins with a
  source tile) get non-zero features, and only those enter the aggregates (option counts, focus fire, ...). This
  kernel therefore computes a row per engine move row of each selected slot and gathers the rows asked for.
- If `ctx.legal` is a `LegalCSR` with one segment per selected slot (segment j <-> sel[j]), `legal` has its rows
  (by `raw_row`, the engine move row within the slot). Otherwise `legal` has one row per engine move row of the
  selected slots, slot after slot, in engine order (`move_offsets(ctx.tick, sel)` gives the segments); rows the
  translation does not express carry the values a unit-sourced-free row gets (zeros).

Exactness (plan M5 porting rule; the gate is np.array_equal)
- Every elementwise expression is the legacy one on [g, 121] arrays with the same dtypes, so each element is
  computed by the same IEEE operation, and float64 values are cast to float32 at the same point.
- The four float64 dot products of the legacy scalars (`hp_frac @ own`, `hp_frac @ enemy`, `strength @ own`,
  `strength @ enemy`) go through BLAS ddot, whose summation order is platform dependent (Accelerate's even depends on
  the 16-byte alignment of the second operand). A slot's masked sum is taken vectorized only when every order gives
  the same result: at most two non-zero terms, or every term a multiple of 2^-40 (then every partial sum is exact).
  Any other slot calls the very same `x @ bool_mask` the legacy code calls, on a 16-byte aligned row, so it gets the
  same BLAS routine on the same data on whatever machine runs it.
- Integer-valued float32 sums (`health @ own`) are summed as integers (exact below 2^24).
- `ok` is False where the legacy `n_legal` (the translation's whole legal count, used by `own_acted_fraction` only)
  is not determined by the rows this kernel recognizes (no EndTurn / BreakPeace / unit row, but some other row), or
  where an input is outside what the legacy code assumes (a tile index outside the board, previews not aligned with
  moves, a kill total that would overflow the legacy int16 sum).

Registration: importing this module registers `("pbx.units", "vec")` with the kernel registry (see the M5e doc for
the import hook the integrator adds).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional, Tuple

import numpy as np

from pol_env.Tribes.py.batched import kernels as K
from pol_env.Tribes.py.batched import spec
from pol_env.Tribes.py.polybots_extra import units as U

NAME = "pbx.units"
NT = spec.NT
SIZE = spec.BOARD
N_PLANES = len(U.PLANES)
N_SCALARS = len(U.SCALARS)
N_LEGAL = len(U.LEGAL)
_ROW_PAD = 122            # float64 rows of 976 bytes: every row of a fresh [g, 122] array is 16-byte aligned
# (_row_pad(NT) for another board side)
_DYADIC = float(2.0 ** 40)

# Where the group lands in the learner's arrays (units is the first polybots_extra group).
PLANE_OFF, SCALAR_OFF, LEGAL_OFF = 0, 0, 0
OBS_PLANES = slice(spec.PBX_OBS.start + PLANE_OFF * NT, spec.PBX_OBS.start + (PLANE_OFF + N_PLANES) * NT)
OBS_SCALARS = slice(spec.PBX_SCALARS.start + SCALAR_OFF, spec.PBX_SCALARS.start + SCALAR_OFF + N_SCALARS)
FEAT_COLS = slice(spec.LEGAL_PBX.start + LEGAL_OFF, spec.LEGAL_PBX.start + LEGAL_OFF + N_LEGAL)


def _obs_slices(side: int):
    """(OBS_PLANES, OBS_SCALARS) on a side x side board (veckernel); the module's are the 11x11 ones."""
    sp = spec.Spec(side)
    return (slice(sp.pbx_obs.start + PLANE_OFF * sp.nt, sp.pbx_obs.start + (PLANE_OFF + N_PLANES) * sp.nt),
            slice(sp.pbx_scalars.start + SCALAR_OFF, sp.pbx_scalars.start + SCALAR_OFF + N_SCALARS))


def _row_pad(nt: int) -> int:
    """The float64 row length of the padded per-tile arrays: the smallest even length above nt (122 at 11x11), so
    every row of a fresh [g, pad] array is 16-byte aligned as the legacy's own arrays are."""
    return nt + 1 + (nt + 1) % 2

_TILE_NAMES = ("explored", "unit_kind", "unit_owner", "unit_health", "unit_veteran", "unit_passenger", "unit_kills",
               "unit_effects", "improvement", "owner")
_UNIT_KINDS = {"Move": U._C_MOVE, "Attack": U._C_ATTACK, "Capture": U._C_CAPTURE, "Recover": U._C_RECOVER,
               "HealOthers": U._C_RECOVER, "Promote": U._C_PROMOTE, "ExamineRuins": U._C_EXAMINE,
               "Disband": U._C_DISBAND}
_NEED_DST = ("Move", "Attack")
_ALWAYS_MAPPED = ("EndTurn", "BreakPeace")   # translate_moves expresses these rows unconditionally
# Every kind translate_moves has a branch for; rows of any other kind are never expressed.
_HANDLED = ("EndTurn", "Move", "Attack", "Disband", "HealOthers", "BreakPeace", "Build", "Destroy", "Capture", "Train",
            "Research", "Recover", "Promote", "ExamineRuins", "CityReward")
# Options for which translate_moves expresses a CityReward / Research / Train row (arena_bot's tables).
_REWARD_OPTIONS = np.array(sorted(U.ab.REWARD_TO_OURS), np.int64)
_RESEARCH_OPTIONS = np.array(sorted(k for k, v in U.ab.TECH_TO_OURS.items() if v != "DIPLOMACY"), np.int64)
_TRAIN_OPTIONS = np.array(sorted(U.ab.UNIT_TO_OURS), np.int64)
_OPT_N = 1024


def _option_table(options: np.ndarray) -> np.ndarray:
    t = np.zeros(_OPT_N + 1, bool)     # the last entry stands for every option outside [0, _OPT_N)
    t[options[(options >= 0) & (options < _OPT_N)]] = True
    return t


_REWARD_T, _RESEARCH_T, _TRAIN_T = (_option_table(o) for o in (_REWARD_OPTIONS, _RESEARCH_OPTIONS, _TRAIN_OPTIONS))
# POLYVISION_POLYBOTS_DIPLOMACY_TECH=1 (CHANGELOG 157): the DIPLOMACY research row is expressed too
_RESEARCH_T_DIPLO = _option_table(np.array(sorted(U.ab.TECH_TO_OURS), np.int64))
_P = U._P
_S = U._SIDX
_L = U._LIDX


class _Names:
    def __init__(self, names: dict):
        tp = list(names["tile_planes"])
        self.planes = np.array([tp.index(n) for n in _TILE_NAMES], np.int64)
        mf = list(names["move_fields"])
        self.m_kind, self.m_src, self.m_dst = mf.index("kind"), mf.index("source"), mf.index("target")
        self.m_opt = mf.index("option")
        pf = list(names.get("preview_fields", []))
        self.p_present = pf.index("present") if "present" in pf else -1
        self.p_flags = pf.index("flags") if "flags" in pf else -1
        self.viewer = list(names["scalar_fields"]).index("viewer")
        kinds = {str(k): int(v) for k, v in dict(names["kinds"]).items()}
        n = max(kinds.values()) + 2 if kinds else 1
        self.code = np.full(n, -1, np.int64)
        self.need_dst = np.zeros(n, bool)
        self.mapped = np.zeros(n, bool)
        for k, c in _UNIT_KINDS.items():
            if k in kinds:
                self.code[kinds[k]] = c
        for k in _NEED_DST:
            if k in kinds:
                self.need_dst[kinds[k]] = True
        self.never = np.ones(n, bool)   # kinds translate_moves never expresses (Resign, EndMatch, Boost, ...)
        for k in _HANDLED:
            if k in kinds:
                self.never[kinds[k]] = False
        for k in _ALWAYS_MAPPED:
            if k in kinds:
                self.mapped[kinds[k]] = True
        self.attack = kinds.get("Attack", -10)
        self.k_reward, self.k_research = kinds.get("CityReward", -10), kinds.get("Research", -10)
        self.k_train, self.k_build = kinds.get("Train", -10), kinds.get("Build", -10)


_NAMES_CACHE: dict = {}
# masked sums taken vectorized (order-independent) vs through the legacy BLAS call, one count per slot and sum
DOT_STATS = {"vectorized": 0, "blas": 0}


def _names(ctx) -> _Names:
    names = (ctx.extras or {}).get("engine_names") if hasattr(ctx, "extras") else None
    if names is None:
        owner = getattr(ctx.tick, "_owner", None)
        ef = getattr(owner, "ef", None)
        key = ("ef", id(ef))
        if key not in _NAMES_CACHE:
            from pol_env.Tribes.py import polybots_env as pe

            _NAMES_CACHE[key] = _Names(pe.engine_names(ef if ef is not None else pe.import_engine()))
        return _NAMES_CACHE[key]
    key = ("names", id(names))
    hit = _NAMES_CACHE.get(key)
    if hit is None or hit[0] is not names:
        hit = _NAMES_CACHE[key] = (names, _Names(names))
    return hit[1]


def move_offsets(tick, sel: np.ndarray) -> np.ndarray:
    """int64[g+1]: the segments of the per-move-row output (one segment per selected slot)."""
    off = np.asarray(tick.moves_off, np.int64)
    sel = np.asarray(sel, np.int64)
    counts = off[sel + 1] - off[sel]
    return np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)


def _neighbour_count(m: np.ndarray) -> np.ndarray:
    """units._neighbour_count on [g, size, size] float32 grids (the same additions, so the same exact values)."""
    s = m.copy()
    s[:, 1:] += m[:, :-1]
    s[:, :-1] += m[:, 1:]
    t = s.copy()
    t[:, :, 1:] += s[:, :, :-1]
    t[:, :, :-1] += s[:, :, 1:]
    return t - m


def _masked_dot(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """float64[g]: the legacy `float(x[i] @ mask[i])` for each row (x float64 [g, >=121], mask bool [g, 121])."""
    x121 = x[:, :mask.shape[1]]          # the board's NT tiles (121 at 11x11)
    v = np.where(mask, x121, 0.0)
    nz = np.count_nonzero(v, axis=1)
    sc = v * _DYADIC
    exact = (nz <= 2) | (np.floor(sc) == sc).all(axis=1)
    out = v.sum(axis=1)
    DOT_STATS["vectorized"] += int(exact.sum())
    DOT_STATS["blas"] += int(len(exact) - exact.sum())
    for i in np.flatnonzero(~exact).tolist():
        out[i] = float(x121[i] @ mask[i])
    return out


def compute_batch(ctx, sel, bank=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tick = ctx.tick
    nm = _names(ctx)
    sel = np.asarray(sel, np.int64)
    g = int(len(sel))
    ok = np.ones(g, bool)

    # --- per-tile inputs, [g, k, 121] in [x][y] order (the legacy Planes' flat order) ----------------------------
    tiles = np.asarray(tick.tiles)[sel]
    if tiles.ndim != 3:
        raise ValueError(f"{NAME}: tiles of shape {tiles.shape}")
    SIZE = spec.side_of(tiles.shape[2])  # the board side (veckernel); 11 on the coach board
    NT = SIZE * SIZE
    TRANSPOSE = spec.Spec(SIZE).transpose
    _ROW_PAD = _row_pad(NT)
    tl = tiles[:, nm.planes][:, :, TRANSPOSE]
    p_explored, p_kind, p_owner, p_health, p_vet, p_pass, p_kills, p_effects = (tl[:, i] for i in range(8))
    p_improvement, p_tile_owner = tl[:, 8], tl[:, 9]
    me = np.asarray(tick.scalars)[sel, nm.viewer].astype(np.int64)[:, None]

    explored = p_explored == 1
    kind = np.minimum(np.maximum(np.where(explored, p_kind, 0), 0), U._KIND_MAX - 1)
    owner = p_owner
    has = kind > 0
    own = has & (owner == me)
    enemy = has & (owner > 0) & (owner != me)
    vis = own | enemy

    health = np.maximum(np.where(vis, p_health, 0), 0).astype(np.float32)
    vet = vis & (p_vet == 1)
    maxhp = U._MAXHP[kind] + vet * float(U.ab.VETERAN_EXTRA_HEALTH)
    passenger = np.where(own, np.clip(p_pass, 0, U._KIND_MAX - 1), 0)
    base = U._MAXHP[passenger]
    maxhp = np.where(passenger > 0, base + (health > base) * float(U.ab.VETERAN_EXTRA_HEALTH), maxhp)
    hp_frac = np.empty((g, _ROW_PAD), np.float64)
    hp_frac[:, NT:] = 0.0
    np.minimum(health / maxhp, 1.0, out=hp_frac[:, :NT])
    hpf = hp_frac[:, :NT]
    kills_raw = np.maximum(np.where(vis, p_kills, 0), 0)
    kills = np.minimum(kills_raw, U.KILLS_TO_PROMOTE) * (1.0 / U.KILLS_TO_PROMOTE)
    promo = vis & (kills_raw >= U.KILLS_TO_PROMOTE) & ~vet
    promo &= U._CAN_PROMOTE[kind]
    atk = U._ATK[kind] * (1.0 / U.STAT_SCALE)
    de = U._DEF[kind] * (1.0 / U.STAT_SCALE)
    damaged = vis & (health < maxhp)
    damaged_own = damaged & own

    # --- the legal list: one row per engine move row of the selected slots ----------------------------------------
    moff = move_offsets(tick, sel)
    counts = np.diff(moff)
    R = int(moff[-1])
    seg = np.repeat(np.arange(g, dtype=np.int64), counts)
    local = np.arange(R, dtype=np.int64) - moff[:-1][seg]
    gidx = np.asarray(tick.moves_off, np.int64)[sel][seg] + local
    mv = np.asarray(tick.moves)[gidx]
    pv_all = np.asarray(tick.previews)
    if pv_all.ndim != 2 or len(pv_all) != len(np.asarray(tick.moves)):
        ok[:] = False
        pv_all = np.zeros((len(np.asarray(tick.moves)), 4), np.int16)
    m_kind = mv[:, nm.m_kind].astype(np.int64)
    m_src = mv[:, nm.m_src].astype(np.int64)
    m_dst = mv[:, nm.m_dst].astype(np.int64)
    kind_ix = np.where((m_kind >= 0) & (m_kind < len(nm.code)), m_kind, len(nm.code) - 1)
    code = nm.code[kind_ix]
    unit_row = (code >= 0) & (m_src >= 0) & (~nm.need_dst[kind_ix] | (m_dst >= 0))
    bad_tile = unit_row & ((m_src >= NT) | (nm.need_dst[kind_ix] & (m_dst >= NT)))
    if bad_tile.any():
        ok[np.unique(seg[bad_tile])] = False
        unit_row &= ~bad_tile
    src_t = TRANSPOSE[np.where(unit_row, m_src, 0)]
    dst_t = TRANSPOSE[np.where(unit_row & nm.need_dst[kind_ix], m_dst, 0)]
    att_row = unit_row & (code == U._C_ATTACK)

    # n_legal > 0 is known when a row translate_moves surely expresses exists (EndTurn, BreakPeace, a unit row, a
    # CityReward / Research / Train row with an expressible option and a tile, a road); n_legal == 0 without rows.
    m_opt = mv[:, nm.m_opt].astype(np.int64)
    opt_ix = np.where((m_opt >= 0) & (m_opt < _OPT_N), m_opt, _OPT_N)
    sure = unit_row | nm.mapped[kind_ix]
    # city rows only while translate cannot hide cities (at most MAX_OWNED_CITIES own city tiles, an upper bound)
    few_cities = np.count_nonzero((p_improvement == U.ab.IMPROVEMENT_CITY) & (p_tile_owner == me), axis=1) \
        <= U.ab.MAX_OWNED_CITIES
    city_ok = few_cities[seg]
    sure |= city_ok & (m_kind == nm.k_reward) & _REWARD_T[opt_ix] & ((m_dst >= 0) | (m_src >= 0))
    sure |= (m_kind == nm.k_research) & (_RESEARCH_T_DIPLO if U.ab.diplomacy_tech_enabled() else _RESEARCH_T)[opt_ix]
    sure |= city_ok & (m_kind == nm.k_train) & _TRAIN_T[opt_ix] & ((m_dst >= 0) | (m_src >= 0))
    sure |= (m_kind == nm.k_build) & (m_dst >= 0) & (m_opt == U.ab.IMPROVEMENT_ROAD)
    known = np.bincount(seg[sure], minlength=g) > 0
    maybe = np.bincount(seg[~nm.never[kind_ix]], minlength=g) > 0    # n_legal == 0 when no row can be expressed
    undetermined = ~known & maybe

    ucode = code[unit_row]
    useg = seg[unit_row]
    usrc = src_t[unit_row]
    cnt = np.bincount((useg * NT + usrc) * 8 + ucode, minlength=g * NT * 8).reshape(g, NT, 8)
    n_actions = cnt.sum(axis=2)
    n_moves, n_attacks = cnt[..., U._C_MOVE], cnt[..., U._C_ATTACK]
    n_capture, n_recover = cnt[..., U._C_CAPTURE], cnt[..., U._C_RECOVER]
    n_promote, n_examine = cnt[..., U._C_PROMOTE], cnt[..., U._C_EXAMINE]
    any_act = ((n_actions - cnt[..., U._C_DISBAND]) > 0) & own

    # --- planes -------------------------------------------------------------------------------------------------
    planes = np.zeros((g, N_PLANES, NT), np.float32)
    planes[:, _P["own_unit"]] = own
    planes[:, _P["enemy_unit"]] = enemy
    planes[:, _P["own_hp_frac"]] = hpf * own
    planes[:, _P["enemy_hp_frac"]] = hpf * enemy
    planes[:, _P["own_kills"]] = kills * own
    planes[:, _P["enemy_kills"]] = kills * enemy
    planes[:, _P["own_promote_ready"]] = promo & own
    planes[:, _P["enemy_promote_ready"]] = promo & enemy
    planes[:, _P["own_attack_stat"]] = atk * own
    planes[:, _P["own_defence_stat"]] = de * own
    planes[:, _P["enemy_attack_stat"]] = atk * enemy
    planes[:, _P["enemy_defence_stat"]] = de * enemy
    planes[:, _P["own_legal_any"]] = any_act
    planes[:, _P["own_legal_move"]] = (n_moves > 0) & own
    planes[:, _P["own_legal_attack"]] = (n_attacks > 0) & own
    planes[:, _P["own_legal_capture"]] = (n_capture > 0) & own
    planes[:, _P["own_legal_recover"]] = (n_recover > 0) & own
    planes[:, _P["own_legal_special"]] = ((n_promote + n_examine) > 0) & own
    planes[:, _P["own_move_options"]] = np.minimum(n_moves * (1.0 / U.MOVE_OPTIONS_SCALE), U.CLIP) * own
    planes[:, _P["own_attack_options"]] = np.minimum(n_attacks * (1.0 / U.ATTACK_OPTIONS_SCALE), U.CLIP) * own
    planes[:, _P["own_status_effect"]] = own & (p_effects > 0)
    planes = planes.reshape(g, N_PLANES, SIZE, SIZE)

    # --- scalars ------------------------------------------------------------------------------------------------
    sc64 = np.zeros((g, N_SCALARS), np.float64)
    n_own = np.count_nonzero(own, axis=1)
    n_en = np.count_nonzero(enemy, axis=1)
    hi = health.astype(np.int64)
    hp_own = (hi * own).sum(axis=1).astype(np.float64)
    hp_en = (hi * enemy).sum(axis=1).astype(np.float64)
    actionable = np.count_nonzero(any_act, axis=1)
    strength = np.empty((g, _ROW_PAD), np.float64)
    strength[:, NT:] = 0.0
    np.multiply(atk, hpf, out=strength[:, :NT])
    kills_own = (kills_raw.astype(np.int64) * own).sum(axis=1)
    kills_en = (kills_raw.astype(np.int64) * enemy).sum(axis=1)
    if (kills_own > 32767).any() or (kills_en > 32767).any():   # the legacy int16 matmul would wrap
        ok[(kills_own > 32767) | (kills_en > 32767)] = False
    sc64[:, _S["own_units"]] = n_own / U.UNIT_SCALE
    sc64[:, _S["enemy_units_visible"]] = n_en / U.UNIT_SCALE
    sc64[:, _S["own_total_hp"]] = hp_own / U.TOTAL_HP_SCALE
    sc64[:, _S["enemy_total_hp_visible"]] = hp_en / U.TOTAL_HP_SCALE
    with np.errstate(invalid="ignore", divide="ignore"):
        sc64[:, _S["own_mean_hp_frac"]] = np.where(n_own > 0, _masked_dot(hp_frac, own) / np.maximum(n_own, 1), 0.0)
        sc64[:, _S["enemy_mean_hp_frac"]] = np.where(n_en > 0, _masked_dot(hp_frac, enemy) / np.maximum(n_en, 1),
                                                     0.0)
    sc64[:, _S["own_damaged"]] = np.count_nonzero(damaged_own, axis=1) / U.UNIT_SCALE
    sc64[:, _S["enemy_damaged"]] = np.count_nonzero(damaged & enemy, axis=1) / U.UNIT_SCALE
    sc64[:, _S["own_kills_total"]] = kills_own.astype(np.float64) / U.UNIT_SCALE
    sc64[:, _S["enemy_kills_total"]] = kills_en.astype(np.float64) / U.UNIT_SCALE
    sc64[:, _S["own_veterans"]] = np.count_nonzero(own & vet, axis=1) / U.KIND_SCALE
    sc64[:, _S["enemy_veterans"]] = np.count_nonzero(enemy & vet, axis=1) / U.KIND_SCALE
    sc64[:, _S["own_promote_ready"]] = np.count_nonzero(own & promo, axis=1) / U.KIND_SCALE
    sc64[:, _S["enemy_promote_ready"]] = np.count_nonzero(enemy & promo, axis=1) / U.KIND_SCALE
    sc64[:, _S["own_attack_total"]] = _masked_dot(strength, own) * (U.STAT_SCALE / U.UNIT_SCALE)
    sc64[:, _S["enemy_attack_total"]] = _masked_dot(strength, enemy) * (U.STAT_SCALE / U.UNIT_SCALE)
    sc64[:, _S["hp_balance"]] = (hp_own - hp_en) / (hp_own + hp_en + 10.0)
    sc64[:, _S["own_actionable"]] = actionable / U.UNIT_SCALE
    sc64[:, _S["own_can_move"]] = np.count_nonzero((n_moves > 0) & own, axis=1) / U.UNIT_SCALE
    sc64[:, _S["own_can_attack"]] = np.count_nonzero((n_attacks > 0) & own, axis=1) / U.KIND_SCALE
    sc64[:, _S["own_can_capture"]] = np.count_nonzero((n_capture > 0) & own, axis=1) / U.KIND_SCALE
    n_legal_pos = known & (counts > 0)
    acted = (n_own > 0) & n_legal_pos
    with np.errstate(invalid="ignore", divide="ignore"):
        sc64[:, _S["own_acted_fraction"]] = np.where(acted, 1.0 - actionable / np.maximum(n_own, 1), 0.0)
    ok &= ~(undetermined & (n_own > 0))
    cls = U._CLASS[kind]
    nc = U._N_CLASS
    rows_g = np.arange(g, dtype=np.int64)[:, None]
    b = _S["own_kind_warrior"]
    sc64[:, b:b + nc] = np.bincount((rows_g * nc + cls)[own], minlength=g * nc).reshape(g, nc) / U.KIND_SCALE
    b = _S["enemy_kind_warrior"]
    sc64[:, b:b + nc] = np.bincount((rows_g * nc + cls)[enemy], minlength=g * nc).reshape(g, nc) / U.KIND_SCALE
    scalars = sc64.astype(np.float32)
    np.minimum(scalars, U.CLIP, out=scalars)

    # --- per legal action (one row per engine move row) ---------------------------------------------------------
    lg = np.zeros((R, N_LEGAL), np.float32)
    if unit_row.any():
        r = np.flatnonzero(unit_row)
        s_seg, s_t = useg, usrc
        own_s = own[s_seg, s_t]
        lg[r, _L["src_hp_frac"]] = hpf[s_seg, s_t]
        lg[r, _L["src_hp_abs"]] = health[s_seg, s_t] * (1.0 / U.HP_SCALE)
        lg[r, _L["src_attack_stat"]] = atk[s_seg, s_t]
        lg[r, _L["src_defence_stat"]] = de[s_seg, s_t]
        lg[r, _L["src_kills"]] = kills[s_seg, s_t]
        lg[r, _L["src_veteran"]] = vet[s_seg, s_t]
        lg[r, _L["src_promote_ready"]] = promo[s_seg, s_t]
        lg[r, _L["src_n_actions"]] = np.minimum(n_actions[s_seg, s_t] * (1.0 / U.ACTIONS_SCALE), U.CLIP)
        lg[r, _L["src_n_attacks"]] = np.minimum(n_attacks[s_seg, s_t] * (1.0 / U.ATTACK_OPTIONS_SCALE), U.CLIP)
        lg[r, _L["src_can_promote"]] = n_promote[s_seg, s_t] > 0
        nb = _neighbour_count(damaged_own.astype(np.float32).reshape(g, SIZE, SIZE)).reshape(g, NT)
        lg[r, _L["src_damaged_neighbours"]] = np.minimum(nb[s_seg, s_t] * 0.25, U.CLIP)
        lg[r, _L["src_only_actionable"]] = (actionable[s_seg] == 1) & any_act[s_seg, s_t]
        lg[r] *= own_s[:, None]
    if att_row.any():
        a_seg, a_src, a_t = seg[att_row], src_t[att_row], dst_t[att_row]
        # kill flag: an Attack row whose source is not a mind bender (CONVERT has no attack outcome) and whose
        # preview is present with the kills bit (arena_bot.attack_outcome)
        pv = pv_all[gidx[att_row]]
        mind_bender = p_kind[a_seg, a_src] == U.ab.UNIT_MIND_BENDER
        if nm.p_present >= 0:
            flags = pv[:, nm.p_flags].astype(np.int64) if nm.p_flags >= 0 else np.zeros(len(pv), np.int64)
            kflag = ~mind_bender & (pv[:, nm.p_present] == 1) & ((flags & U.ab.PREVIEW_KILLS) != 0)
        else:
            kflag = np.zeros(len(pv), bool)
        key = a_seg * NT + a_t
        attackers = np.bincount(np.unique(key * NT + a_src) // NT, minlength=g * NT)
        kill_mask = np.bincount(key[kflag], minlength=g * NT) > 0
        r = np.flatnonzero(att_row)
        lg[r, _L["tgt_hp_frac"]] = hpf[a_seg, a_t]
        lg[r, _L["tgt_hp_abs"]] = health[a_seg, a_t] * (1.0 / U.HP_SCALE)
        lg[r, _L["tgt_attack_stat"]] = atk[a_seg, a_t]
        lg[r, _L["tgt_defence_stat"]] = de[a_seg, a_t]
        lg[r, _L["tgt_kills"]] = kills[a_seg, a_t]
        lg[r, _L["tgt_veteran"]] = vet[a_seg, a_t]
        lg[r, _L["tgt_n_attackers"]] = np.minimum(attackers[key] * (1.0 / U.ATTACK_OPTIONS_SCALE), U.CLIP)
        lg[r, _L["tgt_killable"]] = kill_mask[key]
        t0 = _L["tgt_hp_frac"]
        lg[r, t0:] *= vis[a_seg, a_t][:, None]

    legal = lg
    csr = getattr(ctx, "legal", None)
    if csr is not None and len(csr.offsets) - 1 == g:
        lc = np.diff(np.asarray(csr.offsets, np.int64))
        lseg = np.repeat(np.arange(g, dtype=np.int64), lc)
        raw = np.asarray(csr.raw_row, np.int64)
        bad = (raw < 0) | (raw >= counts[lseg])
        if bad.any():
            ok[np.unique(lseg[bad])] = False
            raw = np.where(bad, 0, raw)
        legal = lg[moff[:-1][lseg] + raw] if len(raw) else np.zeros((0, N_LEGAL), np.float32)
        if bad.any():
            legal[bad] = 0.0
    return planes, scalars, legal, ok


class UnitsVecKernel:
    """`Kernel("pbx.units", "vec")` (plan section 3.3): writes the group's planes and scalars into `out.obs` and its
    legal columns into `out.feats` (rows of the tick's LegalCSR, one segment per output row) for the slots of `sel`."""

    name = NAME
    impl = "vec"

    def __call__(self, ctx, sel, out) -> np.ndarray:
        sel = np.asarray(sel, np.int64)
        rows = out.rows(sel)
        sub_ctx = ctx
        csr = getattr(ctx, "legal", None)
        if out.feats is not None and csr is not None:
            off = np.asarray(csr.offsets, np.int64)
            a, b = off[rows], off[rows + 1]
            n = b - a
            idx = np.repeat(a - np.concatenate([[0], np.cumsum(n)[:-1]]), n) + np.arange(int(n.sum()))
            sub = K.LegalCSR(offsets=np.concatenate([[0], np.cumsum(n)]).astype(np.int64),
                             gid=np.asarray(csr.gid)[idx], type_idx=np.asarray(csr.type_idx)[idx],
                             raw_row=np.asarray(csr.raw_row)[idx], ok=np.asarray(csr.ok)[rows])
            sub_ctx = replace(ctx, legal=sub) if hasattr(ctx, "__dataclass_fields__") else ctx
        else:
            idx = None
        planes, scalars, legal, ok = compute_batch(sub_ctx, sel)
        w = np.flatnonzero(ok)
        OBS_PLANES, OBS_SCALARS = _obs_slices(spec.side_of(np.shape(ctx.tick.tiles)[-1]))
        if out.obs is not None and len(w):
            out.obs[rows[w], OBS_PLANES] = planes[w].reshape(len(w), -1)
            out.obs[rows[w], OBS_SCALARS] = scalars[w]
        if idx is not None and len(idx):
            lseg = np.repeat(np.arange(len(sel)), np.diff(sub_ctx.legal.offsets))
            keep = ok[lseg]
            out.feats[idx[keep], FEAT_COLS] = legal[keep]
        return ok


def register() -> None:
    K.register(NAME, "vec", UnitsVecKernel)


register()
