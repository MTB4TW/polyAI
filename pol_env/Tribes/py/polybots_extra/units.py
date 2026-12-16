"""Units group: per-unit HP, kills, promotion, stats and actionability split by owner, army counts by kind, and the
source / target unit context of each legal action (b0-missing-features-handoff.md M1, M3, S4, S13, S14, C15).

Fairness: every tile read is masked by `ctx.explored`; enemy units contribute only their public, on-screen data
(kind, health, veteran flag, kills). The engine already hides the enemy's moved / attacked / effects / home fields
(-1); we never read them for enemy units. Unit attack / defence / max HP come from the public rule data
(arena_bot.UNIT_STATS), so kinds our engine does not have (drawn as warriors elsewhere) still get their real
strength here.

No memory: everything is recomputed from the current view, so `ctx.memory=None` gives the same output. The
legal-list features (can act, option counts, per-action context) are zero when `ctx.tr.legal` is empty (the
privileged critic's translation has no moves).

Scales (stated once): unit counts / 10, per-kind counts / 5, HP / 40 per unit (a giant's max HP), total HP / 100,
kills min(k, 3) / 3 (3 kills unlock promotion), attack / defence in shown units / 5 (a warrior is 2 / 2, a giant
5 / 4), move options / 10, attack options / 3; every count is clipped at 2.
"""

from __future__ import annotations

import numpy as np

from tools import arena_bot as ab

UNIT_SCALE = 10.0
KIND_SCALE = 5.0
HP_SCALE = 40.0
TOTAL_HP_SCALE = 100.0
KILLS_TO_PROMOTE = 3
STAT_SCALE = 5.0
MOVE_OPTIONS_SCALE = 10.0
ATTACK_OPTIONS_SCALE = 3.0
ACTIONS_SCALE = 20.0
CLIP = 2.0

# Arena unit kinds counted separately (the rest go to "other": naval, special tribes' units, dagger, cloak, ...).
KIND_CLASSES = (("warrior", 2), ("rider", 3), ("knight", 4), ("defender", 5), ("catapult", 8), ("archer", 9),
                ("mind_bender", 10), ("swordsman", 11), ("giant", 12))


PLANES = (
    "own_unit",               # 1 on own units
    "enemy_unit",             # 1 on visible enemy units
    "own_hp_frac",            # own unit health / max health
    "enemy_hp_frac",          # visible enemy health / max health
    "own_kills",              # min(kills, 3) / 3 (kills of this living unit)
    "enemy_kills",            # same for visible enemy units (kills are shown on the unit)
    "own_promote_ready",      # kills >= 3 and not yet veteran (the rule; legal Promote is in LEGAL)
    "enemy_promote_ready",    # same for visible enemy units
    "own_attack_stat",        # rule-data attack / 5
    "own_defence_stat",       # rule-data defence / 5
    "enemy_attack_stat",
    "enemy_defence_stat",
    "own_legal_any",          # this own unit has a legal action other than Disband (exact, from the legal list)
    "own_legal_move",         # has a legal Move
    "own_legal_attack",       # has a legal Attack (or mind-bender Convert)
    "own_legal_capture",      # has a legal Capture
    "own_legal_recover",      # has a legal Recover or Heal Others
    "own_legal_special",      # has a legal Promote or Examine Ruins
    "own_move_options",       # number of legal Move destinations / 10
    "own_attack_options",     # number of legal Attack / Convert targets / 3
    "own_status_effect",      # unit_effects != 0 on an own unit (boost, poison, frozen, ...)
)

_KIND_SCALARS = tuple(f"own_kind_{n}" for n, _ in KIND_CLASSES) + ("own_kind_other",) \
    + tuple(f"enemy_kind_{n}" for n, _ in KIND_CLASSES) + ("enemy_kind_other",)

SCALARS = (
    "own_units",              # count / 10
    "enemy_units_visible",    # count / 10
    "own_total_hp",           # sum of health / 100
    "enemy_total_hp_visible",
    "own_mean_hp_frac",       # 0 when no unit
    "enemy_mean_hp_frac",
    "own_damaged",            # units below max health / 10
    "enemy_damaged",
    "own_kills_total",        # kills of living own units / 10
    "enemy_kills_total",      # kills of visible living enemy units / 10
    "own_veterans",           # / 5
    "enemy_veterans",
    "own_promote_ready",      # / 5
    "enemy_promote_ready",
    "own_attack_total",       # sum over units of attack * hp_frac / 10 (a full-HP warrior adds 0.2)
    "enemy_attack_total",
    "hp_balance",             # (own_total_hp - enemy_total_hp_visible) / (sum + 10), in (-1, 1)
    "own_actionable",         # own units with a legal non-Disband action / 10
    "own_can_move",           # own units with a legal Move / 10
    "own_can_attack",         # own units with a legal Attack / Convert / 5
    "own_can_capture",        # own units with a legal Capture / 5
    "own_acted_fraction",     # 1 - actionable / units (0 when no unit or no legal list)
) + _KIND_SCALARS             # own / visible enemy unit counts per kind class / 5

LEGAL = (
    "src_hp_frac",            # acting unit's health / max (unit-sourced actions only)
    "src_hp_abs",             # acting unit's health / 40
    "src_attack_stat",        # / 5
    "src_defence_stat",       # / 5
    "src_kills",              # min(kills, 3) / 3
    "src_veteran",
    "src_promote_ready",      # kills >= 3 and not veteran
    "src_n_actions",          # this unit's legal actions (all types) / 20
    "src_n_attacks",          # this unit's legal attack / convert targets / 3
    "src_can_promote",        # this unit also has a legal Promote
    "src_damaged_neighbours", # own damaged units on the 8 neighbouring tiles / 4 (what Heal Others would heal)
    "src_only_actionable",    # this is the only own unit left with a legal non-Disband action
    "tgt_hp_frac",            # attack / convert target's health / max
    "tgt_hp_abs",             # / 40
    "tgt_attack_stat",
    "tgt_defence_stat",
    "tgt_kills",
    "tgt_veteran",
    "tgt_n_attackers",        # distinct own units with a legal attack on this target / 3 (focus fire)
    "tgt_killable",           # some legal attack on this target kills it (attack preview)
)

_KIND_MAX = 128
# Kinds that can never be promoted (the game's Static skill, or a kind the rule data hides: giants and the other
# super units, daggers, cloaks, the naval carriers, ...): kills never make them promote-ready.
_NO_PROMOTE = (0, 1, 12, 13, 15, 17, 18, 19, 24, 26, 27, 29, 33, 34, 37, 38, 39, 40, 41, 42, 43, 44, 45, 50, 51, 52,
               57, 58, 60, 61, 62)


def _stat_tables():
    atk = np.full(_KIND_MAX, 2.0, np.float32)
    de = np.full(_KIND_MAX, 2.0, np.float32)
    hp = np.full(_KIND_MAX, 10.0, np.float32)
    for k, (a, d, h) in ab.UNIT_STATS.items():
        atk[k], de[k], hp[k] = a / 10.0, d / 10.0, max(1, h // 10)
    atk[0] = de[0] = 0.0
    hp[0] = 1.0
    cls = np.full(_KIND_MAX, len(KIND_CLASSES), np.int64)  # "other"
    for i, (_, k) in enumerate(KIND_CLASSES):
        cls[k] = i
    can_promote = np.ones(_KIND_MAX, bool)
    can_promote[list(_NO_PROMOTE)] = False
    return atk, de, hp, cls, can_promote


_ATK, _DEF, _MAXHP, _CLASS, _CAN_PROMOTE = _stat_tables()
_LIDX = {n: i for i, n in enumerate(LEGAL)}
_SIDX = {n: i for i, n in enumerate(SCALARS)}
_N_CLASS = len(KIND_CLASSES) + 1


def max_hp_grid(kind: np.ndarray, veteran: np.ndarray) -> np.ndarray:
    """Max health per tile from the rule data (+5 for a veteran), as arena_bot.max_health without the output."""
    return _MAXHP[np.clip(kind, 0, _KIND_MAX - 1)] + veteran * float(ab.VETERAN_EXTRA_HEALTH)


def _neighbour_count(mask: np.ndarray) -> np.ndarray:
    """For each tile, how many of its 8 neighbours are set."""
    m = mask.astype(np.float32)
    s = m.copy()
    s[1:] += m[:-1]
    s[:-1] += m[1:]
    t = s.copy()
    t[:, 1:] += s[:, :-1]
    t[:, :-1] += s[:, 1:]
    return t - m


# Legal action type -> code (unit-sourced actions only; anything else with a unit_id is 0 "other").
_C_OTHER, _C_MOVE, _C_ATTACK, _C_CAPTURE, _C_RECOVER, _C_PROMOTE, _C_EXAMINE, _C_DISBAND = range(8)
_TYPE_CODE = {"MOVE": _C_MOVE, "ATTACK": _C_ATTACK, "CONVERT": _C_ATTACK, "CAPTURE": _C_CAPTURE,
              "RECOVER": _C_RECOVER, "HEAL_OTHERS": _C_RECOVER, "MAKE_VETERAN": _C_PROMOTE,
              "EXAMINE": _C_EXAMINE, "DISBAND": _C_DISBAND}
_P = {n: i for i, n in enumerate(PLANES)}


def compute(ctx) -> dict:
    p = ctx.p
    size = ctx.size
    me = ctx.me
    n_tiles = size * size
    # Everything is flat over [x][y] (x * size + y), the order the legal-list indices below use.
    explored = (p["explored"] == 1).reshape(-1)
    kind = np.minimum(np.maximum(np.where(explored, p["unit_kind"].reshape(-1), 0), 0), _KIND_MAX - 1)
    owner = p["unit_owner"].reshape(-1)
    has = kind > 0
    own = has & (owner == me)
    enemy = has & (owner > 0) & (owner != me)
    vis = own | enemy

    health = np.maximum(np.where(vis, p["unit_health"].reshape(-1), 0), 0).astype(np.float32)
    vet = vis & (p["unit_veteran"].reshape(-1) == 1)
    maxhp = _MAXHP[kind] + vet * float(ab.VETERAN_EXTRA_HEALTH)
    # An own carrier (boat) has its passenger's max health (polybots-engine combat.rs max_health), not the boat's.
    # The passenger's promotion is not shown, but health above its base max means a veteran. Enemy passengers are
    # hidden by the engine, so enemy boats keep the boat's own rule-data max.
    if p["unit_passenger"].max() > 0:
        passenger = np.where(own, np.clip(p["unit_passenger"].reshape(-1), 0, _KIND_MAX - 1), 0)
        base = _MAXHP[passenger]
        maxhp = np.where(passenger > 0, base + (health > base) * float(ab.VETERAN_EXTRA_HEALTH), maxhp)
    hp_frac = np.minimum(health / maxhp, 1.0)  # health is 0 off visible units
    kills_raw = np.maximum(np.where(vis, p["unit_kills"].reshape(-1), 0), 0)
    kills = np.minimum(kills_raw, KILLS_TO_PROMOTE) * (1.0 / KILLS_TO_PROMOTE)
    promo = vis & (kills_raw >= KILLS_TO_PROMOTE) & ~vet
    if promo.any():
        promo &= _CAN_PROMOTE[kind]
    atk = _ATK[kind] * (1.0 / STAT_SCALE)  # 0 off units (kind 0)
    de = _DEF[kind] * (1.0 / STAT_SCALE)
    damaged = vis & (health < maxhp)
    damaged_own = damaged & own

    # --- one pass over the legal list: unit-sourced actions and attack targets -------------------------------
    legal = ctx.tr.legal
    n_legal = len(legal)
    rows, srcs, codes, tgts, kill_flags = [], [], [], [], []
    code_of = _TYPE_CODE.get
    for i, a in enumerate(legal):
        if "unit_id" not in a:
            continue
        c = code_of(a["type"], _C_OTHER)
        rows.append(i)
        srcs.append(a["src_x"] * size + a["src_y"])
        codes.append(c)
        if c == _C_ATTACK:
            tgts.append(a["target_x"] * size + a["target_y"])
            kill_flags.append(bool(a.get("attack_kills")))
    zero = np.zeros(n_tiles, np.float32)
    if rows:
        s_arr = np.asarray(srcs, np.int64)
        c_arr = np.asarray(codes, np.int64)

        def count(code):
            sel = s_arr[c_arr == code]
            return np.bincount(sel, minlength=n_tiles) if sel.size else zero

        n_actions = np.bincount(s_arr, minlength=n_tiles)
        acting = s_arr[c_arr != _C_DISBAND]
        any_act = (np.bincount(acting, minlength=n_tiles) > 0) if acting.size else zero > 0
        n_moves, n_attacks = count(_C_MOVE), count(_C_ATTACK)
        n_capture, n_recover = count(_C_CAPTURE), count(_C_RECOVER)
        n_promote, n_examine = count(_C_PROMOTE), count(_C_EXAMINE)
    else:
        n_actions = n_moves = n_attacks = n_capture = n_recover = n_promote = n_examine = zero
        any_act = zero > 0
    any_act = any_act & own

    planes = np.zeros((len(PLANES), n_tiles), np.float32)
    planes[_P["own_unit"]] = own
    planes[_P["enemy_unit"]] = enemy
    planes[_P["own_hp_frac"]] = hp_frac * own
    planes[_P["enemy_hp_frac"]] = hp_frac * enemy
    planes[_P["own_kills"]] = kills * own
    planes[_P["enemy_kills"]] = kills * enemy
    planes[_P["own_promote_ready"]] = promo & own
    planes[_P["enemy_promote_ready"]] = promo & enemy
    planes[_P["own_attack_stat"]] = atk * own
    planes[_P["own_defence_stat"]] = de * own
    planes[_P["enemy_attack_stat"]] = atk * enemy
    planes[_P["enemy_defence_stat"]] = de * enemy
    if rows:
        planes[_P["own_legal_any"]] = any_act
        planes[_P["own_legal_move"]] = (n_moves > 0) & own
        planes[_P["own_legal_attack"]] = (n_attacks > 0) & own
        planes[_P["own_legal_capture"]] = (n_capture > 0) & own
        planes[_P["own_legal_recover"]] = (n_recover > 0) & own
        planes[_P["own_legal_special"]] = ((n_promote + n_examine) > 0) & own
        planes[_P["own_move_options"]] = np.minimum(n_moves * (1.0 / MOVE_OPTIONS_SCALE), CLIP) * own
        planes[_P["own_attack_options"]] = np.minimum(n_attacks * (1.0 / ATTACK_OPTIONS_SCALE), CLIP) * own
    planes[_P["own_status_effect"]] = own & (p["unit_effects"].reshape(-1) > 0)
    planes = planes.reshape(len(PLANES), size, size)

    # --- scalars -------------------------------------------------------------------------------------------
    cnt = np.count_nonzero
    sc = np.zeros(len(SCALARS), np.float32)
    n_own, n_en = cnt(own), cnt(enemy)
    hp_own, hp_en = float(health @ own), float(health @ enemy)
    actionable = cnt(any_act)
    strength = atk * hp_frac
    sc[_SIDX["own_units"]] = n_own / UNIT_SCALE
    sc[_SIDX["enemy_units_visible"]] = n_en / UNIT_SCALE
    sc[_SIDX["own_total_hp"]] = hp_own / TOTAL_HP_SCALE
    sc[_SIDX["enemy_total_hp_visible"]] = hp_en / TOTAL_HP_SCALE
    sc[_SIDX["own_mean_hp_frac"]] = float(hp_frac @ own) / n_own if n_own else 0.0
    sc[_SIDX["enemy_mean_hp_frac"]] = float(hp_frac @ enemy) / n_en if n_en else 0.0
    sc[_SIDX["own_damaged"]] = cnt(damaged_own) / UNIT_SCALE
    sc[_SIDX["enemy_damaged"]] = cnt(damaged & enemy) / UNIT_SCALE
    sc[_SIDX["own_kills_total"]] = float(kills_raw @ own) / UNIT_SCALE
    sc[_SIDX["enemy_kills_total"]] = float(kills_raw @ enemy) / UNIT_SCALE
    sc[_SIDX["own_veterans"]] = cnt(own & vet) / KIND_SCALE
    sc[_SIDX["enemy_veterans"]] = cnt(enemy & vet) / KIND_SCALE
    sc[_SIDX["own_promote_ready"]] = cnt(own & promo) / KIND_SCALE
    sc[_SIDX["enemy_promote_ready"]] = cnt(enemy & promo) / KIND_SCALE
    sc[_SIDX["own_attack_total"]] = float(strength @ own) * (STAT_SCALE / UNIT_SCALE)
    sc[_SIDX["enemy_attack_total"]] = float(strength @ enemy) * (STAT_SCALE / UNIT_SCALE)
    sc[_SIDX["hp_balance"]] = (hp_own - hp_en) / (hp_own + hp_en + 10.0)
    if rows:
        sc[_SIDX["own_actionable"]] = actionable / UNIT_SCALE
        sc[_SIDX["own_can_move"]] = cnt((n_moves > 0) & own) / UNIT_SCALE
        sc[_SIDX["own_can_attack"]] = cnt((n_attacks > 0) & own) / KIND_SCALE
        sc[_SIDX["own_can_capture"]] = cnt((n_capture > 0) & own) / KIND_SCALE
    if n_own and n_legal:
        sc[_SIDX["own_acted_fraction"]] = 1.0 - actionable / n_own
    base = _SIDX["own_kind_warrior"]
    sc[base:base + _N_CLASS] = np.bincount(_CLASS[kind[own]], minlength=_N_CLASS) / KIND_SCALE
    base = _SIDX["enemy_kind_warrior"]
    sc[base:base + _N_CLASS] = np.bincount(_CLASS[kind[enemy]], minlength=_N_CLASS) / KIND_SCALE
    np.minimum(sc, CLIP, out=sc)

    # --- per legal action ----------------------------------------------------------------------------------
    lg = np.zeros((n_legal, len(LEGAL)), np.float32)
    if rows:
        r = np.asarray(rows)
        own_s = own[s_arr]  # the source tile really holds a visible own unit
        lg[r, _LIDX["src_hp_frac"]] = hp_frac[s_arr]
        lg[r, _LIDX["src_hp_abs"]] = health[s_arr] * (1.0 / HP_SCALE)
        lg[r, _LIDX["src_attack_stat"]] = atk[s_arr]
        lg[r, _LIDX["src_defence_stat"]] = de[s_arr]
        lg[r, _LIDX["src_kills"]] = kills[s_arr]
        lg[r, _LIDX["src_veteran"]] = vet[s_arr]
        lg[r, _LIDX["src_promote_ready"]] = promo[s_arr]
        lg[r, _LIDX["src_n_actions"]] = np.minimum(n_actions[s_arr] * (1.0 / ACTIONS_SCALE), CLIP)
        lg[r, _LIDX["src_n_attacks"]] = np.minimum(n_attacks[s_arr] * (1.0 / ATTACK_OPTIONS_SCALE), CLIP)
        lg[r, _LIDX["src_can_promote"]] = n_promote[s_arr] > 0
        if damaged_own.any():
            nb = _neighbour_count(damaged_own.reshape(size, size)).reshape(-1)
            lg[r, _LIDX["src_damaged_neighbours"]] = np.minimum(nb[s_arr] * 0.25, CLIP)
        if actionable == 1:
            lg[r, _LIDX["src_only_actionable"]] = any_act[s_arr]
        lg[r] *= own_s[:, None]
    if tgts:
        t_arr = np.asarray(tgts, np.int64)
        a_src = s_arr[c_arr == _C_ATTACK]
        attackers = np.bincount(np.unique(t_arr * n_tiles + a_src) // n_tiles, minlength=n_tiles)
        kill_mask = np.zeros(n_tiles, bool)
        kill_mask[t_arr[np.asarray(kill_flags)]] = True
        r = np.asarray(rows)[c_arr == _C_ATTACK]
        lg[r, _LIDX["tgt_hp_frac"]] = hp_frac[t_arr]
        lg[r, _LIDX["tgt_hp_abs"]] = health[t_arr] * (1.0 / HP_SCALE)
        lg[r, _LIDX["tgt_attack_stat"]] = atk[t_arr]
        lg[r, _LIDX["tgt_defence_stat"]] = de[t_arr]
        lg[r, _LIDX["tgt_kills"]] = kills[t_arr]
        lg[r, _LIDX["tgt_veteran"]] = vet[t_arr]
        lg[r, _LIDX["tgt_n_attackers"]] = np.minimum(attackers[t_arr] * (1.0 / ATTACK_OPTIONS_SCALE), CLIP)
        lg[r, _LIDX["tgt_killable"]] = kill_mask[t_arr]
        t0 = _LIDX["tgt_hp_frac"]
        lg[r, t0:] *= vis[t_arr][:, None]
    return {"planes": planes, "scalars": sc, "legal": lg}
