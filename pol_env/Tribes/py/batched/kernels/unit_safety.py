"""Vectorized `tools/unit_safety.exposed_units` (batched-pipeline plan, milestone M5f, second part).

    ex = exposed_units_batch(ta, sel)      # per selected slot, every own unit, in the legacy order

`tools/unit_safety.exposed_units(turn)` (the oracle, not edited) lists every own unit of the viewer with the damage
the visible enemy could deal it where it stands next turn: {x, y, kind, hp, max_hp, damage, lethal, exempt, moved}.
The `unit_exposed` and `exposed_loss` reward terms (pol_env/Tribes/py/combat_shaping.unit_exposure) read it at the
learner's END_TURN. This module computes the same values for many slots at once from engine tick arrays:

- the enemy's reach is the M5f bitboard flood fill (`kernels/pbx/threat._reach`, equal to `Board.reach` per unit);
- the attackers are the enemy units with a non-empty cover (the threat units), with their health and max health;
- the damage is the legacy greedy loop (strongest hit first, the defender's health falling after each hit) run on
  all (slot, own unit) pairs at once, with `attack_damage`'s integer arithmetic in int64 (floor divisions of
  non-negative numbers, as Python's `//`), the first maximum winning as `np.argmax` over the pool does;
- a mind bender in reach makes the damage the unit's health; the defence bonus is the rule of `ThreatMap.bonus`
  (the batched engine never requests the `defence` output);
- exempt: in or next to an own city an enemy can reach or stands next to, or on a village / an enemy city.

Returned (all [g, U], U = the most own units of a selected slot, padded where `valid` is False): x, y, kind, hp,
max_hp, damage (int64), lethal, exempt, moved (bool), valid, and `ok` bool[g]. `ok` is False where the legacy code
would read an engine output this code does not model: a tick that carries per-tile `max_health` or `defence`
outputs (then the caller must use the legacy function for that slot).
`to_dicts(ex, i)` gives slot i as the legacy list of dicts.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from pol_env.Tribes.py.batched import spec
from pol_env.Tribes.py.batched.kernels import bitboard as bb
from pol_env.Tribes.py.batched.kernels.pbx import threat as TV

SIZE = spec.BOARD
NT = spec.NT

_SK = 256
_STATS = np.tile(np.array([20, 20, 100], np.int64), (_SK, 1))   # DEFAULT_STATS for unknown kinds
_KNOWN = np.zeros(_SK, bool)


def _init_stats():
    from tools import arena_bot as ab

    for k, v in ab.UNIT_STATS.items():
        if 0 <= int(k) < _SK:
            _STATS[int(k)] = v
            _KNOWN[int(k)] = True


_init_stats()


def _stats(kind: np.ndarray):
    """(attack, defence, max health) per kind (unit_safety.DEFAULT_STATS where unknown) and whether it is known."""
    k = np.asarray(kind, np.int64)
    inside = (k >= 0) & (k < _SK)
    kk = np.where(inside, k, 0)
    st = np.where(inside[..., None], _STATS[kk], np.array([20, 20, 100], np.int64))
    known = inside & _KNOWN[kk]
    return st[..., 0], st[..., 1], st[..., 2], known


def max_health(kind: np.ndarray, veteran: np.ndarray) -> np.ndarray:
    """arena_bot.max_health without the engine's max_health output: stats[2] // 10 (10 for an unknown kind), +5 for a
    veteran, at least 1."""
    from tools import arena_bot as ab

    _, _, mh, known = _stats(kind)
    base = np.where(known, mh // 10, 10)
    return np.maximum(1, base + np.where(veteran == 1, ab.VETERAN_EXTRA_HEALTH, 0))


def attack_damage(att_kind, att_hp, att_max, def_kind, def_hp, def_max, bonus) -> np.ndarray:
    """unit_safety.attack_damage on arrays (int64, broadcasting)."""
    a_att = _stats(att_kind)[0]
    d_def = _stats(def_kind)[1]
    att_hp, def_hp, bonus = (np.asarray(v, np.int64) for v in (att_hp, def_hp, bonus))
    zero = (att_hp <= 0) | (def_hp <= 0) | (bonus <= 0) | (a_att <= 0)
    ah, dh = 10 * att_hp, 10 * def_hp
    amax = 10 * np.maximum(1, np.asarray(att_max, np.int64))
    dmax = 10 * np.maximum(1, np.asarray(def_max, np.int64))
    atk, de = a_att * 10, d_def * bonus
    safe = ~zero
    af = np.where(safe, ah * atk * 100, 0) // amax
    df = np.where(safe, de * dh * 100, 0) // dmax
    zero |= (af + df) <= 0
    v = np.where(zero, 0, atk * af * 450) // np.where(zero, 1, (af + df) * 1000)
    base = (v // 10) * 10
    r = np.where(v % 10 >= 10 - v % 10, base + 10, base)
    return np.where(zero, 0, r // 10)


def exposed_units_batch(ta, sel, names: Optional[dict] = None) -> dict:
    from tools import arena_bot as ab
    from tools import unit_safety as US

    nm = TV._names(names)
    sel = np.asarray(sel, np.int64)
    g = len(sel)
    B = TV._board(ta, sel, nm)
    tiles = np.asarray(ta.tiles)
    pi = nm.pi

    def plane(name):
        return tiles[sel, pi[name]].astype(np.int64)

    ok = np.ones(g, bool)
    for out_name in ("max_health", "defence"):
        if getattr(ta, out_name, None) is not None:
            ok[:] = False
    explored = plane("explored") == 1
    ukind, uowner = plane("unit_kind"), plane("unit_owner")
    health, veteran = plane("unit_health"), plane("unit_veteran")
    moved_p = plane("unit_moved") == 1
    improvement = plane("improvement")

    # attackers: enemy units whose cover is not empty
    e_stand, e_cover, e_tiles, e_valid = TV._reach(B, enemy_side=True)
    rows = np.arange(g)[:, None]
    e_t0 = np.where(e_valid, e_tiles, 0)
    att = bb.any_(e_cover) & e_valid                                      # [g, Ue]
    a_kind = ukind[rows, e_t0]
    a_hp = health[rows, e_t0]
    a_max = max_health(a_kind, veteran[rows, e_t0])
    a_conv = np.isin(a_kind, np.array(TV.TH.CONVERTERS, np.int64)) & att
    cover = bb.to_bool(e_cover) & att[:, :, None]                         # [g, Ue, 121]
    reach_any = bb.to_bool(np.bitwise_or.reduce(e_stand, axis=1)) if e_stand.shape[1] else np.zeros((g, NT), bool)

    # own units, x-major (x outer, y inner) as own_units() visits them
    own = explored & (ukind > 0) & (uowner == B.me[:, None])
    own_xy = own.reshape(g, SIZE, SIZE).transpose(0, 2, 1).reshape(g, NT)  # index x*11+y
    n = own_xy.sum(axis=1)
    U = int(n.max()) if g else 0
    valid = np.arange(U)[None, :] < n[:, None]
    t_xy = np.zeros((g, U), np.int64)
    if U:
        t_xy[valid] = np.nonzero(own_xy)[1]
    x, y = t_xy // SIZE, t_xy % SIZE
    t = y * SIZE + x                                                       # engine tile
    kind = np.where(valid, ukind[rows, t], 0)
    hp = np.where(valid, health[rows, t], 0)
    mx = np.where(valid, max_health(kind, veteran[rows, t]), 0)
    moved = moved_p[rows, t] & valid

    # defence bonus: ThreatMap.bonus without the engine's defence output
    own_city_t = B.own_city[rows, t]
    fort = np.isin(kind, np.array(sorted(US.FORTIFIERS), np.int64))
    bonus = np.where(own_city_t, np.where(fort, np.where(B.wall[rows, t], US.BONUS_WALL, US.BONUS_CITY),
                                          US.BONUS_NONE),
                     np.where(B.terrain_own[rows, t], US.BONUS_TERRAIN, US.BONUS_NONE))

    # greedy damage over the attackers that reach each own unit's tile
    damage = np.zeros((g, U), np.int64)
    if U and cover.shape[1]:
        reach_u = cover[rows[:, :, None], np.arange(cover.shape[1])[None, None, :], t[:, :, None]]   # [g, U, Ue]
        reach_u &= valid[:, :, None]
        conv = (reach_u & a_conv[:, None, :]).any(axis=2)
        left = hp.copy()
        total = np.zeros((g, U), np.int64)
        pool = reach_u.copy()
        active = valid & (hp > 0) & pool.any(axis=2) & ~conv
        for _ in range(cover.shape[1]):
            if not active.any():
                break
            hits = attack_damage(a_kind[:, None, :], a_hp[:, None, :], a_max[:, None, :], kind[:, :, None],
                                 left[:, :, None], mx[:, :, None], bonus[:, :, None])
            hits = np.where(pool, hits, -1)
            i = np.argmax(hits, axis=2)
            best = np.take_along_axis(hits, i[:, :, None], axis=2)[:, :, 0]
            step = active & (best > 0)
            total = np.where(step, total + best, total)
            left = np.where(step, left - best, left)
            chosen = np.take_along_axis(pool, i[:, :, None], axis=2)
            np.put_along_axis(pool, i[:, :, None], chosen & ~step[:, :, None], axis=2)
            active = step & pool.any(axis=2) & (left > 0)
        damage = np.where(conv & (hp > 0), hp, total)
        damage = np.where(valid & (hp > 0), damage, 0)
    lethal = valid & (hp > 0) & (damage >= hp)

    # exempt tiles
    city_under_attack = B.own_city & (reach_any | bb.to_bool(B.enemy_zoc_b))
    near_city = bb.to_bool(bb.dil(bb.from_bool(city_under_attack)))
    capture = (improvement == ab.IMPROVEMENT_CITY) & explored & ~B.own_city
    exempt_t = near_city | capture
    exempt = exempt_t[rows, t] & valid
    return {"x": x, "y": y, "kind": kind, "hp": hp, "max_hp": mx, "damage": damage, "lethal": lethal,
            "exempt": exempt, "moved": moved, "valid": valid, "ok": ok}


def to_dicts(ex: dict, i: int) -> list:
    """Slot i of an exposed_units_batch result as unit_safety.exposed_units returns it."""
    out = []
    for u in np.flatnonzero(ex["valid"][i]).tolist():
        out.append({"x": int(ex["x"][i, u]), "y": int(ex["y"][i, u]), "kind": int(ex["kind"][i, u]),
                    "hp": int(ex["hp"][i, u]), "max_hp": int(ex["max_hp"][i, u]), "damage": int(ex["damage"][i, u]),
                    "lethal": bool(ex["lethal"][i, u]), "exempt": bool(ex["exempt"][i, u]),
                    "moved": bool(ex["moved"][i, u])})
    return out
