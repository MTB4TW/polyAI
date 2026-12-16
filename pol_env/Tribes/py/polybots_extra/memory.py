"""Memory across decisions (polybots_extra group "memory"; audit items S9-S11, S16 of the B0 handoff).

B0 is one frame per decision. This group keeps a small state per seat per game in ``ctx.memory["memory"]`` and
turns the difference between views into inputs a human player would remember:

* last-seen enemy units that are no longer where they were (decaying 0.5 per our turn), and "ghosts": the
  unexplored tiles an enemy unit that walked into the clouds could be on now;
* what changed during the opponent's turn: enemy units that moved to / vacated a tile, new enemy units in their
  cities, own units damaged or lost, enemy structures and roads built, cities and villages changing hands;
* game-long tallies: own units lost, enemy units killed (estimated), cities lost / taken, and turns since we last
  saw an enemy, lost a unit, were attacked or killed something.

Only the mover's own view is read (``ctx.turn``): every comparison is restricted to explored tiles, and ghosts are
drawn only on unexplored tiles (they say where an unseen unit might be, never where one is).

How "since our last turn" is measured: turns end only through an EndTurn decision, so the snapshot taken at the
last decision of our previous turn is the board as we left it; diffing it against the first decision of the new
turn shows what the opponent's turn changed (our own units cannot move during it). Within our turn enemy units
cannot move, so an enemy unit that disappears from an explored tile between two of our decisions was killed (or
converted), except when we just broke peace: the enemy's invisible units (cloaks) are shown only at peace, so
they leave our view alive. An own unit that disappears within our turn while our unit count drops died (or was
disbanded). Enemy units killed by our retaliation during their turn are counted from the rise of our units' kill
counters (giants have none: their retaliation kills are missed). Moves of ours after the last observed decision
of a turn (a turn the env ended at its decision cap, deferred village captures) show up at the turn boundary as an
own unit on a new tile; they are not read as losses, enemies leaving, or opponent captures.

With ``ctx.memory is None`` (the privileged critic) every output is zero, ``has_memory`` included.
"""

from __future__ import annotations

import numpy as np

from tools import arena_bot as ab

PLANES = (
    "last_seen_enemy",           # enemy unit last seen here and gone now: 1 the first turn it is missing, then x0.5
    "last_seen_enemy_attack",    # same tiles, that unit's attack / 5 (a warrior is 0.4), times the same decay
    "enemy_ghost",               # unexplored tiles a unit that vanished into the clouds can be on: 0.5^age
    "enemy_moved_to",            # enemy unit now on a tile it was not on at the end of our last turn (still there)
    "enemy_vacated",             # enemy unit was here at the end of our last turn, nobody there now
    "enemy_new_in_city",         # enemy unit appeared on an enemy city tile during their turn (trained or moved in)
    "own_damage_taken",          # HP our unit lost during the opponent's turn, as a fraction of its max HP
    "own_unit_lost",             # our unit stood here at the end of our last turn and is gone (killed / converted)
    "enemy_built",               # improvement or road that appeared during the opponent's turn, outside our land
    "own_city_lost",             # our city (or captured village) taken during the opponent's turn
    "enemy_took_village",        # a neutral village that became an enemy city during the opponent's turn
    "own_death_recency",         # 0.7^age where one of our units died this game (age in our turns, <= 10)
    "enemy_death_recency",       # 0.7^age where we killed an enemy unit (on our turn) this game
    "former_own_city",           # a city we owned earlier this game and do not own now
)

SCALARS = (
    "has_memory",                # 1 when memory is kept, 0 on the no-memory path (all else is then 0)
    "enemy_ever_seen",           # 1 once any enemy unit was seen this game
    "turns_since_enemy_seen",    # our turns since an enemy unit was last visible / 10, clip 2 (2 if never)
    "enemy_visible_max",         # most enemy units visible at once this game / 10, clip 2
    "enemy_moved_count",         # count of enemy_moved_to / 10
    "enemy_vacated_count",       # count of enemy_vacated / 10
    "enemy_new_in_city_count",   # count of enemy_new_in_city / 5
    "ghost_count",               # active ghosts / 5
    "own_damaged_count",         # own units damaged during the opponent's turn / 5
    "own_damage_sum",            # sum of own_damage_taken / 5
    "own_lost_since",            # own units lost during the opponent's turn / 5
    "enemy_built_count",         # count of enemy_built / 5
    "own_cities_lost_since",     # own cities taken during the opponent's turn / 2
    "enemy_took_villages_since", # neutral villages the enemy took during their turn (seen) / 2
    "own_units_lost_total",      # game-long own units lost (killed, converted or disbanded) / 10
    "enemy_killed_total",        # game-long enemy units killed (estimated) / 10
    "kill_balance",              # (enemy_killed - own_lost) / 10, clip [-1, 1]
    "own_cities_lost_total",     # game-long own cities lost / 4
    "enemy_cities_taken_total",  # game-long enemy cities we took / 4
    "villages_taken_total",      # game-long neutral villages we took / 5
    "enemy_villages_taken_total",  # game-long neutral villages we saw the enemy take / 5
    "turns_since_own_loss",      # our turns since we lost a unit / 10, clip 2 (2 if never)
    "turns_since_attacked",      # our turns since a unit of ours was damaged or lost / 10, clip 2 (2 if never)
    "turns_since_kill",          # our turns since we killed an enemy unit / 10, clip 2 (2 if never)
    "decisions_this_turn",       # our decisions so far this turn (this one included) / 20, clip 2
)

LEGAL = (
    "dst_last_seen_enemy",       # last_seen_enemy at the destination (MOVE dst, ATTACK/CONVERT target, CAPTURE tile)
    "dst_near_ghost",            # max enemy_ghost within Chebyshev 1 of the destination
    "dst_own_death_recency",     # own_death_recency at the destination
    "src_damaged_since",         # own_damage_taken at the acting unit's tile (unit actions)
    "target_moved_since",        # ATTACK/CONVERT target moved there during the opponent's turn
    "target_new_in_city",        # ATTACK/CONVERT target appeared in an enemy city during the opponent's turn
    "recapture_former_city",     # CAPTURE of a city we owned earlier this game
)

_P = {n: i for i, n in enumerate(PLANES)}
_CACHED = ("last_seen_enemy", "last_seen_enemy_attack", "enemy_moved_to", "enemy_vacated", "enemy_new_in_city",
           "own_unit_lost", "enemy_built", "own_city_lost", "enemy_took_village", "own_death_recency",
           "enemy_death_recency", "former_own_city")
_CACHED_IDX = [PLANES.index(n) for n in _CACHED]
_S = {n: i for i, n in enumerate(SCALARS)}
_L = {n: i for i, n in enumerate(LEGAL)}
_LEGAL_PLANES = [_P["last_seen_enemy"], _P["own_death_recency"], _P["enemy_moved_to"], _P["enemy_new_in_city"]]
_LEGAL_COLS = [_L["dst_last_seen_enemy"], _L["dst_own_death_recency"], _L["target_moved_since"], _L["target_new_in_city"]]

SEEN_DECAY, DEATH_DECAY = 0.5, 0.7
SEEN_MAX_AGE, DEATH_MAX_AGE, GHOST_MAX_AGE, GHOST_MAX_RADIUS, MAX_GHOSTS = 6, 10, 3, 6, 16
NEVER = -10 ** 6
_SEEN_LUT = (SEEN_DECAY ** np.arange(SEEN_MAX_AGE + 1)).astype(np.float32)
_DEATH_LUT = (DEATH_DECAY ** np.arange(DEATH_MAX_AGE + 1)).astype(np.float32)

# Movement per unit kind (public Polytopia stats): rider 2, knight 3, cloak 2, the naval units 2-3; others 1.
_MOVE = {3: 2, 4: 3, 38: 2, 41: 2, 42: 3, 43: 2, 44: 3, 45: 2}
_KMAX = 64
_ATTACK = np.zeros(_KMAX, np.float32)  # in warrior-health units: a warrior is 2.0
_MAXHP = np.ones(_KMAX, np.float32)    # a warrior is 10
for _k, (_a, _d, _h) in ab.UNIT_STATS.items():
    if _k < _KMAX:
        _ATTACK[_k], _MAXHP[_k] = _a / 10.0, max(1.0, _h / 10.0)


def _move_of(kind: int) -> int:
    return _MOVE.get(int(kind), 1)


def _kind_index(kind: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(kind, 0), _KMAX - 1)


_SNAP_ROWS = ("explored", "unit_kind", "unit_owner", "unit_health", "unit_kills", "unit_veteran",
              "improvement", "owner", "road")
_SNAP_INDEX: dict = {}
_PLAYER_COLS: dict = {}


class _Snap:
    """The parts of one view the memory compares ([x][y], copied out of the turn). Unit fields are only ever read
    under the own / enemy masks, which include `explored`; tile fields are zeroed off explored tiles."""
    __slots__ = ("explored", "kind", "owner", "hp", "kills", "vet", "imp", "tile_owner", "road", "city",
                 "own", "enemy", "n_own", "n_enemy", "peace")

    def __init__(self, turn, p, me: int):
        # at peace with someone (our players table): their invisible units (cloaks) are shown only then
        pf = turn.names["player_fields"]
        cols = _PLAYER_COLS.get(id(pf))
        if cols is None or cols[0] is not pf:
            cols = _PLAYER_COLS[id(pf)] = (pf, list(pf).index("seat"), list(pf).index("relation"))
        self.peace = any(r[cols[1]] not in (me, -1) and r[cols[2]] == ab.RELATION_PEACE
                         for r in np.asarray(turn.players).tolist())
        names = turn.names["tile_planes"]
        idx = _SNAP_INDEX.get(id(names))
        if idx is None or idx[0] is not names:
            idx = _SNAP_INDEX[id(names)] = (names, [list(names).index(n) for n in _SNAP_ROWS])
        size = p.size
        raw = np.asarray(turn.tiles)[idx[1]].reshape(len(_SNAP_ROWS), size, size).transpose(0, 2, 1)  # a copy
        ex = raw[0] == 1
        self.explored = ex
        kind = self.kind = raw[1]
        uo = self.owner = raw[2]
        self.hp, self.kills, self.vet = raw[3], raw[4], raw[5] > 0
        tile = np.where(ex, raw[6:9], 0)
        self.imp, self.tile_owner, self.road = tile[0], tile[1], tile[2] > 0
        self.city = ex & ab.city_grid_mask(p)
        unit = ex & (kind > 0)
        self.own = unit & (uo == me)
        self.enemy = unit & (uo > 0) & (uo != me)
        self.n_own = int(np.count_nonzero(self.own))
        self.n_enemy = int(np.count_nonzero(self.enemy))


def _new_state(size: int) -> dict:
    never = np.full((size, size), NEVER, np.int64)
    return {
        "size": size, "turn": None, "prev": None, "turn_obj": None, "decisions": 0, "ver": 0, "static": None,
        "seen_turn": never.copy(), "seen_attack": np.zeros((size, size), np.float32),
        "own_death_turn": never.copy(), "enemy_death_turn": never.copy(),
        "former_city": np.zeros((size, size), bool), "ghosts": [], "since": _empty_since(size),
        "own_lost": 0, "enemy_killed": 0, "cities_lost": 0, "cities_taken": 0, "villages_taken": 0,
        "enemy_villages": 0, "max_enemy_visible": 0,
        "last_enemy_seen": NEVER, "last_own_loss": NEVER, "last_attacked": NEVER, "last_kill": NEVER,
    }


def _empty_since(size: int) -> dict:
    z = np.zeros((size, size), bool)
    return {"moved_to": z, "vacated": z, "new_in_city": z, "own_lost": z, "built": z, "city_lost": z,
            "took_village": z, "own_damage": np.zeros((size, size), np.float32)}


def _dist_to(mask: np.ndarray, x: int, y: int) -> int:
    """Chebyshev distance from (x, y) to the nearest True tile of mask (a large number when none)."""
    xs, ys = np.nonzero(mask)
    if len(xs) == 0:
        return 10 ** 6
    return int(np.maximum(np.abs(xs - x), np.abs(ys - y)).min())


def _max_hp(snap: _Snap) -> np.ndarray:
    return _MAXHP[_kind_index(snap.kind)] + np.where(snap.vet, float(ab.VETERAN_EXTRA_HEALTH), 0.0)


def _turn_boundary(st: dict, base: _Snap, cur: _Snap, t: int, me: int) -> None:
    """What the opponent's turn changed: base is our view at our last decision of the previous turn."""
    both = base.explored & cur.explored
    same_unit = (base.kind == cur.kind) & (base.owner == cur.owner)
    e_base, e_now = base.enemy & both, cur.enemy
    moved_to = e_now & base.explored & ~(e_base & same_unit)
    vacated = e_base & ~e_now
    new_in_city = moved_to & ~e_base & cur.city & (cur.tile_owner > 0) & (cur.tile_owner != me)
    own_both = base.own & cur.own & same_unit
    own_lost = base.own & both & ~cur.own

    # Our own units cannot move, appear or kill during the opponent's turn, so an own unit on a tile it was not on
    # means a move of ours after the base snapshot that was never observed (the env ends a turn for the policy at
    # its decision cap; deferred village captures are played after the END_TURN decision). Undo what such moves
    # would otherwise be read as: an own unit standing where an enemy was is our kill, not an enemy that left;
    # a tile our unit just left is not a loss when our unit count did not drop.
    arrived = cur.own & ~base.own
    unseen_kills = np.zeros_like(vacated)
    if arrived.any():
        unseen_kills = vacated & cur.own
        vacated = vacated & ~unseen_kills
        drop = max(0, base.n_own - cur.n_own)
        excess = int(np.count_nonzero(own_lost)) - drop
        if excess > 0:  # the lost tiles nearest the arrivals were moves
            lx, ly = np.nonzero(own_lost)
            ax, ay = np.nonzero(arrived)
            d = np.maximum(np.abs(lx[:, None] - ax[None, :]), np.abs(ly[:, None] - ay[None, :])).min(axis=1)
            own_lost = own_lost.copy()
            for j in np.argsort(d, kind="stable")[:excess]:
                own_lost[lx[j], ly[j]] = False
    n_unseen_kills = int(np.count_nonzero(unseen_kills))
    if n_unseen_kills:
        st["enemy_killed"] += n_unseen_kills
        st["enemy_death_turn"][unseen_kills] = t - 1  # on our previous turn
        st["seen_turn"][unseen_kills] = NEVER
        st["last_kill"] = max(st["last_kill"], t - 1)
    own_damage = np.where(own_both, np.minimum(np.maximum((base.hp - cur.hp) / _max_hp(cur), 0.0), 1.0),
                          0.0).astype(np.float32)
    retaliation_kills = int(np.maximum(np.where(own_both, cur.kills - base.kills, 0.0), 0.0).sum())
    built = both & (cur.tile_owner != me) & (
        ((cur.imp != base.imp) & (cur.imp > 0) & (cur.imp != ab.IMPROVEMENT_CITY)) | (cur.road & ~base.road))
    city_lost = both & base.city & (base.tile_owner == me) & (cur.tile_owner != me)
    took_village = both & (base.imp == ab.IMPROVEMENT_CITY) & ~base.city & cur.city & \
        (cur.tile_owner > 0) & (cur.tile_owner != me)

    n_lost = np.count_nonzero(own_lost)
    st["own_lost"] += n_lost
    st["own_death_turn"][own_lost] = t
    if n_lost:
        st["last_own_loss"] = t
    if n_lost or own_damage.any():
        st["last_attacked"] = t
    st["enemy_killed"] += retaliation_kills
    if retaliation_kills:
        st["last_kill"] = t
    st["cities_lost"] += np.count_nonzero(city_lost)
    st["former_city"] |= city_lost
    st["enemy_villages"] += np.count_nonzero(took_village)
    # captures of ours played after the base snapshot (deferred village captures at END_TURN): nothing becomes ours
    # during the opponent's turn otherwise
    ours_now = both & cur.city & (cur.tile_owner == me)
    st["cities_taken"] += np.count_nonzero(ours_now & base.city & (base.tile_owner > 0) & (base.tile_owner != me))
    st["villages_taken"] += np.count_nonzero(ours_now & (base.imp == ab.IMPROVEMENT_CITY) & ~base.city)
    st["former_city"] &= ~ours_now

    # Ghosts: enemy units that left view (vacated, not matched by a unit that appeared in view, not killed by our
    # retaliation), at the vacated tiles nearest the clouds that the unit could reach.
    n_ghosts = np.count_nonzero(vacated) - np.count_nonzero(moved_to) - retaliation_kills
    if n_ghosts > 0:
        fog = ~cur.explored
        cands = []
        for x, y in zip(*np.nonzero(vacated)):
            k = int(base.kind[x, y])
            d = _dist_to(fog, int(x), int(y))
            if d <= _move_of(k) + 1:
                cands.append((d, int(x), int(y), k))
        cands.sort()
        for _, x, y, k in cands[:n_ghosts]:
            st["ghosts"].append((x, y, _move_of(k), t))
        st["ghosts"] = st["ghosts"][-MAX_GHOSTS:]

    st["since"] = {"moved_to": moved_to, "vacated": vacated, "new_in_city": new_in_city, "own_lost": own_lost,
                   "built": built, "city_lost": city_lost, "took_village": took_village, "own_damage": own_damage}


def _within_turn(st: dict, prev: _Snap, cur: _Snap, t: int, me: int) -> None:
    """One (or more) of our own actions happened between prev and cur."""
    killed = prev.enemy & cur.explored & ~cur.enemy
    if prev.peace and not cur.peace:
        # we broke peace: the enemy's invisible units (cloaks) left our view, alive (they stay "last seen")
        killed = np.zeros_like(killed)
    n_killed = np.count_nonzero(killed)
    if n_killed:
        st["enemy_killed"] += n_killed
        st["enemy_death_turn"][killed] = t
        st["seen_turn"][killed] = NEVER  # a dead unit is not "last seen" anywhere
        st["last_kill"] = t
    drop = prev.n_own - cur.n_own
    if drop > 0:
        st["own_lost"] += drop
        st["last_own_loss"] = st["last_attacked"] = t
        gone = prev.own & ~cur.own
        if np.count_nonzero(gone) == drop:
            st["own_death_turn"][gone] = t
    damage = st["since"]["own_damage"]
    if damage.any():
        left, arrived = prev.own & ~cur.own, cur.own & ~prev.own
        if drop == 0 and np.count_nonzero(left) == 1 and np.count_nonzero(arrived) == 1 and damage[left][0] > 0:
            damage = damage.copy()  # one unit moved: its damage goes with it
            damage[arrived], damage[left] = damage[left][0], 0.0
            st["since"] = dict(st["since"], own_damage=damage)
    n_gained = 0
    if not (np.array_equal(prev.city, cur.city) and np.array_equal(prev.tile_owner, cur.tile_owner)):  # a capture?
        gained = prev.city & cur.city & (prev.tile_owner > 0) & (prev.tile_owner != me) & (cur.tile_owner == me)
        villages = (prev.imp == ab.IMPROVEMENT_CITY) & ~prev.city & cur.city & (cur.tile_owner == me)
        n_gained, n_villages = np.count_nonzero(gained), np.count_nonzero(villages)
        st["cities_taken"] += n_gained
        st["villages_taken"] += n_villages
        n_gained += n_villages
    if n_killed or drop > 0 or n_gained:
        st["former_city"] &= ~(cur.city & (cur.tile_owner == me))
        st["ver"] += 1


def _ghost_box(g, t: int, size: int):
    x, y, mv, t0 = g
    age = t - t0
    r = min(GHOST_MAX_RADIUS, mv * (age + 1))
    return age, max(0, x - r), min(size, x + r + 1), max(0, y - r), min(size, y + r + 1)


def _ghost_plane(st: dict, explored: np.ndarray, t: int) -> np.ndarray:
    size = st["size"]
    out = np.zeros((size, size), np.float32)
    for g in st["ghosts"]:
        age, x0, x1, y0, y1 = _ghost_box(g, t, size)
        blk = out[x0:x1, y0:y1]
        np.maximum(blk, np.where(explored[x0:x1, y0:y1], 0.0, SEEN_DECAY ** age), out=blk)
    return out


def _update(st: dict, t: int, me: int, cur: _Snap) -> None:
    size = st["size"]
    prev = st["prev"]
    new_turn = st["turn"] is None or t != st["turn"]

    # Ghosts from earlier turns: expire, drop when their region is all explored, and retire one per enemy unit
    # newly sighted inside (before this step's ghosts are made, whose count already discounts those units).
    sighted = cur.enemy & ~prev.enemy if prev is not None else cur.enemy.copy()
    if prev is None or not np.array_equal(prev.enemy, cur.enemy):  # sighted, killed, or hidden again
        st["ver"] += 1
    ghosts = []
    for g in st["ghosts"]:
        age, x0, x1, y0, y1 = _ghost_box(g, t, size)
        if age > GHOST_MAX_AGE or cur.explored[x0:x1, y0:y1].all():
            continue
        hit = sighted[x0:x1, y0:y1]
        if hit.any():
            sx, sy = np.nonzero(hit)
            sighted[x0 + sx[0], y0 + sy[0]] = False
            continue
        ghosts.append(g)
    st["ghosts"] = ghosts

    if prev is not None and not new_turn:
        _within_turn(st, prev, cur, t, me)
    elif prev is not None:
        _turn_boundary(st, prev, cur, t, me)
    if new_turn:
        st["decisions"] = 0

    if cur.n_enemy:
        st["last_enemy_seen"] = t
        st["seen_turn"][cur.enemy] = t
        st["seen_attack"][cur.enemy] = _ATTACK[_kind_index(cur.kind[cur.enemy])] / 5.0
    st["max_enemy_visible"] = max(st["max_enemy_visible"], cur.n_enemy)
    st["decisions"] += 1
    st["turn"], st["prev"] = t, cur


def _since_turns(t: int, last: int) -> float:
    return 2.0 if last == NEVER else min(2.0, max(0, t - last) / 10.0)


_UNIT_MOVE_KINDS = ("Move", "Attack", "Capture", "Disband", "HealOthers", "Recover", "Promote", "ExamineRuins")


_KIND_TABLES: dict = {}


def _kind_tables(kinds: dict):
    """Lookup tables over move kind ids: destination kind (1 Move, 2 Attack, 3 Capture) and "a unit acts"."""
    cached = _KIND_TABLES.get(id(kinds))
    if cached is not None and cached[0] is kinds:
        return cached[1]
    n = max(kinds.values()) + 1
    dst, unit = np.zeros(n, np.int64), np.zeros(n, bool)
    for name, code in (("Move", 1), ("Attack", 2), ("Capture", 3)):
        if name in kinds:
            dst[kinds[name]] = code
    for name in _UNIT_MOVE_KINDS:
        if name in kinds:
            unit[kinds[name]] = True
    tables = (dst, unit, kinds.get("Capture", -99))
    _KIND_TABLES[id(kinds)] = (kinds, tables)
    return tables


def _legal_tiles(turn, tr, size: int):
    """Per legal action, from the arena move it stands for (translate_moves' mapping, vectorised): destination
    kind (0 none, 1 MOVE dst, 2 ATTACK/CONVERT target, 3 CAPTURE tile), the destination's flat [x][y] index and
    the acting unit's flat index (-1 where there is none)."""
    dst_table, unit_table, capture = _kind_tables(turn.names["kinds"])
    moves = np.asarray(turn.moves)[np.asarray(tr.arena_index, dtype=np.int64)]
    cols = turn.names["move_fields"]
    kid = np.minimum(np.maximum(moves[:, cols.index("kind")], 0), len(dst_table) - 1)
    srct, dstt = moves[:, cols.index("source")], moves[:, cols.index("target")]
    tile = np.where((kid == capture) & (dstt < 0), srct, dstt)
    kind = np.where(tile >= 0, dst_table[kid], 0)
    tile = np.maximum(tile, 0)
    dst = (tile % size) * size + tile // size
    src = np.where(unit_table[kid] & (srct >= 0), (srct % size) * size + srct // size, -1)
    return kind, dst, src


def compute(ctx) -> dict:
    size, legal = ctx.size, ctx.tr.legal
    planes = np.zeros((len(PLANES), size, size), np.float32)
    scalars = np.zeros(len(SCALARS), np.float32)
    lg = np.zeros((len(legal), len(LEGAL)), np.float32)
    if ctx.memory is None:
        return {"planes": planes, "scalars": scalars, "legal": lg}

    st = ctx.memory.get("memory")
    if st is None or st.get("size") != size or (st["turn"] is not None and ctx.turns_ended < st["turn"]):
        # first decision, or a memory dict reused for a new game (turns went backwards): start afresh
        st = ctx.memory["memory"] = _new_state(size)
    me = ctx.me
    if st["turn_obj"] is not ctx.turn:  # the same decision computed twice must not count twice
        _update(st, int(ctx.turns_ended), me, _Snap(ctx.turn, ctx.p, me))
        st["turn_obj"] = ctx.turn
    cur, t, since = st["prev"], int(st["turn"]), st["since"]

    # --- planes and scalars that change only at a turn boundary, when an enemy unit is sighted or dies, or when
    # one of ours dies or a city changes hands: cached per (turn, version) --------------------------------------
    key = (t, st["ver"])
    if st["static"] is None or st["static"][0] != key:
        block = np.zeros((len(_CACHED), size, size), np.float32)
        age = t - st["seen_turn"]
        gone = (st["seen_turn"] != NEVER) & (age <= SEEN_MAX_AGE) & ~cur.enemy & cur.explored
        # 1 the first turn the unit is missing, halving each further turn
        decay = np.where(gone, _SEEN_LUT[np.minimum(np.maximum(age - 1, 0), SEEN_MAX_AGE)], 0.0)
        block[0] = decay
        block[1] = decay * st["seen_attack"]
        block[2] = since["moved_to"] & cur.enemy
        block[3] = since["vacated"] & ~cur.enemy
        block[4] = since["new_in_city"] & cur.enemy
        block[5] = since["own_lost"]
        block[6] = since["built"]
        block[7] = since["city_lost"] & (cur.tile_owner != me)
        block[8] = since["took_village"]
        for j, k in ((9, "own_death_turn"), (10, "enemy_death_turn")):
            a = t - st[k]
            block[j] = np.where((st[k] != NEVER) & (a <= DEATH_MAX_AGE),
                                _DEATH_LUT[np.minimum(np.maximum(a, 0), DEATH_MAX_AGE)], 0.0)
        block[11] = st["former_city"]
        counts = np.count_nonzero(block[2:9].reshape(7, -1), axis=1)
        sc = np.zeros(len(SCALARS), np.float32)
        sc[_S["has_memory"]] = 1.0
        sc[_S["enemy_ever_seen"]] = float(st["last_enemy_seen"] != NEVER)
        sc[_S["turns_since_enemy_seen"]] = _since_turns(t, st["last_enemy_seen"])
        sc[_S["enemy_visible_max"]] = st["max_enemy_visible"] / 10.0
        sc[_S["enemy_moved_count"]] = counts[0] / 10.0
        sc[_S["enemy_vacated_count"]] = counts[1] / 10.0
        sc[_S["enemy_new_in_city_count"]] = counts[2] / 5.0
        sc[_S["own_lost_since"]] = counts[3] / 5.0
        sc[_S["enemy_built_count"]] = counts[4] / 5.0
        sc[_S["own_cities_lost_since"]] = np.count_nonzero(since["city_lost"]) / 2.0
        sc[_S["enemy_took_villages_since"]] = counts[6] / 2.0
        sc[_S["own_units_lost_total"]] = st["own_lost"] / 10.0
        sc[_S["enemy_killed_total"]] = st["enemy_killed"] / 10.0
        sc[_S["kill_balance"]] = min(1.0, max(-1.0, (st["enemy_killed"] - st["own_lost"]) / 10.0))
        sc[_S["own_cities_lost_total"]] = st["cities_lost"] / 4.0
        sc[_S["enemy_cities_taken_total"]] = st["cities_taken"] / 4.0
        sc[_S["villages_taken_total"]] = st["villages_taken"] / 5.0
        sc[_S["enemy_villages_taken_total"]] = st["enemy_villages"] / 5.0
        sc[_S["turns_since_own_loss"]] = _since_turns(t, st["last_own_loss"])
        sc[_S["turns_since_attacked"]] = _since_turns(t, st["last_attacked"])
        sc[_S["turns_since_kill"]] = _since_turns(t, st["last_kill"])
        st["static"] = (key, block, sc)
    _, block, sc = st["static"]
    planes[_CACHED_IDX] = block
    scalars[:] = sc

    # --- per decision -------------------------------------------------------------------------------------------
    ghost = _ghost_plane(st, cur.explored, t) if st["ghosts"] else None
    ghost_any = ghost is not None and bool(ghost.any())
    if ghost_any:
        planes[_P["enemy_ghost"]] = ghost
    damage = since["own_damage"] * cur.own
    planes[_P["own_damage_taken"]] = damage
    damaged = np.count_nonzero(damage)
    scalars[_S["ghost_count"]] = len(st["ghosts"]) / 5.0
    scalars[_S["own_damaged_count"]] = damaged / 5.0
    scalars[_S["own_damage_sum"]] = float(damage.sum()) / 5.0 if damaged else 0.0
    scalars[_S["decisions_this_turn"]] = st["decisions"] / 20.0
    np.clip(scalars, -1.0, 2.0, out=scalars)

    # --- legal (skipped when every plane it reads is zero, as early in a game) -------------------------------
    if legal and (ghost_any or damaged or block[11].any() or planes[_LEGAL_PLANES].any()):
        kind, di, src = _legal_tiles(ctx.turn, ctx.tr, size)
        has_dst, has_src, si = kind > 0, src >= 0, np.maximum(src, 0)
        near_ghost = ghost
        if ghost_any:
            near_ghost = ghost.copy()
            padded = np.pad(ghost, 1)
            for dx in (0, 1, 2):
                for dy in (0, 1, 2):
                    np.maximum(near_ghost, padded[dx:dx + size, dy:dy + size], out=near_ghost)
        flat = planes.reshape(len(PLANES), size * size)
        vals = flat[_LEGAL_PLANES][:, di]  # [4, n]: last_seen, own_death, moved_to, new_in_city at destinations
        vals[:2] *= has_dst
        vals[2:] *= kind == 2
        lg[:, _LEGAL_COLS] = vals.T
        if ghost_any:
            lg[:, _L["dst_near_ghost"]] = np.where(has_dst, near_ghost.reshape(-1)[di], 0.0)
        lg[:, _L["src_damaged_since"]] = np.where(has_src, flat[_P["own_damage_taken"]][si], 0.0)
        if st["former_city"].any():
            lg[:, _L["recapture_former_city"]] = np.where(kind == 3, st["former_city"].reshape(-1)[di], 0.0)
    return {"planes": planes, "scalars": scalars, "legal": lg}
