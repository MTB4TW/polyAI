"""Threat group: where the visible enemy can hit next turn, where we can hit now and next turn, coarse defence, and
per-action destination danger (polybots_extra, CHANGELOG 117).

Movement model (a public-rules approximation, checked against our own units' legal moves in
tools/tests/test_polybots_extra_threat.py):
  * movement, attack range and dash per unit kind from public Polytopia 2.x unit stats (MOVE_RANGE below), attack
    from tools/arena_bot.UNIT_STATS; unknown kinds move 1, range 1, dash;
  * costs in half steps: a step costs 2; a step from a road (or city) tile onto a road (or city) tile costs 1,
    roads counting only outside the opponent's territory; a unit with any movement left can still take one
    ordinary step;
  * an ordinary step into forest, mountain or mangrove, or any step into a tile next to an opponent unit (zone of
    control), ends the move; a land unit entering a port embarks (ends); a naval unit can step onto land (ends);
  * opponent units block; own units can be passed but not stopped on;
  * our units cannot enter unexplored tiles or (without Climbing) mountains; the enemy is assumed to be able to
    (it may have explored them and have the tech), so its threat errs toward overestimating;
  * units with dash can attack after moving (reach, then range); the others only where they stand (range);
  * the enemy's next turn starts with full movement; our "now" map uses the exact legal MOVE destinations, counts
    only units with a legal MOVE, ATTACK or CONVERT (a unit trained this turn has none), and is empty when no
    ATTACK, CONVERT or BREAK_PEACE is legal and no rival is at war (peace, or the engine's relation 3);
  * defence: terrain 1.5 with the tech, a city 1.5 (walled 4) only for the city's own side, as the engine's
    defence output gives for fortifying units (swordsmen, mind benders and cloaks get no city bonus).

Only the mover's own view is read (ctx.turn, ctx.tr), and only explored tiles. No memory is kept, so ctx.memory may
be None. Boards are Python-int bitboards (bit y * (size + 1) + x, one guard column): a numpy call costs more than
a whole bitboard flood fill on these small boards.
"""

from __future__ import annotations

import numpy as np

from tools import arena_bot as ab

PLANES = (
    "enemy_threat_count",       # visible enemy units that could attack the tile next turn, / 4, clip 2
    "enemy_threat_max_attack",  # strongest attack stat among them, / 50 (warrior 20 -> 0.4, giant 50 -> 1)
    "enemy_move_reach",         # visible enemy units that could end a move on the tile next turn, / 4, clip 2
    "enemy_zoc",                # 1 on or next to a visible enemy unit: our movement stops there
    "own_attack_now",           # own units that can still attack the tile this turn (legal moves + range), / 4;
                                # only units with a legal MOVE / ATTACK / CONVERT, and 0 when no fight can start
    "own_threat_next",          # own units that could attack the tile next turn (the same model), / 4
    "own_zoc",                  # 1 on or next to an own unit: enemy movement stops there
    "defence_own",              # our (fortifying) unit's bonus there given our techs: (bonus - 1) / 3; 1.5 -> 0.167,
                                # walled city 1; the city bonus only in our own cities
    "defence_enemy_max",        # the bonus an enemy unit could get there with every tech (city bonus: its cities)
)

SCALARS = (
    "own_units_threatened_frac",     # own units on tiles with enemy_threat_count > 0 / own units (0 if none)
    "own_units_threatened",          # their count / 8, clip 2
    "own_cities_enemy_reachable",    # own cities an enemy unit could step onto next turn / 4, clip 2
    "own_capital_enemy_reachable",   # 1 if an enemy unit could step onto our capital next turn
    "nearest_enemy_to_own_unit",     # min Chebyshev distance own unit - visible enemy unit / size (1 if none)
    "nearest_enemy_to_own_city",     # min distance own city - visible enemy unit / size (1 if none)
    "nearest_enemy_to_own_capital",  # min distance own capital - visible enemy unit / size (1 if none)
    "enemy_units_attackable_now",    # visible enemy units inside own_attack_now / 8, clip 2
    "enemy_units_threatened_next",   # visible enemy units inside own_threat_next / visible enemy units
    "enemy_units_in_own_territory",  # visible enemy units on tiles we own / 4, clip 2
    "own_units_in_enemy_territory",  # own units on tiles an enemy owns / 4, clip 2
    "enemy_visible",                 # 1 if any enemy unit is visible
)

LEGAL = (
    "src_threat_count",              # any unit action: enemy_threat_count at the acting unit's tile
    "src_threat_max_attack",         # any unit action: enemy_threat_max_attack there
    "move_dst_threat_count",         # MOVE: enemy_threat_count at the destination
    "move_dst_threat_max_attack",    # MOVE: enemy_threat_max_attack at the destination
    "move_threat_delta",             # MOVE: (threat count at dst - at src) / 4, clip [-1, 1]
    "move_dst_adjacent_enemy",       # MOVE: visible enemy units within 1 of the destination / 4
    "move_enters_enemy_zoc",         # MOVE: 1 if the destination is next to an enemy unit and the source is not
    "move_dst_defence",              # MOVE: defence_own at the destination
    "move_defence_delta",            # MOVE: defence_own at dst - at src, in [-1, 1]
    "move_vacates_city_enemy_near",  # MOVE: 1 if the unit leaves an own city an enemy unit could enter next turn
    "move_dst_attack_targets",       # MOVE: visible enemy units within the mover's range of the destination / 4
    "move_can_attack_after",         # MOVE: 1 if the mover can attack after it (dash, not attacked, a fight can
                                     # start this turn) and has a target
    "move_dst_own_support",          # MOVE: other own units within 1 of the destination / 4
    "move_delta_enemy_capital",      # MOVE: (Chebyshev to the enemy capital from dst - from src) / 3; 0 if unseen
    "move_delta_own_capital",        # MOVE: the same toward our capital; 0 if we have none
    "attack_target_tile_threat",     # ATTACK: enemy units other than the target that could hit its tile next turn / 4
)

# Engine unit kind -> (movement, range, dash): public Polytopia 2.x stats.
MOVE_RANGE = {
    2: (1, 1, True),    # warrior
    3: (2, 1, True),    # rider
    4: (3, 1, True),    # knight
    5: (1, 1, False),   # defender
    8: (1, 3, False),   # catapult
    9: (1, 2, True),    # archer
    10: (1, 1, False),  # mind bender (its attack converts)
    11: (1, 1, True),   # swordsman
    12: (1, 1, True),   # giant
    37: (1, 1, True),   # dagger
    38: (2, 1, True),   # cloak
    40: (2, 1, True),   # pirate
    41: (2, 3, False),  # bomber
    42: (3, 2, True),   # scout (ship)
    43: (2, 1, True),   # raft / transport (attack 0: no threat)
    44: (3, 1, True),   # rammer
    45: (2, 1, True),   # juggernaut
}
DEFAULT_MOVE_RANGE = (1, 1, True)
CONVERTERS = (ab.UNIT_MIND_BENDER,)  # attack 0 but still a threat

TERRAIN_SHALLOW, TERRAIN_OCEAN, TERRAIN_MOUNTAIN, TERRAIN_FOREST, TERRAIN_MANGROVE = 1, 2, 4, 5, 8
IMPROVEMENT_PORT = 8
TECH_CLIMBING, TECH_ARCHERY, TECH_AQUATISM = 20, 18, 12
COUNT_SCALE, ATTACK_SCALE, UNITS_SCALE = 4.0, 50.0, 8.0
CITY_BONUS, WALL_BONUS, TERRAIN_BONUS = 0.5, 3.0, 0.5   # bonus - 1: city 1.5, walled city 4, terrain 1.5

_N_PLANES, _N_SCALARS, _N_LEGAL = len(PLANES), len(SCALARS), len(LEGAL)
_SI = {n: i for i, n in enumerate(SCALARS)}
_LI = {n: i for i, n in enumerate(LEGAL)}

# rows of the per-tile matrix: the 9 PLANES, then auxiliary rows the legal features read: 9 enemy units within 1,
# 10 own units within 1, 11 own city an enemy unit can step onto, 12-14 own unit of range 1 / 2 / 3+, 15 own unit
# that can still attack after a move, 16 enemy unit that threatens, 17-18 enemy units within 2 / 3, 19-20 Chebyshev
# distance to the enemy capital / our capital
_N_ROWS = _N_PLANES + 12
_ROW_CAPS = np.array([2.0, 1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.0] + [1e9] * 12, np.float32)[:, None]
_WITHIN_ROWS = np.array([9, 17, 18])


def _legal_map():
    """The linear part of the legal features: [len(LEGAL), 2 * _N_ROWS + 1] over (rows at src, rows at dst, near)."""
    m = np.zeros((_N_LEGAL, 2 * _N_ROWS + 1), np.float32)
    S, D, NEAR = 0, _N_ROWS, 2 * _N_ROWS
    m[0, S + 0] = m[1, S + 1] = m[2, D + 0] = m[3, D + 1] = 1.0
    m[4, D + 0], m[4, S + 0] = 1.0, -1.0                      # threat delta (already / 4)
    m[5, D + 9] = 1.0 / COUNT_SCALE                           # adjacent enemy units
    m[7, D + 7] = 1.0                                         # defence at dst
    m[8, D + 7], m[8, S + 7] = 1.0, -1.0                      # defence delta
    m[9, S + 11] = 1.0                                        # vacates an own city an enemy can reach
    m[12, D + 10], m[12, NEAR] = 1.0 / COUNT_SCALE, -1.0 / COUNT_SCALE  # own support, the mover excluded
    m[13, D + 19], m[13, S + 19] = 1.0 / 3.0, -1.0 / 3.0      # toward the enemy capital
    m[14, D + 20], m[14, S + 20] = 1.0 / 3.0, -1.0 / 3.0      # toward our capital
    m[15, D + 0], m[15, D + 16] = 1.0, -1.0 / COUNT_SCALE     # other enemy threats on the target tile
    return m


def _legal_masks():
    """[len(LEGAL), 4]: which features apply to action code 0 (none), 1 MOVE, 2 ATTACK, 3 other unit action."""
    m = np.zeros((_N_LEGAL, 4), np.float32)
    m[0:2, 1:4] = 1.0
    m[2:15, 1] = 1.0
    m[15, 2] = 1.0
    return m


_LEGAL_MAP, _LEGAL_MASKS = _legal_map(), _legal_masks()
_LEGAL_HI = np.array([[1.0 if n in ("move_threat_delta", "move_defence_delta", "move_delta_enemy_capital",
                                     "move_delta_own_capital") else 2.0] for n in LEGAL], np.float32)

_PROFILE = {}
for _k in range(-1, 256):
    _m, _r, _d = MOVE_RANGE.get(_k, DEFAULT_MOVE_RANGE)
    _a = float(ab.UNIT_STATS.get(_k, (20, 0, 0))[0]) if _k > 0 else 0.0
    _PROFILE[_k] = (_m, _r, _d, _a, _k > 0 and (_a > 0 or _k in CONVERTERS))
_NO_UNIT = _PROFILE[0]


def unit_profile(kind: int) -> tuple:
    """(movement, range, dash, attack, threat) of an engine unit kind."""
    return _PROFILE.get(int(kind), _PROFILE[255])


class Geometry:
    """Bitboard geometry for one board size: bit y * w + x with w = size + 1 (a guard column at x = size)."""

    _cache: dict = {}

    def __new__(cls, size: int):
        g = cls._cache.get(size)
        if g is None:
            g = super().__new__(cls)
            g.size, g.w = size, size + 1
            g.board = sum(((1 << size) - 1) << (y * g.w) for y in range(size))
            g.nbytes = (size * g.w + 7) // 8
            g.tile_range = np.arange(size * size)
            cls._cache[size] = g
        return g

    def dil(self, a: int) -> int:
        """Chebyshev-1 dilation."""
        board, w = self.board, self.w
        b = a | (((a << 1) | (a >> 1)) & board)
        return b | (((b << w) | (b >> w)) & board)

    def unpack(self, ints: list) -> np.ndarray:
        """K bitboards -> [K, size*size] float32 (tile index y * size + x)."""
        s, nb = self.size, self.nbytes
        buf = b"".join(v.to_bytes(nb, "little") for v in ints)
        bits = np.unpackbits(np.frombuffer(buf, np.uint8).reshape(len(ints), nb), axis=1, bitorder="little")
        return bits[:, :s * self.w].reshape(len(ints), s, self.w)[:, :, :s].reshape(len(ints), s * s)

    def tile(self, bit: int) -> int:
        return (bit // self.w) * self.size + bit % self.w

    def bit(self, tile: int) -> int:
        return (tile // self.size) * self.w + tile % self.size


def _count_add(counter: list, m: int) -> None:
    """Add bitboard m into a bit-sliced per-tile counter (least significant slice first)."""
    i = 0
    while m:
        if i == len(counter):
            counter.append(m)
            return
        c = counter[i]
        counter[i], m = c ^ m, c & m
        i += 1


def _bits(m: int) -> list:
    out = []
    while m:
        low = m & -m
        out.append(low.bit_length() - 1)
        m ^= low
    return out


_EQ = (("explored", 1), ("terrain", TERRAIN_SHALLOW), ("terrain", TERRAIN_OCEAN), ("terrain", TERRAIN_MOUNTAIN),
       ("terrain", TERRAIN_FOREST), ("terrain", TERRAIN_MANGROVE), ("improvement", ab.IMPROVEMENT_CITY),
       ("improvement", IMPROVEMENT_PORT), ("road", 1), ("city_wall", 1), ("unit_moved", 1), ("unit_attacked", 1))
_ME = ("owner", "unit_owner", "capital_of")                # == viewer
_POS = ("owner", "unit_kind", "unit_owner", "capital_of")   # > 0
_BIG = 1 << 14
_MASK_SPECS: dict = {}


def _mask_spec(names, size: int, me: int) -> tuple:
    """Gather indices and [lo, hi] bounds that turn the tile planes into every boolean mask Board needs, laid out
    as bitboard rows (guard column included: its bounds can never hold). One gather and three compares."""
    key = (tuple(names), size, me)
    spec = _MASK_SPECS.get(key)
    if spec is None:
        idx = {n: i for i, n in enumerate(key[0])}
        w = size + 1
        rows = ([(idx[p], v, v) for p, v in _EQ] + [(idx[p], me, me) for p in _ME] + [(idx[p], 1, _BIG) for p in _POS]
                + [(idx["ruling_city"], None, None), (idx["ruling_city"], -_BIG, -1)])
        k = len(rows)
        col = np.zeros((size, w), np.int64)
        col[:, :size] = np.arange(size * size).reshape(size, size)
        guard = np.zeros((size, w), bool)
        guard[:, size:] = True
        col, guard = col.reshape(-1), guard.reshape(-1)
        lo = np.zeros((k, size * w), np.int32)
        hi = np.zeros((k, size * w), np.int32)
        for i, (_, a, b) in enumerate(rows):
            if a is None:  # ruling city == this tile
                lo[i], hi[i] = col, col
            else:
                lo[i], hi[i] = a, b
        lo[:, guard], hi[:, guard] = 1, 0
        spec = _MASK_SPECS[key] = (idx, np.array([r[0] for r in rows])[:, None], col[None, :], lo, hi)
    return spec


def _at_peace(turn, me: int) -> bool:
    """Whether the viewer is at peace with every other seat its players table lists (polybots-engine relation)."""
    fields = list(turn.names["player_fields"])
    seat_i, rel_i = fields.index("seat"), fields.index("relation")
    others = [row for row in np.asarray(turn.players).tolist() if row[seat_i] > 0 and row[seat_i] != me]
    return bool(others) and all(row[rel_i] == ab.RELATION_PEACE for row in others)


class Side:
    """One side's visible units: bitboard bits, tiles (y * size + x), coordinates and kinds."""

    def __init__(self, g: Geometry, mask: int, kind_list: list):
        self.mask = mask
        self.bits = _bits(mask)
        self.tiles = [g.tile(b) for b in self.bits]
        self.xy = [(t % g.size, t // g.size) for t in self.tiles]
        self.kinds = [kind_list[t] for t in self.tiles]
        self.index = {t: i for i, t in enumerate(self.tiles)}


class Board:
    """Everything the model needs from the mover's own view, as bitboards (explored tiles only)."""

    def __init__(self, ctx):
        turn = ctx.turn
        s = self.size = int(turn.size)
        g = self.g = Geometry(s)
        self.me = me = ctx.me
        idx, rows, cols, lo, hi = _mask_spec(turn.names["tile_planes"], s, me)
        tiles = np.asarray(turn.tiles)
        v = tiles[rows, cols]
        raw = np.packbits((v >= lo) & (v <= hi), axis=1, bitorder="little").tobytes()
        nb = g.nbytes
        ints = [int.from_bytes(raw[i * nb:(i + 1) * nb], "little") for i in range(len(lo))]
        no_ruler = ints.pop()
        ints[-1] |= no_ruler  # ruling city is this tile, or none
        ex = ints[0]
        (t_sh, t_oc, t_mo, t_fo, t_ma, i_city, i_port, road, wall, moved, attacked, own_tile, uown_me, cap_me,
         owner_pos, kind_pos, uown_pos, cap_pos, rul_self) = (v & ex for v in ints[1:])
        self.ex = ex
        self.water = t_sh | t_oc
        self.mountain = t_mo
        self.forest = t_fo | t_ma
        self.city = city = i_city & owner_pos & rul_self
        self.wall = city & wall
        self.port = i_port
        self.roadlike = road | i_city  # cities and villages count as road tiles
        self.owner_me = own_tile
        self.owner_enemy = owner_pos & ~own_tile
        self.own_capital = city & cap_me
        self.enemy_capital = city & cap_pos & ~cap_me
        self.own_city = city & own_tile
        self.enemy_city = city & ~own_tile
        kind_list = tiles[idx["unit_kind"]].tolist()
        self.own = Side(g, kind_pos & uown_me, kind_list)
        self.enemy = Side(g, kind_pos & uown_pos & ~uown_me, kind_list)
        self.own_moved = [bool((moved >> b) & 1) for b in self.own.bits]
        self.own_attacked = [bool((attacked >> b) & 1) for b in self.own.bits]
        self.techs = {t for t in np.asarray(turn.tech).reshape(-1).tolist() if t >= 0}
        self.own_zoc = g.dil(self.own.mask)
        self.enemy_zoc = g.dil(self.enemy.mask)
        # zone of control applies only at war: at peace units walk past each other
        self.peace = _at_peace(turn, me)
        self.zoc_on = 0 if self.peace else g.board
        # the city bonus only holds in a city of the unit's own side (checked against the engine's defence output:
        # a unit standing in a rival's city gets 1.0)
        terrain_any = (self.forest | self.mountain | self.water) & ~self.enemy_city
        terrain_own = ((self.forest if TECH_ARCHERY in self.techs else 0)
                       | (self.mountain if TECH_CLIMBING in self.techs else 0)
                       | (self.water if TECH_AQUATISM in self.techs else 0)) & ~self.own_city
        self.terrain_own, self.terrain_any = terrain_own, terrain_any

    def reach(self, enemy_side: bool, climb=None):
        """Next-turn model for each unit of one side with full movement: per unit (stand, cover) bitboards, the
        tiles it could end a move on and the tiles it could attack (0 for a unit that cannot attack)."""
        g = self.g
        side, opp = (self.enemy, self.own) if enemy_side else (self.own, self.enemy)
        if not side.bits:
            return [], []
        board, dil = g.board, g.dil
        zoc = (self.own_zoc if enemy_side else self.enemy_zoc) & self.zoc_on
        if enemy_side:
            road = self.roadlike & ~self.owner_me
            climb = True if climb is None else climb
            known = board
        else:
            road = self.roadlike & ~self.owner_enemy
            climb = (TECH_CLIMBING in self.techs) if climb is None else climb
            known = self.ex
        land = board & ~self.water
        pass_land = (land | self.port) & ~opp.mask & known
        if not climb:
            pass_land &= ~self.mountain
        pass_water = board & ~opp.mask & known
        stop_land = zoc | self.forest | self.mountain | self.port
        stop_water = zoc | (land & self.ex)
        road_land = road & pass_land
        stands, covers = [], []
        mates = side.mask
        for bit, kind in zip(side.bits, side.kinds):
            move, rng, dash, _, threat = _PROFILE.get(kind, _NO_UNIT)
            src = 1 << bit
            if (self.water >> bit) & 1:
                passable, stop, rd = pass_water, stop_water, 0
            else:
                passable, stop, rd = pass_land, stop_land, road_land
            budget = 2 * move
            reached = src
            cont = [src]
            for h in range(1, budget + 1):
                c1 = cont[h - 1]
                c2 = cont[h - 2] if h >= 2 else 0
                if h == budget:
                    c2 |= c1  # one half step left still allows an ordinary step
                if not (c2 or c1):
                    break
                normal = dil(c2) & passable & ~reached if c2 else 0
                along = dil(c1 & rd) & rd & ~reached if (rd and c1 & rd) else 0
                reached |= normal | along
                cont.append((normal & ~stop) | (along & ~zoc))
            stand = reached & ~(mates & ~src)
            stands.append(stand)
            if threat:
                cover = stand if dash else src
                for _ in range(rng):
                    cover = dil(cover)
                covers.append(cover)
            else:
                covers.append(0)
        return stands, covers


_ACTING = ("MOVE", "ATTACK", "CONVERT")      # unit actions that show the unit can still move or attack this turn
_HOSTILE = ("ATTACK", "CONVERT", "BREAK_PEACE")


def _scan_legal(legal, size):
    """(parsed, acting, hostile): per legal action (code, src tile, dst tile, near), code 0 none, 1 MOVE, 2 ATTACK,
    3 other unit action, tiles y * size + x (0 where absent: the code masks them), near 1 if a MOVE goes to a tile
    next to its source; the set of source tiles with a MOVE, ATTACK or CONVERT; and whether any action can start a
    fight this turn (ATTACK, CONVERT or BREAK_PEACE)."""
    out, acting, hostile = [], set(), False
    none = (0, 0, 0, 0)
    for a in legal:
        t = a["type"]
        if t in _HOSTILE:
            hostile = True
        if "unit_id" not in a:
            out.append(none)
            continue
        x, y = a.get("src_x", -1), a.get("src_y", -1)
        if not (0 <= x < size and 0 <= y < size):
            out.append(none)
            continue
        src = y * size + x
        if t in _ACTING:
            acting.add(src)
        if t == "MOVE":
            dx, dy = a["dst_x"], a["dst_y"]
            out.append((1, src, dy * size + dx, int(abs(dx - x) <= 1 and abs(dy - y) <= 1)))
        elif t == "ATTACK":
            out.append((2, src, a["target_y"] * size + a["target_x"], 0))
        else:
            out.append((3, src, 0, 0))
    return out, acting, hostile


def _parse_legal(legal, size):
    return _scan_legal(legal, size)[0]


def _attacks_blocked(turn, me: int, hostile: bool) -> bool:
    """No attack is possible this turn: no ATTACK, CONVERT or BREAK_PEACE is legal and every known rival is not at
    war (relation != 0: peace, or the engine's state 3, in which neither attacks nor breaking peace are offered)."""
    if hostile:
        return False
    fields = list(turn.names["player_fields"])
    seat_i, rel_i = fields.index("seat"), fields.index("relation")
    others = [row for row in np.asarray(turn.players).tolist() if row[seat_i] > 0 and row[seat_i] != me]
    return bool(others) and all(row[rel_i] != 0 for row in others)


def compute(ctx) -> dict:
    b = Board(ctx)
    g, s = b.g, b.size
    n = s * s
    legal = ctx.tr.legal
    dil = g.dil
    scalars = [0.0] * _N_SCALARS

    # the visible enemy's next turn
    e_stands, e_covers = b.reach(enemy_side=True)
    threat_c, reach_c, adj_enemy_c = [], [], []
    threat_any = reach_any = 0
    by_attack: dict = {}
    for bit, kind, stand, cover in zip(b.enemy.bits, b.enemy.kinds, e_stands, e_covers):
        _count_add(threat_c, cover)
        _count_add(reach_c, stand)
        _count_add(adj_enemy_c, dil(1 << bit))
        threat_any |= cover
        reach_any |= stand
        if cover:
            att = _PROFILE.get(kind, _NO_UNIT)[3]
            by_attack[att] = by_attack.get(att, 0) | cover
    max_layers, seen = [], 0
    for att in sorted(by_attack, reverse=True):
        max_layers.append((att, by_attack[att] & ~seen))
        seen |= by_attack[att]

    # own units: this turn from the exact legal MOVE destinations, next turn from the model
    # a unit counts only if it can still act (a legal MOVE, ATTACK or CONVERT: a unit trained this turn has none)
    # and only when a fight can start this turn
    parsed, acting, hostile = _scan_legal(legal, s)
    blocked = _attacks_blocked(ctx.turn, b.me, hostile)
    own_index = b.own.index
    pos = [1 << bt for bt in b.own.bits]
    for code, src, dst, _ in parsed:
        if code == 1:
            u = own_index.get(src)
            if u is not None:
                pos[u] |= 1 << g.bit(dst)
    now_c, adj_own_c = [], []
    now_any = 0
    own_prof = [_PROFILE.get(k, _NO_UNIT) for k in b.own.kinds]
    for u, bit in enumerate(b.own.bits):
        _count_add(adj_own_c, dil(1 << bit))
        move, rng, dash, _, threat = own_prof[u]
        if (blocked or not threat or b.own_attacked[u] or (b.own_moved[u] and not dash)
                or b.own.tiles[u] not in acting):
            continue
        cover = pos[u] if dash else 1 << bit
        for _ in range(rng):
            cover = dil(cover)
        _count_add(now_c, cover)
        now_any |= cover
    _, o_covers = b.reach(enemy_side=False)
    next_c = []
    next_any = 0
    for cover in o_covers:
        _count_add(next_c, cover)
        next_any |= cover

    # every per-tile output is a weighted sum of bitboards: one unpack, one matrix product
    rows, w_row, w_val = [], [], []   # per bitboard: the output row it adds to, and its weight

    def add(out_row, ints, scale, binary=False):
        for i, m in enumerate(ints):
            rows.append(m)
            w_row.append(out_row)
            w_val.append(scale if binary else scale * (1 << i))

    add(0, threat_c, 1.0 / COUNT_SCALE)
    for att, m in max_layers:
        add(1, [m], att / ATTACK_SCALE)
    add(2, reach_c, 1.0 / COUNT_SCALE)
    add(3, [b.enemy_zoc], 1.0)
    add(4, now_c, 1.0 / COUNT_SCALE)
    add(5, next_c, 1.0 / COUNT_SCALE)
    add(6, [b.own_zoc], 1.0)
    for out_row, terrain, cities in ((7, b.terrain_own, b.own_city), (8, b.terrain_any, b.enemy_city)):
        add(out_row, [cities], CITY_BONUS / 3.0)       # defence: (bonus - 1) / 3
        add(out_row, [cities & b.wall], (WALL_BONUS - CITY_BONUS) / 3.0)
        add(out_row, [terrain], TERRAIN_BONUS / 3.0)
    add(9, adj_enemy_c, 1.0)     # auxiliary outputs for the legal features
    add(10, adj_own_c, 1.0)
    add(11, [b.own_city & reach_any], 1.0)
    # per own unit: range indicators, whether it can still attack after a move; enemy threat units
    range_is = [0, 0, 0]
    fresh = 0
    for u, bit in enumerate(b.own.bits):
        _, rng, dash, _, threat = own_prof[u]
        range_is[min(rng, 3) - 1] |= 1 << bit
        if dash and threat and not b.own_attacked[u] and not blocked:
            fresh |= 1 << bit
    add(12, range_is[:1], 1.0)
    add(13, range_is[1:2], 1.0)
    add(14, range_is[2:], 1.0)
    add(15, [fresh], 1.0)
    add(16, [sum(1 << bt for bt, k in zip(b.enemy.bits, b.enemy.kinds) if _PROFILE.get(k, _NO_UNIT)[4])], 1.0)
    for r, out_row, need in ((2, 17, range_is[1]), (3, 18, range_is[2])):  # enemy units within r (r = 1: row 9)
        if need and b.enemy.bits:
            within = []
            for bit in b.enemy.bits:
                m = 1 << bit
                for _ in range(r):
                    m = dil(m)
                _count_add(within, m)
            add(out_row, within, 1.0)
    for out_row, mask in ((19, b.enemy_capital), (20, b.own_capital)):  # Chebyshev distance fields
        if mask:
            grown, board = mask, g.board
            while grown != board:
                add(out_row, [board & ~grown], 1.0)
                grown = dil(grown)
    w = np.zeros((_N_ROWS, len(rows)), np.float32)
    w[w_row, range(len(rows))] = w_val
    flat = w @ g.unpack(rows)
    flat = np.minimum(flat, _ROW_CAPS).round(6)  # drop float residue of the weighted sums (fused multiply-adds)
    planes = np.ascontiguousarray(flat[:_N_PLANES].reshape(_N_PLANES, s, s).transpose(0, 2, 1))  # -> [c][x][y]

    # scalars
    n_own, n_enemy = len(b.own.bits), len(b.enemy.bits)
    if n_own:
        threatened = (b.own.mask & threat_any).bit_count()
        scalars[_SI["own_units_threatened_frac"]] = threatened / n_own
        scalars[_SI["own_units_threatened"]] = min(threatened / UNITS_SCALE, 2.0)
        scalars[_SI["own_units_in_enemy_territory"]] = min((b.own.mask & b.owner_enemy).bit_count() / COUNT_SCALE,
                                                           2.0)
    scalars[_SI["own_cities_enemy_reachable"]] = min((b.own_city & reach_any).bit_count() / COUNT_SCALE, 2.0)
    scalars[_SI["own_capital_enemy_reachable"]] = float(bool(b.own_capital & reach_any))
    # nearest visible enemy unit: grow the enemy mask until it touches each target set
    near = {"nearest_enemy_to_own_unit": b.own.mask, "nearest_enemy_to_own_city": b.own_city,
            "nearest_enemy_to_own_capital": b.own_capital}
    for name in near:
        scalars[_SI[name]] = 1.0
    pending = {k: m for k, m in near.items() if m} if n_enemy else {}
    grown, r = b.enemy.mask, 0
    while pending and r < s:
        for name in [k for k, m in pending.items() if m & grown]:
            scalars[_SI[name]] = min(r / s, 1.0)
            del pending[name]
        grown, r = dil(grown), r + 1
    if n_enemy:
        scalars[_SI["enemy_units_attackable_now"]] = min((b.enemy.mask & now_any).bit_count() / UNITS_SCALE, 2.0)
        scalars[_SI["enemy_units_threatened_next"]] = (b.enemy.mask & next_any).bit_count() / n_enemy
        scalars[_SI["enemy_units_in_own_territory"]] = min((b.enemy.mask & b.owner_me).bit_count() / COUNT_SCALE,
                                                           2.0)
        scalars[_SI["enemy_visible"]] = 1.0

    # per legal action: gather the per-tile rows at each action's source and destination; most features are a
    # fixed linear map of them (_LEGAL_MAP), then clipped and masked by the action's type
    lg = np.zeros((len(legal), _N_LEGAL), np.float32)
    if parsed and any(p[0] for p in parsed):
        pa = np.array(parsed, np.int64)
        code, ps, pd = pa[:, 0], pa[:, 1], pa[:, 2]
        fs, fd = flat[:, ps], flat[:, pd]
        col = _LEGAL_MAP @ np.concatenate((fs, fd, pa[None, :, 3].astype(np.float32)))
        targets = (fs[12:15] * fd[_WITHIN_ROWS]).sum(axis=0)
        col[6] = fd[3] * (1.0 - fs[3])
        col[10] = targets / COUNT_SCALE
        col[11] = (targets > 0) * fs[15]
        lg = np.ascontiguousarray((np.clip(col, -1.0, _LEGAL_HI).round(6) * _LEGAL_MASKS[:, code]).T)
    return {"planes": planes, "scalars": np.array(scalars, np.float32), "legal": lg}
