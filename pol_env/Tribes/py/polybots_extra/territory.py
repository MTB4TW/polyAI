"""Territory group: who owns which explored tile (including enemy land whose ruling city is still unexplored, which the
base observation drops, handoff S17), the explored plane and exploration frontier, climate by tribe (shows where the
enemy homeland is before contact, C2), the rainbow-vision ruin hint, tile effects, routes, the direction of the enemy
from our capital, territory changes since our last turn, and per-legal-action target-tile territory features.

Fairness: only ctx.turn is read, and every tile plane except `ruin_hint` is masked by `explored` (the engine writes -1
there, which would otherwise read as "all effect bits set"). `ruin_hint` is by construction the engine's view of
*unexplored* tiles only (polybots-engine src/view.rs: a ruin under fog shown to a tribe with `rainbowvision`), so it
is what that player's screen shows. Planes are [x][y]; engine tile indices are y * size + x.
"""

from __future__ import annotations

import numpy as np

PLANES = (
    "explored",                     # 1 on tiles this seat has explored
    "own_territory",                # explored, owner == me
    "enemy_territory",              # explored, owner is another seat (whether or not its ruling city is explored)
    "unclaimed",                    # explored, owner == 0 (no one's land or water)
    "enemy_territory_city_unseen",  # enemy territory whose ruling city's tile is unexplored (dropped by the base obs)
    "own_climate",                  # explored tile of our tribe's climate
    "enemy_climate",                # explored tile of another tribe's climate (the enemy homeland's direction)
    "border_contact",               # own tile 8-adjacent to enemy territory, or enemy tile 8-adjacent to ours
    "exploration_frontier",         # explored tile 8-adjacent to an unexplored tile
    "enemy_territory_proximity",    # 1 - chebyshev distance to the nearest enemy territory / (size - 1); 0 if none seen
    "route",                        # explored tile with the engine's has_route flag
    "ruin_hint",                    # unexplored tile the engine hints holds a ruin (rainbowvision tribes only)
    "effect_flooded",               # explored tile, tile effect bit 1
    "effect_swamped",               # tile effect bit 2
    "effect_tentacle",              # tile effect bit 3
    "effect_algae",                 # tile effect bit 4
    "effect_other",                 # any other tile effect bit (foam 5, ...)
)

SCALARS = (
    "explored_frac",                  # explored tiles / size^2
    "own_territory_n",                # own territory tiles / 30, clip 2
    "enemy_territory_n",              # enemy territory tiles / 30, clip 2
    "enemy_territory_city_unseen_n",  # of which the ruling city is unexplored / 30, clip 2
    "unclaimed_frac",                 # unclaimed explored tiles / size^2
    "territory_balance",              # (own - enemy) / (own + enemy + 1), in (-1, 1)
    "own_climate_frac",               # explored own-climate tiles / size^2
    "enemy_climate_frac",             # explored enemy-climate tiles / size^2
    "enemy_territory_seen",           # 1 if any enemy territory is on an explored tile
    "enemy_territory_dx",             # (centroid x of enemy territory - ref x) / (size - 1), in [-1, 1]
    "enemy_territory_dy",             # same for y
    "enemy_territory_dist",           # chebyshev distance ref -> nearest enemy territory / (size - 1)
    "enemy_climate_seen",             # 1 if any explored tile has an enemy climate
    "enemy_climate_dx",               # (centroid x of enemy-climate tiles - ref x) / (size - 1)
    "enemy_climate_dy",
    "enemy_climate_dist",             # chebyshev distance ref -> nearest enemy-climate tile / (size - 1)
    "unexplored_dx",                  # (centroid x of unexplored tiles - ref x) / (size - 1)
    "unexplored_dy",
    "ref_is_capital",                 # 1 if the reference point is our capital (else own territory / units / centre)
    "border_contact_n",               # border_contact tiles / 10, clip 2
    "frontier_n",                     # exploration_frontier tiles / 30, clip 2
    "ruin_hint_n",                    # ruin_hint tiles / 5, clip 2
    "effect_tiles_n",                 # explored tiles with any effect / 10, clip 2
    "route_n",                        # explored route tiles / 20, clip 2
    # memory (0 when ctx.memory is None, and the deltas 0 on our first turn): vs the end of our previous turn
    "own_territory_delta",            # (own territory now - then) / 10, clip [-1, 1]
    "enemy_territory_delta",          # (enemy territory now - then) / 10, clip [-1, 1]
    "explored_delta",                 # (explored now - then) / 20, clip [0, 2]
    "enemy_territory_max_n",          # game-long max of enemy territory tiles seen at once / 30, clip 2
)

LEGAL = (
    "dst_explored",                   # the action has a target tile (dst_x/y, else target_x/y) and it is explored
    "dst_own_territory",              # target tile in own territory (e.g. recover heals more there)
    "dst_enemy_territory",
    "dst_unclaimed",
    "dst_enemy_climate",
    "dst_border_contact",
    "dst_enemy_territory_proximity",
    "dst_route",
    "dst_effect_any",
    "move_reveal_n",                  # MOVE: unexplored tiles within vision of dst (radius 2 on mountain) / 8, clip 2
    "move_leaves_own_territory",      # MOVE: src in own territory, dst not
    "move_enters_enemy_territory",    # MOVE: src not in enemy territory, dst is
    "move_enemy_territory_approach",  # MOVE: chebyshev d_src - d_dst to the nearest enemy territory, in [-1, 1]
)

_EFFECT_BITS = (1, 2, 3, 4)
_EFFECT_KNOWN_MASK = sum(1 << b for b in _EFFECT_BITS)
_MOUNTAIN = 4
_IMPROVEMENT_CITY = 1
_P = {n: i for i, n in enumerate(PLANES)}
# rows of the plane block a legal action reads at its target tile (LEGAL columns 1-8 after dst_explored)
_LEGAL_ROWS = [_P[n] for n in ("explored", "own_territory", "enemy_territory", "unclaimed", "enemy_climate",
                               "border_contact", "enemy_territory_proximity", "route")]

_GEOM: dict = {}
_INDEX: dict = {}


def _geom(size: int):
    """Flat tile coordinates (tile index y * size + x), them as an [N, 2] float64 (x, y) matrix, and the pairwise
    chebyshev distance matrix."""
    g = _GEOM.get(size)
    if g is None:
        t = np.arange(size * size)
        fx, fy = t % size, t // size
        cheb = np.maximum(np.abs(fx[:, None] - fx[None, :]), np.abs(fy[:, None] - fy[None, :])).astype(np.float32)
        g = _GEOM[size] = (fx, fy, np.stack((fx, fy), axis=1).astype(np.float64), cheb)
    return g


def _index(names) -> dict:
    key = tuple(names)
    d = _INDEX.get(key)
    if d is None:
        d = _INDEX[key] = {n: i for i, n in enumerate(key)}
    return d


def _count1(masks: np.ndarray, size: int) -> np.ndarray:
    """[k, N] bool masks (flat by tile index) -> [k, N] number of True tiles within chebyshev distance 1 of each
    tile (the tile itself included)."""
    k = masks.shape[0]
    b = np.zeros((k, size + 2, size + 2), np.int8)
    b[:, 1:-1, 1:-1] = masks.reshape(k, size, size)
    a = b[:, :-2] + b[:, 1:-1] + b[:, 2:]
    return (a[:, :, :-2] + a[:, :, 1:-1] + a[:, :, 2:]).reshape(k, -1)


def _cnt(n, k):
    return min(2.0, n / k)


def compute(ctx):
    turn = ctx.turn
    size = int(turn.size)
    N = size * size
    me = ctx.me
    scale = float(max(1, size - 1))
    fx, fy, fxy, cheb = _geom(size)
    tiles = np.asarray(turn.tiles)
    ix = _index(turn.names["tile_planes"])

    # the 0/1 planes, flat by tile index (row 9, the float proximity, is filled after the cast to float32)
    B = np.zeros((len(PLANES), N), bool)
    explored, own, enemy, unclaimed, unseen, own_climate, enemy_climate, border, frontier = B[:9]
    route, ruin_hint = B[10], B[11]
    np.equal(tiles[ix["explored"]], 1, out=explored)
    unexplored = ~explored
    owner = tiles[ix["owner"]]
    np.equal(owner, me, out=own)
    own &= explored
    np.greater(owner, 0, out=enemy)
    enemy &= explored
    enemy &= ~own  # explored, owner > 0 and owner != me
    np.equal(owner, 0, out=unclaimed)
    unclaimed &= explored
    n_enemy = int(np.count_nonzero(enemy))

    d_enemy = None
    if n_enemy:
        ex_ext = np.zeros(N + 1, bool)  # index N (no ruling city, or any index off the board) reads False
        ex_ext[:N] = explored
        r = tiles[ix["ruling_city"]][enemy]
        unseen[enemy] = ~ex_ext[np.where((r >= 0) & (r < N), r, N)]
        d_enemy = cheb[:, enemy].min(axis=1)

    pf = _index(turn.names["player_fields"])
    i_seat, i_tribe = pf["seat"], pf["tribe"]
    my_tribe = next((row[i_tribe] for row in np.asarray(turn.players).tolist() if row[i_seat] == me), -1)
    climate = tiles[ix["climate"]]
    np.equal(climate, my_tribe, out=own_climate)
    own_climate &= explored
    np.greater(climate, 0, out=enemy_climate)
    enemy_climate &= explored
    enemy_climate &= ~own_climate  # explored, climate > 0 and not ours

    nb3 = _count1(np.stack((own, enemy, unexplored)), size)
    unexp_n1 = nb3[2]
    np.greater(nb3[2], 0, out=frontier)
    frontier &= explored
    border |= own & (nb3[1] > 0)
    border |= enemy & (nb3[0] > 0)

    np.greater(tiles[ix["route"]], 0, out=route)
    route &= explored
    np.greater(tiles[ix["ruin_hint"]], 0, out=ruin_hint)
    ruin_hint &= unexplored
    effects = np.where(explored, tiles[ix["effects"]], 0).astype(np.int64)
    eff_any = effects != 0
    n_eff = int(np.count_nonzero(eff_any))
    if n_eff:
        for k, b in enumerate(_EFFECT_BITS):
            np.not_equal(effects & (1 << b), 0, out=B[12 + k])
        np.not_equal(effects & ~_EFFECT_KNOWN_MASK, 0, out=B[16])

    counts = np.count_nonzero(B, axis=1).tolist()
    n_explored, n_own, n_unclaimed, n_unseen = counts[0], counts[1], counts[3], counts[4]
    n_own_climate, n_eclim, n_border, n_frontier = counts[5], counts[6], counts[7], counts[8]
    n_route, n_ruin = counts[10], counts[11]
    n_unexp = N - n_explored
    # coordinate sums of enemy territory, enemy climate, unexplored tiles and own territory
    sums = (np.stack((enemy, enemy_climate, unexplored, own)) @ fxy).tolist()

    # reference tile: our capital, else the centroid of our territory, of our units, else the board centre
    cap = own & (tiles[ix["improvement"]] == _IMPROVEMENT_CITY) & (tiles[ix["capital_of"]] == me)
    ref_is_capital = 0.0
    capt = np.flatnonzero(cap)
    if capt.size:
        ref = int(capt[0])
        ref_is_capital = 1.0
    elif n_own:
        ref = int(round(sums[3][1] / n_own)) * size + int(round(sums[3][0] / n_own))
    else:
        base = explored & (tiles[ix["unit_kind"]] > 0) & (tiles[ix["unit_owner"]] == me)
        nb = int(np.count_nonzero(base))
        if nb:
            ref = int(round(float(fy[base].sum()) / nb)) * size + int(round(float(fx[base].sum()) / nb))
        else:
            ref = (size // 2) * size + size // 2
    rx, ry = float(fx[ref]), float(fy[ref])

    def direction(k, n, dist):
        if not n:
            return 0.0, 0.0, 0.0, 0.0
        return 1.0, (sums[k][0] / n - rx) / scale, (sums[k][1] / n - ry) / scale, dist / scale

    ux = uy = 0.0
    if n_unexp:
        ux, uy = (sums[2][0] / n_unexp - rx) / scale, (sums[2][1] / n_unexp - ry) / scale

    # memory: counts at the end of our previous turn (the last decision before turns_ended changed)
    mem_vals = [0.0, 0.0, 0.0, 0.0]
    if isinstance(ctx.memory, dict):
        mem = ctx.memory.setdefault("territory", {})
        cur = (n_own, n_enemy, n_explored)
        te = int(ctx.turns_ended)
        if te < mem.get("te", te):  # turns went back: a new game was given the old dict, start over
            mem.clear()
        if "te" in mem and te != mem["te"]:
            mem["ref"] = mem["cur"]
        mem["te"], mem["cur"] = te, cur
        mem["max_enemy"] = max(int(mem.get("max_enemy", 0)), n_enemy)
        then = mem.get("ref")
        if then is not None:
            mem_vals[0] = max(-1.0, min(1.0, (cur[0] - then[0]) / 10.0))
            mem_vals[1] = max(-1.0, min(1.0, (cur[1] - then[1]) / 10.0))
            mem_vals[2] = max(0.0, min(2.0, (cur[2] - then[2]) / 20.0))
        mem_vals[3] = min(2.0, mem["max_enemy"] / 30.0)

    scalars = np.array([
        n_explored / N, _cnt(n_own, 30), _cnt(n_enemy, 30), _cnt(n_unseen, 30),
        n_unclaimed / N, (n_own - n_enemy) / (n_own + n_enemy + 1.0), n_own_climate / N, n_eclim / N,
        *direction(0, n_enemy, float(d_enemy[ref]) if n_enemy else 0.0),
        *direction(1, n_eclim, float(cheb[ref][enemy_climate].min()) if n_eclim else 0.0),
        ux, uy, ref_is_capital,
        _cnt(n_border, 10), _cnt(n_frontier, 30), _cnt(n_ruin, 5), _cnt(n_eff, 10), _cnt(n_route, 20), *mem_vals,
    ], dtype=np.float32)

    out = B.astype(np.float32)
    if n_enemy:
        out[9] = 1.0 - d_enemy / scale

    # per legal action: features of its target tile (dst_x/y, else target_x/y)
    legal = ctx.tr.legal
    n = len(legal)
    lg = np.zeros((n, len(LEGAL)), np.float32)
    if n:
        # target and (MOVE only) source tile of each row; N (a zero row of the table below) where there is none
        tl, sl = [], []
        for a in legal:
            x = a.get("dst_x")
            if x is None:
                x, y = a.get("target_x"), a.get("target_y")
            else:
                y = a.get("dst_y")
            if x is None or y is None or not (0 <= x < size and 0 <= y < size):
                tl.append(N), sl.append(N)
                continue
            tl.append(y * size + x)
            sl.append(a["src_y"] * size + a["src_x"] if a["type"] == "MOVE" else N)
        tgt, src = np.array(tl, np.int64), np.array(sl, np.int64)
        mv = src < N
        # per-tile table: the 9 target features, move_reveal, chebyshev distance to enemy territory; row N = 0
        tb = np.zeros((N + 1, 11), np.float32)
        tb[:N, :8] = out[_LEGAL_ROWS].T
        tb[:N, 8] = eff_any
        vision = unexp_n1.astype(np.float32)
        if mv.any():
            md = tgt[mv]
            mount = md[(tiles[ix["terrain"]][md] == _MOUNTAIN) & explored[md]]
            if mount.size:  # radius 2 on a mountain
                un2 = unexplored.reshape(size, size)
                for t in set(mount.tolist()):
                    y, x = divmod(t, size)
                    vision[t] = np.count_nonzero(un2[max(0, y - 2):y + 3, max(0, x - 2):x + 3])
        tb[:N, 9] = np.minimum(2.0, vision / 8.0) * explored
        if d_enemy is not None:
            tb[:N, 10] = d_enemy
        g, s = tb[tgt], tb[src]  # s is all zero on rows that are not moves
        lg[:, :9] = g[:, :9]
        lg[:, 9] = np.where(mv, g[:, 9], 0.0)
        lg[:, 10] = s[:, 1] * (1.0 - g[:, 1])
        lg[:, 11] = np.where(mv, (1.0 - s[:, 2]) * g[:, 2], 0.0)
        if d_enemy is not None:
            lg[:, 12] = np.where(mv, np.clip(s[:, 10] - g[:, 10], -1.0, 1.0), 0.0)

    planes = np.ascontiguousarray(out.reshape(len(PLANES), size, size).transpose(0, 2, 1))
    return {"planes": planes, "scalars": scalars, "legal": lg}
