"""polybots_extra.terrain: shapes, ranges, fog masking, and each feature family against a tile-by-tile recomputation
from the raw engine tiles. Plays real engine games with random moves (data seeds 30100-30199 only)."""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py.polybots_extra import Ctx, iter_contexts  # noqa: E402
from pol_env.Tribes.py.polybots_extra import terrain as T  # noqa: E402

SEEDS = (30100, 30101, 30102, 30103)
MAX_DECISIONS = 400


def raw(turn):
    """Raw tile planes by name, flat (tile index y * size + x), straight from turn.tiles."""
    return {n: np.asarray(turn.tiles)[i] for i, n in enumerate(turn.names["tile_planes"])}


def neighbours(t, size):
    x, y = t % size, t // size
    return [(y + dy) * size + (x + dx) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            if (dx or dy) and 0 <= x + dx < size and 0 <= y + dy < size]


def expected_tiles(ctx):
    """Tile-by-tile recomputation of the terrain planes that need no memory, as {plane: [x][y]}."""
    r, size, me = raw(ctx.turn), ctx.size, ctx.me
    n = size * size
    exp = {name: np.zeros((size, size), np.float32) for name in T.PLANES}
    supply = np.zeros(n)
    for t in range(n):
        x, y = t % size, t // size
        if r["explored"][t] != 1:
            exp["terrain_unexplored"][x, y] = 1
            continue
        ter, res, imp, own = int(r["terrain"][t]), int(r["resource"][t]), int(r["improvement"][t]), int(r["owner"][t])
        sign = 1 if own == me else (-1 if own > 0 else 0)
        if ter in T.TERRAIN_IDS:
            exp[f"terrain_{T.TERRAIN_NAMES[T.TERRAIN_IDS.index(ter)]}"][x, y] = 1
        else:
            exp["terrain_other"][x, y] = 1
        if res in T.RESOURCE_IDS:
            exp[f"resource_{T.RESOURCE_NAMES[T.RESOURCE_IDS.index(res)]}"][x, y] = 1
        elif res > 0:
            exp["resource_other"][x, y] = 1
        ruling = int(r["ruling_city"][t])
        is_city = imp == 1 and own > 0 and (ruling < 0 or ruling == t)
        exp["village"][x, y] = imp == 1 and not is_city
        exp["ruin"][x, y] = imp == 2
        exp["lighthouse"][x, y] = imp == 47
        exp["bridge"][x, y] = imp == 48
        exp["temple"][x, y] = imp in (17, 18, 19, 20)
        if 23 <= imp <= 29:
            exp["monument"][x, y] = 1
            exp["monument_kind"][x, y] = (imp - 22) / 7.0
        exp["structure_unmapped"][x, y] = imp > 0 and imp not in T.KNOWN_STRUCTURES
        same = [u for u in neighbours(t, size) if r["explored"][u] == 1 and int(r["owner"][u]) == own and own > 0]
        if imp in T.SUPPLY:
            supply[t] = sum(int(r["improvement"][u]) == T.SUPPLY[imp] for u in same)
            exp["supply_level"][x, y] = sign * supply[t] / 4.0
        if imp in T.PRODUCER:
            exp["producer_linked"][x, y] = sign * any(int(r["improvement"][u]) == T.PRODUCER[imp] for u in same)
    for t in range(n):
        x, y = t % size, t // size
        if r["explored"][t] == 1 and int(r["improvement"][t]) == 50:
            own = int(r["owner"][t])
            sign = 1 if own == me else (-1 if own > 0 else 0)
            same = [u for u in neighbours(t, size) if r["explored"][u] == 1 and int(r["owner"][u]) == own and own > 0]
            lv = sum(max(supply[u], 1) for u in same if int(r["improvement"][u]) in T.SUPPLY)
            exp["market_level"][x, y] = sign * min(lv, 8) / 8.0
    return exp


def expected_legal(ctx):
    r, size, me = raw(ctx.turn), ctx.size, ctx.me
    out = np.zeros((len(ctx.tr.legal), len(T.LEGAL)), np.float32)
    col = {n: i for i, n in enumerate(T.LEGAL)}
    build_ids = {v: k for k, v in __import__("tools.arena_bot", fromlist=["x"]).IMPROVEMENT_TO_BUILDING.items()}
    for i, a in enumerate(ctx.tr.legal):
        if "target_x" not in a or not (0 <= a["target_x"] < size and 0 <= a["target_y"] < size):
            continue
        t = a["target_y"] * size + a["target_x"]
        if r["explored"][t] != 1:
            continue
        ter, imp, own = int(r["terrain"][t]), int(r["improvement"][t]), int(r["owner"][t])
        ruling = int(r["ruling_city"][t])
        out[i, col["tgt_forest"]] = ter in (5, 8)
        out[i, col["tgt_mountain"]] = ter == 4
        out[i, col["tgt_water"]] = ter in (1, 2)
        out[i, col["tgt_resource"]] = int(r["resource"][t]) > 0
        out[i, col["tgt_village"]] = imp == 1 and not (own > 0 and (ruling < 0 or ruling == t))
        out[i, col["tgt_ruin"]] = imp == 2
        out[i, col["tgt_structure"]] = imp > 3
        if a["type"] != "BUILD":
            continue
        kind = build_ids.get(a["building_type"])
        mine = [u for u in neighbours(t, size) if r["explored"][u] == 1 and int(r["owner"][u]) == me]
        if kind in T.SUPPLY:
            out[i, col["build_supply_level"]] = sum(int(r["improvement"][u]) == T.SUPPLY[kind] for u in mine) / 4.0
        elif kind in T.PRODUCER:
            out[i, col["build_boost"]] = sum(int(r["improvement"][u]) == T.PRODUCER[kind] for u in mine) / 4.0
    return out


@pytest.fixture(scope="module")
def records():
    """Every decision of a few random games: outputs with and without memory, recomputations, timing."""
    recs, times, temple_seen = [], [], {}
    for seed, seat, ctx in iter_contexts(seeds=SEEDS, max_decisions=MAX_DECISIONS):
        ctx.p  # the shared Planes, built once per turn for every group: not this group's cost
        t0 = time.perf_counter()
        out = T.compute(ctx)
        times.append(time.perf_counter() - t0)
        out_none = T.compute(Ctx(turn=ctx.turn, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        # independent temple bookkeeping: first game turn this seat saw each temple tile
        r, size = raw(ctx.turn), ctx.size
        game_turn = int(ctx.turn.scalars[list(ctx.turn.names["scalar_fields"]).index("turn")])
        seen = temple_seen.setdefault((seed, seat), {})
        temple_exp = np.zeros((size, size), np.float32)
        for t in range(size * size):
            explored = r["explored"][t] == 1
            if explored and int(r["improvement"][t]) in T.TEMPLES:
                first = seen.setdefault(t, game_turn)
                own = int(r["owner"][t])
                sign = 1 if own == ctx.me else (-1 if own > 0 else 0)
                temple_exp[t % size, t // size] = sign * min(1 + (game_turn - first) // 2, 5) / 5.0
            elif explored:
                seen.pop(t, None)
        recs.append(dict(seed=seed, seat=seat, ctx=ctx, out=out, out_none=out_none, tiles=expected_tiles(ctx),
                         legal=expected_legal(ctx), temple=temple_exp))
    return recs, np.asarray(times)


def test_shapes_finite_ranges(records):
    recs, _ = records
    assert len(recs) >= 300
    for rec in recs:
        out, ctx = rec["out"], rec["ctx"]
        size = ctx.size
        assert out["planes"].shape == (len(T.PLANES), size, size) and out["planes"].dtype == np.float32
        assert out["scalars"].shape == (len(T.SCALARS),) and out["scalars"].dtype == np.float32
        assert out["legal"].shape == (len(ctx.tr.legal), len(T.LEGAL)) and out["legal"].dtype == np.float32
        for v in out.values():
            assert np.isfinite(v).all()
            assert v.size == 0 or (v.min() >= -2.0 and v.max() <= 2.0)
        assert out["scalars"].min() >= 0.0 and (out["legal"].size == 0 or out["legal"].min() >= 0.0)
    assert len(set(T.PLANES)) == len(T.PLANES) and len(set(T.SCALARS)) == len(T.SCALARS)
    assert len(set(T.LEGAL)) == len(T.LEGAL)


def test_terrain_resource_one_hot(records):
    recs, _ = records
    terr = [T.PLANES.index(n) for n in ("terrain_unexplored", *(f"terrain_{n}" for n in T.TERRAIN_NAMES),
                                         "terrain_other")]
    for rec in recs:
        pl = rec["out"]["planes"]
        np.testing.assert_array_equal(pl[terr].sum(axis=0), 1.0)  # exactly one terrain class per tile
        for name in T.PLANES[:21]:
            np.testing.assert_array_equal(pl[T.PLANES.index(name)], rec["tiles"][name], err_msg=name)


def test_special_improvements_and_levels(records):
    recs, _ = records
    names = ("village", "ruin", "lighthouse", "monument", "monument_kind", "bridge", "temple", "structure_unmapped",
             "supply_level", "market_level", "producer_linked")
    seen = {n: 0 for n in names}
    for rec in recs:
        pl = rec["out"]["planes"]
        for name in names:
            got = pl[T.PLANES.index(name)]
            np.testing.assert_allclose(got, rec["tiles"][name], atol=1e-6, err_msg=name)
            seen[name] += int(np.count_nonzero(got))
    for name in ("village", "ruin", "lighthouse", "monument", "temple", "supply_level", "producer_linked"):
        assert seen[name] > 0, f"no {name} in the sample games: the check would be vacuous"


def test_temple_level_memory_and_no_memory(records):
    recs, _ = records
    tl = T.PLANES.index("temple_level")
    nonzero = 0
    for rec in recs:
        np.testing.assert_allclose(rec["out"]["planes"][tl], rec["temple"], atol=1e-6)
        nonzero += int(np.count_nonzero(rec["temple"]))
        none = rec["out_none"]
        assert not none["planes"][tl].any()
        assert none["scalars"][T.SCALARS.index("own_temple_levels")] == 0
        keep = [i for i in range(len(T.PLANES)) if i != tl]
        np.testing.assert_array_equal(none["planes"][keep], rec["out"]["planes"][keep])
        keep_s = [i for i, n in enumerate(T.SCALARS) if n != "own_temple_levels"]
        np.testing.assert_array_equal(none["scalars"][keep_s], rec["out"]["scalars"][keep_s])
        np.testing.assert_array_equal(none["legal"], rec["out"]["legal"])
    assert nonzero > 0
    assert any("terrain" in rec["ctx"].memory for rec in recs)
    assert all(set(rec["ctx"].memory) <= {"terrain", "units", "cities", "territory", "threat", "memory",
                                          "opponent", "actions"} for rec in recs)


def test_scalars(records):
    recs, _ = records
    for rec in recs:
        sc, tiles, ctx = rec["out"]["scalars"], rec["tiles"], rec["ctx"]
        r = raw(ctx.turn)
        ex = r["explored"] == 1
        n_ex = max(ex.sum(), 1)
        own = ex & (r["owner"] == ctx.me)
        enemy = ex & (r["owner"] > 0) & (r["owner"] != ctx.me)
        imp, ter = r["improvement"], r["terrain"]

        def s(name):
            return float(sc[T.SCALARS.index(name)])

        assert s("explored_water_frac") == pytest.approx((ex & np.isin(ter, (1, 2))).sum() / n_ex, abs=1e-6)
        assert s("explored_mountain_frac") == pytest.approx((ex & (ter == 4)).sum() / n_ex, abs=1e-6)
        assert s("explored_forest_frac") == pytest.approx((ex & np.isin(ter, (5, 8))).sum() / n_ex, abs=1e-6)
        assert s("villages_visible") == pytest.approx(min(tiles["village"].sum() / 4, 2), abs=1e-6)
        assert s("ruins_visible") == pytest.approx(min((ex & (imp == 2)).sum() / 4, 2), abs=1e-6)
        assert s("lighthouses_seen") == pytest.approx(min((ex & (imp == 47)).sum() / 4, 2), abs=1e-6)
        mon = (imp >= 23) & (imp <= 29)
        assert s("monuments_own") == pytest.approx((own & mon).sum() / 7, abs=1e-6)
        assert s("monuments_enemy") == pytest.approx((enemy & mon).sum() / 7, abs=1e-6)
        tem = np.isin(imp, T.TEMPLES)
        assert s("temples_own") == pytest.approx(min((own & tem).sum() / 4, 2), abs=1e-6)
        assert s("temples_enemy") == pytest.approx(min((enemy & tem).sum() / 4, 2), abs=1e-6)
        sup = tiles["supply_level"]
        assert s("own_supply_levels") == pytest.approx(min(sup[sup > 0].sum() * 4 / 16, 2), abs=1e-5)
        free = own & (r["resource"] > 0) & (imp <= 0)
        assert s("own_free_resources") == pytest.approx(min(free.sum() / 8, 2), abs=1e-6)
        tl = rec["temple"]
        assert s("own_temple_levels") == pytest.approx(min(tl[tl > 0].sum() * 5 / 16, 2), abs=1e-5)


def test_legal_features(records):
    recs, _ = records
    hits = np.zeros(len(T.LEGAL))
    for rec in recs:
        np.testing.assert_allclose(rec["out"]["legal"], rec["legal"], atol=1e-6)
        hits += (rec["out"]["legal"] != 0).sum(axis=0)
    for name in ("tgt_forest", "tgt_mountain", "tgt_resource", "tgt_village", "tgt_ruin", "tgt_structure"):
        assert hits[T.LEGAL.index(name)] > 0, name


def test_unexplored_tiles_do_not_leak(records):
    """Writing anything into unexplored tiles of the raw view changes nothing in the output."""
    recs, _ = records
    for rec in recs[::25]:
        ctx = rec["ctx"]
        tiles = np.array(ctx.turn.tiles, copy=True)
        names = list(ctx.turn.names["tile_planes"])
        hidden = tiles[names.index("explored")] != 1
        if not hidden.any():
            continue
        for name, value in (("terrain", 4), ("resource", 5), ("improvement", 47), ("owner", ctx.me),
                            ("ruling_city", 0), ("unit_kind", 2)):
            tiles[names.index(name)][hidden] = value
        fake = SimpleNamespace(**{k: v for k, v in vars(ctx.turn).items() if not k.startswith("_")})
        fake.tiles = tiles
        out = T.compute(Ctx(turn=fake, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        ref = rec["out_none"]
        for k in ("planes", "scalars", "legal"):
            np.testing.assert_array_equal(out[k], ref[k], err_msg=k)


def test_structure_levels_synthetic():
    """Windmill next to 3 own farms and 1 enemy farm is level 3; a market next to it and a lone forge sums 3 + 1."""
    imp = np.zeros((5, 5), np.int64)
    owner = np.full((5, 5), 1, np.int64)
    imp[2, 2] = T.WINDMILL
    imp[1, 1] = imp[1, 2] = imp[1, 3] = T.FARM
    imp[3, 3] = T.FARM
    owner[3, 3] = 2
    imp[3, 2] = T.MARKET
    imp[4, 1] = T.FORGE
    supply, market = T.structure_levels(imp, owner)
    assert supply[2, 2] == 3 and supply[4, 1] == 0
    assert market[3, 2] == 4
    assert T.neighbour_sum(np.ones((3, 3)))[1, 1] == 8 and T.neighbour_sum(np.ones((3, 3)))[0, 0] == 3


def test_speed(records):
    _, times = records
    assert len(times) >= 300
    mean_ms = 1000 * float(times.mean())
    print(f"\nterrain.compute: {mean_ms:.3f} ms/call mean, p95 {1000 * np.percentile(times, 95):.3f} ms "
          f"over {len(times)} contexts")
    assert mean_ms < 0.8  # target 0.4 ms; the bound leaves room for a slower CI machine


def _synthetic_turn(game_turn=15):
    """A 6 x 6 hand-built view (seat 1) with every level family, an asymmetric layout (a transposition shows) and
    planted values in the unexplored column x = 5."""
    size = 6
    names = ["explored", "terrain", "resource", "improvement", "improvement_level", "owner", "ruling_city",
             "unit_kind", "unit_owner"]
    g = {n: np.zeros((size, size), np.int64) for n in names}  # [x][y]
    g["explored"][:5] = 1
    g["terrain"][:] = 3
    g["terrain"][5] = -1
    g["terrain"][4, 0] = 1           # water at x 4, y 0
    g["terrain"][0, 4] = 4           # mountain at x 0, y 4
    g["ruling_city"][:] = -1
    g["owner"][:4] = 1
    g["owner"][4:] = 2
    imp = g["improvement"]
    imp[1, 2] = T.WINDMILL           # own, next to own farms (0,1) (1,1) (2,1) and an enemy farm (0,3): level 3
    imp[0, 1] = imp[1, 1] = imp[2, 1] = T.FARM
    imp[0, 3] = T.FARM
    g["owner"][0, 3] = 2
    imp[3, 3] = T.SAWMILL            # own, no lumber hut: level 0 (counts 1 for a market)
    imp[2, 2] = T.MARKET             # own: windmill 3 + sawmill 1 = 4
    imp[4, 4] = T.FORGE              # enemy, next to the enemy mine (4,3): level 1
    imp[4, 3] = T.MINE
    imp[3, 0] = 17                   # own temple
    imp[3, 5] = 1                    # unowned village
    g["owner"][3, 5] = 0
    imp[2, 4] = 25                   # own monument 3
    g["resource"][0, 0] = 2          # own free crop
    # planted in the unexplored column: an enemy mine next to the forge, a lighthouse, a whale, a unit
    imp[5, 4], imp[5, 0], g["resource"][5, 1], g["unit_kind"][5, 2], g["unit_owner"][5, 2] = T.MINE, 47, 4, 2, 2
    tiles = np.stack([g[n].T.reshape(-1) for n in names])  # [x][y] -> flat y * size + x
    return SimpleNamespace(size=size, tiles=tiles, scalars=np.array([1, game_turn, 5]), tech=np.array([], np.int64),
                           names={"tile_planes": names, "scalar_fields": ["viewer", "turn", "stars"]})


def test_synthetic_view():
    legal = [{"type": "BUILD", "building_type": "CUSTOMS_HOUSE", "target_x": 2, "target_y": 3},
             {"type": "BUILD", "building_type": "WINDMILL", "target_x": 1, "target_y": 0},
             {"type": "BUILD", "building_type": "FARM", "target_x": 0, "target_y": 2},
             {"type": "MOVE", "target_x": 4, "target_y": 0},
             {"type": "MOVE", "target_x": 0, "target_y": 4},
             {"type": "MOVE", "target_x": 5, "target_y": 0},
             {"type": "CAPTURE", "target_x": 3, "target_y": 5},
             {"type": "END_TURN"}]
    tr = SimpleNamespace(legal=legal)
    memory = {"terrain": {"temple_seen": {0 * 6 + 3: 10}}}
    out = T.compute(Ctx(turn=_synthetic_turn(15), tr=tr, turns_ended=7, memory=memory))
    pl, sc, lg = out["planes"], out["scalars"], out["legal"]

    def plane(name):
        return pl[T.PLANES.index(name)]

    assert plane("terrain_unexplored")[5].all() and not plane("terrain_unexplored")[:5].any()
    assert plane("terrain_water")[4, 0] == 1 and plane("terrain_water").sum() == 1
    assert plane("terrain_mountain")[0, 4] == 1 and plane("terrain_mountain").sum() == 1
    assert plane("resource_crop")[0, 0] == 1 and plane("resource_whale").sum() == 0
    assert plane("supply_level")[1, 2] == pytest.approx(3 / 4)
    assert plane("supply_level")[3, 3] == 0
    assert plane("supply_level")[4, 4] == pytest.approx(-1 / 4)  # enemy; the unexplored mine is not counted
    assert plane("market_level")[2, 2] == pytest.approx(4 / 8)
    assert plane("producer_linked")[0, 1] == 1 and plane("producer_linked")[0, 3] == 0
    assert plane("producer_linked")[4, 3] == -1
    assert plane("temple")[3, 0] == 1 and plane("temple_level")[3, 0] == pytest.approx(3 / 5)  # 1 + 5 // 2
    assert plane("village")[3, 5] == 1 and plane("village").sum() == 1
    assert plane("monument")[2, 4] == 1 and plane("monument_kind")[2, 4] == pytest.approx(3 / 7)
    assert plane("lighthouse").sum() == 0

    def s(name):
        return float(sc[T.SCALARS.index(name)])

    assert s("explored_water_frac") == pytest.approx(1 / 30) and s("explored_mountain_frac") == pytest.approx(1 / 30)
    assert s("villages_visible") == pytest.approx(1 / 4) and s("lighthouses_seen") == 0
    assert s("monuments_own") == pytest.approx(1 / 7) and s("temples_own") == pytest.approx(1 / 4)
    assert s("own_supply_levels") == pytest.approx(3 / 16) and s("own_market_levels") == pytest.approx(4 / 16)
    assert s("own_temple_levels") == pytest.approx(3 / 16) and s("own_free_resources") == pytest.approx(1 / 8)

    col = {n: i for i, n in enumerate(T.LEGAL)}
    assert lg[0, col["build_market_level"]] == pytest.approx(4 / 8)
    assert lg[1, col["build_supply_level"]] == pytest.approx(3 / 4)
    assert lg[2, col["build_boost"]] == pytest.approx(1 / 4)
    assert lg[3, col["tgt_water"]] == 1 and lg[3, col["tgt_mountain"]] == 0
    assert lg[4, col["tgt_mountain"]] == 1 and lg[4, col["tgt_water"]] == 0
    assert not lg[5].any() and not lg[7].any()  # unexplored target, no target
    assert lg[6, col["tgt_village"]] == 1

    # a later decision of the same game ages the temple; a turn that goes back (a new game) starts it again
    out = T.compute(Ctx(turn=_synthetic_turn(17), tr=tr, turns_ended=8, memory=memory))
    assert out["planes"][T.PLANES.index("temple_level")][3, 0] == pytest.approx(4 / 5)
    out = T.compute(Ctx(turn=_synthetic_turn(2), tr=tr, turns_ended=1, memory=memory))
    assert out["planes"][T.PLANES.index("temple_level")][3, 0] == pytest.approx(1 / 5)
    assert memory["terrain"]["temple_seen"] == {3: 2}
