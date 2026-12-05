"""polybots_extra.cities on real engine games (random attack-biased play, data seeds 30100+)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip("engine_fast")

from tools import arena_bot as ab  # noqa: E402
from pol_env.Tribes.py.polybots_extra import Ctx, cities, iter_contexts  # noqa: E402

SEEDS = (30100, 30101, 30102, 30103)


@pytest.fixture(scope="module")
def contexts():
    out = [ctx for _, _, ctx in iter_contexts(seeds=SEEDS, max_decisions=350)]
    assert len(out) >= 300
    return out


@pytest.fixture(scope="module")
def results(contexts):
    return [cities.compute(c) for c in contexts]


def _idx(names, name):
    return names.index(name)


def _city_tiles(ctx):
    """Independent per-tile walk: {(x, y): dict} for every explored city (not village)."""
    p, me, size = ctx.p, ctx.me, ctx.size
    out = {}
    for x in range(size):
        for y in range(size):
            if p["explored"][x, y] != 1 or not ab.is_city(p, x, y):
                continue
            o = int(p["owner"][x, y])
            out[(x, y)] = {"own": o == me, "level": max(1, int(p["improvement_level"][x, y])),
                           "cap_of": int(p["capital_of"][x, y]), "wall": int(p["city_wall"][x, y]) == 1,
                           "progress": int(p["city_progress"][x, y]), "unit_owner": int(p["unit_owner"][x, y])
                           if int(p["unit_kind"][x, y]) > 0 else 0}
    return out


def test_shapes_finite_ranges(contexts, results):
    assert len(set(cities.PLANES)) == len(cities.PLANES)
    assert len(set(cities.SCALARS)) == len(cities.SCALARS)
    assert len(set(cities.LEGAL)) == len(cities.LEGAL)
    for ctx, r in zip(contexts, results):
        s = ctx.size
        assert r["planes"].shape == (len(cities.PLANES), s, s) and r["planes"].dtype == np.float32
        assert r["scalars"].shape == (len(cities.SCALARS),) and r["scalars"].dtype == np.float32
        assert r["legal"].shape == (len(ctx.tr.legal), len(cities.LEGAL)) and r["legal"].dtype == np.float32
        for k in ("planes", "scalars", "legal"):
            assert np.isfinite(r[k]).all()
            assert r[k].size == 0 or (r[k].min() >= -1.0 and r[k].max() <= 2.0), k


def test_city_planes_match_tile_walk(contexts, results):
    P = cities.PLANES
    seen_enemy = seen_wall = seen_progress = 0
    for ctx, r in zip(contexts, results):
        pl = r["planes"]
        tiles = _city_tiles(ctx)
        own_mask = np.zeros((ctx.size, ctx.size), bool)
        enemy_mask = np.zeros_like(own_mask)
        for (x, y), c in tiles.items():
            (own_mask if c["own"] else enemy_mask)[x, y] = True
            lvl = min(2.0, c["level"] / 5.0)
            if c["own"]:
                assert pl[_idx(P, "own_city_level"), x, y] == pytest.approx(lvl)
                assert pl[_idx(P, "own_city_wall"), x, y] == c["wall"]
                frac = max(-1.0, min(1.0, c["progress"] / (c["level"] + 1)))
                assert pl[_idx(P, "own_city_progress"), x, y] == pytest.approx(frac)
                assert pl[_idx(P, "own_city_near_level"), x, y] == (c["level"] + 1 - c["progress"] == 1)
                assert pl[_idx(P, "own_city_occupied"), x, y] == (c["unit_owner"] not in (0, ctx.me))
                seen_progress += c["progress"] > 0
            else:
                seen_enemy += 1
                seen_wall += c["wall"]
                assert pl[_idx(P, "enemy_city_level"), x, y] == pytest.approx(lvl)
                assert pl[_idx(P, "enemy_city_wall"), x, y] == c["wall"]
                assert pl[_idx(P, "enemy_city_occupied"), x, y] == (c["unit_owner"] == ctx.me)
                assert pl[_idx(P, "own_city_progress"), x, y] == 0  # enemy growth is never shown
            assert pl[_idx(P, "own_capital"), x, y] == (c["cap_of"] == ctx.me)
            assert pl[_idx(P, "enemy_capital"), x, y] == (c["cap_of"] > 0 and c["cap_of"] != ctx.me)
        assert (pl[_idx(P, "own_city")] == own_mask).all()
        assert (pl[_idx(P, "enemy_city")] == enemy_mask).all()
        # off-city tiles carry nothing in the per-city planes
        off = ~(own_mask | enemy_mask)
        for name in ("own_city_level", "enemy_city_level", "own_city_progress", "city_parks", "own_city_units"):
            assert (pl[_idx(P, name)][off] == 0).all(), name
    assert seen_enemy > 0 and seen_progress > 0


def test_counts_capacity_and_legal_derived_planes(contexts, results):
    P = cities.PLANES
    for ctx, r in zip(contexts, results):
        p, size = ctx.p, ctx.size
        pl = r["planes"]
        tiles = _city_tiles(ctx)
        for (x, y), c in tiles.items():
            if not c["own"]:
                continue
            homed = sum(1 for ux in range(size) for uy in range(size)
                        if ctx.own_units[ux, uy] and int(p["unit_home"][ux, uy]) == y * size + x)
            assert pl[_idx(P, "own_city_units"), x, y] == pytest.approx(min(2.0, homed / (c["level"] + 1)))
            adj = sum(1 for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy)
                      and 0 <= x + dx < size and 0 <= y + dy < size and ctx.enemy_units[x + dx, y + dy])
            assert pl[_idx(P, "own_city_enemy_adjacent"), x, y] == pytest.approx(min(2.0, adj / 4))
        spawn = {(a["city_x"], a["city_y"]) for a in ctx.tr.legal if a["type"] == "SPAWN"}
        assert {tuple(t) for t in np.argwhere(pl[_idx(P, "own_city_can_train")] > 0)} == spawn
        # capacity rule: a city whose homed units reach level + 1 is never offered SPAWN
        for (x, y) in spawn:
            assert pl[_idx(P, "own_city_units"), x, y] < 1.0


def test_scalars_and_distances(contexts, results):
    S, P = cities.SCALARS, cities.PLANES
    known = 0
    for ctx, r in zip(contexts, results):
        sc, pl, size = r["scalars"], r["planes"], ctx.size
        tiles = _city_tiles(ctx)
        own = [k for k, c in tiles.items() if c["own"]]
        enemy = [k for k, c in tiles.items() if not c["own"]]
        assert sc[_idx(S, "own_city_count")] == pytest.approx(len(own) / 8)
        assert sc[_idx(S, "enemy_city_count")] == pytest.approx(len(enemy) / 8)
        assert sc[_idx(S, "own_level_sum")] == pytest.approx(sum(tiles[k]["level"] for k in own) / 20)
        ecap = [k for k in enemy + own if tiles[k]["cap_of"] not in (0, ctx.me)]
        ocap = [k for k in enemy + own if tiles[k]["cap_of"] == ctx.me]
        assert sc[_idx(S, "enemy_capital_known")] == float(bool(ecap))
        if ecap and ocap:
            known += 1
            d = max(abs(ecap[0][0] - ocap[0][0]), abs(ecap[0][1] - ocap[0][1]))
            assert sc[_idx(S, "capitals_distance")] == pytest.approx(d / (size - 1))
            ex, ey = ecap[0]
            assert pl[_idx(P, "enemy_capital_proximity"), ex, ey] == pytest.approx(1.0)
            assert pl[_idx(P, "enemy_capital_proximity"), ocap[0][0], ocap[0][1]] == pytest.approx(1 - d / (size - 1))
        else:
            assert sc[_idx(S, "capitals_distance")] == 0
        if not ecap:
            assert (pl[_idx(P, "enemy_capital_proximity")] == 0).all()
        income = sum(tiles[k]["level"] + (tiles[k]["cap_of"] == ctx.me) for k in own
                     if tiles[k]["unit_owner"] in (0, ctx.me))
        assert sc[_idx(S, "own_income_estimate")] == pytest.approx(min(2.0, income / 30))
    assert known > 0


def test_legal_features(contexts, results):
    L = cities.LEGAL
    hits = {"tgt_enemy_city": 0, "city_level": 0, "src_own_city": 0, "enemy_city_delta": 0}
    for ctx, r in zip(contexts, results):
        tiles = _city_tiles(ctx)
        lg = r["legal"]
        enemy = [k for k, c in tiles.items() if not c["own"]]
        for i, a in enumerate(ctx.tr.legal):
            tgt = (a.get("target_x", a.get("dst_x")), a.get("target_y", a.get("dst_y")))
            c = tiles.get(tgt)
            assert lg[i, _idx(L, "tgt_own_city")] == bool(c and c["own"])
            assert lg[i, _idx(L, "tgt_enemy_city")] == bool(c and not c["own"])
            assert lg[i, _idx(L, "tgt_enemy_capital")] == bool(c and c["cap_of"] not in (0, ctx.me))
            if c:
                hits["tgt_enemy_city"] += not c["own"]
                assert lg[i, _idx(L, "tgt_city_level")] == pytest.approx(min(2.0, c["level"] / 5))
            if "city_x" in a:
                cc = tiles.get((a["city_x"], a["city_y"]))
                assert cc is not None and cc["own"], a
                hits["city_level"] += 1
                assert lg[i, _idx(L, "city_level")] == pytest.approx(min(2.0, cc["level"] / 5))
                assert lg[i, _idx(L, "city_is_capital")] == (cc["cap_of"] == ctx.me)
            if "unit_id" in a:
                sc = tiles.get((a["src_x"], a["src_y"]))
                assert lg[i, _idx(L, "src_own_city")] == bool(sc and sc["own"])
                hits["src_own_city"] += bool(sc and sc["own"])
            if a["type"] == "MOVE" and enemy:
                def dist(x, y):
                    return min(max(abs(x - ex), abs(y - ey)) for ex, ey in enemy)
                want = max(-1.0, min(1.0, (dist(a["src_x"], a["src_y"]) - dist(a["dst_x"], a["dst_y"])) / 2))
                assert lg[i, _idx(L, "enemy_city_delta")] == pytest.approx(want)
                hits["enemy_city_delta"] += want != 0
            elif a["type"] != "MOVE":
                assert lg[i, _idx(L, "enemy_city_delta")] == 0
    assert all(v > 0 for v in hits.values()), hits


def _fogged_copy(turn):
    """The turn with every non-explored plane scrambled on unexplored tiles (a leak would change the output)."""
    names = list(turn.names["tile_planes"])
    tiles = np.array(turn.tiles, copy=True)
    unexplored = tiles[names.index("explored")] != 1
    rng = np.random.default_rng(0)
    for i, n in enumerate(names):
        if n == "explored":
            continue
        noise = rng.integers(0, 4, size=tiles.shape[1]).astype(tiles.dtype)
        if n in ("improvement",):
            noise[:] = ab.IMPROVEMENT_CITY
        tiles[i] = np.where(unexplored, noise, tiles[i])
    ruling = names.index("ruling_city")
    tiles[ruling] = np.where(unexplored, -1, tiles[ruling])  # unexplored "cities" rule themselves
    fields = {k: v for k, v in vars(turn).items() if k != "_planes"}
    fields["tiles"] = tiles
    return SimpleNamespace(**fields)


def test_unexplored_tiles_do_not_leak(contexts):
    checked = 0
    for ctx in contexts[::7]:
        if ctx.explored.all():
            continue
        a = cities.compute(Ctx(turn=ctx.turn, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        fogged = _fogged_copy(ctx.turn)
        b = cities.compute(Ctx(turn=fogged, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        for k in ("planes", "scalars", "legal"):
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        checked += 1
    assert checked > 10


def _enemy_hidden_scrambled(turn, me):
    """The turn with every enemy city's hidden internals (population, progress, connection, super units) and every
    enemy unit's home scrambled on explored tiles: a human never sees these, so the output must not change."""
    names = list(turn.names["tile_planes"])
    tiles = np.array(turn.tiles, copy=True)
    rng = np.random.default_rng(1)
    owner, unit_owner = tiles[names.index("owner")], tiles[names.index("unit_owner")]
    enemy_tile = (owner > 0) & (owner != me)
    for n in ("city_population", "city_progress", "city_connected", "city_super_units"):
        i = names.index(n)
        tiles[i] = np.where(enemy_tile, rng.integers(-1, 9, size=tiles.shape[1]), tiles[i])
    i = names.index("unit_home")
    enemy_unit = (unit_owner > 0) & (unit_owner != me)
    tiles[i] = np.where(enemy_unit, rng.integers(0, tiles.shape[1], size=tiles.shape[1]), tiles[i])
    fields = {k: v for k, v in vars(turn).items() if k != "_planes"}
    fields["tiles"] = tiles
    return SimpleNamespace(**fields)


def test_hidden_enemy_city_state_does_not_leak(contexts):
    checked = 0
    for ctx in contexts[::5]:
        if not any(not c["own"] for c in _city_tiles(ctx).values()):
            continue
        a = cities.compute(Ctx(turn=ctx.turn, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        b = cities.compute(Ctx(turn=_enemy_hidden_scrambled(ctx.turn, ctx.me), tr=ctx.tr,
                               turns_ended=ctx.turns_ended, memory=None))
        for k in ("planes", "scalars", "legal"):
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        checked += 1
    assert checked > 10


def test_remaining_features_match_tile_walk(contexts, results):
    """The planes, scalars and legal columns the other tests do not pin, against the raw planes / legal list."""
    P, S, L = cities.PLANES, cities.SCALARS, cities.LEGAL
    hits = {"enemy_city_own_adjacent": 0, "reward_pending": 0, "src_enemy_city": 0, "city_progress": 0,
            "enemy_capital_taken": 0}
    for ctx, r in zip(contexts, results):
        p, me, size = ctx.p, ctx.me, ctx.size
        pl, sc, lg = r["planes"], r["scalars"], r["legal"]
        tiles = _city_tiles(ctx)
        reward = {(a["city_x"], a["city_y"]) for a in ctx.tr.legal if a["type"] == "LEVEL_UP"}
        assert {tuple(t) for t in np.argwhere(pl[_idx(P, "own_city_reward_pending")] > 0)} == reward
        hits["reward_pending"] += bool(reward)
        free = capacity = 0.0
        for (x, y), c in tiles.items():
            parks = max(0, int(p["city_parks"][x, y]))
            sign = 1 if c["own"] else -1
            assert pl[_idx(P, "city_parks"), x, y] == pytest.approx(sign * min(1.0, parks / 4))
            if c["own"]:
                assert pl[_idx(P, "own_city_connected"), x, y] == (int(p["city_connected"][x, y]) > 0)
                homed = sum(1 for ux in range(size) for uy in range(size)
                            if ctx.own_units[ux, uy] and int(p["unit_home"][ux, uy]) == y * size + x)
                free += max(0, c["level"] + 1 - homed)
                assert pl[_idx(P, "enemy_city_own_adjacent"), x, y] == 0
            else:
                capacity += c["level"] + 1
                adj = sum(1 for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy)
                          and 0 <= x + dx < size and 0 <= y + dy < size and ctx.own_units[x + dx, y + dy])
                assert pl[_idx(P, "enemy_city_own_adjacent"), x, y] == pytest.approx(min(2.0, adj / 4))
                hits["enemy_city_own_adjacent"] += adj > 0
                for name in ("own_city_wall", "own_city_near_level", "own_city_connected", "own_city_super_units",
                             "own_city_units", "own_city_can_train", "own_city_reward_pending"):
                    assert pl[_idx(P, name), x, y] == 0, name
        assert sc[_idx(S, "own_free_unit_slots")] == pytest.approx(min(2.0, free / 16))
        assert sc[_idx(S, "enemy_unit_capacity")] == pytest.approx(min(2.0, capacity / 16))
        own_cap = [c for c in tiles.values() if c["cap_of"] == me]
        enemy_cap = [c for c in tiles.values() if c["cap_of"] not in (0, me)]
        assert sc[_idx(S, "own_capital_held")] == float(any(c["own"] for c in own_cap))
        assert sc[_idx(S, "own_capital_lost")] == float(any(not c["own"] for c in own_cap))
        assert sc[_idx(S, "enemy_capital_taken")] == float(any(c["own"] for c in enemy_cap))
        hits["enemy_capital_taken"] += any(c["own"] for c in enemy_cap)
        for i, a in enumerate(ctx.tr.legal):
            c = tiles.get((a.get("target_x"), a.get("target_y")))
            # our city with an enemy unit on it, or an enemy city with our unit on it
            contested = bool(c) and ((c["own"] and c["unit_owner"] not in (0, me))
                                     or (not c["own"] and c["unit_owner"] == me))
            assert lg[i, _idx(L, "tgt_city_contested")] == contested, a
            if "unit_id" in a:
                c = tiles.get((a["src_x"], a["src_y"]))
                assert lg[i, _idx(L, "src_enemy_city")] == bool(c and not c["own"])
                hits["src_enemy_city"] += bool(c and not c["own"])
            elif "city_x" in a:
                c = tiles[(a["city_x"], a["city_y"])]
                want = max(-1.0, min(1.0, c["progress"] / (c["level"] + 1)))
                assert lg[i, _idx(L, "city_progress")] == pytest.approx(want)
                hits["city_progress"] += want != 0
    assert all(v > 0 for k, v in hits.items() if k != "enemy_capital_taken"), hits


def test_memory_none_path(contexts, results):
    for ctx, r in list(zip(contexts, results))[::5]:
        b = cities.compute(Ctx(turn=ctx.turn, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        for k in ("planes", "scalars", "legal"):
            np.testing.assert_array_equal(r[k], b[k])
        assert "cities" not in (ctx.memory or {})  # this group keeps no memory


def test_timing(contexts):
    for c in contexts:  # the shared Planes are built once per turn by whichever group runs first
        _ = c.p, c.explored
    runs = []
    for _ in range(3):  # best of 3: the budget is for the code, not for a busy machine
        t0 = time.perf_counter()
        for c in contexts:
            cities.compute(c)
        runs.append((time.perf_counter() - t0) * 1000.0 / len(contexts))
    ms = min(runs)
    print(f"\n[cities] {ms:.3f} ms/call over {len(contexts)} contexts")
    assert ms < 0.6
