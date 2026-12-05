"""polybots_extra.territory: shapes, ranges, fairness (fog masking), semantics against per-tile recomputation from the
raw engine planes, the memory=None path, and speed. Plays real engine games (data seeds 30100-30199 only)."""

import sys
import time
import timeit
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

pytest.importorskip("engine_fast")

from pol_env.Tribes.py.polybots_extra import Ctx, iter_contexts  # noqa: E402
from pol_env.Tribes.py.polybots_extra import territory as T  # noqa: E402

SEEDS = (30100, 30101, 30102)
P = {n: i for i, n in enumerate(T.PLANES)}
S = {n: i for i, n in enumerate(T.SCALARS)}
L = {n: i for i, n in enumerate(T.LEGAL)}
MEMORY_SCALARS = ("own_territory_delta", "enemy_territory_delta", "explored_delta", "enemy_territory_max_n")


def raw(turn):
    """Raw planes by name, flat by tile index y * size + x (independent of arena_bot.Planes)."""
    names = list(turn.names["tile_planes"])
    tiles = np.asarray(turn.tiles)
    return {n: tiles[i] for i, n in enumerate(names)}


def reference(ctx):
    """Per-tile recomputation of the main planes, from the raw engine arrays, as dicts {(x, y): value}."""
    turn, size, me = ctx.turn, ctx.size, ctx.me
    r = raw(turn)
    pf = list(turn.names["player_fields"])
    my_tribe = [int(row[pf.index("tribe")]) for row in np.asarray(turn.players) if int(row[pf.index("seat")]) == me][0]
    out = {k: np.zeros((size, size)) for k in ("explored", "own", "enemy", "unclaimed", "unseen", "own_climate",
                                                "enemy_climate", "frontier", "effect_any", "ruin_hint")}
    for t in range(size * size):
        x, y = t % size, t // size
        ex = int(r["explored"][t]) == 1
        out["explored"][x, y] = ex
        if not ex:
            out["ruin_hint"][x, y] = int(r["ruin_hint"][t]) > 0
            continue
        o = int(r["owner"][t])
        out["own"][x, y] = o == me
        out["enemy"][x, y] = o > 0 and o != me
        out["unclaimed"][x, y] = o == 0
        rc = int(r["ruling_city"][t])
        out["unseen"][x, y] = o > 0 and o != me and not (rc >= 0 and int(r["explored"][rc]) == 1)
        cl = int(r["climate"][t])
        out["own_climate"][x, y] = cl == my_tribe
        out["enemy_climate"][x, y] = cl > 0 and cl != my_tribe
        out["effect_any"][x, y] = int(r["effects"][t]) != 0
        nb = [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy)
              and 0 <= x + dx < size and 0 <= y + dy < size]
        out["frontier"][x, y] = any(int(r["explored"][ny * size + nx]) != 1 for nx, ny in nb)
    return out


def cheb_dist(mask, x, y):
    pts = np.argwhere(mask)
    return None if len(pts) == 0 else int(np.max(np.abs(pts - [x, y]), axis=1).min())


def check_shapes(out, ctx):
    size, n = ctx.size, len(ctx.tr.legal)
    assert out["planes"].shape == (len(T.PLANES), size, size) and out["planes"].dtype == np.float32
    assert out["scalars"].shape == (len(T.SCALARS),) and out["scalars"].dtype == np.float32
    assert out["legal"].shape == (n, len(T.LEGAL)) and out["legal"].dtype == np.float32
    for k in ("planes", "scalars", "legal"):
        v = out[k]
        assert np.isfinite(v).all(), k
        if v.size == 0:
            continue
        assert v.min() >= -1.0 - 1e-6 and v.max() <= 2.0 + 1e-6, (k, v.min(), v.max())
    assert out["planes"].min() >= 0.0


@pytest.fixture(scope="module")
def played():
    """One pass over the games: per decision the output with memory, the output without, timing, and checks data."""
    rows = []
    times, ptimes = [], []
    for seed, seat, ctx in iter_contexts(seeds=SEEDS, max_decisions=400):
        t0 = time.perf_counter()
        _ = ctx.p
        ptimes.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        out = T.compute(ctx)
        times.append(time.perf_counter() - t0)
        nomem = T.compute(Ctx(turn=ctx.turn, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        check_shapes(out, ctx)
        check_shapes(nomem, ctx)
        rows.append(dict(seed=seed, seat=seat, ctx=ctx, out=out, nomem=nomem, i=len(rows),
                         ref=reference(ctx) if len(rows) % 4 == 0 else None,
                         raw={k: v.copy() for k, v in raw(ctx.turn).items()} if len(rows) % 4 == 0 else None,
                         perturbed=perturbed_output(ctx) if len(rows) % 7 == 0 else None,
                         legal=[dict(a) for a in ctx.tr.legal]))
    return rows, np.array(times), np.array(ptimes)


def perturbed_output(ctx):
    """The output after filling every unexplored tile's non-hint data with garbage (must not change anything)."""
    turn = ctx.turn
    names = list(turn.names["tile_planes"])
    tiles = np.array(turn.tiles, copy=True)
    unex = tiles[names.index("explored")] != 1
    rng = np.random.default_rng(0)
    for n in names:
        if n in ("explored", "ruin_hint"):
            continue
        row = tiles[names.index(n)]
        row[unex] = rng.integers(1, 3 if n in ("owner", "unit_owner", "capital_of") else 30, int(unex.sum()))
    t2 = SimpleNamespace(**{k: v for k, v in vars(turn).items() if not k.startswith("_")})
    t2.tiles = tiles
    return T.compute(Ctx(turn=t2, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))


def frozen(ctx):
    """A copy of a context that no longer shares the engine batch's buffers (for repeated timing)."""
    t2 = SimpleNamespace(**{k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
                            for k, v in vars(ctx.turn).items() if not k.startswith("_")})
    return Ctx(turn=t2, tr=ctx.tr, turns_ended=ctx.turns_ended, memory={})


def test_enough_contexts_and_timing(played):
    rows, times, ptimes = played
    assert len(rows) >= 300
    ctxs = [frozen(r["ctx"]) for r in rows]
    for c in ctxs:
        _ = c.p
    passes = []
    for _ in range(3):  # best of 3 passes: other processes share this machine
        t0 = time.perf_counter()
        for c in ctxs:
            T.compute(c)
        passes.append((time.perf_counter() - t0) / len(ctxs))
    ms = min(passes) * 1e3
    # the budget is 0.6 ms/call; on a machine loaded by other jobs every numpy call slows down alike, so the budget
    # grows with the cost of one small numpy op measured now (about 0.3-0.6 us on an idle machine)
    a, b = np.ones(121, bool), np.zeros(121, bool)
    op_us = min(timeit.repeat(lambda: a & b, number=20000, repeat=5)) / 20000 * 1e6
    limit = 0.6 * max(1.0, op_us / 0.6)
    print(f"\nterritory.compute: {ms:.3f} ms/call (best of 3 passes over {len(ctxs)} contexts; in-game first pass "
          f"mean {times.mean() * 1e3:.3f}, p95 {np.percentile(times, 95) * 1e3:.3f} ms; mean legal "
          f"{np.mean([len(r['legal']) for r in rows]):.1f}; numpy op {op_us:.2f} us, limit {limit:.2f} ms)")
    assert ms < limit


def test_planes_match_per_tile_reference(played):
    rows, _, _ = played
    checked = 0
    for r in rows:
        if r["ref"] is None:
            continue
        pl, ref = r["out"]["planes"], r["ref"]
        np.testing.assert_array_equal(pl[P["explored"]], ref["explored"])
        np.testing.assert_array_equal(pl[P["own_territory"]], ref["own"])
        np.testing.assert_array_equal(pl[P["enemy_territory"]], ref["enemy"])
        np.testing.assert_array_equal(pl[P["unclaimed"]], ref["unclaimed"])
        np.testing.assert_array_equal(pl[P["enemy_territory_city_unseen"]], ref["unseen"])
        np.testing.assert_array_equal(pl[P["own_climate"]], ref["own_climate"])
        np.testing.assert_array_equal(pl[P["enemy_climate"]], ref["enemy_climate"])
        np.testing.assert_array_equal(pl[P["exploration_frontier"]], ref["frontier"])
        np.testing.assert_array_equal(pl[P["ruin_hint"]], ref["ruin_hint"])
        eff = pl[[P[n] for n in ("effect_flooded", "effect_swamped", "effect_tentacle", "effect_algae",
                                 "effect_other")]].max(axis=0)
        np.testing.assert_array_equal(eff, ref["effect_any"])
        # border contact and enemy proximity from their definitions
        size = r["ctx"].size
        own, enemy = ref["own"].astype(bool), ref["enemy"].astype(bool)
        for x in range(size):
            for y in range(size):
                nb = [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                      if 0 <= x + dx < size and 0 <= y + dy < size]
                want = (own[x, y] and any(enemy[a, b] for a, b in nb)) or \
                       (enemy[x, y] and any(own[a, b] for a, b in nb))
                assert pl[P["border_contact"], x, y] == want
                d = cheb_dist(enemy, x, y)
                assert pl[P["enemy_territory_proximity"], x, y] == pytest.approx(
                    0.0 if d is None else 1 - d / (size - 1), abs=1e-6)
        # the planes partition explored tiles by owner
        np.testing.assert_array_equal(pl[P["own_territory"]] + pl[P["enemy_territory"]] + pl[P["unclaimed"]],
                                      pl[P["explored"]])
        checked += 1
    assert checked >= 50


def test_coverage_of_rare_cases(played):
    """The games reach the cases the features exist for: enemy land under an unexplored city, enemy climate."""
    rows, _, _ = played
    assert any(r["out"]["planes"][P["enemy_territory_city_unseen"]].any() for r in rows)
    assert any(r["out"]["planes"][P["enemy_climate"]].any() for r in rows)
    assert any(r["out"]["planes"][P["border_contact"]].any() for r in rows)
    assert any((r["out"]["legal"][:, L["move_enemy_territory_approach"]] != 0).any() for r in rows)


def test_scalars_semantics(played):
    rows, _, _ = played
    for r in rows:
        if r["ref"] is None:
            continue
        sc, ref, ctx = r["out"]["scalars"], r["ref"], r["ctx"]
        size = ctx.size
        area = size * size
        assert sc[S["explored_frac"]] == pytest.approx(ref["explored"].sum() / area, abs=1e-6)
        assert sc[S["own_territory_n"]] == pytest.approx(min(2, ref["own"].sum() / 30), abs=1e-6)
        assert sc[S["enemy_territory_n"]] == pytest.approx(min(2, ref["enemy"].sum() / 30), abs=1e-6)
        assert sc[S["enemy_territory_city_unseen_n"]] == pytest.approx(min(2, ref["unseen"].sum() / 30), abs=1e-6)
        assert sc[S["enemy_territory_seen"]] == float(ref["enemy"].any())
        assert sc[S["enemy_climate_seen"]] == float(ref["enemy_climate"].any())
        # direction: recompute the reference tile (the explored own capital) and the centroid
        rw = r["raw"]
        caps = [t for t in range(area) if int(rw["explored"][t]) == 1 and int(rw["improvement"][t]) == 1
                and int(rw["owner"][t]) == ctx.me and int(rw["capital_of"][t]) == ctx.me]
        assert sc[S["ref_is_capital"]] == float(bool(caps))
        if caps and ref["enemy"].any():
            cx, cy = caps[0] % size, caps[0] // size
            pts = np.argwhere(ref["enemy"])
            assert sc[S["enemy_territory_dx"]] == pytest.approx((pts[:, 0].mean() - cx) / (size - 1), abs=1e-5)
            assert sc[S["enemy_territory_dy"]] == pytest.approx((pts[:, 1].mean() - cy) / (size - 1), abs=1e-5)
            assert sc[S["enemy_territory_dist"]] == pytest.approx(
                cheb_dist(ref["enemy"], cx, cy) / (size - 1), abs=1e-6)
        if caps:
            cx, cy = caps[0] % size, caps[0] // size
            if ref["enemy_climate"].any():
                pts = np.argwhere(ref["enemy_climate"])
                assert sc[S["enemy_climate_dx"]] == pytest.approx((pts[:, 0].mean() - cx) / (size - 1), abs=1e-5)
                assert sc[S["enemy_climate_dy"]] == pytest.approx((pts[:, 1].mean() - cy) / (size - 1), abs=1e-5)
                assert sc[S["enemy_climate_dist"]] == pytest.approx(
                    cheb_dist(ref["enemy_climate"], cx, cy) / (size - 1), abs=1e-6)
            unexp = ~ref["explored"].astype(bool)
            if unexp.any():
                pts = np.argwhere(unexp)
                assert sc[S["unexplored_dx"]] == pytest.approx((pts[:, 0].mean() - cx) / (size - 1), abs=1e-5)
                assert sc[S["unexplored_dy"]] == pytest.approx((pts[:, 1].mean() - cy) / (size - 1), abs=1e-5)
        n_own, n_enemy = ref["own"].sum(), ref["enemy"].sum()
        assert sc[S["territory_balance"]] == pytest.approx((n_own - n_enemy) / (n_own + n_enemy + 1), abs=1e-6)
        assert sc[S["unclaimed_frac"]] == pytest.approx(ref["unclaimed"].sum() / area, abs=1e-6)
        assert sc[S["own_climate_frac"]] == pytest.approx(ref["own_climate"].sum() / area, abs=1e-6)
        assert sc[S["enemy_climate_frac"]] == pytest.approx(ref["enemy_climate"].sum() / area, abs=1e-6)
        assert sc[S["frontier_n"]] == pytest.approx(min(2, ref["frontier"].sum() / 30), abs=1e-6)
        assert sc[S["ruin_hint_n"]] == pytest.approx(min(2, ref["ruin_hint"].sum() / 5), abs=1e-6)
        assert sc[S["effect_tiles_n"]] == pytest.approx(min(2, ref["effect_any"].sum() / 10), abs=1e-6)
        n_route = sum(1 for t in range(area) if int(rw["explored"][t]) == 1 and int(rw["route"][t]) > 0)
        assert sc[S["route_n"]] == pytest.approx(min(2, n_route / 20), abs=1e-6)
        assert sc[S["border_contact_n"]] == pytest.approx(
            min(2, r["out"]["planes"][P["border_contact"]].sum() / 10), abs=1e-6)


def test_legal_target_features(played):
    rows, _, _ = played
    checked_moves = 0
    for r in rows:
        if r["ref"] is None:
            continue
        lg, ref, ctx = r["out"]["legal"], r["ref"], r["ctx"]
        size = ctx.size
        rw = r["raw"]
        for i, a in enumerate(r["legal"]):
            x, y = a.get("dst_x", a.get("target_x")), a.get("dst_y", a.get("target_y"))
            if x is None or y is None:
                assert not lg[i].any(), a["type"]
                continue
            assert lg[i, L["dst_explored"]] == ref["explored"][x, y]
            assert lg[i, L["dst_own_territory"]] == ref["own"][x, y]
            assert lg[i, L["dst_enemy_territory"]] == ref["enemy"][x, y]
            assert lg[i, L["dst_enemy_climate"]] == ref["enemy_climate"][x, y]
            if a["type"] != "MOVE":
                assert not lg[i, L["move_reveal_n"]:].any()
                continue
            sx, sy = a["src_x"], a["src_y"]
            rad = 2 if int(rw["terrain"][y * size + x]) == 4 else 1
            hidden = sum(1 for dx in range(-rad, rad + 1) for dy in range(-rad, rad + 1)
                         if 0 <= x + dx < size and 0 <= y + dy < size and not ref["explored"][x + dx, y + dy])
            assert lg[i, L["move_reveal_n"]] == pytest.approx(min(2, hidden / 8), abs=1e-6)
            assert lg[i, L["move_leaves_own_territory"]] == float(bool(ref["own"][sx, sy]) and not ref["own"][x, y])
            assert lg[i, L["move_enters_enemy_territory"]] == float(
                (not ref["enemy"][sx, sy]) and bool(ref["enemy"][x, y]))
            ds, dd = cheb_dist(ref["enemy"], sx, sy), cheb_dist(ref["enemy"], x, y)
            want = 0.0 if ds is None else float(np.clip(ds - dd, -1, 1))
            assert lg[i, L["move_enemy_territory_approach"]] == pytest.approx(want)
            checked_moves += 1
    assert checked_moves >= 100


def test_fog_does_not_leak(played):
    """Garbage on unexplored tiles (owner, climate, effects, route, units, cities) changes nothing."""
    rows, _, _ = played
    n = 0
    for r in rows:
        if r["perturbed"] is None:
            continue
        for k in ("planes", "scalars", "legal"):
            np.testing.assert_array_equal(r["perturbed"][k], r["nomem"][k], err_msg=k)
        n += 1
    assert n >= 30


def test_memory_none_path_and_memory_semantics(played):
    rows, _, _ = played
    mem_idx = [S[n] for n in MEMORY_SCALARS]
    other = [i for i in range(len(T.SCALARS)) if i not in mem_idx]
    by_game = {}
    for r in rows:
        np.testing.assert_array_equal(r["nomem"]["planes"], r["out"]["planes"])
        np.testing.assert_array_equal(r["nomem"]["legal"], r["out"]["legal"])
        np.testing.assert_array_equal(r["nomem"]["scalars"][other], r["out"]["scalars"][other])
        assert not r["nomem"]["scalars"][mem_idx].any()
        by_game.setdefault((r["seed"], r["seat"]), []).append(r)
    nonzero = 0
    for seq in by_game.values():
        prev_te, last, then, max_enemy = None, None, None, 0
        for r in seq:
            pl, te = r["out"]["planes"], r["ctx"].turns_ended
            cur = (int(pl[P["own_territory"]].sum()), int(pl[P["enemy_territory"]].sum()),
                   int(pl[P["explored"]].sum()))
            if prev_te is not None and te != prev_te:
                then = last
            prev_te, last = te, cur
            max_enemy = max(max_enemy, cur[1])
            sc = r["out"]["scalars"]
            if then is None:
                assert sc[S["own_territory_delta"]] == 0 and sc[S["explored_delta"]] == 0
            else:
                assert sc[S["own_territory_delta"]] == pytest.approx(np.clip((cur[0] - then[0]) / 10, -1, 1))
                assert sc[S["enemy_territory_delta"]] == pytest.approx(np.clip((cur[1] - then[1]) / 10, -1, 1))
                assert sc[S["explored_delta"]] == pytest.approx(np.clip((cur[2] - then[2]) / 20, 0, 2))
            assert sc[S["enemy_territory_max_n"]] == pytest.approx(min(2, max_enemy / 30))
            nonzero += bool(sc[mem_idx[:3]].any())
        assert "territory" in seq[-1]["ctx"].memory
    assert nonzero > 0


def replaced_turn(turn, **fields):
    t2 = SimpleNamespace(**{k: v for k, v in vars(turn).items() if not k.startswith("_")})
    for k, v in fields.items():
        setattr(t2, k, v)
    return t2


def test_opponent_tribe_identity_is_not_encoded(played):
    """Which tribe the enemy is (its climate id on explored tiles, its row in the players table) changes nothing:
    the group says only "a climate that is not ours", so the opponent's tribe stays hidden before contact."""
    rows, _, _ = played
    n = 0
    for r in rows[::5]:
        ctx = r["ctx"]
        turn = ctx.turn
        names = list(turn.names["tile_planes"])
        pf = list(turn.names["player_fields"])
        players = np.array(turn.players, copy=True)
        mine = [int(row[pf.index("tribe")]) for row in players if int(row[pf.index("seat")]) == ctx.me][0]
        other = 99 if mine != 99 else 98
        tiles = np.array(turn.tiles, copy=True)
        cl = tiles[names.index("climate")]
        cl[(cl > 0) & (cl != mine)] = other
        for row in players:
            if int(row[pf.index("seat")]) != ctx.me:
                row[pf.index("tribe")] = other
        got = T.compute(Ctx(turn=replaced_turn(turn, tiles=tiles, players=players), tr=ctx.tr,
                            turns_ended=ctx.turns_ended, memory=None))
        for k in ("planes", "scalars", "legal"):
            np.testing.assert_array_equal(got[k], r["nomem"][k], err_msg=k)
        n += 1
    assert n >= 50


def test_memory_dict_reused_for_a_new_game_starts_over(played):
    """If a caller hands the previous game's memory dict to a new game (turns_ended goes back), the group's memory
    starts over: the new game's outputs equal those with a fresh dict."""
    rows, _, _ = played
    games = {}
    for r in rows:
        games.setdefault((r["seed"], r["seat"]), []).append(r["ctx"])
    seqs = list(games.values())
    first, second = seqs[0], next(s for s in seqs[1:] if s[0].turns_ended < seqs[0][-1].turns_ended)
    shared, fresh = {}, {}
    for c in first:
        T.compute(Ctx(turn=c.turn, tr=c.tr, turns_ended=c.turns_ended, memory=shared))
    for c in second:
        a = T.compute(Ctx(turn=c.turn, tr=c.tr, turns_ended=c.turns_ended, memory=shared))
        b = T.compute(Ctx(turn=c.turn, tr=c.tr, turns_ended=c.turns_ended, memory=fresh))
        np.testing.assert_array_equal(a["scalars"], b["scalars"])


def test_names_are_unique_snake_case():
    for names in (T.PLANES, T.SCALARS, T.LEGAL):
        assert len(set(names)) == len(names)
        assert all(n == n.lower() and " " not in n for n in names)
