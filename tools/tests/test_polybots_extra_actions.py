"""Tests for pol_env/Tribes/py/polybots_extra/actions.py (per-legal-action context, legal summary, legal planes).

Real engine games (seeds 30100-30199 only). Each feature family is checked against an independent computation from
the raw move table or raw planes; the growth features are checked by playing the action and reading the city.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from pol_env.Tribes.py.polybots_extra import Ctx, actions as A, iter_contexts  # noqa: E402
from tools import arena_bot as ab  # noqa: E402

SEEDS = (30100, 30101, 30102, 30103, 30104)


@pytest.fixture(scope="module")
def contexts():
    out = []
    for seed, seat, ctx in iter_contexts(seeds=SEEDS, max_decisions=250):
        out.append((ctx, A.compute(ctx)))
    assert len(out) >= 300
    return out


def col(name):
    return A.LEGAL.index(name)


def sc(name):
    return A.SCALARS.index(name)


def raw_moves(ctx):
    turn = ctx.turn
    kinds = {int(v): k for k, v in turn.names["kinds"].items()}
    cols = list(turn.names["move_fields"])
    rows = np.asarray(turn.moves)
    return [(kinds.get(int(r[cols.index("kind")])), int(r[cols.index("source")]), int(r[cols.index("target")]),
             int(r[cols.index("option")]), int(r[cols.index("price")])) for r in rows]


def test_names_unique_and_snake_case():
    for names in (A.PLANES, A.SCALARS, A.LEGAL):
        assert len(set(names)) == len(names)
        assert all(n.replace("_", "").isalnum() and n == n.lower() for n in names)


def test_shapes_finite_ranges(contexts):
    for ctx, out in contexts:
        size, n = ctx.size, len(ctx.tr.legal)
        assert out["planes"].shape == (len(A.PLANES), size, size) and out["planes"].dtype == np.float32
        assert out["scalars"].shape == (len(A.SCALARS),) and out["scalars"].dtype == np.float32
        assert out["legal"].shape == (n, len(A.LEGAL)) and out["legal"].dtype == np.float32
        for v in out.values():
            assert np.isfinite(v).all()
            assert v.size == 0 or (v.min() >= -1.0 and v.max() <= 2.0)


def test_memory_none_same_output(contexts):
    for ctx, out in contexts[::7]:
        again = A.compute(Ctx(turn=ctx.turn, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        for k in out:
            np.testing.assert_array_equal(out[k], again[k])


def test_empty_legal_list(contexts):
    ctx = contexts[0][0]
    tr = ab.translate(ctx.turn, ctx.turns_ended, with_moves=False)
    out = A.compute(Ctx(turn=ctx.turn, tr=tr, turns_ended=ctx.turns_ended, memory=None))
    assert out["legal"].shape == (0, len(A.LEGAL))
    assert not out["planes"].any() and not out["scalars"].any()


def test_legal_planes_and_counts_match_raw_moves(contexts):
    for ctx, out in contexts:
        p, size = ctx.p, ctx.size
        attack = np.zeros((size, size))
        move = np.zeros((size, size))
        capture = np.zeros((size, size))
        n_move = n_attack = 0
        movers = set()
        for kind, src, dst, option, price in raw_moves(ctx):
            if kind == "Attack" and src >= 0 and dst >= 0:
                attack[p.xy(dst)] += 1
                n_attack += 1
            elif kind == "Move" and src >= 0 and dst >= 0:
                move[p.xy(dst)] += 1
                n_move += 1
                movers.add(src)
            elif kind == "Capture" and src >= 0:
                capture[p.xy(dst if dst >= 0 else src)] = 1
        np.testing.assert_allclose(out["planes"][A.PLANES.index("legal_attack_targets")], np.minimum(attack / 4, 2))
        np.testing.assert_allclose(out["planes"][A.PLANES.index("legal_move_dest_count")], np.minimum(move / 4, 2))
        np.testing.assert_array_equal(out["planes"][A.PLANES.index("legal_capture_tiles")], capture)
        assert out["scalars"][sc("n_move")] == pytest.approx(min(n_move / 50, 2))
        n_conv = sum(a["type"] == "CONVERT" for a in ctx.tr.legal)
        assert out["scalars"][sc("n_attack")] * 10 + out["scalars"][sc("n_convert")] * 5 == pytest.approx(n_attack)
        assert out["scalars"][sc("n_convert")] == pytest.approx(n_conv / 5)
        assert out["scalars"][sc("units_can_move")] == pytest.approx(min(len(movers) / 10, 2))
        assert out["scalars"][sc("n_legal_log")] == pytest.approx(np.log1p(len(ctx.tr.legal)) / np.log1p(500))


def test_star_cost_matches_raw_price(contexts):
    for ctx, out in contexts:
        stars = int(ctx.turn.scalars[list(ctx.turn.names["scalar_fields"]).index("stars")])
        rows = raw_moves(ctx)
        for i, a in enumerate(ctx.tr.legal):
            price = max(0, rows[ctx.tr.arena_index[i]][4])
            if a["type"] not in ("BUILD_ROAD", "BURN_FOREST", "SPAWN", "RESEARCH_TECH", "RESOURCE_GATHERING", "BUILD"):
                price = 0  # translate gives the other types no star cost
            assert out["legal"][i, col("star_cost_frac")] == pytest.approx(min(price / max(stars, 1), 1.0))
            assert out["legal"][i, col("stars_after")] == pytest.approx(np.clip((stars - price) / 20, -1, 2))


def test_progress_before_uses_city_progress_not_population(contexts):
    seen = 0
    for ctx, out in contexts:
        p = ctx.p
        for i, a in enumerate(ctx.tr.legal):
            if a["type"] not in ("BUILD", "RESOURCE_GATHERING"):
                continue
            cx, cy = a["city_x"], a["city_y"]
            need = max(1, int(p["improvement_level"][cx, cy])) + 1
            want = np.clip(int(p["city_progress"][cx, cy]) / need, -1, 1)
            assert out["legal"][i, col("growth_progress_before")] == pytest.approx(want)
            seen += 1
    assert seen > 20


def _city(turn, x, y):
    p = ab.planes(turn)
    return int(p["improvement_level"][x, y]), int(p["city_progress"][x, y])


def test_growth_prediction_matches_engine():
    """Play growth actions in real games: the predicted level-up and population gain match what the engine does."""
    ef = pe.import_engine()
    batch = pe.make_batch(ef, 11)
    rng = np.random.default_rng(7)
    checked = {"ups": 0, "no_ups": 0, "destroy": 0}
    mismatches = []
    for seed in range(30150, 30166):
        game = pe.EngineGame(batch, ef)
        game.reset(seed, [10, 4], 1, pe.MODE_MIGHT, 3000)
        for _ in range(700):
            if not game.playing():
                break
            turn, seat = game.turn(), game.mover()
            tr = ab.translate(turn, game.turns_ended[seat])
            rows = [i for i, a in enumerate(tr.legal) if a["type"] in ("BUILD", "RESOURCE_GATHERING", "DESTROY")]
            if rows and rng.random() < 0.7:
                i = int(rng.choice(rows))
                a = tr.legal[i]
                f = A.compute(Ctx(turn=turn, tr=tr, turns_ended=game.turns_ended[seat], memory=None))["legal"][i]
                cx, cy = a["city_x"], a["city_y"]
                lvl0, prog0 = _city(turn, cx, cy)
                game.play(tr.arena_index[i])
                after = game.turn() if game.mover() == seat else game.other_turn()
                lvl1, prog1 = _city(after, cx, cy)
                gain = round(float(f[col("growth_pop_gain")]) * 4)
                ups = bool(f[col("growth_levels_up")])
                if ups != (lvl1 > lvl0):
                    mismatches.append((a["type"], a.get("building_type"), lvl0, prog0, lvl1, prog1, gain, ups))
                elif not ups:
                    if prog1 - prog0 != gain:
                        mismatches.append((a["type"], a.get("building_type"), lvl0, prog0, lvl1, prog1, gain, ups))
                    checked["destroy" if a["type"] == "DESTROY" else "no_ups"] += 1
                else:
                    checked["ups"] += 1
            else:
                game.play(pe.random_move(turn, rng))
    total = sum(checked.values())
    assert checked["ups"] >= 10 and checked["no_ups"] >= 30 and checked["destroy"] >= 5, checked
    print(f"\ngrowth: {checked}, mismatches {len(mismatches)}: {mismatches[:5]}")
    assert len(mismatches) <= 0.02 * total, mismatches[:10]


def test_research_unlocks_match_train_moves(contexts):
    """Every trainable unit kind that a tech unlocks appears in the legal list only once that tech is researched."""
    by_kind = {k: t for t, k in A.TECH_UNLOCKS.items()}
    trained = set()
    for ctx, out in contexts:
        techs = {ab.TECH_TO_OURS.get(int(t)) for t in np.asarray(ctx.turn.tech).reshape(-1)}
        for i, a in enumerate(ctx.tr.legal):
            if a["type"] == "SPAWN":
                kind = A.OUR_NAME_TO_KIND[a["unit_type"]]
                trained.add(kind)
                if kind in by_kind:
                    assert by_kind[kind] in techs, (a["unit_type"], techs)
                atk, de, hp = ab.UNIT_STATS[kind]
                assert out["legal"][i, col("new_unit_attack")] == pytest.approx(atk / 50)
                assert out["legal"][i, col("new_unit_defence")] == pytest.approx(de / 50)
                assert out["legal"][i, col("new_unit_hp")] == pytest.approx(hp / 400)
            elif a["type"] == "RESEARCH_TECH":
                unlocks = a["tech_type"] in A.TECH_UNLOCKS
                assert out["legal"][i, col("research_unlocks_unit")] == float(unlocks)
                assert out["legal"][i, col("research_tier")] == pytest.approx(A.TECH_TIER[a["tech_type"]] / 3)
                if a["tech_type"] == "RIDING":
                    assert out["legal"][i, col("new_unit_move")] == pytest.approx(2 / 3)
    assert 2 in trained  # warriors are trainable from the start


def test_capture_kind(contexts):
    seen = 0
    for ctx, out in contexts:
        p, me = ctx.p, ctx.me
        for i, a in enumerate(ctx.tr.legal):
            if a["type"] != "CAPTURE":
                continue
            x, y = a["target_x"], a["target_y"]
            city = ab.is_city(p, x, y)
            enemy_city = city and int(p["owner"][x, y]) != me
            assert out["legal"][i, col("capture_enemy_city")] == float(enemy_city)
            assert out["legal"][i, col("capture_village")] == float(not city and int(p["improvement"][x, y]) == 1)
            assert out["legal"][i, col("capture_enemy_capital")] == \
                float(enemy_city and int(p["capital_of"][x, y]) == int(p["owner"][x, y]))
            seen += 1
    assert seen >= 1


def _brute_nearest(mask, x, y):
    pts = [(i, j) for i in range(mask.shape[0]) for j in range(mask.shape[1]) if mask[i, j]]
    return min(max(abs(i - x), abs(j - y)) for i, j in pts) if pts else None


def test_move_features_brute_force(contexts):
    checked = 0
    for ctx, out in contexts[::5]:
        p, me, size = ctx.p, ctx.me, ctx.size
        explored = p["explored"] == 1
        ex = lambda name: np.where(explored, p[name], 0)  # noqa: E731
        city = np.zeros((size, size), bool)
        village = np.zeros((size, size), bool)
        for x in range(size):
            for y in range(size):
                if explored[x, y] and int(p["improvement"][x, y]) == 1:
                    (city if ab.is_city(p, x, y) else village)[x, y] = True
        enemy = (explored & (ex("unit_kind") > 0) & (ex("unit_owner") > 0) & (ex("unit_owner") != me)) | \
            (city & (p["owner"] != me))
        unexplored = ~explored
        road = explored & ((p["road"] > 0) | city)
        for i, a in enumerate(ctx.tr.legal):
            if a["type"] != "MOVE":
                continue
            sx, sy, dx, dy = a["src_x"], a["src_y"], a["dst_x"], a["dst_y"]
            for name, mask in (("move_toward_enemy", enemy), ("move_toward_village", village),
                               ("move_toward_unexplored", unexplored)):
                d0, d1 = _brute_nearest(mask, sx, sy), _brute_nearest(mask, dx, dy)
                want = 0.0 if d0 is None else np.clip((d0 - d1) / 3, -1, 1)
                assert out["legal"][i, col(name)] == pytest.approx(want), name
            r = 2 if explored[dx, dy] and int(p["terrain"][dx, dy]) == 4 else 1
            n_hidden = sum(unexplored[x, y] for x in range(max(0, dx - r), min(size, dx + r + 1))
                           for y in range(max(0, dy - r), min(size, dy + r + 1)))
            assert out["legal"][i, col("move_reveals")] == pytest.approx(min(n_hidden / 9, 2))
            assert out["legal"][i, col("move_onto_road")] == float(road[dx, dy])
            assert out["legal"][i, col("move_along_road")] == float(road[dx, dy] and road[sx, sy])
            assert out["legal"][i, col("move_onto_village")] == float(village[dx, dy])
            assert out["legal"][i, col("move_dist")] == pytest.approx(max(abs(dx - sx), abs(dy - sy)) / 3)
            checked += 1
        non_move = [i for i, a in enumerate(ctx.tr.legal) if a["type"] != "MOVE"]
        assert not out["legal"][non_move, col("move_dist"):].any()
    assert checked > 100


def test_unexplored_tiles_do_not_leak(contexts):
    """Writing enemy units / villages onto unexplored tiles must not change any output."""
    for ctx, out in contexts[::11]:
        p = ctx.p
        hidden = p["explored"] != 1
        if not hidden.any():
            continue
        turn = ctx.turn
        names = list(turn.names["tile_planes"])
        tiles = np.asarray(turn.tiles).copy()
        flat = hidden.T.reshape(-1)  # planes are [x][y], tiles are y * size + x
        other = 3 - ctx.me
        for name, value in (("unit_kind", 2), ("unit_owner", other), ("improvement", 1), ("owner", other),
                            ("road", 1), ("terrain", 4), ("capital_of", other), ("ruling_city", -1),
                            ("city_progress", 7), ("improvement_level", 3)):
            tiles[names.index(name), flat] = value
        fake = type(turn)(**{**vars(turn), "tiles": tiles}) if hasattr(turn, "__dict__") else turn
        fake.__dict__.pop("_planes", None)
        again = A.compute(Ctx(turn=fake, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        for k in out:
            np.testing.assert_array_equal(out[k], again[k])
        tiles[names.index("improvement"), flat] = ab.IMPROVEMENT_RUIN  # hidden ruins too
        fake2 = type(turn)(**{**vars(turn), "tiles": tiles})
        fake2.__dict__.pop("_planes", None)
        again = A.compute(Ctx(turn=fake2, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        for k in out:
            np.testing.assert_array_equal(out[k], again[k])


def test_pop_growth_reward_is_a_lower_bound():
    """LEVEL_UP with population growth: +3, and the engine's held excess (hidden from the view) can only add to it,
    so a predicted level-up always happens and the progress never ends below the prediction."""
    ef = pe.import_engine()
    batch = pe.make_batch(ef, 11)
    rng = np.random.default_rng(3)
    seen = {"ups": 0, "hidden_ups": 0, "no_ups": 0}
    for seed in range(30170, 30190):
        game = pe.EngineGame(batch, ef)
        game.reset(seed, [10, 4], 1, pe.MODE_MIGHT, 3000)
        for _ in range(1500):
            if not game.playing():
                break
            turn, seat = game.turn(), game.mover()
            tr = ab.translate(turn, game.turns_ended[seat])
            rows = [i for i, a in enumerate(tr.legal) if a["type"] == "LEVEL_UP"]
            if rows:
                out = A.compute(Ctx(turn=turn, tr=tr, turns_ended=game.turns_ended[seat], memory=None))["legal"]
                for i in rows:
                    pop = tr.legal[i]["levelup_choice"] == "POP_GROWTH"
                    assert out[i, col("growth_pop_gain")] == pytest.approx(0.75 if pop else 0.0)
                    if not pop:
                        assert not out[i, col("growth_progress_before"):col("growth_levels_up") + 1].any()
                pops = [i for i in rows if tr.legal[i]["levelup_choice"] == "POP_GROWTH"]
                if pops:
                    i = pops[0]
                    cx, cy = tr.legal[i]["city_x"], tr.legal[i]["city_y"]
                    lvl0, prog0 = _city(turn, cx, cy)
                    need = lvl0 + 1
                    game.play(tr.arena_index[i])
                    after = game.turn() if game.mover() == seat else game.other_turn()
                    lvl1, prog1 = _city(after, cx, cy)
                    if out[i, col("growth_levels_up")]:
                        assert lvl1 > lvl0
                        seen["ups"] += 1
                    elif lvl1 > lvl0:
                        seen["hidden_ups"] += 1
                    else:
                        assert prog1 >= round(float(out[i, col("growth_progress_after")]) * need)
                        seen["no_ups"] += 1
                    continue
            rows = [i for i, a in enumerate(tr.legal) if a["type"] in ("BUILD", "RESOURCE_GATHERING", "LEVEL_UP")]
            if rows and rng.random() < 0.8:
                game.play(tr.arena_index[int(rng.choice(rows))])
            else:
                game.play(pe.random_move(turn, rng))
    print(f"\npop growth reward: {seen}")
    assert seen["no_ups"] >= 5 and seen["hidden_ups"] >= 1, seen  # the excess is real and hidden


def _numpy_slowdown() -> float:
    """How much slower than nominal this machine runs small numpy ops right now (1.0 = an idle laptop, where an
    11x11 np.where takes about 1 us). Other jobs on the machine inflate every timing; the budget scales with it."""
    import timeit
    a, b = np.zeros((11, 11), bool), np.ones((11, 11), np.int64)
    us = min(timeit.repeat(lambda: np.where(a, b, 0), number=2000, repeat=5)) / 2000 * 1e6
    return max(1.0, us / 1.0)


def test_speed(contexts):
    items = [ctx for ctx, _ in contexts]
    for ctx in items:
        ctx.p  # planes are built once per turn and shared by every group
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        for ctx in items:
            A.compute(ctx)
        best = min(best, (time.perf_counter() - start) * 1000 / len(items))
    slowdown = _numpy_slowdown()
    print(f"\nactions.compute: {best:.3f} ms/call over {len(items)} contexts "
          f"(numpy slowdown {slowdown:.1f}x, normalised {best / slowdown:.3f} ms)")
    # The group budget is 0.6 ms per call on the raw clock; the normalised time is printed for information only
    # (a large load factor must not hide a real slowdown).
    assert best < 0.6
