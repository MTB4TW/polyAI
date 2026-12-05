"""polybots_extra.threat: the threat map, own reach, defence class and per-action destination danger.

Plays real polybots-engine games with attack-biased random moves (polybots_extra.iter_contexts, data seeds 30100+)
and checks every output against an independent computation from the raw tile planes or the legal list.
"""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import arena_bot as ab  # noqa: E402

pe = pytest.importorskip("pol_env.Tribes.py.polybots_env")
try:
    pe.import_engine()
except Exception as exc:  # pragma: no cover - the engine wheel is not installed
    pytest.skip(f"polybots engine unavailable: {exc}", allow_module_level=True)

from pol_env.Tribes.py import polybots_extra as pbx  # noqa: E402
from pol_env.Tribes.py.polybots_extra import threat as th  # noqa: E402

SEEDS = (30100, 30101, 30102, 30103)
P = {n: i for i, n in enumerate(th.PLANES)}
S = {n: i for i, n in enumerate(th.SCALARS)}
L = {n: i for i, n in enumerate(th.LEGAL)}


def A(value, abs=1e-5):  # outputs are float32 rounded to 6 decimals
    return pytest.approx(value, abs=abs)


@pytest.fixture(scope="module")
def contexts():
    out = [ctx for _, _, ctx in pbx.iter_contexts(seeds=SEEDS, max_decisions=400)]
    assert len(out) >= 300
    return out


@pytest.fixture(scope="module")
def outputs(contexts):
    return [th.compute(ctx) for ctx in contexts]


# --- an independent, per-tile re-implementation of the movement model on [x][y] planes ----------------------

def _naive(ctx, enemy_side):
    """{(x, y): (stand set, cover set)} for every visible unit of one side, by plain Python BFS over tiles."""
    p, size, me = ctx.p, ctx.size, ctx.me
    ex = p["explored"] == 1
    kind = np.where(ex, p["unit_kind"], 0)
    owner = np.where(ex, p["unit_owner"], 0)
    terrain, imp, towner = p["terrain"], p["improvement"], np.where(ex, p["owner"], 0)
    techs = {int(t) for t in np.asarray(ctx.turn.tech).tolist() if t >= 0}
    fields = list(ctx.turn.names["player_fields"])
    others = [r for r in np.asarray(ctx.turn.players).tolist() if r[0] > 0 and r[0] != me]
    peace = bool(others) and all(r[fields.index("relation")] == ab.RELATION_PEACE for r in others)

    def unit(x, y):
        return kind[x, y] > 0

    def ours(x, y):
        return unit(x, y) and owner[x, y] == me

    def theirs(x, y):
        return unit(x, y) and owner[x, y] > 0 and owner[x, y] != me

    mate, opp = (theirs, ours) if enemy_side else (ours, theirs)

    def nbrs(x, y):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if (dx or dy) and 0 <= x + dx < size and 0 <= y + dy < size:
                    yield x + dx, y + dy

    def zoc(x, y):
        return not peace and (opp(x, y) or any(opp(a, b) for a, b in nbrs(x, y)))

    def water(x, y):
        return ex[x, y] and terrain[x, y] in (1, 2)

    def road(x, y):
        if not ex[x, y] or not (p["road"][x, y] == 1 or imp[x, y] == 1):
            return False
        return towner[x, y] != me if enemy_side else not (towner[x, y] > 0 and towner[x, y] != me)

    climb = True if enemy_side else 20 in techs
    result = {}
    for x0 in range(size):
        for y0 in range(size):
            if not mate(x0, y0):
                continue
            move, rng, dash, _, threat = th.unit_profile(kind[x0, y0])
            naval = water(x0, y0)

            def passable(x, y):
                if (not enemy_side and not ex[x, y]) or opp(x, y):
                    return False
                if naval:
                    return True
                if water(x, y) and imp[x, y] != 8:
                    return False
                return climb or not (ex[x, y] and terrain[x, y] == 4)

            def stops(x, y, along):
                if zoc(x, y):
                    return True
                if along:
                    return False
                if naval:
                    return ex[x, y] and not water(x, y)
                return ex[x, y] and (terrain[x, y] in (4, 5, 8) or imp[x, y] == 8)

            budget = 2 * move
            reached = {(x0, y0)}
            cont = {0: {(x0, y0)}}
            for h in range(1, budget + 1):
                from_normal = set(cont.get(h - 2, set()))
                if h == budget:
                    from_normal |= cont.get(h - 1, set())
                layer, go_on = set(), set()
                for (x, y) in from_normal:
                    for t in nbrs(x, y):
                        if t not in reached and passable(*t):
                            layer.add(t)
                            if not stops(*t, along=False):
                                go_on.add(t)
                if not naval:
                    for (x, y) in cont.get(h - 1, set()):
                        if not road(x, y):
                            continue
                        for t in nbrs(x, y):
                            if t not in reached and road(*t) and passable(*t):
                                layer.add(t)
                                if not stops(*t, along=True):
                                    go_on.add(t)
                reached |= layer
                cont[h] = go_on
            stand = {t for t in reached if t == (x0, y0) or not mate(*t)}
            cover = set()
            if threat:
                for (x, y) in (stand if dash else {(x0, y0)}):
                    for a in range(x - rng, x + rng + 1):
                        for b in range(y - rng, y + rng + 1):
                            if 0 <= a < size and 0 <= b < size:
                                cover.add((a, b))
            result[(x0, y0)] = (stand, cover)
    return result


def _count_plane(size, sets):
    out = np.zeros((size, size))
    for st in sets:
        for x, y in st:
            out[x, y] += 1
    return out


# --- shape, range and contract -------------------------------------------------------------------------------

def test_names_are_unique_snake_case():
    for names in (th.PLANES, th.SCALARS, th.LEGAL):
        assert len(set(names)) == len(names)
        assert all(n.replace("_", "").isalnum() and n == n.lower() for n in names)


def test_shapes_finite_and_ranges(contexts, outputs):
    signed = {L["move_threat_delta"], L["move_defence_delta"], L["move_delta_enemy_capital"],
              L["move_delta_own_capital"]}
    for ctx, out in zip(contexts, outputs):
        size, n = ctx.size, len(ctx.tr.legal)
        assert out["planes"].shape == (len(th.PLANES), size, size) and out["planes"].dtype == np.float32
        assert out["scalars"].shape == (len(th.SCALARS),) and out["scalars"].dtype == np.float32
        assert out["legal"].shape == (n, len(th.LEGAL)) and out["legal"].dtype == np.float32
        for v in out.values():
            assert np.isfinite(v).all()
        assert out["planes"].min() >= 0 and out["planes"].max() <= 2
        assert out["scalars"].min() >= 0 and out["scalars"].max() <= 2
        if n:
            lg = out["legal"]
            unsigned = [j for j in range(len(th.LEGAL)) if j not in signed]
            assert lg[:, unsigned].min() >= 0 and lg.max() <= 2 and lg.min() >= -1
            assert lg[:, sorted(signed)].max() <= 1


def test_memory_none_gives_the_same_output(contexts, outputs):
    for ctx, out in list(zip(contexts, outputs))[::7]:
        again = th.compute(pbx.Ctx(turn=ctx.turn, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        for k in ("planes", "scalars", "legal"):
            np.testing.assert_array_equal(again[k], out[k])


def test_some_contexts_have_enemies_and_attacks(contexts, outputs):
    seen = sum(1 for out in outputs if out["scalars"][S["enemy_visible"]] == 1)
    attacks = sum(1 for ctx in contexts for a in ctx.tr.legal if a["type"] == "ATTACK")
    assert seen >= 50 and attacks >= 10


# --- the movement model against the engine's own legal moves -------------------------------------------------

def test_own_reach_model_matches_legal_moves(contexts):
    """For own units that have not acted, the model's stand set should be the legal MOVE destinations (+ source)."""
    tp = fp = fn = 0
    for ctx in contexts:
        b = th.Board(ctx)
        stands, _ = b.reach(enemy_side=False)
        if not stands:
            continue
        model = b.g.unpack(stands).astype(bool)
        parsed = th._parse_legal(ctx.tr.legal, b.size)
        for u, t in enumerate(b.own.tiles):
            if b.own_moved[u] or b.own_attacked[u]:
                continue
            dst = [d for c, s_, d, _ in parsed if c == 1 and s_ == t]
            if not dst:
                continue
            legal = np.zeros(b.size * b.size, bool)
            legal[t] = True
            legal[dst] = True
            tp += int((model[u] & legal).sum())
            fp += int((model[u] & ~legal).sum())
            fn += int((~model[u] & legal).sum())
    print(f"own reach vs legal: precision {tp / (tp + fp):.4f} recall {tp / (tp + fn):.4f} ({tp} tiles)")
    assert tp > 5000
    assert tp / (tp + fp) > 0.99 and tp / (tp + fn) > 0.99


def test_reach_and_threat_planes_match_naive_bfs(contexts, outputs):
    checked = 0
    for ctx, out in list(zip(contexts, outputs))[::3]:
        size = ctx.size
        naive = _naive(ctx, enemy_side=True)
        if not naive:
            continue
        stands = [v[0] for v in naive.values()]
        covers = [v[1] for v in naive.values()]
        threat = _count_plane(size, covers)
        reach = _count_plane(size, stands)
        np.testing.assert_allclose(out["planes"][P["enemy_threat_count"]], np.minimum(threat / 4, 2), atol=1e-6)
        np.testing.assert_allclose(out["planes"][P["enemy_move_reach"]], np.minimum(reach / 4, 2), atol=1e-6)
        best = np.zeros((size, size))
        for (x0, y0), (_, cover) in naive.items():
            a = th.unit_profile(ctx.p["unit_kind"][x0, y0])[3]
            for x, y in cover:
                best[x, y] = max(best[x, y], a)
        np.testing.assert_allclose(out["planes"][P["enemy_threat_max_attack"]], np.minimum(best / 50, 1), atol=1e-6)
        own = _naive(ctx, enemy_side=False)
        nxt = _count_plane(size, [v[1] for v in own.values()])
        np.testing.assert_allclose(out["planes"][P["own_threat_next"]], np.minimum(nxt / 4, 2), atol=1e-6)
        checked += 1
    assert checked >= 20


def test_zoc_planes_and_orientation(contexts, outputs):
    for ctx, out in list(zip(contexts, outputs))[::5]:
        p, size, me = ctx.p, ctx.size, ctx.me
        for name, mask in (("enemy_zoc", ctx.enemy_units), ("own_zoc", ctx.own_units)):
            want = np.zeros((size, size))
            for x, y in zip(*np.nonzero(mask)):
                want[max(0, x - 1):x + 2, max(0, y - 1):y + 2] = 1
            np.testing.assert_array_equal(out["planes"][P[name]], want)


def test_own_attack_now(contexts, outputs):
    """Independent: units that can still attack, from src or (dash) any legal MOVE destination, plus range; and
    every legal ATTACK target lies inside it."""
    for ctx, out in list(zip(contexts, outputs))[::2]:
        p, size = ctx.p, ctx.size
        want = np.zeros((size, size))
        acting = {(a["src_x"], a["src_y"]) for a in ctx.tr.legal if a["type"] in ("MOVE", "ATTACK", "CONVERT")}
        hostile = any(a["type"] in ("ATTACK", "CONVERT", "BREAK_PEACE") for a in ctx.tr.legal)
        rel = [r[2] for r in np.asarray(ctx.turn.players).tolist() if r[0] > 0 and r[0] != ctx.me]
        blocked = not hostile and bool(rel) and all(v != 0 for v in rel)
        for x, y in zip(*np.nonzero(ctx.own_units)):
            move, rng, dash, _, threat = th.unit_profile(p["unit_kind"][x, y])
            moved, attacked = p["unit_moved"][x, y] == 1, p["unit_attacked"][x, y] == 1
            if blocked or not threat or attacked or (moved and not dash) or (x, y) not in acting:
                continue
            spots = {(x, y)}
            if dash:
                spots |= {(a["dst_x"], a["dst_y"]) for a in ctx.tr.legal
                          if a["type"] == "MOVE" and (a["src_x"], a["src_y"]) == (x, y)}
            cover = np.zeros((size, size), bool)
            for sx, sy in spots:
                cover[max(0, sx - rng):sx + rng + 1, max(0, sy - rng):sy + rng + 1] = True
            want += cover
        np.testing.assert_allclose(out["planes"][P["own_attack_now"]], np.minimum(want / 4, 2), atol=1e-6)
        for a in ctx.tr.legal:
            if a["type"] == "ATTACK":
                assert out["planes"][P["own_attack_now"]][a["target_x"], a["target_y"]] > 0


def test_own_attack_now_matches_legal_attacks(contexts, outputs):
    """Semantics, not just the model: an enemy unit within range of an own unit that the plane counts is one that
    unit has a legal ATTACK or CONVERT on (at war), and a unit with no legal MOVE / ATTACK / CONVERT (trained this
    turn) or a turn without any possible fight adds nothing."""
    ok = bad = idle = 0
    for ctx, out in zip(contexts, outputs):
        p = ctx.p
        legal = ctx.tr.legal
        hits = {((a["src_x"], a["src_y"]), (a["target_x"], a["target_y"])) for a in legal
                if a["type"] in ("ATTACK", "CONVERT")}
        acting = {(a["src_x"], a["src_y"]) for a in legal if a["type"] in ("MOVE", "ATTACK", "CONVERT")}
        rel = [r[2] for r in np.asarray(ctx.turn.players).tolist() if r[0] > 0 and r[0] != ctx.me]
        enemy = list(zip(*np.nonzero(ctx.enemy_units)))
        if rel and all(v != 0 for v in rel) and not any(a["type"] in ("ATTACK", "CONVERT", "BREAK_PEACE")
                                                         for a in legal):
            assert not out["planes"][P["own_attack_now"]].any()
            assert out["scalars"][S["enemy_units_attackable_now"]] == 0
            continue
        if rel != [0]:
            continue
        for x, y in zip(*np.nonzero(ctx.own_units)):
            move, rng, dash, _, threat = th.unit_profile(p["unit_kind"][x, y])
            if not threat or p["unit_attacked"][x, y] == 1 or (p["unit_moved"][x, y] == 1 and not dash):
                continue
            if (x, y) not in acting:
                idle += 1
                continue
            for e in enemy:
                if max(abs(e[0] - x), abs(e[1] - y)) <= rng:
                    if ((x, y), e) in hits:
                        ok += 1
                    else:
                        bad += 1
    print(f"own_attack_now vs legal attacks at war: {ok} hit, {bad} missing, {idle} idle units left out")
    assert ok >= 30 and bad <= 0.1 * ok


def test_defence_planes(contexts, outputs):
    for ctx, out in list(zip(contexts, outputs))[::11]:
        p, size = ctx.p, ctx.size
        techs = {int(t) for t in np.asarray(ctx.turn.tech).tolist() if t >= 0}
        ex = p["explored"] == 1
        for x in range(size):
            for y in range(size):
                city = ex[x, y] and ab.is_city(p, x, y)
                ter = int(p["terrain"][x, y]) if ex[x, y] else -1
                bonus_own = bonus_any = 1.0
                if ter in (5, 8):
                    bonus_any, bonus_own = 1.5, 1.5 if 18 in techs else 1.0
                if ter == 4:
                    bonus_any, bonus_own = 1.5, 1.5 if 20 in techs else 1.0
                if ter in (1, 2):
                    bonus_any, bonus_own = 1.5, 1.5 if 12 in techs else 1.0
                if city:  # the city bonus holds only for the city's own side
                    wall = 4.0 if p["city_wall"][x, y] == 1 else 1.5
                    if p["owner"][x, y] == ctx.me:
                        bonus_own = wall
                    else:
                        bonus_any = wall
                assert out["planes"][P["defence_own"]][x, y] == A((bonus_own - 1) / 3)
                assert out["planes"][P["defence_enemy_max"]][x, y] == A((bonus_any - 1) / 3)


FORTIFYING_KINDS = (2, 3, 4, 5, 9)  # warrior, rider, knight, defender, archer: the city bonus applies to them


def test_defence_planes_match_engine_defence_output():
    """The engine's per-tile defence output (a test oracle only: the module never reads it) at every visible unit:
    exact for our fortifying units, and an upper bound for enemy units (we assume the enemy has every tech). A unit
    standing in a city of the other side gets no city bonus (the engine says 1.0), so both planes are 0 there."""
    ef = pe.import_engine()
    batch = ef.Batch(games=1, size=11, workers=1, outputs=("previews", "defence"))
    rng = np.random.default_rng(1)
    own_checked = enemy_checked = rival_city = 0
    for seed in (30104, 30105, 30106, 30107):
        game = pe.EngineGame(batch, ef)
        game.reset(seed, [10, 4], 1, pe.MODE_MIGHT, 3000)
        for _ in range(400):
            if not game.playing():
                break
            turn = game.turn()
            seat = game.mover()
            engine_def = np.asarray(batch.defence())[0].reshape(-1)
            tr = ab.translate(turn, game.turns_ended[seat])
            ctx = pbx.Ctx(turn=turn, tr=tr, turns_ended=game.turns_ended[seat], memory=None)
            out = th.compute(ctx)
            p, size = ctx.p, ctx.size
            for mask, plane, exact in ((ctx.own_units, "defence_own", True), (ctx.enemy_units, "defence_enemy_max", False)):
                for x, y in zip(*np.nonzero(mask)):
                    if ab.is_city(p, x, y) and p["owner"][x, y] != p["unit_owner"][x, y]:
                        assert engine_def[y * size + x] == 10
                        assert out["planes"][P[plane]][x, y] == 0, (seed, plane, x, y)
                        rival_city += 1
                    if int(p["unit_kind"][x, y]) not in FORTIFYING_KINDS:
                        continue
                    want = (engine_def[y * size + x] / 10.0 - 1.0) / 3.0
                    got = out["planes"][P[plane]][x, y]
                    if exact:
                        assert got == A(want), (seed, x, y)
                        own_checked += 1
                    else:
                        assert got >= want - 1e-5, (seed, x, y)
                        enemy_checked += 1
            kinds = pe.move_kinds(turn)
            attacks = [i for i, k in enumerate(kinds) if k in ("Attack", "Capture")]
            if attacks and rng.random() < 0.5:
                index = int(rng.choice(attacks))
            elif rng.random() < 0.08:
                index = pe.end_turn_index(turn)
            else:
                index = pe.random_move(turn, rng)
            game.play(index)
    print(f"defence vs engine: {own_checked} own units exact, {enemy_checked} enemy units bounded, "
          f"{rival_city} units in a city of the other side")
    assert own_checked >= 500 and enemy_checked >= 100 and rival_city >= 3


# --- scalars ---------------------------------------------------------------------------------------------------

def test_scalars(contexts, outputs):
    for ctx, out in list(zip(contexts, outputs))[::3]:
        p, size, me = ctx.p, ctx.size, ctx.me
        sc, planes = out["scalars"], out["planes"]
        own = list(zip(*np.nonzero(ctx.own_units)))
        enemy = list(zip(*np.nonzero(ctx.enemy_units)))
        threatened = sum(planes[P["enemy_threat_count"]][x, y] > 0 for x, y in own)
        assert sc[S["own_units_threatened"]] == A(min(threatened / 8, 2))
        assert sc[S["own_units_threatened_frac"]] == A(threatened / len(own) if own else 0)
        assert sc[S["enemy_visible"]] == float(bool(enemy))
        ex = p["explored"] == 1
        cities = [(x, y) for x in range(size) for y in range(size)
                  if ex[x, y] and ab.is_city(p, x, y) and p["owner"][x, y] == me]
        capital = [(x, y) for x, y in cities if p["capital_of"][x, y] == me]
        for name, pts in (("nearest_enemy_to_own_unit", own), ("nearest_enemy_to_own_city", cities),
                          ("nearest_enemy_to_own_capital", capital)):
            d = min((max(abs(a - c), abs(b - e)) for a, b in pts for c, e in enemy), default=None)
            assert sc[S[name]] == A(1.0 if d is None else min(d / size, 1.0)), name
        reach = planes[P["enemy_move_reach"]]
        assert sc[S["own_cities_enemy_reachable"]] == A(min(sum(reach[c] > 0 for c in cities) / 4, 2))
        assert sc[S["own_capital_enemy_reachable"]] == float(any(reach[c] > 0 for c in capital))
        if enemy:
            nxt = planes[P["own_threat_next"]]
            assert sc[S["enemy_units_threatened_next"]] == A(
                sum(nxt[e] > 0 for e in enemy) / len(enemy))
            now = planes[P["own_attack_now"]]
            assert sc[S["enemy_units_attackable_now"]] == A(min(sum(now[e] > 0 for e in enemy) / 8, 2))
            assert sc[S["enemy_units_in_own_territory"]] == A(
                min(sum(p["owner"][e] == me for e in enemy) / 4, 2))
        tow = p["owner"]
        assert sc[S["own_units_in_enemy_territory"]] == A(
            min(sum(tow[o] > 0 and tow[o] != me for o in own) / 4, 2))


# --- legal features --------------------------------------------------------------------------------------------

def test_legal_features(contexts, outputs):
    moves_checked = attacks_checked = 0
    for ctx, out in zip(contexts, outputs):
        p, size, me = ctx.p, ctx.size, ctx.me
        planes, lg = out["planes"], out["legal"]
        enemy = list(zip(*np.nonzero(ctx.enemy_units)))
        own = set(zip(*np.nonzero(ctx.own_units)))
        ex = p["explored"] == 1
        caps = {"enemy": [(x, y) for x in range(size) for y in range(size) if ex[x, y] and ab.is_city(p, x, y)
                          and p["capital_of"][x, y] > 0 and p["capital_of"][x, y] != me],
                "own": [(x, y) for x in range(size) for y in range(size) if ex[x, y] and ab.is_city(p, x, y)
                        and p["capital_of"][x, y] == me]}

        def cheb(a, b):
            return max(abs(a[0] - b[0]), abs(a[1] - b[1]))

        for i, a in enumerate(ctx.tr.legal):
            row = lg[i]
            if "unit_id" not in a:
                assert not row.any(), a["type"]
                continue
            src = (a["src_x"], a["src_y"])
            assert row[L["src_threat_count"]] == A(planes[P["enemy_threat_count"]][src])
            if a["type"] == "MOVE":
                dst = (a["dst_x"], a["dst_y"])
                moves_checked += 1
                assert row[L["move_dst_threat_count"]] == A(planes[P["enemy_threat_count"]][dst])
                assert row[L["move_dst_threat_max_attack"]] == A(
                    planes[P["enemy_threat_max_attack"]][dst])
                adj = sum(cheb(e, dst) <= 1 for e in enemy)
                assert row[L["move_dst_adjacent_enemy"]] == A(min(adj / 4, 2))
                src_adj = any(cheb(e, src) <= 1 for e in enemy)
                assert row[L["move_enters_enemy_zoc"]] == float(adj > 0 and not src_adj)
                rng = th.unit_profile(p["unit_kind"][src])[1]
                targets = sum(cheb(e, dst) <= rng for e in enemy)
                assert row[L["move_dst_attack_targets"]] == A(min(targets / 4, 2))
                move, _, dash, _, threat = th.unit_profile(p["unit_kind"][src])
                rel = [r[2] for r in np.asarray(ctx.turn.players).tolist() if r[0] > 0 and r[0] != me]
                blocked = (bool(rel) and all(v != 0 for v in rel)
                           and not any(b["type"] in ("ATTACK", "CONVERT", "BREAK_PEACE") for b in ctx.tr.legal))
                fresh = dash and threat and p["unit_attacked"][src] != 1 and not blocked
                assert row[L["move_can_attack_after"]] == float(bool(fresh and targets))
                support = sum(1 for o in own if o != src and cheb(o, dst) <= 1)
                assert row[L["move_dst_own_support"]] == A(min(support / 4, 2))
                for key, name in (("enemy", "move_delta_enemy_capital"), ("own", "move_delta_own_capital")):
                    if caps[key]:
                        dd = min(cheb(dst, c) for c in caps[key]) - min(cheb(src, c) for c in caps[key])
                        assert row[L[name]] == A(max(-1, min(1, dd / 3))), name
                    else:
                        assert row[L[name]] == 0
                city_src = ab.is_city(p, *src) and p["owner"][src] == me
                assert row[L["move_vacates_city_enemy_near"]] == float(
                    city_src and planes[P["enemy_move_reach"]][src] > 0)
                assert row[L["move_dst_defence"]] == A(planes[P["defence_own"]][dst])
            else:
                assert not row[L["move_dst_threat_count"]:L["attack_target_tile_threat"]].any()
            if a["type"] == "ATTACK":
                attacks_checked += 1
                tgt = (a["target_x"], a["target_y"])
                self_cover = 1 if th.unit_profile(p["unit_kind"][tgt])[4] else 0
                count = planes[P["enemy_threat_count"]][tgt] * 4
                assert row[L["attack_target_tile_threat"]] == A(min(max(count - self_cover, 0) / 4, 2))
            else:
                assert row[L["attack_target_tile_threat"]] == 0
    assert moves_checked > 1000 and attacks_checked >= 10


# --- fairness: nothing about unexplored tiles reaches the output -----------------------------------------------

def test_unexplored_unit_data_does_not_leak(contexts, outputs):
    changed = 0
    for ctx, out in list(zip(contexts, outputs))[::9]:
        turn = ctx.turn
        names = list(turn.names["tile_planes"])
        tiles = np.array(turn.tiles, copy=True)
        hidden = np.flatnonzero(tiles[names.index("explored")] != 1)
        if len(hidden) == 0:
            continue
        enemy_seat = 2 if ctx.me == 1 else 1
        t = hidden[len(hidden) // 2]
        tiles[names.index("unit_kind"), t] = 4             # a knight
        tiles[names.index("unit_owner"), t] = enemy_seat
        tiles[names.index("unit_health"), t] = 10
        tiles[names.index("improvement"), hidden] = ab.IMPROVEMENT_CITY
        tiles[names.index("capital_of"), hidden] = enemy_seat
        tiles[names.index("owner"), hidden] = enemy_seat
        tiles[names.index("terrain"), hidden] = 4
        fields = {k: v for k, v in vars(turn).items() if k != "_planes"}
        fields["tiles"] = tiles
        poked = SimpleNamespace(**fields)
        again = th.compute(pbx.Ctx(turn=poked, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        for k in ("planes", "scalars", "legal"):
            np.testing.assert_array_equal(again[k], out[k])
        changed += 1
    assert changed >= 10


# --- speed -----------------------------------------------------------------------------------------------------

def test_timing(contexts):
    sample = contexts[:600]
    for ctx in sample[:50]:
        th.compute(ctx)
    t0 = time.perf_counter()
    for ctx in sample:
        th.compute(ctx)
    ms = 1000 * (time.perf_counter() - t0) / len(sample)
    print(f"threat.compute: {ms:.3f} ms/call over {len(sample)} contexts (target < 0.4)")
    assert len(sample) >= 300
    assert ms < 1.5  # loose: shared CI machines are noisy; the target is 0.4 ms
