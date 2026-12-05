"""polybots_extra.opponent: seat, opponent tribe/score once met, inferred enemy techs, relation (CHANGELOG 117).

Plays real engine games with random moves (data seeds 30100+ only) and checks every decision of both seats."""

import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from pol_env.Tribes.py.polybots_extra import Ctx, iter_contexts  # noqa: E402
from pol_env.Tribes.py.polybots_extra import opponent as op  # noqa: E402
from tools import arena_bot as ab  # noqa: E402

try:
    pe.import_engine()
    HAVE_ENGINE = True
except Exception:  # pragma: no cover - no engine on this machine
    HAVE_ENGINE = False

pytestmark = pytest.mark.skipif(not HAVE_ENGINE, reason="polybots engine not installed")

SI = {n: i for i, n in enumerate(op.SCALARS)}
# The last two games put the four special tribes (Aquarion, Elyrion, Polaris, Cymanti: their own tech trees) in play.
GAMES = (((10, 4), (30100, 30101)), ((7, 13), (30102, 30103)), ((2, 8), (30104,)), ((12, 6), (30105,)),
         ((3, 5), (30122,)), ((16, 17), (30123,)))


def _own_techs(turn) -> set:
    return {int(x) for x in np.asarray(turn.tech).reshape(-1) if int(x) > 0}


def _contact_by_loop(ctx) -> bool:
    """Independent: any explored tile with an enemy unit or enemy owner, or the enemy listed in the players table."""
    p, me, size = ctx.p, ctx.me, ctx.size
    if any(int(r[0]) > 0 and int(r[0]) != me for r in np.asarray(ctx.turn.players)):
        return True
    for x in range(size):
        for y in range(size):
            if int(p["explored"][x, y]) != 1:
                continue
            if int(p["owner"][x, y]) not in (0, me) or (int(p["unit_kind"][x, y]) > 0
                                                       and int(p["unit_owner"][x, y]) not in (0, me)):
                return True
    return False


def _research_options(turn) -> set:
    cols = {n: i for i, n in enumerate(turn.names["move_fields"])}
    return {int(m[cols["option"]]) for k, m in zip(pe.move_kinds(turn), np.asarray(turn.moves).tolist())
            if k == "Research"}


def _bits_to_set(bits: int) -> set:
    return {t for t in range(64) if (bits >> t) & 1}


@pytest.fixture(scope="module")
def records():
    out = []
    theirs_ever = {}  # per game and seat: tiles ever seen owned by the enemy (the mirror of the module's rule)
    for tribes, seeds in GAMES:
        for seed, seat, ctx in iter_contexts(seeds=seeds, max_decisions=450, tribes=tribes, attack_bias=0.3):
            t0 = time.perf_counter()
            res = op.compute(ctx)
            dt = time.perf_counter() - t0
            nomem = op.compute(Ctx(turn=ctx.turn, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
            key = (tribes, seed, ctx.me)
            if key not in theirs_ever:
                theirs_ever[key] = (np.zeros((ctx.size, ctx.size), dtype=bool), np.zeros((ctx.size, ctx.size), bool))
            theirs, road_other = theirs_ever[key]
            theirs |= ctx.explored & (ctx.p["owner"] > 0) & (ctx.p["owner"] != ctx.me)
            road_other |= ctx.explored & (ctx.p["road"] > 0) & (ctx.p["owner"] != ctx.me)
            own_bits = op.close_bits(op.evidence_bits(ctx.p, ctx.explored, ctx.me, theirs, road_other),
                                     int(ctx.turn.players[0][1]))
            out.append(SimpleNamespace(
                seed=seed, seat=seat, tribes=tribes, me=ctx.me, turns_ended=ctx.turns_ended, res=res, nomem=nomem,
                dt=dt, contact=_contact_by_loop(ctx), players=np.asarray(ctx.turn.players).copy(),
                own_techs=_own_techs(ctx.turn), own_bits=own_bits, legal=list(ctx.tr.legal),
                own_tribe=int(ctx.turn.players[0][1]), research=_research_options(ctx.turn),
                enemy_kinds={int(k) for k in ctx.p["unit_kind"][ctx.enemy_units]}))
    return out


def test_shapes_finite_ranges(records):
    assert len(records) >= 300
    for r in records:
        for res in (r.res, r.nomem):
            assert res["planes"].shape[0] == len(op.PLANES) == 0
            assert res["scalars"].shape == (len(op.SCALARS),) and res["scalars"].dtype == np.float32
            assert res["legal"].shape == (len(r.legal), len(op.LEGAL))
            for v in (res["scalars"], res["legal"]):
                assert np.isfinite(v).all()
                assert v.size == 0 or (v.min() >= -1.0 and v.max() <= 2.0)
    assert len(set(op.SCALARS)) == len(op.SCALARS) and len(op.ENEMY_TECH_ORDER) == 24


def test_seat_and_own_tribe(records):
    for r in records:
        s = r.res["scalars"]
        assert s[SI["seat_first"]] == float(r.me == 1) and s[SI["seat_second"]] == float(r.me == 2)
        own = [n for n in op.TRIBE_NAMES if s[SI["own_tribe_" + n]] == 1.0]
        tribe = int(r.players[0][1])  # the viewer's row is first
        assert int(r.players[0][0]) == r.me
        assert own == [op.TRIBE_NAMES[tribe - 2]]
        assert tribe == r.tribes[r.me - 1]


def test_contact_and_enemy_tribe_hidden_until_met(records):
    by_game = {}
    for r in records:
        s, sn = r.res["scalars"], r.nomem["scalars"]
        key = (r.tribes, r.seed, r.me)
        ever = by_game.get(key, False) or r.contact
        by_game[key] = ever
        assert s[SI["met"]] == float(ever)
        assert sn[SI["met"]] == float(r.contact)  # no memory: from the current view
        enemy_onehot = [n for n in op.TRIBE_NAMES if s[SI["enemy_tribe_" + n]] == 1.0]
        listed = any(int(row[0]) > 0 and int(row[0]) != r.me for row in r.players)
        assert s[SI["opponent_listed"]] == float(listed)
        if not ever:
            assert enemy_onehot == [] and s[SI["enemy_tech_count"]] == 0.0
        if listed:
            assert enemy_onehot == [op.TRIBE_NAMES[r.tribes[2 - r.me] - 2]]
        assert sn[SI["contact_age"]] == 0.0
    assert any(by_game.values()) and not all(r.contact for r in records)


def test_scores_and_relation(records):
    seen_enemy_score = False
    for r in records:
        s = r.res["scalars"]
        own = int(r.players[0][3])
        want = min(2.0, math.log1p(own) / math.log1p(op.SCORE_SCALE))
        assert math.isclose(s[SI["own_score_log"]], want, rel_tol=1e-5)
        others = [row for row in r.players if int(row[0]) > 0 and int(row[0]) != r.me]
        if others:
            seen_enemy_score = True
            e = int(others[0][3])
            assert math.isclose(s[SI["enemy_score_log"]], math.log1p(e) / math.log1p(op.SCORE_SCALE), rel_tol=1e-5)
            assert np.sign(s[SI["score_lead"]]) == np.sign(own - e)
            assert np.sign(s[SI["score_diff_log"]]) == np.sign(own - e)
            assert s[SI["relation_peace"]] == float(int(others[0][2]) == ab.RELATION_PEACE)
        else:
            assert s[SI["enemy_score_log"]] == 0.0 and s[SI["score_lead"]] == 0.0
    assert seen_enemy_score


def test_own_tech_count(records):
    for r in records:
        s = r.res["scalars"]
        assert math.isclose(s[SI["own_tech_count"]], min(2.0, len(r.own_techs) / 24.0), rel_tol=1e-6)
        assert s[SI["own_tech_ramming"]] == float(44 in r.own_techs)


def test_inference_rules_hold_on_our_own_side(records):
    """The evidence rules applied to our own units and territory must name only techs we researched."""
    checked = bad = 0
    for r in records:
        inferred = _bits_to_set(r.own_bits) & (set(op._ENEMY_TECH_ARENA) | {44})
        if not inferred:
            continue
        checked += 1
        bad += bool(inferred - r.own_techs)
    assert checked >= 200
    assert bad / checked <= 0.01, (bad, checked)


def test_enemy_unit_kinds_imply_techs_and_stick(records):
    rider_cases = 0
    prev = {}
    for r in records:
        s = r.res["scalars"]
        bits = s[[SI["enemy_tech_" + n.lower()] for n in op.ENEMY_TECH_ORDER]]
        if 3 in r.enemy_kinds:  # a rider in view: riding is known
            rider_cases += 1
            assert s[SI["enemy_tech_riding"]] == 1.0
        if 4 in r.enemy_kinds:  # knight: chivalry and its ancestors
            assert s[SI["enemy_tech_chivalry"]] == s[SI["enemy_tech_free_spirit"]] == s[SI["enemy_tech_riding"]] == 1
        key = (r.tribes, r.seed, r.me)
        if key in prev:  # sticky within a game
            assert (bits >= prev[key]).all()
        prev[key] = bits
        assert math.isclose(s[SI["enemy_tech_count"]], (bits.sum() + s[SI["enemy_tech_ramming"]]) / 24.0, rel_tol=1e-6)
        # the starting tech of a listed enemy tribe is always known
        listed = [row for row in r.players if int(row[0]) > 0 and int(row[0]) != r.me]
        if listed:
            start = op.TRIBE_START_TECH[int(listed[0][1])]
            if start in op._ENEMY_TECH_ARENA:
                name = op.ENEMY_TECH_ORDER[op._ENEMY_TECH_ARENA.index(start)]
                assert s[SI["enemy_tech_" + name.lower()]] == 1.0
    assert rider_cases > 0


def test_close_bits_rules():
    assert _bits_to_set(op.close_bits(1 << op.T_CHIVALRY, 4)) == {op.T_CHIVALRY, op.T_FREE_SPIRIT, op.T_RIDING,
                                                                  op.T_HUNTING}
    # Ai-Mo starts with philosophy without its parents
    assert _bits_to_set(op.close_bits(1 << op.T_PHILOSOPHY, 2)) == {op.T_PHILOSOPHY}
    assert _bits_to_set(op.close_bits(1 << op.T_PHILOSOPHY, 4)) == {op.T_PHILOSOPHY, op.T_MEDITATION, op.T_CLIMBING,
                                                                    op.T_HUNTING}
    assert _bits_to_set(op.close_bits(1 << op.T_AQUATISM, 9)) == {op.T_AQUATISM, op.T_RAMMING, op.T_FISHING}
    # a deep starting tech cuts its own path to the root: Ai-Mo (philosophy) can hold meditation without climbing,
    # Hoodrick (archery) spiritualism without hunting, Vengir (smithery) mining without climbing
    assert _bits_to_set(op.close_bits(1 << op.T_MEDITATION, 2)) == {op.T_MEDITATION, op.T_PHILOSOPHY}
    assert _bits_to_set(op.close_bits(1 << op.T_SPIRITUALISM, 6)) == {op.T_SPIRITUALISM, op.T_ARCHERY}
    assert _bits_to_set(op.close_bits(1 << op.T_MINING, 12)) == {op.T_MINING, op.T_SMITHERY}
    # special tribes: Elyrion's forestry hangs off its starting tech 28 (no hunting in its tree)
    assert _bits_to_set(op.close_bits(1 << op.T_FORESTRY, 5)) == {op.T_FORESTRY, 28}
    # Aquarion: roads seen are its tech 48 (after riding); units on water (fishing evidence) say nothing; its
    # aquatism and navigation come after 39 / 46 (after 47), not ramming / sailing
    assert _bits_to_set(op.close_bits(1 << op.T_ROADS, 3)) == {48, op.T_RIDING, 45}
    assert _bits_to_set(op.close_bits(1 << op.T_FISHING, 3)) == {45}
    assert _bits_to_set(op.close_bits((1 << op.T_AQUATISM) | (1 << op.T_NAVIGATION), 3)) == {
        op.T_AQUATISM, op.T_NAVIGATION, 39, 46, 47, 45}
    # Polaris has no water branch; Cymanti has no chivalry (a converted knight must not name it)
    assert _bits_to_set(op.close_bits(1 << op.T_SAILING, 16)) == {30}
    assert op.T_CHIVALRY not in _bits_to_set(op.close_bits(1 << op.T_CHIVALRY, 17))
    # unknown tribe (met but not listed): the standard tree, no starting tech
    assert _bits_to_set(op.close_bits(1 << op.T_ROADS, -1)) == {op.T_ROADS, op.T_RIDING}


def test_tech_tree_matches_engine_research_moves(records):
    """Whenever the engine offers Research of a tech, the tree's ancestors of that tech (for the mover's tribe) are
    already researched, and the tech is not one the tribe's tree lacks."""
    checked = 0
    tribes = set()
    for r in records:
        lacks = set(op.TRIBE_LACKS.get(r.own_tribe, ()))
        for o in r.research:
            assert o not in lacks, (r.own_tribe, o)
            need = _bits_to_set(op.close_bits(1 << o, r.own_tribe)) - {o}
            assert need <= r.own_techs, (r.own_tribe, o, need, r.own_techs)
            checked += 1
            tribes.add(r.own_tribe)
    assert checked >= 1000 and {3, 5, 16, 17} <= tribes


def test_legal_research_enemy_has(records):
    hits = 0
    for r in records:
        s, lg = r.res["scalars"], r.res["legal"]
        for i, a in enumerate(r.legal):
            if a.get("type") != "RESEARCH_TECH":
                assert lg[i, 0] == 0.0
                continue
            want = s[SI["enemy_tech_" + a["tech_type"].lower()]] if a["tech_type"] in op.ENEMY_TECH_ORDER else 0.0
            assert lg[i, 0] == want
            hits += int(want == 1.0)
    assert hits > 0


def test_starting_tech_table_matches_engine():
    pairs = ((2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15), (16, 17))
    seen = {}
    for i, tribes in enumerate(pairs):
        first = set()
        for _, seat, ctx in iter_contexts(seeds=(30110 + i,), max_decisions=200, tribes=tribes):
            if seat not in first:  # each seat's first decision: nothing researched yet
                first.add(seat)
                seen[int(ctx.turn.players[0][1])] = _own_techs(ctx.turn)
            if len(first) == 2:
                break
    assert len(seen) >= 8
    for tribe, techs in seen.items():
        start = op.TRIBE_START_TECH[tribe]
        assert techs == ({start} if start else set()), (tribe, techs)


def test_fairness_unexplored_tiles_do_not_leak():
    names = None
    n = 0
    for _, _, ctx in iter_contexts(seeds=(30120,), max_decisions=120, tribes=(10, 4)):
        t = ctx.turn
        names = list(t.names["tile_planes"])
        tiles = np.array(t.tiles, copy=True)
        hidden = tiles[names.index("explored")] != 1
        if not hidden.any():
            continue
        enemy = 3 - ctx.me
        for plane, value in (("unit_kind", 11), ("unit_owner", enemy), ("owner", enemy), ("improvement", 22),
                             ("unit_passenger", 4), ("terrain", 4), ("road", 1)):
            tiles[names.index(plane)][hidden] = value
        forged = SimpleNamespace(**{k: getattr(t, k) for k in ("game", "seat", "size", "scalars", "players", "tech",
                                                               "moves", "previews", "names")}, tiles=tiles)
        a = op.compute(Ctx(turn=t, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        b = op.compute(Ctx(turn=forged, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        assert np.array_equal(a["scalars"], b["scalars"]) and np.array_equal(a["legal"], b["legal"])
        n += 1
    assert n > 50


def test_memory_kept_under_own_key_only():
    for _, _, ctx in iter_contexts(seeds=(30121,), max_decisions=60, tribes=(7, 13)):
        op.compute(ctx)
        op.compute(Ctx(turn=ctx.turn, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        assert set(ctx.memory) == {"opponent"}
        assert set(ctx.memory["opponent"]) == {"contact", "contact_turn", "tribe", "evidence", "ours",
                                                   "road_other"}


def test_timing(records):
    dts = np.array([r.dt for r in records])
    mean_ms = 1000.0 * dts.mean()
    print(f"\nopponent.compute: {mean_ms:.3f} ms/call mean, p95 {1000.0 * np.percentile(dts, 95):.3f} ms "
          f"over {len(dts)} contexts")
    assert len(dts) >= 300
    assert mean_ms < 0.4
