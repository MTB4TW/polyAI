"""polybots_extra.units on real polybots-engine games (random attack-biased play, data seeds 30100-30199 only)."""

import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from pol_env.Tribes.py.polybots_extra import Ctx, iter_contexts  # noqa: E402
from pol_env.Tribes.py.polybots_extra import units as U  # noqa: E402
from tools import arena_bot as ab  # noqa: E402

SEEDS = (30100, 30101, 30102, 30103, 30104, 30105)


def _raw(turn, name):
    """A tile plane straight from turn.tiles, as a {(x, y): value} reader (independent of arena_bot.Planes)."""
    i = list(turn.names["tile_planes"]).index(name)
    row = np.asarray(turn.tiles)[i]
    size = int(turn.size)
    return lambda x, y: int(row[y * size + x])


def _reference(ctx):
    """Independent per-tile and per-action expectations from the raw planes, the raw moves and the legal list."""
    turn, size, me = ctx.turn, ctx.size, ctx.me
    expl, kind, owner = _raw(turn, "explored"), _raw(turn, "unit_kind"), _raw(turn, "unit_owner")
    health, kills, vet = _raw(turn, "unit_health"), _raw(turn, "unit_kills"), _raw(turn, "unit_veteran")
    p = ab.planes(turn)
    units = {}
    for x in range(size):
        for y in range(size):
            if expl(x, y) == 1 and kind(x, y) > 0 and owner(x, y) > 0:
                mh = ab.max_health(turn, p, x, y)
                units[(x, y)] = dict(own=owner(x, y) == me, kind=kind(x, y), hp=health(x, y),
                                     frac=min(1.0, health(x, y) / mh), kills=kills(x, y), max=mh,
                                     vet=vet(x, y) == 1)
    kinds = pe.move_kinds(turn)
    cols = list(turn.names["move_fields"])
    move_src = {p.xy(int(m[cols.index("source")])) for m, k in zip(np.asarray(turn.moves), kinds) if k == "Move"}
    attackers = defaultdict(set)
    killable = set()
    for a in ctx.tr.legal:
        if a["type"] in ("ATTACK", "CONVERT"):
            attackers[(a["target_x"], a["target_y"])].add((a["src_x"], a["src_y"]))
            if a.get("attack_kills"):
                killable.add((a["target_x"], a["target_y"]))
    hidden = [(x, y) for x in range(size) for y in range(size) if expl(x, y) != 1]
    return dict(units=units, move_src=move_src, attackers=attackers, killable=killable, hidden=hidden)


def _with_planted_enemy(turn, x, y, enemy):
    """A copy of `turn` with an enemy giant (3 kills, 40 HP) planted on the unexplored tile (x, y)."""
    tiles = np.array(turn.tiles, copy=True)
    names = list(turn.names["tile_planes"])
    t = y * int(turn.size) + x
    for name, v in (("unit_kind", 12), ("unit_owner", enemy), ("unit_health", 40), ("unit_kills", 3),
                    ("unit_veteran", 0)):
        tiles[names.index(name), t] = v
    return SimpleNamespace(**{**{k: v for k, v in vars(turn).items() if k != "_planes"}, "tiles": tiles})


@pytest.fixture(scope="module")
def samples():
    out = []
    for seed, seat, ctx in iter_contexts(seeds=SEEDS, max_decisions=400):
        t0 = time.perf_counter()
        res = U.compute(ctx)
        dt = time.perf_counter() - t0
        none = U.compute(Ctx(turn=ctx.turn, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        ref = _reference(ctx)
        fog = None
        if ref["hidden"] and len(out) % 7 == 0:
            hx, hy = ref["hidden"][len(ref["hidden"]) // 2]
            planted = _with_planted_enemy(ctx.turn, hx, hy, 3 - ctx.me)
            fog = (hx, hy, U.compute(Ctx(turn=planted, tr=ctx.tr, turns_ended=ctx.turns_ended, memory={})))
        out.append(dict(seed=seed, seat=seat, me=ctx.me, size=ctx.size, legal=[dict(a) for a in ctx.tr.legal],
                        res=res, none=none, ref=ref, dt=dt, fog=fog))
    assert len(out) >= 300
    return out


def test_names_are_unique_snake_case():
    for names in (U.PLANES, U.SCALARS, U.LEGAL):
        assert len(set(names)) == len(names)
        assert all(n.replace("_", "").isalnum() and n == n.lower() for n in names)


def test_shapes_finite_and_ranges(samples):
    for s in samples:
        r, size, n = s["res"], s["size"], len(s["legal"])
        assert r["planes"].shape == (len(U.PLANES), size, size) and r["planes"].dtype == np.float32
        assert r["scalars"].shape == (len(U.SCALARS),) and r["scalars"].dtype == np.float32
        assert r["legal"].shape == (n, len(U.LEGAL)) and r["legal"].dtype == np.float32
        for v in r.values():
            assert np.isfinite(v).all()
            assert v.size == 0 or (v.min() >= -1.0 and v.max() <= 2.0)
        assert r["planes"].min() >= 0.0 and (n == 0 or r["legal"].min() >= 0.0)
        hb = r["scalars"][U.SCALARS.index("hp_balance")]
        assert -1.0 < hb < 1.0


def test_unit_planes_match_raw_tiles(samples):
    P = {n: i for i, n in enumerate(U.PLANES)}
    for s in samples:
        pl, units = s["res"]["planes"], s["ref"]["units"]
        own = {k for k, u in units.items() if u["own"]}
        enemy = set(units) - own
        assert {tuple(map(int, xy)) for xy in zip(*np.nonzero(pl[P["own_unit"]]))} == own
        assert {tuple(map(int, xy)) for xy in zip(*np.nonzero(pl[P["enemy_unit"]]))} == enemy
        for (x, y), u in units.items():
            side = "own" if u["own"] else "enemy"
            other = "enemy" if u["own"] else "own"
            assert pl[P[f"{side}_hp_frac"], x, y] == pytest.approx(u["frac"], abs=1e-6)
            assert pl[P[f"{other}_hp_frac"], x, y] == 0
            assert pl[P[f"{side}_kills"], x, y] == pytest.approx(min(u["kills"], 3) / 3, abs=1e-6)
            assert pl[P[f"{other}_kills"], x, y] == 0
            ready = u["kills"] >= 3 and not u["vet"] and u["kind"] not in U._NO_PROMOTE
            assert pl[P[f"{side}_promote_ready"], x, y] == float(ready)
            a, d, _ = ab.UNIT_STATS[u["kind"]]
            assert pl[P[f"{side}_attack_stat"], x, y] == pytest.approx(a / 50, abs=1e-6)
            assert pl[P[f"{side}_defence_stat"], x, y] == pytest.approx(d / 50, abs=1e-6)
            assert pl[P[f"{other}_attack_stat"], x, y] == 0
        # nothing on tiles without a visible unit
        empty = np.ones((s["size"], s["size"]), bool)
        for (x, y) in units:
            empty[x, y] = False
        assert not pl[:, empty].any()


def test_scalars_match_raw_counts(samples):
    S = {n: i for i, n in enumerate(U.SCALARS)}
    for s in samples:
        sc, units = s["res"]["scalars"], s["ref"]["units"]
        for side, flag in (("own", True), ("enemy", False)):
            us = [u for u in units.values() if u["own"] == flag]
            count_key = "own_units" if flag else "enemy_units_visible"
            hp_key = "own_total_hp" if flag else "enemy_total_hp_visible"
            assert sc[S[count_key]] == pytest.approx(min(len(us) / 10, 2), abs=1e-6)
            assert sc[S[hp_key]] == pytest.approx(min(sum(u["hp"] for u in us) / 100, 2), abs=1e-5)
            assert sc[S[f"{side}_damaged"]] == pytest.approx(sum(u["hp"] < u["max"] for u in us) / 10, abs=1e-6)
            kinds = Counter(u["kind"] for u in us)
            named = {k for _, k in U.KIND_CLASSES}
            for name, k in U.KIND_CLASSES:
                assert sc[S[f"{side}_kind_{name}"]] == pytest.approx(min(kinds[k] / 5, 2), abs=1e-6)
            other = sum(v for k, v in kinds.items() if k not in named)
            assert sc[S[f"{side}_kind_other"]] == pytest.approx(min(other / 5, 2), abs=1e-6)


def test_actionability_matches_raw_moves_and_legal_list(samples):
    P = {n: i for i, n in enumerate(U.PLANES)}
    S = {n: i for i, n in enumerate(U.SCALARS)}
    for s in samples:
        pl, legal = s["res"]["planes"], s["legal"]
        moves = {tuple(map(int, xy)) for xy in zip(*np.nonzero(pl[P["own_legal_move"]]))}
        assert moves == s["ref"]["move_src"]  # from the engine's raw move list, not the translation
        att = {(a["src_x"], a["src_y"]) for a in legal if a["type"] in ("ATTACK", "CONVERT")}
        assert {tuple(map(int, xy)) for xy in zip(*np.nonzero(pl[P["own_legal_attack"]]))} == att
        cap = {(a["src_x"], a["src_y"]) for a in legal if a["type"] == "CAPTURE"}
        assert {tuple(map(int, xy)) for xy in zip(*np.nonzero(pl[P["own_legal_capture"]]))} == cap
        acting = {(a["src_x"], a["src_y"]) for a in legal if "unit_id" in a and a["type"] != "DISBAND"}
        assert {tuple(map(int, xy)) for xy in zip(*np.nonzero(pl[P["own_legal_any"]]))} == acting
        assert s["res"]["scalars"][S["own_actionable"]] == pytest.approx(min(len(acting) / 10, 2), abs=1e-6)
        n_moves = Counter((a["src_x"], a["src_y"]) for a in legal if a["type"] == "MOVE")
        for (x, y), c in n_moves.items():
            assert pl[P["own_move_options"], x, y] == pytest.approx(min(c / 10, 2), abs=1e-6)


def test_legal_source_and_target_context(samples):
    L = {n: i for i, n in enumerate(U.LEGAL)}
    seen_attack = 0
    for s in samples:
        lg, units, ref = s["res"]["legal"], s["ref"]["units"], s["ref"]
        acting = {(a["src_x"], a["src_y"]) for a in s["legal"] if "unit_id" in a and a["type"] != "DISBAND"}
        n_by_src = Counter((a["src_x"], a["src_y"]) for a in s["legal"] if "unit_id" in a)
        for i, a in enumerate(s["legal"]):
            if "unit_id" not in a:
                assert not lg[i].any(), a["type"]
                continue
            u = units[(a["src_x"], a["src_y"])]
            assert u["own"]
            assert lg[i, L["src_hp_frac"]] == pytest.approx(u["frac"], abs=1e-6)
            assert lg[i, L["src_hp_abs"]] == pytest.approx(u["hp"] / 40, abs=1e-6)
            assert lg[i, L["src_n_actions"]] == pytest.approx(min(n_by_src[(a["src_x"], a["src_y"])] / 20, 2), abs=1e-6)
            assert lg[i, L["src_kills"]] == pytest.approx(min(u["kills"], 3) / 3, abs=1e-6)
            assert lg[i, L["src_veteran"]] == float(u["vet"])
            assert lg[i, L["src_attack_stat"]] == pytest.approx(ab.UNIT_STATS[u["kind"]][0] / 50, abs=1e-6)
            assert lg[i, L["src_only_actionable"]] == float(len(acting) == 1 and (a["src_x"], a["src_y"]) in acting)
            if a["type"] in ("ATTACK", "CONVERT"):
                seen_attack += 1
                tgt = (a["target_x"], a["target_y"])
                t = units[tgt]
                assert not t["own"]
                assert lg[i, L["tgt_hp_frac"]] == pytest.approx(t["frac"], abs=1e-6)
                assert lg[i, L["tgt_hp_abs"]] == pytest.approx(t["hp"] / 40, abs=1e-6)
                assert lg[i, L["tgt_kills"]] == pytest.approx(min(t["kills"], 3) / 3, abs=1e-6)
                assert lg[i, L["tgt_defence_stat"]] == pytest.approx(ab.UNIT_STATS[t["kind"]][1] / 50, abs=1e-6)
                assert lg[i, L["tgt_n_attackers"]] == pytest.approx(min(len(ref["attackers"][tgt]) / 3, 2), abs=1e-6)
                assert lg[i, L["tgt_killable"]] == float(tgt in ref["killable"])
            else:
                assert not lg[i, L["tgt_hp_frac"]:].any()
    assert seen_attack > 20


def test_memory_none_gives_the_same_output(samples):
    for s in samples:
        for k in ("planes", "scalars", "legal"):
            np.testing.assert_array_equal(s["res"][k], s["none"][k])


def test_unexplored_units_never_leak(samples):
    P = {n: i for i, n in enumerate(U.PLANES)}
    checked = 0
    for s in samples:
        if s["fog"] is None:
            continue
        x, y, planted = s["fog"]
        np.testing.assert_array_equal(planted["planes"], s["res"]["planes"])
        np.testing.assert_array_equal(planted["scalars"], s["res"]["scalars"])
        np.testing.assert_array_equal(planted["legal"], s["res"]["legal"])
        assert planted["planes"][P["enemy_unit"], x, y] == 0
        checked += 1
    assert checked >= 20


def test_empty_legal_list_is_zero_and_does_not_fail(samples):
    seed, seat, ctx = next(iter_contexts(seeds=(30199,), max_decisions=5))
    tr = SimpleNamespace(obs=ctx.tr.obs, legal=[])
    out = U.compute(Ctx(turn=ctx.turn, tr=tr, turns_ended=ctx.turns_ended, memory=None))
    assert out["legal"].shape == (0, len(U.LEGAL))
    P = {n: i for i, n in enumerate(U.PLANES)}
    assert not out["planes"][P["own_legal_any"]:P["own_attack_options"] + 1].any()
    assert out["planes"][P["own_unit"]].sum() > 0


def _with_tiles(turn, edits):
    """A copy of `turn` with tile planes set: edits {(plane name, x, y): value}."""
    tiles = np.array(turn.tiles, copy=True)
    names = list(turn.names["tile_planes"])
    size = int(turn.size)
    for (name, x, y), v in edits.items():
        tiles[names.index(name), y * size + x] = v
    return SimpleNamespace(**{**{k: v for k, v in vars(turn).items() if k != "_planes"}, "tiles": tiles})


def _first_with_own_unit(seed):
    for _, _, ctx in iter_contexts(seeds=(seed,), max_decisions=40):
        own = ctx.own_units
        if own.any():
            x, y = map(int, np.argwhere(own)[0])
            return ctx, x, y
    raise AssertionError("no own unit")


def test_hidden_enemy_fields_are_never_read(samples):
    """The engine gives -1 for an enemy's moved / attacked / effects / passenger / home; whatever they hold, the
    output must not change (a group reading them would see the other seat's state)."""
    checked = 0
    for seed, seat, ctx in iter_contexts(seeds=(30106, 30107), max_decisions=300):
        enemy = np.argwhere(ctx.enemy_units)
        if not len(enemy) or len(enemy) % 3:
            continue
        base = U.compute(ctx)
        edits = {(f, int(x), int(y)): v for x, y in enemy
                 for f, v in (("unit_moved", 1), ("unit_attacked", 1), ("unit_effects", 7), ("unit_passenger", 2),
                              ("unit_home", 0))}
        out = U.compute(Ctx(turn=_with_tiles(ctx.turn, edits), tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        for k in ("planes", "scalars", "legal"):
            np.testing.assert_array_equal(out[k], base[k])
        checked += 1
    assert checked >= 10


def test_own_carrier_uses_passenger_max_health():
    """polybots-engine combat.rs max_health: a boat's max health is its passenger's (a warrior: 10, 15 veteran)."""
    P = {n: i for i, n in enumerate(U.PLANES)}
    ctx, x, y = _first_with_own_unit(30108)
    for health, want in ((8, 0.8), (10, 1.0), (12, 12 / 15)):
        turn = _with_tiles(ctx.turn, {("unit_kind", x, y): 40, ("unit_passenger", x, y): 2,
                                      ("unit_health", x, y): health, ("unit_veteran", x, y): 0})
        out = U.compute(Ctx(turn=turn, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        assert out["planes"][P["own_hp_frac"], x, y] == pytest.approx(want, abs=1e-6)
        assert out["planes"][P["own_unit"], x, y] == 1
    # the same boat as an enemy: the passenger is hidden, the boat's own rule-data max (15) is used
    enemy = 3 - ctx.me
    turn = _with_tiles(ctx.turn, {("unit_kind", x, y): 40, ("unit_owner", x, y): enemy, ("unit_passenger", x, y): -1,
                                  ("unit_health", x, y): 9, ("unit_veteran", x, y): 0})
    out = U.compute(Ctx(turn=turn, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
    assert out["planes"][P["enemy_hp_frac"], x, y] == pytest.approx(9 / 15, abs=1e-6)


def test_static_units_are_never_promote_ready():
    P = {n: i for i, n in enumerate(U.PLANES)}
    ctx, x, y = _first_with_own_unit(30109)
    for kind, ready in ((2, 1.0), (12, 0.0), (37, 0.0)):  # warrior, giant (static), dagger (static)
        turn = _with_tiles(ctx.turn, {("unit_kind", x, y): kind, ("unit_kills", x, y): 3, ("unit_veteran", x, y): 0})
        out = U.compute(Ctx(turn=turn, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        assert out["planes"][P["own_promote_ready"], x, y] == ready, kind
        assert out["planes"][P["own_kills"], x, y] == 1.0
    turn = _with_tiles(ctx.turn, {("unit_kind", x, y): 2, ("unit_kills", x, y): 3, ("unit_veteran", x, y): 1})
    out = U.compute(Ctx(turn=turn, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
    assert out["planes"][P["own_promote_ready"], x, y] == 0  # already a veteran


def test_timing(samples):
    dts = np.array([s["dt"] for s in samples]) * 1000.0
    mean = float(dts.mean())
    print(f"\nunits.compute: {mean:.3f} ms mean, {np.median(dts):.3f} ms median, {dts.max():.3f} ms max "
          f"over {len(dts)} decisions")
    assert mean < 1.0  # target < 0.4 ms; loose bound so a busy machine does not fail the test
