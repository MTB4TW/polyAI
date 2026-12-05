"""polybots_extra group "memory": shapes, ranges, semantics against independent computations, fairness, speed.

Real engine games with random (attack-biased) moves, data seeds 30100-30199 only.

    .venv/bin/python -m pytest -q tools/tests/test_polybots_extra_memory.py
"""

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

try:
    pe.import_engine()
except Exception as exc:  # pragma: no cover - the engine is an optional install
    pytest.skip(f"polybots engine not available: {exc}", allow_module_level=True)

from pol_env.Tribes.py.polybots_extra import Ctx, iter_contexts, memory as M  # noqa: E402
from tools import arena_bot as ab  # noqa: E402

SEEDS = (30100, 30101, 30102, 30103)
P = {n: i for i, n in enumerate(M.PLANES)}
S = {n: i for i, n in enumerate(M.SCALARS)}
L = {n: i for i, n in enumerate(M.LEGAL)}
RAW = ("explored", "unit_kind", "unit_owner", "unit_health", "unit_veteran", "unit_kills", "improvement", "owner",
       "road", "ruling_city")


def _raw(ctx):
    out = {n: np.array(ctx.p[n]) for n in RAW}
    out["is_city"] = np.array([[ctx.p["explored"][x, y] == 1 and ab.is_city(ctx.p, x, y) for y in range(ctx.size)]
                               for x in range(ctx.size)])
    return out


class _Reference:
    """An independent, tile-by-tile reimplementation of a few memory features for one seat of one game."""

    def __init__(self, size):
        self.size = size
        self.turn = None
        self.prev = None
        self.base_cmp = None  # (moved_to, vacated, own_lost, own_damage) computed at the start of this turn
        self.seen = {}        # (x, y) -> our turn an enemy unit was last there
        self.decisions = 0

    def step(self, raw, me, t):
        size = self.size

        def enemy(r, x, y):
            return r["explored"][x, y] == 1 and r["unit_kind"][x, y] > 0 and r["unit_owner"][x, y] not in (0, me, -1)

        def own(r, x, y):
            return r["explored"][x, y] == 1 and r["unit_kind"][x, y] > 0 and r["unit_owner"][x, y] == me

        new_turn = self.turn is None or t != self.turn
        if self.prev is not None and not new_turn:
            left, arrived = [], []
            for x in range(size):
                for y in range(size):
                    if enemy(self.prev, x, y) and not enemy(raw, x, y):
                        self.seen.pop((x, y), None)  # killed on our turn
                    if own(self.prev, x, y) and not own(raw, x, y):
                        left.append((x, y))
                    if own(raw, x, y) and not own(self.prev, x, y):
                        arrived.append((x, y))
            dmg = self.base_cmp[3]
            if len(left) == 1 and len(arrived) == 1 and dmg[left[0]] > 0:  # a damaged unit moved: its damage too
                dmg[arrived[0]], dmg[left[0]] = dmg[left[0]], 0.0
        if new_turn:
            self.decisions = 0
            moved = np.zeros((size, size), bool)
            vacated = np.zeros((size, size), bool)
            lost = np.zeros((size, size), bool)
            dmg = np.zeros((size, size), np.float32)
            built = np.zeros((size, size), bool)
            city_lost = np.zeros((size, size), bool)
            if self.prev is not None:
                b = self.prev
                for x in range(size):
                    for y in range(size):
                        same = b["unit_kind"][x, y] == raw["unit_kind"][x, y] and \
                            b["unit_owner"][x, y] == raw["unit_owner"][x, y]
                        if enemy(raw, x, y) and b["explored"][x, y] == 1 and not (enemy(b, x, y) and same):
                            moved[x, y] = True
                        if enemy(b, x, y) and not enemy(raw, x, y):
                            vacated[x, y] = True
                        if own(b, x, y) and not own(raw, x, y):
                            lost[x, y] = True
                        if b["explored"][x, y] == 1 and raw["owner"][x, y] != me:
                            new_imp = raw["improvement"][x, y] not in (b["improvement"][x, y], 0, 1)
                            new_road = raw["road"][x, y] > 0 and b["road"][x, y] <= 0
                            built[x, y] = new_imp or new_road
                        if b["is_city"][x, y] and b["owner"][x, y] == me and raw["owner"][x, y] != me:
                            city_lost[x, y] = True
                        if own(b, x, y) and own(raw, x, y) and same:
                            k = int(raw["unit_kind"][x, y])
                            mx = max(1.0, ab.UNIT_STATS.get(k, (0, 0, 10))[2] / 10.0)
                            if raw["unit_veteran"][x, y] > 0:
                                mx += ab.VETERAN_EXTRA_HEALTH
                            dmg[x, y] = min(1.0, max(0.0, (b["unit_health"][x, y] - raw["unit_health"][x, y]) / mx))
            self.base_cmp = (moved, vacated, lost, dmg)
            self.base_extra = (built, city_lost)
        self.decisions += 1
        for x in range(size):
            for y in range(size):
                if enemy(raw, x, y):
                    self.seen[(x, y)] = t
        last_seen = np.zeros((size, size), np.float32)
        for (x, y), ts in self.seen.items():
            age = t - ts
            if 1 <= age <= M.SEEN_MAX_AGE and not enemy(raw, x, y):
                last_seen[x, y] = 0.5 ** (age - 1)
        moved, vacated, lost, dmg = self.base_cmp
        e_now = np.array([[enemy(raw, x, y) for y in range(size)] for x in range(size)])
        o_now = np.array([[own(raw, x, y) for y in range(size)] for x in range(size)])
        self.turn, self.prev = t, raw
        built, city_lost = self.base_extra
        city_lost = city_lost & (raw["owner"] != me)
        return {"enemy_built": built, "own_city_lost": city_lost, "last_seen_enemy": last_seen, "enemy_moved_to": moved & e_now, "enemy_vacated": vacated & ~e_now,
                "own_unit_lost": lost, "own_damage_taken": np.where(o_now, dmg, 0.0), "decisions": self.decisions}


@pytest.fixture(scope="module")
def records():
    out, refs = [], {}
    for seed, seat, ctx in iter_contexts(seeds=SEEDS, max_decisions=450):
        res = M.compute(ctx)
        none = M.compute(Ctx(turn=ctx.turn, tr=ctx.tr, turns_ended=ctx.turns_ended, memory=None))
        again = M.compute(ctx)  # the same decision computed twice must give the same answer
        ref = refs.setdefault((seed, seat), _Reference(ctx.size))
        expect = ref.step(_raw(ctx), ctx.me, ctx.turns_ended)
        out.append(SimpleNamespace(seed=seed, seat=seat, me=ctx.me, size=ctx.size, legal=list(ctx.tr.legal),
                                   explored=np.array(ctx.explored), res=res, none=none, again=again, expect=expect,
                                   enemy=np.array(ctx.enemy_units), own=np.array(ctx.own_units)))
    return out


def test_shapes_finite_ranges(records):
    assert len(records) >= 300
    for r in records:
        n = len(r.legal)
        assert r.res["planes"].shape == (len(M.PLANES), r.size, r.size) and r.res["planes"].dtype == np.float32
        assert r.res["scalars"].shape == (len(M.SCALARS),) and r.res["scalars"].dtype == np.float32
        assert r.res["legal"].shape == (n, len(M.LEGAL)) and r.res["legal"].dtype == np.float32
        for k in ("planes", "scalars", "legal"):
            v = r.res[k]
            assert np.isfinite(v).all()
            assert v.size == 0 or (v.min() >= -1.0 and v.max() <= 2.0), k
        assert r.res["planes"].min() >= 0.0 and r.res["planes"].max() <= 1.0
        assert n == 0 or (r.res["legal"].min() >= 0.0 and r.res["legal"].max() <= 1.0)


def test_no_memory_path_is_zero(records):
    for r in records:
        for k in ("planes", "scalars", "legal"):
            assert not r.none[k].any()
        assert r.res["scalars"][S["has_memory"]] == 1.0


def test_idempotent_within_a_decision(records):
    for r in records:
        for k in ("planes", "scalars", "legal"):
            np.testing.assert_array_equal(r.res[k], r.again[k])


def test_turn_diff_planes_match_reference(records):
    for r in records:
        for name in ("enemy_moved_to", "enemy_vacated", "own_unit_lost", "enemy_built", "own_city_lost"):
            np.testing.assert_array_equal(r.res["planes"][P[name]] > 0, r.expect[name], err_msg=name)
        np.testing.assert_allclose(r.res["planes"][P["own_damage_taken"]], r.expect["own_damage_taken"], atol=1e-6)
        assert r.res["scalars"][S["enemy_moved_count"]] == pytest.approx(r.expect["enemy_moved_to"].sum() / 10.0)
        assert r.res["scalars"][S["own_lost_since"]] == pytest.approx(r.expect["own_unit_lost"].sum() / 5.0)
        assert r.res["scalars"][S["decisions_this_turn"]] == pytest.approx(min(2.0, r.expect["decisions"] / 20.0))
    # the random games do produce these events
    assert sum(r.expect["enemy_moved_to"].any() for r in records) > 20
    assert sum(r.expect["own_unit_lost"].any() for r in records) > 0
    assert sum(r.expect["enemy_built"].any() for r in records) > 0


def test_last_seen_matches_reference(records):
    hits = 0
    for r in records:
        np.testing.assert_allclose(r.res["planes"][P["last_seen_enemy"]], r.expect["last_seen_enemy"], atol=1e-6)
        hits += int(r.expect["last_seen_enemy"].any())
        # never drawn where an enemy unit stands now
        assert not (r.res["planes"][P["last_seen_enemy"]] > 0)[r.enemy].any()
    assert hits > 20


def test_fog_only_features_respect_exploration(records):
    seen = 0
    for r in records:
        ghost = r.res["planes"][P["enemy_ghost"]]
        assert not (ghost > 0)[r.explored].any()  # ghosts only in the clouds
        seen += int(ghost.any())
        for name in M.PLANES:
            if name != "enemy_ghost":
                assert not (r.res["planes"][P[name]] != 0)[~r.explored].any(), name
    assert seen > 0


def test_legal_features_read_the_planes(records):
    n_dst = n_src = 0
    for r in records:
        pl, lg = r.res["planes"], r.res["legal"]
        for i, a in enumerate(r.legal):
            t = a["type"]
            dst = (a["dst_x"], a["dst_y"]) if t == "MOVE" else \
                (a["target_x"], a["target_y"]) if t in ("ATTACK", "CONVERT", "CAPTURE") else None
            if dst is None:
                assert lg[i, L["dst_last_seen_enemy"]] == 0 and lg[i, L["dst_near_ghost"]] == 0
            else:
                assert lg[i, L["dst_last_seen_enemy"]] == pl[P["last_seen_enemy"]][dst]
                assert lg[i, L["dst_own_death_recency"]] == pl[P["own_death_recency"]][dst]
                x, y = dst
                box = pl[P["enemy_ghost"]][max(0, x - 1):x + 2, max(0, y - 1):y + 2]
                assert lg[i, L["dst_near_ghost"]] == pytest.approx(float(box.max()))
                n_dst += int(lg[i, L["dst_last_seen_enemy"]] > 0)
            if t in ("ATTACK", "CONVERT"):
                assert lg[i, L["target_moved_since"]] == pl[P["enemy_moved_to"]][dst]
            else:
                assert lg[i, L["target_moved_since"]] == 0
            if t != "CAPTURE":
                assert lg[i, L["recapture_former_city"]] == 0
            if "unit_id" in a:
                assert lg[i, L["src_damaged_since"]] == pl[P["own_damage_taken"]][a["src_x"], a["src_y"]]
                n_src += int(lg[i, L["src_damaged_since"]] > 0)
            else:
                assert lg[i, L["src_damaged_since"]] == 0
    assert n_dst > 0 and n_src > 0


def test_scalar_semantics(records):
    last = {}
    for r in records:
        s = r.res["scalars"]
        key = (r.seed, r.seat)
        if r.enemy.any():
            assert s[S["turns_since_enemy_seen"]] == 0.0 and s[S["enemy_ever_seen"]] == 1.0
            assert s[S["enemy_visible_max"]] >= min(2.0, r.enemy.sum() / 10.0) - 1e-6
        if s[S["enemy_ever_seen"]] == 0:
            assert s[S["turns_since_enemy_seen"]] == 2.0
        # game-long tallies never decrease within a game
        if key in last:
            for name in ("own_units_lost_total", "enemy_killed_total", "own_cities_lost_total",
                         "enemy_cities_taken_total", "villages_taken_total", "enemy_villages_taken_total"):
                assert s[S[name]] >= last[key][S[name]] - 1e-6, name
        assert s[S["kill_balance"]] == pytest.approx(
            np.clip(s[S["enemy_killed_total"]] - s[S["own_units_lost_total"]], -1, 1), abs=1e-5)
        last[key] = s


def _play_with_truth(seed, tribes=(10, 4), seed_policy=0, attack_bias=0.5, max_decisions=450):
    """iter_contexts' loop with access to the moves played: counts, per seat, enemy units killed and own units
    lost from the moves themselves (attack previews and disbands), to check the memory's estimates."""
    ef = pe.import_engine()
    rng = np.random.default_rng(seed_policy)
    game = pe.EngineGame(pe.make_batch(ef, 11), ef)
    game.reset(int(seed), list(tribes), 1, pe.MODE_MIGHT, 3000)
    memory = {s: {} for s in game.seats}
    killed = {s: 0 for s in game.seats}
    lost = {s: 0 for s in game.seats}
    villages = {s: 0 for s in game.seats}
    cities = {s: 0 for s in game.seats}
    final = {}
    for _ in range(max_decisions):
        if not game.playing():
            break
        turn = game.turn()
        seat = game.mover()
        other = [s for s in game.seats if s != seat][0]
        ctx = Ctx(turn=turn, tr=ab.translate(turn, game.turns_ended[seat]), turns_ended=game.turns_ended[seat],
                  memory=memory[seat])
        final[seat] = (M.compute(ctx)["scalars"].copy(), killed[seat], lost[seat], villages[seat], cities[seat])
        kinds = pe.move_kinds(turn)
        attacks = [i for i, k in enumerate(kinds) if k in ("Attack", "Capture")]
        if attacks and rng.random() < attack_bias:
            index = int(rng.choice(attacks))
        elif rng.random() < 0.08:
            index = pe.end_turn_index(turn)
        else:
            index = pe.random_move(turn, rng)
        kind = kinds[index]
        if kind == "Attack" and len(turn.previews) > index and int(turn.previews[index][0]):
            flags = int(turn.previews[index][3])
            if flags & ab.PREVIEW_KILLS:
                killed[seat] += 1
                lost[other] += 1
            if flags & ab.PREVIEW_ATTACKER_DIES:
                lost[seat] += 1
                killed[other] += 1
        elif kind == "Disband":
            lost[seat] += 1
        elif kind == "Capture":
            p = ab.planes(turn)
            src, dst = int(turn.moves[index][1]), int(turn.moves[index][2])
            x, y = p.xy(dst if dst >= 0 else src)
            if not ab.is_city(p, x, y):
                villages[seat] += 1
            elif int(p["owner"][x, y]) not in (0, turn.seat):
                cities[seat] += 1
        game.play(index)
    return final


def test_kill_and_loss_tallies_match_the_moves_played():
    checked = 0
    for seed in (30110, 30111, 30112):
        final = _play_with_truth(seed)
        for seat, (s, killed, lost, villages, cities) in final.items():
            # the estimates are read at the seat's last decision; the truth counts moves up to just before it
            assert s[S["enemy_killed_total"]] * 10 == pytest.approx(killed, abs=1.01), (seed, seat)
            assert s[S["own_units_lost_total"]] * 10 == pytest.approx(lost, abs=1.01), (seed, seat)
            assert s[S["villages_taken_total"]] * 5 == pytest.approx(villages, abs=1.01), (seed, seat)
            assert s[S["enemy_cities_taken_total"]] * 4 == pytest.approx(cities, abs=1.01), (seed, seat)
            checked += villages
            checked += killed + lost
    assert checked > 0


def _scramble_unexplored(turn, rng):
    """A copy of the turn whose unexplored tiles carry random unit, city and improvement data."""
    names = list(turn.names["tile_planes"])
    tiles = np.array(turn.tiles, copy=True)
    hidden = tiles[names.index("explored")] != 1
    for n in ("unit_kind", "unit_owner", "unit_health", "unit_veteran", "unit_kills", "improvement", "owner",
              "road", "ruling_city", "city_population", "city_progress", "capital_of"):
        row = tiles[names.index(n)]
        hi = {"unit_kind": 12, "unit_owner": 3, "unit_health": 15, "improvement": 3, "owner": 3,
              "ruling_city": 121}.get(n, 3)
        row[hidden] = rng.integers(0, hi, size=int(hidden.sum()))
    return SimpleNamespace(size=turn.size, tiles=tiles, names=turn.names, scalars=turn.scalars,
                           players=turn.players, tech=turn.tech, moves=turn.moves, previews=turn.previews)


def test_unexplored_tiles_do_not_leak():
    rng = np.random.default_rng(0)
    mem_fake = {}
    n = 0
    for seed, seat, ctx in iter_contexts(seeds=(30120, 30121), max_decisions=300):
        fake_mem = mem_fake.setdefault((seed, seat), {})
        real = M.compute(ctx)
        fake = M.compute(Ctx(turn=_scramble_unexplored(ctx.turn, rng), tr=ctx.tr, turns_ended=ctx.turns_ended,
                             memory=fake_mem))
        for k in ("planes", "scalars", "legal"):
            np.testing.assert_array_equal(real[k], fake[k], err_msg=k)
        n += 1
    assert n >= 300


def test_speed():
    ctxs = []
    for seed, seat, ctx in iter_contexts(seeds=(30130, 30131), max_decisions=400):
        ctx.p  # the shared Planes are built once per turn for every group: not this group's cost
        ctxs.append(ctx)
    assert len(ctxs) >= 300
    runs = []
    for _ in range(5):  # the whole sequence again with fresh memories: per-context minimum filters out load spikes
        for ctx in ctxs:
            ctx.memory.pop("memory", None)
        times = []
        for ctx in ctxs:  # in decision order, each seat with its own memory, as in training
            t0 = time.perf_counter()
            M.compute(ctx)
            times.append(time.perf_counter() - t0)
        runs.append(times)
    runs = np.asarray(runs)
    ms_min = 1000.0 * float(runs.min(axis=0).mean())
    ms_mean = 1000.0 * float(runs.mean())
    print(f"\nmemory.compute: {ms_min:.3f} ms/call (mean of per-context minimum over 5 runs), {ms_mean:.3f} ms "
          f"mean, {1000 * np.percentile(runs, 99):.3f} ms p99, over {runs.shape[1]} contexts")
    # target 0.4 ms; the bound is loose so the test does not flake on a busy machine
    assert ms_min < 1.0


def _units(turn, me):
    """(own tiles, enemy tiles -> kind) of a view, explored tiles only."""
    p = ab.planes(turn)
    ex, k, o = p["explored"] == 1, p["unit_kind"], p["unit_owner"]
    own = {(int(x), int(y)) for x, y in zip(*np.nonzero(ex & (k > 0) & (o == me)))}
    enemy = {(int(x), int(y)): int(k[x, y]) for x, y in zip(*np.nonzero(ex & (k > 0) & (o > 0) & (o != me)))}
    return own, enemy


def _policy(turn, rng, attack_bias=0.5):
    kinds = pe.move_kinds(turn)
    attacks = [i for i, k in enumerate(kinds) if k in ("Attack", "Capture")]
    if attacks and rng.random() < attack_bias:
        return int(rng.choice(attacks))
    if rng.random() < 0.08:
        return pe.end_turn_index(turn)
    return pe.random_move(turn, rng)


def _new_game(seed, tribes=(10, 4)):
    ef = pe.import_engine()
    game = pe.EngineGame(pe.make_batch(ef, 11), ef)
    game.reset(int(seed), list(tribes), 1, pe.MODE_MIGHT, 3000)
    return game


def test_breaking_peace_hides_cloaks_without_killing_them():
    """At peace the enemy's cloaks are shown; breaking peace hides them again. They are not kills: the kill tally
    stays and the tile is "last seen" (seeds and policy chosen so the random games break peace near a cloak)."""
    found = 0
    for seed in (30152, 30158):
        game, rng = _new_game(seed), np.random.default_rng(1)
        memory = {s: {} for s in game.seats}
        prev = {}
        for _ in range(600):
            if not game.playing():
                break
            turn, seat = game.turn(), game.mover()
            ctx = Ctx(turn=turn, tr=ab.translate(turn, game.turns_ended[seat]), turns_ended=game.turns_ended[seat],
                      memory=memory[seat])
            out = M.compute(ctx)
            own, enemy = _units(turn, ctx.me)
            if seat in prev and prev[seat][0] == "BreakPeace":
                hidden = [t for t, k in prev[seat][2].items() if t not in enemy and k == 38 and t not in own]
                if hidden:
                    found += 1
                    assert out["scalars"][S["enemy_killed_total"]] == prev[seat][1]["scalars"][S["enemy_killed_total"]]
                    for t in hidden:
                        assert out["planes"][P["last_seen_enemy"]][t] == 1.0
                        assert out["planes"][P["enemy_death_recency"]][t] == 0.0
            index = _policy(turn, rng)
            prev[seat] = (pe.move_kinds(turn)[index], out, enemy)
            game.play(index)
    assert found >= 2


def test_moves_after_the_last_observed_decision():
    """The env can play moves of ours after our last observed decision of a turn (a turn ended at the decision cap,
    deferred village captures). At the next turn they must not read as own losses, enemies leaving, or missed
    captures: the lost-unit count equals the true one, and a village captured that way is counted."""
    moved = captured = 0
    for seed in (30160, 30161, 30162, 30163):
        game, rng = _new_game(seed), np.random.default_rng(seed)
        memory = {s: {} for s in game.seats}
        pending = {}  # seat -> (own tiles at the true end of the turn, villages_taken before, captured a village)
        for _ in range(500):
            if not game.playing():
                break
            turn, seat = game.turn(), game.mover()
            ctx = Ctx(turn=turn, tr=ab.translate(turn, game.turns_ended[seat]), turns_ended=game.turns_ended[seat],
                      memory=memory[seat])
            out = M.compute(ctx)
            own, _ = _units(turn, ctx.me)
            if seat in pending:
                end_own, villages_before, took = pending.pop(seat)
                lost_plane = out["planes"][P["own_unit_lost"]] > 0
                assert int(lost_plane.sum()) == len(end_own - own), seed
                assert not (out["planes"][P["enemy_vacated"]] > 0)[np.array(ctx.own_units)].any()
                if took:
                    assert out["scalars"][S["villages_taken_total"]] * 5 == pytest.approx(villages_before + 1)
            index = _policy(turn, rng)
            kinds = pe.move_kinds(turn)
            p = ab.planes(turn)
            village = kinds[index] == "Capture" and not ab.is_city(p, *p.xy(int(turn.moves[index][1])))
            extra = None
            if village and rng.random() < 0.5:  # this capture is played unobserved, then the turn ends
                extra = index
            elif kinds[index] == "EndTurn" and rng.random() < 0.6:  # one more move unobserved, then the end
                walks = [i for i, k in enumerate(kinds) if k == "Move"]
                extra = int(rng.choice(walks)) if walks else None
            if extra is not None:
                took = kinds[extra] == "Capture"
                game.play(extra)
                if not (game.playing() and game.mover() == seat):
                    continue
                end_own, _ = _units(game.turn(), ctx.me)
                pending[seat] = (end_own, out["scalars"][S["villages_taken_total"]] * 5, took)
                moved += int(not took)
                captured += int(took)
                index = pe.end_turn_index(game.turn())
            game.play(index)
    assert moved > 10 and captured > 0
