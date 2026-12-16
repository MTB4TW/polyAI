"""tools/unit_safety.py: the play-time filter of suicidal unit MOVEs (CHANGELOG 122).

Small constructed turns (the fake engine's plane and move names, no engine) for the rules, then real engine_fast
positions (dev seeds 1-100 only, random play) for the damage model, fog and the PolicySeat hook.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from tools import unit_safety as us  # noqa: E402
from tools.tests.polybots_fakes import FakeEngine  # noqa: E402

N = 11
WARRIOR, RIDER = 2, 3
ME, THEM = 1, 2


def tile(x, y):
    return y * N + x


def make_turn(units, moves, cities=(), villages=(), hidden=(), terrain=None, attacked=()):
    """A turn of seat 1 on an open 11x11 board, everything explored except `hidden` tiles.
    units: (x, y, kind, owner, hp); cities: (x, y, owner, wall); moves: ("Move", (sx, sy), (dx, dy)) or ("EndTurn",)."""
    names = list(FakeEngine.TILE_PLANES)
    tiles = np.zeros((len(names), N * N), dtype=np.int32)
    P = {n: i for i, n in enumerate(names)}
    tiles[P["explored"]] = 1
    tiles[P["ruling_city"]] = -1
    tiles[P["unit_home"]] = -1
    for x, y in hidden:
        tiles[P["explored"], tile(x, y)] = 0
    if terrain:
        for (x, y), t in terrain.items():
            tiles[P["terrain"], tile(x, y)] = t
    for x, y, kind, owner, hp in units:
        tiles[P["unit_kind"], tile(x, y)] = kind
        tiles[P["unit_owner"], tile(x, y)] = owner
        tiles[P["unit_health"], tile(x, y)] = hp
    for x, y, owner, wall in cities:
        t = tile(x, y)
        tiles[P["improvement"], t] = 1
        tiles[P["improvement_level"], t] = 1
        tiles[P["owner"], t] = owner
        tiles[P["ruling_city"], t] = t
        tiles[P["city_wall"], t] = int(wall)
    for x, y in villages:
        tiles[P["improvement"], tile(x, y)] = 1
    for x, y in attacked:
        tiles[P["unit_attacked"], tile(x, y)] = 1
    kinds = FakeEngine.KINDS
    rows = []
    for m in moves:
        if m[0] == "EndTurn":
            rows.append([kinds["EndTurn"], -1, -1, -1, -1, 0])
        else:
            rows.append([kinds[m[0]], tile(*m[1]), tile(*m[2]), -1, -1, 0])
    names_d = {"tile_planes": names, "scalar_fields": list(FakeEngine.SCALAR_FIELDS),
               "player_fields": list(FakeEngine.PLAYER_FIELDS), "move_fields": list(FakeEngine.MOVE_FIELDS),
               "preview_fields": list(FakeEngine.PREVIEW_FIELDS), "kinds": dict(kinds)}
    return SimpleNamespace(game="t", seat=ME, size=N, tiles=tiles, scalars=np.array([ME, 3, 5]),
                           players=np.array([[1, 10, 0, 0], [2, 7, 0, 0]]), tech=np.array([-1]),
                           moves=np.array(rows, dtype=np.int32), previews=np.zeros((len(rows), 4), np.int16),
                           names=names_d)


# Two enemy warriors at (7, 4) and (7, 6): a warrior moves 1 then attacks 1, so each reaches Chebyshev 2.
# A full rider takes 6 from the first and 8 from the second (14 >= 10): lethal where both reach, safe where one does.
ENEMIES = [(7, 4, WARRIOR, THEM, 10), (7, 6, WARRIOR, THEM, 10)]


def verdicts(turn):
    v = us.SafetyView(turn)
    return v, [v.verdict(i) for i in range(len(turn.moves))]


class TestRules:
    def test_lethal_move_is_vetoed_safe_ones_are_not(self):
        turn = make_turn([(2, 5, RIDER, ME, 10)] + ENEMIES,
                         [("Move", (2, 5), (5, 5)), ("Move", (2, 5), (4, 5)), ("EndTurn",)])
        v, (lethal, safe, end) = verdicts(turn)
        assert v.damage(v.own_unit(2, 5), 5, 5) == 14
        assert (lethal.lethal, lethal.veto, lethal.reason) == (True, True, "veto")
        assert (safe.lethal, safe.veto) == (False, False)
        assert end == us.NOT_A_MOVE

    def test_one_attacker_is_not_lethal_for_a_full_rider(self):
        turn = make_turn([(2, 5, RIDER, ME, 10), (7, 4, WARRIOR, THEM, 10)], [("Move", (2, 5), (5, 5))])
        assert not verdicts(turn)[1][0].veto

    def test_capture_exemption(self):
        for kw in ({"villages": [(5, 5)]}, {"cities": [(5, 5, THEM, False)]}):
            turn = make_turn([(2, 5, RIDER, ME, 10)] + ENEMIES, [("Move", (2, 5), (5, 5))], **kw)
            v = verdicts(turn)[1][0]
            assert (v.lethal, v.veto, v.reason) == (True, False, "capture"), kw

    def test_defence_exemption_is_the_city_tile_itself(self):
        # our city at (5, 5) is within both warriors' reach: a lethal move into it is a defence (12 >= 10 even with
        # the city bonus)
        turn = make_turn([(2, 5, RIDER, ME, 10)] + ENEMIES, [("Move", (2, 5), (5, 5))], cities=[(5, 5, ME, False)])
        v = verdicts(turn)[1][0]
        assert (v.lethal, v.veto, v.reason) == (True, False, "defence")
        # next to the threatened city (5, 4), from a safe tile: no reason (a unit next to a city does not stop its
        # capture)
        turn = make_turn([(2, 5, RIDER, ME, 10)] + ENEMIES, [("Move", (2, 5), (5, 5))], cities=[(5, 4, ME, False)])
        v = verdicts(turn)[1][0]
        assert (v.lethal, v.veto, v.reason) == (True, True, "veto")
        # a city no visible enemy can reach is no reason
        turn = make_turn([(2, 5, RIDER, ME, 10)] + ENEMIES, [("Move", (2, 5), (5, 5))], cities=[(4, 9, ME, False)])
        assert verdicts(turn)[1][0].veto

    def test_attack_setup_exemption(self):
        # a weak enemy warrior at (6, 6) makes (5, 5) even more lethal, but the rider (dash) can kill it from there
        weak = (6, 6, WARRIOR, THEM, 1)
        moves = [("Move", (2, 5), (5, 5))]
        v = verdicts(make_turn([(2, 5, RIDER, ME, 10)] + ENEMIES + [weak], moves))[1][0]
        assert (v.lethal, v.veto, v.reason) == (True, False, "attack_setup")
        # a rider that has already attacked cannot attack after the move: vetoed
        v = verdicts(make_turn([(2, 5, RIDER, ME, 10)] + ENEMIES + [weak], moves, attacked=[(2, 5)]))[1][0]
        assert v.veto
        # a full-health enemy it cannot kill is no reason ...
        strong = (6, 6, WARRIOR, THEM, 10)
        assert verdicts(make_turn([(2, 5, RIDER, ME, 10)] + ENEMIES + [strong], moves))[1][0].veto
        # ... unless it stands in an enemy city: a push on a garrisoned city
        v = verdicts(make_turn([(2, 5, RIDER, ME, 10)] + ENEMIES + [strong], moves, cities=[(6, 6, THEM, False)]))[1][0]
        assert (v.lethal, v.veto, v.reason) == (True, False, "attack_setup")
        # no attack is possible this turn (at peace with every rival, nothing hostile legal): no reason
        turn = make_turn([(2, 5, RIDER, ME, 10)] + ENEMIES + [weak], moves)
        turn.players = np.array([[1, 10, 0, 0], [2, 7, 1, 0]])
        assert verdicts(turn)[1][0].veto

    def test_city_defence_bonus_lowers_damage(self):
        turn = make_turn([(2, 5, RIDER, ME, 10)] + ENEMIES, [("Move", (2, 5), (5, 5))], cities=[(5, 5, ME, True)])
        v = us.SafetyView(turn)
        assert v.defence_bonus(v.own_unit(2, 5), 5, 5) == 4.0
        assert v.damage(v.own_unit(2, 5), 5, 5) < 10 and not v.verdict(0).lethal

    def test_no_worse_only_when_the_unit_is_trapped(self):
        # the rider at (5, 4) is in both warriors' reach; a third warrior at (7, 8) also reaches (5, 6)
        units = [(5, 4, RIDER, ME, 10)] + ENEMIES + [(7, 8, WARRIOR, THEM, 10)]
        # with a safe way out (3, 4), an equally lethal tile is vetoed too: that is the bounce along the front
        turn = make_turn(units, [("Move", (5, 4), (5, 5)), ("Move", (5, 4), (5, 6)), ("Move", (5, 4), (3, 4))])
        v, (same, worse, away) = verdicts(turn)
        assert same.lethal and same.damage_dst <= same.damage_src
        assert (same.veto, same.reason) == (True, "veto")
        assert (worse.lethal, worse.veto, worse.reason) == (True, True, "veto")
        assert not away.lethal
        # trapped (no safe MOVE): the no-worse move and the worse one are left to the policy
        turn = make_turn(units, [("Move", (5, 4), (5, 5)), ("Move", (5, 4), (5, 6))])
        v, (same, worse) = verdicts(turn)
        assert (same.lethal, same.veto, same.reason) == (True, False, "no_worse")
        assert (worse.lethal, worse.veto, worse.reason) == (True, False, "no_safe_option")

    def test_all_lethal_leaves_the_choice(self):
        # the rider at (5, 5) is on a lethal tile (2 attackers) and both its moves are more dangerous (3 attackers)
        units = [(5, 5, RIDER, ME, 10)] + ENEMIES + [(7, 8, WARRIOR, THEM, 10), (7, 2, WARRIOR, THEM, 10)]
        moves = [("Move", (5, 5), (6, 6)), ("Move", (5, 5), (6, 4)), ("EndTurn",)]
        v, (a, b, _) = verdicts(make_turn(units, moves))
        assert a.damage_dst > a.damage_src >= 10 and b.damage_dst > b.damage_src
        assert (a.veto, a.reason, b.veto, b.reason) == (False, "no_safe_option", False, "no_safe_option")
        # with one safe way out, the worse moves are vetoed
        v, (a, b, _, out) = verdicts(make_turn(units, moves[:2] + [("EndTurn",), ("Move", (5, 5), (3, 5))]))
        assert a.veto and b.veto and not out.lethal

    def test_a_unit_on_a_safe_tile_keeps_staying_as_its_safe_option(self):
        # every move lethal, but the rider stands safe: staying (any other action) is the safe option
        turn = make_turn([(3, 5, RIDER, ME, 10)] + ENEMIES, [("Move", (3, 5), (5, 5)), ("Move", (3, 5), (5, 4))])
        assert all(v.veto for v in verdicts(turn)[1])

    def test_fog_never_vetoes(self):
        # the second warrior stands on a tile our view has not explored: it does not exist for the filter
        units = [(2, 5, RIDER, ME, 10)] + ENEMIES
        moves = [("Move", (2, 5), (5, 5))]
        assert verdicts(make_turn(units, moves))[1][0].veto  # seen: vetoed
        fogged = make_turn(units, moves, hidden=[(7, 6)])
        v, (verdict,) = verdicts(fogged)
        assert [(a["x"], a["y"]) for a, _ in v.attackers] == [(7, 4)]
        assert not verdict.lethal and not verdict.veto
        assert not us.UnitSafety().vetoed(fogged, 0)

    def test_only_moves_are_ever_vetoed(self):
        turn = make_turn([(2, 5, RIDER, ME, 10)] + ENEMIES,
                         [("Attack", (2, 5), (5, 5)), ("Capture", (2, 5), (5, 5)), ("EndTurn",)])
        g = us.UnitSafety()
        assert not any(g.vetoed(turn, i) for i in range(3))


class FakeEnc(SimpleNamespace):
    pass


def fake_policy(turn, logits):
    """(tr, enc, act): slot j is legal move j (global id 100 + j), act = argmax of `logits` over the valid slots."""
    n = len(turn.moves)
    tr = SimpleNamespace(arena_index=list(range(n)))
    enc = FakeEnc(vec=np.zeros(3), ids=np.arange(100, 100 + n), valid=np.ones(n, bool), feats=np.zeros((n, 1)),
                  id_to_raw={100 + j: j for j in range(n)}, queued=())
    calls = []

    def act(vec, ids, valid, feats):
        calls.append(np.array(valid))
        lg = np.where(valid, np.asarray(logits, float), -np.inf)
        return int(ids[int(np.argmax(lg))])

    return tr, enc, act, calls


class TestFallback:
    MOVES = [("Move", (2, 5), (5, 5)), ("Move", (2, 5), (4, 5)), ("Move", (2, 5), (5, 6)), ("EndTurn",)]

    def turn(self):
        return make_turn([(2, 5, RIDER, ME, 10)] + ENEMIES, self.MOVES)

    def test_fallback_is_the_next_best_legal_action(self):
        turn = self.turn()
        g = us.UnitSafety()
        for logits, want in (([5, 3, 4.5, 4], 103), ([5, 4.5, 1, 4], 101)):  # (5,6) is lethal too: skipped
            tr, enc, act, _ = fake_policy(turn, logits)
            gid = act(enc.vec, enc.ids, enc.valid, enc.feats)
            assert gid == 100
            out = g.filter_gid(turn, tr, enc, gid, act)
            assert out == want and 0 <= enc.id_to_raw[out] < len(turn.moves)
        assert g.counts["vetoes"] == 2
        assert enc.valid.all()  # the encoding's own mask is not touched

    def test_a_safe_choice_is_kept_without_asking_again(self):
        turn = self.turn()
        tr, enc, act, calls = fake_policy(turn, [1, 5, 0, 0])
        g = us.UnitSafety()
        assert g.filter_gid(turn, tr, enc, 101, act) == 101 and not calls and g.counts["vetoes"] == 0

    def test_nothing_else_left_keeps_the_choice(self):
        turn = self.turn()
        tr, enc, act, _ = fake_policy(turn, [5, 0, 0, 0])
        enc.valid = np.array([True, False, False, False])
        g = us.UnitSafety()
        assert g.filter_gid(turn, tr, enc, 100, act) == 100
        assert (g.counts["vetoes"], g.counts["no_fallback"], g.counts["fallback_next_best"]) == (1, 1, 0)

    def test_a_unit_on_a_lethal_tile_escapes_by_its_own_best_safe_move(self):
        # the rider at (5, 5) is in both warriors' reach; the policy wants (6, 5) (lethal), then another unit's move
        units = [(5, 5, RIDER, ME, 10), (1, 1, WARRIOR, ME, 10)] + ENEMIES
        moves = [("Move", (5, 5), (6, 5)), ("Move", (5, 5), (3, 5)), ("Move", (5, 5), (4, 5)),
                 ("Move", (1, 1), (1, 2)), ("EndTurn",)]
        turn = make_turn(units, moves)
        tr, enc, act, calls = fake_policy(turn, [5, 1, 2, 4, 3])
        g = us.UnitSafety()
        out = g.filter_gid(turn, tr, enc, 100, act)
        assert out == 102  # the rider's best safe move, not the other unit's (104 would be the global next best)
        assert list(calls[-1]) == [False, True, True, False, False]
        assert (g.counts["vetoes"], g.counts["fallback_escape"], g.counts["fallback_next_best"]) == (1, 1, 0)
        # a rider on a safe tile has no escape to make: the global next best
        turn = make_turn([(2, 5, RIDER, ME, 10), (1, 1, WARRIOR, ME, 10)] + ENEMIES,
                         [("Move", (2, 5), (5, 5)), ("Move", (2, 5), (3, 5)), ("Move", (2, 5), (4, 5)),
                          ("Move", (1, 1), (1, 2)), ("EndTurn",)])
        tr, enc, act, _ = fake_policy(turn, [5, 1, 2, 4, 3])
        g = us.UnitSafety()
        assert g.filter_gid(turn, tr, enc, 100, act) == 103 and g.counts["fallback_next_best"] == 1

    def test_a_fallback_act_that_refuses_keeps_the_choice(self):
        # combat_selfplay.Snapshot.act raises when its catalog lacks every slot left: the choice is kept (legal)
        turn = self.turn()
        tr, enc, _, _ = fake_policy(turn, [5, 3, 4.5, 4])

        def refuse(vec, ids, valid, feats):
            raise RuntimeError("Snapshot opponent picked an invalid slot")

        g = us.UnitSafety()
        assert g.filter_gid(turn, tr, enc, 100, refuse) == 100 and g.counts["no_fallback"] == 1


# --- real engine_fast positions ----------------------------------------------------------------------------------

def engine_or_skip():
    try:
        return pe.import_engine()
    except Exception as exc:  # pragma: no cover - the engine wheel is not installed
        pytest.skip(f"polybots engine unavailable: {exc}")


def engine_positions(seeds=(3, 4), steps=500):
    """(game, turn) for every decision of random games on dev seeds (attack-biased random moves)."""
    ef = engine_or_skip()
    batch = pe.make_batch(ef, N)
    rng = np.random.default_rng(0)
    for seed in seeds:
        assert 1 <= seed <= 100  # dev seeds only
        game = pe.EngineGame(batch, ef)
        game.reset(seed, [pe.TRIBE_OUMAJI, pe.TRIBE_IMPERIUS], 1, pe.MODE_MIGHT, 3000)
        for _ in range(steps):
            if not game.playing():
                break
            turn = game.turn()
            yield game, turn
            kinds = pe.move_kinds(turn)
            attacks = [i for i, k in enumerate(kinds) if k in ("Attack", "Capture")]
            if attacks and rng.random() < 0.5:
                index = int(rng.choice(attacks))
            elif rng.random() < 0.08:
                index = pe.end_turn_index(turn)
            else:
                index = pe.random_move(turn, rng)
            game.play(index)


@pytest.fixture(scope="module")
def positions():
    return [(turn, game.other_turn()) for game, turn in engine_positions()]


def test_engine_damage_matches_the_attack_previews(positions):
    """The model's damage of one hit equals the engine's preview of that attack (non-killing attacks)."""
    from pol_env.Tribes.py import combat_shaping as cs
    from tools import arena_bot as ab

    checked = 0
    for turn, other in positions:
        p = ab.planes(turn)
        fields = list(turn.names["preview_fields"])
        target_view = us.SafetyView(other)  # the attacked side's own view (its defence)
        for i, kind in enumerate(pe.move_kinds(turn)):
            if kind != "Attack":
                continue
            pv = {n: int(turn.previews[i][j]) for j, n in enumerate(fields)}
            if pv["present"] != 1 or pv["flags"] & ab.PREVIEW_KILLS:
                continue
            src, dst = int(turn.moves[i][1]), int(turn.moves[i][2])
            sx, sy, dx, dy = src % N, src // N, dst % N, dst // N
            name = ab.UNIT_TO_OURS.get(int(p["unit_kind"][sx, sy]), "WARRIOR")
            att = {"type": us.ATTACK_AS.get(name, name), "hp": int(p["unit_health"][sx, sy]),
                   "maxHp": ab.max_health(turn, p, sx, sy)}
            target = target_view.own_unit(dx, dy)
            if target is None:
                continue
            assert cs.attack_damage(att, target, None, target_view.defence_bonus(target, dx, dy)) == pv["damage_dealt"]
            checked += 1
    assert checked >= 20


def test_engine_fog_never_vetoes(positions):
    """Enemy units hidden from the mover never enter its model; moves that only the true state (both views merged)
    would veto are not vetoed."""
    from tools import arena_bot as ab

    fog_only = 0
    for turn, other in positions:
        view = us.SafetyView(turn)
        explored = ab.planes(turn)["explored"] == 1
        assert all(explored[a["x"], a["y"]] for a, _ in view.attackers)
        truth = us.SafetyView(pe.merge_views(turn, other))
        for i, kind in enumerate(view.kinds):
            if kind == "Move" and truth.vetoed(i) and not view.vetoed(i):
                fog_only += 1
                assert view.verdict(i).damage_dst < truth.verdict(i).damage_dst
    assert fog_only > 0  # the games do have moves that only the hidden units make lethal


def test_engine_verdicts_are_consistent(positions):
    reasons = {}
    for turn, _ in positions:
        view = us.SafetyView(turn)
        for i, kind in enumerate(view.kinds):
            v = view.verdict(i)
            reasons[v.reason] = reasons.get(v.reason, 0) + 1
            if kind != "Move":
                assert v == us.NOT_A_MOVE
            assert v.veto == (v.reason == "veto")
            assert not v.veto or (v.lethal and v.damage_dst >= v.hp)
    assert reasons.get("veto", 0) > 0 and reasons.get("safe", 0) > 0


def test_engine_policy_seat_hook():
    """A PolicySeat with the guard always plays a legal move that is not vetoed (or the only choice left); with the
    guard off its choices are the ones the policy makes, decision by decision."""
    from tools import arena_bot as ab

    class Enc:  # translate + a stand-in encoding: slot j = legal action j
        def translate_encode(self, turn, turns_ended):
            tr = ab.translate(turn, turns_ended)
            n = len(tr.legal)
            enc = SimpleNamespace(vec=np.zeros(1), ids=np.arange(n) + 1, valid=np.ones(n, bool),
                                  feats=np.zeros((n, 1)), id_to_raw={j + 1: j for j in range(n)}, queued=())
            return tr, (enc if n else None)

    def act(vec, ids, valid, feats):  # a fixed pseudo-random preference per (move kind slot) that likes moving
        lg = np.sin(np.asarray(ids, float) * 12.9898) * 3.0
        lg = np.where(valid, lg, -np.inf)
        return int(ids[int(np.argmax(lg))])

    plain, safe = pe.PolicySeat(Enc(), act), pe.PolicySeat(Enc(), act)
    guard = us.guard_seat(safe)
    assert plain.guard is None
    changed = same = 0
    for game, turn in engine_positions(seeds=(5,), steps=400):
        te = game.turns_ended[game.mover()]
        a = plain.move(turn, te)
        before = guard.counts["vetoes"]
        b = safe.move(turn, te)
        assert 0 <= b < len(turn.moves)
        if guard.counts["vetoes"] == before:
            assert a == b  # no veto: the same choice
            same += 1
        else:
            changed += 1
            assert us.UnitSafety().vetoed(turn, a)
            assert not us.UnitSafety().vetoed(turn, b) or guard.counts["no_fallback"]
    assert same > 0 and changed > 0


def test_tracker_counts_a_lost_unit():
    """LethalMoveTracker: a MOVE onto a lethal tile, still lethal at our end of turn, and the unit gone at our next
    decision counts as one loss (from our own views)."""
    units = [(2, 5, RIDER, ME, 10)] + ENEMIES
    turn = make_turn(units, [("Move", (2, 5), (5, 5)), ("EndTurn",)])
    t = us.LethalMoveTracker(ME)
    t.own_decision(turn)
    t.played(turn, 0, "Move")
    after = make_turn([(5, 5, RIDER, ME, 10)] + ENEMIES, [("EndTurn",)])
    t.played(after, 0, "EndTurn")
    gone = make_turn(ENEMIES, [("EndTurn",)])
    t.own_decision(gone)
    row = t.row()
    assert (row["lethal_moves"], row["lethal_at_end_turn"], row["lost_after_lethal_move"], row["lethal_veto"], row["lost_veto"]) == (1, 1, 1, 1, 1)
    # the same unit surviving the enemy turn is not a loss
    t = us.LethalMoveTracker(ME)
    t.played(turn, 0, "Move")
    t.played(after, 0, "EndTurn")
    t.own_decision(after)
    assert t.row()["lost_after_lethal_move"] == 0


def test_tracker_failure_never_stops_the_game():
    """A turn the model cannot read turns the tracker off for that game (row fields None), and never raises."""
    t = us.LethalMoveTracker(ME)
    broken = SimpleNamespace(moves=np.array([[6, 0, 1, -1, -1, 0]]), names={"kinds": {"Move": 6}})
    t.played(broken, 0, "Move")
    t.own_decision(broken)
    row = t.row()
    assert row["lethal_moves"] is None and row["lost_after_lethal_move"] is None and row["lethal_tracker_error"]
    from tools import evaluate_polybots as ev
    good = {"opponent": "x", "seat": 1, "decisions": 1, "learner_turns": 1, "unit_safety": 0,
            **{o: int(o == "loss") for o in ev.OUTCOMES}}
    s = ev.summarize([{**good, **us.LethalMoveTracker(ME).row()}, {**good, **row}])["x"]
    assert "mean_lethal_moves" not in s  # a failed game's None is not averaged


def test_flags_default_off():
    from tools import evaluate_polybots as ev
    from tools import real_game_bot as rgb

    assert ev.parse_args(["--model-path", "x.cleanrl_model"]).unit_safety is False
    assert ev.parse_args(["--model-path", "x.cleanrl_model", "--unit-safety"]).unit_safety is True
    import inspect
    assert inspect.signature(rgb.RealGameBot.__init__).parameters["unit_safety"].default is False
    assert inspect.signature(rgb._worker_main).parameters["unit_safety"].default is False
    assert pe.PolicySeat(None, None).guard is None


def test_search_veto_drops_the_plan_and_replans():
    """f3 (TurnSearchSeat._move_worlds): a planned move the filter vetoes drops the rest of the plan, which is
    planned again (counted as replans_vetoed); the seat's memory hears only the move actually played; candidate
    seats built while planning carry the imagined guard, the others the real one."""
    pytest.importorskip("torch")
    from tools import search_polybots as sp

    turn = make_turn([(2, 5, RIDER, ME, 10)] + ENEMIES,
                     [("Move", (2, 5), (5, 5)), ("Move", (2, 5), (4, 5)), ("EndTurn",)])
    desc = [tuple(int(x) for x in np.asarray(turn.moves)[i][:5]) for i in range(3)]
    played = []
    seat = object.__new__(sp.TurnSearchSeat)
    seat.worlds, seat.max_replans, seat.replan_on, seat.cap_fallback = 4, 8, "decisions", "argmax"
    seat.turn_deadline, seat._turn_t0 = None, 0.0
    seat.plan_turn, seat.replans_this_turn = None, 0
    seat.queue, seat.queue_views, seat.check_view = [], [], None
    seat.counts = {"turns": 0, "replans_missing": 0, "unplanned_moves": 0, "replans_view": 0, "kept_plan_at_cap": 0,
                   "replans_vetoed": 0}
    seat.memory = SimpleNamespace(observe=lambda t: None, played=lambda t, i: played.append(i))
    seat.encoder, seat.unit_safety = None, None
    plans = [[desc[0], desc[2]], [desc[1], desc[2]]]  # first plan: the lethal move; the replan: the safe one
    guards = []

    def plan_worlds(view):
        guards.append(seat.unit_safety.candidate_guard())
        seat.queue = list(plans.pop(0))
        seat.queue_views = [None] * len(seat.queue)

    seat._plan_worlds = plan_worlds
    safety = us.guard_search(seat)
    view = SimpleNamespace(turn=lambda: turn, mover=lambda: ME, turns_ended={ME: 3})
    index = seat._move_worlds(view)
    assert index == 1 and played == [1]
    assert seat.counts["replans_vetoed"] == 1 and seat.replans_this_turn == 2
    assert safety.real.counts["vetoes"] == 1 and guards == [safety.imagined, safety.imagined]
    assert safety.candidate_guard() is safety.real  # outside a plan: unplanned argmax moves are real ones
    assert seat._move_worlds(view) == 2 and played == [1, 2]  # the rest of the replanned plan plays on


def test_search_without_the_flag_has_no_filter():
    pytest.importorskip("torch")
    from tools import search_polybots as sp

    assert "self.unit_safety = None" in Path(sp.__file__).read_text()
    seat = object.__new__(sp.TurnSearchSeat)
    seat.worlds = 0
    with pytest.raises(ValueError):
        us.guard_search(seat)


def test_search_safety_real_only_leaves_imagined_turns_unfiltered():
    from tools.unit_safety import SearchSafety
    both, real = SearchSafety(), SearchSafety(real_only=True)
    for s in (both, real):
        assert s.candidate_guard() is s.real
        s.planning = True
    assert both.candidate_guard() is both.imagined
    assert real.candidate_guard() is None


def test_search_real_only_veto_plays_the_filtered_argmax_instead_of_replanning():
    """real_only: the planner cannot see the filter, so a replan from the same position proposes the same lethal
    move again; a vetoed planned move is replaced by the filtered argmax (candidate 0 with the real guard) and the
    next decision plans afresh."""
    pytest.importorskip("torch")
    from tools import search_polybots as sp

    turn = make_turn([(2, 5, RIDER, ME, 10)] + ENEMIES,
                     [("Move", (2, 5), (5, 5)), ("Move", (2, 5), (4, 5)), ("EndTurn",)])
    desc = [tuple(int(x) for x in np.asarray(turn.moves)[i][:5]) for i in range(3)]
    played, guards, argmax_guards = [], [], []
    seat = object.__new__(sp.TurnSearchSeat)
    seat.worlds, seat.max_replans, seat.replan_on, seat.cap_fallback = 4, 8, "decisions", "argmax"
    seat.turn_deadline, seat._turn_t0 = None, 0.0
    seat.plan_turn, seat.replans_this_turn = None, 0
    seat.queue, seat.queue_views, seat.check_view = [], [], None
    seat.counts = {"turns": 0, "replans_missing": 0, "unplanned_moves": 0, "replans_view": 0, "kept_plan_at_cap": 0,
                   "replans_vetoed": 0}
    seat.memory = SimpleNamespace(observe=lambda t: None, played=lambda t, i: played.append(i))
    seat.encoder, seat.unit_safety = None, None

    def plan_worlds(view):  # the unfiltered planner keeps proposing the lethal move
        guards.append(seat.unit_safety.candidate_guard())
        seat.queue = [desc[0], desc[2]]
        seat.queue_views = [None] * len(seat.queue)

    def candidate_seat(k):
        argmax_guards.append(seat.unit_safety.candidate_guard())
        return SimpleNamespace(move=lambda t, ended: 1)  # the filtered argmax: the safe move

    seat._plan_worlds = plan_worlds
    seat._candidate_seat = candidate_seat
    safety = us.guard_search(seat, real_only=True)
    view = SimpleNamespace(turn=lambda: turn, mover=lambda: ME, turns_ended={ME: 3})
    assert seat._move_worlds(view) == 1 and played == [1]
    assert seat.replans_this_turn == 1 and seat.counts["replans_vetoed"] == 1 and seat.counts["vetoed_argmax"] == 1
    assert guards == [None] and argmax_guards == [safety.real] and seat.queue == []
    assert seat._move_worlds(view) == 1 and seat.replans_this_turn == 2  # the next decision plans afresh
