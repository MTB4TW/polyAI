"""tools/unit_safety.py (threat map, lethal tiles, the play-time filter) and the coaching reward terms built on it
(unit_exposed, exposed_loss, organization_first, train_rider_turns; CHANGELOG 120).

The synthetic positions need no engine. The engine checks (skipped without engine_fast) play real polybots-engine
games, rush bot against rush bot, on data seeds 30100+ (never dev or held-out seeds) and compare the threat map with
what the enemy then does, and the damage formula with the engine's attack previews and defence output.
"""

import collections
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import arena_bot as ab  # noqa: E402
from tools import unit_safety as us  # noqa: E402
from pol_env.Tribes.py import combat_shaping as cs  # noqa: E402

# engine_fast's plane and field names (polybots-engine 0.2.0), so the synthetic turns need no engine
TILE_PLANES = ['explored', 'terrain', 'climate', 'resource', 'improvement', 'improvement_level', 'owner',
               'capital_of', 'ruling_city', 'road', 'route', 'effects', 'ruin_hint', 'unit_kind', 'unit_owner',
               'unit_health', 'unit_veteran', 'unit_effects', 'unit_passenger', 'unit_moved', 'unit_attacked',
               'unit_kills', 'unit_home', 'city_population', 'city_connected', 'city_progress', 'city_wall',
               'city_parks', 'city_super_units']
NAMES = {"tile_planes": TILE_PLANES, "scalar_fields": ["viewer", "turn", "stars"],
         "player_fields": ["seat", "tribe", "relation", "score"]}
FIELD, WARRIOR, RIDER, MIND_BENDER = 3, 2, 3, 10
ME, THEM = 1, 2


def synthetic_turn(units, size=11, villages=(), unexplored=()):
    """The viewer's (seat 1) view of an open, explored field; `units` is [(x, y, kind, owner, hp, moved)]."""
    P = {n: i for i, n in enumerate(TILE_PLANES)}
    tiles = np.zeros((len(TILE_PLANES), size * size), np.int32)
    tiles[P["explored"]] = 1
    tiles[P["terrain"]] = FIELD
    tiles[P["ruling_city"]] = -1
    tiles[P["capital_of"]] = 0
    for x, y in villages:
        tiles[P["improvement"], y * size + x] = ab.IMPROVEMENT_CITY
    for x, y, kind, owner, hp, moved in units:
        t = y * size + x
        tiles[P["unit_kind"], t], tiles[P["unit_owner"], t], tiles[P["unit_health"], t] = kind, owner, hp
        tiles[P["unit_moved"], t] = int(moved)
    for x, y in unexplored:
        tiles[:, y * size + x] = 0
        tiles[P["ruling_city"], y * size + x] = -1
    return SimpleNamespace(size=size, tiles=tiles, scalars=np.array([ME, 3, 5]),
                           players=np.array([[ME, 4, 0, 0], [THEM, 10, 0, 0]]), tech=np.full(8, -1), names=NAMES)


def move(sx, sy, dx, dy):
    return {"type": "MOVE", "unit_id": 1, "src_x": sx, "src_y": sy, "dst_x": dx, "dst_y": dy}


def state_unit(uid, x, y, kind="WARRIOR", tribe=0, cost=2, hp=10):
    return {"id": uid, "tribe": tribe, "type": kind, "x": x, "y": y, "hp": hp, "maxHp": 10, "mov": 1, "range": 1,
            "cost": cost}


def state(units, cities=1):
    return {"size": 11, "tick": 0, "units": units, "cities": [], "tileCity": [[-1] * 11 for _ in range(11)],
            "road": [[False] * 11 for _ in range(11)],
            "tribes": {"0": {"cities": cities, "score": 0, "kills": 0}, "1": {"cities": 1, "score": 0, "kills": 0}}}


class DamageAndThreatTests(unittest.TestCase):
    def test_damage_formula_by_hand(self):
        # warrior on warrior, both at full health, no defence bonus: 4.5 rounds to 5
        self.assertEqual(us.attack_damage(WARRIOR, 10, 10, WARRIOR, 10, 10, 10), 5)
        # on a 5-health warrior the same attacker deals 6 (lower health defends worse)
        self.assertEqual(us.attack_damage(WARRIOR, 10, 10, WARRIOR, 5, 10, 10), 6)
        self.assertEqual(us.attack_damage(MIND_BENDER, 10, 10, WARRIOR, 10, 10, 10), 0)

    def test_one_warrior_wounds_two_kill(self):
        one = synthetic_turn([(5, 5, WARRIOR, ME, 10, 0), (5, 7, WARRIOR, THEM, 10, 0)])
        tm = us.threat_map(one)
        self.assertEqual(tm.damage(5, 5, WARRIOR, 10, 10), 5)  # it steps to (5, 6) and attacks (dash)
        self.assertFalse(us.lethal_for(us.own_units(one)[0], tm))
        two = synthetic_turn([(5, 5, WARRIOR, ME, 10, 0), (5, 7, WARRIOR, THEM, 10, 0), (3, 5, WARRIOR, THEM, 10, 0)])
        tm = us.threat_map(two)
        self.assertEqual(tm.damage(5, 5, WARRIOR, 10, 10), 11)  # 5, then 6 on the wounded defender
        self.assertTrue(us.lethal_for(us.own_units(two)[0], tm))
        self.assertEqual(int(tm.grid()[5, 5]), 11)

    def test_reach_range_and_fog(self):
        far = synthetic_turn([(5, 5, WARRIOR, ME, 10, 0), (5, 8, WARRIOR, THEM, 10, 0)])
        self.assertFalse(us.threat_map(far).threatened(5, 5))  # a warrior moves 1 and hits 1: 3 tiles is too far
        rider = synthetic_turn([(5, 5, WARRIOR, ME, 10, 0), (5, 8, RIDER, THEM, 10, 0)])
        self.assertTrue(us.threat_map(rider).threatened(5, 5))  # a rider moves 2, then attacks
        hidden = synthetic_turn([(5, 5, WARRIOR, ME, 10, 0), (5, 6, WARRIOR, THEM, 10, 0)], unexplored=[(5, 6)])
        tm = us.threat_map(hidden)
        self.assertEqual(tm.attackers, [])  # only units the viewer can see count
        self.assertEqual(tm.damage(5, 5, WARRIOR, 10, 10), 0)

    def test_mind_bender_converts(self):
        t = synthetic_turn([(5, 5, WARRIOR, ME, 10, 0), (5, 6, MIND_BENDER, THEM, 10, 0)])
        self.assertTrue(us.lethal_for(us.own_units(t)[0], us.threat_map(t)))

    def test_exempt_on_village(self):
        units = [(5, 5, WARRIOR, ME, 10, 0), (5, 7, WARRIOR, THEM, 10, 0), (3, 5, WARRIOR, THEM, 10, 0)]
        t = synthetic_turn(units, villages=[(5, 5)])
        (u,) = us.exposed_units(t)
        self.assertTrue(u["lethal"] and u["exempt"])
        (u,) = us.exposed_units(synthetic_turn(units))
        self.assertTrue(u["lethal"] and not u["exempt"])

    def test_unsafe_moves(self):
        units = [(5, 1, RIDER, ME, 10, 0), (4, 6, WARRIOR, THEM, 10, 0), (6, 6, WARRIOR, THEM, 10, 0)]
        legal = [move(5, 1, 5, 5), move(5, 1, 5, 3), {"type": "END_TURN"}, move(5, 1, 5, 2)]
        t = synthetic_turn(units)
        self.assertEqual(us.unsafe_moves(t, legal).tolist(), [True, False, False, False])
        self.assertEqual(us.safe_mask(t, legal).tolist(), [False, True, True, True])
        # walking onto a village (a capture next turn) is a gain, not a suicide
        self.assertEqual(us.unsafe_moves(synthetic_turn(units, villages=[(5, 5)]), legal).tolist(),
                         [False, False, False, False])
        # a unit already on a lethal tile may go to another one
        doomed = [(5, 5, RIDER, ME, 10, 0), (4, 6, WARRIOR, THEM, 10, 0), (6, 6, WARRIOR, THEM, 10, 0)]
        self.assertFalse(us.unsafe_moves(synthetic_turn(doomed), [move(5, 5, 5, 6)]).any())


class CoachingRewardTests(unittest.TestCase):
    def wrapper(self, **weights):
        from pol_env.Tribes.py.register_env import TribesGymWrapper

        w = TribesGymWrapper.__new__(TribesGymWrapper)
        env = {f"POLYVISION_COMBAT_REWARD_{k.upper()}": str(v) for k, v in weights.items()}
        w._combat_reward_weights = TribesGymWrapper._load_combat_reward_weights(env)
        w._turn_count = 0
        w._combat_turn_start_state = None
        w._combat_reset_turn_trackers()
        return w

    EXPOSED = [(5, 5, WARRIOR, ME, 10, 1), (5, 7, WARRIOR, THEM, 10, 0), (3, 5, WARRIOR, THEM, 10, 0)]

    def test_off_by_default(self):
        from pol_env.Tribes.py.register_env import TribesGymWrapper

        weights = TribesGymWrapper._load_combat_reward_weights({})
        for name in ("unit_exposed", "exposed_loss", "organization_first", "train_rider_turns"):
            self.assertEqual(weights[name], 0.0)
        w = self.wrapper()
        w._combat_learner_view = synthetic_turn(self.EXPOSED)
        pre, post = state([state_unit(1, 5, 5)], cities=2), state([], cities=2)
        legal = [{"type": "RESEARCH_TECH", "tech_type": "ORGANIZATION", "star_cost": 5}]
        for action in ({"type": "END_TURN"}, {"type": "RESEARCH_TECH", "tech_type": "ORGANIZATION", "star_cost": 5},
                       {"type": "CAPTURE", "capture_type": "VILLAGE"}):
            self.assertEqual(w._combat_event_rewards(pre, post, action, action["type"], legal, {}), {})

    def test_unit_exposed_and_exposed_loss(self):
        w = self.wrapper(unit_exposed=1.0, exposed_loss=0.5)
        w._combat_learner_view = synthetic_turn(self.EXPOSED)
        pre = state([state_unit(1, 5, 5, cost=3)])
        end = {"type": "END_TURN"}
        out = w._combat_event_rewards(pre, pre, end, "END_TURN")  # it survived the reply
        self.assertAlmostEqual(out["unit_exposed"], -1.0)          # cost 3 / 3
        self.assertEqual(out["exposed_loss"], 0.0)
        out = w._combat_event_rewards(pre, state([]), end, "END_TURN")  # killed in the reply
        self.assertAlmostEqual(out["exposed_loss"], -1.5)          # 0.5 x cost 3
        # a unit that did not move this turn is charged for standing there, but its loss is not
        w._combat_learner_view = synthetic_turn([(5, 5, WARRIOR, ME, 10, 0)] + self.EXPOSED[1:])
        out = w._combat_event_rewards(pre, state([]), end, "END_TURN")
        self.assertAlmostEqual(out["unit_exposed"], -1.0)
        self.assertEqual(out["exposed_loss"], 0.0)
        # capturing (on a village): exempt from both
        w._combat_learner_view = synthetic_turn(self.EXPOSED, villages=[(5, 5)])
        self.assertEqual(w._combat_event_rewards(pre, state([]), end, "END_TURN"),
                         {"unit_exposed": 0.0, "exposed_loss": 0.0})
        # only at END_TURN; and without a view (the Tribes engine) both stay 0
        self.assertEqual(w._combat_event_rewards(pre, pre, move(5, 5, 5, 4), "MOVE"), {})
        w._combat_learner_view = None
        self.assertEqual(w._combat_event_rewards(pre, state([]), end, "END_TURN"),
                         {"unit_exposed": 0.0, "exposed_loss": 0.0})

    def test_organization_first(self):
        w = self.wrapper(organization_first=1.0)
        org = {"type": "RESEARCH_TECH", "tech_type": "ORGANIZATION", "star_cost": 5}
        legal = [org, {"type": "END_TURN"}]
        rich, poor = {"tribes": {"0": {"star": 6}}}, {"tribes": {"0": {"star": 4}}}
        self.assertEqual(w._combat_event_rewards(state([], 2), None, org, "RESEARCH_TECH", legal, rich),
                         {"organization_first": 1.0})
        self.assertEqual(w._combat_event_rewards(state([], 3), None, org, "RESEARCH_TECH", legal, rich),
                         {"organization_first": 0.0})
        other = {"type": "RESEARCH_TECH", "tech_type": "RIDING", "star_cost": 5}
        self.assertEqual(w._combat_event_rewards(state([], 1), None, other, "RESEARCH_TECH", legal, rich),
                         {"organization_first": 0.0})
        village = {"type": "CAPTURE", "capture_type": "VILLAGE"}
        self.assertEqual(w._combat_event_rewards(state([], 2), None, village, "CAPTURE", legal, rich),
                         {"organization_first": -1.0})
        for pre, legal_now, obs in ((state([], 1), legal, rich),        # a second city is fine
                                    (state([], 2), legal, poor),        # cannot afford it
                                    (state([], 2), legal[1:], rich)):   # owned already (not offered)
            self.assertEqual(w._combat_event_rewards(pre, None, village, "CAPTURE", legal_now, obs),
                             {"organization_first": 0.0})
        city = {"type": "CAPTURE", "capture_type": "CITY"}
        self.assertEqual(w._combat_event_rewards(state([], 2), None, city, "CAPTURE", legal, rich),
                         {"organization_first": 0.0})

    def test_train_rider_turns(self):
        spawn = {"type": "SPAWN", "unit_type": "RIDER"}
        w = self.wrapper(train_rider=0.5)  # no limit: every turn, as before
        w._turn_count = 15
        self.assertEqual(w._combat_event_rewards(state([]), None, spawn, "SPAWN"), {"train_rider": 0.5})
        w = self.wrapper(train_rider=0.5, train_rider_turns=4)
        w._turn_count = 3
        self.assertEqual(w._combat_event_rewards(state([]), None, spawn, "SPAWN"), {"train_rider": 0.5})
        w._turn_count = 4
        self.assertEqual(w._combat_event_rewards(state([]), None, spawn, "SPAWN"), {})

    def test_negative_weight_refused(self):
        from pol_env.Tribes.py.register_env import TribesGymWrapper

        with self.assertRaises(ValueError):
            TribesGymWrapper._load_combat_reward_weights({"POLYVISION_COMBAT_REWARD_UNIT_EXPOSED": "-1"})

    def test_polybots_combat_reward_logs_and_passes_view(self):
        from pol_env.Tribes.py import polybots_env as pe

        weights = pe.load_combat_reward_weights({"POLYVISION_COMBAT_REWARD_UNIT_EXPOSED": "1",
                                                 "POLYVISION_COMBAT_REWARD_ORGANIZATION_FIRST": "1"})
        r = pe.CombatReward(weights, 20)
        pre = state([state_unit(1, 5, 5, cost=3)])
        r.reset(pre)
        self.assertEqual({k: v for k, v in r.components.items()}, {"unit_exposed": 0.0, "organization_first": 0.0})
        out = r.step(pre, {"type": "END_TURN"}, [], {}, "ongoing", False, False, 1,
                     view=synthetic_turn(self.EXPOSED))
        self.assertAlmostEqual(out["events"], -1.0)
        self.assertAlmostEqual(r.components["unit_exposed"], -1.0)
        off = pe.CombatReward(pe.load_combat_reward_weights({}), 20)
        off.reset(pre)
        self.assertEqual(off.components, {})


def _engine():
    try:
        from pol_env.Tribes.py import polybots_env as pe

        return pe, pe.import_engine()
    except BaseException:  # noqa: BLE001 - SystemExit when the wheel is missing
        return None, None


class EngineAgreementTests(unittest.TestCase):
    """Rush bot against rush bot. At the start of each enemy turn: the threat map from our own view; then every
    enemy attack and its preview, and which of our units died."""

    SEEDS = tuple(range(30100, 30112))

    @classmethod
    def setUpClass(cls):
        pe, ef = _engine()
        if ef is None:
            raise unittest.SkipTest("engine_fast is not installed")
        batch = ef.Batch(games=1, size=11, workers=1, outputs=("previews", "other_view", "defence", "max_health"))
        names = pe.engine_names(ef)
        F, PF = names["move_fields"], names["preview_fields"]
        c = collections.Counter()
        for seed in cls.SEEDS:
            rng = np.random.default_rng(seed)
            g = pe.EngineGame(batch, ef)
            g.reset(seed, [10, 7], 1, pe.MODE_MIGHT, 3000)
            prev, tm, before = None, None, {}
            while g.playing():
                mover, t = g.mover(), g.turn()
                defence = np.asarray(batch.defence())[0]
                p = ab.planes(t)
                if mover == ME:  # our units' defence: the engine's output against the rule unit_safety uses
                    t.defence = defence
                    own = us.threat_map(t)
                    for u in us.own_units(t):
                        c["bonus_checked"] += 1
                        c["bonus_equal"] += int(own.bonus(u.x, u.y, u.kind, use_engine=False)
                                                == int(defence[u.y * 11 + u.x]))
                elif prev != THEM:
                    view = g.other_turn()
                    tm = us.threat_map(view)
                    before = {(u.x, u.y): (u, tm.damage(u.x, u.y, u.kind, u.hp, u.max_hp)) for u in us.own_units(view)}
                idx = pe.SCRIPTED["rush"](t, rng)
                if mover == THEM and pe.move_kinds(t)[idx] == "Attack":
                    m = t.moves[idx]
                    src, dst = int(m[F.index("source")]), int(m[F.index("target")])
                    (sx, sy), (tx, ty) = (src % 11, src // 11), (dst % 11, dst // 11)
                    if (tx, ty) in before:
                        c["attacks"] += 1
                        c["attacks_on_threatened"] += int(tm.threatened(tx, ty))
                        pv = dict(zip(PF, (int(v) for v in t.previews[idx])))
                        ak, dk = int(p["unit_kind"][sx, sy]), int(p["unit_kind"][tx, ty])
                        if pv["present"] == 1 and not pv["flags"] & ab.PREVIEW_KILLS and ak != ab.UNIT_MIND_BENDER:
                            args = (ak, int(p["unit_health"][sx, sy]), ab.max_health(t, p, sx, sy), dk,
                                    int(p["unit_health"][tx, ty]), ab.max_health(t, p, tx, ty))
                            c["previews"] += 1
                            c["preview_equal"] += int(
                                us.attack_damage(*args, tm.bonus(tx, ty, dk, use_engine=False)) == pv["damage_dealt"])
                            t.defence = defence
                            c["battle_equal"] += int(us.attack_damage(*args, int(defence[ty * 11 + tx]))
                                                     == ab.battle(t, p, (sx, sy), (tx, ty))[0])
                g.play(idx)
                if mover == THEM and g.playing() and g.mover() == ME:
                    after = {(u.x, u.y) for u in us.own_units(g.turn())}
                    for xy, (u, dmg) in before.items():
                        killed, lethal = xy not in after, dmg >= u.hp
                        c["killed"] += killed
                        c["killed_predicted"] += killed and lethal
                        c["predicted"] += lethal
                prev = mover
        cls.c = c
        print("\nunit_safety vs engine:", dict(c))

    def test_damage_formula_matches_engine(self):
        c = self.c
        self.assertGreater(c["previews"], 50)
        self.assertEqual(c["preview_equal"], c["previews"])  # exact, with the rule's defence bonus
        self.assertEqual(c["battle_equal"], c["previews"])   # and the same as tools/arena_bot.battle

    def test_defence_rule_matches_engine(self):
        self.assertGreater(self.c["bonus_checked"], 1000)
        self.assertEqual(self.c["bonus_equal"], self.c["bonus_checked"])

    def test_threat_map_predicts_attacks_and_kills(self):
        c = self.c
        self.assertGreater(c["attacks"], 100)
        # misses are attackers hidden from us at the start of the enemy turn (fog)
        self.assertGreaterEqual(c["attacks_on_threatened"] / c["attacks"], 0.9)
        self.assertGreaterEqual(c["killed_predicted"] / c["killed"], 0.85)


if __name__ == "__main__":
    unittest.main()
