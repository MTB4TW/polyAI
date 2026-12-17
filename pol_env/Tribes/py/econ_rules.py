"""Devin's Dec 17 econ/micro rules (CHANGELOG 182): hard action masks for the exact cases, reward terms for the
judgement calls, and the per-game stats that measure all six items. Polybots only (they read the learner's own engine
view and the translated legal actions of tools/arena_bot). Everything is off by default: the masks need
POLYVISION_ECON_RULES, the reward terms a nonzero weight (register_env.py COMBAT_REWARD_DEFAULTS), so existing runs,
checkpoints and Phase 1 are unchanged.

Masks (POLYVISION_ECON_RULES = "1"/"all" or a comma list of the names below; PolicySeat econ_rules= and
tools/evaluate_polybots.py --econ-rules apply the same filter at play time):
- explorer:     once the learner has explored all four map corners (each holds a lighthouse, improvement 47), the
                city reward EXPLORER is illegal: its alternative at level 2 is the workshop (+1 star per turn).
- no_suicide:   an ATTACK the engine's preview says kills the attacker by retaliation without killing the target is
                illegal (it hands the enemy a kill, a step toward a veteran, for nothing).
- attack_order: per target, if some legal attack kills it outright only the killing attacks on it stay legal; else
                only the attacks that deal the most damage to it (the engine preview's number; higher health deals
                more and takes less retaliation, and leaves the target weaker for the rest). A unit that is not
                the strongest attacker of that target may still attack another target, move, or wait.
The mask never removes END_TURN and never empties a position (then nothing is masked).

Reward terms (POLYVISION_COMBAT_REWARD_<NAME>, all >= 0, the sign built in):
- hanging_stuck:     at our END_TURN, penalty per population point of progress toward a level-up that has hung over
                     the whole turn: own cities held at the turn's start, same level, progress > 0 at the turn's start
                     and at its end. Reworks the older hanging_population (only pop gained this turn) into "progress
                     that does not complete". Lighthouse population is not told apart.
- giant_progress:    at our END_TURN, per population point our cities gained this turn beyond the level-4 threshold
                     (total population 9; the first giant comes at 14, the second at 20).
- giant_missed:      at our END_TURN, penalty when a city is close to a giant (level >= 4 and at most giant_near_pop
                     population short of its next level) and a population action for that city is still legal (a
                     farm, mine, lumber hut, windmill, sawmill, forge, port, monument, or a harvest), or a tech that
                     unlocks one on an unused resource of its territory is offered.
- monument_level3:   per monument built whose population takes its city to level 3.
- monument_giant:    per level >= 5 (a giant each) a monument's population reaches in its city.
- monument_waste:    penalty for a monument that levels its city up not at all.
- kill_veteran_threat: per enemy unit killed that had 2+ kills and was not a veteran yet (3 kills make a veteran).
Parameter: giant_near_pop (default 3).

Stats (RuleStats; combat_end_raw_* on W&B, and the coaching fields of tools/coach_metrics.py in evaluations):
explorers bought after all lighthouses, hanging-population city-turns, monuments by outcome, and attacks that gave
the enemy a kill without killing (suicide attacks).
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

RULES_ENV_VAR = "POLYVISION_ECON_RULES"
ALL_RULES = ("explorer", "no_suicide", "attack_order", "veteran")
LIGHTHOUSE_IMPROVEMENT = 47
MONUMENT_IMPROVEMENTS = frozenset(range(23, 30))
MONUMENT_NAMES = frozenset(("ALTAR_OF_PEACE", "TOWER_OF_WISDOM", "GRAND_BAZAR", "EMPERORS_TOMB", "GATE_OF_POWER",
                            "PARK_OF_FORTUNE", "EYE_OF_GOD"))
POP_BUILDINGS = frozenset(("FARM", "MINE", "LUMBER_HUT", "WINDMILL", "SAWMILL", "FORGE", "PORT")) | MONUMENT_NAMES
# tech -> the resource (arena_bot RESOURCE_TO_OURS name) or terrain ("FOREST") whose population action it unlocks
TECH_UNLOCKS = {"FARMING": "CROPS", "ORGANIZATION": "FRUIT", "HUNTING": "ANIMAL", "FISHING": "FISH",
                "MINING": "ORE", "FORESTRY": "FOREST"}
FOREST_TERRAIN = 5  # arena terrain
LEVEL4_POPULATION = 9  # total population at which a city reaches level 4 (level L at (L - 1)(L + 2) / 2)

TERMS = ("hanging_stuck", "giant_progress", "giant_missed", "monument_placement", "kill_veteran_threat", "safe_heal",
         "kill_promotes", "mindbender_reach")
TERM_WEIGHTS = {"hanging_stuck": ("hanging_stuck",), "giant_progress": ("giant_progress",),
                "giant_missed": ("giant_missed",),
                "monument_placement": ("monument_level3", "monument_giant", "monument_waste"),
                "kill_veteran_threat": ("kill_veteran_threat",), "safe_heal": ("safe_heal",),
                "kill_promotes": ("kill_promotes",), "mindbender_reach": ("mindbender_reach",)}
DEFAULTS = {"hanging_stuck": 0.0, "giant_progress": 0.0, "giant_missed": 0.0, "monument_level3": 0.0,
            "monument_giant": 0.0, "monument_waste": 0.0, "kill_veteran_threat": 0.0, "safe_heal": 0.0,
            "kill_promotes": 0.0, "mindbender_reach": 0.0,
            # parameter (not a weight)
            "giant_near_pop": 3.0}
PARAMETERS = ("giant_near_pop",)
NON_NEGATIVE = tuple(DEFAULTS)


# --- settings ----------------------------------------------------------------------------------------------------

def parse_rules(raw) -> Tuple[str, ...]:
    """"" / "0" / None: none; "1" / "all": every rule; else a comma list of ALL_RULES names."""
    if raw is None or raw is False:
        return ()
    if raw is True:
        return ALL_RULES
    if isinstance(raw, (tuple, list, set, frozenset)):
        names = [str(r).strip().lower() for r in raw]
    else:
        key = str(raw).strip().lower()
        if key in ("", "0", "off", "none", "false"):
            return ()
        if key in ("1", "all", "on", "true"):
            return ALL_RULES
        names = [n.strip() for n in key.split(",") if n.strip()]
    bad = [n for n in names if n not in ALL_RULES]
    if bad:
        raise ValueError(f"{RULES_ENV_VAR}: unknown rule(s) {bad}; expected {list(ALL_RULES)}")
    return tuple(r for r in ALL_RULES if r in names)


def rules_from_env(environ=None) -> Tuple[str, ...]:
    environ = os.environ if environ is None else environ
    return parse_rules(environ.get(RULES_ENV_VAR, ""))


def rules_label(rules: Iterable[str]) -> str:
    return ",".join(rules)


def active(w) -> bool:
    return any(w.get(k) for names in TERM_WEIGHTS.values() for k in names)


# --- the view ----------------------------------------------------------------------------------------------------

def _planes(view):
    from tools import arena_bot as ab

    return ab, ab.planes(view)


def viewer(view) -> int:
    from tools import arena_bot as ab

    return int(ab._field(view, "scalar_fields", view.scalars, "viewer"))


def lighthouses_found(view) -> int:
    """How many of the four map corners (each holds a lighthouse) the viewer has explored."""
    _, p = _planes(view)
    s = p.size
    return int(sum(int(p["explored"][x, y]) == 1 for x, y in ((0, 0), (0, s - 1), (s - 1, 0), (s - 1, s - 1))))


def level_threshold(level: int) -> int:
    """Total population at which a city reaches `level` (level 2 at 2, 3 at 5, 4 at 9, 5 at 14, 6 at 20)."""
    level = max(1, int(level))
    return (level - 1) * (level + 2) // 2


def progress(city: dict) -> int:
    """Population toward the next level (the engine's city_progress) from a combat-state city record."""
    return max(0, int(city.get("population", 0)) - level_threshold(int(city.get("level", 1))))


# --- masks -------------------------------------------------------------------------------------------------------

def forbidden(view, legal: List[dict], rules: Iterable[str]) -> np.ndarray:
    """Per translated legal action: True where a rule forbids it (see the module docstring). END_TURN never; if every
    action would be forbidden, none is."""
    rules = tuple(rules)
    out = np.zeros(len(legal), dtype=bool)
    if not rules or not legal:
        return out
    if "explorer" in rules and any(a.get("type") == "LEVEL_UP" and a.get("levelup_choice") == "EXPLORER"
                                   for a in legal):
        if view is not None and lighthouses_found(view) >= 4:
            for i, a in enumerate(legal):
                if a.get("type") == "LEVEL_UP" and a.get("levelup_choice") == "EXPLORER":
                    out[i] = True
    attacks = [i for i, a in enumerate(legal) if a.get("type") == "ATTACK"]
    if attacks and "no_suicide" in rules:
        for i in attacks:
            a = legal[i]
            if a.get("attack_attacker_dies") and not a.get("attack_kills"):
                out[i] = True
    decided: set = set()
    if attacks and "veteran" in rules and view is not None:
        decided = _veteran_order(view, legal, attacks, out)
    if attacks and "attack_order" in rules:
        by_target: Dict[tuple, List[int]] = {}
        for i in attacks:
            if out[i]:
                continue
            a = legal[i]
            by_target.setdefault((a.get("target_x"), a.get("target_y")), []).append(i)
        for target, rows in by_target.items():
            if target in decided:
                continue
            if len(rows) < 2:
                continue
            kills = [i for i in rows if legal[i].get("attack_kills")]
            if kills:
                keep = set(kills)
            else:
                best = max(int(legal[i].get("attack_damage", 0) or 0) for i in rows)
                keep = {i for i in rows if int(legal[i].get("attack_damage", 0) or 0) >= best}
            for i in rows:
                if i not in keep:
                    out[i] = True
    for i, a in enumerate(legal):
        if a.get("type") == "END_TURN":
            out[i] = False
    if out.all():
        out[:] = False
    return out


BONUSES = (10, 15, 40)  # defence bonus in tenths: none, terrain / city, walls (tools/unit_safety)
NO_VETERAN_KINDS = frozenset((12,))  # the giant never becomes a veteran


def near_veteran(view, x, y) -> bool:
    """Our unit at (x, y) is one kill from a veteran: 2 kills (3 make a veteran), not a veteran yet, a kind that can become one."""
    _, p = _planes(view)
    return (int(p["unit_kills"][x, y]) == 2 and int(p["unit_veteran"][x, y]) != 1
            and int(p["unit_kind"][x, y]) not in NO_VETERAN_KINDS)


def _unit(view, x, y):
    from tools import arena_bot as ab
    _, p = _planes(view)
    return int(p["unit_kind"][x, y]), int(p["unit_health"][x, y]), ab.max_health(view, p, x, y)


def defence_bonus(view, attack_action) -> Optional[int]:
    """The target's defence bonus, recovered from the engine's preview of one non-killing attack on it: the bonus
    for which the battle formula gives the preview's damage (None if no bonus or more than one fits)."""
    from tools.unit_safety import attack_damage

    if attack_action.get("attack_kills"):
        return None
    ak, ahp, amax = _unit(view, int(attack_action["src_x"]), int(attack_action["src_y"]))
    dk, dhp, dmax = _unit(view, int(attack_action["target_x"]), int(attack_action["target_y"]))
    fits = [b for b in BONUSES if attack_damage(ak, ahp, amax, dk, dhp, dmax, b) == int(attack_action.get(
        "attack_damage", -1))]
    return fits[0] if len(fits) == 1 else None


def _veteran_order(view, legal, attacks, out):
    """Item 8: the kill goes to a unit one kill from a veteran. Per target: if a near-veteran attack kills it, only
    those stay legal. Else, if some other attack leaves the target where a near-veteran's next hit kills it (the
    engine's preview damage, then the battle formula at the lowered health, the bonus recovered from a preview),
    only the strongest such softening attacks stay legal: the near-veteran attacks after them. Returns the targets it
    decided (attack_order leaves them alone)."""
    from tools.unit_safety import attack_damage

    decided = set()
    by_target: Dict[tuple, List[int]] = {}
    for i in attacks:
        if not out[i]:
            a = legal[i]
            by_target.setdefault((a.get("target_x"), a.get("target_y")), []).append(i)
    for (tx, ty), rows in by_target.items():
        vets = [i for i in rows if near_veteran(view, int(legal[i]["src_x"]), int(legal[i]["src_y"]))]
        if not vets or len(rows) < 2:
            continue
        vet_kills = [i for i in vets if legal[i].get("attack_kills")]
        if vet_kills:
            for i in rows:
                out[i] = i not in vet_kills
            decided.add((tx, ty))
            continue
        bonus = next((b for b in (defence_bonus(view, legal[i]) for i in rows) if b is not None), None)
        if bonus is None:
            continue
        dk, dhp, dmax = _unit(view, int(tx), int(ty))
        soften = []
        for i in rows:
            if i in vets or legal[i].get("attack_kills"):
                continue
            left = dhp - int(legal[i].get("attack_damage", 0) or 0)
            if left <= 0:
                continue
            if any(attack_damage(*_unit(view, int(legal[v]["src_x"]), int(legal[v]["src_y"])), dk, left, dmax,
                                 bonus) >= left for v in vets):
                soften.append(i)
        if not soften:
            continue
        best = max(int(legal[i].get("attack_damage", 0) or 0) for i in soften)
        keep = {i for i in soften if int(legal[i].get("attack_damage", 0) or 0) >= best}
        for i in rows:
            out[i] = i not in keep
        decided.add((tx, ty))
    return decided


def forbidden_by_rule(view, legal: List[dict], rules: Iterable[str]) -> Dict[str, int]:
    """How many legal actions each rule alone forbids here (stats)."""
    return {r: int(forbidden(view, legal, (r,)).sum()) for r in rules}


def filter_encoded(enc, legal: List[dict], forbid: np.ndarray):
    """The polybots_env.Encoded with the forbidden actions' slots removed. The valid slots stay a prefix (the ragged
    trainer requires it, batched/scheduler.slot_legal): allowed slots in their order, then zero padding."""
    if forbid is None or not np.asarray(forbid).any():
        return enc
    ids, valid, feats = np.asarray(enc.ids), np.asarray(enc.valid, dtype=bool), np.asarray(enc.feats)
    keep_slots = []
    for slot in np.flatnonzero(valid):
        raw = enc.id_to_raw.get(int(ids[slot]))
        if raw is None or not forbid[int(raw)]:
            keep_slots.append(int(slot))
    if not keep_slots:
        return enc
    n, width = len(keep_slots), len(valid)
    new_ids = np.zeros_like(ids)
    new_valid = np.zeros_like(valid)
    new_feats = np.zeros_like(feats)
    new_ids[:n] = ids[keep_slots]
    new_valid[:n] = True
    if feats.ndim >= 1 and len(feats) == width:
        new_feats[:n] = feats[keep_slots]
    kept = {int(g) for g in new_ids[:n]}
    id_to_raw = {g: r for g, r in enc.id_to_raw.items() if int(g) in kept}
    return enc._replace(ids=new_ids, valid=new_valid, feats=new_feats, id_to_raw=id_to_raw)


# --- exact attack arithmetic (the engine's battle formula, tools/unit_safety.attack_damage) -----------------------

def kill_plan(attackers: List[Tuple[int, int, int]], def_kind: int, def_hp: int, def_max: int,
              bonus: int) -> Optional[List[int]]:
    """Which of `attackers` ((kind, hp, max_hp) each, one attack each) kill the defender this turn, in the order they
    attack: the strongest hit first (the defender's health falls after each, which lowers its defence), and the
    weakest attacker that finishes it once one can; as indices into `attackers`. None if all of them together
    cannot. Exact: polybots-engine combat.rs
    `battle` (tools/unit_safety.attack_damage); retaliation never changes the attacks after it."""
    from tools.unit_safety import attack_damage

    left = int(def_hp)
    order: List[int] = []
    pool = list(range(len(attackers)))
    while pool and left > 0:
        hits = [attack_damage(attackers[i][0], attackers[i][1], attackers[i][2], def_kind, left, def_max, bonus)
                for i in pool]
        # the hit that kills if one does (cheapest: the weakest such), else the strongest
        killers = [j for j, h in enumerate(hits) if h >= left]
        j = min(killers, key=lambda j: hits[j]) if killers else int(np.argmax(hits))
        if hits[j] <= 0:
            return None
        left -= hits[j]
        order.append(pool.pop(j))
    return order if left <= 0 else None


def own_city_state(view) -> dict:
    """{"cities": [...]} of the viewer's own cities as combat-state records (id, tribe 0, x, y, level, population)."""
    ab, p = _planes(view)
    me = viewer(view)
    out = []
    for x, y in zip(*np.nonzero(ab.city_grid_mask(p) & (p["owner"] == me))):
        x, y = int(x), int(y)
        out.append({"id": ab.city_id_at(x, y, p.size), "tribe": 0, "x": x, "y": y,
                    "level": max(1, int(p["improvement_level"][x, y])),
                    "population": max(0, int(p["city_population"][x, y]))})
    return {"cities": out}


def raw_action(turn, index: int, kind: str) -> dict:
    """The few translated-action fields RuleStats reads, from an arena move (tools/coach_metrics: no translation)."""
    ab, p = _planes(turn)
    mv = np.asarray(turn.moves)[int(index)]
    cols = list(turn.names["move_fields"])
    src, dst, option = int(mv[cols.index("source")]), int(mv[cols.index("target")]), int(mv[cols.index("option")])
    if kind == "EndTurn":
        return {"type": "END_TURN"}
    if kind == "CityReward":
        return {"type": "LEVEL_UP", "levelup_choice": ab.REWARD_TO_OURS.get(option)}
    if kind == "Attack" and src >= 0 and dst >= 0:
        sx, sy = p.xy(src)
        if int(p["unit_kind"][sx, sy]) == ab.UNIT_MIND_BENDER:
            return {"type": "CONVERT"}
        prev = np.asarray(getattr(turn, "previews", ()))
        flags = int(prev[int(index)][3]) if len(prev) > int(index) else 0
        kills = bool(flags & ab.PREVIEW_KILLS)
        dies = bool(flags & ab.PREVIEW_RETALIATION) and not kills and bool(flags & ab.PREVIEW_ATTACKER_DIES)
        tx, ty = p.xy(dst)
        return {"type": "ATTACK", "attack_kills": kills, "attack_attacker_dies": dies, "target_x": tx, "target_y": ty,
                "src_x": sx, "src_y": sy}
    if kind == "Move" and src >= 0 and dst >= 0:
        (sx, sy), (tx, ty) = p.xy(src), p.xy(dst)
        return {"type": "MOVE", "src_x": sx, "src_y": sy, "target_x": tx, "target_y": ty}
    if kind == "Promote" and src >= 0:
        sx, sy = p.xy(src)
        return {"type": "MAKE_VETERAN", "src_x": sx, "src_y": sy}
    if kind == "Build" and dst >= 0 and option in MONUMENT_IMPROVEMENTS:
        tx, ty = p.xy(dst)
        r = int(p["ruling_city"][tx, ty])
        cx, cy = p.xy(r) if r >= 0 else (tx, ty)
        return {"type": "BUILD", "building_type": ab.MONUMENT_TO_BUILDING[option], "city_x": cx, "city_y": cy}
    return {"type": kind}


# --- reward terms ------------------------------------------------------------------------------------------------

def _cities(state, me) -> Dict[int, dict]:
    return {int(c["id"]): c for c in (state or {}).get("cities", []) if int(c["tribe"]) == int(me)}


def hanging_stuck(turn_start, end_of_turn, me=0) -> float:
    """Progress (population) of own cities that hung over the whole turn: same level, progress > 0 at both ends."""
    start = _cities(turn_start, me)
    total = 0
    for cid, c in _cities(end_of_turn, me).items():
        s = start.get(cid)
        if s is None or int(s["level"]) != int(c["level"]):
            continue
        if progress(s) > 0 and progress(c) > 0:
            total += progress(c)
    return float(total)


def hanging_cities(state, me=0) -> int:
    """Own cities with progress toward a level-up (stats)."""
    return int(sum(progress(c) > 0 for c in _cities(state, me).values()))


def giant_population(city: dict) -> int:
    return max(0, int(city.get("population", 0)) - LEVEL4_POPULATION)


def giant_progress(turn_start, end_of_turn, me=0) -> float:
    start = _cities(turn_start, me)
    return float(sum(max(0, giant_population(c) - giant_population(start[cid]))
                     for cid, c in _cities(end_of_turn, me).items() if cid in start))


def near_giant_cities(state, near_pop: float, me=0) -> List[Tuple[int, int]]:
    out = []
    for c in _cities(state, me).values():
        level = int(c["level"])
        if level < 4:
            continue
        short = level_threshold(level + 1) - int(c["population"])
        if short <= near_pop:
            out.append((int(c["x"]), int(c["y"])))
    return out


def giant_action_left(state, legal, view, near_pop: float, owned_techs: Optional[set] = None, me=0) -> bool:
    """A population action for a city close to a giant is still legal, or a tech that unlocks one on an unused
    resource of its territory is offered."""
    near = set(near_giant_cities(state, near_pop, me))
    if not near:
        return False
    for a in legal or []:
        t = a.get("type")
        if t in ("BUILD", "RESOURCE_GATHERING") and (a.get("city_x"), a.get("city_y")) in near:
            if t == "RESOURCE_GATHERING" or str(a.get("building_type")) in POP_BUILDINGS:
                return True
    offered = {str(a.get("tech_type")) for a in legal or [] if a.get("type") == "RESEARCH_TECH"}
    offered &= set(TECH_UNLOCKS)
    if not offered or view is None:
        return False
    ab, p = _planes(view)
    ruling = p["ruling_city"]
    names = {v: k for k, v in ab.RESOURCE_TO_OURS.items()}
    for x, y in near:
        territory = ruling == (y * p.size + x)
        free = territory & (p["improvement"] <= 0)
        for tech in offered:
            what = TECH_UNLOCKS[tech]
            if what == "FOREST":
                hit = free & (p["terrain"] == FOREST_TERRAIN)
            elif what in names:
                hit = free & (p["resource"] == names[what])
            else:
                continue
            if hit.any():
                return True
    return False


def levels_reached(pre, post, x, y, me=0) -> List[int]:
    """Levels the own city at (x, y) reached between two states."""
    def find(state):
        return next((c for c in (state or {}).get("cities", [])
                     if int(c["tribe"]) == int(me) and int(c["x"]) == int(x) and int(c["y"]) == int(y)), None)
    a, b = find(pre), find(post)
    if a is None or b is None:
        return []
    return list(range(int(a["level"]) + 1, int(b["level"]) + 1))


def monument_value(w, levels: List[int]) -> float:
    if not levels:
        return -w.get("monument_waste", 0.0)
    return float(sum(w.get("monument_level3", 0.0) * (lv == 3) + w.get("monument_giant", 0.0) * (lv >= 5)
                     for lv in levels))


def is_monument(action) -> bool:
    return action.get("type") == "BUILD" and str(action.get("building_type")) in MONUMENT_NAMES


def veteran_threat(view, x, y) -> bool:
    """The enemy unit at (x, y) has 2+ kills and is not a veteran yet."""
    _, p = _planes(view)
    return int(p["unit_kills"][x, y]) >= 2 and int(p["unit_veteran"][x, y]) != 1


HEAL_OWN, HEAL_OTHER = 4, 2  # engine_fast, measured: a unit that neither moves nor attacks heals at its turn's end


def safe_healers(view) -> List[Tuple[int, int, int]]:
    """Item 7: (x, y, health it will heal) of our damaged units that have neither moved nor attacked this turn and that
    no visible enemy can reach next turn (tools/unit_safety threat map: movement, terrain, roads, zone of control;
    an enemy warrior reaches 2 tiles, 3 on roads), or that the enemy has better targets for (`_covered_by_siege`): they heal at the turn's end, 4 in our
    territory, 2 elsewhere (engine_fast, measured on dev seeds 5001-5040; the Recover action heals the same)."""
    from tools import arena_bot as ab
    from tools import unit_safety

    _, p = _planes(view)
    me = viewer(view)
    hurt = [(int(x), int(y)) for x, y in np.argwhere((p["unit_kind"] > 0) & (p["unit_owner"] == me))
            if int(p["unit_health"][x, y]) < ab.max_health(view, p, int(x), int(y))
            and int(p["unit_moved"][x, y]) != 1 and int(p["unit_attacked"][x, y]) != 1]
    if not hurt:
        return []
    threat = unit_safety.threat_map(view)
    out = []
    for x, y in hurt:
        if threat.threatened(x, y) and not _covered_by_siege(view, p, me, threat, x, y):
            continue
        heal = HEAL_OWN if int(p["owner"][x, y]) == me else HEAL_OTHER
        out.append((x, y, min(heal, ab.max_health(view, p, x, y) - int(p["unit_health"][x, y]))))
    return out


def forfeited_heal(view, action: dict) -> int:
    """Item 7, priced when the choice is made: the health a MOVE gives up by taking a damaged unit off a tile where it
    would heal safely (`safe_healers`). The policy moved every unit every turn (econ12 on dev seeds: all 443 of our
    units at END_TURN had moved, 103 of them damaged), so the END_TURN pay for idle healers never fired and taught
    nothing. A move onto an enemy or neutral city or village (a capture next turn) gives up nothing."""
    from tools import arena_bot as ab

    if view is None or action.get("type") != "MOVE" or action.get("src_x") is None:
        return 0
    sx, sy = int(action["src_x"]), int(action["src_y"])
    _, p = _planes(view)
    me = viewer(view)
    if int(p["unit_owner"][sx, sy]) != me or int(p["unit_moved"][sx, sy]) == 1 or int(p["unit_attacked"][sx, sy]) == 1 \
            or int(p["unit_health"][sx, sy]) >= ab.max_health(view, p, sx, sy):
        return 0
    tx, ty = action.get("target_x"), action.get("target_y")
    if tx is not None and int(p["improvement"][int(tx), int(ty)]) == ab.IMPROVEMENT_CITY \
            and int(p["owner"][int(tx), int(ty)]) != me:
        return 0
    return next((h for x, y, h in safe_healers(view) if (x, y) == (sx, sy)), 0)


def _covered_by_siege(view, p, me, threat, x, y) -> bool:
    """Devin's third case: the enemy has a higher priority than this damaged unit. It cannot kill the unit next turn,
    and every enemy unit that can reach it can also reach one of our units sieging (standing on an enemy city or a
    village, which it captures next turn)."""
    from tools import arena_bot as ab
    from tools import unit_safety

    unit = SimpleNamespace(x=x, y=y, kind=int(p["unit_kind"][x, y]), hp=int(p["unit_health"][x, y]),
                           max_hp=ab.max_health(view, p, x, y))
    if unit_safety.lethal_for(unit, threat):
        return False
    siege = [(int(sx), int(sy)) for sx, sy in np.argwhere((p["unit_kind"] > 0) & (p["unit_owner"] == me)
                                                          & (p["improvement"] == ab.IMPROVEMENT_CITY)
                                                          & (p["owner"] != me))]
    if not siege:
        return False
    cover = getattr(threat, "cover", None)
    if cover is None:
        return False
    for k in range(len(threat.attackers)):
        if cover[k, x, y] and not any(cover[k, sx, sy] for sx, sy in siege):
            return False
    return True


def in_mindbender_reach(view) -> List[Tuple[int, int]]:
    """Item 9: our units a visible enemy mind bender can convert next turn. engine_fast's mind bender has no dash
    (measured: after a Move it is never offered a convert, 2385 times next to an enemy on dev seeds 5001-5100), so
    next turn it converts only from the tile it stands on, range 1: our units on the 8 tiles around it. A mind
    bender killed this turn is gone from the view and threatens nothing."""
    from tools import arena_bot as ab

    _, p = _planes(view)
    me = viewer(view)
    owner, kind = p["unit_owner"], p["unit_kind"]
    benders = np.argwhere((kind == ab.UNIT_MIND_BENDER) & (owner > 0) & (owner != me))
    if not len(benders):
        return []
    out = set()
    for bx, by in benders:
        for x in range(max(0, bx - 1), min(p.size, bx + 2)):
            for y in range(max(0, by - 1), min(p.size, by + 2)):
                if int(kind[x, y]) > 0 and int(owner[x, y]) == me:
                    out.add((int(x), int(y)))
    return sorted(out)


def event_rewards(w, pre, post, action, action_type, legal, view, turn_start_state, start_obs=None, me=0) -> dict:
    """This module's reward terms for one learner step (only the terms that are on; 0.0 when on but not fired)."""
    out = {t: 0.0 for t in TERMS if any(w.get(k) for k in TERM_WEIGHTS[t])}
    if not out:
        return out
    end = action_type == "END_TURN"
    if end and turn_start_state is not None and pre is not None:
        if "hanging_stuck" in out:
            out["hanging_stuck"] = -w["hanging_stuck"] * hanging_stuck(turn_start_state, pre, me)
        if "giant_progress" in out:
            out["giant_progress"] = w["giant_progress"] * giant_progress(turn_start_state, pre, me)
    if end and "giant_missed" in out and pre is not None:
        if giant_action_left(pre, legal, view, w.get("giant_near_pop", 3.0), me=me):
            out["giant_missed"] = -w["giant_missed"]
    if "monument_placement" in out and is_monument(action) and post is not None:
        out["monument_placement"] = monument_value(
            w, levels_reached(pre, post, action.get("city_x"), action.get("city_y"), me))
    if "kill_veteran_threat" in out and action_type == "ATTACK" and action.get("attack_kills") and view is not None:
        x, y = action.get("target_x"), action.get("target_y")
        if x is not None and veteran_threat(view, int(x), int(y)):
            out["kill_veteran_threat"] = w["kill_veteran_threat"]
    if "safe_heal" in out and end and view is not None:
        out["safe_heal"] = w["safe_heal"] * float(sum(h for _, _, h in safe_healers(view)))
    elif "safe_heal" in out and action_type == "MOVE":
        out["safe_heal"] = -w["safe_heal"] * float(forfeited_heal(view, action))
    if "kill_promotes" in out and action_type == "ATTACK" and action.get("attack_kills") and view is not None \
            and action.get("src_x") is not None and near_veteran(view, int(action["src_x"]), int(action["src_y"])):
        out["kill_promotes"] = w["kill_promotes"]
    if "mindbender_reach" in out and end and view is not None:
        out["mindbender_reach"] = -w["mindbender_reach"] * float(len(in_mindbender_reach(view)))
    return out


# --- per-game stats ----------------------------------------------------------------------------------------------

STAT_FIELDS = ("explorers_after_lighthouses", "explorers_taken", "hanging_city_turns", "hanging_stuck_turns",
               "monuments_built", "monument_level3", "monument_giant", "monument_no_level", "suicide_attacks",
               "veteran_threat_kills", "idle_heal_units", "promoting_kills", "promotions",
               "promotions_RIDER", "promotions_WARRIOR", "promotions_other", "mindbender_reach_units",
               "units_converted", "heal_forfeit_moves")


class RuleStats:
    """One game's per-item stats from the learner's decisions. Feed `on_action(view, action, pre, post,
    turn_start)` with each learner decision (translated action, the decision-time view, the combat states before
    and after, the state at our turn's start)."""

    def __init__(self):
        self.v = {k: 0 for k in STAT_FIELDS}
        self.vetoes: Dict[str, int] = {}
        self._own_at_end = None  # {tile: kind} of our units at our last END_TURN (conversions found next turn)

    def _resolve_conversions(self, view):
        """Our next turn has begun: an own unit next to an enemy mind bender at END_TURN whose tile now holds an
        enemy unit of the same kind was converted (our units do not move in the opponent's turn)."""
        if self._own_at_end is None or view is None:
            return
        _, p = _planes(view)
        me = viewer(view)
        for (x, y), k in self._own_at_end.items():
            o = int(p["unit_owner"][x, y])
            if o > 0 and o != me and int(p["unit_kind"][x, y]) == k:
                self.v["units_converted"] += 1
        self._own_at_end = None

    def on_action(self, view, action: dict, pre=None, post=None, turn_start=None, me=0):
        t = action.get("type")
        if t != "END_TURN":
            self._resolve_conversions(view)
        if t == "LEVEL_UP" and action.get("levelup_choice") == "EXPLORER":
            self.v["explorers_taken"] += 1
            if view is not None and lighthouses_found(view) >= 4:
                self.v["explorers_after_lighthouses"] += 1
        elif t == "ATTACK":
            if action.get("attack_attacker_dies") and not action.get("attack_kills"):
                self.v["suicide_attacks"] += 1
            if action.get("attack_kills") and view is not None and action.get("target_x") is not None \
                    and veteran_threat(view, int(action["target_x"]), int(action["target_y"])):
                self.v["veteran_threat_kills"] += 1
            if action.get("attack_kills") and view is not None and action.get("src_x") is not None \
                    and near_veteran(view, int(action["src_x"]), int(action["src_y"])):
                self.v["promoting_kills"] += 1
        elif t == "MOVE":
            if forfeited_heal(view, action) > 0:
                self.v["heal_forfeit_moves"] += 1
        elif t == "MAKE_VETERAN":
            self.v["promotions"] += 1
            kind = None
            if view is not None and action.get("src_x") is not None:
                from tools import arena_bot as ab
                kind = ab.UNIT_TO_OURS.get(_unit(view, int(action["src_x"]), int(action["src_y"]))[0])
            self.v["promotions_" + (kind if kind in ("RIDER", "WARRIOR") else "other")] += 1
        elif is_monument(action):
            self.v["monuments_built"] += 1
            if post is not None:
                self.monument_result(levels_reached(pre, post, action.get("city_x"), action.get("city_y"), me))
        elif t == "END_TURN" and pre is not None:
            self._resolve_conversions(view)
            if view is not None:
                self.v["idle_heal_units"] += len(safe_healers(view))
                reach = in_mindbender_reach(view)
                self.v["mindbender_reach_units"] += len(reach)
                # only units a mind bender could convert: a same-kind enemy that kills our unit moves onto its tile,
                # which a check of every own unit counted as a conversion
                _, p = _planes(view)
                self._own_at_end = {(x, y): int(p["unit_kind"][x, y]) for x, y in reach}
            self.v["hanging_city_turns"] += hanging_cities(pre, me)
            if turn_start is not None:
                start = _cities(turn_start, me)
                self.v["hanging_stuck_turns"] += int(sum(
                    1 for cid, c in _cities(pre, me).items() if cid in start and int(start[cid]["level"]) ==
                    int(c["level"]) and progress(start[cid]) > 0 and progress(c) > 0))

    def monument_result(self, levels: List[int]):
        """The levels a monument's city reached (its population)."""
        self.v["monument_level3"] += int(3 in levels)
        self.v["monument_giant"] += sum(1 for x in levels if x >= 5)
        self.v["monument_no_level"] += int(not levels)

    def add_vetoes(self, counts: Dict[str, int]):
        for k, v in counts.items():
            self.vetoes[k] = self.vetoes.get(k, 0) + int(v)

    def end_info(self) -> dict:
        out = {f"combat_end_raw_{k}": float(v) for k, v in self.v.items()}
        out.update({f"combat_end_raw_rule_forbidden_{k}": float(v) for k, v in self.vetoes.items()})
        return out
