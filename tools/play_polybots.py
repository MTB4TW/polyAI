#!/usr/bin/env python
"""Play a polybots-engine (real Polytopia rules) game in the browser against a trained checkpoint.

    python tools/play_polybots.py [--model-path runs/play/allfeat_1m/model_checkpoint_1000000.cleanrl_model]
                                  [--port 8766] [--host 127.0.0.1] [--record-dir outputs/human_games_polybots]
    # then open http://127.0.0.1:8766

The game is set up as tools/evaluate_polybots.py sets up an evaluation game:
- 11x11 Drylands (map preset 1), might mode (win by taking the other capital), each side plays at most the
  checkpoint's turn horizon (20 turns); the agent ends its turn after 200 decisions in one turn;
- the checkpoint is loaded from its sidecar (.action_interface.json) exactly as the evaluator loads it
  (clear_training_only_environment, read_checkpoint_metadata, start_tribes_wrapper(meta=...), PolicySeat), and
  plays its highest-logit action ("argmax", the evaluator's default) or samples ("sample");
- engine_fast plays with the rules it carries: no rule file is passed or read.

Fairness: everything the page receives during a game comes from the human's own fogged view (the engine's view of
the human's seat). The agent's view, its legal moves, its stars and techs are never sent. The agent's turn is
reported only as far as the human can see it (moves touching tiles the human has explored and units the human's
view shows); everything else is counted as "out of sight". Once the game is over the full board is revealed.

Map seeds: random in 40000-49999 by default. Seeds 101-600, 1001-1360 and 20000-29999 are held out and refused.

Records: every finished game is written to --record-dir as JSON (seed, tribes, seats, checkpoint SHA-256, every
move of both sides in order with its kind, and the outcome).

Endpoints (JSON): GET / (the page), GET /api/state, POST /api/new {seat: 1|2 (1 moves first), human_tribe,
agent_tribe, seed?, policy: argmax|sample}, POST /api/move {index, version}, POST /api/end_turn {version}.
`version` is the state's "version" the move list came from (required; it rises across games, so a move from a stale
page or an old game is refused). POSTs must be Content-Type: application/json from the page's own origin, and the Host
header must be the address the server listens on (127.0.0.1 / localhost).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # keep the CPU light (a training run may share this machine)
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, List, Optional  # noqa: E402
from urllib.parse import urlparse  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from tools import arena_bot as ab  # noqa: E402

RECORD_VERSION = "human_game_polybots_v1"
LIGHTHOUSE = 47  # improvement id (tools/arena_bot.py source names)
DEFAULT_MODEL = REPO_ROOT / "runs/play/allfeat_1m/model_checkpoint_1000000.cleanrl_model"
F3_FOG_CRITIC = Path(os.environ.get("F3_FOG_CRITIC", str(REPO_ROOT / "runs/init/b0/fog_critic_artifact/fog_critic_oumaji_s1.pt")))
MAP_PRESET = 1  # drylands
BOARD_SIZE = 11
ACTION_LIMIT = 3000  # engine decisions (both seats) before the engine truncates a game, as in evaluation
MAX_DECISIONS_PER_TURN = 200  # the agent ends its turn after this many decisions in one turn (evaluation's cap)
FORBIDDEN_SEEDS = (range(101, 601), range(1001, 1361), range(20000, 30000))  # held out: never played here
DEFAULT_SEEDS = range(40000, 50000)

# --- names for the engine's ids (tools/arena_bot's tables, extended with the ids those tables leave out) ---------

TRIBE_NAMES = {2: "Ai-Mo", 4: "Bardur", 6: "Hoodrick", 7: "Imperius", 8: "Kickoo", 9: "Luxidoor", 10: "Oumaji",
               11: "Quetzali", 12: "Vengir", 13: "Xin-xi", 14: "Yadakk", 15: "Zebasi"}
TRIBE_CHOICES = sorted(TRIBE_NAMES, key=lambda t: (t not in (7, 13, 10), TRIBE_NAMES[t]))  # trained-on first
TERRAIN_NAMES = {1: "Water", 2: "Ocean", 3: "Field", 4: "Mountain", 5: "Forest", 6: "Ice", 7: "Wetland",
                 8: "Mangrove"}
RESOURCE_NAMES = {1: "Wild animal", 2: "Crop", 3: "Fish", 4: "Whale", 5: "Metal", 6: "Fruit", 7: "Spores",
                  8: "Starfish", 9: "Aquacrop"}
_UNIT_EXTRA = {1: "Scout", 40: "Pirate", 43: "Raft", 45: "Juggernaut"}  # 43: attack 0, defence 1 (ab.UNIT_STATS)
UNIT_NAMES = {**{k: v.replace("_", " ").title().replace("Swordman", "Swordsman").replace("Superunit", "Giant")
                 .replace("Mind Bender", "Mind bender") for k, v in ab.UNIT_TO_OURS.items()}, **_UNIT_EXTRA}
UNIT_LETTERS = {2: "W", 3: "R", 4: "K", 5: "D", 8: "C", 9: "A", 10: "M", 11: "S", 12: "G", 37: "Dg", 38: "Ck",
                1: "Sc", 40: "P", 43: "T", 45: "J"}
_BUILDING_NAMES = {"PORT": "Port", "MINE": "Mine", "FORGE": "Forge", "FARM": "Farm", "WINDMILL": "Windmill",
                   "CUSTOMS_HOUSE": "Market", "LUMBER_HUT": "Lumber hut", "SAWMILL": "Sawmill", "TEMPLE": "Temple",
                   "WATER_TEMPLE": "Water temple", "FOREST_TEMPLE": "Forest temple",
                   "MOUNTAIN_TEMPLE": "Mountain temple"}
IMPROVEMENT_NAMES = {ab.IMPROVEMENT_CITY: "City", ab.IMPROVEMENT_RUIN: "Ruin", ab.IMPROVEMENT_ROAD: "Road",
                     ab.IMPROVEMENT_BURN_FOREST: "Burn forest", 7: "Fishing", 9: "Hunting", 10: "Clear forest",
                     14: "Grow forest", 15: "Harvest fruit", 34: "Ice bank", 37: "Fungi", 47: "Lighthouse",
                     48: "Bridge",
                     **{k: _BUILDING_NAMES[v] for k, v in ab.IMPROVEMENT_TO_BUILDING.items()},
                     **{k: "Monument" for k in range(23, 30)}}
TECH_NAMES = {0: "Basic", 25: "Free diving", 26: "Spearing", 44: "Ramming",
              **{k: v.replace("_", " ").capitalize() for k, v in ab.TECH_TO_OURS.items()}}
REWARD_NAMES = {k: v.replace("_", " ").capitalize().replace("Superunit", "Giant").replace("Pop growth",
                                                                                         "Population growth")
                for k, v in ab.REWARD_TO_OURS.items()}


def unit_name(kind: int) -> str:
    return UNIT_NAMES.get(int(kind), f"Unit #{int(kind)}")


def tech_name(tid: int) -> str:
    return TECH_NAMES.get(int(tid), f"Tech #{int(tid)}")


def improvement_name(iid: int) -> str:
    return IMPROVEMENT_NAMES.get(int(iid), f"Improvement #{int(iid)}")


def tribe_name(tid: int) -> str:
    return TRIBE_NAMES.get(int(tid), f"Tribe #{int(tid)}")


def whole_number(value, name: str, default=None) -> int:
    """A JSON whole number from the request (an int, or a float/str holding one); anything else is a ValueError
    (so the client gets 400, never 500). Booleans and fractions are refused, not converted."""
    if value is None or value == "":
        if default is None:
            raise ValueError(f"{name} is required")
        return int(default)
    if isinstance(value, bool):
        raise ValueError(f"{name} {value!r} is not a whole number")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    raise ValueError(f"{name} {value!r} is not a whole number")


def seed_problem(seed: int) -> Optional[str]:
    if seed < 1 or seed > 2**31 - 1:
        return f"seed {seed}: map seeds are 1 .. {2**31 - 1}"
    for r in FORBIDDEN_SEEDS:
        if seed in r:
            return f"seed {seed} is held out ({r.start}-{r.stop - 1}): pick another (default range 40000-49999)"
    return None


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- decoding one seat's view -------------------------------------------------------------------------------------

def xy(tile: int, size: int = BOARD_SIZE):
    return [int(tile) % size, int(tile) // size]


def fmt(tile: int, size: int = BOARD_SIZE) -> str:
    x, y = xy(tile, size)
    return f"({x},{y})"


def _known(value) -> Optional[int]:
    """A city number the viewer knows, or None (the engine sends -1 for what the viewer does not know)."""
    return int(value) if int(value) >= 0 else None


def view_tiles(view, finders: Optional[Dict[int, List[int]]] = None, full: bool = False) -> List[dict]:
    """Every tile of one seat's own view (row-major: tile = y * size + x), decoded to names.

    Unit cap: a city supports level + 1 units (the units whose home it is; the engine offers no Train at or over
    the cap). `units`/`cap` are given for the viewer's own cities only, or for every city when `full` (a merged
    view: the reveal after the game and the replay). `finders`: lighthouse tile -> seats that found it (in order),
    shown only on lighthouses this view has explored (from the engine state: the player's view planes do not
    carry it; the page shows who found a lighthouse once you have found it yourself, as asked)."""
    p = ab.planes(view)
    size = p.size
    viewer = int(view_scalars(view).get("viewer", -1)) if not full else -1
    homed: Dict[tuple, int] = {}  # (owner, home tile) -> units
    for ux in range(size):
        for uy in range(size):
            if int(p["unit_kind"][ux, uy]) > 0 and int(p["unit_home"][ux, uy]) >= 0:
                k = (int(p["unit_owner"][ux, uy]), int(p["unit_home"][ux, uy]))
                homed[k] = homed.get(k, 0) + 1
    out = []
    for tile in range(size * size):
        x, y = tile % size, tile // size
        if int(p["explored"][x, y]) != 1:
            out.append({"x": x, "y": y, "explored": False})
            continue
        terrain = int(p["terrain"][x, y])
        t = {"x": x, "y": y, "explored": True, "terrain": TERRAIN_NAMES.get(terrain, f"Terrain #{terrain}"),
             "terrain_id": terrain, "owner": max(0, int(p["owner"][x, y])), "road": int(p["road"][x, y]) > 0}
        res = int(p["resource"][x, y])
        if res > 0:
            t["resource"] = RESOURCE_NAMES.get(res, f"Resource #{res}")
        imp = int(p["improvement"][x, y])
        if imp > 0 and imp != ab.IMPROVEMENT_CITY:
            t["improvement"] = improvement_name(imp)
            if int(p["improvement_level"][x, y]) > 1:
                t["improvement_level"] = int(p["improvement_level"][x, y])
            if imp == LIGHTHOUSE and finders is not None:
                t["found_by"] = [int(f) for f in finders.get(tile, [])]
        if imp == ab.IMPROVEMENT_CITY:
            if ab.is_city(p, x, y):
                t["city"] = {"owner": int(p["owner"][x, y]), "level": int(p["improvement_level"][x, y]),
                             "population": _known(p["city_population"][x, y]),
                             "progress": _known(p["city_progress"][x, y]),
                             "wall": int(p["city_wall"][x, y]) > 0, "parks": max(0, int(p["city_parks"][x, y])),
                             "capital": int(p["capital_of"][x, y]) > 0,
                             "connected": int(p["city_connected"][x, y]) > 0}
                owner = int(p["owner"][x, y])
                if full or owner == viewer:
                    t["city"]["units"] = homed.get((owner, tile), 0)
                    t["city"]["cap"] = int(p["improvement_level"][x, y]) + 1
            else:
                t["village"] = True
        kind = int(p["unit_kind"][x, y])
        if kind > 0:
            t["unit"] = {"kind": unit_name(kind), "kind_id": kind, "letter": UNIT_LETTERS.get(kind, "?"),
                         "owner": int(p["unit_owner"][x, y]), "hp": int(p["unit_health"][x, y]),
                         "max_hp": int(ab.max_health(view, p, x, y)),
                         "veteran": int(p["unit_veteran"][x, y]) == 1, "moved": int(p["unit_moved"][x, y]) == 1,
                         "attacked": int(p["unit_attacked"][x, y]) == 1,
                         "kills": max(0, int(p["unit_kills"][x, y]))}
            home = int(p["unit_home"][x, y])
            if home >= 0 and (full or t["unit"]["owner"] == viewer):
                t["unit"]["home"] = [home % size, home // size]
        out.append(t)
    return out


def view_players(view) -> List[dict]:
    """The players this view knows (the engine fills a row once a player has been met)."""
    fields = list(view.names["player_fields"])
    rows = []
    for row in np.asarray(view.players).tolist():
        r = dict(zip(fields, (int(v) for v in row)))
        if r.get("seat", -1) <= 0:
            continue
        rows.append({"seat": r["seat"], "tribe": r["tribe"], "tribe_name": tribe_name(r["tribe"]),
                     "relation": r.get("relation", -1), "score": r.get("score", -1)})
    return rows


def view_scalars(view) -> dict:
    return {k: int(v) for k, v in zip(view.names["scalar_fields"], np.asarray(view.scalars).tolist())}


def view_techs(view) -> List[str]:
    return [tech_name(t) for t in np.asarray(view.tech).tolist() if int(t) >= 0]


def _city_label(p, tile: int, seat: int) -> str:
    x, y = tile % p.size, tile // p.size
    return ("Capital" if int(p["capital_of"][x, y]) == seat else "City") + f" {fmt(tile, p.size)}"


def move_label(turn, i: int) -> str:
    """A short description of legal move `i` of the mover's own turn, from the mover's own view."""
    p = ab.planes(turn)
    size = p.size
    cols = {n: k for k, n in enumerate(turn.names["move_fields"])}
    m = [int(v) for v in np.asarray(turn.moves[i]).tolist()]
    kind = pe.move_kind(turn, i)
    src, dst, opt, price = m[cols["source"]], m[cols["target"]], m[cols["option"]], m[cols["price"]]
    seat = int(view_scalars(turn).get("viewer", 0))
    cost = f" ({price}★)" if price > 0 else ""

    def unit_at(tile):
        if tile < 0:
            return "unit"
        k = int(p["unit_kind"][tile % size, tile // size])
        return unit_name(k) if k > 0 else "unit"

    if kind == "EndTurn":
        return "End turn"
    if kind == "Move":
        return f"Move {unit_at(src)} {fmt(src)}→{fmt(dst)}"
    if kind == "Attack":
        verb = "Convert" if int(p["unit_kind"][src % size, src // size]) == ab.UNIT_MIND_BENDER else "Attack"
        out = ab.attack_outcome(turn, p, i, tuple(xy(src)), tuple(xy(dst)))
        text = f"{verb} {unit_at(dst)} at {fmt(dst)} with {unit_at(src)} {fmt(src)}"
        if out and verb == "Attack":
            text += f": deals {out['attack_damage']}"
            text += " (kills)" if out.get("attack_kills") else ""
            text += f", takes {out['attack_retaliation']}" + (" (dies)" if out.get("attack_attacker_dies") else "")
        return text
    if kind == "Train":
        city = src if src >= 0 else dst
        return f"Train {unit_name(opt)} in {_city_label(p, city, seat)}{cost}"
    if kind == "Research":
        return f"Research {tech_name(opt)}{cost}"
    if kind == "Build":
        return f"Build {improvement_name(opt)} at {fmt(dst if dst >= 0 else src)}{cost}"
    if kind == "Capture":
        tile = dst if dst >= 0 else src
        what = "city" if ab.is_city(p, tile % size, tile // size) else "village"
        return f"Capture {what} {fmt(tile)} with {unit_at(src)}"
    if kind == "CityReward":
        tile = ab._reward_city_tile(turn, m)
        return f"{_city_label(p, tile, seat)} level-up reward: {REWARD_NAMES.get(opt, f'option {opt}')}"
    if kind in ("Recover", "Promote", "Disband", "HealOthers", "ExamineRuins", "Upgrade", "Boost", "Disembark",
                "Explode", "Decompose", "Swarm", "BreakIce", "FreezeArea", "ClearTileEffect"):
        verb = {"Recover": "Recover", "Promote": "Promote (veteran)", "Disband": "Disband", "HealOthers": "Heal others",
                "ExamineRuins": "Examine ruins with"}.get(kind, kind)
        text = f"{verb} {unit_at(src)} {fmt(src)}" if src >= 0 else kind
        if dst >= 0 and dst != src:
            text += f" → {fmt(dst)}"
        return text + cost
    if kind == "Destroy":
        return f"Destroy improvement at {fmt(dst if dst >= 0 else src)}"
    if kind == "PeaceTreaty":
        return "Offer a peace treaty"
    if kind == "PeaceRequestResponse":
        return "Accept peace" if opt == 1 else "Decline peace"
    if kind == "BreakPeace":
        return "Break peace"
    if kind == "EstablishEmbassy":
        return f"Establish embassy{cost}"
    if kind == "Resign":
        return "Resign"
    return f"{kind}" + (f" {fmt(src)}" if src >= 0 else "") + (f"→{fmt(dst)}" if dst >= 0 else "") + cost


def legal_moves(turn) -> List[dict]:
    cols = {n: k for k, n in enumerate(turn.names["move_fields"])}
    out = []
    for i, row in enumerate(np.asarray(turn.moves).tolist()):
        kind = pe.move_kind(turn, i)
        if kind == "EndMatch":
            continue
        src, dst = int(row[cols["source"]]), int(row[cols["target"]])
        if kind == "CityReward":  # the city tile is the move's target (polybots-engine src/menu.rs)
            src = ab._reward_city_tile(turn, row)
            dst = -1
        out.append({"index": i, "kind": kind, "source": xy(src) if src >= 0 else None,
                    "target": xy(dst) if dst >= 0 else None, "price": max(0, int(row[cols["price"]])),
                    "label": move_label(turn, i)})
    return out


# --- what the human sees of the agent's move ----------------------------------------------------------------------

def describe_agent_move(kind: str, row, names, before, after, agent: int) -> Optional[str]:
    """The agent's move as the human can see it, from the human's own view before (`before`) and after (`after`)
    the move; None when nothing of it is visible to the human."""
    cols = {n: k for k, n in enumerate(names["move_fields"])}
    src, dst, opt = int(row[cols["source"]]), int(row[cols["target"]]), int(row[cols["option"]])
    if kind == "CityReward":
        src, dst = int(dst if dst >= 0 else src), -1
    pb, pa = ab.planes(before), ab.planes(after)
    size = pb.size

    def explored(p, tile):
        return tile >= 0 and int(p["explored"][tile % size, tile // size]) == 1

    def agent_unit(p, tile):
        if tile < 0:
            return None
        x, y = tile % size, tile // size
        if int(p["explored"][x, y]) == 1 and int(p["unit_kind"][x, y]) > 0 and int(p["unit_owner"][x, y]) == agent:
            return unit_name(int(p["unit_kind"][x, y]))
        return None

    def unit_any(p, tile):
        x, y = tile % size, tile // size
        k = int(p["unit_kind"][x, y]) if int(p["explored"][x, y]) == 1 else -1
        return (unit_name(k), int(p["unit_owner"][x, y]), int(p["unit_health"][x, y])) if k > 0 else None

    if kind == "EndTurn":
        return "Agent ended its turn."
    if kind == "EndMatch":
        return "The match is over."
    if kind == "Move":
        u0, u1 = agent_unit(pb, src), agent_unit(pa, dst)
        if u0 and u1:
            return f"Agent's {u0} moved {fmt(src)}→{fmt(dst)}"
        if u0:
            return f"Agent's {u0} at {fmt(src)} moved out of sight"
        if u1:
            return f"Agent's {u1} moved into view at {fmt(dst)}"
        return None
    if kind == "Attack":
        if not (explored(pb, dst) or explored(pa, dst)):
            return None
        att = agent_unit(pb, src)
        tb, ta = unit_any(pb, dst), unit_any(pa, dst)
        if tb is None:
            return f"Agent's {att} at {fmt(src)} attacked {fmt(dst)}" if att else None
        whose = "your" if tb[1] != agent else "a"
        destroyed = ta is None or (ta[1] == agent and tb[1] != agent)
        if not att:  # the attacker is not in the human's view: report only the change on the human's tile
            return f"{whose.capitalize()} {tb[0]} at {fmt(dst)} " + ("was destroyed" if destroyed
                                                                    else f"lost HP {tb[2]}→{ta[2]}")
        result = "destroyed it" if destroyed else f"HP {tb[2]}→{ta[2]}"
        return f"Agent's {att} {fmt(src)} attacked {whose} {tb[0]} at {fmt(dst)}: {result}"
    if kind == "Train":
        city = src if src >= 0 else dst
        u = agent_unit(pa, city)
        return f"Agent trained a {u} at {fmt(city)}" if u else None
    if kind == "Build":
        tile = dst if dst >= 0 else src
        return f"Agent built {improvement_name(opt)} at {fmt(tile)}" if explored(pa, tile) else None
    if kind == "Destroy":
        tile = dst if dst >= 0 else src
        return f"Agent destroyed the improvement at {fmt(tile)}" if explored(pa, tile) else None
    if kind == "Capture":
        tile = dst if dst >= 0 else src
        if not explored(pa, tile):
            return None
        x, y = tile % size, tile // size
        if ab.is_city(pb, x, y):
            what = ("your capital" if int(pb["capital_of"][x, y]) > 0 and int(pb["owner"][x, y]) != agent
                    else "your city" if int(pb["owner"][x, y]) > 0 and int(pb["owner"][x, y]) != agent else "city")
        else:
            what = "village"
        return f"Agent captured {what if what.startswith('your') else 'the ' + what} at {fmt(tile)}"
    if kind == "CityReward":
        return f"Agent's city at {fmt(src)} levelled up" if explored(pa, src) else None
    if kind in ("Recover", "Promote", "Disband", "HealOthers", "ExamineRuins", "Upgrade", "Boost", "Disembark",
                "Explode", "Decompose", "Swarm"):
        u = agent_unit(pb, src) or agent_unit(pa, src)
        verb = {"Recover": "recovered", "Promote": "was promoted to veteran", "Disband": "was disbanded",
                "HealOthers": "healed nearby units", "ExamineRuins": "examined the ruins"}.get(kind, f"used {kind}")
        return f"Agent's {u} at {fmt(src)} {verb}" if u else None
    if kind == "PeaceTreaty":
        return "Agent offered a peace treaty"
    if kind == "PeaceRequestResponse":
        return "Agent answered your peace offer: " + ("accepted" if opt == 1 else "declined")
    if kind == "BreakPeace":
        return "Agent broke the peace"
    return None  # research, embassies and the rest: not visible to the human


# --- the server ---------------------------------------------------------------------------------------------------

class Session:
    """One game: the human in one seat, the checkpoint in the other."""

    def __init__(self, seed: int, human_seat: int, human_tribe: int, agent_tribe: int, policy: str):
        self.seed, self.human_seat, self.agent_seat = int(seed), int(human_seat), 3 - int(human_seat)
        self.human_tribe, self.agent_tribe, self.policy = int(human_tribe), int(agent_tribe), policy
        self.tribes = [self.human_tribe, self.agent_tribe] if self.human_seat == 1 else \
            [self.agent_tribe, self.human_tribe]
        self.moves: List[dict] = []  # every move of both seats, in order
        self.agent_log: List[str] = []  # what the human saw of the agent's last turn
        self.agent_hidden = 0  # moves of the agent's last turn the human could not see (never sent to the page)
        self.history: List[dict] = []  # per finished agent turn: {turn, lines}
        self.frames: List[dict] = []  # the full board after every move (both views merged), sent only after the game
        self.version = 0  # set by the server from a counter that keeps rising across games
        self.outcome: Optional[str] = None  # win / loss / timeout / stopped, from the human's side
        self.stop_reason = ""  # what the page is told when the game was stopped
        self.stop_detail = ""  # the full reason, for the record only (it may describe the agent's move)
        self.started = datetime.now(timezone.utc)
        self.record_path: Optional[str] = None
        self.agent_decisions_this_turn = 0
        self.agent_seconds = 0.0


class PlayServer:
    def __init__(self, model_path: Path, record_dir: Path, max_turns: Optional[int] = None):
        from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
        from tools.evaluate_combat import clear_training_only_environment, environment_settings

        self.model_path = model_path.resolve()
        if not self.model_path.exists():
            raise SystemExit(f"no checkpoint at {self.model_path}")
        sidecar = Path(str(self.model_path) + ".action_interface.json")
        if not sidecar.exists():
            raise SystemExit(f"the checkpoint's sidecar is missing: {sidecar}")
        self.sha = sha256_of(self.model_path)
        self.record_dir = record_dir
        # engine_fast plays with the rules it carries: never hand it (or the id tables) a rule file
        for key in (pe.RULES_ENV_VAR, pe.RULES_JSON_ENV_VAR):
            os.environ.pop(key, None)
        meta = read_checkpoint_metadata(str(self.model_path))
        rules, horizon, max_legal = environment_settings(meta, "polytopia_2_15", 20)
        self.max_turns = int(max_turns or horizon)
        self.removed = clear_training_only_environment(os.environ)
        os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
        self.ef = pe.import_engine()
        pe.use_rule_ids(None)  # no rule file: the adapter's ids (they match rules 124), as the evaluator
        self.encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=horizon,
                                                                 max_legal_actions=max_legal, meta=meta))
        try:
            import torch
            torch.set_num_threads(1)
        except Exception:  # noqa: BLE001
            pass
        self.snap = pe.load_snapshot(str(self.model_path), self.encoder)
        self.snap.deterministic = True
        self.seat_policy = pe.PolicySeat(self.encoder.copy(), self.snap.act)
        self.origin = pe.checkpoint_origin(meta, self.encoder.metadata(actor_mode=meta["actor_mode"],
                                                                       max_legal_actions=meta["max_legal_actions"]))
        self.environment_version = str(meta.get("phase1_environment_version", ""))
        from tools.search_polybots import RecordingGame
        self.game = RecordingGame(pe.make_batch(self.ef, BOARD_SIZE), self.ef)  # f3 forks by reset + replay
        self.f3 = None  # the f3 search seat, built on first use
        self.session: Optional[Session] = None
        self._version = 0  # rises with every change of any game: a move from an old game or tab never matches
        self._views: Dict[int, object] = {}  # each seat's last own view (kept for after the match has ended)
        self.lock = threading.Lock()
        self.port = 0
        self.allowed_hosts: Optional[set] = None  # Host headers accepted (None: any, when bound to all interfaces)
        self.page_path = REPO_ROOT / "tools/play_polybots.html"
        self.page_bytes()  # fail at start-up, not on the first visit, if the page is missing

    def _f3_seat(self):
        """Devin's f3 search (outputs/.../polybots_diag_worlds4_f2_twoply_vs_champion_dev2s1_20261203 config;
        f3eval/f3_cmd.txt): K=32 candidates from the policy, 4 worlds sampled from our own view, replies by the
        argmax champion, two-ply, fog critic mixed with the champion's value, terminal=critic, replay_missing=stop,
        replan_on=decisions. For an extras checkpoint tools/search_extras.py adds the memory / fog-critic handling.
        Sees only the agent's own view (OwnView); never the human's."""
        if self.f3 is not None:
            return self.f3
        import numpy as np
        from tools import search_polybots as sp
        from tools import search_champion_candidates as scc
        from tools import search_extras as sx
        if sx.checkpoint_reads_extra(self.model_path):
            sx.install()
        cls = scc.make_class(0, "mix", (-1.0, 1.0), None, ("units", "capital"))
        obs_dim = int(np.prod(self.encoder.observation_space.shape))
        snap = pe.load_snapshot(str(self.model_path), self.encoder)
        horizon = self.max_turns
        self.f3 = cls(snap, self.encoder, sp.load_critic(self.model_path, obs_dim), pe.load_combat_reward_weights(),
                      horizon, self.ef, BOARD_SIZE, None, 32, reply=True, max_turns=horizon,
                      fog_critic=sp.load_fog_critic(F3_FOG_CRITIC, obs_dim), reply_model="champion", worlds=4,
                      max_replans=8, world_agg="mean", terminal="critic", terminal_values=(100.0, -30.0),
                      replay_missing="stop", keep_argmax="never", replan_on="decisions", two_ply=True)
        print("f3 search seat ready", flush=True)
        return self.f3

    def page_bytes(self) -> bytes:
        return self.page_path.read_bytes()  # read per request: edits to the page show on reload

    # -- views ----------------------------------------------------------------------------------------------------

    def view_of(self, seat: int):
        """`seat`'s own view: the mover's turn or the other seat's view. Once the match has ended (EndMatch) the
        engine's views are empty, so each seat's last view is kept and returned then."""
        for v in (self.game.turn(), self.game.other_turn()):
            viewer = int(view_scalars(v).get("viewer", -1))
            if viewer > 0:
                self._views[viewer] = v
        if seat not in self._views:
            raise RuntimeError(f"no view for seat {seat}")
        return self._views[seat]

    def lighthouse_finders(self) -> Dict[int, List[int]]:
        """Lighthouse tile -> seats that found it, in order (the engine's tile `explorers`). Lighthouses only."""
        stamp = (id(self.session), len(getattr(self.game, "history", [])))
        if getattr(self, "_finders_stamp", None) == stamp:
            return self._finders
        try:
            tiles = json.loads(self.game.batch.export_state(self.game.slot))["game"]["state"]["board"]["tiles"]
        except Exception:  # noqa: BLE001  (after EndMatch: keep the last answer)
            return getattr(self, "_finders", {})
        size = BOARD_SIZE
        out = {}
        for tt in tiles:
            imp = tt.get("improvement") or {}
            if imp.get("kind") == LIGHTHOUSE:
                c = tt["coordinates"]
                out[int(c["y"]) * size + int(c["x"])] = [int(e) for e in tt.get("explorers", [])]
        self._finders, self._finders_stamp = out, stamp
        return out

    def _bump(self):
        self._version += 1
        self.session.version = self._version

    def human_to_move(self) -> bool:
        s = self.session
        return (s is not None and s.outcome is None and self.game.playing()
                and self.game.mover() == s.human_seat)

    # -- game flow ------------------------------------------------------------------------------------------------

    def new_game(self, body: dict) -> dict:
        seat = whole_number(body.get("seat"), "seat", 1)
        if seat not in (1, 2):
            raise ValueError("seat must be 1 (moves first) or 2")
        human_tribe = whole_number(body.get("human_tribe"), "human_tribe", pe.TRIBE_IMPERIUS)
        agent_tribe = whole_number(body.get("agent_tribe"), "agent_tribe", pe.TRIBE_OUMAJI)
        for t in (human_tribe, agent_tribe):
            if t not in TRIBE_NAMES:
                raise ValueError(f"tribe {t} is not offered ({', '.join(f'{k} {v}' for k, v in TRIBE_NAMES.items())})")
        raw_seed = body.get("seed")
        if raw_seed in (None, ""):
            seed = random.SystemRandom().choice(DEFAULT_SEEDS)
        else:
            seed = whole_number(raw_seed, "seed")
        problem = seed_problem(seed)
        if problem:
            raise ValueError(problem)
        policy = body.get("policy") or "argmax"
        if policy not in ("argmax", "sample", "f3"):
            raise ValueError("policy must be argmax, sample or f3")
        if policy == "f3":
            self._f3_seat()
        s = Session(seed, seat, human_tribe, agent_tribe, policy)
        self.game.reset(s.seed, s.tribes, MAP_PRESET, pe.MODE_MIGHT, ACTION_LIMIT)
        self._views = {}
        self.seat_policy.reset()
        self.snap.deterministic = policy == "argmax"
        self.snap.reseed(s.seed * 2 + s.agent_seat)
        if policy == "f3":
            self.f3.reset(s.seed * 2 + s.agent_seat)  # as evaluate_polybots.play_game
        self.session = s
        self._frame("", "Start")
        self._check_over()
        if s.outcome is None and self.game.mover() == s.agent_seat:
            self._play_agent_turn()
        self._bump()
        return self.state()

    def _check_can_move(self, version):
        """Refuse a move with no game, after the game, from a stale page (version required), or out of turn."""
        s = self.session
        if s is None:
            raise LookupError("no game: start one first")
        if s.outcome is not None:
            raise LookupError("the game is over: start a new one")
        if version is None:
            raise ValueError("version is required (the 'version' of the state your move list came from)")
        if whole_number(version, "version") != s.version:
            raise LookupError(f"stale move: the game moved on (version {s.version}, you sent {version}); refresh")
        if not self.human_to_move():
            raise LookupError("it is not your turn")

    def human_move(self, index, version=None) -> dict:
        s = self.session
        self._check_can_move(version)
        turn = self.game.turn()
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(turn.moves):
            raise ValueError(f"move index {index!r} is not one of your {len(turn.moves)} legal moves")
        kind = pe.move_kind(turn, index)
        if kind == "EndMatch":
            raise ValueError("EndMatch is not offered")
        label = move_label(turn, index)
        self._record(s.human_seat, turn, index, kind, label)
        self.game.play(index)
        self._frame("human", label)
        self._bump()  # the human's move is in: the old move list is stale whatever happens next
        self._confirm_decided_match()
        self._check_over()
        if s.outcome is None and self.game.mover() == s.agent_seat:
            self._play_agent_turn()
        self._bump()
        return self.state()

    def end_turn(self, version=None) -> dict:
        self._check_can_move(version)
        kinds = pe.move_kinds(self.game.turn())
        if "EndTurn" not in kinds:
            raise LookupError("End turn is not legal now (answer the pending choice first)")
        return self.human_move(kinds.index("EndTurn"), version)

    def _confirm_decided_match(self):
        """After the human takes the last capital the engine offers only EndMatch (and Resign): confirm the win
        with EndMatch for the human, as the agent's heuristic does for the agent (never Resign)."""
        s, game = self.session, self.game
        if not (game.playing() and game.mover() == s.human_seat):
            return
        turn = game.turn()
        kinds = pe.move_kinds(turn)
        if "EndMatch" in kinds and set(kinds) <= {"EndMatch", "Resign"}:
            index = kinds.index("EndMatch")
            self.view_of(s.human_seat)  # keep the last views for the reveal
            self._record(s.human_seat, turn, index, "EndMatch", "End match (game decided)")
            game.play(index)
            self._frame("human", "End match (game decided)")

    def _frame(self, who: str, label: str):
        """Keep the full board (both seats' views merged) after a move, for the after-game replay."""
        s = self.session
        try:
            hv, av = self.view_of(s.human_seat), self.view_of(s.agent_seat)
            s.frames.append({"n": len(s.frames), "who": who, "label": label,
                             "turn": {"human": int(self.game.turns_ended.get(s.human_seat, 0)),
                                      "agent": int(self.game.turns_ended.get(s.agent_seat, 0))},
                             "tiles": view_tiles(pe.merge_views(hv, av), self.lighthouse_finders(), full=True)})
        except Exception:  # noqa: BLE001  (the replay is best effort; never break the game for it)
            traceback.print_exc()

    def replay(self) -> dict:
        s = self.session
        if s is None:
            raise LookupError("no game")
        if s.outcome is None:
            raise LookupError("the replay opens when the game is over")
        return {"frames": s.frames, "human_seat": s.human_seat, "agent_seat": s.agent_seat}

    def _record(self, seat: int, turn, index: int, kind: str, label: str = ""):
        s = self.session
        row = [int(v) for v in np.asarray(turn.moves[index]).tolist()]
        s.moves.append({"n": len(s.moves), "seat": seat, "who": "human" if seat == s.human_seat else "agent",
                        "turn": int(self.game.turns_ended.get(seat, 0)) + 1, "index": int(index), "kind": kind,
                        "move": dict(zip(turn.names["move_fields"], row)), **({"label": label} if label else {})})

    def _play_agent_turn(self):
        """The agent's whole turn. If it fails (policy, encoder or engine error) the game is stopped and recorded
        instead of being left with the agent to move; the page gets a generic message, the log the traceback."""
        s = self.session
        try:
            self._agent_turn()
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            if s.outcome is None:
                s.outcome = "stopped"
                s.stop_reason = "the agent's turn failed (details in the server log)"
                s.stop_detail = f"{type(exc).__name__}: {exc}"[:1000]
                self._save_record()

    def _agent_turn(self):
        """The agent's whole turn, as in evaluation: PolicySeat moves, EndTurn after MAX_DECISIONS_PER_TURN."""
        s, game = self.session, self.game
        s.agent_log, s.agent_hidden = [], 0
        started = time.perf_counter()
        decisions = 0
        agent_turn_no = int(game.turns_ended.get(s.agent_seat, 0)) + 1
        while s.outcome is None and game.playing() and game.mover() == s.agent_seat:
            turn = game.turn()
            before = self.view_of(s.human_seat)  # the human's own view (the human is the other seat)
            if decisions >= MAX_DECISIONS_PER_TURN:
                index = pe.end_turn_index(turn)
            else:
                index = (self.f3.move_game(game) if s.policy == "f3"
                         else self.seat_policy.move(turn, game.turns_ended[s.agent_seat]))
            kind = pe.move_kind(turn, index)
            row = np.asarray(turn.moves[index]).tolist()
            self._record(s.agent_seat, turn, index, kind)
            try:
                agent_label = move_label(turn, index)
            except Exception:  # noqa: BLE001
                agent_label = kind
            game.play(index)
            self._frame("agent", agent_label)
            decisions += 1
            after = self.view_of(s.human_seat)
            text = describe_agent_move(kind, row, turn.names, before, after, s.agent_seat)
            if text is None:
                s.agent_hidden += 1
            else:
                s.agent_log.append(text)
            self._check_over()
            if kind == "EndTurn":
                break
        if s.agent_hidden:  # never how many: the count would tell how busy the agent is out of sight
            s.agent_log.append("The agent may also have acted out of your sight.")
        s.agent_decisions_this_turn = decisions
        s.agent_seconds = round(time.perf_counter() - started, 2)  # server-side only (a timing side channel)
        s.history.append({"turn": agent_turn_no, "lines": list(s.agent_log)})

    def _check_over(self):
        """Set the outcome (from the human's side) when the game has ended or reached the turn limit."""
        s, game = self.session, self.game
        if s.outcome is not None:
            return
        status = game.status
        if status == pe.STATUS_ENDED:
            s.outcome = "win" if game.winner() == s.human_seat else "loss"
        elif status in (pe.STATUS_REFUSED, pe.STATUS_FAILED):
            s.outcome, s.stop_reason, s.stop_detail = "stopped", "the engine stopped the game", game.reason()[:1000]
        elif status == pe.STATUS_TRUNCATED:
            s.outcome, s.stop_reason = "timeout", "engine action limit reached"
        elif status == pe.STATUS_PLAYING and game.turns_ended[game.mover()] >= self.max_turns:
            s.outcome = "timeout"
        if s.outcome is not None:
            self._save_record()

    def _save_record(self):
        s = self.session
        try:
            self.record_dir.mkdir(parents=True, exist_ok=True)
            stamp = s.started.strftime("%Y%m%dT%H%M%SZ")
            path = self.record_dir / f"{stamp}_seed{s.seed}_seat{s.human_seat}_{s.outcome}.json"
            record = {"record_version": RECORD_VERSION, "engine": "polybots-engine (engine_fast)",
                      "engine_rules_version": pe.ENGINE_RULES_VERSION, "map_preset": MAP_PRESET,
                      "map": pe.MAP_PRESETS[MAP_PRESET], "size": BOARD_SIZE, "mode": "might",
                      "seed": s.seed, "tribes": s.tribes,
                      "tribe_names": [tribe_name(t) for t in s.tribes],
                      "human_seat": s.human_seat, "agent_seat": s.agent_seat, "human_tribe": s.human_tribe,
                      "agent_tribe": s.agent_tribe, "policy": s.policy, "max_turns": self.max_turns,
                      "max_decisions_per_turn": MAX_DECISIONS_PER_TURN, "action_limit": ACTION_LIMIT,
                      "checkpoint": str(self.model_path), "checkpoint_sha256": self.sha,
                      "checkpoint_environment_version": self.environment_version,
                      "outcome": s.outcome, "winner_seat": self.game.winner() if s.outcome in ("win", "loss") else None,
                      "stop_reason": s.stop_reason, "stop_detail": s.stop_detail, "turns_ended": {str(k): int(v) for k, v in self.game.turns_ended.items()},
                      "kills": {str(k): int(v) for k, v in self.game.kills.items()},
                      "decisions": int(self.game.decisions), "moves": s.moves,
                      "started": s.started.isoformat(), "finished": datetime.now(timezone.utc).isoformat()}
            path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
            s.record_path = str(path)
        except OSError as exc:
            print(f"could not save the game record: {exc}", file=sys.stderr)

    # -- the state the page receives -----------------------------------------------------------------------------

    def state(self) -> dict:
        base = {"checkpoint": {"name": self.model_path.name, "sha256": self.sha, "sha_short": self.sha[:12], "origin": self.origin},
                "size": BOARD_SIZE, "max_turns": self.max_turns, "map": pe.MAP_PRESETS[MAP_PRESET],
                "tribes": [{"id": t, "name": TRIBE_NAMES[t], "trained": t in (7, 13, 10)} for t in TRIBE_CHOICES],
                "default_seed_range": [DEFAULT_SEEDS.start, DEFAULT_SEEDS.stop - 1],
                "forbidden_seed_ranges": [[r.start, r.stop - 1] for r in FORBIDDEN_SEEDS]}
        s = self.session
        if s is None:
            return {**base, "phase": "none", "version": 0}
        game = self.game
        view = self.view_of(s.human_seat)  # only the human's own view from here on
        yours = self.human_to_move()
        over = s.outcome is not None
        out = {**base, "phase": "over" if over else ("your_turn" if yours else "agent_turn"),
               "version": s.version, "seed": s.seed, "policy": s.policy,
               "human_seat": s.human_seat, "agent_seat": s.agent_seat,
               "human_tribe": {"id": s.human_tribe, "name": tribe_name(s.human_tribe)},
               "agent_tribe": {"id": s.agent_tribe, "name": tribe_name(s.agent_tribe)},
               "tiles": view_tiles(view, self.lighthouse_finders()), "scalars": view_scalars(view), "players": view_players(view),
               "techs": view_techs(view),
               "turns_ended": {"human": int(game.turns_ended.get(s.human_seat, 0)),
                               "agent": int(game.turns_ended.get(s.agent_seat, 0))},
               "kills": {"human": int(game.kills.get(s.human_seat, 0)), "agent": int(game.kills.get(s.agent_seat, 0))},
               "legal_moves": legal_moves(view) if yours else [],
               "agent_log": s.agent_log, "agent_history": s.history[-40:],
               "human_moves": [m["label"] for m in s.moves if m["who"] == "human"][-60:],
               "game_over": over, "outcome": s.outcome, "stop_reason": s.stop_reason,
               "record_file": Path(s.record_path).name if s.record_path else None}
        if over:  # the reveal: the full board, from both seats' own views
            agent_view = self.view_of(s.agent_seat)
            merged = pe.merge_views(view, agent_view)
            out["reveal"] = {"tiles": view_tiles(merged, self.lighthouse_finders(), full=True), "agent_players": view_players(agent_view),
                             "agent_techs": view_techs(agent_view), "agent_scalars": view_scalars(agent_view)}
        return out

    # -- HTTP -----------------------------------------------------------------------------------------------------

    def handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code: int, body: bytes, ctype: str = "application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code: int, obj):
                self._send(code, json.dumps(obj).encode("utf-8"))

            def _foreign(self, post: bool) -> Optional[str]:
                """Why this request is refused as not coming from the page itself (None when it is fine): the Host
                must be the address the server listens on (no DNS rebinding); a POST must be JSON (so a cross-site
                form or text/plain request needs a CORS preflight, which this server never grants) and must come
                from the page's own origin when the browser says where it comes from."""
                host = (self.headers.get("Host") or "").strip().lower()
                if server.allowed_hosts is not None and host not in server.allowed_hosts:
                    return f"unexpected Host header {host!r}: open the page at http://127.0.0.1:{server.port}"
                if post:
                    ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                    if ctype != "application/json":
                        return "POST bodies must be sent as Content-Type: application/json"
                    origin = (self.headers.get("Origin") or "").strip().lower()
                    if origin and origin != f"http://{host}":
                        return f"cross-origin request from {origin!r} refused"
                return None

            def do_GET(self):
                problem = self._foreign(post=False)
                if problem:
                    return self._json(403, {"error": problem})
                path = urlparse(self.path).path
                try:
                    if path in ("/", "/index.html"):
                        return self._send(200, server.page_bytes(), "text/html; charset=utf-8")
                    if path == "/api/state":
                        with server.lock:
                            return self._json(200, server.state())
                    if path == "/api/replay":
                        with server.lock:
                            try:
                                return self._json(200, server.replay())
                            except LookupError as exc:
                                return self._json(409, {"error": str(exc)})
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
                    return self._json(500, {"error": "internal error (details in the server log)"})
                self._json(404, {"error": "not found"})

            def do_POST(self):
                problem = self._foreign(post=True)
                if problem:
                    return self._json(403, {"error": problem})
                path = urlparse(self.path).path
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(length) or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError
                except (ValueError, json.JSONDecodeError):
                    return self._json(400, {"error": "the request body must be a JSON object"})
                try:
                    with server.lock:
                        if path == "/api/new":
                            return self._json(200, server.new_game(body))
                        if path == "/api/move":
                            return self._json(200, server.human_move(body.get("index"), body.get("version")))
                        if path == "/api/end_turn":
                            return self._json(200, server.end_turn(body.get("version")))
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
                except LookupError as exc:
                    return self._json(409, {"error": str(exc)})
                except Exception:  # noqa: BLE001  (no details to the page: they could describe the agent's moves)
                    traceback.print_exc()
                    return self._json(500, {"error": "internal error (details in the server log)"})
                self._json(404, {"error": "not found"})

        return Handler


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model-path", type=Path, default=DEFAULT_MODEL, help="X.cleanrl_model (its sidecar beside it)")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--record-dir", type=Path, default=REPO_ROOT / "outputs/human_games_polybots")
    p.add_argument("--max-turns", type=int, default=None,
                   help="each side's turn limit (default: the checkpoint's training horizon, 20)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    model = args.model_path if args.model_path.is_absolute() else (Path.cwd() / args.model_path)
    if not model.exists() and not args.model_path.is_absolute():
        model = REPO_ROOT / args.model_path
    record_dir = args.record_dir if args.record_dir.is_absolute() else (Path.cwd() / args.record_dir)
    server = PlayServer(model, record_dir, args.max_turns)
    print(f"checkpoint {server.model_path.name} sha256 {server.sha[:12]} (origin {server.origin}); "
          f"each side plays at most {server.max_turns} turns; records -> {record_dir}", flush=True)
    httpd = ThreadingHTTPServer((args.host, args.port), server.handler())
    server.port = int(httpd.server_address[1])
    if args.host not in ("0.0.0.0", "::", ""):
        names = {args.host.lower(), "127.0.0.1", "localhost", "[::1]"}
        server.allowed_hosts = {f"{n}:{server.port}" for n in names}
    print(f"open http://{args.host}:{server.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        try:
            server.encoder.wrapper.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
