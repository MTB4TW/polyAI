"""kevinz917's champion, raw policy, as a seat of a polybots-engine game (engine_fast, the game's rules 124).

Their bots only run on their own engine (engine-rs, rules 123, Bardur only). This module re-implements, in numpy,
the three things their policy needs, so that the champion plays inside an engine_fast game against any tribe:

1. **Their observation** (engine-rs `kernels.rs observe`, 45 fields, the seat's fog-of-war view), built from the
   engine_fast view of the seat to move plus a small per-game memory (`Memory`). Then their feature encoder
   (`rl/observation.encode_view`) at the champion's observation version 1: 138 board channels and 397 globals.
2. **Their network** (`rl/network.py`, architecture normalized-v2, 2 residual blocks of width 64, 519,267
   parameters): trunk, family / source / target heads. Pure numpy float32; no JAX, no server process.
3. **Their action catalog** (`rl/actions.py` version 2, 17 families of (rows, columns) per board size): every
   engine_fast move row of the seat maps to one (family, source, target) entry, so their autoregressive head
   (family, then source, then target, each a softmax over the legal entries at that level) picks among exactly the
   moves engine_fast allows, and the chosen entry maps back to its row.

Their code is Apache-2.0 (kevinz917/superhuman-polytopia-bot, audited commit 03b8dd2); the weights are read at run
time from their clone (`KEVINZ_BOT_SRC`, default ~/repos/kevinz-bot/src) or `KEVINZ_CHAMPION_WEIGHTS`, and their
SHA-256 is checked against `final.json`. Never commit the weights. Field-by-field notes, the differences between the
engines that touch the champion's inputs, and the validation are in docs/kevinz-bot.md ("The champion on
polybots-engine").
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# --- their constants (rl/observation.py, rl/actions.py, gpu/rules.json at 03b8dd2) --------------------------------

# Sorted ids of their rule table's structures and units: the one-hot channels of encode_view (categorical()).
# These are the game's ids (GameLogicData28); every one has the same id in rules-124.json (checked by
# tools/tests/test_kevinz_champion.py against their rules.json when the clone is present).
STRUCTURES = (0, 1, 2, 3, 5, 6, 8, 12, 13, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 32, 33, 34, 35, 37,
              38, 39, 41, 47, 48, 50, 70, 123)
UNITS = (0, 2, 3, 4, 5, 8, 9, 10, 11, 12, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34,
         35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 56, 57, 59, 60, 61, 62)
UNIT_FLAGS = ("moved", "attacked", "poison", "frozen", "boosted", "invisible")
CITY_VALUES = ("level", "progress", "population", "production")
RELATIONS = ("known_players", "peace", "embassies_sent", "embassies_received", "peace_offers")
BOARD_CHANNELS = 8 + 8 + len(STRUCTURES) + len(UNITS) + 9 + (8 + len(UNIT_FLAGS) + 3 + len(CITY_VALUES) + 2) + 9
GLOBAL_ENTRIES = 3 + 3 * 128 + 2 * len(RELATIONS)
assert BOARD_CHANNELS == 138 and GLOBAL_ENTRIES == 397

# Their action families, in catalog order.
(MOVE, ATTACK, SUMMON, BUILD, RESEARCH, HARVEST, FOREST, REWARD, CAPTURE, RECOVER, PROMOTE, DISBAND, HEAL, DESTROY,
 DIPLOMATIC, END, RESIGN) = range(17)
FAMILIES = 17
PARAMETER_TARGETS = 128
# Forest family columns (engine-rs economy.rs forest_masks): 0 burn, 1 clear, 2 grow; engine_fast plays each as a
# Build of the game's improvement 11 burnforest, 10 clearforest, 14 growforest.
FOREST_IMPROVEMENTS = {11: 0, 10: 1, 14: 2}
# Harvest family (n, 1): engine_fast plays it as a Build of 9 hunting (game), 7 fishing (fish), 15 harvestfruit.
HARVEST_IMPROVEMENTS = (7, 9, 15)
STARFISHING = 46  # engine_fast's Build of the starfish; their capture family on a starfish tile
# Diplomatic block 0 (engine-rs diplomacy.rs ABILITIES = [18, 19, 19, 20, 21, 22] and legal_with): 0 break peace
# (ability 18, legal at peace), 1 decline / 2 accept a peace request (ability 19, target 0 / 1), 3 embassy (20),
# 4 offer peace (21; their no_peace option masks this column), 5 ability 22 (no engine_fast counterpart).
DIPLOMACY_COLUMNS = {"BreakPeace": 0, "EstablishEmbassy": 3, "PeaceTreaty": 4}

# Game ids used by the observation (rules-124.json names in brackets).
CITY, RUIN, LIGHTHOUSE = 1, 2, 47
FARM, LUMBER_HUT, MINE = 5, 12, 21
WINDMILL, SAWMILL, FORGE, MARKET = 6, 13, 22, 50
ADJACENT = {WINDMILL: (FARM,), SAWMILL: (LUMBER_HUT,), FORGE: (MINE,), MARKET: (WINDMILL, SAWMILL, FORGE)}
TEMPLES = (17, 18, 19, 20)
MONUMENTS = tuple(range(23, 30))
CROP, METAL, STARFISH = 2, 5, 8
RESOURCE_UNDER = {FARM: CROP, MINE: METAL}  # an improvement that can only stand on that resource
REWARD_WALL, REWARD_PARK, REWARD_WORKSHOP, REWARD_EXPLORER, REWARD_BORDER, REWARD_SUPER_UNIT = 1, 2, 3, 4, 5, 6
REWARD_RESOURCES, REWARD_POPULATION = 7, 8
EFFECT_FROZEN, EFFECT_POISONED, EFFECT_BOOSTED, EFFECT_INVISIBLE = 0, 1, 2, 3  # engine_fast unit_effects bits
RELATION_PEACE = 1

CHAMPION_SHA256 = "90618f5a24d44f76987eb2c002858a9e8c34e3f2bf1ba78e9a19de354ca4fc2c"
PARAM_NAMES = ("blocks.0.0", "blocks.0.1", "blocks.1.0", "blocks.1.1", "critic_hidden.b", "critic_hidden.w",
               "family.b", "family.w", "family_embedding", "global.b", "global.w", "norm.bias", "norm.scale",
               "parameter_embedding", "query.b", "query.w", "source.b", "source.w", "stem", "value.b", "value.w")


# --- weights -------------------------------------------------------------------------------------------------------

def weights_path() -> Path:
    if os.environ.get("KEVINZ_CHAMPION_WEIGHTS"):
        return Path(os.environ["KEVINZ_CHAMPION_WEIGHTS"]).expanduser()
    src = Path(os.environ.get("KEVINZ_BOT_SRC", str(Path.home() / "repos/kevinz-bot/src"))).expanduser()
    return src / "weights/champion/final.npz"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_params(path: Optional[Path] = None, expected_sha256: Optional[str] = CHAMPION_SHA256) -> Dict[str, np.ndarray]:
    """Their checkpoint (final.npz, the leaves p0..p20 in jax.tree.flatten order of the params dict, which sorts its
    keys) as {name: float32 array}. Refuses a file whose SHA-256 differs from its final.json or from the champion's
    (as their runner.load_checkpoint does); no pickles."""
    path = Path(path or weights_path())
    if not path.exists():
        raise SystemExit(f"the champion's weights are not at {path}: clone kevinz917/superhuman-polytopia-bot at "
                         "KEVINZ_BOT_SRC or set KEVINZ_CHAMPION_WEIGHTS (docs/kevinz-bot.md)")
    digest = _sha256(path)
    meta_path = path.with_suffix(".json")
    if meta_path.exists() and json.loads(meta_path.read_text()).get("sha256") != digest:
        raise ValueError(f"{path}: SHA-256 {digest} differs from {meta_path}")
    if expected_sha256 and digest != expected_sha256:
        raise ValueError(f"{path}: SHA-256 {digest} is not the champion's ({expected_sha256})")
    with np.load(path, allow_pickle=False) as archive:
        params = {name: np.asarray(archive[f"p{i}"], dtype=np.float32) for i, name in enumerate(PARAM_NAMES)}
    shapes = {"stem": (3, 3, BOARD_CHANNELS, 64), "global.w": (2 * 64 + GLOBAL_ENTRIES, 64), "family.w": (64, 17),
              "parameter_embedding": (17, 196, 64), "query.w": (128, 64)}
    for name, shape in shapes.items():
        if params[name].shape != shape:
            raise ValueError(f"{path}: {name} has shape {params[name].shape}, the champion's is {shape}")
    if not all(np.isfinite(v).all() for v in params.values()):
        raise ValueError(f"{path}: non-finite weights")
    return params


# --- the network (rl/network.py, normalized-v2, deterministic heads) -------------------------------------------------

def _layer_norm(x):
    c = x - x.mean(axis=-1, keepdims=True)
    return c / np.sqrt(np.mean(c * c, axis=-1, keepdims=True) + 1e-5)


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _conv3x3(x, kernel):
    """'SAME' 3x3 convolution of x [B, H, W, C] with kernel [3, 3, C, K] (NHWC / HWIO, as their trunk)."""
    b, h, w, c = x.shape
    p = np.zeros((b, h + 2, w + 2, c), dtype=np.float32)
    p[:, 1:-1, 1:-1] = x
    cols = np.empty((b, h, w, 9, c), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            cols[:, :, :, dy * 3 + dx] = p[:, dy:dy + h, dx:dx + w]
    with np.errstate(all="ignore"):  # numpy 2.x on Accelerate flags spurious overflow in float32 matmul
        return cols.reshape(b, h, w, 9 * c) @ kernel.reshape(9 * c, -1)


def _quiet(fn):
    """numpy 2.x with Apple's Accelerate raises spurious overflow / divide warnings in float32 matmul."""
    import functools

    @functools.wraps(fn)
    def wrapper(*a, **k):
        with np.errstate(all="ignore"):
            return fn(*a, **k)
    return wrapper


class Network:
    """Their policy network on numpy float32: `encode` (trunk) for a batch of feature planes, `logits` for one state."""

    def __init__(self, params: Dict[str, np.ndarray]):
        self.p = params
        self.width = int(params["stem"].shape[-1])

    @_quiet
    def encode(self, board: np.ndarray, glob: np.ndarray):
        """board [B, size, size, 138], glob [B, 397] -> tiles [B, n, width], g [B, width], value [B]."""
        p = self.p
        x = _silu(_layer_norm(_conv3x3(board.astype(np.float32), p["stem"])))
        for k in range(2):
            h = _silu(_layer_norm(_conv3x3(x, p[f"blocks.{k}.0"])))
            x = _silu(_layer_norm(x + _conv3x3(h, p[f"blocks.{k}.1"])))
        bsz = x.shape[0]
        tiles = x.reshape(bsz, -1, self.width)
        pooled = np.concatenate((tiles.mean(1), tiles.max(1), glob.astype(np.float32)), axis=-1)
        g = _silu(_layer_norm(pooled @ p["global.w"] + p["global.b"]) * p["norm.scale"] + p["norm.bias"])
        critic = _silu(_layer_norm(pooled @ p["critic_hidden.w"] + p["critic_hidden.b"]))
        value = (critic @ p["value.w"] + p["value.b"])[:, 0]
        return tiles, g, value

    @_quiet
    def family_logits(self, g):
        return g @ self.p["family.w"] + self.p["family.b"]

    @_quiet
    def source_logits(self, tiles, family: int):
        return tiles @ self.p["source.w"][:, family] + self.p["source.b"][family]

    @_quiet
    def target_logits(self, tiles, g, family: int, source: int):
        p = self.p
        pre = np.concatenate((tiles[source], g)) @ p["query.w"] + p["query.b"] + p["family_embedding"][family]
        query = _layer_norm(pre)
        rows = max(tiles.shape[0], PARAMETER_TARGETS)
        if family < 2:
            keys = np.zeros((rows, self.width), dtype=np.float32)
            keys[:tiles.shape[0]] = tiles
        else:
            keys = np.zeros((rows, self.width), dtype=np.float32)
            keys[:PARAMETER_TARGETS] = p["parameter_embedding"][family][:PARAMETER_TARGETS]
        return keys @ query / np.sqrt(np.float32(self.width))


def log_softmax_masked(logits, mask):
    """network.log_distribution: log-softmax over the legal entries (illegal ones get -inf here, not -1e9)."""
    x = np.where(mask, logits.astype(np.float64), -np.inf)
    m = x.max()
    return x - (m + np.log(np.exp(x - m).sum()))


# --- their observation from an engine_fast view ----------------------------------------------------------------------

@dataclass
class Memory:
    """What the champion's seat remembers across its decisions in one game (all from its own views and moves):
    the city rewards it chose, its embassies, temples it built, monuments it built or became able to build, and
    the resources it saw on tiles that now carry an improvement (engine_fast hides a resource under an improvement;
    their view keeps showing it)."""
    rewards: Dict[int, np.ndarray] = field(default_factory=dict)  # tile -> counts of reward ids 0..8 it chose
    embassy: bool = False
    temple_turn: Dict[int, int] = field(default_factory=dict)     # tile -> turn it built / first saw that temple
    built: set = field(default_factory=set)                       # their players.built: temples and monuments built
    monuments: set = field(default_factory=set)                   # their players.monuments: monuments earned
    resource: Dict[int, int] = field(default_factory=dict)        # tile -> last resource seen with no improvement

    def see(self, planes: dict, turn: int, moves=None, kinds=None):
        """Remember what this view shows (resources, temples) and the monuments its legal moves offer."""
        explored = planes["explored"] == 1
        imp, res = planes["improvement"], planes["resource"]
        for t in np.flatnonzero(explored & (imp <= 0)):
            self.resource[int(t)] = max(int(res[t]), 0)
        for t in np.flatnonzero(explored & np.isin(imp, TEMPLES)):
            self.temple_turn.setdefault(int(t), turn)
        if moves is not None:  # a monument offered for building has been earned (their players.monuments)
            for m in moves:
                if kinds.get(int(m[0])) == "Build" and int(m[3]) in MONUMENTS:
                    self.monuments.add(int(m[3]))

    def played(self, row, kinds: dict, turn: int):
        """Remember the champion's own move (an engine_fast row)."""
        kind = kinds.get(int(row[0]), "")
        target, option = int(row[2]), int(row[3])
        if kind == "CityReward" and target >= 0 and 0 <= option < 9:
            self.rewards.setdefault(target, np.zeros(9, dtype=np.int32))[option] += 1
        elif kind == "EstablishEmbassy":
            self.embassy = True
        elif kind == "Build" and target >= 0:
            if option in TEMPLES:
                self.temple_turn[target] = turn
                self.built.add(option)
            elif option in MONUMENTS:
                self.built.add(option)
                self.monuments.add(option)


# engine_fast's progression row (Batch.progression, outputs=("progression",)): units lost, start tile, revealed
# resources, 8 monuments built (improvement kinds), 10 tasks (kind, completed, counter), 4 lighthouses (tile + 5
# explorers), 4 embassies (theirs, ours) by seat.
PROGRESSION_LAYOUT = (("units_lost", 1, 1), ("start_tile", 1, 1), ("revealed_resources", 1, 1), ("monuments", 8, 1),
                      ("tasks", 10, 3), ("lighthouses", 4, 6), ("embassy", 4, 2))
TASK_MONUMENT = {k: 22 + k for k in range(1, 8)}  # rules-124 tasks: pacifist 1 -> monument1 (23), ... 7 -> monument7


def parse_progression(row) -> Optional[dict]:
    if row is None:
        return None
    row = np.asarray(row).reshape(-1)
    out, at = {}, 0
    for name, count, width in PROGRESSION_LAYOUT:
        out[name] = row[at:at + count * width].reshape(count, width)
        at += count * width
    if at != len(row):
        raise ValueError(f"progression row has {len(row)} entries, expected {at}")
    return out


def _planes(turn) -> dict:
    names = list(turn.names["tile_planes"])
    tiles = np.asarray(turn.tiles)
    return {name: tiles[i].astype(np.int32) for i, name in enumerate(names)}


def _adjacency(size: int) -> List[np.ndarray]:
    out = []
    for i in range(size * size):
        x, y = i % size, i // size
        out.append(np.array([(y + dy) * size + (x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                             if (dx or dy) and 0 <= x + dx < size and 0 <= y + dy < size], dtype=np.int64))
    return out


_ADJ: Dict[int, List[np.ndarray]] = {}


def adjacency(size: int) -> List[np.ndarray]:
    if size not in _ADJ:
        _ADJ[size] = _adjacency(size)
    return _ADJ[size]


def structure_levels(imp: np.ndarray, level: np.ndarray, owner: np.ndarray, explored: np.ndarray, turn: int,
                     temple_turn: Dict[int, int], size: int) -> np.ndarray:
    """Their tiles.structure_level from engine_fast's planes (engine_fast gives a level for cities only):
    city level - 1 (villages 0), 0 on ruins and lighthouses, temples by age (structures.rs start_turn: 1 + turns
    since built // 2, at most 5), windmill / sawmill / forge by the adjacent same-owner farms / lumber huts / mines and
    a market by its adjacent buildings' levels (refresh_levels, market_level, at most 8), every other structure 1."""
    n = size * size
    out = np.zeros(n, dtype=np.int32)
    adj = adjacency(size)
    for t in np.flatnonzero(explored & (imp > 0)):
        k = int(imp[t])
        if k == CITY:
            out[t] = max(int(level[t]) - 1, 0)
        elif k in (RUIN, LIGHTHOUSE):
            out[t] = 0
        elif k in TEMPLES:
            out[t] = int(np.clip(1 + (turn - temple_turn.get(int(t), turn)) // 2, 1, 5))
        elif k in (WINDMILL, SAWMILL, FORGE):
            nb = adj[t]
            same = (owner[nb] == owner[t]) & (owner[t] > 0)
            out[t] = int((same & np.isin(imp[nb], ADJACENT[k])).sum())
        elif k != MARKET:
            out[t] = 1
    for t in np.flatnonzero(explored & (imp == MARKET)):
        nb = adj[t]
        same = (owner[nb] == owner[t]) & (owner[t] > 0) & np.isin(imp[nb], ADJACENT[MARKET])
        out[t] = int(min(np.maximum(out[nb][same], 1).sum(), 8))
    return out


def resource_hidden(resource: np.ndarray, techs: set) -> np.ndarray:
    """Their observe(): crop hidden without Organization / Farming / Construction (6, 8, 9), metal without
    Climbing / Mining / Smithery (20, 23, 24), starfish without Sailing / Navigation (13, 14)."""
    hide = np.zeros(resource.shape, dtype=bool)
    if not techs & {6, 8, 9}:
        hide |= resource == CROP
    if not techs & {20, 23, 24}:
        hide |= resource == METAL
    if not techs & {13, 14}:
        hide |= resource == STARFISH
    return hide


def city_rewards(pl: dict, own_city: np.ndarray, level: np.ndarray, me: int, memory: Memory,
                 city_work: Optional[np.ndarray], size: int, pending: Optional[set] = None) -> np.ndarray:
    """Their cities.rewards (counts of reward ids 0..8) of each own city. A city picks one of a pair per level-up
    (polybots-engine menu.rs, engine-rs economy.rs): level 2 workshop (3) or explorer (4), 3 wall (1) or resources
    (7), 4 population growth (8) or border growth (5), 5 and up park (2) or super unit (6). Walls, parks and super
    units are on the map. The other choices come from the champion's own moves (`Memory.rewards`) and, for a city
    whose earlier rewards someone else chose (a captured city), from what they leave behind: a workshop adds a star
    to the city's income (engine_fast city_work = level + parks + workshops + 1 in the owner's own capital), a
    border growth widens its territory to radius 2 (the ruling_city plane). `pending`: cities whose level-up reward
    is on offer now (its CityReward moves)."""
    n = size * size
    rewards = np.zeros((n, 9), dtype=np.int32)
    ruling = pl["ruling_city"]
    xs, ys = np.arange(n) % size, np.arange(n) // size
    pending = set() if pending is None else pending
    for t in np.flatnonzero(own_city):
        lv = int(level[t]) - int(int(t) in pending)  # a level-up whose reward is still to be chosen gave none yet
        chosen = memory.rewards.get(int(t), np.zeros(9, dtype=np.int32))
        r = rewards[t]
        r[REWARD_WALL] = int(pl["city_wall"][t] > 0)
        r[REWARD_PARK] = max(int(pl["city_parks"][t]), 0)
        r[REWARD_SUPER_UNIT] = max(int(pl["city_super_units"][t]), 0)
        if lv >= 2:
            if chosen[REWARD_WORKSHOP] or chosen[REWARD_EXPLORER]:
                r[REWARD_WORKSHOP], r[REWARD_EXPLORER] = chosen[REWARD_WORKSHOP], chosen[REWARD_EXPLORER]
            elif city_work is not None and int(city_work[t]) >= 0:
                capital = int(pl["capital_of"][t] == me)
                r[REWARD_WORKSHOP] = int(np.clip(int(city_work[t]) - lv - r[REWARD_PARK] - capital, 0, 1))
                r[REWARD_EXPLORER] = 1 - r[REWARD_WORKSHOP]
        if lv >= 3:
            r[REWARD_RESOURCES] = 1 - r[REWARD_WALL]
        if lv >= 4:
            if chosen[REWARD_POPULATION] or chosen[REWARD_BORDER]:
                r[REWARD_POPULATION], r[REWARD_BORDER] = chosen[REWARD_POPULATION], chosen[REWARD_BORDER]
            else:
                ruled = np.flatnonzero(ruling == t)
                radius = (int(np.max(np.maximum(np.abs(xs[ruled] - xs[t]), np.abs(ys[ruled] - ys[t]))))
                          if len(ruled) else 1)
                r[REWARD_BORDER] = int(radius >= 2)
                r[REWARD_POPULATION] = 1 - r[REWARD_BORDER]
    return rewards


def build_view(turn, other_turn, memory: Memory, progression=None, city_work=None) -> dict:
    """Their packed view's fields (engine-rs kernels.rs observe, VIEW_FIELDS) for the seat to move in `turn`
    (an EngineGame.turn() namespace), as int32 arrays. `other_turn` (the other seat's own view) is read only for
    `detect` (an own unit next to an enemy unit hidden from us, i.e. an invisible one not at peace: what their
    observe computes from the true state). `progression` (engine_fast's progression row of the seat to move) gives
    the embassies and the monuments built or earned; without it they come from the seat's own moves. `city_work`
    (engine_fast's city_work output) tells whether a captured city has a workshop. The history fields of observation
    version 3 and unit_direction (version 2) are left out: the champion (version 1) reads neither.
    """
    size = int(turn.size)
    n = size * size
    pl = _planes(turn)
    sc = dict(zip(turn.names["scalar_fields"], np.asarray(turn.scalars).tolist()))
    me, game_turn, stars = int(sc["viewer"]), int(sc["turn"]), int(sc["stars"])
    techs = {int(t) for t in np.asarray(turn.tech).tolist() if int(t) >= 0}
    kinds = {int(val): str(k) for k, val in turn.names["kinds"].items()}
    memory.see(pl, game_turn, np.asarray(turn.moves), kinds)
    explored = pl["explored"] == 1
    vis = explored
    imp = np.where(vis, pl["improvement"], -1)
    owner = np.where(vis, pl["owner"], -1)
    v: dict = {"player": me, "turn": game_turn, "stars": stars}
    v["explored"] = vis.astype(np.int32)
    v["terrain"] = np.where(vis, pl["terrain"], -1)
    v["owner"] = owner
    v["capital"] = np.where(vis, pl["capital_of"], -1)
    v["road"] = np.where(vis, pl["road"], -1)
    v["structure"] = imp
    v["structure_level"] = np.where(vis, structure_levels(pl["improvement"], pl["improvement_level"], pl["owner"],
                                                          vis, game_turn, memory.temple_turn, size), -1)
    # resources: engine_fast shows one only on a tile without an improvement; theirs keeps it under one
    res = np.where(pl["improvement"] > 0, 0, pl["resource"])
    for t in np.flatnonzero(vis & (pl["improvement"] > 0) & (pl["improvement"] != CITY)):
        k = int(pl["improvement"][t])
        res[t] = RESOURCE_UNDER.get(k, memory.resource.get(int(t), 0))
    res = np.where(resource_hidden(res, techs), 0, res)
    v["resource"] = np.where(vis, np.maximum(res, 0), -1)
    kind, uown = pl["unit_kind"], pl["unit_owner"]
    seen_unit = vis & (kind > 0)
    v["unit_type"] = np.where(vis, np.where(seen_unit, kind, 0), -1)
    v["unit_owner"] = np.where(vis, np.where(seen_unit, uown, 0), -1)
    v["unit_health"] = np.where(vis, np.where(seen_unit, pl["unit_health"], 0), -1)
    v["unit_veteran"] = np.where(vis, np.where(seen_unit, pl["unit_veteran"], 0), -1)
    own_unit = seen_unit & (uown == me)
    fx = np.where(own_unit, pl["unit_effects"], 0)
    for name, bit in (("poison", EFFECT_POISONED), ("frozen", EFFECT_FROZEN), ("boosted", EFFECT_BOOSTED),
                      ("invisible", EFFECT_INVISIBLE)):
        v[f"own_unit_{name}"] = ((fx >> bit) & 1).astype(np.int32)
    for name in ("moved", "attacked", "kills"):
        v[f"own_unit_{name}"] = np.where(own_unit, np.maximum(pl[f"unit_{name}"], 0), 0)
    v["own_unit_home"] = np.where(own_unit & (pl["unit_home"] >= 0), pl["unit_home"] + 1, 0)  # theirs: tile + 1
    v["own_unit_passenger"] = np.where(own_unit, np.maximum(pl["unit_passenger"], 0), 0)
    # detect: an own unit with an invisible enemy unit next to it that our view does not show (other seat's view)
    detect = np.zeros(n, dtype=np.int32)
    if other_turn is not None and own_unit.any():
        op = _planes(other_turn)
        them = int(dict(zip(other_turn.names["scalar_fields"], np.asarray(other_turn.scalars).tolist()))["viewer"])
        peace = _relation(turn, them) == RELATION_PEACE
        invisible = ((op["unit_effects"] >> EFFECT_INVISIBLE) & 1) == 1
        hidden = ((op["unit_kind"] > 0) & (op["unit_owner"] == them) & invisible & ~((kind > 0) & (uown == them))
                  & (not peace))
        if hidden.any():
            adj = adjacency(size)
            for t in np.flatnonzero(own_unit):
                detect[t] = int(hidden[adj[t]].any())
    v["detect"] = detect
    # own cities
    own_city = vis & (pl["improvement"] == CITY) & (pl["owner"] == me)
    level = np.where(own_city, pl["improvement_level"], 0)
    pending = {int(m[2]) for m in np.asarray(turn.moves) if kinds.get(int(m[0])) == "CityReward"}
    rewards = city_rewards(pl, own_city, level, me, memory, city_work, size, pending)
    v["own_city_level"] = level
    v["own_city_population"] = np.where(own_city, pl["city_population"], 0)
    v["own_city_progress"] = np.where(own_city, pl["city_progress"], 0)
    v["own_city_connected"] = np.where(own_city, (pl["city_connected"] > 0).astype(np.int32), 0)
    # production (economy.rs): 1 at founding, + 1 per level-up, + 1 per park or workshop
    v["own_city_production"] = np.where(own_city, level + rewards[:, REWARD_PARK] + rewards[:, REWARD_WORKSHOP], 0)
    v["own_city_riot"] = np.zeros(n, dtype=np.int32)
    v["own_city_rewards"] = rewards
    tech = np.zeros(128, dtype=np.int32)
    tech[[t for t in techs if t < 128]] = 1
    v["tech"] = tech
    prog = parse_progression(progression)
    built_kinds, earned = set(memory.built), set(memory.monuments)
    if prog is not None:
        done = {int(k) for k in prog["monuments"][:, 0] if int(k) > 0}
        tasks = {int(k) for k, completed, _ in prog["tasks"] if int(k) > 0 and int(completed) > 0}
        built_kinds = {k for k in built_kinds if k not in MONUMENTS} | done
        earned = done | {TASK_MONUMENT[k] for k in tasks if k in TASK_MONUMENT} | earned
    built, monuments = np.zeros(128, dtype=np.int32), np.zeros(128, dtype=np.int32)
    built[sorted(built_kinds)] = 1
    monuments[sorted(earned)] = 1
    v["own_built"], v["own_monuments"] = built, monuments
    other = 3 - me
    rel = _relation(turn, other)
    known = np.zeros(2, dtype=np.int32)
    known[other - 1] = int(rel is not None)
    v["known_players"] = known
    v["peace"] = np.zeros(2, dtype=np.int32)
    v["peace"][other - 1] = int(rel == RELATION_PEACE)
    v["embassies_sent"] = np.zeros(2, dtype=np.int32)
    v["embassies_received"] = np.zeros(2, dtype=np.int32)
    if prog is not None:  # by seat: (theirs = that seat's embassy with us, ours = our embassy with that seat)
        for k in range(2):
            theirs_e, ours_e = (int(x) for x in prog["embassy"][k])
            v["embassies_received"][k], v["embassies_sent"][k] = int(theirs_e > 0), int(ours_e > 0)
    else:  # our policies never build an embassy; the champion's own (attacks destroy them: an approximation)
        v["embassies_sent"][other - 1] = int(memory.embassy)
    v["peace_offers"] = np.zeros(2, dtype=np.int32)  # peace_offer[me][q]: me was offered peace by q (now pending)
    if any(kinds.get(int(m[0])) == "PeaceRequestResponse" for m in np.asarray(turn.moves)):
        v["peace_offers"][other - 1] = 1
    return v


def _relation(turn, seat: int) -> Optional[int]:
    """The viewer's relation state toward `seat` (engine_fast players rows), None if it has not met it."""
    fields = list(turn.names["player_fields"])
    for row in np.asarray(turn.players):
        if int(row[fields.index("seat")]) == seat:
            return int(row[fields.index("relation")])
    return None


def encode(v: dict, size: int) -> Tuple[np.ndarray, np.ndarray]:
    """rl/observation.encode_view for two seats at observation version 1 (the champion's): board [size, size, 138]
    and global [397], float32."""
    p = int(v["player"])
    known = np.asarray(v["explored"], dtype=np.int32)
    kb = known.astype(bool)
    n = size * size

    def categorical(name, values):
        return (np.asarray(v[name])[:, None] == np.asarray(values)[None, :]).astype(np.float32) * known[:, None]

    def ownership(name):
        a = np.asarray(v[name])
        return np.stack((kb & (a == 0), kb & (a == p), kb & (a > 0) & (a != p)), -1).astype(np.float32)

    ids = np.arange(n)
    scalars = [known, ids % size / (size - 1), ids // size / (size - 1),
               np.maximum(v["road"], 0), np.maximum(v["structure_level"], 0) / 10,
               np.maximum(v["unit_health"], 0) / 40, np.maximum(v["unit_veteran"], 0), v["detect"]]
    scalars += [v["own_unit_" + k] for k in UNIT_FLAGS]
    scalars += [np.asarray(v["own_unit_kills"]) / 10, np.asarray(v["own_unit_home"]) / n,
                np.asarray(v["own_unit_passenger"]) / 128]
    scalars += [np.asarray(v["own_city_" + k]) / 20 for k in CITY_VALUES]
    scalars += [v["own_city_connected"], v["own_city_riot"]]
    board = np.concatenate((categorical("terrain", range(8)), categorical("resource", range(8)),
                            categorical("structure", STRUCTURES), categorical("unit_type", UNITS),
                            ownership("owner"), ownership("unit_owner"), ownership("capital"),
                            np.stack([np.asarray(s, dtype=np.float32) for s in scalars], -1),
                            np.asarray(v["own_city_rewards"], dtype=np.float32) / 10), -1).astype(np.float32)
    assert board.shape == (n, BOARD_CHANNELS)
    order = [p - 1, 2 - p]
    g = np.concatenate((np.array([v["turn"] / 100, np.log1p(v["stars"]) / 8, p - 1], dtype=np.float64),
                        v["tech"], v["own_monuments"], v["own_built"],
                        *(np.asarray(v[k])[order] for k in RELATIONS))).astype(np.float32)
    assert g.shape == (GLOBAL_ENTRIES,)
    return board.reshape(size, size, BOARD_CHANNELS), g


# --- their action catalog over engine_fast's moves -------------------------------------------------------------------

def catalog_shapes(size: int):
    n = size * size
    return ((n, n), (n, n), (n, 128), (n, 128), (1, 128), (n, 1), (n, 3), (n, 9), (n, 1), (n, 2),
            (n, 1), (n, 1), (n, 1), (n, 1), (1, 18), (1, 1), (1, 1))


def row_to_triple(row, kinds: dict) -> Optional[Tuple[int, int, int]]:
    """The (family, source, target) of their catalog that an engine_fast move row [kind, source, target, option,
    opponent, price] stands for, or None for a move their catalog has no entry for (Resign, which their training
    never allowed, and other tribes' unit abilities)."""
    kind = kinds.get(int(row[0]), "")
    s, t, o = int(row[1]), int(row[2]), int(row[3])
    if kind == "Move":
        return MOVE, s, t
    if kind == "Attack":
        return ATTACK, s, t
    if kind == "Train":
        return SUMMON, t, o
    if kind == "Upgrade":  # a Raft becomes a Rammership, Scoutship or Bomber: their summon onto the Raft
        return SUMMON, (s if s >= 0 else t), o
    if kind == "Build":
        if o in HARVEST_IMPROVEMENTS:
            return HARVEST, t, 0
        if o in FOREST_IMPROVEMENTS:
            return FOREST, t, FOREST_IMPROVEMENTS[o]
        if o == STARFISHING:
            return CAPTURE, t, 0
        return BUILD, t, o
    if kind == "Research":
        return RESEARCH, 0, o
    if kind == "CityReward":
        return REWARD, t, o
    if kind in ("Capture", "ExamineRuins"):
        return CAPTURE, (s if s >= 0 else t), 0
    if kind == "Recover":
        return RECOVER, s, 0
    if kind == "Disembark":
        return RECOVER, s, 1
    if kind == "Promote":
        return PROMOTE, s, 0
    if kind == "Disband":
        return DISBAND, s, 0
    if kind == "HealOthers":
        return HEAL, s, 0
    if kind == "Destroy":
        return DESTROY, t, 0
    if kind == "PeaceRequestResponse":
        return DIPLOMATIC, 0, 2 if o == 1 else 1
    if kind in DIPLOMACY_COLUMNS:
        return DIPLOMATIC, 0, DIPLOMACY_COLUMNS[kind]
    if kind == "EndTurn":
        return END, 0, 0
    return None


@dataclass
class Catalog:
    """The champion's legal catalog in one state: entry (family, source, target) -> engine_fast move row index."""
    entries: Dict[Tuple[int, int, int], int]
    unmapped: Dict[str, int]
    duplicates: int

    def family_mask(self):
        m = np.zeros(FAMILIES, dtype=bool)
        for f, _, _ in self.entries:
            m[f] = True
        return m

    def source_mask(self, family: int, n: int):
        m = np.zeros(n, dtype=bool)
        for f, s, _ in self.entries:
            if f == family:
                m[s] = True
        return m

    def target_mask(self, family: int, source: int, n: int):
        m = np.zeros(max(n, PARAMETER_TARGETS), dtype=bool)
        for f, s, t in self.entries:
            if f == family and s == source:
                m[t] = True
        return m


def catalog(turn) -> Catalog:
    kinds = {int(val): str(k) for k, val in turn.names["kinds"].items()}
    entries: Dict[Tuple[int, int, int], int] = {}
    unmapped: Dict[str, int] = {}
    duplicates = 0
    shapes = catalog_shapes(int(turn.size))
    for i, row in enumerate(np.asarray(turn.moves)):
        tr = row_to_triple(row, kinds)
        if tr is not None and not (0 <= tr[1] < shapes[tr[0]][0] and 0 <= tr[2] < shapes[tr[0]][1]):
            tr = None
        if tr is None:
            name = kinds.get(int(row[0]), str(int(row[0])))
            unmapped[name] = unmapped.get(name, 0) + 1
            continue
        if tr in entries:
            duplicates += 1
            continue
        entries[tr] = i
    return Catalog(entries, unmapped, duplicates)


# --- the policy and the seat -----------------------------------------------------------------------------------------

class ChampionPolicy:
    """Their raw policy: argmax (or a sample) of family, then source, then target, each over the legal entries."""

    def __init__(self, params: Optional[Dict[str, np.ndarray]] = None, sample: bool = False, seed: int = 0):
        self.net = Network(params if params is not None else load_params())
        self.sample = bool(sample)
        self.rng = np.random.default_rng(seed)

    def _pick(self, logits, mask, rng=None):
        """A sample (with `rng` if given, else the policy's own when it samples) or the argmax."""
        lp = log_softmax_masked(logits, mask)
        if rng is not None or self.sample:
            p = np.exp(lp - lp.max())
            p /= p.sum()
            return int((rng if rng is not None else self.rng).choice(len(p), p=p)), lp
        return int(np.argmax(lp)), lp

    def act(self, board, glob, cat: Catalog, size: int):
        """(family, source, target), its log-probability, and the value, for one state."""
        with np.errstate(all="ignore"):  # numpy 2.x on Accelerate flags spurious overflow in float32 matmul
            return self._act(board, glob, cat, size)

    def _act(self, board, glob, cat: Catalog, size: int):
        n = size * size
        tiles, g, value = self.net.encode(board[None], glob[None])
        tiles, g = tiles[0], g[0]
        f, lpf = self._pick(self.net.family_logits(g), cat.family_mask())
        s, lps = self._pick(self.net.source_logits(tiles, f), cat.source_mask(f, n))
        t, lpt = self._pick(self.net.target_logits(tiles, g, f, s), cat.target_mask(f, s, n))
        return (f, s, t), float(lpf[f] + lps[s] + lpt[t]), float(value[0])

    def act_batch(self, boards, globs, cats: List[Catalog], size: int, rngs=None) -> List[Tuple[int, int, int]]:
        """`act` for many states at once: one trunk pass over the batch, then each state's three heads.
        `rngs` (optional, one per state): a state with a generator samples from it, one with None plays as the
        policy does (argmax unless it samples)."""
        n = size * size
        rngs = list(rngs) if rngs is not None else [None] * len(cats)
        with np.errstate(all="ignore"):
            tiles, g, _ = self.net.encode(np.stack(boards), np.stack(globs))
            out = []
            for i, cat in enumerate(cats):
                r = rngs[i]
                f, _ = self._pick(self.net.family_logits(g[i]), cat.family_mask(), r)
                s, _ = self._pick(self.net.source_logits(tiles[i], f), cat.source_mask(f, n), r)
                t, _ = self._pick(self.net.target_logits(tiles[i], g[i], f, s), cat.target_mask(f, s, n), r)
                out.append((f, s, t))
        return out

    def log_probs(self, board, glob, cat: Catalog, size: int) -> Dict[Tuple[int, int, int], float]:
        """log p of every legal entry (the product of the three softmaxes): for validation against their server."""
        n = size * size
        with np.errstate(all="ignore"):
            tiles, g, _ = self.net.encode(board[None], glob[None])
        tiles, g = tiles[0], g[0]
        lpf = log_softmax_masked(self.net.family_logits(g), cat.family_mask())
        out = {}
        for f in np.flatnonzero(cat.family_mask()):
            lps = log_softmax_masked(self.net.source_logits(tiles, int(f)), cat.source_mask(int(f), n))
            for s in np.flatnonzero(cat.source_mask(int(f), n)):
                lpt = log_softmax_masked(self.net.target_logits(tiles, g, int(f), int(s)),
                                         cat.target_mask(int(f), int(s), n))
                for t in np.flatnonzero(cat.target_mask(int(f), int(s), n)):
                    out[(int(f), int(s), int(t))] = float(lpf[f] + lps[s] + lpt[t])
        return out


SPEC = "champion_polybots"


def parse_spec(spec: str) -> dict:
    """`champion_polybots[:sample]`."""
    parts = spec.split(":")
    if parts[0] != SPEC:
        raise ValueError(f"{spec!r}: expected {SPEC}[:sample]")
    opts = {"sample": False}
    for p in parts[1:]:
        if p == "sample":
            opts["sample"] = True
        elif p:
            raise ValueError(f"{spec!r}: unknown option {p!r}")
    return opts


def is_spec(spec: Optional[str]) -> bool:
    return bool(spec) and str(spec).split(":")[0] == SPEC


def _output_row(game, name: str):
    """An EngineGame batch output (`progression`, `city_work`) for its slot, None if the batch has no such output."""
    batch = getattr(game, "batch", None)
    if batch is None or not hasattr(batch, name):
        return None
    try:
        rows = np.asarray(getattr(batch, name)())
    except Exception:  # the batch was built without that output
        return None
    return rows[int(getattr(game, "slot", 0))] if rows.ndim == 2 else None


def progression_row(game):
    return _output_row(game, "progression")


class ChampionSeat:
    """The champion playing one seat of an engine_fast game (pol_env/Tribes/py/polybots_env.EngineGame): `reset`
    at each game, `move_game(game)` -> the index of its move among the game's legal moves. It reads only its own
    view, its own legal moves and (for `detect` alone) the other seat's view, as their engine's observe does."""

    def __init__(self, policy: Optional[ChampionPolicy] = None, sample: bool = False):
        self.policy = policy or ChampionPolicy(sample=sample)
        self.memory = Memory()
        self.counts = {"policy": 0, "unmapped_moves": 0, "fallback": 0}
        self.seconds = 0.0
        self.client = self  # polybots_env closes `seat.client`

    def reset(self, seed: int = 0):
        self.memory = Memory()
        if self.policy.sample:
            self.policy.rng = np.random.default_rng(int(seed))

    def close(self):
        pass

    def move_game(self, game) -> int:
        import time

        t0 = time.perf_counter()
        turn = game.turn()
        other = game.other_turn() if hasattr(game, "other_turn") else None
        index = self.move(turn, other, progression_row(game), _output_row(game, "city_work"))
        self.seconds += time.perf_counter() - t0
        return index

    def move(self, turn, other_turn=None, progression=None, city_work=None) -> int:
        prepared = self.prepare(turn, other_turn, progression, city_work)
        if isinstance(prepared, int):
            return prepared
        v, board, glob, cat = prepared
        triple, _, _ = self.policy.act(board, glob, cat, int(turn.size))
        return self.finish(turn, v, cat, triple)

    def prepare(self, turn, other_turn=None, progression=None, city_work=None):
        """The network's input for this turn, (view, board, glob, catalog), or the move index itself when the
        catalog is empty (a fallback). `move` = prepare, the policy, then `finish`; batched callers (the turn
        search's replies) run the policy on many prepared states at once."""
        v = build_view(turn, other_turn, self.memory, progression, city_work)
        size = int(turn.size)
        board, glob = encode(v, size)
        cat = catalog(turn)
        self.counts["unmapped_moves"] += sum(cat.unmapped.values())
        if not cat.entries:  # nothing their catalog can express (e.g. only Resign / EndMatch left)
            from tools import arena_bot as ab

            self.counts["fallback"] += 1
            return int(ab.heuristic_move(turn))
        return v, board, glob, cat

    def finish(self, turn, v, cat, triple) -> int:
        index = cat.entries[triple]
        kinds = {int(val): str(k) for k, val in turn.names["kinds"].items()}
        self.memory.played(np.asarray(turn.moves)[index], kinds, int(v["turn"]))
        self.counts["policy"] += 1
        return index
