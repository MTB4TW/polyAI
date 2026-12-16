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

# The fast inference path (the end of this file): the same outputs, bit for bit, as the code it replaces (checked by
# tools/check_fast_champion.py on recorded positions and tools/tests/test_fast_champion.py). POLYVISION_FAST_CHAMPION=0
# at start-up runs the original (slow) code; `fast_path(False)` / `set_fast_path(False)` switch it in a process.
# (Case-insensitive: "0", "false", "no" and "off" turn it off; unset or empty leaves it on.)
_FAST = [str(os.environ.get("POLYVISION_FAST_CHAMPION", "1")).strip().lower() not in ("0", "false", "no", "off")]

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
        if _FAST[0] and _fast_trunk_ok(self, board, glob):
            return _encode_trunk_fast(self, board, glob)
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
        if _FAST[0] and tiles.ndim == 2 and tiles.shape[1] == self.width and tiles.dtype == np.float32:
            return _target_logits_fast(self, tiles, g, family, source)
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

    def copy(self) -> "Memory":
        """An independent copy (what copy.deepcopy gives: the same contents in the same order), much cheaper."""
        return Memory(rewards={t: np.array(r) for t, r in self.rewards.items()}, embassy=self.embassy,
                      temple_turn=dict(self.temple_turn), built=set(self.built), monuments=set(self.monuments),
                      resource=dict(self.resource))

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
    if _FAST[0] and _fast_view_ok(turn, other_turn, memory):
        return _build_view_fast(turn, other_turn, memory, progression, city_work)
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
    if _FAST[0] and _fast_encode_ok(v, size):
        return _encode_fast(v, size)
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
    # the fast path's copy of the entries as arrays (family, source, target), in the entries' order; set only by
    # catalog() itself, so it matches `entries` (a Catalog built by hand has none and uses the loops below). It is
    # a snapshot: treat `entries` as read-only once catalog() returns (no caller changes it). A change of its
    # length is caught (_arr returns None and the loops run); a same-length swap of keys is not.
    arrays: Optional[tuple] = field(default=None, repr=False, compare=False)

    def _arr(self):
        a = self.arrays
        return a if _FAST[0] and a is not None and len(a[0]) == len(self.entries) else None

    def family_mask(self):
        a = self._arr()
        if a is not None:
            m = np.zeros(FAMILIES, dtype=bool)
            m[a[0]] = True
            return m
        m = np.zeros(FAMILIES, dtype=bool)
        for f, _, _ in self.entries:
            m[f] = True
        return m

    def source_mask(self, family: int, n: int):
        a = self._arr()
        if a is not None:
            m = np.zeros(n, dtype=bool)
            m[a[1][a[0] == family]] = True
            return m
        m = np.zeros(n, dtype=bool)
        for f, s, _ in self.entries:
            if f == family:
                m[s] = True
        return m

    def target_mask(self, family: int, source: int, n: int):
        a = self._arr()
        if a is not None:
            fam, src, tgt = a
            m = np.zeros(max(n, PARAMETER_TARGETS), dtype=bool)
            m[tgt[(fam == family) & (src == source)]] = True
            return m
        m = np.zeros(max(n, PARAMETER_TARGETS), dtype=bool)
        for f, s, t in self.entries:
            if f == family and s == source:
                m[t] = True
        return m


def catalog(turn) -> Catalog:
    if _FAST[0] and _fast_moves_ok(turn):
        return _catalog_fast(turn)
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

    def _pick(self, logits, mask):
        lp = log_softmax_masked(logits, mask)
        if self.sample:
            p = np.exp(lp - lp.max())
            p /= p.sum()
            return int(self.rng.choice(len(p), p=p)), lp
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

    def act_batch(self, boards, globs, cats: List[Catalog], size: int) -> List[Tuple[int, int, int]]:
        """`act` for many states at once: one trunk pass over the batch, then each state's three heads."""
        if _FAST[0] and not self.sample and len(boards) and _fast_trunk_ok(self.net, boards[0][None], globs[0][None]):
            return _act_batch_fast(self, boards, globs, cats, size)
        n = size * size
        with np.errstate(all="ignore"):
            tiles, g, _ = self.net.encode(np.stack(boards), np.stack(globs))
            out = []
            for i, cat in enumerate(cats):
                f, _ = self._pick(self.net.family_logits(g[i]), cat.family_mask())
                s, _ = self._pick(self.net.source_logits(tiles[i], f), cat.source_mask(f, n))
                t, _ = self._pick(self.net.target_logits(tiles[i], g[i], f, s), cat.target_mask(f, s, n))
                out.append((f, s, t))
        return out

    def log_probs(self, board, glob, cat: Catalog, size: int) -> Dict[Tuple[int, int, int], float]:
        """log p of every legal entry (the product of the three softmaxes): for validation against their server."""
        return self.label(board, glob, cat, size)[0]

    def label(self, board, glob, cat: Catalog, size: int) -> Tuple[Dict[Tuple[int, int, int], float], float]:
        """(log p of every legal entry, the value head's output), from one pass of the trunk: the distillation
        teacher's labels (tools/kevinz_distill/generate.py --engine polybots)."""
        n = size * size
        with np.errstate(all="ignore"):
            tiles, g, value = self.net.encode(board[None], glob[None])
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
        return out, float(np.asarray(value).reshape(-1)[0])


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

    @staticmethod
    def prepare_many(items) -> list:
        """[seat.prepare(turn, other_turn, progression, city_work) for each item (seat, turn, other_turn,
        progression, city_work)], with the views and planes of all the items built at once on the fast path (the
        reply model's lockstep turn prepares every fork of a step: one call instead of one per fork). Each result
        and each seat's memory and counts are those prepare gives; the seats must be distinct objects with distinct
        memories (else it runs prepare item by item)."""
        items = [tuple(it) for it in items]
        if not items:
            return []
        views_in = [(turn, other, seat.memory, prog, work) for seat, turn, other, prog, work in items]
        if not (_FAST[0] and len({id(it[0]) for it in items}) == len(items) and _fast_views_ok(views_in)):
            return [seat.prepare(turn, other, prog, work) for seat, turn, other, prog, work in items]
        arrays: dict = {}
        size = int(items[0][1].size)
        views = _build_views_fast(views_in, arrays)
        boards, globs = encode_views(views, size, arrays)
        out = []
        for (seat, turn, _, _, _), v, board, glob in zip(items, views, boards, globs):
            cat = catalog(turn)
            seat.counts["unmapped_moves"] += sum(cat.unmapped.values())
            if not cat.entries:
                from tools import arena_bot as ab

                seat.counts["fallback"] += 1
                out.append(int(ab.heuristic_move(turn)))
            else:
                out.append((v, board, glob, cat))
        return out

    def finish(self, turn, v, cat, triple) -> int:
        index = cat.entries[triple]
        kinds = (_names_ctx(turn.names).kinds if _FAST[0] and _names_ok(turn.names) else
                 {int(val): str(k) for k, val in turn.names["kinds"].items()})
        self.memory.played(np.asarray(turn.moves)[index], kinds, int(v["turn"]))
        self.counts["policy"] += 1
        return index


# --- the fast path ---------------------------------------------------------------------------------------------------
#
# The same outputs, bit for bit, as the code above (it is what the search's reply model and value head spend their
# time in). Each function below replaces one of the functions above, which call it when _FAST[0] is set and their
# input has the expected form (any other input takes the original code). How it stays exact:
# - integer work (the view, the catalog, the masks) is vectorised; it has no rounding, and every dict / set it fills
#   is filled in the original's order (the memory's dicts, the catalog's entries and unmapped counts);
# - the feature planes are written channel by channel with the original's dtypes (float64 then float32 where the
#   original divides in float64, float32 where it divides in float32);
# - the network keeps every floating-point operation of the original on the same shapes: the same im2col layout and
#   the same stacked matmul (numpy runs one GEMM per (state, row) of the board, so a state's trunk output does not
#   depend on the rest of the batch: chunks of the batch, or only its distinct states, give the same numbers), the
#   layer norm through the same ufunc calls np.mean makes (add.reduce over the last axis, then true_divide by an
#   intp count), the SiLU as x / (1 + exp(-x)) on contiguous arrays, and the pooled / global / critic matmuls on
#   the whole batch as the original (their results may depend on the batch size, so they are never split). What
#   changes is allocation (no padded copy, a reused im2col buffer whose border cells stay zero), in-place ufuncs,
#   Python loops, and work done once per distinct state of a batch (trunk; argmax heads on identical inputs);
# - batched entry points for callers that hold many states at once (ChampionSeat.prepare_many, build_views,
#   encode_views): each state's result is the per-state call's.
# tools/check_fast_champion.py check-champion replays recorded calls through both paths; tools/tests/
# test_fast_champion.py does it on positions of its own.

import contextlib  # noqa: E402
import threading  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402


def set_fast_path(on: bool):
    _FAST[0] = bool(on)


@contextlib.contextmanager
def fast_path(on: bool = True):
    """Run the block on the fast (True) or the original (False) path."""
    old = _FAST[0]
    _FAST[0] = bool(on)
    try:
        yield
    finally:
        _FAST[0] = old


_CTX: Dict[int, tuple] = {}


def _names_ctx(names):
    """Per engine_names dict: its kinds map (code -> name, as the original builds it each call), the plane / field
    indices, and the codes of each move kind."""
    hit = _CTX.get(id(names))
    if hit is not None and hit[0] is names:
        return hit[1]
    kinds = {int(val): str(k) for k, val in names["kinds"].items()}

    def codes(*want):
        return np.array(sorted(c for c, k in kinds.items() if k in want), dtype=np.int64)

    plane = {}
    for i, name in enumerate(list(names["tile_planes"])):
        plane[name] = i
    ctx = _NS(kinds=kinds, plane=plane, scalar_fields=list(names["scalar_fields"]),
              player_fields=list(names["player_fields"]), build=tuple(codes("Build").tolist()),
              reward=tuple(codes("CityReward").tolist()),
              peace_response=tuple(codes("PeaceRequestResponse").tolist()))
    _CTX[id(names)] = (names, ctx)
    return ctx


_NB: Dict[int, np.ndarray] = {}


def _neighbours(size: int) -> np.ndarray:
    """[n, 8] tile indices of each tile's neighbours (adjacency(size)), padded with n (a sentinel)."""
    if size not in _NB:
        n = size * size
        nb = np.full((n, 8), n, dtype=np.int64)
        for t, a in enumerate(adjacency(size)):
            nb[t, :len(a)] = a
        _NB[size] = nb
    return _NB[size]


def _eq_any(a, values):
    """isin(a, values) for a few values, by comparisons (numpy's isin costs tens of microseconds a call)."""
    out = np.zeros(a.shape, dtype=bool)
    for x in values:
        out |= a == x
    return out


def _is_temple(a):
    return (a >= TEMPLES[0]) & (a <= TEMPLES[-1])


def _is_monument(a):
    return (a >= MONUMENTS[0]) & (a <= MONUMENTS[-1])


assert TEMPLES == tuple(range(TEMPLES[0], TEMPLES[-1] + 1))
assert MONUMENTS == tuple(range(MONUMENTS[0], MONUMENTS[-1] + 1))


def _moves2d(turn):
    mv = np.asarray(turn.moves)
    return mv if mv.ndim == 2 and mv.shape[1] >= 4 and mv.dtype.kind in "iu" else None


_NAMES_KEYS = ("kinds", "tile_planes", "scalar_fields", "player_fields")


def _names_ok(names) -> bool:
    """An engine_names dict with every key _names_ctx reads (engine_fast's always has them; anything else takes
    the original code, which reads only the keys it needs)."""
    return isinstance(names, dict) and all(k in names for k in _NAMES_KEYS)


def _fast_moves_ok(turn) -> bool:
    return _moves2d(turn) is not None and _names_ok(turn.names)


def _tiles_ok(turn) -> bool:
    t = np.asarray(turn.tiles)
    size = int(turn.size)
    return t.ndim == 2 and t.shape[1] == size * size and t.dtype.kind in "iu"


def _fast_view_ok(turn, other_turn, memory) -> bool:
    return (type(memory) is Memory and _fast_moves_ok(turn) and _tiles_ok(turn)
            and (other_turn is None or (_tiles_ok(other_turn) and _names_ok(other_turn.names))))


def _relation_fast(turn, ctx, seat: int) -> Optional[int]:
    """_relation on the players rows as Python lists."""
    players = np.asarray(turn.players)
    if players.ndim != 2:
        return _relation(turn, seat)
    si, ri = ctx.player_fields.index("seat"), ctx.player_fields.index("relation")
    for row in players.tolist():
        if int(row[si]) == seat:
            return int(row[ri])
    return None


def _structure_levels_many(imp, level, owner, explored, turns, temple_turns, size):
    """structure_levels of a batch of boards [B, n]: the common structures with array operations, the rare ones
    (temples, windmills, sawmills, forges, markets) only when a board has one."""
    built = explored & (imp > 0)
    out = built.astype(np.int32)  # every other structure: 1
    here = set(imp[built].tolist())
    if CITY in here:
        out = np.where(built & (imp == CITY), np.maximum(level - 1, 0), out)
    if RUIN in here or LIGHTHOUSE in here:
        out[built & ((imp == RUIN) | (imp == LIGHTHOUSE))] = 0
    if here.intersection(TEMPLES):
        tb, tt = np.nonzero(built & _is_temple(imp))
        for b, t in zip(tb.tolist(), tt.tolist()):
            turn = turns[b]
            out[b, t] = int(np.clip(1 + (turn - temple_turns[b].get(int(t), turn)) // 2, 1, 5))
    rare = [k for k in (WINDMILL, SAWMILL, FORGE) if k in here]
    if rare or MARKET in here:
        nb = _neighbours(size)
        pad = np.full((len(imp), 1), -1, dtype=imp.dtype)
        imp_p, own_p = np.concatenate((imp, pad), 1), np.concatenate((owner, pad), 1)

        def around(sel):  # the neighbours of the selected tiles: (states, tiles, their 8 neighbours, same owner)
            sb, st = np.nonzero(sel)
            nbs = nb[st]
            own = owner[sb, st][:, None]
            return sb, st, nbs, (own_p[sb[:, None], nbs] == own) & (own > 0)

        for k in rare:
            sb, st, nbs, same = around(built & (imp == k))
            out[sb, st] = (same & _eq_any(imp_p[sb[:, None], nbs], ADJACENT[k])).sum(-1)
        if MARKET in here:
            sb, st, nbs, same = around(built & (imp == MARKET))
            same &= _eq_any(imp_p[sb[:, None], nbs], ADJACENT[MARKET])
            out[sb, st] = 0
            out_p = np.concatenate((out, np.zeros((len(out), 1), dtype=out.dtype)), 1)
            out[sb, st] = np.minimum((np.maximum(out_p[sb[:, None], nbs], 1) * same).sum(-1), 8)
    return out


def _city_rewards_fast(pl, own_city, level, me: int, memory: Memory, city_work, size: int, pending: set):
    """city_rewards with the per-city work on Python ints."""
    n = size * size
    rewards = np.zeros((n, 9), dtype=np.int32)
    cities = np.flatnonzero(own_city)
    if not len(cities):
        return rewards
    ruling = pl["ruling_city"]
    cols = zip(cities.tolist(), level[cities].tolist(), pl["city_wall"][cities].tolist(),
               pl["city_parks"][cities].tolist(), pl["city_super_units"][cities].tolist(),
               pl["capital_of"][cities].tolist())
    work = None if city_work is None else np.asarray(city_work)
    for t, lv, wall, parks, supers, capital_of in cols:
        lv = int(lv) - int(t in pending)
        chosen = memory.rewards.get(t)
        r = [0] * 9
        r[REWARD_WALL] = int(wall > 0)
        r[REWARD_PARK] = max(int(parks), 0)
        r[REWARD_SUPER_UNIT] = max(int(supers), 0)
        if lv >= 2:
            if chosen is not None and (chosen[REWARD_WORKSHOP] or chosen[REWARD_EXPLORER]):
                r[REWARD_WORKSHOP], r[REWARD_EXPLORER] = int(chosen[REWARD_WORKSHOP]), int(chosen[REWARD_EXPLORER])
            elif work is not None and int(work[t]) >= 0:
                capital = int(capital_of == me)
                r[REWARD_WORKSHOP] = min(max(int(work[t]) - lv - r[REWARD_PARK] - capital, 0), 1)
                r[REWARD_EXPLORER] = 1 - r[REWARD_WORKSHOP]
        if lv >= 3:
            r[REWARD_RESOURCES] = 1 - r[REWARD_WALL]
        if lv >= 4:
            if chosen is not None and (chosen[REWARD_POPULATION] or chosen[REWARD_BORDER]):
                r[REWARD_POPULATION], r[REWARD_BORDER] = int(chosen[REWARD_POPULATION]), int(chosen[REWARD_BORDER])
            else:
                ruled = np.flatnonzero(ruling == t)
                radius = (int(np.max(np.maximum(np.abs(ruled % size - t % size), np.abs(ruled // size - t // size))))
                          if len(ruled) else 1)
                r[REWARD_BORDER] = int(radius >= 2)
                r[REWARD_POPULATION] = 1 - r[REWARD_BORDER]
        rewards[t] = r
    return rewards


_VIEW_ROWS: Dict[int, tuple] = {}


def _view_rows(ctx):
    """Plane indices of the stacked parts of the view."""
    key = id(ctx)
    if key not in _VIEW_ROWS:
        P = ctx.plane
        _VIEW_ROWS[key] = (ctx, {
            "masked": [P[k] for k in ("terrain", "owner", "capital_of", "road", "improvement")],
            "units": [P[k] for k in ("unit_kind", "unit_owner", "unit_health", "unit_veteran")],
            "counts": [P[k] for k in ("unit_moved", "unit_attacked", "unit_kills")],
            "city": [P[k] for k in ("improvement_level", "city_population", "city_progress")]})
    return _VIEW_ROWS[key][1]


_EFFECT_BITS = np.array([EFFECT_POISONED, EFFECT_FROZEN, EFFECT_BOOSTED, EFFECT_INVISIBLE], dtype=np.int32)[:, None]


class _LazyPlanes(dict):
    """The plane dict city_rewards reads (`pl[name]`), as rows of the int32 tiles."""

    def __init__(self, T, P):
        super().__init__()
        self._T, self._P = T, P

    def __missing__(self, name):
        return self._T[self._P[name]]


def _fast_views_ok(items) -> bool:
    """A batch build_view can take: the same board size and engine names everywhere, distinct memories."""
    if not items:
        return False
    t0 = items[0][0]
    names, size = t0.names, int(t0.size)
    other_names = None
    for turn, other, memory, _, _ in items:
        if turn.names is not names or int(turn.size) != size or not _fast_view_ok(turn, other, memory):
            return False
        if np.asarray(turn.tiles).shape != np.asarray(t0.tiles).shape:
            return False
        if other is not None:
            if other_names is None:
                other_names = other.names
            if other.names is not other_names or int(other.size) != size:
                return False
    return len({id(it[2]) for it in items}) == len(items)


def _build_views_fast(items, arrays: Optional[dict] = None) -> List[dict]:
    """[build_view(*item) for item in items] for items (turn, other_turn, memory, progression, city_work) of one
    board size, with the planes of the whole batch handled as stacked arrays (a few numpy calls for many fields
    and states). Each view's arrays are rows of the batch's arrays. `arrays`, a dict, receives those batch arrays
    (for _encode_views_fast)."""
    turn0 = items[0][0]
    ctx = _names_ctx(turn0.names)
    rows = _view_rows(ctx)
    P = ctx.plane
    size = int(turn0.size)
    n = size * size
    B = len(items)
    T = np.stack([np.asarray(it[0].tiles) for it in items]).astype(np.int32)  # [B, planes, n]
    me, turns, stars, techs, moves = [], [], [], [], []
    for it in items:
        turn = it[0]
        sc = dict(zip(ctx.scalar_fields, np.asarray(turn.scalars).tolist()))
        me.append(int(sc["viewer"]))
        turns.append(int(sc["turn"]))
        stars.append(int(sc["stars"]))
        techs.append({int(t) for t in np.asarray(turn.tech).tolist() if int(t) >= 0})
        moves.append(_moves2d(turn))
    memories = [it[2] for it in items]
    # all the batch's moves in one array, with the index of their state
    lens = [len(m) for m in moves]
    if B == 1:
        all_moves, move_state = moves[0], np.zeros(lens[0], dtype=np.int64)
    else:
        all_moves = np.concatenate(moves) if sum(lens) else np.zeros((0, 4), dtype=np.int64)
        move_state = np.repeat(np.arange(B), lens)
    raw_imp, raw_owner, raw_res = T[:, P["improvement"]], T[:, P["owner"]], T[:, P["resource"]]
    explored = T[:, P["explored"]] == 1
    # Memory.see of each state (its own memory; the same dict / set updates in the same order)
    see = explored & (raw_imp <= 0)
    seen_res = np.maximum(raw_res, 0)
    for b, m in enumerate(memories):
        ts = np.flatnonzero(see[b])
        if len(ts):
            m.resource.update(zip(ts.tolist(), seen_res[b, ts].tolist()))
    tb, tt = np.nonzero(explored & _is_temple(raw_imp))
    for b, t in zip(tb.tolist(), tt.tolist()):
        memories[b].temple_turn.setdefault(t, turns[b])
    if len(all_moves):
        hit = _eq_any(all_moves[:, 0], ctx.build) & _is_monument(all_moves[:, 3])
        for b, m in zip(move_state[hit].tolist(), all_moves[hit, 3].tolist()):
            memories[b].monuments.add(int(m))
    vis = explored
    masked = np.where(vis[:, None], T[:, rows["masked"]], -1)           # terrain, owner, capital, road, structure
    imp = masked[:, 4]
    levels = np.where(vis, _structure_levels_many(raw_imp, T[:, P["improvement_level"]], raw_owner, vis, turns,
                                                  [m.temple_turn for m in memories], size), -1)
    built = raw_imp > 0
    res = np.where(built, 0, raw_res)
    rb, rt = np.nonzero(vis & built & (raw_imp != CITY))
    if len(rb):
        res[rb, rt] = [RESOURCE_UNDER.get(k, memories[b].resource.get(t, 0))
                       for b, t, k in zip(rb.tolist(), rt.tolist(), raw_imp[rb, rt].tolist())]
    hide = None  # resource_hidden of each state (by its techs)
    for kind_hidden, unlock in ((CROP, {6, 8, 9}), (METAL, {20, 23, 24}), (STARFISH, {13, 14})):
        rows_hidden = [not (t & unlock) for t in techs]
        if any(rows_hidden):
            h = (res == kind_hidden) & np.array(rows_hidden)[:, None]
            hide = h if hide is None else hide | h
    if hide is not None:
        res = np.where(hide, 0, res)
    resource = np.where(vis, np.maximum(res, 0), -1)
    kind, uown = T[:, P["unit_kind"]], T[:, P["unit_owner"]]
    seen_unit = vis & (kind > 0)
    units = np.where(vis[:, None], np.where(seen_unit[:, None], T[:, rows["units"]], 0), -1)
    me_col = np.array(me, dtype=np.int64)[:, None]
    own_unit = seen_unit & (uown == me_col)
    fx = np.where(own_unit, T[:, P["unit_effects"]], 0)
    flags = ((fx[:, None, :] >> _EFFECT_BITS) & 1).astype(np.int32)    # poison, frozen, boosted, invisible
    counts = np.where(own_unit[:, None], np.maximum(T[:, rows["counts"]], 0), 0)  # moved, attacked, kills
    home = T[:, P["unit_home"]]
    own_home = np.where(own_unit & (home >= 0), home + 1, 0)
    passenger = np.where(own_unit, np.maximum(T[:, P["unit_passenger"]], 0), 0)
    detect = np.zeros((B, n), dtype=np.int32)
    have = [b for b, it in enumerate(items) if it[1] is not None and own_unit[b].any()]
    if have:
        octx = _names_ctx(items[have[0]][1].names)
        OP = octx.plane
        O = (np.asarray(items[have[0]][1].tiles)[None] if len(have) == 1
             else np.stack([np.asarray(items[b][1].tiles) for b in have]))
        them, peace = [], []
        for b in have:
            th = int(dict(zip(octx.scalar_fields, np.asarray(items[b][1].scalars).tolist()))["viewer"])
            them.append(th)
            peace.append(_relation_fast(items[b][0], ctx, th) == RELATION_PEACE)
        them_col = np.array(them, dtype=np.int64)[:, None]
        # the original's int32 planes give the same integers as engine_fast's int16 ones
        hidden = ((O[:, OP["unit_kind"]] > 0) & (O[:, OP["unit_owner"]] == them_col)
                  & (((O[:, OP["unit_effects"]] >> EFFECT_INVISIBLE) & 1) == 1)
                  & ~((kind[have] > 0) & (uown[have] == them_col)) & ~np.array(peace)[:, None])
        hb, ht = np.nonzero(hidden)
        if len(hb):
            near = np.zeros((len(have), n + 1), dtype=bool)
            near[hb, ht] = True
            near = near[:, _neighbours(size)].any(-1)
            detect[have] = (near & own_unit[have]).astype(np.int32)
    own_city = vis & (raw_imp == CITY) & (raw_owner == me_col)
    city = np.where(own_city[:, None], T[:, rows["city"]], 0)          # level, population, progress
    level = city[:, 0]
    pending = [set() for _ in items]
    peace_offer = np.zeros(B, dtype=bool)
    if len(all_moves):
        hit = _eq_any(all_moves[:, 0], ctx.reward)
        for b, t in zip(move_state[hit].tolist(), all_moves[hit, 2].tolist()):
            pending[b].add(t)
        peace_offer[move_state[_eq_any(all_moves[:, 0], ctx.peace_response)]] = True
    rewards = np.stack([_city_rewards_fast(_LazyPlanes(T[b], P), own_city[b], level[b], me[b], memories[b],
                                           items[b][4], size, pending[b]) for b in range(B)])
    connected = np.where(own_city, (T[:, P["city_connected"]] > 0).astype(np.int32), 0)
    production = np.where(own_city, level + rewards[:, :, REWARD_PARK] + rewards[:, :, REWARD_WORKSHOP], 0)
    explored_i = vis.astype(np.int32)
    riot = np.zeros((B, n), dtype=np.int32)
    out = []
    for b, (turn, other_turn, memory, progression, city_work) in enumerate(items):
        v: dict = {"player": me[b], "turn": turns[b], "stars": stars[b]}
        v["explored"] = explored_i[b]
        v["terrain"], v["owner"], v["capital"], v["road"] = masked[b, 0], masked[b, 1], masked[b, 2], masked[b, 3]
        v["structure"] = imp[b]
        v["structure_level"] = levels[b]
        v["resource"] = resource[b]
        v["unit_type"], v["unit_owner"], v["unit_health"], v["unit_veteran"] = units[b]
        v["own_unit_poison"], v["own_unit_frozen"], v["own_unit_boosted"], v["own_unit_invisible"] = flags[b]
        v["own_unit_moved"], v["own_unit_attacked"], v["own_unit_kills"] = counts[b]
        v["own_unit_home"] = own_home[b]
        v["own_unit_passenger"] = passenger[b]
        v["detect"] = detect[b]
        v["own_city_level"] = level[b]
        v["own_city_population"] = city[b, 1]
        v["own_city_progress"] = city[b, 2]
        v["own_city_connected"] = connected[b]
        v["own_city_production"] = production[b]
        v["own_city_riot"] = riot[b]
        v["own_city_rewards"] = rewards[b]
        tech = np.zeros(128, dtype=np.int32)
        tech[[t for t in techs[b] if t < 128]] = 1
        v["tech"] = tech
        prog = parse_progression(progression)
        built_kinds, earned = set(memory.built), set(memory.monuments)
        if prog is not None:
            done = {int(k) for k in prog["monuments"][:, 0] if int(k) > 0}
            tasks = {int(k) for k, completed, _ in prog["tasks"] if int(k) > 0 and int(completed) > 0}
            built_kinds = {k for k in built_kinds if k not in MONUMENTS} | done
            earned = done | {TASK_MONUMENT[k] for k in tasks if k in TASK_MONUMENT} | earned
        built_a, monuments = np.zeros(128, dtype=np.int32), np.zeros(128, dtype=np.int32)
        built_a[sorted(built_kinds)] = 1
        monuments[sorted(earned)] = 1
        v["own_built"], v["own_monuments"] = built_a, monuments
        other = 3 - me[b]
        rel = _relation_fast(turn, ctx, other)
        known = np.zeros(2, dtype=np.int32)
        known[other - 1] = int(rel is not None)
        v["known_players"] = known
        v["peace"] = np.zeros(2, dtype=np.int32)
        v["peace"][other - 1] = int(rel == RELATION_PEACE)
        v["embassies_sent"] = np.zeros(2, dtype=np.int32)
        v["embassies_received"] = np.zeros(2, dtype=np.int32)
        if prog is not None:
            for k in range(2):
                theirs_e, ours_e = (int(x) for x in prog["embassy"][k])
                v["embassies_received"][k], v["embassies_sent"][k] = int(theirs_e > 0), int(ours_e > 0)
        else:
            v["embassies_sent"][other - 1] = int(memory.embassy)
        v["peace_offers"] = np.zeros(2, dtype=np.int32)
        if peace_offer[b]:
            v["peace_offers"][other - 1] = 1
        out.append(v)
    if arrays is not None:
        arrays.update(explored=explored_i, terrain=masked[:, 0], owner=masked[:, 1], capital=masked[:, 2],
                      road=masked[:, 3], structure=imp, structure_level=levels, resource=resource,
                      unit_type=units[:, 0], unit_owner=units[:, 1], unit_health=units[:, 2],
                      unit_veteran=units[:, 3], detect=detect, own_unit_home=own_home, own_unit_passenger=passenger,
                      own_unit_poison=flags[:, 0], own_unit_frozen=flags[:, 1], own_unit_boosted=flags[:, 2],
                      own_unit_invisible=flags[:, 3], own_unit_moved=counts[:, 0], own_unit_attacked=counts[:, 1],
                      own_unit_kills=counts[:, 2], own_city_level=level, own_city_population=city[:, 1],
                      own_city_progress=city[:, 2], own_city_connected=connected, own_city_production=production,
                      own_city_riot=riot, own_city_rewards=rewards, size=size)
    return out


def _build_view_fast(turn, other_turn, memory: Memory, progression=None, city_work=None) -> dict:
    return _build_views_fast([(turn, other_turn, memory, progression, city_work)])[0]


# encode(): channel offsets of the board planes
_SORTED = {"terrain": np.arange(8), "resource": np.arange(8), "structure": np.asarray(STRUCTURES),
           "unit_type": np.asarray(UNITS)}
_OFFSETS = {"terrain": 0, "resource": 8, "structure": 16, "unit_type": 16 + len(STRUCTURES)}
_OWN_OFF = 16 + len(STRUCTURES) + len(UNITS)          # owner, unit_owner, capital: 3 channels each
_SCALAR_OFF = _OWN_OFF + 9                             # 23 scalar channels
_REWARD_OFF = _SCALAR_OFF + 8 + len(UNIT_FLAGS) + 3 + len(CITY_VALUES) + 2
assert _REWARD_OFF + 9 == BOARD_CHANNELS
_BOARD_KEYS = ("explored", "terrain", "resource", "structure", "unit_type", "owner", "unit_owner", "capital", "road",
               "structure_level", "unit_health", "unit_veteran", "detect", "own_unit_kills", "own_unit_home",
               "own_unit_passenger", "own_city_connected", "own_city_riot") + tuple(
    "own_unit_" + k for k in UNIT_FLAGS) + tuple("own_city_" + k for k in CITY_VALUES)
_COORDS: Dict[int, tuple] = {}
# one-hot channel of each value of the categorical fields (terrain, resource, structure, unit_type), -1 for none:
# _ONE_HOT[field, value + 1]; any value outside [-1, 510] has no channel (none of the listed values is there)
_LUT = 512
_ONE_HOT = np.full((len(_SORTED), _LUT), -1, dtype=np.int64)
for _j, (_name, _values) in enumerate(_SORTED.items()):
    for _c, _x in enumerate(_values.tolist()):
        _ONE_HOT[_j, _x + 1] = _OFFSETS[_name] + _c
assert int(max(max(STRUCTURES), max(UNITS))) + 1 < _LUT - 1


def _fast_encode_ok(v, size) -> bool:
    n = int(size) * int(size)
    try:
        return (all(isinstance(v[k], np.ndarray) and v[k].shape == (n,) and v[k].dtype.kind in "iub"
                    for k in _BOARD_KEYS)
                and isinstance(v["own_city_rewards"], np.ndarray) and v["own_city_rewards"].shape == (n, 9)
                and v["own_city_rewards"].dtype.kind in "iub")
    except KeyError:
        return False


def _glob(v):
    p = int(v["player"])
    order = [p - 1, 2 - p]
    g = np.concatenate((np.array([v["turn"] / 100, np.log1p(v["stars"]) / 8, p - 1], dtype=np.float64),
                        v["tech"], v["own_monuments"], v["own_built"],
                        *(np.asarray(v[k])[order] for k in RELATIONS))).astype(np.float32)
    assert g.shape == (GLOBAL_ENTRIES,)
    return g


def _encode_arrays(A: dict, players, size: int):
    """The board planes [B, n, 138] of a batch from its stacked view arrays (A[name]: [B, n]), written channel by
    channel with encode()'s dtypes."""
    n = size * size
    known = np.asarray(A["explored"], dtype=np.int32)
    B = len(known)
    kb = known.astype(bool)
    p = np.asarray(players, dtype=np.int64)[:, None]
    board = np.zeros((B, n, BOARD_CHANNELS), dtype=np.float32)
    cat = np.stack([np.asarray(A[name], dtype=np.int64) for name in _SORTED])      # [4, B, n]
    np.add(cat, 1, out=cat)
    np.clip(cat, 0, _LUT - 1, out=cat)
    channel = _ONE_HOT[np.arange(len(_SORTED))[:, None, None], cat]
    kf, hb, ht = np.nonzero((channel >= 0) & kb)
    board[hb, ht, channel[kf, hb, ht]] = known[hb, ht]  # encode's categorical(): (a == value) * known
    own = np.stack([np.asarray(A[name]) for name in ("owner", "unit_owner", "capital")], 1)  # [B, 3, n]
    p3 = p[:, :, None]
    kb3 = kb[:, None, :]
    owner_planes = np.stack((kb3 & (own == 0), kb3 & (own == p3), kb3 & (own > 0) & (own != p3)), -1)  # [B,3,n,3]
    board[:, :, _OWN_OFF:_OWN_OFF + 9] = owner_planes.transpose(0, 2, 1, 3).reshape(B, n, 9)
    if size not in _COORDS:
        ids = np.arange(n)
        _COORDS[size] = (np.asarray(ids % size / (size - 1), dtype=np.float32),
                         np.asarray(ids // size / (size - 1), dtype=np.float32))
    cx, cy = _COORDS[size]
    s = _SCALAR_OFF
    board[:, :, s] = known
    board[:, :, s + 1] = cx
    board[:, :, s + 2] = cy
    board[:, :, s + 3] = np.maximum(A["road"], 0)
    board[:, :, s + 4] = np.maximum(A["structure_level"], 0) / 10
    board[:, :, s + 5] = np.maximum(A["unit_health"], 0) / 40
    board[:, :, s + 6] = np.maximum(A["unit_veteran"], 0)
    board[:, :, s + 7] = A["detect"]
    for j, k in enumerate(UNIT_FLAGS):
        board[:, :, s + 8 + j] = A["own_unit_" + k]
    s += 8 + len(UNIT_FLAGS)
    board[:, :, s] = np.asarray(A["own_unit_kills"]) / 10
    board[:, :, s + 1] = np.asarray(A["own_unit_home"]) / n
    board[:, :, s + 2] = np.asarray(A["own_unit_passenger"]) / 128
    board[:, :, s + 3:s + 3 + len(CITY_VALUES)] = np.stack([A["own_city_" + k] for k in CITY_VALUES], -1) / 20
    board[:, :, s + 3 + len(CITY_VALUES)] = A["own_city_connected"]
    board[:, :, s + 4 + len(CITY_VALUES)] = A["own_city_riot"]
    board[:, :, _REWARD_OFF:] = np.asarray(A["own_city_rewards"], dtype=np.float32) / 10
    return board.reshape(B, size, size, BOARD_CHANNELS)


def _encode_fast(v: dict, size: int):
    """encode(), written straight into the board."""
    A = {k: v[k][None] for k in _BOARD_KEYS}
    A["own_city_rewards"] = v["own_city_rewards"][None]
    return _encode_arrays(A, [int(v["player"])], size)[0], _glob(v)


def encode_views(views: List[dict], size: int, arrays: Optional[dict] = None):
    """[encode(v, size) for v in views] as two stacked arrays, boards [B, size, size, 138] and globs [B, 397]
    (each row bit-identical to encode's). `arrays`: the batch arrays build_views filled, if it made the views."""
    if not (_FAST[0] and views and all(_fast_encode_ok(v, size) for v in views)):
        out = [encode(v, size) for v in views]
        return np.stack([b for b, _ in out]), np.stack([g for _, g in out])
    if arrays is None or arrays.get("size") != size or len(arrays["explored"]) != len(views):
        arrays = {k: np.stack([v[k] for v in views]) for k in _BOARD_KEYS + ("own_city_rewards",)}
    return _encode_arrays(arrays, [int(v["player"]) for v in views], size), np.stack([_glob(v) for v in views])


def build_views(items) -> List[dict]:
    """[build_view(turn, other_turn, memory, progression, city_work) for each item], batched on the fast path
    (each view bit-identical to build_view's, each memory updated as build_view updates it). The memories must be
    distinct objects for the batch path; otherwise (or on the original path) it runs build_view item by item."""
    items = [tuple(it) for it in items]
    if _FAST[0] and _fast_views_ok(items):
        return _build_views_fast(items)
    return [build_view(*it) for it in items]


# catalog(): the original loop over the rows as Python lists (indexing numpy rows is what made it slow), plus the
# entries as arrays for the masks
_CAT_SHAPES: Dict[int, tuple] = {}


def _catalog_fast(turn) -> Catalog:
    kinds = _names_ctx(turn.names).kinds
    entries: Dict[Tuple[int, int, int], int] = {}
    unmapped: Dict[str, int] = {}
    duplicates = 0
    size = int(turn.size)
    shapes = _CAT_SHAPES.get(size)
    if shapes is None:
        shapes = _CAT_SHAPES[size] = catalog_shapes(size)
    for i, row in enumerate(_moves2d(turn).tolist()):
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
    flat = np.array(list(entries), dtype=np.int64).reshape(-1, 3)
    return Catalog(entries, unmapped, duplicates, arrays=(flat[:, 0], flat[:, 1], flat[:, 2]))


# the network
_CHUNK = 16  # states per pass of the trunk (every trunk op is per state up to the pooling)


def _fast_trunk_ok(net, board, glob) -> bool:
    ok = net.__dict__.get("_fast_ok")
    if ok is None:
        p = net.p
        w = net.width
        ok = (p["stem"].ndim == 4 and p["stem"].shape[:2] == (3, 3)
              and all(p[f"blocks.{k}.{j}"].shape == (3, 3, w, w) for k in range(2) for j in range(2))
              and all(p[k].dtype == np.float32 for k in p))
        net.__dict__["_fast_ok"] = ok
        net.__dict__["_k2d"] = {name: p[name].reshape(-1, p[name].shape[-1]) for name in
                                ("stem", "blocks.0.0", "blocks.0.1", "blocks.1.0", "blocks.1.1")}
    return (ok and isinstance(board, np.ndarray) and board.ndim == 4 and board.shape[0] > 0
            and board.shape[-1] == net.p["stem"].shape[2] and isinstance(glob, np.ndarray) and glob.ndim == 2
            and _trunk_selftest(net, int(board.shape[1]), int(board.shape[2]), int(glob.shape[1])))


def _bits_equal(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _trunk_selftest(net, h: int, w: int, gdim: int) -> bool:
    """Once per (network, board shape) in a process: does the fast trunk give this numpy / BLAS's original
    Network.encode outputs bit for bit? The fast trunk's exactness rests on the stacked matmul [B, h, w, 9c] @
    [9c, K] being one GEMM per (state, row), so that a state's output does not depend on the batch around it
    (chunks of _CHUNK states, distinct states only, a reused im2col buffer). That holds for numpy 2.2 on the Mac
    where it was checked; on any other platform this test decides. It runs the original code and the fast trunk on a
    synthetic batch (2 * _CHUNK + 3 states, random normal and sparse binary boards, repeated states, so it crosses
    the chunk boundary and takes the distinct-states path) and on sub-batches of it; any differing bit -> False, and
    this shape keeps the original code (fast_stats()["trunk_selftest"] says which)."""
    done = net.__dict__.setdefault("_selftest", {})
    key = (h, w, gdim)
    hit = done.get(key)
    if hit is not None:
        return hit
    stem = net.p["stem"]
    shared = _SELFTEST_CACHE.get((id(stem),) + key)  # networks on the same weights share the result
    if shared is not None and shared[0] is stem:
        done[key] = shared[1]
        return shared[1]
    done[key] = False  # while it runs (and if it raises): the original code
    c = int(net.p["stem"].shape[2])
    rng = np.random.default_rng(20261203 + 1000 * h + w)
    bsz = 2 * _CHUNK + 3
    board = rng.standard_normal((bsz, h, w, c)).astype(np.float32)
    board[::3] = (rng.random((len(board[::3]), h, w, c)) < 0.1).astype(np.float32)
    glob = rng.standard_normal((bsz, gdim)).astype(np.float32)
    for a, b in ((5, 1), (_CHUNK + 4, 1), (bsz - 1, 2), (_CHUNK, _CHUNK - 1)):
        board[a], glob[a] = board[b], glob[b]
    ok = True
    gate = _GATE_STATS.get("_fast_trunk_ok")
    failed_before = gate[1] if gate else 0
    try:
        with np.errstate(all="ignore"):
            for sl in (slice(0, bsz), slice(0, 1), slice(0, 3), slice(3, _CHUNK + 5), slice(_CHUNK - 1, bsz)):
                x, g = board[sl], glob[sl]
                net.__dict__["_fast_ok"] = False  # Network.encode takes the original code
                try:
                    slow = net.encode(x, g)
                finally:
                    net.__dict__["_fast_ok"] = True
                fast = _encode_trunk_fast(net, x, g)
                if not all(_bits_equal(u, v) for u, v in zip(slow, fast)):
                    ok = False
                    break
    except Exception:
        ok = False
    if gate:  # the original-code calls above are not the caller's gate failures
        gate[1] = failed_before
    done[key] = ok
    _SELFTEST_CACHE[(id(stem),) + key] = (stem, ok)
    _SELFTEST_RESULTS[f"{h}x{w}"] = ok and _SELFTEST_RESULTS.get(f"{h}x{w}", True)
    return ok


_SELFTEST_CACHE: Dict[tuple, tuple] = {}
_SELFTEST_RESULTS: Dict[str, bool] = {}


_LOCAL = threading.local()  # per thread: the im2col buffers


def _conv3x3_fast(x, kernel2d):
    """_conv3x3: the same im2col matrix (written into a reused buffer whose border cells are always zero, with no
    padded copy) and the same stacked matmul."""
    b, h, w, c = x.shape
    cols_cache = _LOCAL.__dict__.setdefault("cols", {})
    buf = cols_cache.get((h, w, c))
    if buf is None or buf.shape[0] < b:
        buf = cols_cache[(h, w, c)] = np.zeros((max(b, _CHUNK), h, w, 9, c), dtype=np.float32)
    cols = buf[:b]
    for dy in range(3):
        oy = dy - 1
        y0, y1 = max(0, -oy), min(h, h - oy)
        for dx in range(3):
            ox = dx - 1
            x0, x1 = max(0, -ox), min(w, w - ox)
            cols[:, y0:y1, x0:x1, dy * 3 + dx] = x[:, y0 + oy:y1 + oy, x0 + ox:x1 + ox]
    return cols.reshape(b, h, w, 9 * c) @ kernel2d


def _ln_silu_(x, tmp):
    """x = _silu(_layer_norm(x)) in place (tmp: a scratch array of x's shape), with the same ufunc calls."""
    count = np.intp(x.shape[-1])
    mean = np.add.reduce(x, axis=-1, keepdims=True)
    np.true_divide(mean, count, out=mean, casting="unsafe")
    np.subtract(x, mean, out=x)
    np.multiply(x, x, out=tmp)
    var = np.add.reduce(tmp, axis=-1, keepdims=True)
    np.true_divide(var, count, out=var, casting="unsafe")
    np.add(var, 1e-5, out=var)
    np.sqrt(var, out=var)
    np.divide(x, var, out=x)
    np.negative(x, out=tmp)
    np.exp(tmp, out=tmp)
    np.add(tmp, 1.0, out=tmp)
    np.divide(x, tmp, out=x)
    return x


_PROJ: Dict[int, np.ndarray] = {}


def _unique_rows(flat, glob):
    """(representatives, index): the states of a batch with bitwise-identical (board, glob), grouped. The search's
    forks often give the reply model the same position (half of the f3 reply batches' rows are repeats)."""
    bsz = len(flat)
    if bsz == 1:
        return [0], np.zeros(1, dtype=np.int64)
    for d in (flat.shape[1], glob.shape[1]):
        if d not in _PROJ:
            _PROJ[d] = np.random.default_rng(d).standard_normal(d).astype(np.float32)
    with np.errstate(all="ignore"):
        keys = list(zip((flat @ _PROJ[flat.shape[1]]).tolist(), (glob @ _PROJ[glob.shape[1]]).tolist()))
    fb, gb = flat.view(np.uint32), glob.view(np.uint32)
    groups: Dict[tuple, list] = {}
    reps, index = [], np.empty(bsz, dtype=np.int64)
    for i, key in enumerate(keys):
        found = -1
        for r in groups.get(key, ()):
            if np.array_equal(fb[reps[r]], fb[i]) and np.array_equal(gb[reps[r]], gb[i]):
                found = r
                break
        if found < 0:
            found = len(reps)
            reps.append(i)
            groups.setdefault(key, []).append(found)
        index[i] = found
    return reps, index


def _trunk_fast(net, x_in):
    """The residual trunk on [B, h, w, C] float32 -> [B, h, w, width], in chunks of the batch."""
    k2 = net.__dict__["_k2d"]
    bsz, h, w, _ = x_in.shape
    out = np.empty((bsz, h, w, net.width), dtype=np.float32)
    tmp = np.empty((min(bsz, _CHUNK), h, w, net.width), dtype=np.float32)
    for i in range(0, bsz, _CHUNK):
        xb = x_in[i:i + _CHUNK]
        t = tmp[:len(xb)]
        x = _ln_silu_(_conv3x3_fast(xb, k2["stem"]), t)
        for k in range(2):
            hh = _ln_silu_(_conv3x3_fast(x, k2[f"blocks.{k}.0"]), t)
            z = _conv3x3_fast(hh, k2[f"blocks.{k}.1"])
            np.add(x, z, out=z)
            x = _ln_silu_(z, t)
        out[i:i + len(xb)] = x
    return out


def _encode_trunk_fast(net, board, glob, groups=None):
    """Network.encode: the trunk once per distinct state of the batch (each state's trunk output depends on that
    state alone), then the pooled / global / critic part on the whole batch as the original does it (its matmuls
    over the batch are not split). `groups`, a list, receives the batch's (representatives, index)."""
    p = net.p
    x_in = np.asarray(board, dtype=np.float32)
    bsz, h, w, _ = x_in.shape
    glob32 = glob.astype(np.float32)
    reps, index = _unique_rows(x_in.reshape(bsz, -1), np.ascontiguousarray(glob32))
    if groups is not None:
        groups.append((reps, index))
    if len(reps) == bsz:
        out = _trunk_fast(net, x_in)
    else:
        out = _trunk_fast(net, x_in[reps])[index]
    tiles = out.reshape(bsz, -1, net.width)
    pooled = np.concatenate((tiles.mean(1), tiles.max(1), glob32), axis=-1)
    g = _silu(_layer_norm(pooled @ p["global.w"] + p["global.b"]) * p["norm.scale"] + p["norm.bias"])
    critic = _silu(_layer_norm(pooled @ p["critic_hidden.w"] + p["critic_hidden.b"]))
    value = (critic @ p["value.w"] + p["value.b"])[:, 0]
    return tiles, g, value


def _act_batch_fast(policy, boards, globs, cats, size: int):
    """ChampionPolicy.act_batch (argmax): one trunk pass, then the heads once per distinct (tiles, g, catalog) --
    identical inputs give the argmax identical moves."""
    n = size * size
    net = policy.net
    groups: list = []
    with np.errstate(all="ignore"):
        tiles, g, _ = _encode_trunk_fast(net, np.stack(boards), np.stack(globs), groups)
        _, index = groups[0]
        done: Dict[tuple, list] = {}
        out = []
        for i, cat in enumerate(cats):
            key = (int(index[i]), g[i].tobytes())
            triple = None
            for cat_j, triple_j in done.get(key, ()):
                if cat_j is cat or cat_j.entries == cat.entries:
                    triple = triple_j
                    break
            if triple is None:
                f, _ = policy._pick(net.family_logits(g[i]), cat.family_mask())
                s, _ = policy._pick(net.source_logits(tiles[i], f), cat.source_mask(f, n))
                t, _ = policy._pick(net.target_logits(tiles[i], g[i], f, s), cat.target_mask(f, s, n))
                triple = (f, s, t)
                done.setdefault(key, []).append((cat, triple))
            out.append(triple)
    return out


def _target_logits_fast(net, tiles, g, family: int, source: int):
    """Network.target_logits with the parameter families' key matrices cached (they never change)."""
    p = net.p
    pre = np.concatenate((tiles[source], g)) @ p["query.w"] + p["query.b"] + p["family_embedding"][family]
    query = _layer_norm(pre)
    rows = max(tiles.shape[0], PARAMETER_TARGETS)
    cache = net.__dict__.setdefault("_keys", {})
    if family < 2:
        keys = np.zeros((rows, net.width), dtype=np.float32)
        keys[:tiles.shape[0]] = tiles
    else:
        keys = cache.get((family, rows))
        if keys is None:
            keys = np.zeros((rows, net.width), dtype=np.float32)
            keys[:PARAMETER_TARGETS] = p["parameter_embedding"][family][:PARAMETER_TARGETS]
            cache[(family, rows)] = keys
    return keys @ query / np.sqrt(np.float32(net.width))


# --- counters (diagnostics: tools/bench_search.py puts them in its transcripts) --------------------------------------

_GATE_STATS: Dict[str, list] = {}


def _counted(fn):
    """fn (a _fast_*_ok gate) counting its [passed, failed] calls in _GATE_STATS (nested gate calls count too)."""
    import functools

    st = _GATE_STATS.setdefault(fn.__name__, [0, 0])

    @functools.wraps(fn)
    def gate(*a):
        ok = fn(*a)
        st[0 if ok else 1] += 1
        return ok
    return gate


_fast_moves_ok = _counted(_fast_moves_ok)
_fast_view_ok = _counted(_fast_view_ok)
_fast_views_ok = _counted(_fast_views_ok)
_fast_encode_ok = _counted(_fast_encode_ok)
_fast_trunk_ok = _counted(_fast_trunk_ok)


def fast_stats() -> dict:
    """Whether the fast path is on, each gate's [passed, failed] calls so far in this process (a failed call ran the
    original code), and the trunk self-test's result per board shape (False: that shape runs the original trunk)."""
    return {"on": bool(_FAST[0]), "gates": {k: list(v) for k, v in _GATE_STATS.items()},
            "trunk_selftest": dict(_SELFTEST_RESULTS)}
