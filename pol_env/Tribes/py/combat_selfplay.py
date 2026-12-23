"""Self-play opponents for combat (Phase 2): frozen policy snapshots play the learner's opponent instead of SimpleAgent.

How it works
- Java: `PythonEnv.setOpponentAgent("external", ...)` leaves tribe 1's turn to Python (no Java agent runs), and
  `stepByIndex`, `observationJson` and `listActionsJson*` act for whichever tribe is active.
- The wrapper's observation and legal-action code assume the controlled tribe is tribe 0. Rather than changing
  that code, the opponent's (fogged, own-POV) observation and legal actions are relabelled so tribe 1 appears as
  tribe 0 (`swap_tribes`), and an `OpponentView` (a copy of the wrapper with its own per-episode state) encodes
  them exactly as the learner's own inputs are encoded. So a snapshot of the learner plays tribe 1 with the same
  network, observation and action interface it was trained with.
- `CombatLeague` picks the opponent of each game: SimpleAgent with probability `simple_prob`, otherwise a
  snapshot chosen by prioritised fictitious self-play (snapshots the learner beats less often are picked more).

Settings (environment variables, read by the wrapper in combat mode):
  POLYVISION_COMBAT_LEAGUE=1                  enable
  POLYVISION_COMBAT_LEAGUE_SELF_DIR           folder of the learner's own checkpoints (ppo.py sets it when
                                              POLYVISION_COMBAT_LEAGUE_SELF=1)
  POLYVISION_COMBAT_LEAGUE_GLOB               extra snapshot globs, separated by ':' (e.g. other runs)
  POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB        share of games against SimpleAgent (default 0.5)
  POLYVISION_COMBAT_LEAGUE_MAX_SNAPSHOTS      newest snapshots kept in the pool (default 8)
  POLYVISION_COMBAT_LEAGUE_PFSP_POWER         p in (1 - learner win rate)^p (default 2)
  POLYVISION_COMBAT_LEAGUE_MAX_SELF           if > 0: keep every GLOB opponent and the newest N own checkpoints
                                              (instead of the newest MAX_SNAPSHOTS of all; default 0)
  POLYVISION_COMBAT_LEAGUE_OWN_RULES_PROB     share of snapshot games (whose snapshot trained with other optional
                                              wrapper rules, CHANGELOG 090) where the snapshot plays under its own
                                              rules instead of the run's (default 0)
  POLYVISION_COMBAT_LEAGUE_SWAP_PROB          share of games where the learner plays tribe 1 (moves second, the
                                              opponent's usual tribe and start) and the opponent tribe 0 (default 0)
  POLYVISION_COMBAT_LEAGUE_SCRIPTED           a fixed Java opponent beside SimpleAgent, e.g. "polyfish" (greedy port
                                              of HenBOMB/polyfish's move scorer); unset (default): none
  POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB      share of games against it (default 0.25 when SCRIPTED is set); drawn
                                              first, then SIMPLE_PROB and the snapshots share the remaining games
  POLYVISION_COMBAT_LEAGUE_MIX                AlphaStar main-agent matchmaking (MainPlayer.get_match in the AlphaStar
                                              pseudocode, Vinyals et al. 2019), "SELF,PFSP,VERIFY": three shares
                                              summing to 1, e.g. 0.35,0.50,0.15. Unset (default): the league above,
                                              its random stream exactly as before. See "League mix" below.
  POLYVISION_COMBAT_LEAGUE_ANCESTOR           with a mix: the learner's starting checkpoint (--init-from), its oldest
                                              historical snapshot (verification and curriculum; also a PFSP member)
  POLYVISION_COMBAT_LEAGUE_CACHE              with a mix: loaded snapshots kept per worker, least recently used
                                              evicted (default 8)
  POLYVISION_COMBAT_LEAGUE_MIX_MAX_SELF       with a mix or a role (CHANGELOG 225): if > 0, the PFSP pool holds only
                                              the newest N own snapshots, those of age 2N, 4N, 8N, ... (snapshots
                                              back from the newest) and the oldest (the ANCESTOR when set);
                                              cap_own_history. Verification and the curriculum still see every
                                              own snapshot. Unset / 0 (default): all of them
  POLYVISION_COMBAT_LEAGUE_PFSP_STATE         a folder (CHANGELOG 225): the PFSP win-rate table is saved there (one
                                              pfsp_<key>.json per shard / worker, atomic replace) and reloaded on
                                              start, averaged over the files with games halved, so it survives a
                                              --resume (PfspStatePersistence). A relative path is inside the run
                                              folder (ragged trainer). Unset (default): not kept
  POLYVISION_COMBAT_LEAGUE_PFSP_STATE_EVERY   results between writes of that file (default 50)
  POLYVISION_LEAGUE_ROLE                      league roles (CHANGELOG 190, py_rl/cleanrl/cleanrl/league_roles.py):
                                              main (needs a mix; its verification branch checks the main exploiters
                                              first), main_exploiter (plays POLYVISION_COMBAT_LEAGUE_TARGET, falls
                                              back to variance PFSP over _TARGET_HISTORY_GLOB when its win rate
                                              there is <= 0.1) or league_exploiter (squared PFSP over the GLOB pool
                                              plus the fixed bots). Unset (default): nothing changes.
  POLYVISION_COMBAT_LEAGUE_EXPLOITER_GLOB     main: the main exploiters' snapshots (verification, AlphaStar)
  POLYVISION_COMBAT_LEAGUE_SHARE              "process": slot leagues of a shard share one win-rate table also
                                              without a mix (slot_machine.share_league_stats); roles always share
  POLYVISION_LEAGUE_PAIRING                   1: a PairingSampler picks the tribes (and size / seat count) of each
                                              game toward weak cells of a 16x16 learner x opponent tribe table
                                              (main) or toward cells at 20-60% (exploiters); default off
  POLYVISION_LEAGUE_PAIRING_GROUPS            with PAIRING: sample groups of tribes by their starting tech
                                              ("branch": the root of the starting tech's tree branch, ~8 groups over
                                              16 tribes; "start_tech": the exact starting tech), then a tribe
                                              uniformly inside the group; the table stays per tribe. Default off
  POLYVISION_LEAGUE_PAIRING_SHARED            with PAIRING: a pairing table file the trainer keeps (its table
                                              merged over every shard, persisted across restarts); every shard
                                              rebases its table on it when it changes. Default off
  POLYVISION_LEAGUE_PAIRING_HANDBACK          with PAIRING: ':'-separated globs of exploiter snapshots' pairing
                                              files (pool/mexp_c<k>.pairing.json); their games against main, seen
                                              from main's side, join main's cell statistics at
                                              _HANDBACK_WEIGHT (default 0.5) per game, newest _HANDBACK_MAX (4) files.
                                              Default off
  POLYVISION_LEAGUE_PAIRING_RELOAD_EVERY      games between checks of the two files above (default 20)
  POLYVISION_COMBAT_LEAGUE_HISTORY            with a role (CHANGELOG 231): "pool" makes the learner's own historical
                                              players its PUBLISHED league snapshots, POLYVISION_LEAGUE_ROOT/pool/
                                              <prefix>_*.cleanrl_model (main_*, mexp_c*, lexp_c*), plus the ANCESTOR,
                                              instead of every model_checkpoint_* in SELF_DIR: AlphaStar's Historical
                                              players with parent == this agent. Used by the PFSP pool, verification
                                              and the self-play curriculum; SELF_DIR still holds 'latest'. Unset
                                              (default): SELF_DIR checkpoints, as before
  POLYVISION_LEAGUE_EXPLOITER_PFSP_WEIGHTING  league_exploiter only (CHANGELOG 231): its PFSP weighting, "squared"
                                              (default, (1 - x)^PFSP_POWER), "variance" x(1 - x) or "linear" 1 - x.
                                              Other roles ignore it

League mix (POLYVISION_COMBAT_LEAGUE_MIX="SELF,PFSP,VERIFY"; AlphaStar's main agent, one draw u ~ U(0,1) per game):
- u < PFSP: PFSP branch. "All historical players" = every own checkpoint in SELF_DIR (not capped by MAX_SELF or
  MAX_SNAPSHOTS; MIX_MAX_SELF caps them), the ANCESTOR, every GLOB snapshot, and the fixed bots as members: the "simple" opponent (choose()
  returns None; included unless SIMPLE_PROB is 0) and, when the polybots env plays kevinz917's champion
  (add_fixed_bot(CHAMPION_KEY, CHAMPION); included unless SCRIPTED_PROB is 0). Weight (1 - x)^PFSP_POWER ('squared'
  at the default 2), x = the learner's smoothed win rate (wins + 1) / (games + 2) against that member (0.5 unplayed).
  SIMPLE_PROB and SCRIPTED_PROB are not shares any more (one line says so at the first pick).
- u < PFSP + VERIFY: verification branch. Own historical snapshots (ANCESTOR, then own checkpoints by the step in
  the file name), with AlphaStar's remove_monotonic_suffix; if any is left and the lowest win rate is below 0.7, one
  of them by 'squared' PFSP; otherwise it falls through to self-play. (AlphaStar first checks its exploiters: there
  are none here, stage A2.)
- otherwise: self-play against the learner's CURRENT weights, SELF_DIR/latest.cleanrl_model (ppo.py
  --league-latest-every writes it; reloaded when its mtime or size changes). If the learner's smoothed win rate over
  its last 50 games against 'latest' is <= 0.3: curriculum, own historical snapshots weighted x(1 - x)
  ('self_curriculum'); only once there are >= MIN_LATEST_GAMES results, and each curriculum game forgets the oldest
  one, so 'latest' keeps being played (a deviation: literally the window would freeze and trap the worker).
  Missing or unloadable latest: the newest own historical snapshot ('self_fallback_newest'), then PFSP
  ('self_fallback_pfsp').
last_branch is 'pfsp', 'verify', 'self', 'self_curriculum' or a fallback. Results against every member (fixed bots
included) go to `stats`; results against 'latest' to a rolling window. With a mix a result is a score: win 1,
loss 0, no winner (timeout) 0.5, as AlphaStar's payoff counts a draw. Not with the Tribes Java SCRIPTED opponent.

Seat swap: in a swapped game Java's controlled tribe is 1 (`PythonEnv.setControlledTribe`), the opponent moves
first, and `TribesGymEnv` relabels every observation, legal action, score and combat state so the learner still
appears as tribe 0 (same encoder, mask, reward and outcome code). Each side plays MAX_TURNS turns in either seat.
Evaluation never enables the league, so it always has the learner as tribe 0.
"""

from __future__ import annotations

import copy
import glob
import os
import re
from collections import OrderedDict, deque
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import numpy as np

EXTERNAL_OPPONENT = "external"
SIMPLE_OPPONENT = "simple"
# Java opponents the league can add beside SimpleAgent (POLYVISION_COMBAT_LEAGUE_SCRIPTED); PythonEnv.setOpponentAgent names.
SCRIPTED_OPPONENTS = ("polyfish",)
# League labels that are fixed scripted opponents, not snapshots (no PFSP weight).
FIXED_LABELS = (SIMPLE_OPPONENT,) + SCRIPTED_OPPONENTS
# With a league mix the simple opponent is a PFSP member; only 'latest' is never a PFSP draw.
_NO_PFSP_LABELS_MIX = ("self/latest",)
LEAGUE_MIX_ENV_VAR = "POLYVISION_COMBAT_LEAGUE_MIX"
LEAGUE_ANCESTOR_ENV_VAR = "POLYVISION_COMBAT_LEAGUE_ANCESTOR"
# With a mix: stats keys of the fixed bots that are PFSP members (not file paths).
SIMPLE_KEY = "<simple>"
CHAMPION_KEY = "<champion>"
# The learner's current weights (ppo.py --league-latest-every); never matches model_checkpoint_*.cleanrl_model.
LATEST_NAME = "latest.cleanrl_model"
LATEST_WINDOW = 50          # rolling window of games against 'latest' (the same evolving agent across reloads)
SELFPLAY_THRESHOLD = 0.3    # AlphaStar _selfplay_branch: play the current weights while win rate > 0.3
# Deliberate deviation (see docs/winter/a1-alphastar-league.md): the curriculum needs this many recent games vs
# 'latest' before it can trigger, and each curriculum game forgets the oldest of them, so 'latest' is measured again
# and a worker cannot get stuck in the curriculum (the window only changes when 'latest' is played).
MIN_LATEST_GAMES = 20
VERIFY_THRESHOLD = 0.7      # AlphaStar _verification_branch: own history while its lowest win rate < 0.7
_ANNOUNCED: set = set()  # league mix settings already announced in this process
_CHECKPOINT_STEP = re.compile(r"model_checkpoint_(\d+)\.cleanrl_model$")


def parse_league_mix(raw) -> Optional[tuple]:
    """POLYVISION_COMBAT_LEAGUE_MIX "SELF,PFSP,VERIFY" -> three shares (non-negative, summing to 1); unset or
    empty -> None (the plain PFSP league)."""
    raw = str(raw or "").strip()
    if not raw:
        return None
    try:
        shares = tuple(float(x) for x in raw.split(","))
    except ValueError:
        raise ValueError(f"{LEAGUE_MIX_ENV_VAR}={raw!r}: expected three numbers SELF,PFSP,VERIFY") from None
    if len(shares) != 3 or min(shares) < 0.0 or abs(sum(shares) - 1.0) > 1e-6:
        raise ValueError(f"{LEAGUE_MIX_ENV_VAR}={raw!r}: expected three non-negative shares SELF,PFSP,VERIFY "
                         "summing to 1")
    return shares


def remove_monotonic_suffix(win_rates, players):
    """AlphaStar pseudocode (league.py): drop the suffix of `players` (oldest -> newest) along which the win rate
    does not increase; everything if it never increases (all decreasing, or a single player)."""
    win_rates, players = list(win_rates), list(players)
    if not win_rates:
        return win_rates, players
    for i in range(len(win_rates) - 1, 0, -1):
        if win_rates[i - 1] < win_rates[i]:
            return win_rates[:i + 1], players[:i + 1]
    return [], []


def pfsp_probs(win_rates, weighting: str = "squared", power: float = 2.0) -> np.ndarray:
    """AlphaStar pfsp(): 'squared' (1 - x)^power (power 2 = AlphaStar), 'variance' x(1 - x), 'linear' 1 - x;
    uniform when every weight is ~0."""
    x = np.asarray(win_rates, dtype=np.float64)
    if weighting == "squared":
        w = (1.0 - x) ** float(power)
    elif weighting == "variance":
        w = x * (1.0 - x)
    elif weighting == "linear":
        w = 1.0 - x
    else:
        raise ValueError(f"unknown PFSP weighting {weighting!r}")
    total = float(w.sum())
    return w / total if total > 1e-10 else np.full(len(x), 1.0 / max(1, len(x)))


def cap_own_history(history: Sequence[str], n: int) -> List[str]:
    """POLYVISION_COMBAT_LEAGUE_MIX_MAX_SELF (CHANGELOG 225): of the own snapshots `history` (oldest first), keep the
    newest n, the ones whose age (snapshots back from the newest, which has age 0) is 2n, 4n, 8n, ... (log-spaced),
    and the oldest (the ANCESTOR when set). E.g. n=4 of 20: ages 0-3, 8, 16 and 19 (7 kept). n <= 0, or n >= the
    length: everything (unchanged)."""
    history = list(history)
    n = int(n)
    if n <= 0 or len(history) <= n:
        return history
    last = len(history) - 1
    keep = set(range(len(history) - n, len(history))) | {0}
    age = 2 * n
    while age <= last:
        keep.add(last - age)
        age *= 2
    return [history[i] for i in sorted(keep)]


PFSP_STATE_ENV_VAR = "POLYVISION_COMBAT_LEAGUE_PFSP_STATE"
PFSP_STATE_EVERY_ENV_VAR = "POLYVISION_COMBAT_LEAGUE_PFSP_STATE_EVERY"
PFSP_STATE_VERSION = 1
PFSP_STATE_PREFIX = "pfsp_"


def resolve_pfsp_state_dir(run_dir: str, environ=None) -> Optional[str]:
    """POLYVISION_COMBAT_LEAGUE_PFSP_STATE given as a relative path is taken inside the run folder (the ragged trainer
    calls this before it builds the shards, which inherit the environment; a --resume reuses the run folder, so the
    files are found again). Sets the variable to the absolute folder and returns it; None when unset."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(PFSP_STATE_ENV_VAR, "") or "").strip()
    if not raw:
        return None
    path = raw if os.path.isabs(raw) else os.path.join(run_dir, raw)
    environ[PFSP_STATE_ENV_VAR] = os.path.abspath(path)
    return environ[PFSP_STATE_ENV_VAR]


class PfspStatePersistence:
    """POLYVISION_COMBAT_LEAGUE_PFSP_STATE (CHANGELOG 225, opt-in): keeps a league's PFSP win-rate table (`stats`)
    across a trainer --resume. The variable names a folder; every table owner writes its own file
    <folder>/pfsp_<key>.json (key: "shard<slot offset>" in the ragged trainer, set by build_ragged_machine, so one file
    per shard; "worker" when nothing sets it, so legacy env workers share one file, the last writer's table) after
    every POLYVISION_COMBAT_LEAGUE_PFSP_STATE_EVERY (default 50) results it records, written to a temporary name and
    moved into place. On start (lazily, before the first pick or result) the table is the average over every
    pfsp_*.json in the folder (the shards' tables estimate the same win rates), with games and wins halved, so old
    results count but new ones soon outweigh them. Files of an earlier shard count stay and are averaged in (delete
    the folder to start over). A read or write failure is printed once and never stops the worker."""

    def __init__(self, folder: str, every: int = 50, key: Optional[str] = None):
        self.folder = os.path.abspath(folder)
        self.every = max(1, int(every))
        self.key = key
        self.loaded = False
        self.since_write = 0
        self.writes = 0
        self.loaded_files: List[str] = []
        self._warned = False

    @classmethod
    def from_env(cls, environ=None) -> Optional["PfspStatePersistence"]:
        environ = os.environ if environ is None else environ
        folder = str(environ.get(PFSP_STATE_ENV_VAR, "") or "").strip()
        if not folder:
            return None
        every = int(str(environ.get(PFSP_STATE_EVERY_ENV_VAR, "50") or "50"))
        if every < 1:
            raise ValueError(f"{PFSP_STATE_EVERY_ENV_VAR} must be >= 1 (got {every})")
        return cls(folder, every)

    @property
    def path(self) -> str:
        return os.path.join(self.folder, f"{PFSP_STATE_PREFIX}{self.key or 'worker'}.json")

    def _warn(self, what: str, exc: Exception) -> None:
        if not self._warned:
            self._warned = True
            print(f"[LEAGUE] PFSP state {what} failed ({self.folder}): {type(exc).__name__}: {exc}", flush=True)

    def load_into(self, stats: Dict[str, list]) -> int:
        """Once: add the saved tables' average, halved, into `stats` (in place: the dict is shared by a shard's slot
        leagues). Returns the number of files read."""
        import json

        if self.loaded:
            return len(self.loaded_files)
        self.loaded = True
        tables = []
        for p in sorted(glob.glob(os.path.join(self.folder, f"{PFSP_STATE_PREFIX}*.json"))):
            try:
                with open(p, encoding="utf-8") as f:
                    d = json.load(f)
                if int(d.get("version", -1)) != PFSP_STATE_VERSION:
                    continue
                tables.append({str(k): (float(v[0]), float(v[1])) for k, v in d["stats"].items()})
                self.loaded_files.append(p)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                self._warn(f"read of {os.path.basename(p)}", exc)
        if not tables:
            return 0
        scale = 0.5 / len(tables)
        merged: Dict[str, List[float]] = {}
        for t in tables:
            for k, (g, w) in t.items():
                c = merged.setdefault(k, [0.0, 0.0])
                c[0] += g
                c[1] += w
        for k, (g, w) in merged.items():
            cell = stats.setdefault(k, [0, 0])
            cell[0] += g * scale
            cell[1] += w * scale
        print(f"[LEAGUE] PFSP win-rate table: {len(merged)} opponents from {len(tables)} file(s) in {self.folder} "
              "(averaged, games halved)", flush=True)
        return len(tables)

    def write(self, stats: Dict[str, list]) -> Optional[str]:
        import json

        try:
            os.makedirs(self.folder, exist_ok=True)
            path = self.path
            tmp = f"{path}.tmp{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"version": PFSP_STATE_VERSION, "key": self.key or "worker",
                           "stats": {str(k): [float(v[0]), float(v[1])] for k, v in stats.items()}}, f,
                          sort_keys=True)
            os.replace(tmp, path)
        except (OSError, TypeError, ValueError) as exc:
            self._warn("write", exc)
            return None
        self.writes += 1
        self.since_write = 0
        return path

    def recorded(self, stats: Dict[str, list]) -> Optional[str]:
        """One more result in `stats`: writes the file every `every` results."""
        self.since_write += 1
        return self.write(stats) if self.since_write >= self.every else None


class FixedBot:
    """A fixed bot the league can return with a mix (not a snapshot): CHAMPION = kevinz917's champion, played by
    the polybots env itself (reset sees is_champion and plays its kevinz seat)."""

    path = None

    def __init__(self, name: str, is_champion: bool = False):
        self.name = name
        self.is_champion = bool(is_champion)

    def __repr__(self):
        return f"FixedBot({self.name})"


CHAMPION = FixedBot("champion", is_champion=True)

LEAGUE_ROLE_ENV_VAR = "POLYVISION_LEAGUE_ROLE"
LEAGUE_ROLES = ("main", "main_exploiter", "league_exploiter")
LEAGUE_EXPLOITER_ROLES = ("main_exploiter", "league_exploiter")
LEAGUE_PAIRING_ENV_VAR = "POLYVISION_LEAGUE_PAIRING"
TARGET_FALLBACK_THRESHOLD = 0.1  # AlphaStar MainExploiter: play the main agent while the win rate is > 0.1
EXPLOITER_VERIFY_THRESHOLD = 0.3  # AlphaStar MainPlayer._verification_branch: exploiters while min rate < 0.3
_POOL_STEP = re.compile(r"_c?(\d+)\.cleanrl_model$")
# CHANGELOG 231: own history from the league pool (POLYVISION_COMBAT_LEAGUE_HISTORY=pool)
LEAGUE_HISTORY_ENV_VAR = "POLYVISION_COMBAT_LEAGUE_HISTORY"
LEAGUE_HISTORY_MODES = ("pool",)
LEAGUE_ROOT_ENV_VAR = "POLYVISION_LEAGUE_ROOT"
# the published snapshot names of each role (py_rl/cleanrl/cleanrl/league_roles.py ROLE_PREFIX; a test keeps them equal)
LEAGUE_ROLE_PREFIX = {"main": "main", "main_exploiter": "mexp", "league_exploiter": "lexp"}
LEAGUE_EXPLOITER_WEIGHTING_ENV_VAR = "POLYVISION_LEAGUE_EXPLOITER_PFSP_WEIGHTING"
PFSP_WEIGHTINGS = ("squared", "variance", "linear")


def league_role(environ=None) -> Optional[str]:
    """POLYVISION_LEAGUE_ROLE (None when unset); raises on an unknown role."""
    environ = os.environ if environ is None else environ
    role = str(environ.get(LEAGUE_ROLE_ENV_VAR, "") or "").strip().lower()
    if not role:
        return None
    if role not in LEAGUE_ROLES:
        raise ValueError(f"{LEAGUE_ROLE_ENV_VAR}={role!r}: expected one of {LEAGUE_ROLES}")
    return role


# --- tribe pairings (DESIGN 5: 16 x 16 learner tribe x opponent tribe, plus size and seat count) --------------

TRIBE_IDS = tuple(range(2, 18))  # the game's tribe ids (polybots_env validates 2..17)


def _tribe_index(t) -> int:
    t = int(t)
    if t not in TRIBE_IDS:
        raise ValueError(f"tribe id {t}: expected 2..17")
    return t - TRIBE_IDS[0]


PAIRING_TABLE_VERSION = "pairing_table_v1"  # the JSON file format of a saved PairingTable (to_dict / from_dict)
PAIRING_FILE_SUFFIX = ".pairing.json"       # beside a checkpoint: <model>.cleanrl_model.pairing.json; in the pool
#                                             <name>.pairing.json (an exploiter's games against main, for main)
LEAGUE_PAIRING_GROUPS_ENV_VAR = "POLYVISION_LEAGUE_PAIRING_GROUPS"
LEAGUE_PAIRING_SHARED_ENV_VAR = "POLYVISION_LEAGUE_PAIRING_SHARED"
LEAGUE_PAIRING_HANDBACK_ENV_VAR = "POLYVISION_LEAGUE_PAIRING_HANDBACK"
PAIRING_GROUP_MODES = ("branch", "start_tech")


class PairingTable:
    """Learner scores by (learner tribe, opponent tribe) on a 16 x 16 grid, by board size and by seat count.
    Scores are 1 win, 0.5 timeout, 0 loss; rates are smoothed (score + 1) / (games + 2).

    Optional (CHANGELOG 200-204): `delta` (a PairingTable or None) also receives every record, so a table can be
    rebased on a merged table (`rebase`) without losing the games recorded since; `to_dict` / `from_dict` / `merge`
    save, load and add tables."""

    def __init__(self):
        n = len(TRIBE_IDS)
        self.games = np.zeros((n, n), dtype=np.float64)
        self.score = np.zeros((n, n), dtype=np.float64)
        self.size: Dict[int, List[float]] = {}
        self.seats: Dict[int, List[float]] = {}
        self.delta: Optional["PairingTable"] = None

    def record(self, learner: int, opponents, score: float, size: Optional[int] = None,
               seats: Optional[int] = None) -> None:
        score = min(1.0, max(0.0, float(score)))
        opponents = [opponents] if isinstance(opponents, (int, np.integer)) else list(opponents)
        i = _tribe_index(learner)
        for o in opponents:
            j = _tribe_index(o)
            self.games[i, j] += 1.0
            self.score[i, j] += score
        if size is not None:
            c = self.size.setdefault(int(size), [0.0, 0.0])
            c[0] += 1.0
            c[1] += score
        if seats is not None:
            c = self.seats.setdefault(int(seats), [0.0, 0.0])
            c[0] += 1.0
            c[1] += score
        if self.delta is not None:
            self.delta.record(learner, opponents, score, size=size, seats=seats)

    def rate(self, learner: int, opponent: int) -> float:
        i, j = _tribe_index(learner), _tribe_index(opponent)
        return (self.score[i, j] + 1.0) / (self.games[i, j] + 2.0)

    def cell_games(self, learner: int, opponent: int) -> float:
        return float(self.games[_tribe_index(learner), _tribe_index(opponent)])

    @staticmethod
    def _rate(cell) -> float:
        g, s = cell if cell is not None else (0.0, 0.0)
        return (s + 1.0) / (g + 2.0)

    def size_rate(self, size: int) -> float:
        return self._rate(self.size.get(int(size)))

    def seats_rate(self, seats: int) -> float:
        return self._rate(self.seats.get(int(seats)))

    # -- saving, merging, rebasing (CHANGELOG 200-204) ------------------------------------------------------------
    @property
    def total_games(self) -> float:
        return float(self.games.sum())

    def to_dict(self) -> dict:
        return {"version": PAIRING_TABLE_VERSION, "tribe_ids": list(TRIBE_IDS),
                "games": self.games.tolist(), "score": self.score.tolist(),
                "size": {str(k): list(v) for k, v in sorted(self.size.items())},
                "seats": {str(k): list(v) for k, v in sorted(self.seats.items())}}

    @classmethod
    def from_dict(cls, d: dict) -> "PairingTable":
        if not isinstance(d, dict) or d.get("version") != PAIRING_TABLE_VERSION:
            raise ValueError(f"pairing table: expected version {PAIRING_TABLE_VERSION}, got "
                             f"{d.get('version') if isinstance(d, dict) else type(d).__name__!r}")
        if [int(x) for x in d.get("tribe_ids", [])] != list(TRIBE_IDS):
            raise ValueError("pairing table: tribe ids differ from this code's TRIBE_IDS")
        t = cls()
        n = len(TRIBE_IDS)
        g, s = np.asarray(d["games"], dtype=np.float64), np.asarray(d["score"], dtype=np.float64)
        if g.shape != (n, n) or s.shape != (n, n):
            raise ValueError(f"pairing table: expected {n} x {n} arrays")
        t.games, t.score = g, s
        t.size = {int(k): [float(v[0]), float(v[1])] for k, v in (d.get("size") or {}).items()}
        t.seats = {int(k): [float(v[0]), float(v[1])] for k, v in (d.get("seats") or {}).items()}
        return t

    def merge(self, other: "PairingTable", weight: float = 1.0) -> "PairingTable":
        """Add `other`'s games and scores (times `weight`) to this table, in place; returns self."""
        w = float(weight)
        self.games += w * other.games
        self.score += w * other.score
        for mine, theirs in ((self.size, other.size), (self.seats, other.seats)):
            for k, (g, s) in theirs.items():
                c = mine.setdefault(int(k), [0.0, 0.0])
                c[0] += w * g
                c[1] += w * s
        return self

    def copy(self) -> "PairingTable":
        t = PairingTable()
        return t.merge(self)

    def rebase(self, base: "PairingTable") -> None:
        """In place (other slot leagues of the process hold this object): this table becomes `base` plus the games
        recorded since the last rebase (`delta`, which then starts again empty)."""
        delta = self.delta if self.delta is not None else PairingTable()
        self.games = base.games.copy()
        self.score = base.score.copy()
        self.size = {k: list(v) for k, v in base.size.items()}
        self.seats = {k: list(v) for k, v in base.seats.items()}
        self.merge(delta)
        self.delta = PairingTable()

    def opponent_view(self) -> "PairingTable":
        """The same games seen from the other side: cell (b, a) holds the games of cell (a, b) and the complement of
        their scores (games - score). Size and seat marginals are left out (they describe the learner)."""
        t = PairingTable()
        t.games = self.games.T.copy()
        t.score = (self.games - self.score).T.copy()
        return t


def save_pairing_table(path: str, table: PairingTable, extra: Optional[dict] = None) -> str:
    """Write the table as JSON to a temporary name and move it into place (a reader never sees half a file)."""
    import json

    d = table.to_dict()
    if extra:
        d.update({k: v for k, v in extra.items() if k not in d})
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, sort_keys=True)
    os.replace(tmp, path)
    return path


def load_pairing_table(path: str) -> Optional[PairingTable]:
    """The table saved at `path`, or None when the file is missing, unreadable or of another version."""
    import json

    try:
        with open(path, encoding="utf-8") as f:
            return PairingTable.from_dict(json.load(f))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def merge_pairing_tables(paths: Sequence[str], weight: float = 1.0, opponent_view: bool = False) -> PairingTable:
    """The sum of the readable tables at `paths` (each times `weight`; seen from the opponent's side when asked)."""
    out = PairingTable()
    for p in paths:
        t = load_pairing_table(p)
        if t is not None:
            out.merge(t.opponent_view() if opponent_view else t, weight)
    return out


def tribe_groups(mode: str = "branch") -> Dict[int, str]:
    """Tribe id -> group label by its starting tech (POLYVISION_LEAGUE_PAIRING_GROUPS), from our own tables in
    polybots_extra/opponent.py (TRIBE_START_TECH, TECH_PARENT: arena tech ids, checked against the engine by
    tools/tests/test_polybots_extra_opponent.py). 'start_tech': the starting tech itself; 'branch': the root of its
    branch of the standard tree (climbing, fishing, hunting, organization, riding). A starting tech outside our order
    (the special tribes' own techs) stays a raw id ("tech<id>", its own group); no starting tech is "none".
    The 16 tribes give 9 'branch' groups (climbing 3, organization 4, hunting 2, riding 2, fishing 1, none 1, and
    three special-tribe techs); the 12 standard tribes give 6."""
    from pol_env.Tribes.py.polybots_extra import opponent as op

    if mode not in PAIRING_GROUP_MODES:
        raise ValueError(f"pairing groups {mode!r}: expected one of {PAIRING_GROUP_MODES}")
    names = {int(v): k[2:].lower() for k, v in vars(op).items()
             if k.startswith("T_") and isinstance(v, int) and not isinstance(v, bool)}
    out: Dict[int, str] = {}
    for tribe in TRIBE_IDS:
        tech = int(op.TRIBE_START_TECH.get(tribe, 0) or 0)
        if tech == 0:
            out[tribe] = "none"
            continue
        if tech not in names:
            out[tribe] = f"tech{tech}"
            continue
        if mode == "branch":
            seen = set()
            while tech in op.TECH_PARENT and tech not in seen:
                seen.add(tech)
                tech = int(op.TECH_PARENT[tech])
        out[tribe] = names.get(tech, f"tech{tech}")
    return out


def _group_lists(tribes: Sequence[int], groups: Dict[int, str]):
    """(labels, members) of the groups present in `tribes`, in first-appearance order."""
    labels: List[str] = []
    members: Dict[str, List[int]] = {}
    for t in tribes:
        g = groups.get(int(t), f"tribe{int(t)}")
        if g not in members:
            labels.append(g)
            members[g] = []
        members[g].append(int(t))
    return labels, members


class PairingSync:
    """Shard side of a persisted / handed-back pairing table (CHANGELOG 200-204; every part opt-in).
    - shared_path (POLYVISION_LEAGUE_PAIRING_SHARED): the trainer's table, merged over every shard and kept across
      restarts; when the file changes the shard's table is rebased on it (PairingTable.rebase: the file plus the
      shard's own games since the last rebase).
    - handback globs (POLYVISION_LEAGUE_PAIRING_HANDBACK): the newest `handback_max` exploiter pairing files; their
      games against main, seen from main's side (opponent_view), times `handback_weight`, are `prior`: pseudo-games
      the sampler adds to each cell's own games and scores. So main plays more of the matchups an exploiter won.
    Files are checked every `reload_every` samples (the first sample checks)."""

    def __init__(self, shared_path: Optional[str] = None, handback_globs: Sequence[str] = (),
                 handback_weight: float = 0.5, handback_max: int = 4, reload_every: int = 20):
        self.shared_path = os.path.abspath(shared_path) if shared_path else None
        self.handback_globs = [g for g in handback_globs if g]
        self.handback_weight = float(handback_weight)
        self.handback_max = int(handback_max)
        self.reload_every = max(1, int(reload_every))
        if self.handback_weight < 0:
            raise ValueError("POLYVISION_LEAGUE_PAIRING_HANDBACK_WEIGHT must be >= 0")
        self.prior: Optional[PairingTable] = None
        self.prior_files: List[str] = []
        self._calls = 10**9
        self._shared_sig = None
        self._prior_sig = None
        self.rebases = 0

    @staticmethod
    def _sig(path):
        try:
            st = os.stat(path)
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def handback_files(self) -> List[str]:
        files = {p for g in self.handback_globs for p in glob.glob(g)}
        files = sorted(files, key=lambda p: (os.path.getmtime(p) if os.path.exists(p) else 0.0, p))
        return files[-self.handback_max:] if self.handback_max > 0 else files

    def maybe_sync(self, table: PairingTable, force: bool = False) -> bool:
        """Check the files (every reload_every calls); returns True when the table or prior changed."""
        self._calls += 1
        if not force and self._calls < self.reload_every:
            return False
        self._calls = 0
        changed = False
        if self.shared_path:
            sig = self._sig(self.shared_path)
            if sig is not None and sig != self._shared_sig:
                base = load_pairing_table(self.shared_path)
                if base is not None:
                    table.rebase(base)
                    self._shared_sig = sig
                    self.rebases += 1
                    changed = True
            elif table.delta is None:
                table.delta = PairingTable()
        if self.handback_globs:
            files = self.handback_files()
            sig = tuple((p, self._sig(p)) for p in files)
            if sig != self._prior_sig:
                self.prior = merge_pairing_tables(files, self.handback_weight, opponent_view=True) if files else None
                self.prior_files = files
                self._prior_sig = sig
                changed = True
        return changed

    @classmethod
    def from_env(cls, environ=None) -> Optional["PairingSync"]:
        environ = os.environ if environ is None else environ
        shared = str(environ.get(LEAGUE_PAIRING_SHARED_ENV_VAR, "") or "").strip()
        hb = [g for g in str(environ.get(LEAGUE_PAIRING_HANDBACK_ENV_VAR, "") or "").split(":") if g.strip()]
        if not shared and not hb:
            return None
        return cls(shared or None, hb,
                   handback_weight=float(environ.get("POLYVISION_LEAGUE_PAIRING_HANDBACK_WEIGHT", "0.5") or 0.5),
                   handback_max=int(environ.get("POLYVISION_LEAGUE_PAIRING_HANDBACK_MAX", "4") or 4),
                   reload_every=int(environ.get("POLYVISION_LEAGUE_PAIRING_RELOAD_EVERY", "20") or 20))


class PairingSampler:
    """Chooses each game's learner tribe, opponent tribes, board size and seat count from the allowed lists.
    mode 'weak' (main): cell weight (1 - x)^power, x the learner's smoothed score in that cell, so the weakest
    pairings are played most; mode 'band' (exploiters): weight 1 for cells in [band_lo, band_hi] (where an exploiter
    learns fastest), out_weight otherwise. Cells with fewer than min_games games weigh 1 (the floor for unvisited
    cells), and a share eps of the probability is spread uniformly. Size and seats are chosen the same way from
    their own marginal rates.

    Opt-in (CHANGELOG 200-204): `groups` (tribe -> label, tribe_groups()) samples a cell of groups (its games and
    scores summed over the allowed tribes in both groups), then a tribe uniformly inside each group; `sync`
    (PairingSync) rebases the table on the trainer's merged file and adds the exploiters' handed-back games as
    pseudo-games. With neither, sampling is exactly as before."""

    def __init__(self, table: Optional[PairingTable] = None, mode: str = "weak", power: float = 2.0, eps: float = 0.1,
                 min_games: int = 5, band=(0.2, 0.6), out_weight: float = 0.2,
                 rng: Optional[np.random.Generator] = None, groups: Optional[Dict[int, str]] = None,
                 sync: Optional[PairingSync] = None):
        if mode not in ("weak", "band"):
            raise ValueError(f"pairing mode {mode!r}: expected weak or band")
        self.table = table if table is not None else PairingTable()
        self.mode, self.power, self.eps = mode, float(power), float(eps)
        self.min_games, self.band, self.out_weight = int(min_games), tuple(band), float(out_weight)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.groups = dict(groups) if groups else None
        self.sync = sync

    @classmethod
    def from_env(cls, environ=None, rng=None, role: Optional[str] = None) -> Optional["PairingSampler"]:
        environ = os.environ if environ is None else environ
        if str(environ.get(LEAGUE_PAIRING_ENV_VAR, "0") or "0").strip() in ("", "0"):
            return None
        mode = str(environ.get("POLYVISION_LEAGUE_PAIRING_MODE", "") or "").strip().lower()
        if not mode:
            mode = "band" if role in LEAGUE_EXPLOITER_ROLES else "weak"
        gmode = str(environ.get(LEAGUE_PAIRING_GROUPS_ENV_VAR, "") or "").strip().lower()
        groups = tribe_groups(gmode) if gmode not in ("", "0", "off", "none") else None
        return cls(mode=mode, eps=float(environ.get("POLYVISION_LEAGUE_PAIRING_EPS", "0.1")),
                   min_games=int(environ.get("POLYVISION_LEAGUE_PAIRING_MIN_GAMES", "5")), rng=rng, groups=groups,
                   sync=PairingSync.from_env(environ))

    def weight(self, rate: float, games: float) -> float:
        if games < self.min_games:
            return 1.0
        if self.mode == "weak":
            return (1.0 - rate) ** self.power
        return 1.0 if self.band[0] <= rate <= self.band[1] else self.out_weight

    def probs(self, weights) -> np.ndarray:
        w = np.asarray(weights, dtype=np.float64)
        n = len(w)
        w = w / w.sum() if w.sum() > 1e-12 else np.full(n, 1.0 / n)
        return (1.0 - self.eps) * w + self.eps / n

    def _prior(self) -> Optional[PairingTable]:
        return self.sync.prior if self.sync is not None else None

    def cell_stats(self, learners, opponents):
        """(rate, games) summed over every (learner, opponent) tribe pair given, own games plus handed-back ones."""
        t, pr = self.table, self._prior()
        g = s = 0.0
        for a in learners:
            for b in opponents:
                i, j = _tribe_index(a), _tribe_index(b)
                g += t.games[i, j]
                s += t.score[i, j]
                if pr is not None:
                    g += pr.games[i, j]
                    s += pr.score[i, j]
        return (s + 1.0) / (g + 2.0), g

    def _cell_weight(self, a, b) -> float:
        if self._prior() is None:  # exactly the original arithmetic
            t = self.table
            return self.weight(t.rate(a, b), t.cell_games(a, b))
        return self.weight(*self.cell_stats((a,), (b,)))

    def cell_probs(self, learner_tribes, opponent_tribes) -> np.ndarray:
        """Probabilities over (learner, opponent) cells, row-major over the two lists."""
        w = [self._cell_weight(a, b) for a in learner_tribes for b in opponent_tribes]
        return self.probs(w)

    def group_probs(self, learner_tribes, opponent_tribes):
        """With groups: (learner group labels, opponent group labels, members, probabilities row-major)."""
        lg, lm = _group_lists(learner_tribes, self.groups)
        og, om = _group_lists(opponent_tribes, self.groups)
        w = [self.weight(*self.cell_stats(lm[a], om[b])) for a in lg for b in og]
        return lg, og, {**{("l", k): v for k, v in lm.items()}, **{("o", k): v for k, v in om.items()}}, self.probs(w)

    def _pick(self, values, rate_fn, games_fn):
        values = list(values)
        if len(values) == 1:
            return values[0]
        p = self.probs([self.weight(rate_fn(v), games_fn(v)) for v in values])
        return values[int(self.rng.choice(len(values), p=p))]

    def _uniform(self, values):
        values = list(values)
        return values[0] if len(values) == 1 else values[int(self.rng.choice(len(values)))]

    def sample(self, learner_tribes, opponent_tribes, sizes=(11,), seats=(2,), seat_lists=None) -> dict:
        """seat_lists (N players, CHANGELOG 191): the tribe list of each extra opponent k = 2, 3 (default:
        opponent_tribes for every one)."""
        learner_tribes, opponent_tribes = [int(x) for x in learner_tribes], [int(x) for x in opponent_tribes]
        if self.sync is not None:
            self.sync.maybe_sync(self.table)
        t = self.table
        n_seats = int(self._pick(seats, t.seats_rate, lambda s: t.seats.get(int(s), [0.0])[0]))
        size = int(self._pick(sizes, t.size_rate, lambda s: t.size.get(int(s), [0.0])[0]))
        if self.groups is not None:
            return self._sample_grouped(learner_tribes, opponent_tribes, size, n_seats, seat_lists)
        p = self.cell_probs(learner_tribes, opponent_tribes)
        k = int(self.rng.choice(len(p), p=p))
        mine = learner_tribes[k // len(opponent_tribes)]
        theirs = [opponent_tribes[k % len(opponent_tribes)]]
        for k in range(n_seats - 2):  # further opponents: by the same weights, given our tribe
            lst = [int(x) for x in seat_lists[k]] if seat_lists is not None and k < len(seat_lists) and \
                len(seat_lists[k]) else opponent_tribes
            row = self.probs([self._cell_weight(mine, b) for b in lst])
            theirs.append(lst[int(self.rng.choice(len(row), p=row))])
        return {"learner_tribe": mine, "opponent_tribes": theirs, "size": size, "seats": n_seats}

    def _sample_grouped(self, learner_tribes, opponent_tribes, size, n_seats, seat_lists) -> dict:
        lg, og, members, p = self.group_probs(learner_tribes, opponent_tribes)
        k = int(self.rng.choice(len(p), p=p))
        my_group, their_group = lg[k // len(og)], og[k % len(og)]
        mine = self._uniform(members[("l", my_group)])
        theirs = [self._uniform(members[("o", their_group)])]
        mates = members[("l", my_group)]
        for k in range(n_seats - 2):  # further opponents: a group by the same weights given our group, then a tribe
            lst = [int(x) for x in seat_lists[k]] if seat_lists is not None and k < len(seat_lists) and \
                len(seat_lists[k]) else opponent_tribes
            sg, sm = _group_lists(lst, self.groups)
            row = self.probs([self.weight(*self.cell_stats(mates, sm[g])) for g in sg])
            theirs.append(self._uniform(sm[sg[int(self.rng.choice(len(row), p=row))]]))
        return {"learner_tribe": mine, "opponent_tribes": theirs, "size": size, "seats": n_seats,
                "learner_group": my_group, "opponent_group": their_group}


class ScriptedOpponent:
    """A fixed Java opponent picked by the league (no snapshot): PythonEnv.setOpponentAgent(name) plays it."""

    path = None

    def __init__(self, name: str):
        self.name = name
# Wrapper attributes shared (not copied) by the opponent view: the Java bridge, the catalog and large constants.
_SHARED_ATTRS = {"tribes_env", "_catalog", "observation_space", "action_space", "_level_pool"}


# --- relabelling tribes ---------------------------------------------------------------------------------------

def _swap_id(value, a: int, b: int):
    try:
        v = int(value)
    except (TypeError, ValueError):
        return value
    return b if v == a else a if v == b else v


def swap_tribes(obs: dict, actions: Sequence[dict], a: int = 0, b: int = 1, inplace: bool = False):
    """Copies of an observation and its legal actions with tribe ids a and b exchanged everywhere they appear
    (inplace=True edits `obs` and the action dicts themselves; for freshly parsed JSON nobody else holds)."""
    if a == b:
        return obs, list(actions)
    if not inplace:
        obs = copy.deepcopy(obs)
    tribes = obs.get("tribes")
    if isinstance(tribes, dict):
        swapped = {}
        for key, info in tribes.items():
            new_key = str(_swap_id(key, a, b))
            if isinstance(info, dict) and isinstance(info.get("diplomacy"), dict):
                for name, values in info["diplomacy"].items():
                    if isinstance(values, list) and max(a, b) < len(values):
                        values[a], values[b] = values[b], values[a]
            if isinstance(info, dict) and isinstance(info.get("tribesMet"), list):  # tribe inputs (first contact)
                # a new dict: the record may be shared with the engine's cached raw view, which must stay unswapped
                info = {**info, "tribesMet": [_swap_id(t, a, b) for t in info["tribesMet"]]}
            swapped[new_key] = info
        obs["tribes"] = swapped
    for unit in (obs.get("unit") or {}).values():
        if isinstance(unit, dict) and "tribeId" in unit:
            unit["tribeId"] = _swap_id(unit["tribeId"], a, b)
    for city in (obs.get("city") or {}).values():
        if isinstance(city, dict) and "tribeID" in city:
            city["tribeID"] = _swap_id(city["tribeID"], a, b)
    if "activeTribeID" in obs:
        obs["activeTribeID"] = _swap_id(obs["activeTribeID"], a, b)
    out_actions = []
    for act in actions:
        act = act if inplace else dict(act)
        for field in ("tribe_id", "target_tribe_id"):
            if field in act:
                act[field] = _swap_id(act[field], a, b)
        out_actions.append(act)
    return obs, out_actions


def swap_combat_state(state: dict, a: int = 0, b: int = 1) -> dict:
    """`PythonEnv.combatStateJson` output with tribe ids a and b exchanged (in place; returns `state`)."""
    if a == b or not isinstance(state, dict):
        return state
    tribes = state.get("tribes")
    if isinstance(tribes, dict):
        state["tribes"] = {str(_swap_id(k, a, b)): v for k, v in tribes.items()}
    for key in ("units", "cities"):
        for item in state.get(key) or []:
            if isinstance(item, dict) and "tribe" in item:
                item["tribe"] = _swap_id(item["tribe"], a, b)
    return state


# --- the opponent's view -------------------------------------------------------------------------------------

class OpponentView:
    """Encodes the opponent's turn with the wrapper's own code, on a copy of the wrapper with separate state."""

    def __init__(self, wrapper):
        view = copy.copy(wrapper)
        for name, value in vars(wrapper).items():
            if name in _SHARED_ATTRS:
                continue
            if isinstance(value, (dict, list, set)):
                setattr(view, name, copy.deepcopy(value))
            elif isinstance(value, np.ndarray):
                setattr(view, name, value.copy())
        view._controlled_tribe_id = 0
        self.view = view
        self.wrapper = wrapper

    def encode(self, obs: dict, legal_actions: List[dict], opponent_tribe: int = 1):
        """(obs vector, legal ids, valid mask, features, global id -> raw action index) for a relabelled view.

        The view's turn count is the number of turns the opponent has finished, as the learner's own count is:
        moving after the learner (tribe 1) that is one less than the learner's finished turns, moving first equal."""
        v = self.view
        turns = int(getattr(self.wrapper, "_turn_count", 0))
        learner = int(getattr(getattr(self.wrapper, "tribes_env", None), "learner_seat", 0))
        v._turn_count = max(0, turns - 1) if int(opponent_tribe) > learner else turns
        action_mask, id_to_raw, _diag = v._build_action_mask_and_mapping(legal_actions, obs=obs)
        ids, valid, _count = v._build_legal_slot_tensors(action_mask)
        feats = v._build_legal_action_features_padded(ids, valid, id_to_raw, legal_actions, obs)
        vec = v._dict_to_array(obs)
        return vec, np.asarray(ids), np.asarray(valid, dtype=bool), np.asarray(feats, dtype=np.float32), id_to_raw


# --- snapshot opponents --------------------------------------------------------------------------------------

class SnapshotOpponent:
    """A frozen checkpoint that samples its actions (CPU)."""

    def __init__(self, path: str, wrapper, any_size_encoder=None):
        """any_size_encoder (POLYVISION_ANY_SIZE=1, CHANGELOG 191): the run's AnySizeEncoder; the snapshot is checked
        against its any-size interface (padded observation, integer legal columns, geometry exempt) and built with
        its spaces. Older-contract conversions (unit status, tribe inputs, fewer families) are not offered there: an
        any-size league holds any-size checkpoints only. None (default): unchanged."""
        import torch

        from pol_env.Tribes.py.environment_contract import (
            environment_compatibility_metadata, read_checkpoint_metadata, validate_checkpoint_compatibility,
        )
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.obs_normalization import observation_normalization_from_metadata

        self.path = path
        meta = read_checkpoint_metadata(path)
        env_meta = environment_compatibility_metadata(wrapper, actor_mode=meta["actor_mode"],
                                                      max_legal_actions=meta["max_legal_actions"])
        observation_space = wrapper.observation_space
        self.strip = None  # (unit-status slice of the observation, number of base action features)
        self.strip_tribes = None  # the tribe-input slice of the run's observation, for a snapshot without them
        self.id_map = None  # run global id -> this snapshot's id (fewer extra action families), CHANGELOG 090
        if any_size_encoder is not None:
            env_meta = any_size_encoder.metadata(actor_mode=meta["actor_mode"],
                                                 max_legal_actions=meta["max_legal_actions"])
            observation_space, action_space = any_size_encoder.observation_space, any_size_encoder.action_space
        else:
            old_contract = without_unit_status(wrapper, meta, env_meta)
            if old_contract is not None:
                env_meta, observation_space, self.strip = old_contract
            old_contract = without_tribe_inputs(wrapper, meta, env_meta)
            if old_contract is not None:
                env_meta, observation_space, self.strip_tribes = old_contract
            action_space = wrapper.action_space
            fewer = fewer_extra_actions(wrapper, meta, env_meta)
            if fewer is not None:
                env_meta, action_space, self.id_map = fewer
        # Optional wrapper rules (CHANGELOG 090) change what is legal, not what a snapshot sees: a snapshot trained
        # with other rules switched off still plays here, under this run's rules (or its own: choose_rules).
        from pol_env.Tribes.py.environment_contract import rules_off_of_version, with_rules_off
        self.trained_rules_off = rules_off_of_version(meta.get("phase1_environment_version"))
        env_meta = dict(env_meta)
        env_meta["phase1_environment_version"] = with_rules_off(
            env_meta["phase1_environment_version"], rules_off_of_version(meta.get("phase1_environment_version")))
        validate_checkpoint_compatibility(meta, env_meta)  # raises if the snapshot does not fit this environment
        adapter = SimpleNamespace(single_observation_space=observation_space,
                                  single_action_space=action_space)
        from pol_env.Tribes.py.environment_contract import COMBAT_EXTRA_ACTIONS_ENV_VAR, extra_actions_of_version
        previous = os.environ.get("POLYVISION_UNIT_STATUS")
        previous_tribes = os.environ.get("POLYVISION_TRIBE_INPUTS")
        previous_extra = os.environ.get(COMBAT_EXTRA_ACTIONS_ENV_VAR)
        # The composed network builds its action-type table from the snapshot's own extra families.
        os.environ[COMBAT_EXTRA_ACTIONS_ENV_VAR] = ",".join(extra_actions_of_version(meta.get("phase1_environment_version"))) or "none"
        previous_pbx = os.environ.get("POLYVISION_POLYBOTS_EXTRA")
        if self.strip is not None:  # the network sizes itself from the snapshot's layout
            from pol_env.Tribes.py.environment_contract import polybots_extra_of_version, unit_status_of_version
            snap_version = meta.get("phase1_environment_version")
            os.environ["POLYVISION_UNIT_STATUS"] = "1" if unit_status_of_version(snap_version) else "0"
            os.environ["POLYVISION_POLYBOTS_EXTRA"] = "1" if polybots_extra_of_version(snap_version) else "0"
        if self.strip_tribes is not None:
            os.environ["POLYVISION_TRIBE_INPUTS"] = "0"
        try:
            self.agent = make_agent(adapter, network_arch=meta.get("network_arch", "mlp"), actor_mode=meta["actor_mode"],
                                    max_legal_actions=meta["max_legal_actions"],
                                    legal_action_feature_dim=meta["legal_action_feature_dim"],
                                    observation_normalization=observation_normalization_from_metadata(meta))
        finally:
            if previous_extra is None:
                os.environ.pop(COMBAT_EXTRA_ACTIONS_ENV_VAR, None)
            else:
                os.environ[COMBAT_EXTRA_ACTIONS_ENV_VAR] = previous_extra
            if self.strip is not None:
                for key, old in (("POLYVISION_UNIT_STATUS", previous), ("POLYVISION_POLYBOTS_EXTRA", previous_pbx)):
                    if old is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = old
            if self.strip_tribes is not None:
                if previous_tribes is None:
                    os.environ.pop("POLYVISION_TRIBE_INPUTS", None)
                else:
                    os.environ["POLYVISION_TRIBE_INPUTS"] = previous_tribes
        self.agent.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.agent.eval()
        self._torch = torch
        self.generator = torch.Generator().manual_seed(0)
        self.deterministic = False  # True: highest-logit slot (head-to-head evaluation only; the league samples)
        self.temperature = 1.0  # sampling temperature (only tools/search_polybots.py --temperature changes it)
        self.pick_rank = 0  # with deterministic: 0 = the highest logit, 1 = the second (search deviation candidates)

    def reseed(self, seed: int):
        self.generator.manual_seed(int(seed) % (2**31 - 1))

    def _strip_inputs(self, vec, feats):
        """An older snapshot's inputs: the run's observation without the ranges it never had (tribe inputs, unit
        status, polybots extra) and its first `base` legal-action feature columns (see without_unit_status)."""
        flat = np.asarray(vec).reshape(-1)
        if self.strip_tribes is not None:  # the tribe inputs are the run's last values: no other index moves
            start, end = self.strip_tribes
            flat = np.concatenate([flat[:start], flat[end:]])
        if self.strip is None:
            return flat, feats
        ranges, base = self.strip
        keep, at = [], 0
        for start, end in ranges:
            keep.append(flat[at:start])
            at = end
        keep.append(flat[at:])
        return np.concatenate(keep), np.asarray(feats)[:, :base]

    def act_batch(self, items) -> list:
        """Argmax `act` for many states at once (items: (vec, ids, valid, feats)); one network call. Used by the
        turn search's two-ply follow-up turns."""
        torch = self._torch
        vecs, idss, valids, featss, runs = [], [], [], [], []
        for vec, ids, valid, feats in items:
            if self.strip is not None or self.strip_tribes is not None:
                vec, feats = self._strip_inputs(vec, feats)
            run_ids = np.asarray(ids)
            if self.id_map is not None:
                ids, keep = self.id_map(run_ids)
                valid = np.asarray(valid, dtype=bool) & keep
            vecs.append(np.asarray(vec, dtype=np.float32).reshape(-1))
            idss.append(np.asarray(ids))
            valids.append(np.asarray(valid, dtype=bool))
            featss.append(np.asarray(feats, dtype=np.float32))
            runs.append(run_ids)
        with torch.inference_mode():
            dist = self.agent.get_action_distribution(
                torch.as_tensor(np.stack(vecs)),
                legal_global_ids=torch.as_tensor(np.stack(idss), dtype=torch.long),
                legal_action_valid_mask=torch.as_tensor(np.stack(valids)),
                legal_action_features=torch.as_tensor(np.stack(featss)),
            )
            slots = torch.argmax(dist.logits, dim=-1).tolist()
        return [int(run[int(sl)]) for run, sl in zip(runs, slots)]

    def act(self, vec, ids, valid, feats) -> int:
        torch = self._torch
        if self.strip is not None or self.strip_tribes is not None:  # an older snapshot: drop the inputs it never had
            vec, feats = self._strip_inputs(vec, feats)
        run_ids = np.asarray(ids)
        if self.id_map is not None:  # translate to this snapshot's catalog; families it never had are not offered
            ids, keep = self.id_map(run_ids)
            valid = np.asarray(valid, dtype=bool) & keep
        with torch.inference_mode():
            dist = self.agent.get_action_distribution(
                torch.as_tensor(vec, dtype=torch.float32).reshape(1, -1),
                legal_global_ids=torch.as_tensor(ids, dtype=torch.long).reshape(1, -1),
                legal_action_valid_mask=torch.as_tensor(valid, dtype=torch.bool).reshape(1, -1),
                legal_action_features=torch.as_tensor(feats, dtype=torch.float32).unsqueeze(0),
            )
            if self.deterministic and self.pick_rank:
                order = torch.argsort(dist.logits[0], descending=True)
                slot = int(order[min(int(self.pick_rank), int(np.asarray(valid).sum()) - 1)].item())
            elif self.deterministic:
                slot = int(torch.argmax(dist.logits[0]).item())
            elif self.temperature != 1.0:
                probs = torch.softmax(dist.logits[0] / float(self.temperature), dim=-1)
                slot = int(torch.multinomial(probs, 1, generator=self.generator).item())
            else:
                slot = int(torch.multinomial(dist.probs[0], 1, generator=self.generator).item())
        if not valid[slot]:
            raise RuntimeError("Snapshot opponent picked an invalid slot")
        return int(run_ids[slot])


def fewer_extra_actions(wrapper, meta, env_meta):
    """For a snapshot whose catalog has fewer optional extra action families than this run's (CHANGELOG 090):
    (env metadata as the snapshot expects it, its action space, run ids -> (snapshot ids, offered mask)).
    None when the families match. A snapshot with a family this run lacks cannot play here."""
    from pol_env.Tribes.py.environment_contract import extra_actions_of_version, with_extra_actions
    from py_rl.cleanrl.cleanrl.action_types import build_global_action_catalog
    import gymnasium as gym

    run = tuple(getattr(wrapper, "EXTRA_ACTIONS", ()) or ())
    snap = extra_actions_of_version(meta.get("phase1_environment_version"))
    if snap == run:
        return None
    if not set(snap) <= set(run):
        raise ValueError(f"snapshot has extra action families {sorted(set(snap) - set(run))} this run does not offer")
    cat = wrapper._catalog
    snap_cat = build_global_action_catalog(cat.width, cat.height, True, getattr(wrapper, "RULES_VERSION", None), snap)
    base = min(cat.offsets[f] for f in run)  # every id below the first extra block is the same in both catalogs
    blocks = [(cat.offsets[f], snap_cat.offsets.get(f)) for f in run]
    ends = [cat.offsets[f] for f in run[1:]] + [cat.total_size]
    env_meta = dict(env_meta)
    env_meta["phase1_environment_version"] = with_extra_actions(env_meta["phase1_environment_version"], snap)
    env_meta["action_space_n"] = int(snap_cat.total_size)
    env_meta["action_catalog_fingerprint"] = str(snap_cat.fingerprint())

    def translate(ids):
        ids = np.asarray(ids, dtype=np.int64)
        out, keep = ids.copy(), ids < base
        for (start, snap_start), end in zip(blocks, ends):
            inside = (ids >= start) & (ids < end)
            if snap_start is not None:
                out[inside] = ids[inside] - start + snap_start
                keep |= inside
        out[~keep] = 0  # any id: the slot is masked
        return out, keep

    return env_meta, gym.spaces.Discrete(int(snap_cat.total_size)), translate


def without_unit_status(wrapper, meta, env_meta):
    """For a snapshot trained without unit status and/or without the extra polybots inputs (CHANGELOG 115, 117) in
    a run that has them: (env metadata as that snapshot expects it, its observation space, (the (start, end) ranges
    of the run's observation the snapshot does not read, the snapshot's legal-action feature count)). The run's
    features are the snapshot's followed by the newer ones, so the snapshot reads the first columns. None if the
    snapshot reads everything the run encodes."""
    from pol_env.Tribes.py.environment_contract import (
        POLYBOTS_EXTRA_FEATURE_VERSION_SUFFIX, POLYBOTS_EXTRA_VERSION_SUFFIX, UNIT_STATUS_FEATURE_VERSION_SUFFIX,
        UNIT_STATUS_VERSION_SUFFIX, observation_layout, polybots_extra_of_version, unit_status_of_version,
    )
    version = meta.get("phase1_environment_version")
    drop_status = bool(getattr(wrapper, "UNIT_STATUS", False)) and not unit_status_of_version(version)
    drop_extra = bool(getattr(wrapper, "POLYBOTS_EXTRA", False)) and not polybots_extra_of_version(version)
    if not drop_status and not drop_extra:
        return None
    import gymnasium as gym

    layout = observation_layout(int(meta.get("map_width", 11)), int(meta.get("map_height", 11)),
                                getattr(wrapper, "RULES_VERSION", None), getattr(wrapper, "FOG_MEMORY", None),
                                bool(getattr(wrapper, "UNIT_STATUS", False)), bool(getattr(wrapper, "POLYBOTS_EXTRA", False)))
    ranges = []
    if drop_status:
        ranges.append((layout.unit_status_start, layout.unit_status_end))
    if drop_extra:
        ranges += [(layout.polybots_extra_start, layout.polybots_extra_end),
                   (layout.polybots_extra_scalar_start, layout.polybots_extra_scalar_end)]
    ranges = [r for r in ranges if r[1] > r[0]]
    base = int(meta.get("legal_action_feature_dim"))
    env_meta = dict(env_meta)
    version_out = str(env_meta["phase1_environment_version"])
    feature_version = str(env_meta["legal_action_feature_version"])
    if drop_status:
        version_out = version_out.replace(UNIT_STATUS_VERSION_SUFFIX, "")
        feature_version = feature_version.replace(UNIT_STATUS_FEATURE_VERSION_SUFFIX, "")
    if drop_extra:
        version_out = version_out.replace(POLYBOTS_EXTRA_VERSION_SUFFIX, "")
        feature_version = feature_version.replace(POLYBOTS_EXTRA_FEATURE_VERSION_SUFFIX, "")
    env_meta["phase1_environment_version"] = version_out
    env_meta["observation_dim"] = int(env_meta["observation_dim"]) - sum(b - a for a, b in ranges)
    env_meta["legal_action_feature_dim"] = base
    env_meta["legal_action_feature_version"] = feature_version
    space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(int(env_meta["observation_dim"]),), dtype=np.float32)
    return env_meta, space, (tuple(ranges), base)


def without_tribe_inputs(wrapper, meta, env_meta):
    """For a snapshot trained without tribe inputs in a run that has them: (env metadata as that snapshot expects
    it, its observation space, (start, end) of the tribe inputs in the run's observation). None otherwise. They are
    the last values of the observation, so dropping them leaves every other index where the snapshot expects it."""
    from pol_env.Tribes.py.environment_contract import (
        TRIBE_INPUTS_VERSION_SUFFIX, observation_layout, tribe_inputs_of_version,
    )
    if not getattr(wrapper, "TRIBE_INPUTS", False) or tribe_inputs_of_version(meta.get("phase1_environment_version")):
        return None
    import gymnasium as gym

    layout = observation_layout(int(meta.get("map_width", 11)), int(meta.get("map_height", 11)),
                                getattr(wrapper, "RULES_VERSION", None), getattr(wrapper, "FOG_MEMORY", None),
                                bool(getattr(wrapper, "UNIT_STATUS", False)), bool(getattr(wrapper, "POLYBOTS_EXTRA", False)),
                                tribe_inputs=True)
    width = layout.tribe_scalar_end - layout.tribe_scalar_start
    env_meta = dict(env_meta)
    env_meta["phase1_environment_version"] = str(env_meta["phase1_environment_version"]).replace(
        TRIBE_INPUTS_VERSION_SUFFIX, "")
    env_meta["observation_dim"] = int(env_meta["observation_dim"]) - width
    space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(int(env_meta["observation_dim"]),), dtype=np.float32)
    return env_meta, space, (layout.tribe_scalar_start, layout.tribe_scalar_end)


def play_external_turn(wrapper, opponent: SnapshotOpponent, view: OpponentView, max_actions: int = 2000):
    """Play the opponent's whole turn (any tribe but the learner's seat) with `opponent`, through the Java bridge.
    Uses the engine's own tribe ids (relabel=False) and relabels them so the opponent appears as tribe 0."""
    env = wrapper.tribes_env
    java = env._env
    learner = int(getattr(env, "learner_seat", 0))
    for _ in range(int(max_actions)):
        if bool(java.isDone()) or int(java.getActiveTribeID()) == learner:
            return
        active = int(java.getActiveTribeID())
        obs = env.get_observation(relabel=False)
        actions = env.list_actions(relabel=False)
        s_obs, s_actions = swap_tribes(obs, actions, 0, active)
        vec, ids, valid, feats, id_to_raw = view.encode(s_obs, s_actions, opponent_tribe=active)
        gid = opponent.act(vec, ids, valid, feats)
        raw = id_to_raw.get(int(gid))
        if raw is None:
            raise RuntimeError(f"Snapshot opponent chose global id {gid} with no raw action")
        if str(s_actions[int(raw)].get("type", "")).upper() == "END_TURN" and view.view._queued_village_capture_unit_ids:
            play_deferred_village_captures(env, view, active)
            raw = next(i for i, a in enumerate(env.list_actions(relabel=False)) if a.get("type") == "END_TURN")
        java.stepByIndex(int(raw))
    raise RuntimeError("Snapshot opponent exceeded its action budget without ending its turn")


def play_deferred_village_captures(env, view: OpponentView, active: int) -> list:
    """The opponent's half of the wrapper's village-capture rule (register_env step(): with fewer than 2 cities, a
    unit standing on a village is frozen and its CAPTURE is masked; END_TURN captures it first). Without this a
    snapshot opponent with one city could never take a village (CHANGELOG 089). Returns the engine indices played."""
    v = view.view
    queued = set(int(u) for u in v._queued_village_capture_unit_ids)
    done = []
    for _ in range(max(1, len(queued))):
        s_obs, s_actions = swap_tribes(env.get_observation(relabel=False), env.list_actions(relabel=False), 0, active)
        if v._get_city_count(s_obs) >= 2:
            break
        idx = next((i for i, a in enumerate(s_actions) if a.get("type") == "CAPTURE" and v._is_capture_of_village(a, s_obs)
                    and v._parse_unit_id_from_action_repr(str(a.get("repr", ""))) in queued), None)
        if idx is None:
            break
        queued.discard(v._parse_unit_id_from_action_repr(str(s_actions[idx].get("repr", ""))))
        env._env.stepByIndex(int(idx))
        done.append(int(idx))
    v._queued_village_capture_unit_ids = set()
    return done


# --- the league ----------------------------------------------------------------------------------------------

class CombatLeague:
    """Chooses each game's opponent and tracks the learner's results against every snapshot (per env worker)."""

    def __init__(self, environ=None, rng: Optional[np.random.Generator] = None, loader=None):
        environ = os.environ if environ is None else environ
        # loader(path, wrapper) -> SnapshotOpponent; polybots_env passes one that also accepts Tribes checkpoints.
        self.loader = loader or SnapshotOpponent
        self.self_dir = str(environ.get("POLYVISION_COMBAT_LEAGUE_SELF_DIR", "") or "")
        self.globs = [g for g in str(environ.get("POLYVISION_COMBAT_LEAGUE_GLOB", "") or "").split(":") if g]
        self.simple_prob = float(environ.get("POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB", "0.5"))
        self.max_snapshots = int(environ.get("POLYVISION_COMBAT_LEAGUE_MAX_SNAPSHOTS", "8"))
        # > 0: every GLOB opponent stays in the pool and only the newest max_self own checkpoints are kept
        # (MAX_SNAPSHOTS is then ignored). 0 (default): the newest MAX_SNAPSHOTS of all candidates, by mtime.
        self.max_self = int(environ.get("POLYVISION_COMBAT_LEAGUE_MAX_SELF", "0"))
        # with a mix or a role (CHANGELOG 225): > 0 caps the own snapshots in the PFSP pool (cap_own_history)
        self.mix_max_self = int(str(environ.get("POLYVISION_COMBAT_LEAGUE_MIX_MAX_SELF", "0") or "0"))
        if self.mix_max_self < 0:
            raise ValueError("POLYVISION_COMBAT_LEAGUE_MIX_MAX_SELF must be >= 0")
        self.power = float(environ.get("POLYVISION_COMBAT_LEAGUE_PFSP_POWER", "2"))
        self.refresh_every = int(environ.get("POLYVISION_COMBAT_LEAGUE_REFRESH_EVERY", "20"))
        self.swap_prob = float(environ.get("POLYVISION_COMBAT_LEAGUE_SWAP_PROB", "0"))
        self.own_rules_prob = float(environ.get("POLYVISION_COMBAT_LEAGUE_OWN_RULES_PROB", "0"))
        if not 0.0 <= self.own_rules_prob <= 1.0:
            raise ValueError("POLYVISION_COMBAT_LEAGUE_OWN_RULES_PROB must be between 0 and 1")
        if not 0.0 <= self.simple_prob <= 1.0:
            raise ValueError("POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB must be between 0 and 1")
        if not 0.0 <= self.swap_prob <= 1.0:
            raise ValueError("POLYVISION_COMBAT_LEAGUE_SWAP_PROB must be between 0 and 1")
        scripted = str(environ.get("POLYVISION_COMBAT_LEAGUE_SCRIPTED", "") or "").strip().lower()
        if scripted and scripted not in SCRIPTED_OPPONENTS:
            raise ValueError(f"POLYVISION_COMBAT_LEAGUE_SCRIPTED must be one of {SCRIPTED_OPPONENTS} (got {scripted!r})")
        self.scripted = ScriptedOpponent(scripted) if scripted else None
        self.scripted_prob = float(environ.get("POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB", "0.25")) if scripted else 0.0
        if not 0.0 <= self.scripted_prob <= 1.0:
            raise ValueError("POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB must be between 0 and 1")
        self.mix = parse_league_mix(environ.get(LEAGUE_MIX_ENV_VAR))
        self.rng = rng if rng is not None else np.random.default_rng()
        # the branch of the last choose(): "scripted", "simple", "pfsp"; with a mix "pfsp", "verify", "self",
        # "self_curriculum", "self_fallback_newest", "self_fallback_pfsp" or "empty"
        self.last_branch: Optional[str] = None
        self.stats: Dict[str, List[int]] = {}   # path (with a mix also SIMPLE_KEY / CHAMPION_KEY) -> [games, wins]
        self.loaded: "OrderedDict[str, SnapshotOpponent]" = OrderedDict()
        self.rejected: Dict[str, str] = {}
        self.pool: List[str] = []
        self._games_since_refresh = 10**9
        # POLYVISION_COMBAT_LEAGUE_PFSP_STATE (CHANGELOG 225): None unless set; shared with `stats` (share_stats)
        self.pfsp_state = PfspStatePersistence.from_env(environ)
        # --- with a mix only (AlphaStar main agent) ---
        self.fixed_bots: Dict[str, object] = {}  # PFSP members that are not snapshots: key -> what choose() returns
        ancestor = str(environ.get(LEAGUE_ANCESTOR_ENV_VAR, "") or "").strip()
        self.ancestor = os.path.abspath(ancestor) if ancestor else None
        self.cache_size = max(1, int(environ.get("POLYVISION_COMBAT_LEAGUE_CACHE", "8")))
        self.latest_results = deque(maxlen=LATEST_WINDOW)  # learner scores (1 win, 0.5 timeout, 0 loss) vs 'latest'
        self.latest_loads = 0
        self._latest = None          # (stat signature, loaded opponent) of SELF_DIR/latest.cleanrl_model
        self._latest_failed = None   # signature that failed to load (not retried until the file changes)
        self._announced = False
        # --- league roles (POLYVISION_LEAGUE_ROLE, CHANGELOG 190); all None / empty without a role ---
        self.role = league_role(environ)
        target = str(environ.get("POLYVISION_COMBAT_LEAGUE_TARGET", "") or "").strip()
        self.target = os.path.abspath(target) if target else None
        self.target_history_glob = str(environ.get("POLYVISION_COMBAT_LEAGUE_TARGET_HISTORY_GLOB", "") or "")
        self.exploiter_glob = str(environ.get("POLYVISION_COMBAT_LEAGUE_EXPLOITER_GLOB", "") or "")
        self.target_results = deque(maxlen=LATEST_WINDOW)  # main exploiter: scores against the target
        self.share_mode = str(environ.get("POLYVISION_COMBAT_LEAGUE_SHARE", "") or "").strip().lower()
        if self.share_mode not in ("", "process"):
            raise ValueError(f"POLYVISION_COMBAT_LEAGUE_SHARE={self.share_mode!r}: expected process (or unset)")
        self.pairing = PairingSampler.from_env(environ, rng=self.rng, role=self.role)
        if self.role == "main" and self.mix is None:
            raise ValueError(f"{LEAGUE_ROLE_ENV_VAR}=main needs {LEAGUE_MIX_ENV_VAR} (the main agent's SELF,PFSP,VERIFY)")
        if self.role in LEAGUE_EXPLOITER_ROLES and self.mix is not None:
            raise ValueError(f"{LEAGUE_ROLE_ENV_VAR}={self.role} has its own matchmaking: unset {LEAGUE_MIX_ENV_VAR}")
        if self.role == "main_exploiter" and self.target is None:
            raise ValueError(f"{LEAGUE_ROLE_ENV_VAR}=main_exploiter needs POLYVISION_COMBAT_LEAGUE_TARGET "
                             "(the main agent's latest weights)")
        if self.mix is not None or self.role is not None:
            if self.scripted is not None:
                raise ValueError(f"{LEAGUE_MIX_ENV_VAR} / {LEAGUE_ROLE_ENV_VAR} do not support "
                                 f"POLYVISION_COMBAT_LEAGUE_SCRIPTED={scripted!r} (a Tribes Java opponent)")
            if self.simple_prob > 0.0:
                self.fixed_bots[SIMPLE_KEY] = None
        # CHANGELOG 231 (both default off): own history from the league pool; the league exploiter's PFSP weighting
        self.history_glob: Optional[str] = None
        history = str(environ.get(LEAGUE_HISTORY_ENV_VAR, "") or "").strip().lower()
        if history:
            if history not in LEAGUE_HISTORY_MODES:
                raise ValueError(f"{LEAGUE_HISTORY_ENV_VAR}={history!r}: expected one of {LEAGUE_HISTORY_MODES}")
            root = str(environ.get(LEAGUE_ROOT_ENV_VAR, "") or "").strip()
            if self.role is None or not root:
                raise ValueError(f"{LEAGUE_HISTORY_ENV_VAR}={history} needs {LEAGUE_ROLE_ENV_VAR} and {LEAGUE_ROOT_ENV_VAR}")
            self.history_glob = os.path.join(os.path.abspath(root), "pool",
                                             f"{LEAGUE_ROLE_PREFIX[self.role]}_*.cleanrl_model")
        self.pfsp_weighting = "squared"
        weighting = str(environ.get(LEAGUE_EXPLOITER_WEIGHTING_ENV_VAR, "") or "").strip().lower()
        if weighting:
            if weighting not in PFSP_WEIGHTINGS:
                raise ValueError(f"{LEAGUE_EXPLOITER_WEIGHTING_ENV_VAR}={weighting!r}: expected one of {PFSP_WEIGHTINGS}")
            if self.role == "league_exploiter":
                self.pfsp_weighting = weighting
        if self.history_glob or self.pfsp_weighting != "squared":
            key = ("cl231", self.role, self.history_glob, self.pfsp_weighting)
            if key not in _ANNOUNCED:
                _ANNOUNCED.add(key)
                print(f"[LEAGUE] {self.role}: own history "
                      f"{'= ancestor + ' + self.history_glob if self.history_glob else 'from SELF_DIR checkpoints'}; "
                      f"PFSP weighting {self.pfsp_weighting} (CHANGELOG 231)", flush=True)

    @property
    def scoring(self) -> bool:
        """Results are scores (win 1, timeout 0.5, loss 0) and fixed bots are PFSP members: a mix or a role."""
        return self.mix is not None or self.role is not None

    def _usable(self, paths) -> List[str]:
        return sorted({p for p in paths if os.path.isfile(p + ".action_interface.json") and p not in self.rejected},
                      key=lambda p: (os.path.getmtime(p), p))

    def share_stats(self, other: "CombatLeague") -> None:
        """With a mix, batched path (slot_machine.build_shard): use `other`'s win-rate table and its window of results
        against 'latest', so every slot league of a shard samples PFSP from one table (one per shard process, as the
        legacy trainer keeps one per env worker) instead of one per slot (a slot plays few games)."""
        if self.mix is None and self.role is None and self.share_mode != "process":
            raise ValueError(f"shared league statistics need {LEAGUE_MIX_ENV_VAR}, a {LEAGUE_ROLE_ENV_VAR} or "
                             "POLYVISION_COMBAT_LEAGUE_SHARE=process")
        self.stats = other.stats
        self.pfsp_state = other.pfsp_state  # one file per shared table (CHANGELOG 225)
        self.latest_results = other.latest_results
        self.target_results = other.target_results
        if self.pairing is not None and other.pairing is not None:
            self.pairing.table = other.pairing.table
            if other.pairing.sync is not None:  # one set of file checks per process (CHANGELOG 200-204)
                self.pairing.sync = other.pairing.sync

    def own_checkpoints(self) -> List[str]:
        """The learner's own usable checkpoints in self_dir, oldest first."""
        if not self.self_dir:
            return []
        return self._usable(glob.glob(os.path.join(self.self_dir, "model_checkpoint_*.cleanrl_model")))

    def candidates(self) -> List[str]:
        if self.mix is not None or self.role is not None:
            return self.mix_candidates()
        usable = self._usable
        own = self.own_checkpoints()
        fixed = usable(p for pattern in self.globs for p in glob.glob(pattern))
        if self.max_self > 0:
            own_set = set(own)
            return [p for p in fixed if p not in own_set] + own[-self.max_self:]
        paths = usable(own + fixed)
        return paths[-self.max_snapshots:] if self.max_snapshots > 0 else paths

    def refresh(self):
        self.pool = self.candidates()
        self._games_since_refresh = 0

    # --- the league mix (AlphaStar main agent) ------------------------------------------------------------------

    def add_fixed_bot(self, key: str, opponent) -> None:
        """With a mix: a fixed bot (e.g. CHAMPION_KEY -> CHAMPION, played by the polybots env) joins the PFSP pool."""
        if not self.scoring:
            raise ValueError(f"fixed bots join the PFSP pool only with {LEAGUE_MIX_ENV_VAR} or {LEAGUE_ROLE_ENV_VAR}")
        self.fixed_bots[str(key)] = opponent
        self._games_since_refresh = 10**9  # in the pool from the next pick

    def _sidecar_ok(self, path: str) -> bool:
        return path not in self.rejected and os.path.isfile(path) and os.path.isfile(path + ".action_interface.json")

    def own_history(self) -> List[str]:
        """The learner's own historical snapshots, oldest first (absolute paths): the ANCESTOR, then its
        model_checkpoint_<step> files in self_dir ordered by step (not mtime: a resume rewrites mtimes). With
        POLYVISION_COMBAT_LEAGUE_HISTORY=pool (CHANGELOG 231) its published pool snapshots instead, by the step /
        cycle in the name."""
        out = []
        if self.ancestor and self._sidecar_ok(self.ancestor):
            out.append(self.ancestor)
        if self.history_glob:
            return out + [p for p in self._glob_sorted(self.history_glob) if p not in out]
        if self.self_dir:
            own = []
            for p in glob.glob(os.path.join(self.self_dir, "model_checkpoint_*.cleanrl_model")):
                m = _CHECKPOINT_STEP.search(os.path.basename(p))
                p = os.path.abspath(p)
                if m and self._sidecar_ok(p):
                    own.append((int(m.group(1)), p))
            out += [p for _, p in sorted(own) if p not in out]
        return out

    def mix_candidates(self) -> List[str]:
        """All historical players: own history (uncapped, or cap_own_history with MIX_MAX_SELF), GLOB snapshots,
        then the fixed bots' keys."""
        own = self.own_history()
        out = cap_own_history(own, self.mix_max_self)
        # with HISTORY=pool the GLOB (pool/*) also matches the own snapshots: the ones the cap dropped stay out
        seen = set(own) if self.history_glob else set(out)
        for pattern in self.globs:
            for p in sorted(glob.glob(pattern)):
                p = os.path.abspath(p)
                if p not in seen and self._sidecar_ok(p):
                    out.append(p)
                    seen.add(p)
        return out + list(self.fixed_bots)

    def latest_path(self) -> Optional[str]:
        return os.path.join(os.path.abspath(self.self_dir), LATEST_NAME) if self.self_dir else None

    def _is_latest(self, path) -> bool:
        return bool(self.self_dir) and path is not None and os.path.abspath(str(path)) == self.latest_path()

    def win_rate(self, key: str) -> float:
        """The learner's smoothed win rate against a member, (wins + 1) / (games + 2): 0.5 before any game."""
        games, wins = self.stats.get(key, [0, 0])
        return (wins + 1.0) / (games + 2.0)

    def latest_win_rate(self) -> float:
        return (sum(self.latest_results) + 1.0) / (len(self.latest_results) + 2.0)

    def _announce(self):
        if self._announced:
            return
        self._announced = True
        s, p, v = self.mix
        bots = ", ".join(k.strip("<>") for k in self.fixed_bots) or "none"
        key = (self.mix, bots)
        if key in _ANNOUNCED:  # once per process (the batched path has one league per slot)
            return
        _ANNOUNCED.add(key)
        print(f"[LEAGUE] {LEAGUE_MIX_ENV_VAR}={s:g},{p:g},{v:g}: AlphaStar main-agent matchmaking (PFSP {p:g}, "
              f"verification {v:g}, self-play vs latest {s:g}); fixed bots ({bots}) are PFSP members, so "
              "POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB and _SCRIPTED_PROB shares are not used", flush=True)

    def _choose_alphastar(self, wrapper):
        """MainPlayer.get_match: PFSP, else verification (falls through when it has nothing), else self-play."""
        self_share, pfsp_share, verify_share = self.mix
        u = self.rng.random()
        if u < pfsp_share:
            return self._pfsp_branch(wrapper)
        if u < pfsp_share + verify_share:
            opponent = self._verification_branch(wrapper)
            if opponent is not None:
                return opponent
        return self._selfplay_branch(wrapper)

    def _pfsp_branch(self, wrapper, branch: str = "pfsp"):
        while self.pool:
            probs = pfsp_probs([self.win_rate(k) for k in self.pool], self.pfsp_weighting, self.power)
            key = self.pool[int(self.rng.choice(len(self.pool), p=probs))]
            self.last_branch = branch
            if key in self.fixed_bots:
                return self.fixed_bots[key]
            opponent = self._load_cached(key, wrapper)
            if opponent is not None:
                return opponent
        self.last_branch = "empty"  # nothing left at all: the simple opponent plays
        return None

    def _pick_history(self, wrapper, history, rates, weighting, branch):
        history, rates = list(history), list(rates)
        while history:
            i = int(self.rng.choice(len(history), p=pfsp_probs(rates, weighting, self.power)))
            opponent = self._load_cached(history[i], wrapper)
            if opponent is not None:
                self.last_branch = branch
                return opponent
            del history[i], rates[i]
        return None

    def _verification_branch(self, wrapper):
        if self.role == "main" and self.exploiter_glob:  # AlphaStar: exploitation first (stage A2, CHANGELOG 190)
            opponent = self._exploiter_verification_branch(wrapper)
            if opponent is not None:
                return opponent
        history = self.own_history()
        rates, history = remove_monotonic_suffix([self.win_rate(p) for p in history], history)
        if history and min(rates) < VERIFY_THRESHOLD:
            return self._pick_history(wrapper, history, rates, "squared", "verify")
        return None

    def _glob_sorted(self, pattern: str) -> List[str]:
        """Usable snapshots matching pattern, ordered by the step / cycle number in the name, then the name."""
        out = []
        for p in glob.glob(pattern):
            p = os.path.abspath(p)
            if self._sidecar_ok(p):
                m = _POOL_STEP.search(os.path.basename(p))
                out.append((int(m.group(1)) if m else -1, p))
        return [p for _, p in sorted(out)]

    def _exploiter_verification_branch(self, wrapper):
        """MainPlayer._verification_branch, exploitation check: the main exploiters' snapshots, if the lowest win
        rate against them is below 0.3, by 'squared' PFSP."""
        exploiters = self._glob_sorted(self.exploiter_glob)
        rates = [self.win_rate(p) for p in exploiters]
        if exploiters and min(rates) < EXPLOITER_VERIFY_THRESHOLD:
            return self._pick_history(wrapper, exploiters, rates, "squared", "verify_exploiter")
        return None

    def target_win_rate(self) -> float:
        return (sum(self.target_results) + 1.0) / (len(self.target_results) + 2.0)

    def _choose_role(self, wrapper):
        """Exploiter matchmaking (AlphaStar MainExploiter / LeagueExploiter.get_match)."""
        if self.role == "league_exploiter":
            # squared PFSP (or POLYVISION_LEAGUE_EXPLOITER_PFSP_WEIGHTING) over the pool (GLOB) plus the fixed bots
            return self._pfsp_branch(wrapper)
        # main exploiter: the main agent's latest weights while we win > 0.1 of the games against it; otherwise
        # variance PFSP over its past snapshots (non-absorbing: each fallback game forgets the oldest result)
        if len(self.target_results) >= MIN_LATEST_GAMES and self.target_win_rate() <= TARGET_FALLBACK_THRESHOLD:
            history = self._glob_sorted(self.target_history_glob) if self.target_history_glob else []
            opponent = self._pick_history(wrapper, history, [self.win_rate(p) for p in history], "variance",
                                          "target_history")
            if opponent is not None:
                self.target_results.popleft()
                return opponent
        opponent = self._load_latest(wrapper, self.target)
        if opponent is not None:
            self.last_branch = "target"
            return opponent
        return self._pfsp_branch(wrapper, branch="target_fallback_pfsp")

    def _selfplay_branch(self, wrapper):
        if len(self.latest_results) >= MIN_LATEST_GAMES and self.latest_win_rate() <= SELFPLAY_THRESHOLD:
            # the current weights are too strong: curriculum over own history (non-absorbing, see MIN_LATEST_GAMES)
            history = self.own_history()
            opponent = self._pick_history(wrapper, history, [self.win_rate(p) for p in history], "variance",
                                          "self_curriculum")
            if opponent is not None:
                self.latest_results.popleft()
                return opponent
        opponent = self._load_latest(wrapper)
        if opponent is not None:
            self.last_branch = "self"
            return opponent
        for path in reversed(self.own_history()):
            opponent = self._load_cached(path, wrapper)
            if opponent is not None:
                self.last_branch = "self_fallback_newest"
                return opponent
        return self._pfsp_branch(wrapper, branch="self_fallback_pfsp")

    def _load_latest(self, wrapper, path: Optional[str] = None):
        """SELF_DIR/latest.cleanrl_model (or `path`: the main exploiter's target), reloaded when its mtime or size
        changes; None if absent. A load failure (e.g. a race with the writer) keeps the previous load, if any, and
        is not retried until the file changes."""
        path = path or self.latest_path()
        if path is None:
            return None
        try:
            st = os.stat(path)
            if not os.path.isfile(path + ".action_interface.json"):
                return None
        except OSError:
            return self._latest[1] if self._latest is not None else None
        sig = (st.st_mtime_ns, st.st_size)
        if self._latest is not None and self._latest[0] == sig:
            return self._latest[1]
        if self._latest_failed == sig:
            return self._latest[1] if self._latest is not None else None
        try:
            opponent = self.loader(path, wrapper)
        except Exception as exc:  # never crash a worker on the writer's race: keep what we had
            self._latest_failed = sig
            print(f"[LEAGUE] latest weights not loadable, keeping the previous ones: {type(exc).__name__}: {exc}",
                  flush=True)
            return self._latest[1] if self._latest is not None else None
        self._latest = (sig, opponent)
        self.latest_loads += 1
        return opponent

    def _load_cached(self, path: str, wrapper):
        """With a mix: the snapshot at path from a least-recently-used cache of cache_size (the pool is uncapped);
        None if it cannot load (then it is rejected and never offered again)."""
        if path in self.loaded:
            self.loaded.move_to_end(path)
            return self.loaded[path]
        try:
            opponent = self.loader(path, wrapper)
        except Exception as exc:
            self._reject(path, exc)
            return None
        self.loaded[path] = opponent
        while len(self.loaded) > self.cache_size:
            self.loaded.popitem(last=False)
        return opponent

    def _reject(self, path: str, exc: Exception):
        self.rejected[path] = f"{type(exc).__name__}: {exc}"
        if path in self.pool:
            self.pool.remove(path)
        # Once per path (it is never offered again), so a fixed LEAGUE_GLOB opponent cannot vanish quietly.
        print(f"[LEAGUE] snapshot rejected, not offered again: {path}: {self.rejected[path]}", flush=True)

    # --- choosing --------------------------------------------------------------------------------------------

    def choose(self, wrapper):
        """None = SimpleAgent; a ScriptedOpponent (POLYVISION_COMBAT_LEAGUE_SCRIPTED); otherwise a loaded snapshot.
        With a mix also CHAMPION (a fixed bot added with add_fixed_bot). Without a scripted opponent and without a
        mix the random stream is the same as before either existed."""
        self._load_pfsp_state()
        if self._games_since_refresh >= self.refresh_every:
            self.refresh()
        self._games_since_refresh += 1
        if self.role in LEAGUE_EXPLOITER_ROLES:
            return self._choose_role(wrapper)
        if self.mix is not None:
            self._announce()
            return self._choose_alphastar(wrapper)
        if self.scripted is not None and self.rng.random() < self.scripted_prob:
            self.last_branch = "scripted"
            return self.scripted
        if not self.pool or self.rng.random() < self.simple_prob:
            self.last_branch = "simple"
            return None
        self.last_branch = "pfsp"
        while self.pool:
            path = self.pool[int(self.rng.choice(len(self.pool), p=self.weights(self.pool)))]
            opponent = self._load(path, wrapper)
            if opponent is not None:
                return opponent
        self.last_branch = "simple"
        return None

    def weights(self, paths: Sequence[str]) -> np.ndarray:
        """PFSP 'hard' weighting: (1 - smoothed learner win rate)^p."""
        w = []
        for p in paths:
            games, wins = self.stats.get(p, [0, 0])
            w.append((1.0 - (wins + 1.0) / (games + 2.0)) ** self.power)
        w = np.asarray(w, dtype=np.float64)
        return w / w.sum() if w.sum() > 0 else np.full(len(paths), 1.0 / max(1, len(paths)))

    def _load(self, path: str, wrapper):
        """Without a mix: the loaded snapshot at path (cached while it is in the pool), or None if it cannot load
        (then it is rejected and never offered again)."""
        if path in self.loaded:
            return self.loaded[path]
        try:
            self.loaded[path] = self.loader(path, wrapper)
            for old in [p for p in self.loaded if p not in self.pool and p != path]:
                del self.loaded[old]
            return self.loaded[path]
        except Exception as exc:  # incompatible or unreadable snapshot: never offer it again
            self._reject(path, exc)
            return None

    def choose_seat(self) -> int:
        """The learner's tribe this game: 1 (second to move, the opponent's usual seat) with probability
        swap_prob, else 0. With swap_prob 0 the random stream is not touched (unchanged league games)."""
        if self.swap_prob <= 0.0:
            return 0
        return int(self.rng.random() < self.swap_prob)

    def choose_rules(self, opponent, run_rules_off) -> Optional[frozenset]:
        """The optional wrapper rules switched off for the snapshot's side this game: its own trained setting with
        probability own_rules_prob, else None (the run's). The random stream is untouched when the probability is 0
        or the snapshot trained with the run's rules."""
        trained = getattr(opponent, "trained_rules_off", None)
        if self.own_rules_prob <= 0.0 or trained is None or frozenset(trained) == frozenset(run_rules_off or ()):
            return None
        return frozenset(trained) if self.rng.random() < self.own_rules_prob else None

    def label(self, path: Optional[str]) -> str:
        """Short, stable name of an opponent for logging: 'simple', 'self/<checkpoint>' or '<run dir>/<file>'."""
        if path is None:
            return "simple"
        stem = os.path.basename(path)
        if stem.endswith(".cleanrl_model"):
            stem = stem[: -len(".cleanrl_model")]
        parent = os.path.dirname(os.path.abspath(path))
        if self.self_dir and os.path.abspath(self.self_dir) == parent:
            return f"self/{stem}"
        run = os.path.basename(parent)
        # Run folders are Tribes-v0__<exp name>__<seed>__<time>; the experiment name is what people recognise.
        parts = run.split("__")
        if len(parts) >= 3 and parts[0].startswith(("Tribes", "Polybots")):
            run = parts[1]
        return f"{run}/{stem}" if stem != run and not stem.startswith(run) else stem

    def record(self, path: Optional[str], learner_won):
        """The learner's result against path. Without a mix None (SimpleAgent) is not recorded and learner_won is
        taken as a bool; with a mix None is the simple opponent (SIMPLE_KEY), CHAMPION_KEY the champion, 'latest'
        goes to its rolling window, and learner_won is a score in [0, 1] (AlphaStar's payoff: a draw, here a
        timeout, counts 0.5; polybots_env passes 0.5 for a game that ended without a winner)."""
        if self.scoring:
            result = min(1.0, max(0.0, float(learner_won)))
            if path is None:
                if SIMPLE_KEY not in self.fixed_bots:  # simple configured out (SIMPLE_PROB 0), only an 'empty' fallback
                    return
                path = SIMPLE_KEY
            elif self.target is not None and os.path.abspath(str(path)) == self.target:
                self.target_results.append(result)
                return
            elif self._is_latest(path):
                self.latest_results.append(result)
                return
            self._load_pfsp_state()
            cell = self.stats.setdefault(path, [0, 0])
            cell[0] += 1
            cell[1] += result
            if self.pfsp_state is not None:
                self.pfsp_state.recorded(self.stats)
            return
        if path is None:
            return
        self._load_pfsp_state()
        cell = self.stats.setdefault(path, [0, 0])
        cell[0] += 1
        cell[1] += int(bool(learner_won))
        if self.pfsp_state is not None:
            self.pfsp_state.recorded(self.stats)

    def _load_pfsp_state(self) -> None:
        """POLYVISION_COMBAT_LEAGUE_PFSP_STATE: the saved table, once per (shared) table, before it is first used."""
        if self.pfsp_state is not None and not self.pfsp_state.loaded:
            self.pfsp_state.load_into(self.stats)


# --- league statistics across env workers (trainer side) ------------------------------------------------------

# polybots game tribe ids (polybots_env TRIBE_*) -> names for the W&B keys (CHANGELOG 168, from the winter branch's 126)
# all 16 game tribes (CHANGELOG 191; environment_contract.GAME_TRIBE_NAMES, lower case without hyphens: the first
# four keep their old keys bardur, imperius, xinxi, oumaji)
def _tribe_labels() -> Dict[int, str]:
    from pol_env.Tribes.py.environment_contract import GAME_TRIBE_NAMES

    return {int(t): str(n).lower().replace("-", "") for t, n in GAME_TRIBE_NAMES.items()}


TRIBE_LABELS = _tribe_labels()


def pair_record_from_info(row: dict, outcome: Optional[str] = None):
    """(learner tribe, opponent tribes, score, size or None, seats) of a finished pairing game's end info, or None
    (not a role / pairing game, or tribes outside 2..17). N players (CHANGELOG 191): the placement score against
    every opponent tribe. `outcome` defaults to the info's combat_outcome (anything but win / loss is a timeout)."""
    if not isinstance(row, dict):
        return None
    lt, ot = row.get("polybots_learner_tribe"), row.get("polybots_opponent_tribe")
    if lt is None or ot is None or "league_pair_seats" not in row:  # only games of a role / pairing run
        return None
    try:
        lt, ot = int(lt), int(ot)
        if lt not in TRIBE_IDS or ot not in TRIBE_IDS:
            return None
    except (TypeError, ValueError):
        return None
    if outcome is None:
        won = int(float(row.get("combat_league_learner_won", 0.0)) > 0.5)
        outcome = str(row.get("combat_outcome") or ("win" if won else "loss"))
        if outcome not in ("win", "loss"):
            outcome = "timeout"
    score = float(row["combat_league_score"]) if "combat_league_score" in row else (
        1.0 if outcome == "win" else 0.0 if outcome == "loss" else 0.5)
    size = row.get("league_pair_size")
    size = int(size) if size is not None else None
    seats = int(row.get("league_pair_seats", 2) or 2)
    opps = [ot]
    if seats > 2:
        score = float(row.get("league_pair_score", score))
        raw = str(row.get("league_pair_opponent_tribes", "") or "")
        try:
            opps = [int(x) for x in raw.split(",") if x.strip()] or [ot]
        except ValueError:
            opps = [ot]
        opps = [o for o in opps if o in TRIBE_IDS] or [ot]
    return lt, opps, score, size, seats


class PairingPersistence:
    """Trainer side of POLYVISION_LEAGUE_PAIRING_SHARED (CHANGELOG 200-204): the trainer's pairing table (its
    LeagueStatsTracker.pairs, which sees the finished games of every shard, so it is the shards' tables merged) is
    loaded at start (from the resumed checkpoint's <model>.pairing.json, else from the shared file), written to the
    shared file after every rollout (the shards rebase on it, PairingSync), and beside every checkpoint. None when
    the variable is unset."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.writes = 0

    @classmethod
    def from_env(cls, environ=None) -> Optional["PairingPersistence"]:
        environ = os.environ if environ is None else environ
        if str(environ.get(LEAGUE_PAIRING_ENV_VAR, "0") or "0").strip() in ("", "0"):
            return None
        path = str(environ.get(LEAGUE_PAIRING_SHARED_ENV_VAR, "") or "").strip()
        return cls(path) if path else None

    def load_into(self, table: PairingTable, resume_checkpoint: Optional[str] = None) -> Optional[str]:
        """Replace `table`'s contents with the saved table; returns the file used (None: nothing saved yet)."""
        for p in ([resume_checkpoint + PAIRING_FILE_SUFFIX] if resume_checkpoint else []) + [self.path]:
            t = load_pairing_table(p)
            if t is not None:
                table.rebase(t)
                table.delta = None
                return p
        return None

    def write(self, table: PairingTable, extra: Optional[dict] = None) -> str:
        self.writes += 1
        return save_pairing_table(self.path, table, extra)

    @staticmethod
    def save_beside(model_path: str, table: PairingTable, extra: Optional[dict] = None) -> str:
        return save_pairing_table(model_path + PAIRING_FILE_SUFFIX, table, extra)


class LeagueStatsTracker:
    """Per-opponent picks and learner results, aggregated over every env worker from end-of-game infos.

    Each worker's CombatLeague keeps its own counts (they drive its PFSP sampling); this collects the
    `combat_league_opponent` / `combat_league_learner_won` / `combat_end_raw_learner_seat` fields the wrapper
    adds to every finished league game, so the trainer can log how often each opponent is picked and how
    often the learner beats it, over all games and over the last `window` games."""

    def __init__(self, window: int = 1000, power: float = 2.0):
        from collections import deque

        self.total: Dict[str, List[int]] = {}        # label -> [games, learner wins]
        self.recent = deque(maxlen=int(window))      # (label, seat, won, outcome, opponent tribe)
        self.recent_branches = deque(maxlen=int(window))  # combat_league_branch of games that report one (league mix)
        self.power = float(power)
        # tribe pairings (CHANGELOG 190): cumulative 16 x 16 table (+ size, + seats) and a recent window of
        # (learner tribe, opponent tribe, size or None, seats, score) for games that report both tribes
        self.pairs = PairingTable()
        self.recent_pairs = deque(maxlen=int(window))

    def add(self, row: dict) -> bool:
        if not isinstance(row, dict) or "combat_league_opponent" not in row:
            return False
        label = str(row["combat_league_opponent"])
        won = int(float(row.get("combat_league_learner_won", 0.0)) > 0.5)
        seat = int(float(row.get("combat_end_raw_learner_seat", 0.0)))
        # win / loss / timeout (the env's combat_outcome on the last step; a truncated game is a timeout)
        outcome = str(row.get("combat_outcome") or ("win" if won else "loss"))
        if outcome not in ("win", "loss"):
            outcome = "timeout"
        tribe = row.get("polybots_opponent_tribe")
        tribe = TRIBE_LABELS.get(int(tribe), f"tribe{int(tribe)}") if tribe is not None else None
        cell = self.total.setdefault(label, [0, 0])
        cell[0] += 1
        cell[1] += won
        self.recent.append((label, seat, won, outcome, tribe))
        if row.get("combat_league_branch"):
            self.recent_branches.append(str(row["combat_league_branch"]))
        self._add_pair(row, won, outcome)
        return True

    def _add_pair(self, row: dict, won: int, outcome: str) -> None:
        rec = pair_record_from_info(row, outcome)
        if rec is None:
            return
        lt, opps, score, size, seats = rec
        self.pairs.record(lt, opps, score, size=size, seats=seats)
        for o in opps:
            self.recent_pairs.append((lt, o, size, seats, score))

    @staticmethod
    def tribe_label(t: int) -> str:
        return TRIBE_LABELS.get(int(t), f"tribe{int(t)}")

    def pair_scalars(self) -> Dict[str, float]:
        """league/pair_win_rate/<learner>_v_<opponent> (mean score over the recent window, visited cells only),
        league/pair_games/..., league/size_win_rate/<size>, league/seats_win_rate/<n>, cells visited, weakest cell."""
        out: Dict[str, float] = {}
        if not self.recent_pairs:
            return out
        cells: Dict[tuple, List[float]] = {}
        sizes: Dict[int, List[float]] = {}
        seats: Dict[int, List[float]] = {}
        for lt, ot, size, n, score in self.recent_pairs:
            for d, k in ((cells, (lt, ot)), (sizes, size), (seats, n)):
                if k is None:
                    continue
                c = d.setdefault(k, [0.0, 0.0])
                c[0] += 1.0
                c[1] += score
        for (lt, ot), (g, sc) in cells.items():
            key = f"{self.tribe_label(lt)}_v_{self.tribe_label(ot)}"
            out[f"league/pair_win_rate/{key}"] = sc / g
            out[f"league/pair_games/{key}"] = g
        for size, (g, sc) in sizes.items():
            out[f"league/size_win_rate/{size}"] = sc / g
        for n, (g, sc) in seats.items():
            out[f"league/seats_win_rate/{n}"] = sc / g
        out["league/pair_cells_visited"] = float(int((self.pairs.games > 0).sum()))
        out["league/pair_min_win_rate"] = min(sc / g for g, sc in cells.values())
        return out

    def scalars(self) -> Dict[str, float]:
        """W&B scalars: league/pick_share/<opp> and league/win_rate/<opp> over the recent window, league/games/<opp>
        cumulative, league/pfsp_weight/<opp> ((1 - smoothed win rate)^p on the recent window, normalised over
        snapshots, as the workers' sampling would weight them), and win rate by seat."""
        out: Dict[str, float] = {}
        n = len(self.recent)
        if n == 0:
            return out
        games: Dict[str, List[int]] = {}
        seats: Dict[int, List[int]] = {}
        ends: Dict[str, Dict[str, int]] = {}      # label -> {"loss": n, "timeout": n}
        tribes: Dict[str, Dict[str, int]] = {}    # opponent tribe -> {"games", "win", "loss", "timeout"}
        for label, seat, won, outcome, tribe in self.recent:
            g = games.setdefault(label, [0, 0])
            g[0] += 1
            g[1] += won
            s = seats.setdefault(seat, [0, 0])
            s[0] += 1
            s[1] += won
            e = ends.setdefault(label, {"loss": 0, "timeout": 0})
            if outcome in e:
                e[outcome] += 1
            if tribe is not None:
                t = tribes.setdefault(tribe, {"games": 0, "win": 0, "loss": 0, "timeout": 0})
                t["games"] += 1
                t[outcome] += 1
        # with a league mix (games report a branch) 'simple' is a PFSP member; only 'latest' is not
        no_pfsp = _NO_PFSP_LABELS_MIX if self.recent_branches else FIXED_LABELS
        snap_games = sum(g for lab, (g, _) in games.items() if lab not in no_pfsp)
        weights = {lab: (1.0 - (w + 1.0) / (g + 2.0)) ** self.power for lab, (g, w) in games.items()
                   if lab not in no_pfsp}
        wsum = sum(weights.values())
        for label, (g, w) in games.items():
            key = label.replace(" ", "_")
            out[f"league/pick_share/{key}"] = g / n
            out[f"league/win_rate/{key}"] = w / g
            out[f"league/loss_rate/{key}"] = ends[label]["loss"] / g
            out[f"league/timeout_rate/{key}"] = ends[label]["timeout"] / g
            if label not in no_pfsp and snap_games:
                out[f"league/snapshot_pick_share/{key}"] = g / snap_games
                if wsum > 0:
                    out[f"league/pfsp_weight/{key}"] = weights[label] / wsum
        for label, (g, _w) in self.total.items():
            out[f"league/games/{label.replace(' ', '_')}"] = float(g)
        for seat, (g, w) in seats.items():
            out[f"league/win_rate_seat{seat}"] = w / g
            out[f"league/seat{seat}_share"] = g / n
        # by the opponent's tribe (all league opponents together): share of games and results
        for tribe, t in tribes.items():
            out[f"league/tribe_share/{tribe}"] = t["games"] / n
            for k in ("win", "loss", "timeout"):
                out[f"league/tribe_{k}_rate/{tribe}"] = t[k] / t["games"]
        out["league/opponents_seen"] = float(len(self.total))
        out.update(self.pair_scalars())
        # POLYVISION_COMBAT_LEAGUE_MIX: share of games by the league branch that picked the opponent
        if self.recent_branches:
            nb = len(self.recent_branches)
            for branch in sorted(set(self.recent_branches)):
                out[f"league/branch_share/{branch}"] = self.recent_branches.count(branch) / nb
        return out

    def table(self) -> List[dict]:
        """Cumulative rows (opponent, games, learner wins, win rate), most-played first, for a JSON dump."""
        rows = [{"opponent": k, "games": g, "learner_wins": w, "win_rate": (w / g if g else None)}
                for k, (g, w) in self.total.items()]
        return sorted(rows, key=lambda r: -r["games"])
