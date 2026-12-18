"""Strategy-target z conditioning (stratz_v1), AlphaStar style, fully opt-in (docs/tribes-maps/REPORT.md A3, Part 1b).

AlphaStar conditions its policy on a statistic z of a human game (build order plus cumulative unit counts) and pays a
pseudo-reward for matching it; z is a large source of strategic diversity. Our analogue uses only our own games
(no human data):

    z statistic = the first STRATZ_OPENING (3) techs researched, in order,
                  + our roads (in territory), giants and cities when the learner's turn N starts
                    (POLYVISION_STRATZ_TURN=N, the env's league_fp_byturn_* info fields; without it, the game's end
                    counts combat_end_raw_roads/giants/numCities_ours)

Each game gets one z, drawn when its first decision is taken: with probability free_prob (default 0.25) the "free"
z (all zeros: no target), otherwise a statistic sampled uniformly from the bank. The bank is the games scored
>= bank_min_score (default 0.5: wins and timeouts) found in the sources: league fingerprint files
(<root>/fingerprints/*.jsonl, rows {"fp": [...], "stratz": {...}?}), bank files of plain statistics
({"techs": [...], "roads": r, "giants": g, "cities": c}), and this run's own finished games (<run>/stratz/games.jsonl).
Only targets whose counts are of the run's kind are kept (turn N under POLYVISION_STRATZ_TURN, the game's end
otherwise; hand-written statistics always), so a turn-N game is never scored against end-of-game counts.

Vector (STRATZ_DIM = 79): [active flag | 3 x 25 tech one-hots (league_roles.FP_TECHS order; a tech outside it, e.g.
a special tribe's raw id, has no column) | roads / 10 | giants / 2 | cities / 5]. The free z is all zeros.

Network: spatial_resnet_any+stratz_v1 (spatial_any.SpatialAnyAgent(strategy_z=True)) reads z through a
zero-initialised Linear(79 -> 64, bias=False) added to the scalar branch's first layer, so a checkpoint warm-started
from one without it computes the same function, and a free z adds exactly 0. ppo_ragged appends z to the end of each
observation row it feeds the network (rollout forwards, update inputs and bootstrap rows); the env's observation and
contract are unchanged. The agent recognises the appended columns by the observation width, so an evaluator, the
arena or a league opponent that feeds the env observation alone plays the free z.

Pseudo-reward: coef * match(game, z) on the game's last learner row, before GAE, only for an active z and only when
the game's score >= gate (default 0.5: not lost), mirroring the novelty gate. match in [0, 1]:

    tech_sim  = 1 - levenshtein(our first 3 techs, z's) / max(1, len(z's techs))     (AlphaStar: edit distance)
    count_sim = mean over roads, giants, cities of max(0, 1 - |ours - z's| / tol)     tol = 5, 2, 3
    match     = 0.5 tech_sim + 0.5 count_sim

Settings (environment variables; nothing here runs unless POLYVISION_STRATZ=1):
  POLYVISION_STRATZ               1: condition on z (needs --network-arch spatial_resnet_any...+stratz_v1)
  POLYVISION_STRATZ_COEF          pseudo-reward scale (default 0: conditioning only)
  POLYVISION_STRATZ_GATE          minimum game score for the pseudo-reward (default 0.5)
  POLYVISION_STRATZ_FREE_PROB     share of games with the free z (default 0.25)
  POLYVISION_STRATZ_SOURCES       comma-separated globs of .jsonl sources (default: the league's fingerprints when
                                  a league role is set; this run's own games always)
  POLYVISION_STRATZ_BANK_MIN_SCORE  minimum score of a source game (default 0.5)
  POLYVISION_STRATZ_BANK_MAX      newest statistics kept (default 5000)
  POLYVISION_STRATZ_RELOAD        rollouts between bank reloads (default 10)
  POLYVISION_STRATZ_TURN          read by the env (polybots_env.stratz_turn_of_environ): the turn N of the counts

numpy / stdlib only, except StrategyZStrippedAnchor (torch, imported lazily).
"""

from __future__ import annotations

import glob
import json
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from py_rl.cleanrl.cleanrl.league_roles import FP_TECHS, FP_TOP_K_TECHS, fingerprint_names, game_score

STRATZ_ENV_VAR = "POLYVISION_STRATZ"
STRATZ_VERSION = "stratz_v1"
STRATZ_ARCH_SUFFIX = "+stratz_v1"
STRATZ_OPENING = 3
STRATZ_COUNTS = ("roads", "giants", "cities")
STRATZ_SCALES = {"roads": 10.0, "giants": 2.0, "cities": 5.0}   # input scaling
STRATZ_TOLERANCE = {"roads": 5.0, "giants": 2.0, "cities": 3.0}  # match: a miss of tol or more scores 0
STRATZ_DIM = 1 + STRATZ_OPENING * len(FP_TECHS) + len(STRATZ_COUNTS)  # 79
_TECH_INDEX = {t: i for i, t in enumerate(FP_TECHS)}
_BYTURN = {"roads": "league_fp_byturn_roads", "giants": "league_fp_byturn_giants", "cities": "league_fp_byturn_cities"}
_END = {"roads": "combat_end_raw_roads_ours", "giants": "combat_end_raw_giants_ours",
        "cities": "combat_end_raw_numCities_ours"}


def _f(environ, key, default):
    raw = environ.get(key)
    return float(default) if raw in (None, "") else float(raw)


def stratz_enabled(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    raw = str(environ.get(STRATZ_ENV_VAR, "") or "").strip().lower()
    if raw in ("", "0", "false", "off", "no"):
        return False
    if raw in ("1", "true", "on", "yes"):
        return True
    raise ValueError(f"{STRATZ_ENV_VAR}={raw!r}: expected 0 or 1")


def has_stratz_suffix(network_arch) -> bool:
    return STRATZ_ARCH_SUFFIX in {"+" + p for p in str(network_arch or "").split("+")[1:]}


def without_stratz_suffix(network_arch) -> str:
    parts = str(network_arch).split("+")
    return "+".join([parts[0]] + [p for p in parts[1:] if "+" + p != STRATZ_ARCH_SUFFIX])


# --- the statistic ------------------------------------------------------------------------------------------------

def make_stats(techs: Sequence[str] = (), roads: float = 0.0, giants: float = 0.0, cities: float = 0.0) -> dict:
    return {"techs": [str(t) for t in list(techs)[:STRATZ_OPENING]], "roads": float(roads), "giants": float(giants),
            "cities": float(cities)}


def game_stats(info: dict) -> Optional[dict]:
    """A finished game's statistic from its end info (needs the league fingerprint's tech order); None without it."""
    if not isinstance(info, dict) or "league_fp_tech_order" not in info:
        return None
    techs = [t for t in str(info.get("league_fp_tech_order") or "").split(",") if t]
    by_turn = "league_fp_byturn_turn" in info
    keys = _BYTURN if by_turn else _END
    return make_stats(techs, *(float(info.get(keys[c], 0.0) or 0.0) for c in STRATZ_COUNTS))


def stats_from_fingerprint(fp) -> Optional[dict]:
    """The statistic of a stored fingerprint vector (league_roles.fingerprint order): the techs ranked first three
    (tech_rank = FP_TOP_K_TECHS for the first), the end roads / giants / cities."""
    names = fingerprint_names()
    if fp is None or len(fp) != len(names):
        return None
    v = dict(zip(names, (float(x) for x in fp)))
    ranked = sorted(((v[f"tech_rank_{t}"], t) for t in FP_TECHS if v.get(f"tech_rank_{t}", 0.0) > 0), reverse=True)
    techs = [t for r, t in ranked if r > FP_TOP_K_TECHS - STRATZ_OPENING]
    return make_stats(techs, v["combat_end_raw_roads_ours"], v["combat_end_raw_giants_ours"],
                      v["combat_end_raw_numCities_ours"])


def encode_z(stats: Optional[dict]) -> np.ndarray:
    """float32 [STRATZ_DIM]: zeros for the free z (None)."""
    z = np.zeros(STRATZ_DIM, dtype=np.float32)
    if stats is None:
        return z
    z[0] = 1.0
    for k, t in enumerate(list(stats.get("techs") or [])[:STRATZ_OPENING]):
        i = _TECH_INDEX.get(str(t))
        if i is not None:
            z[1 + k * len(FP_TECHS) + i] = 1.0
    base = 1 + STRATZ_OPENING * len(FP_TECHS)
    for j, c in enumerate(STRATZ_COUNTS):
        z[base + j] = float(stats.get(c, 0.0)) / STRATZ_SCALES[c]
    return z


def levenshtein(a: Sequence, b: Sequence) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def match_score(actual: dict, target: dict) -> float:
    """match(game, z) in [0, 1] (module docstring)."""
    a_t = list(actual.get("techs") or [])[:STRATZ_OPENING]
    z_t = list(target.get("techs") or [])[:STRATZ_OPENING]
    tech = max(0.0, 1.0 - levenshtein(a_t, z_t) / max(1, len(z_t)))
    counts = [max(0.0, 1.0 - abs(float(actual.get(c, 0.0)) - float(target.get(c, 0.0))) / STRATZ_TOLERANCE[c])
              for c in STRATZ_COUNTS]
    return 0.5 * tech + 0.5 * float(np.mean(counts))


def stratz_bonus(info: dict, target: Optional[dict], coef: float, gate: float = 0.5) -> float:
    """coef * match(game, z) for an active z, only when the game's score >= gate; 0 otherwise."""
    if coef <= 0.0 or target is None:
        return 0.0
    s = game_score(info)
    if s is None or s < gate:
        return 0.0
    actual = game_stats(info)
    if actual is None:
        return 0.0
    return float(coef) * match_score(actual, target)


# --- the bank -----------------------------------------------------------------------------------------------------

def _row_by_turn(row) -> Optional[bool]:
    """Whether a bank row's counts were taken at turn N (POLYVISION_STRATZ_TURN) or at the game's end; None for a
    hand-written statistic (row with "techs"), which is used either way. A league fingerprint row carries "stratz" only
    when its game had by-turn counts (league_roles.append_fingerprints); this run's own rows say so ("by_turn")."""
    if not isinstance(row, dict):
        return None
    if isinstance(row.get("stratz"), dict):
        return bool(row.get("by_turn", True))
    if "techs" in row:
        return None
    return False  # a fingerprint vector: the end counts


def _row_stats(row) -> Optional[dict]:
    if not isinstance(row, dict):
        return None
    if isinstance(row.get("stratz"), dict):
        return make_stats(**{k: row["stratz"][k] for k in ("techs",) + STRATZ_COUNTS if k in row["stratz"]})
    if "techs" in row:
        return make_stats(**{k: row[k] for k in ("techs",) + STRATZ_COUNTS if k in row})
    if "fp" in row:
        return stats_from_fingerprint(row["fp"])
    return None


def load_bank(paths: Sequence[str], min_score: float = 0.5, max_rows: int = 5000,
              by_turn: Optional[bool] = None) -> List[dict]:
    """The newest max_rows statistics of the source games scored >= min_score (a row without a score counts: a
    hand-written bank); unreadable lines and files are skipped. `by_turn` True / False keeps only rows whose counts
    were taken at turn N / at the game's end (`_row_by_turn`; hand-written rows always), so a target is never compared
    with counts of the other kind (end-of-game roads and cities are far above turn-N ones); None keeps every row."""
    out: deque = deque(maxlen=int(max_rows))
    for p in paths:
        try:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    score = row.get("score") if isinstance(row, dict) else None
                    if score is not None and float(score) < float(min_score):
                        continue
                    if by_turn is not None:
                        kind = _row_by_turn(row)
                        if kind is not None and kind != bool(by_turn):
                            continue
                    st = _row_stats(row)
                    if st is not None:
                        out.append(st)
        except OSError:
            continue
    return list(out)


def append_games(path: str, final_infos) -> int:
    """Append the statistic and score of each finished game ((slot, info) or info) as JSON lines; returns how many."""
    rows = []
    for item in final_infos:
        info = item[1] if isinstance(item, tuple) else item
        st = game_stats(info) if isinstance(info, dict) and "combat_outcome" in info else None
        if st is not None:
            rows.append(json.dumps({"stratz": st, "score": game_score(info),
                                    "by_turn": "league_fp_byturn_turn" in info}))
    if not rows:
        return 0
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    return len(rows)


def check_trainer_args(network_arch: str, norm_obs: bool = False, environ=None) -> bool:
    """ppo_ragged's checks; True when strategy z is on. POLYVISION_STRATZ=1 and the +stratz_v1 arch go together, on
    spatial_resnet_any, without --norm-obs, with the league fingerprint (the games' tech order) in the env's info."""
    environ = os.environ if environ is None else environ
    on, arch = stratz_enabled(environ), has_stratz_suffix(network_arch)
    if not on and not arch:
        return False
    if on != arch:
        raise SystemExit(f"strategy z: {STRATZ_ENV_VAR}=1 and --network-arch ...{STRATZ_ARCH_SUFFIX} go together "
                         f"(got {STRATZ_ENV_VAR}={'1' if on else '0'}, --network-arch {network_arch})")
    if str(network_arch).split("+")[0] != "spatial_resnet_any":
        raise SystemExit(f"strategy z ({STRATZ_ARCH_SUFFIX}) needs --network-arch spatial_resnet_any")
    if norm_obs:
        raise SystemExit("strategy z does not support --norm-obs (the z columns are not part of the observation)")
    fp = str(environ.get("POLYVISION_LEAGUE_FINGERPRINT", "0") or "0").strip() not in ("", "0")
    role = bool(str(environ.get("POLYVISION_LEAGUE_ROLE", "") or "").strip())
    if not (fp or role):
        raise SystemExit("strategy z reads each game's tech order from the league fingerprint: set "
                         "POLYVISION_LEAGUE_FINGERPRINT=1 (or a POLYVISION_LEAGUE_ROLE)")
    return True


# --- the trainer side ---------------------------------------------------------------------------------------------

@dataclass
class StratZConfig:
    coef: float = 0.0
    gate: float = 0.5
    free_prob: float = 0.25
    sources: List[str] = field(default_factory=list)
    bank_min_score: float = 0.5
    bank_max: int = 5000
    reload_every: int = 10

    @classmethod
    def from_environ(cls, environ=None, league_fingerprints_dir: Optional[str] = None) -> "StratZConfig":
        environ = os.environ if environ is None else environ
        raw = str(environ.get("POLYVISION_STRATZ_SOURCES", "") or "").strip()
        sources = [s.strip() for s in raw.split(",") if s.strip()]
        if not sources and league_fingerprints_dir:
            sources = [os.path.join(league_fingerprints_dir, "*.jsonl")]
        cfg = cls(coef=_f(environ, "POLYVISION_STRATZ_COEF", 0.0), gate=_f(environ, "POLYVISION_STRATZ_GATE", 0.5),
                  free_prob=_f(environ, "POLYVISION_STRATZ_FREE_PROB", 0.25), sources=sources,
                  bank_min_score=_f(environ, "POLYVISION_STRATZ_BANK_MIN_SCORE", 0.5),
                  bank_max=int(_f(environ, "POLYVISION_STRATZ_BANK_MAX", 5000)),
                  reload_every=int(_f(environ, "POLYVISION_STRATZ_RELOAD", 10)))
        if not 0.0 <= cfg.free_prob <= 1.0:
            raise ValueError(f"POLYVISION_STRATZ_FREE_PROB={cfg.free_prob}: expected a probability")
        if cfg.coef < 0.0:
            raise ValueError(f"POLYVISION_STRATZ_COEF={cfg.coef}: expected >= 0")
        return cfg

    def describe(self) -> dict:
        return {"version": STRATZ_VERSION, "dim": STRATZ_DIM, "coef": self.coef, "gate": self.gate,
                "free_prob": self.free_prob, "sources": list(self.sources), "bank_min_score": self.bank_min_score}


class StratZRuntime:
    """One z per game (slot, episode), the rows' z columns, the bank, and the pseudo-reward. Its own numpy
    Generator: the global random streams are never touched."""

    def __init__(self, cfg: StratZConfig, seed: int = 0, own_games_path: Optional[str] = None,
                 by_turn: Optional[bool] = None):
        self.cfg = cfg
        # the kind of counts this run's games report (POLYVISION_STRATZ_TURN set: turn N; otherwise the game's end);
        # the bank keeps only targets of that kind
        if by_turn is None:  # polybots_env.stratz_turn_of_environ's reading, without importing the env
            raw = str(os.environ.get("POLYVISION_STRATZ_TURN", "") or "").strip()
            by_turn = bool(raw) and int(float(raw)) > 0
        self.by_turn = bool(by_turn)
        self.rng = np.random.default_rng(int(seed) + 0x57A72)
        self.own_games_path = own_games_path
        self.bank: List[dict] = []
        self.memo: Dict[Tuple[int, int], Tuple[np.ndarray, Optional[dict]]] = {}
        self.current: Dict[int, int] = {}  # slot -> its newest episode seen by a rollout forward
        self.rollouts = 0
        self.last = {"games_paid": 0, "bonus_sum": 0.0, "match_mean": 0.0, "active_games": 0}

    def __repr__(self):  # stable in the resume bundle's args (resume._plain_args stores str(v))
        return f"StratZRuntime({STRATZ_VERSION})"

    # bank
    def source_paths(self) -> List[str]:
        paths = []
        for g in self.cfg.sources:
            paths += sorted(glob.glob(g))
        if self.own_games_path and os.path.isfile(self.own_games_path) and self.own_games_path not in paths:
            paths.append(self.own_games_path)
        return paths

    def reload(self) -> int:
        self.bank = load_bank(self.source_paths(), self.cfg.bank_min_score, self.cfg.bank_max, by_turn=self.by_turn)
        return len(self.bank)

    # z per game
    def target(self, slot: int, episode: int) -> Tuple[np.ndarray, Optional[dict]]:
        key = (int(slot), int(episode))
        got = self.memo.get(key)
        if got is None:
            stats = None
            if self.bank and self.rng.random() >= self.cfg.free_prob:
                stats = self.bank[int(self.rng.integers(0, len(self.bank)))]
            got = (encode_z(stats), stats)
            self.memo[key] = got
        return got

    def z_rows(self, slots, episodes) -> np.ndarray:
        slots, episodes = np.asarray(slots).reshape(-1), np.asarray(episodes).reshape(-1)
        out = np.zeros((slots.shape[0], STRATZ_DIM), dtype=np.float32)
        for k, (s, e) in enumerate(zip(slots.tolist(), episodes.tolist())):
            out[k] = self.target(s, e)[0]
            if e >= self.current.get(int(s), -1):
                self.current[int(s)] = int(e)
        return out

    def augment(self, obs, slots, episodes) -> np.ndarray:
        """obs float32 [L, D] -> [L, D + STRATZ_DIM]: each row's game z appended."""
        obs = np.asarray(obs, dtype=np.float32)
        return np.concatenate([obs.reshape(obs.shape[0], -1), self.z_rows(slots, episodes)], axis=1)

    def augment_update(self, obs, slots, episodes, n: int) -> np.ndarray:
        """The update's [B, D] rows (the first n real, in the order of slots / episodes [n]; padding after) -> with z
        (zeros on padding rows)."""
        obs = np.asarray(obs, dtype=np.float32)
        z = np.zeros((obs.shape[0], STRATZ_DIM), dtype=np.float32)
        z[:n] = self.z_rows(slots, episodes)
        return np.concatenate([obs, z], axis=1)

    def augment_boot(self, boot_obs, boot_done) -> np.ndarray:
        """The bootstrap rows [G, D] (slot order): a running game's z; zeros where the row starts a new game (its
        bootstrap value is multiplied by 1 - done = 0)."""
        boot_obs = np.asarray(boot_obs, dtype=np.float32)
        done = np.asarray(boot_done).reshape(-1).astype(bool)
        z = np.zeros((boot_obs.shape[0], STRATZ_DIM), dtype=np.float32)
        for s in range(boot_obs.shape[0]):
            if not done[s] and s in self.current:
                z[s] = self.target(s, self.current[s])[0]
        return np.concatenate([boot_obs, z], axis=1)

    def prune(self) -> None:
        """Forget the z of every game but each slot's newest (call after the rollout's update inputs are built)."""
        keep = {(s, e) for s, e in self.current.items()}
        self.memo = {k: v for k, v in self.memo.items() if k in keep}

    # rollout policy
    def wrap(self, policy):
        return StratZRowPolicy(policy, self)

    # pseudo-reward
    def apply_bonus(self, store, final_infos) -> Tuple[int, float, float, int]:
        """Add stratz_bonus to each finished game's last learner row (done_next), before GAE. The k-th finished game
        of a slot (time order) is the k-th done_next row of that slot; its episode column names its z. A slot whose
        counts disagree is skipped (as league_roles.apply_novelty_bonus). Returns (paid, total, mean match of the
        active games, active games)."""
        if not final_infos:
            return 0, 0.0, 0.0, 0
        order, off, seg_slots = store.segment_order()
        dn, ep = store.col("done_next"), store.col("episode")
        by_slot: Dict[int, List[int]] = {}
        for k, s in enumerate(seg_slots):
            rows = order[off[k]:off[k + 1]]
            by_slot[int(s)] = [int(r) for r in rows if dn[r]]
        games: Dict[int, List[dict]] = {}
        for slot, info in final_infos:
            games.setdefault(int(slot), []).append(info)
        rew = store.cols["reward"]
        paid, total, matches = 0, 0.0, []
        for slot, infos in games.items():
            rows = by_slot.get(slot, [])
            if len(rows) != len(infos):
                continue
            for r, info in zip(rows, infos):
                stats = self.memo.get((slot, int(ep[r])), (None, None))[1]
                if stats is None:
                    continue
                actual = game_stats(info)
                if actual is not None:
                    matches.append(match_score(actual, stats))
                b = stratz_bonus(info, stats, self.cfg.coef, self.cfg.gate)
                if b != 0.0:
                    rew[r] = np.float32(float(rew[r]) + b)
                    paid += 1
                    total += b
        return paid, total, float(np.mean(matches)) if matches else 0.0, len(matches)

    def after_collect(self, store, final_infos) -> dict:
        """Per rollout: the pseudo-reward, this run's own games into its bank file, the periodic bank reload."""
        paid, total, match, active = self.apply_bonus(store, final_infos)
        if self.own_games_path and final_infos:
            append_games(self.own_games_path, final_infos)
        if self.rollouts % max(1, int(self.cfg.reload_every)) == 0 or not self.bank:
            self.reload()
        self.rollouts += 1
        self.last = {"games_paid": paid, "bonus_sum": total, "match_mean": match, "active_games": active,
                     "bank_size": len(self.bank)}
        return self.last


class StratZRowPolicy:
    """The scheduler-side policy with each row's z appended to its observation (keys = (slot, episode, decision))."""

    def __init__(self, policy, runtime: StratZRuntime):
        self.policy, self.runtime = policy, runtime

    def __call__(self, obs, legal, keys):
        return self.policy(self.runtime.augment(obs, keys[0], keys[1]), legal, keys)


def strip_z(obs):
    return obs[..., :-STRATZ_DIM]


def stripped_anchor(anchor):
    """A --teacher anchor fed the run's observation without the z columns (it was trained without them)."""
    import torch

    class StrategyZStrippedAnchor(torch.nn.Module):
        def __init__(self, agent):
            super().__init__()
            self.agent = agent
            self._boost = getattr(agent, "_boost", None)  # anchor_kl.set_boost's groups

        def get_action_distribution(self, obs, **kwargs):
            return self.agent.get_action_distribution(strip_z(obs), **kwargs)

        def get_action_and_value(self, obs, *args, **kwargs):
            return self.agent.get_action_and_value(strip_z(obs), *args, **kwargs)

    return StrategyZStrippedAnchor(anchor)


__all__ = ["STRATZ_ARCH_SUFFIX", "STRATZ_DIM", "STRATZ_ENV_VAR", "STRATZ_VERSION", "StratZConfig", "StratZRuntime",
           "append_games", "encode_z", "game_stats", "has_stratz_suffix", "levenshtein", "load_bank", "make_stats",
           "match_score", "stats_from_fingerprint", "stratz_bonus", "stratz_enabled", "stripped_anchor",
           "without_stratz_suffix"]
