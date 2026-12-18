"""League roles (DESIGN.md section 5, CHANGELOG 190): main, main exploiter and league exploiter, AlphaStar style.

Three ppo_ragged processes share one folder, POLYVISION_LEAGUE_ROOT (default runs/league/<name>):

    <root>/pool/main_<step>.cleanrl_model      frozen copies of the main agent (every publish_every steps)
    <root>/pool/mexp_c<k>.cleanrl_model        main exploiter, cycle k (published at 70% or after cycle_steps)
    <root>/pool/lexp_c<k>.cleanrl_model        league exploiter, cycle k
    <root>/main/latest.cleanrl_model           the main agent's current weights (the main exploiter's target)
    <root>/fingerprints/<who>.jsonl            per-game behaviour fingerprints (main.jsonl, mexp_c<k>.jsonl, ...)

Every checkpoint goes with its .action_interface.json sidecar, written first, each file to a temporary name and moved
into place with os.replace (`publish`), so a league that globs the pool never reads half a checkpoint.

Settings (environment variables; nothing here runs unless POLYVISION_LEAGUE_ROLE is set):
  POLYVISION_LEAGUE_ROLE                main | main_exploiter | league_exploiter
  POLYVISION_LEAGUE_ROOT                the shared folder
  POLYVISION_LEAGUE_PUBLISH_EVERY       main: steps between frozen copies in the pool (default 250000)
  POLYVISION_LEAGUE_CYCLE_STEPS         exploiters: steps per cycle before a forced publish (default 1000000)
  POLYVISION_LEAGUE_WIN_THRESHOLD       exploiters: rolling score that publishes early (default 0.7)
  POLYVISION_LEAGUE_MIN_GAMES           exploiters: games in the window before the threshold can trigger (200)
  POLYVISION_LEAGUE_WINDOW              exploiters: rolling window of scored games (default 500)
  POLYVISION_LEAGUE_RESET_PROB          probability of a reset after a publish (main exploiter 1, league exploiter 0.25)
  POLYVISION_LEAGUE_NOVELTY_BETA        exploiters: novelty bonus scale (default 0.1; 0 turns it off)
  POLYVISION_LEAGUE_NOVELTY_CAP         cap on the kNN distance (default 3.0)
  POLYVISION_LEAGUE_NOVELTY_K           neighbours (default 10)
  POLYVISION_LEAGUE_NOVELTY_GATE        minimum game score for the bonus (main exploiter 1.0 = wins only, league
                                        exploiter 0.5 = wins and timeouts)
  POLYVISION_LEAGUE_ARCHIVE_MAX         fingerprints kept in the archive (newest; default 5000)
  POLYVISION_LEAGUE_ARCHIVE_RELOAD      rollouts between archive reloads (default 10)
Opt-in, all off by default (CHANGELOG 200-204):
  POLYVISION_LEAGUE_RESET_CRITIC        exploiters, 1: a reset also puts the critic back to the exploiter's start: the
                                        network's value heads (critic.*, seat_value_head.*) come from the start
                                        weights instead of main's latest, and the privileged critic (when the run has
                                        one) is reloaded from <run dir>/league_critic_reset_state.pt. Adam's state is
                                        cleared for every parameter either way
  POLYVISION_LEAGUE_NEW_PARAM_LR_PER_CYCLE  exploiters with --new-param-lr-updates: "cycle" (or 1) restarts the new-
                                        parameter group's window at every new cycle, "reset" only at cycles that
                                        start with a reset
  POLYVISION_LEAGUE_DIVERSITY_EVERY     rollouts between population-diversity measurements over the fingerprint
                                        files (league/diversity/*; `diversity_metrics`); 0 (default) off
  POLYVISION_LEAGUE_DIVERSITY_BANDWIDTH RBF kernel length scale in standardised RMS units (default 1.0)
  POLYVISION_LEAGUE_PAIRING_PERSIST     1: the role's pairing table is kept in <root>/pairing/<role>.json (merged over
                                        shards, across restarts), beside every checkpoint and pool snapshot; each
                                        exploiter snapshot's <name>.pairing.json holds its games against main in that
                                        cycle, which main reads back (`league_environ` sets the combat_selfplay
                                        POLYVISION_LEAGUE_PAIRING_SHARED / _HANDBACK variables)

Everything in this module is numpy / stdlib except `publish` and the reset helpers (torch, imported lazily).
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROLE_ENV_VAR = "POLYVISION_LEAGUE_ROLE"
ROOT_ENV_VAR = "POLYVISION_LEAGUE_ROOT"
ROLES = ("main", "main_exploiter", "league_exploiter")
EXPLOITER_ROLES = ("main_exploiter", "league_exploiter")
ROLE_PREFIX = {"main": "main", "main_exploiter": "mexp", "league_exploiter": "lexp"}
LEAGUE_ROLES_VERSION = "league_roles_v1"
LEAGUE_ROLES_VERSION_SUFFIX = "+league_roles_v1"  # info and reward only: recorded in the sidecar, never enforced
LATEST_NAME = "latest.cleanrl_model"
SIDECAR_SUFFIX = ".action_interface.json"
RESET_STATE_NAME = "league_reset_state.pt"  # the exploiter's starting weights (never matches *.cleanrl_model)
CRITIC_RESET_STATE_NAME = "league_critic_reset_state.pt"  # its starting privileged critic (POLYVISION_LEAGUE_RESET_CRITIC)
PAIRING_SUFFIX = ".pairing.json"  # combat_selfplay.PAIRING_FILE_SUFFIX (kept equal by a test)
_CYCLE_RE = re.compile(r"_c(\d+)\.cleanrl_model$")


def _f(environ, key, default):
    raw = environ.get(key)
    return float(default) if raw in (None, "") else float(raw)


def _i(environ, key, default):
    raw = environ.get(key)
    return int(default) if raw in (None, "") else int(float(raw))


def _b(environ, key) -> bool:
    return str(environ.get(key, "") or "").strip().lower() in ("1", "true", "yes", "on")


@dataclass
class RoleConfig:
    """One learner's league role and the shared folder layout."""

    role: str
    root: str
    publish_every: int = 250_000
    cycle_steps: int = 1_000_000
    win_threshold: float = 0.7
    fallback_threshold: float = 0.1
    min_games: int = 200
    window: int = 500
    reset_prob: float = 1.0
    novelty_beta: float = 0.0
    novelty_cap: float = 3.0
    novelty_k: int = 10
    novelty_gate: float = 1.0
    archive_max: int = 5000
    archive_reload: int = 10
    reset_critic: bool = False
    new_param_lr_per_cycle: str = ""
    diversity_every: int = 0
    diversity_bandwidth: float = 1.0
    pairing_persist: bool = False

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"{ROLE_ENV_VAR}={self.role!r}: expected one of {ROLES}")
        if not self.root:
            raise ValueError(f"{ROLE_ENV_VAR}={self.role} needs {ROOT_ENV_VAR} (the shared league folder)")
        self.root = os.path.abspath(self.root)
        if not 0.0 <= self.reset_prob <= 1.0:
            raise ValueError("POLYVISION_LEAGUE_RESET_PROB must be between 0 and 1")
        if not 0.0 < self.win_threshold <= 1.0:
            raise ValueError("POLYVISION_LEAGUE_WIN_THRESHOLD must be in (0, 1]")
        if self.cycle_steps <= 0 or self.publish_every <= 0 or self.window <= 0:
            raise ValueError("league cycle / publish / window sizes must be positive")
        if self.novelty_beta < 0 or self.novelty_cap < 0 or self.novelty_k <= 0:
            raise ValueError("novelty beta and cap must be >= 0 and k > 0")
        mode = str(self.new_param_lr_per_cycle or "").strip().lower()
        mode = {"0": "", "off": "", "1": "cycle", "true": "cycle"}.get(mode, mode)
        if mode not in ("", "cycle", "reset"):
            raise ValueError("POLYVISION_LEAGUE_NEW_PARAM_LR_PER_CYCLE: expected cycle, reset or unset")
        self.new_param_lr_per_cycle = mode
        if self.diversity_every < 0 or not self.diversity_bandwidth > 0:
            raise ValueError("POLYVISION_LEAGUE_DIVERSITY_EVERY must be >= 0 and _BANDWIDTH > 0")
        if (self.reset_critic or self.new_param_lr_per_cycle) and self.role not in EXPLOITER_ROLES:
            raise ValueError("POLYVISION_LEAGUE_RESET_CRITIC / _NEW_PARAM_LR_PER_CYCLE are for exploiter roles")

    @classmethod
    def from_env(cls, environ=None) -> Optional["RoleConfig"]:
        """None when POLYVISION_LEAGUE_ROLE is unset or empty (every league-role code path stays off)."""
        e = os.environ if environ is None else environ
        role = str(e.get(ROLE_ENV_VAR, "") or "").strip().lower()
        if not role:
            return None
        exploiter = role in EXPLOITER_ROLES
        return cls(role=role, root=str(e.get(ROOT_ENV_VAR, "") or "").strip(),
                   publish_every=_i(e, "POLYVISION_LEAGUE_PUBLISH_EVERY", 250_000),
                   cycle_steps=_i(e, "POLYVISION_LEAGUE_CYCLE_STEPS", 1_000_000),
                   win_threshold=_f(e, "POLYVISION_LEAGUE_WIN_THRESHOLD", 0.7),
                   min_games=_i(e, "POLYVISION_LEAGUE_MIN_GAMES", 200),
                   window=_i(e, "POLYVISION_LEAGUE_WINDOW", 500),
                   reset_prob=_f(e, "POLYVISION_LEAGUE_RESET_PROB", 0.25 if role == "league_exploiter" else 1.0),
                   novelty_beta=_f(e, "POLYVISION_LEAGUE_NOVELTY_BETA", 0.1 if exploiter else 0.0),
                   novelty_cap=_f(e, "POLYVISION_LEAGUE_NOVELTY_CAP", 3.0),
                   novelty_k=_i(e, "POLYVISION_LEAGUE_NOVELTY_K", 10),
                   novelty_gate=_f(e, "POLYVISION_LEAGUE_NOVELTY_GATE", 0.5 if role == "league_exploiter" else 1.0),
                   archive_max=_i(e, "POLYVISION_LEAGUE_ARCHIVE_MAX", 5000),
                   archive_reload=_i(e, "POLYVISION_LEAGUE_ARCHIVE_RELOAD", 10),
                   reset_critic=_b(e, "POLYVISION_LEAGUE_RESET_CRITIC"),
                   new_param_lr_per_cycle=str(e.get("POLYVISION_LEAGUE_NEW_PARAM_LR_PER_CYCLE", "") or ""),
                   diversity_every=_i(e, "POLYVISION_LEAGUE_DIVERSITY_EVERY", 0),
                   diversity_bandwidth=_f(e, "POLYVISION_LEAGUE_DIVERSITY_BANDWIDTH", 1.0),
                   pairing_persist=_b(e, "POLYVISION_LEAGUE_PAIRING_PERSIST"))

    # -- layout ---------------------------------------------------------------------------------------------------
    @property
    def exploiter(self) -> bool:
        return self.role in EXPLOITER_ROLES

    @property
    def prefix(self) -> str:
        return ROLE_PREFIX[self.role]

    @property
    def pool_dir(self) -> str:
        return os.path.join(self.root, "pool")

    @property
    def main_dir(self) -> str:
        return os.path.join(self.root, "main")

    @property
    def main_latest(self) -> str:
        return os.path.join(self.main_dir, LATEST_NAME)

    @property
    def fingerprints_dir(self) -> str:
        return os.path.join(self.root, "fingerprints")

    @property
    def pairing_dir(self) -> str:
        return os.path.join(self.root, "pairing")

    @property
    def pairing_path(self) -> str:
        """The role's live pairing table (POLYVISION_LEAGUE_PAIRING_PERSIST): <root>/pairing/<role>.json."""
        return os.path.join(self.pairing_dir, f"{self.role}.json")

    def handback_globs(self) -> List[str]:
        """The exploiter snapshots' pairing files main reads back (their games against main)."""
        return [os.path.join(self.pool_dir, f"{p}_c*{PAIRING_SUFFIX}") for p in ("mexp", "lexp")]

    def ensure_dirs(self) -> None:
        for d in (self.pool_dir, self.main_dir, self.fingerprints_dir):
            os.makedirs(d, exist_ok=True)
        if self.pairing_persist:
            os.makedirs(self.pairing_dir, exist_ok=True)

    def pool_glob(self, prefix: str = "*") -> str:
        return os.path.join(self.pool_dir, f"{prefix}.cleanrl_model")

    def league_environ(self) -> Dict[str, str]:
        """The POLYVISION_COMBAT_LEAGUE_* settings the role's matchmaking needs (the launcher overlays these)."""
        env = {"POLYVISION_COMBAT_LEAGUE": "1", ROLE_ENV_VAR: self.role, ROOT_ENV_VAR: self.root,
               "POLYVISION_COMBAT_LEAGUE_GLOB": self.pool_glob("*"),
               "POLYVISION_COMBAT_LEAGUE_SHARE": "process", "POLYVISION_LEAGUE_FINGERPRINT": "1",
               "POLYVISION_LEAGUE_PAIRING": "1"}
        if self.role == "main_exploiter":
            env["POLYVISION_COMBAT_LEAGUE_TARGET"] = self.main_latest
            env["POLYVISION_COMBAT_LEAGUE_TARGET_HISTORY_GLOB"] = self.pool_glob("main_*")
        if self.role == "main":
            env["POLYVISION_COMBAT_LEAGUE_EXPLOITER_GLOB"] = self.pool_glob("mexp_*")
        if self.pairing_persist:  # CHANGELOG 200-204 (opt-in)
            env["POLYVISION_LEAGUE_PAIRING_PERSIST"] = "1"
            env["POLYVISION_LEAGUE_PAIRING_SHARED"] = self.pairing_path
            if self.role == "main":
                env["POLYVISION_LEAGUE_PAIRING_HANDBACK"] = ":".join(self.handback_globs())
        return env

    def name_for(self, step: int, cycle: int) -> str:
        return f"main_{int(step)}" if self.role == "main" else f"{self.prefix}_c{int(cycle)}"

    def meta(self) -> dict:
        """The sidecar record of the role (informational: league roles change rewards and info, not inputs)."""
        return {"version": LEAGUE_ROLES_VERSION, "role": self.role, "root": self.root}

    def extensions(self) -> dict:
        """The CHANGELOG 200-204 options that are on (empty with all of them off): a sidecar record."""
        out = {}
        if self.reset_critic:
            out["reset_critic"] = True
        if self.new_param_lr_per_cycle:
            out["new_param_lr_per_cycle"] = self.new_param_lr_per_cycle
        if self.diversity_every:
            out["diversity_every"] = int(self.diversity_every)
            out["diversity_bandwidth"] = float(self.diversity_bandwidth)
        if self.pairing_persist:
            out["pairing_persist"] = True
        return out


OUTCOME_ONLY_REWARD_ENV = {
    # exploiters: win / loss only (DESIGN 5; league.md (f)); the teacher is off in the launcher
    "POLYVISION_COMBAT_REWARD_SHAPING_SCALE": "0", "POLYVISION_COMBAT_REWARD_TURN_PENALTY": "0",
    "POLYVISION_COMBAT_REWARD_EARLY_WIN": "0", "POLYVISION_COMBAT_REWARD_TERMINAL_POTENTIAL": "0",
}


# --- publishing -----------------------------------------------------------------------------------------------

def _atomic_json(path: str, obj) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)


def publish(state_dict, meta: dict, pool_dir: str, name: str, critic_state=None) -> str:
    """Write <pool_dir>/<name>.cleanrl_model and its sidecar: the sidecar first, each to a temporary name moved
    into place with os.replace, so a league globbing the pool (it requires the sidecar) never sees a half-written
    checkpoint. `critic_state` (optional) goes beside it as the privileged critic file. Returns the weights path."""
    import torch

    os.makedirs(pool_dir, exist_ok=True)
    stem = name[: -len(".cleanrl_model")] if name.endswith(".cleanrl_model") else name
    path = os.path.join(pool_dir, stem + ".cleanrl_model")
    _atomic_json(path + SIDECAR_SUFFIX, meta)
    if critic_state is not None:
        from py_rl.cleanrl.cleanrl.privileged_critic import privileged_critic_path

        cp = privileged_critic_path(path)
        tmp = f"{cp}.tmp{os.getpid()}"
        torch.save({k: v.detach().to("cpu") for k, v in critic_state.items()}, tmp)
        os.replace(tmp, cp)
    tmp = f"{path}.tmp{os.getpid()}"
    torch.save({k: v.detach().to("cpu") for k, v in state_dict.items()}, tmp)
    os.replace(tmp, path)
    return path


def published_cycles(pool_dir: str, prefix: str) -> List[int]:
    out = []
    for p in glob.glob(os.path.join(pool_dir, f"{prefix}_c*.cleanrl_model")):
        m = _CYCLE_RE.search(os.path.basename(p))
        if m and os.path.isfile(p + SIDECAR_SUFFIX):
            out.append(int(m.group(1)))
    return sorted(out)


# --- learning-rate schedules ----------------------------------------------------------------------------------

def lr_at(lr0: float, update: int, global_step: int, total_steps: int, anneal: bool, warmup_updates: int = 0,
          floor: float = 0.0, scale: float = 1.0) -> float:
    """The main agent's rate: linear warmup over `warmup_updates` updates (update 1 runs at lr0 / warmup), then
    constant (anneal False) or ppo.py's linear anneal by step, never below floor * lr0; times `scale` (--lr-scale,
    e.g. 0.5 on a resume). With warmup 0, floor 0 and scale 1 this is exactly (1 - step / total) * lr0 when annealing."""
    lr = float(lr0)
    if anneal:
        lr = (1.0 - global_step / float(total_steps)) * lr
        if floor > 0.0:
            lr = max(lr, float(floor) * float(lr0))
    if warmup_updates > 0 and update < warmup_updates:
        lr = lr * (max(1, int(update)) / float(warmup_updates))
    return lr * float(scale)


def cycle_lr(lr0: float, cycle: int, step_in_cycle: int, update_in_cycle: int, cycle_steps: int,
             warmup_updates: int = 0, floor: float = 0.0, cycle_decay: float = 1.0, scale: float = 1.0) -> float:
    """An exploiter's rate: inside each cycle, warmup over `warmup_updates` updates, then linear decay from
    lr0 * cycle_decay**cycle to floor * lr0 at `cycle_steps`; restarts at every cycle. Times `scale`."""
    peak = float(lr0) * float(cycle_decay) ** int(cycle)
    lo = float(floor) * float(lr0)
    frac = min(1.0, max(0.0, step_in_cycle / float(cycle_steps)))
    lr = lo + (peak - lo) * (1.0 - frac) if peak > lo else peak
    if warmup_updates > 0 and update_in_cycle < warmup_updates:
        lr = lr * (max(1, int(update_in_cycle)) / float(warmup_updates))
    return lr * float(scale)


# --- game scores from end infos --------------------------------------------------------------------------------

def game_score(info: dict) -> Optional[float]:
    """1 win, 0 loss, 0.5 timeout / no winner (AlphaStar's payoff), from the league's own field when present."""
    if not isinstance(info, dict):
        return None
    if "combat_league_score" in info:
        return float(info["combat_league_score"])
    outcome = info.get("combat_outcome")
    if outcome is None:
        return None
    return 1.0 if outcome == "win" else 0.0 if outcome == "loss" else 0.5


# Branches whose games measure an exploiter against its target set (the publish rule's win rate).
TARGET_BRANCHES = {"main_exploiter": ("target",), "league_exploiter": None}  # None: every league game


class ExploiterCycle:
    """An exploiter's cycle: rolling score against its target set; publish at >= win_threshold (after min_games)
    or after cycle_steps; after a publish reset with reset_prob (main exploiter 1, league exploiter 0.25)."""

    def __init__(self, cfg: RoleConfig, start_step: int = 0, rng: Optional[np.random.Generator] = None):
        if not cfg.exploiter:
            raise ValueError(f"ExploiterCycle is for exploiters, not {cfg.role}")
        self.cfg = cfg
        self.cycle = 0
        self.cycle_start_step = int(start_step)
        self.cycle_start_update = 0
        self.scores: deque = deque(maxlen=int(cfg.window))
        self.rng = rng if rng is not None else np.random.default_rng()
        self.published: List[str] = []

    # -- bookkeeping ----------------------------------------------------------------------------------------------
    def observe(self, final_infos: Iterable) -> int:
        """Scores of the finished games against the target set; returns how many were counted."""
        branches = TARGET_BRANCHES.get(self.cfg.role)
        n = 0
        for item in final_infos:
            info = item[1] if isinstance(item, tuple) else item
            if not isinstance(info, dict) or "combat_league_opponent" not in info:
                continue
            if branches is not None and str(info.get("combat_league_branch")) not in branches:
                continue
            s = game_score(info)
            if s is None:
                continue
            self.scores.append(float(s))
            n += 1
        return n

    def win_rate(self) -> float:
        return float(np.mean(self.scores)) if self.scores else 0.0

    def step_in_cycle(self, global_step: int) -> int:
        return max(0, int(global_step) - self.cycle_start_step)

    def should_publish(self, global_step: int) -> Optional[str]:
        """'win_rate' or 'cycle_steps' when a publish is due, else None."""
        if len(self.scores) >= self.cfg.min_games and self.win_rate() >= self.cfg.win_threshold:
            return "win_rate"
        if self.step_in_cycle(global_step) >= self.cfg.cycle_steps:
            return "cycle_steps"
        return None

    def name(self) -> str:
        return self.cfg.name_for(0, self.cycle)

    def after_publish(self, global_step: int, update: int, path: Optional[str] = None) -> bool:
        """Start the next cycle; returns True when the weights are to be reset (always for the main exploiter,
        with probability reset_prob for the league exploiter). The window restarts either way."""
        if path:
            self.published.append(path)
        reset = bool(self.cfg.reset_prob >= 1.0 or self.rng.random() < self.cfg.reset_prob)
        self.cycle += 1
        self.cycle_start_step = int(global_step)
        self.cycle_start_update = int(update)
        self.scores.clear()
        return reset

    def lr(self, lr0: float, global_step: int, update: int, warmup_updates: int = 0, floor: float = 0.0,
           cycle_decay: float = 1.0, scale: float = 1.0) -> float:
        return cycle_lr(lr0, self.cycle, self.step_in_cycle(global_step), int(update) - self.cycle_start_update,
                        self.cfg.cycle_steps, warmup_updates, floor, cycle_decay, scale)

    # -- resume ---------------------------------------------------------------------------------------------------
    def state(self) -> dict:
        return {"cycle": self.cycle, "cycle_start_step": self.cycle_start_step,
                "cycle_start_update": self.cycle_start_update, "scores": list(self.scores),
                "published": list(self.published)}

    def load_state(self, st: dict) -> None:
        self.cycle = int(st.get("cycle", 0))
        self.cycle_start_step = int(st.get("cycle_start_step", 0))
        self.cycle_start_update = int(st.get("cycle_start_update", 0))
        self.scores = deque((float(x) for x in st.get("scores", [])), maxlen=int(self.cfg.window))
        self.published = list(st.get("published", []))


# --- behaviour fingerprints and novelty -------------------------------------------------------------------------

# Our own enum names (Types.UNIT / Types.TECHNOLOGY keys, as tools/arena_bot.py already uses them).
FP_UNIT_TYPES = ("WARRIOR", "RIDER", "DEFENDER", "SWORDMAN", "ARCHER", "CATAPULT", "KNIGHT", "MIND_BENDER", "BOAT",
                 "SHIP", "BATTLESHIP", "SUPERUNIT", "CLOAK", "DAGGER")
FP_TECHS = ("CLIMBING", "FISHING", "HUNTING", "ORGANIZATION", "RIDING", "ARCHERY", "FARMING", "FORESTRY",
            "FREE_SPIRIT", "MEDITATION", "MINING", "ROADS", "SAILING", "SHIELDS", "WHALING", "AQUATISM", "CHIVALRY",
            "CONSTRUCTION", "MATHEMATICS", "NAVIGATION", "SMITHERY", "SPIRITUALISM", "TRADE", "PHILOSOPHY",
            "DIPLOMACY")
FP_ECON = ("combat_end_raw_numCities_ours", "combat_end_raw_roads_ours", "combat_end_raw_giants_ours",
           "combat_end_raw_city_level_mean_ours", "combat_end_raw_city_level_max_ours",
           "combat_end_raw_cities_level5plus_ours", "combat_end_raw_ruins_examined_ours", "combat_end_raw_connected_ours")
FP_TOP_K_TECHS = 6
NEVER_TURN = 40.0  # the turn a fingerprint uses for "never" (beyond any 30-turn game)


def fingerprint_names() -> List[str]:
    return (list(FP_ECON) + [f"trained_{u}" for u in FP_UNIT_TYPES] + ["trained_other"]
            + [f"alive_{u}" for u in FP_UNIT_TYPES] + [f"tech_turn_{t}" for t in FP_TECHS]
            + [f"tech_rank_{t}" for t in FP_TECHS]
            + ["first_attack_turn", "first_contact_turn", "end_turn", "own_cities", "kills_ours", "units_ours"])


def _turn(v) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return NEVER_TURN
    return NEVER_TURN if v < 0 else v


def fingerprint(info: dict) -> np.ndarray:
    """The game's raw behaviour vector (fingerprint_names order) from its end info: econ end stats, units trained
    and alive by type, each tech's first-research turn and its rank in the first FP_TOP_K_TECHS researched, first
    attack / contact turns, end turn, cities, kills, units. Missing fields count as 0 / never."""
    g = lambda k, d=0.0: float(info.get(k, d) or 0.0)  # noqa: E731
    out = [g(k) for k in FP_ECON]
    trained_other = 0.0
    known = set(FP_UNIT_TYPES)
    for k, v in info.items():
        if k.startswith("league_fp_trained_") and k[len("league_fp_trained_"):] not in known:
            trained_other += float(v or 0.0)
    out += [g(f"league_fp_trained_{u}") for u in FP_UNIT_TYPES] + [trained_other]
    out += [g(f"combat_end_raw_units_{u}_ours") for u in FP_UNIT_TYPES]
    turns = {t: _turn(info.get(f"league_fp_tech_turn_{t}", -1)) for t in FP_TECHS}
    out += [turns[t] for t in FP_TECHS]
    order = [t for t in str(info.get("league_fp_tech_order", "") or "").split(",") if t][:FP_TOP_K_TECHS]
    rank = {t: i + 1 for i, t in enumerate(order)}
    out += [float(FP_TOP_K_TECHS + 1 - rank[t]) if t in rank else 0.0 for t in FP_TECHS]
    out += [_turn(info.get("league_fp_first_attack_turn", -1)), _turn(info.get("combat_first_contact_tick", -1)),
            g("league_fp_end_turn"), g("combat_end_own_cities"), g("combat_end_raw_nKills_ours"),
            g("combat_end_raw_units_ours")]
    return np.asarray(out, dtype=np.float64)


class NoveltyArchive:
    """A bounded archive of fingerprints (newest kept). Distances are Euclidean in the archive's standardised space
    (per-feature mean and std over the archive, std floored at 1) divided by sqrt(dim), averaged over the k nearest."""

    def __init__(self, k: int = 10, max_size: int = 5000):
        self.k = int(k)
        self.items: deque = deque(maxlen=int(max_size))
        self._stats = None

    def __len__(self):
        return len(self.items)

    def add(self, fp) -> None:
        self.items.append(np.asarray(fp, dtype=np.float64))
        self._stats = None

    def extend(self, fps) -> None:
        for fp in fps:
            self.items.append(np.asarray(fp, dtype=np.float64))
        self._stats = None

    def clear(self) -> None:
        self.items.clear()
        self._stats = None

    def _standardise(self):
        if self._stats is None:
            X = np.stack(list(self.items))
            mu = X.mean(axis=0)
            sd = np.maximum(X.std(axis=0), 1.0)
            self._stats = (X, mu, sd)
        return self._stats

    def knn_distance(self, fp) -> float:
        """Mean distance to the k nearest archive members; 0.0 for an empty archive."""
        if not self.items:
            return 0.0
        X, mu, sd = self._standardise()
        z = (np.asarray(fp, dtype=np.float64) - mu) / sd
        Z = (X - mu) / sd
        d = np.sqrt(((Z - z) ** 2).sum(axis=1)) / math.sqrt(max(1, Z.shape[1]))
        k = min(self.k, d.shape[0])
        return float(np.sort(d)[:k].mean())


def novelty_bonus(info: dict, archive: NoveltyArchive, beta: float, cap: float, gate: float = 0.5) -> float:
    """beta * min(kNN distance of the game's fingerprint to the archive, cap), paid only when the game's score is
    >= gate (so novelty never pays for losing); 0 otherwise or when beta is 0."""
    if beta <= 0.0:
        return 0.0
    s = game_score(info)
    if s is None or s < gate:
        return 0.0
    return float(beta) * min(archive.knn_distance(fingerprint(info)), float(cap))


def append_fingerprints(path: str, infos: Iterable) -> int:
    """Append the fingerprints of finished games (dicts or (slot, info)) as JSON lines; returns how many."""
    rows = []
    for item in infos:
        info = item[1] if isinstance(item, tuple) else item
        if isinstance(info, dict) and "combat_outcome" in info:
            row = {"fp": [round(float(x), 4) for x in fingerprint(info)], "score": game_score(info)}
            if "league_fp_byturn_turn" in info:  # strategy z (POLYVISION_STRATZ_TURN): the by-turn statistic too
                from py_rl.cleanrl.cleanrl.strategy_z import game_stats
                row["stratz"] = game_stats(info)
            rows.append(json.dumps(row))
    if not rows:
        return 0
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    return len(rows)


def load_fingerprints(paths: Sequence[str], max_rows: int = 5000) -> List[np.ndarray]:
    """The newest max_rows fingerprints from JSON-lines files (unreadable lines skipped; wrong widths dropped)."""
    dim = len(fingerprint_names())
    out: deque = deque(maxlen=int(max_rows))
    for p in paths:
        try:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    try:
                        fp = json.loads(line)["fp"]
                    except (ValueError, KeyError, TypeError):
                        continue
                    if len(fp) == dim:
                        out.append(np.asarray(fp, dtype=np.float64))
        except OSError:
            continue
    return list(out)


def archive_paths(cfg: RoleConfig, own_current: Optional[str] = None) -> List[str]:
    """The archive's sources: main's fingerprints and every exploiter's past cycles (not the running cycle)."""
    files = sorted(glob.glob(os.path.join(cfg.fingerprints_dir, "*.jsonl")))
    return [p for p in files if own_current is None or os.path.abspath(p) != os.path.abspath(own_current)]


def apply_novelty_bonus(store, final_infos: Sequence, bonus_fn) -> Tuple[int, float]:
    """Add bonus_fn(info) to the reward of each finished game's last learner row (done_next), before GAE.
    The k-th finished game of a slot in final_infos (time order) is the k-th done_next row of that slot in the store.
    A slot whose counts disagree is skipped. Returns (games paid, total bonus)."""
    if not final_infos:
        return 0, 0.0
    order, off, seg_slots = store.segment_order()
    dn = store.col("done_next")
    by_slot: Dict[int, List[int]] = {}
    for k, s in enumerate(seg_slots):
        rows = order[off[k]:off[k + 1]]
        by_slot[int(s)] = [int(r) for r in rows if dn[r]]
    games: Dict[int, List[dict]] = {}
    for slot, info in final_infos:
        games.setdefault(int(slot), []).append(info)
    rew = store.cols["reward"]
    paid, total = 0, 0.0
    for slot, infos in games.items():
        rows = by_slot.get(slot, [])
        if len(rows) != len(infos):
            continue
        for r, info in zip(rows, infos):
            b = float(bonus_fn(info))
            if b != 0.0:
                rew[r] = np.float32(float(rew[r]) + b)
                paid += 1
                total += b
    return paid, total


# --- optimizer helpers -------------------------------------------------------------------------------------------

def reset_optimizer_state(optimizer) -> None:
    """Forget Adam's moments and step counts (an exploiter's reset)."""
    optimizer.state.clear()


# --- critic reset (POLYVISION_LEAGUE_RESET_CRITIC, CHANGELOG 200-204) ----------------------------------------------

def is_value_head_key(name: str) -> bool:
    """A state-dict key of the network's own value estimate: the `critic` head (any nesting, as ppo_ragged's
    non-critic parameter split) and spatial_resnet_any's `seat_value_head` (+nseat_value) and `seat_rank_head`
    (+seat_rank, CHANGELOG 216: its expected placement reward is the value above two seats)."""
    dotted = "." + str(name)
    return ".critic." in dotted or ".seat_value_head." in dotted or ".seat_rank_head." in dotted


def with_start_value_heads(new_sd: dict, start_sd: dict) -> Tuple[dict, int]:
    """`new_sd` (the reset's actor source, e.g. main's latest) with every value-head tensor taken from `start_sd`
    (the exploiter's own start) where both have it with the same shape. Returns (state dict, tensors replaced)."""
    out = dict(new_sd)
    n = 0
    for k, v in new_sd.items():
        if is_value_head_key(k) and k in start_sd and tuple(start_sd[k].shape) == tuple(v.shape):
            out[k] = start_sd[k]
            n += 1
    return out, n


# --- pairing hand-back (POLYVISION_LEAGUE_PAIRING_PERSIST, CHANGELOG 200-204) ----------------------------------------

_MAIN_LABEL_RE = re.compile(r"(^|/)(main_\d+|latest)$")


def is_main_opponent(info: dict, role: str) -> bool:
    """Whether an exploiter's finished game was against main: the main exploiter's target / target_history branches;
    for the league exploiter an opponent labelled pool/main_<step> or main/latest."""
    if not isinstance(info, dict) or "combat_league_opponent" not in info:
        return False
    if role == "main_exploiter" and str(info.get("combat_league_branch")) in ("target", "target_history"):
        return True
    label = str(info["combat_league_opponent"])
    return not label.startswith("self/") and bool(_MAIN_LABEL_RE.search(label))


def observe_handback(table, final_infos: Iterable, role: str) -> int:
    """Record into `table` (a combat_selfplay.PairingTable) the pairing games of an exploiter against main, from the
    exploiter's side (main reads them with opponent_view). Returns how many were recorded."""
    from pol_env.Tribes.py.combat_selfplay import pair_record_from_info

    n = 0
    for item in final_infos:
        info = item[1] if isinstance(item, tuple) else item
        if not is_main_opponent(info, role):
            continue
        rec = pair_record_from_info(info)
        if rec is None:
            continue
        lt, opps, score, size, seats = rec
        table.record(lt, opps, score, size=size, seats=seats)
        n += 1
    return n


# --- population diversity over the fingerprint archive (CHANGELOG 200-204) ---------------------------------------------

def _standardised(X: np.ndarray) -> np.ndarray:
    """NoveltyArchive's space: per-feature mean and std (floored at 1) over X, divided by sqrt(dim) so a Euclidean
    distance is an RMS per-feature distance."""
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1.0)
    return (X - mu) / sd / math.sqrt(max(1, X.shape[1]))


def _kernel_stats(E: np.ndarray, bandwidth: float) -> Tuple[float, float]:
    """(log det of the RBF kernel matrix exp(-d^2 / (2 l^2)), mean pairwise distance) over the rows of E."""
    sq = (E * E).sum(axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (E @ E.T), 0.0)
    n = E.shape[0]
    iu = np.triu_indices(n, k=1)
    mean_d = float(np.sqrt(d2[iu]).mean()) if n > 1 else 0.0
    K = np.exp(-d2 / (2.0 * float(bandwidth) ** 2))
    sign, logdet = np.linalg.slogdet(K + 1e-6 * np.eye(n))
    return (float(logdet) if sign > 0 else float("-inf")), mean_d


def diversity_metrics(members: Dict[str, Sequence], bandwidth: float = 1.0, max_games: int = 256,
                      seed: int = 0) -> Dict[str, float]:
    """Population diversity of a league from its behaviour fingerprints (DvD, Parker-Holder et al. 2020).

    `members` maps a member (a fingerprint file: main, mexp_c0, lexp_c1, ...) to its fingerprints. Every game is
    standardised together (`_standardised`); a member's embedding is the mean of its games.
      population_logdet         log det of the RBF kernel over member embeddings (<= 0; 0 = mutually far apart,
                                very negative = near-duplicates). Needs >= 2 members
      population_mean_distance  mean pairwise distance between member embeddings
      population_members        members with at least one game
      games_logdet_per_game     the same log det over up to `max_games` games (a fixed-seed sample), divided by their
                                number so archives of different sizes compare
      games_mean_distance       mean pairwise distance between those games
      games                     games in the archive
    Keys are returned under league/diversity/. Empty dict when there are no games."""
    names = [k for k in sorted(members) if len(members[k])]
    if not names:
        return {}
    blocks = [np.asarray(np.stack([np.asarray(f, dtype=np.float64) for f in members[k]]), dtype=np.float64)
              for k in names]
    X = np.concatenate(blocks, axis=0)
    Z = _standardised(X)
    out: Dict[str, float] = {"league/diversity/games": float(X.shape[0]),
                             "league/diversity/population_members": float(len(names))}
    off = np.cumsum([0] + [b.shape[0] for b in blocks])
    E = np.stack([Z[off[i]:off[i + 1]].mean(axis=0) for i in range(len(names))])
    if len(names) >= 2:
        ld, md = _kernel_stats(E, bandwidth)
        out["league/diversity/population_logdet"] = ld
        out["league/diversity/population_mean_distance"] = md
    if X.shape[0] >= 2:
        idx = np.arange(X.shape[0])
        if X.shape[0] > max_games:
            idx = np.sort(np.random.default_rng(seed).choice(X.shape[0], size=int(max_games), replace=False))
        ld, md = _kernel_stats(Z[idx], bandwidth)
        out["league/diversity/games_logdet_per_game"] = ld / float(len(idx))
        out["league/diversity/games_mean_distance"] = md
    return out


def league_diversity(cfg: RoleConfig, per_member: int = 500, max_games: int = 256) -> Dict[str, float]:
    """diversity_metrics over every <root>/fingerprints/*.jsonl, the newest `per_member` games of each file."""
    members = {}
    for p in sorted(glob.glob(os.path.join(cfg.fingerprints_dir, "*.jsonl"))):
        name = os.path.basename(p)[: -len(".jsonl")]
        members[name] = load_fingerprints([p], per_member)
    return diversity_metrics(members, cfg.diversity_bandwidth, max_games)
