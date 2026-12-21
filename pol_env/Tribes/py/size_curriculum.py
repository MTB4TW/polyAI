"""Board-size curriculum and time-shared shard sizes for any-size combat (CHANGELOG 213-214).

Opt-in: POLYVISION_SIZE_CURRICULUM=rotate|weak (needs POLYVISION_ANY_SIZE=1 and ppo_batched --scheduler ragged).
Unset or 0: nothing here runs, the shards keep any_size.assign_shard_sizes' fixed split (unchanged).

Why shards and not games
- engine_fast.Batch takes the board side once, in its constructor (`Batch(games, size, ...)`; its docstring: "games
  slots of one board size"), and every per-tick array it returns is dense over that side (`views()` tiles are
  int16[games, planes, size * size]). `reset` has no size argument. So one engine Batch cannot hold games of two
  sizes, and per-game size sampling inside one shard needs an engine change (a padded Batch, or one Batch per size
  inside a shard process with the slot machine and kernels taught to span them). Neither exists.
- The feasible approximation: a shard's size can change between rollouts. The shard process rebuilds its engine
  Batch and slot envs at the new size (reusing its one JVM wrapper, so no JVM start), and its slots start new games.
  Over time the share of slot-rollouts per size follows target weights, also when there are fewer shards than
  sizes, or weights the shard count cannot split (2 shards, 11:3,14:1 is [11, 14] in the fixed split).

What a resize costs (honest limits)
- The games in progress on a resized shard end without a result: their last rollout's rows were bootstrapped from
  the value of the state after the drain (a truncation, as at any rollout end), but the game never reaches its end,
  so no win/loss reward, no final info, and those games' late states are never seen. A shard is therefore resized
  only after its slots finished `games_per_slot` games on average since its last build (default 2: at most about a
  quarter of its games are cut), and at most `max_moves` shards per rollout boundary (default 1).
- The league PFSP win-rate table of a rebuilt shard is carried over (CombatLeague.share_stats), but its snapshot
  pool and champion are rebuilt (their caches start empty).
- A --resume restores the curriculum from <run dir>/size_curriculum.json (CHANGELOG 226): the deficit debt, the
  realised counts, the recent scores and the shards' sizes, so crash-restarts do not reset the schedule to its first
  split. The file is written (atomically) after every rollout, so it can be a little ahead of the checkpoint resumed
  from. A missing, unreadable or mismatched file (other mode, sizes or shard count) falls back to the first split, as
  before. The per-shard game counts are not restored (a resumed shard starts new games).

Modes
- rotate: target weights = the configured mix (POLYVISION_POLYBOTS_SIZES), honoured over time by a deficit
  scheduler (each period every size is owed weight * shards shard-periods; the shards go to the largest debts).
- weak: as rotate, but each size's weight is its configured weight times a bounded multiplier that grows as its
  recent learner score falls: m_s = clip(((1 - p_s) / mean_q(1 - p))^power, lo, hi), p_s the size's score over its
  last `window` finished games (Laplace-smoothed (sum + 1) / (n + 2); win 1, loss 0, timeout `timeout_score`, or the
  game's combat_league_score in N-seat games), mean_q weighted by the configured mix. A size with fewer than
  `min_games` recent games keeps m = 1. Bounds default to [0.5, 2].

Settings (environment, read once by the trainer; the shards never read them)
  POLYVISION_SIZE_CURRICULUM            0 (off) | rotate | weak
  POLYVISION_SIZE_CURRICULUM_BOUNDS     "0.5,2"   multiplier bounds of a size's weight (weak)
  POLYVISION_SIZE_CURRICULUM_POWER      1.0       exponent of the difficulty ratio (weak)
  POLYVISION_SIZE_CURRICULUM_WINDOW     200       recent finished games per size (weak)
  POLYVISION_SIZE_CURRICULUM_MIN_GAMES  20        games a size needs before its weight moves (weak)
  POLYVISION_SIZE_CURRICULUM_TIMEOUT    0.5       score of a timed-out game (weak)
  POLYVISION_SIZE_CURRICULUM_GAMES_PER_SLOT 2.0   finished games per slot before a shard may be resized
  POLYVISION_SIZE_CURRICULUM_MAX_MOVES  1         shards resized per rollout boundary at most

The padded size P (the observation width) is the largest size of the mix and never changes: only sizes of the mix
are ever assigned, so nothing here changes what a checkpoint sees or does (no contract change).
"""

from __future__ import annotations

import math
import os
from collections import deque
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

CURRICULUM_ENV_VAR = "POLYVISION_SIZE_CURRICULUM"
MODES = ("rotate", "weak")
_PREFIX = CURRICULUM_ENV_VAR + "_"


def resolve_mode(environ=None) -> Optional[str]:
    """None (off) or "rotate" / "weak". Needs POLYVISION_ANY_SIZE=1."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(CURRICULUM_ENV_VAR, "") or "").strip().lower()
    if raw in ("", "0", "false", "off"):
        return None
    if raw not in MODES:
        raise ValueError(f"{CURRICULUM_ENV_VAR}={raw!r}: expected 0, rotate or weak")
    from pol_env.Tribes.py.environment_contract import ANY_SIZE_ENV_VAR, resolve_any_size

    if not resolve_any_size(environ):
        raise ValueError(f"{CURRICULUM_ENV_VAR}={raw} needs {ANY_SIZE_ENV_VAR}=1 (a mix of board sizes)")
    return raw


def _float(environ, name, default):
    raw = str(environ.get(_PREFIX + name, "") or "").strip()
    return float(raw) if raw else float(default)


def game_score(info: dict, timeout_score: float = 0.5) -> Optional[float]:
    """The learner's score of one finished game (None: no outcome)."""
    if not isinstance(info, dict):
        return None
    if "combat_league_score" in info and info.get("league_pair_seats", 2) not in (None, 2):
        try:
            return float(info["combat_league_score"])
        except (TypeError, ValueError):
            pass
    o = info.get("combat_outcome")
    if o == "win":
        return 1.0
    if o == "loss":
        return 0.0
    if o == "timeout":
        return float(timeout_score)
    return None


def deficit_assign(weights: Sequence[float], served: np.ndarray, shards: int) -> np.ndarray:
    """Counts per size for the next period: every size is owed weight / sum * shards shard-periods this period on top
    of its running debt (`served` holds debt, updated in place); shards go one at a time to the largest debt (ties to
    the lower index). Over T periods each size's total stays within one shard-period of its share (a deficit round
    robin)."""
    w = np.asarray(weights, dtype=np.float64)
    if not (w > 0).all() or not np.isfinite(w).all():
        raise ValueError(f"size weights must be positive and finite, got {w.tolist()}")
    served += w / w.sum() * int(shards)
    counts = np.zeros(len(w), dtype=np.int64)
    for _ in range(int(shards)):
        i = int(np.argmax(served))  # first maximum: ties to the lower index (smaller size)
        counts[i] += 1
        served[i] -= 1.0
    return counts


def place(current: Sequence[int], sizes: Sequence[int], counts: Sequence[int], movable: Sequence[bool],
          max_moves: int) -> List[int]:
    """New per-shard sizes: keep every shard whose size still has room in `counts`, then move at most `max_moves`
    movable shards from sizes over their count to sizes under it (largest shortfall first, ties to the smaller size;
    the highest-numbered over-count shard moves first). Deterministic."""
    cur = [int(s) for s in current]
    sizes = [int(s) for s in sizes]
    want = {s: int(c) for s, c in zip(sizes, counts)}
    have: Dict[int, int] = {s: 0 for s in sizes}
    for s in cur:
        have[s] = have.get(s, 0) + 1
    out = list(cur)
    moves = 0
    while moves < int(max_moves):
        short = sorted((s for s in sizes if have.get(s, 0) < want[s]), key=lambda s: (-(want[s] - have.get(s, 0)), s))
        if not short:
            break
        over = [i for i in range(len(out) - 1, -1, -1)
                if movable[i] and have.get(out[i], 0) > want.get(out[i], 0)]
        if not over:
            break
        i, dst = over[0], short[0]
        have[out[i]] -= 1
        have[dst] = have.get(dst, 0) + 1
        out[i] = dst
        moves += 1
    return out


class SizeCurriculum:
    """Trainer-side state: per-size recent scores, target weights, the deficit scheduler and per-shard progress.

    observe(final_infos, shard_of) after each rollout; plan(current) before the next one returns the new per-shard
    sizes (equal to current when nothing moves); resized(shards) records that those shards were rebuilt."""

    def __init__(self, mix: Sequence[Tuple[int, float]], shards: int, mode: str = "rotate", slots_per_shard: int = 1,
                 bounds: Tuple[float, float] = (0.5, 2.0), power: float = 1.0, window: int = 200,
                 min_games: int = 20, timeout_score: float = 0.5, games_per_slot: float = 2.0, max_moves: int = 1):
        if mode not in MODES:
            raise ValueError(f"size curriculum mode {mode!r}: expected one of {MODES}")
        self.mode = mode
        self.sizes = [int(s) for s, _ in mix]
        self.base = np.array([float(w) for _, w in mix], dtype=np.float64)
        self.base /= self.base.sum()
        self.S, self.Gs = int(shards), int(slots_per_shard)
        lo, hi = float(bounds[0]), float(bounds[1])
        if not (0 < lo <= 1.0 <= hi and math.isfinite(hi)):
            raise ValueError(f"size curriculum bounds must satisfy 0 < lo <= 1 <= hi, got {bounds}")
        self.lo, self.hi = lo, hi
        self.power = float(power)
        self.min_games = int(min_games)
        self.timeout_score = float(timeout_score)
        self.games_per_slot = float(games_per_slot)
        self.max_moves = max(1, int(max_moves))
        self.recent: Dict[int, deque] = {s: deque(maxlen=int(window)) for s in self.sizes}
        self.games_since = np.zeros(self.S, dtype=np.int64)   # finished games per shard since its last build
        self.debt = np.zeros(len(self.sizes), dtype=np.float64)
        self.periods = 0
        self.resizes = 0
        self.last_moves = 0
        self.unknown_size_games = 0
        self.slot_rollouts = np.zeros(len(self.sizes), dtype=np.int64)  # realised shard-rollouts per size

    @classmethod
    def from_env(cls, shards: int, slots_per_shard: int, environ=None) -> Optional["SizeCurriculum"]:
        environ = os.environ if environ is None else environ
        mode = resolve_mode(environ)
        if mode is None:
            return None
        from pol_env.Tribes.py import any_size as AS

        raw = str(environ.get(_PREFIX + "BOUNDS", "") or "0.5,2")
        lo_s, _, hi_s = raw.partition(",")
        return cls(AS.size_mix(environ), shards, mode, slots_per_shard, bounds=(float(lo_s), float(hi_s or lo_s)),
                   power=_float(environ, "POWER", 1.0), window=int(_float(environ, "WINDOW", 200)),
                   min_games=int(_float(environ, "MIN_GAMES", 20)), timeout_score=_float(environ, "TIMEOUT", 0.5),
                   games_per_slot=_float(environ, "GAMES_PER_SLOT", 2.0),
                   max_moves=int(_float(environ, "MAX_MOVES", 1)))

    # -- the initial split ---------------------------------------------------------------------------------------------
    def initial(self) -> List[int]:
        """The first per-shard sizes: the deficit scheduler's first period (with as many shards as sizes or more it is
        assign_shard_sizes' split; with fewer, the heaviest sizes first)."""
        counts = deficit_assign(self.base, self.debt, self.S)
        out: List[int] = []
        for s, c in zip(self.sizes, counts):
            out += [s] * int(c)
        self.periods = 1
        # not counted in slot_rollouts: the trainer calls plan() before every rollout, the first included, and that
        # call counts what the first rollout really plays (counting here too logged one phantom period)
        return out

    # -- results -------------------------------------------------------------------------------------------------------
    def observe(self, final_infos: Iterable, shard_of) -> int:
        """Record each finished game (global slot, info): its size's score and its shard's progress. Returns the
        number of games recorded with a known size."""
        n = 0
        for slot, info in final_infos:
            s = int(shard_of(int(slot)))
            if 0 <= s < self.S:
                self.games_since[s] += 1
            size = info.get("polybots_board_size") if isinstance(info, dict) else None
            if size is None or int(size) not in self.recent:
                self.unknown_size_games += 1
                continue
            sc = game_score(info, self.timeout_score)
            if sc is None:
                continue
            self.recent[int(size)].append(float(sc))
            n += 1
        return n

    def score(self, size: int) -> Tuple[float, int]:
        r = self.recent[int(size)]
        return (sum(r) + 1.0) / (len(r) + 2.0), len(r)

    def multipliers(self) -> np.ndarray:
        if self.mode != "weak":
            return np.ones(len(self.sizes))
        diff = np.array([1.0 - self.score(s)[0] for s in self.sizes], dtype=np.float64)
        ref = float((self.base * diff).sum())
        m = np.ones(len(self.sizes))
        for i, s in enumerate(self.sizes):
            if self.score(s)[1] < self.min_games or ref <= 0:
                continue
            m[i] = float(np.clip((diff[i] / ref) ** self.power, self.lo, self.hi))
        return m

    def weights(self) -> np.ndarray:
        w = self.base * self.multipliers()
        return w / w.sum()

    # -- planning ------------------------------------------------------------------------------------------------------
    def plan(self, current: Sequence[int]) -> List[int]:
        """The per-shard sizes for the next rollout. Advances the deficit scheduler by one period."""
        counts = deficit_assign(self.weights(), self.debt, self.S)
        self.periods += 1
        movable = [self.games_since[i] >= self.games_per_slot * self.Gs for i in range(self.S)]
        out = place(current, self.sizes, counts, movable, self.max_moves)
        # a shard that could not move this period keeps its size: give the debt back to what was actually played
        played = np.array([sum(1 for x in out if x == s) for s in self.sizes], dtype=np.float64)
        self.debt += counts - played
        np.clip(self.debt, -self.S, self.S, out=self.debt)  # no wind-up while shards cannot move
        self.last_moves = sum(1 for a, b in zip(current, out) if int(a) != int(b))
        self._count(out)
        return out

    def _count(self, sizes: Sequence[int]) -> None:
        for x in sizes:
            self.slot_rollouts[self.sizes.index(int(x))] += 1

    def resized(self, shards: Iterable[int]) -> None:
        for s in shards:
            self.games_since[int(s)] = 0
            self.resizes += 1

    # -- logging -------------------------------------------------------------------------------------------------------
    def scalars(self, current: Sequence[int]) -> Dict[str, float]:
        """size_curriculum/* scalars: weight, configured weight, multiplier, recent score and games per size, shards
        per size now, realised share of shard-rollouts per size, resizes so far."""
        out: Dict[str, float] = {}
        w, m = self.weights(), self.multipliers()
        total = max(1, int(self.slot_rollouts.sum()))
        for i, s in enumerate(self.sizes):
            sc, n = self.score(s)
            out[f"size_curriculum/weight/{s}"] = float(w[i])
            out[f"size_curriculum/base_weight/{s}"] = float(self.base[i])
            out[f"size_curriculum/multiplier/{s}"] = float(m[i])
            out[f"size_curriculum/score/{s}"] = float(sc)
            out[f"size_curriculum/games/{s}"] = float(n)
            out[f"size_curriculum/shards/{s}"] = float(sum(1 for x in current if int(x) == s))
            out[f"size_curriculum/realised_share/{s}"] = float(self.slot_rollouts[i]) / total
        out["size_curriculum/resizes"] = float(self.resizes)
        out["size_curriculum/moves"] = float(self.last_moves)
        return out

    def line(self, current: Sequence[int]) -> str:
        w = self.weights()
        parts = []
        for i, s in enumerate(self.sizes):
            sc, n = self.score(s)
            parts.append(f"{s}:w={w[i]:.3f},p={sc:.2f}/{n},sh={sum(1 for x in current if int(x) == s)}")
        return f"[SIZE_CURRICULUM] {self.mode} " + " ".join(parts) + f" resizes={self.resizes}"

    def state(self) -> dict:
        return {"mode": self.mode, "sizes": self.sizes, "weights": self.weights().tolist(),
                "multipliers": self.multipliers().tolist(), "debt": self.debt.tolist(), "periods": self.periods,
                "resizes": self.resizes, "slot_rollouts": self.slot_rollouts.tolist(),
                "recent_scores": {str(s): [self.score(s)[0], self.score(s)[1]] for s in self.sizes},
                "shards": self.S, "recent": {str(s): list(self.recent[s]) for s in self.sizes}}

    def load_state(self, d) -> Optional[str]:
        """Restore what state() saved (CHANGELOG 226): debt, periods, resizes, realised counts and the recent scores
        (when saved). None on success; otherwise the reason, and nothing is changed (all checks before any write).
        games_since stays 0: a restored run's shards start new games."""
        try:
            if not isinstance(d, dict):
                return "not a JSON object"
            if d.get("mode") != self.mode:
                return f"mode {d.get('mode')!r} != {self.mode!r}"
            if [int(x) for x in d.get("sizes") or []] != self.sizes:
                return f"sizes {d.get('sizes')} != {self.sizes}"
            if "shards" in d and int(d["shards"]) != self.S:
                return f"{d['shards']} shards != {self.S}"
            n = len(self.sizes)
            debt = np.asarray(d["debt"], dtype=np.float64)
            rolls = np.asarray(d["slot_rollouts"], dtype=np.int64)
            if debt.shape != (n,) or rolls.shape != (n,) or not np.isfinite(debt).all() or (rolls < 0).any():
                return "debt / slot_rollouts have the wrong shape or values"
            periods, resizes = int(d["periods"]), int(d["resizes"])
            recent = {}
            for s in self.sizes:
                vals = [float(v) for v in (d.get("recent") or {}).get(str(s), [])]
                if not all(math.isfinite(v) for v in vals):
                    return f"recent scores of size {s} are not finite"
                recent[s] = vals
        except (KeyError, TypeError, ValueError) as e:
            return f"{type(e).__name__}: {e}"
        self.debt = np.clip(debt, -self.S, self.S)
        self.slot_rollouts = rolls
        self.periods, self.resizes = periods, resizes
        for s, vals in recent.items():
            self.recent[s].clear()
            self.recent[s].extend(vals)  # the deque keeps the newest `window`
        return None


def read_state_file(run_dir: Optional[str]) -> Optional[dict]:
    """<run_dir>/size_curriculum.json as a dict, or None (no folder, no file, unreadable or not JSON; printed)."""
    if not run_dir:
        return None
    path = os.path.join(run_dir, CurriculumDriver.STATE_FILE)
    if not os.path.exists(path):
        print(f"[SIZE_CURRICULUM] resume: no {path}; starting from the first split", flush=True)
        return None
    import json
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        print(f"[SIZE_CURRICULUM] resume: could not read {path} ({e}); starting from the first split", flush=True)
        return None


def restore(cur: SizeCurriculum, saved: Optional[dict], first: List[int]) -> List[int]:
    """The shards' first sizes on a resume: the saved shard_sizes when `saved` loads into `cur` and its shard_sizes
    are S sizes of the mix; otherwise `first` (and `cur` unchanged)."""
    if saved is None:
        return first
    raw = saved.get("shard_sizes") if isinstance(saved, dict) else None
    try:
        sizes = [int(x) for x in raw]
    except (TypeError, ValueError):
        sizes = None
    if sizes is None or len(sizes) != cur.S or any(x not in cur.sizes for x in sizes):
        print(f"[SIZE_CURRICULUM] resume: saved shard sizes {raw} do not fit {cur.S} shards of {cur.sizes}; "
              "starting from the first split", flush=True)
        return first
    why = cur.load_state(saved)
    if why is not None:
        print(f"[SIZE_CURRICULUM] resume: saved state not used ({why}); starting from the first split", flush=True)
        return first
    print(f"[SIZE_CURRICULUM] resume: restored period {cur.periods}, debt {np.round(cur.debt, 3).tolist()}, "
          f"shard sizes {sizes}", flush=True)
    return sizes


class CurriculumDriver:
    """The trainer's two calls (ppo_ragged): before_rollout(it) at the rollout boundary (resizes shards, returns the
    global slots whose games were cut, so the per-slot episode return can restart), after_rollout(final_infos, ...)
    (records the games, logs size_curriculum/* scalars and one [SIZE_CURRICULUM] line, writes the state JSON)."""

    STATE_FILE = "size_curriculum.json"

    def __init__(self, curriculum: SizeCurriculum, sched, seed: int, run_dir: Optional[str] = None):
        self.cur = curriculum
        self.sched = sched
        self.seed = int(seed)
        self.run_dir = run_dir

    def shard_of(self, slot: int) -> int:
        return int(slot) // int(self.sched.Gs)

    def before_rollout(self, it: int) -> np.ndarray:
        current = [int(x) for x in self.sched.board_sizes]
        new = self.cur.plan(current)
        if new == current:
            return np.zeros(0, dtype=np.int64)
        # training seeds only: the env's map seed is TRAINING_SEED_BASE + its own stream, whatever this seeds
        changed = self.sched.resize_shards(new, seed=self.seed + 7919 * int(it) + 104729)
        self.cur.resized(changed)
        now = [int(x) for x in self.sched.board_sizes]
        print(f"[SIZE_CURRICULUM] it={it} resized shard(s) {changed}: {current} -> {now}", flush=True)
        Gs = int(self.sched.Gs)
        return np.concatenate([np.arange(s * Gs, (s + 1) * Gs) for s in changed]).astype(np.int64) if changed \
            else np.zeros(0, dtype=np.int64)

    def after_rollout(self, final_infos, writer=None, step: int = 0) -> None:
        self.cur.observe(final_infos, self.shard_of)
        current = [int(x) for x in self.sched.board_sizes]
        if writer is not None:
            for k, v in self.cur.scalars(current).items():
                writer.add_scalar(k, v, step)
        print(self.cur.line(current), flush=True)
        if self.run_dir:
            import json
            path = os.path.join(self.run_dir, self.STATE_FILE)
            tmp = f"{path}.tmp{os.getpid()}"
            try:  # temporary name, then os.replace: a crash mid-write never leaves a torn file for --resume to read
                with open(tmp, "w") as f:
                    json.dump(dict(self.cur.state(), shard_sizes=current, step=int(step)), f)
                os.replace(tmp, path)
            except OSError as e:  # logging only: never stops training
                print(f"[SIZE_CURRICULUM] warning: could not write the state file: {e}", flush=True)


def build_scheduler_with_curriculum(args, opts, legal_trim: int, shard_spec, restore_dir: Optional[str] = None):
    """ppo_ragged.build_scheduler under POLYVISION_SIZE_CURRICULUM: a ShardedRaggedScheduler (also for --shards 1:
    the size changes by rebuilding the shard process's engine Batch) with the curriculum's first split, and the
    SizeCurriculum on `sched.size_curriculum`. None when the curriculum is off (build_scheduler unchanged).
    restore_dir (the run folder, given on --resume only): restore the curriculum and the shards' sizes from its
    size_curriculum.json when it fits (CHANGELOG 226); otherwise the first split, as without it."""
    if resolve_mode() is None:
        return None
    if int(opts.get("pipeline", 1) or 1) > 1:
        raise SystemExit(f"{CURRICULUM_ENV_VAR} is not supported with --ragged-pipeline > 1 (its shard loop has no "
                         "resize)")
    from pol_env.Tribes.py.batched.scheduler import ShardedRaggedScheduler

    S = int(opts.get("shards", 1) or 1)
    slots = int(opts["slots"])
    if slots % S:
        raise SystemExit(f"{S} shards must divide {slots} slots")
    cur = SizeCurriculum.from_env(S, slots // S)
    first = cur.initial()
    if restore_dir:
        first = restore(cur, read_state_file(restore_dir), first)
    print(f"[SIZE_CURRICULUM] mode={cur.mode} sizes={cur.sizes} base weights={np.round(cur.base, 4).tolist()} "
          f"shards={S} first split={first}", flush=True)
    sched = ShardedRaggedScheduler(slots, S, shard_spec, legal_trim=legal_trim, max_legal=int(args.max_legal_actions),
                                   priv=bool(args.privileged_critic), board_sizes=first)
    sched.size_curriculum = cur
    return sched
