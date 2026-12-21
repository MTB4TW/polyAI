"""Schedulers (plan section 3.6): `LockstepScheduler` (M2) and `RaggedScheduler` (M3).

`LockstepScheduler` runs one legacy `env.step` per slot per call: every slot's learner action is applied, then the
slot machine's inner loop plays opponent decisions (one batched engine step per round, for every slot still on
the opponent's turn or in an auto EndTurn) until every slot is LEARNER_READY or DONE. Per slot this is exactly the
legacy env's step, so with gymnasium's SAME_STEP autoreset on top (`BatchedPolybotsVecEnv`, vector_env.py) the
outputs equal AsyncVectorEnv + CompactLegalInfoWrapper + SharedInfoRowWrapper on legacy envs (gate L3).

Two layers:
- `step_slots(actions, which)` / `reset_slots(which, seeds, options)`: the raw per-slot results of the legacy
  `step` / `reset`, all slots advanced together.
- `reset(seed)` / `step(actions)`: the gymnasium-style SAME_STEP loop over raw results (no env wrappers; the
  vector env adds those). `step` returns per-slot infos with `final_info` / `final_obs` for finished games.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import time

import numpy as np


class RowPolicy(Protocol):
    def __call__(self, obs, legal) -> Tuple[Any, Any, Any, Any]:
        """obs Tensor[L,22423], legal PaddedLegal -> (slot int16[L], gid int32[L], logprob f32[L], value f32[L])."""
        ...


class LockstepScheduler:
    def __init__(self, machine):
        self.machine = machine
        self.N = machine.G

    # -- raw layer ----------------------------------------------------------------------------------------------------
    def reset_slots(self, which: Sequence[int], seeds: Optional[Sequence[Optional[int]]] = None,
                    options: Optional[Sequence[Optional[dict]]] = None) -> Dict[int, Tuple[np.ndarray, dict]]:
        which = [int(i) for i in which]
        seeds = list(seeds) if seeds is not None else [None] * len(which)
        options = list(options) if options is not None else [None] * len(which)
        gens = {i: self.machine.slots[i].reset_gen(seed=s, options=o) for i, s, o in zip(which, seeds, options)}
        return self.machine.run(gens)

    def step_slots(self, actions, which: Optional[Sequence[int]] = None) -> Dict[int, tuple]:
        which = list(range(self.N)) if which is None else [int(i) for i in which]
        acts = np.asarray(actions).reshape(-1)
        gens = {i: self.machine.slots[i].step_gen(int(acts[i] if len(acts) == self.N else acts[k]))
                for k, i in enumerate(which)}
        return self.machine.run(gens)

    # -- SAME_STEP layer ---------------------------------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        seeds = [None if seed is None else int(seed) + i for i in range(self.N)]
        res = self.reset_slots(range(self.N), seeds, [options] * self.N)
        obs = np.stack([res[i][0] for i in range(self.N)])
        return obs, [res[i][1] for i in range(self.N)]

    def step(self, actions):
        res = self.step_slots(actions)
        done = [i for i in range(self.N) if res[i][2] or res[i][3]]
        rst = self.reset_slots(done) if done else {}
        obs, infos = [], []
        for i in range(self.N):
            o, r, te, tr, info = res[i]
            if i in rst:
                ro, rinfo = rst[i]
                info = {"final_info": info, "final_obs": o, **rinfo}
                o = ro
            obs.append(o)
            infos.append(info)
        rew = np.array([res[i][1] for i in range(self.N)], dtype=np.float64)
        term = np.array([res[i][2] for i in range(self.N)], dtype=np.bool_)
        trunc = np.array([res[i][3] for i in range(self.N)], dtype=np.bool_)
        return np.stack(obs), rew, term, trunc, infos


# --- the ragged scheduler (M3) ----------------------------------------------------------------------------------------

def slot_legal(info: dict):
    """(n, ids[:n] int64, feats[:n] float32 or None) of a raw slot info (the env writes valid slots first)."""
    valid = np.asarray(info["legal_action_valid_mask"], dtype=bool)
    n = int(valid.sum())
    ids = np.asarray(info["legal_global_ids_padded"])[:n].astype(np.int64)
    if not valid[:n].all():
        raise ValueError("legal rows must hold their valid slots first")
    f = info.get("legal_action_features_padded")
    return n, ids, (None if f is None else np.asarray(f, dtype=np.float32)[:n])


def round_legal_width(width, multiple, cap) -> int:
    m = max(1, int(multiple))
    return min(int(cap), ((max(1, int(width)) + m - 1) // m) * m)


class RaggedBatch:
    """One ragged rollout: the store (rows in append order, every row closed), per-slot bootstrap state and stats."""

    def __init__(self, store, boot_obs, boot_priv, boot_done, stats, final_infos):
        self.store = store
        self.boot_obs = boot_obs          # float32 [G, D]: each slot's observation after the drain
        self.boot_priv = boot_priv        # float32 [G, D] or None
        self.boot_done = boot_done        # bool [G]: that observation starts a new episode
        self.stats = stats
        self.final_infos = final_infos    # [(slot, info)] of the games that ended in this rollout


class _RaggedSlots:
    """The slot side of the ragged scheduler over one SlotMachine (in process, or inside a shard process).

    Per slot, a driver coroutine chains the slot env's own `reset_gen` and `step_gen` (the generators the lockstep
    machine runs) with SAME_STEP-style autoreset (seed None). Requests: "decide" (opponent decisions, batched by
    kind through the machine's deciders), "observe" (kernel wiring: answered for every waiting slot with ONE
    ObservePipeline call), "play" (one engine move; every slot's move goes into one `EngineBatch.step`) and
    "learner" (the slot waits for a learner action, served by the scheduler). A learner step closes when the slot's
    `step_gen` returns: (slot, reward, done_next) goes to `closed`, games that ended go to `final`.

    `observe_min` (fraction of the slots, default 0): observe requests are answered once at least that many slots
    wait for one, or when no slot has an engine move left (a wider pipeline batch for a tick of delay). Waiting
    changes nothing per slot (an observation reads only the slot's own game)."""

    def __init__(self, machine, observe_min: float = 0.0):
        self.machine = machine
        self.G = machine.G
        self.observe_min = int(np.ceil(float(observe_min) * self.G)) if observe_min and observe_min > 0 else 0
        self.observe_frac = float(observe_min) if observe_min and observe_min > 0 else 0.0
        self.gens: Dict[int, Any] = {}
        self.pending: Dict[int, tuple] = {}
        self.cur: List[Any] = [None] * self.G
        self.episode = np.zeros(self.G, dtype=np.int64)
        self.decision = np.zeros(self.G, dtype=np.int64)
        self.closed: List[tuple] = []
        self.final: List[tuple] = []
        self.stats = {"ticks": 0, "engine_steps": 0, "plays": 0, "drain_ticks": 0, "decide_calls": 0,
                      "observe_calls": 0, "observes": 0, "seconds_engine": 0.0, "seconds_observe": 0.0,
                      "seconds_decide": 0.0, "episodes": 0}

    def _driver(self, i: int, seed, options):
        env = self.machine.slots[i]
        o, info = yield from env.reset_gen(seed=seed, options=options)
        self.cur[i] = (o, info, False)  # ppo.py: next_done starts at zeros after envs.reset
        while True:
            action = yield ("learner",)
            res = yield from env.step_gen(int(action))
            o, r, te, tr, info = res
            self.closed.append((i, float(r), bool(te or tr)))
            if te or tr:
                self.episode[i] += 1
                self.decision[i] = 0
                self.stats["episodes"] += 1
                self.final.append((i, info))
                ro, rinfo = yield from env.reset_gen()
                self.cur[i] = (ro, rinfo, True)
            else:
                self.decision[i] += 1
                self.cur[i] = (o, info, False)

    def _advance(self, i: int, value) -> None:
        try:
            self.pending[i] = self.gens[i].send(value)
        except StopIteration:  # pragma: no cover - drivers never return
            raise RuntimeError(f"slot {i}: driver returned")

    def reset(self, seeds: Sequence[Optional[int]], options=None, episode_base=None) -> None:
        """Start every slot's first game (seeds[i]); the resets run inside the following ticks. `episode_base`
        (resume): each slot's first episode counter (the sampler key), so a resumed run does not reuse keys."""
        if episode_base is not None:
            self.episode[:] = np.asarray(episode_base, dtype=np.int64).reshape(self.G)
        self.decision[:] = 0
        self.closed, self.final = [], []
        self.gens = {i: self._driver(i, seeds[i], options) for i in range(self.G)}
        self.pending = {}
        for i in range(self.G):
            self._advance(i, None)

    def _items(self, subset):
        """The pending requests, all of them (subset None) or only those of the slots where subset (bool [G]) holds."""
        if subset is None:
            return self.pending.items()
        return [(i, r) for i, r in self.pending.items() if subset[i]]

    def resolve(self, subset=None) -> None:
        """Answer decide and observe requests until every slot waits at a learner decision or an engine move
        (observe requests may stay pending under observe_min while engine moves are left).

        subset (bool [G], --ragged-pipeline only): resolve only those slots; the others keep their pending requests.
        observe_min then counts against the subset's size. None (the default) is the unchanged whole-shard path."""
        machine = self.machine
        observe_min = self.observe_min
        if subset is not None and self.observe_frac > 0:
            observe_min = int(np.ceil(self.observe_frac * int(np.count_nonzero(subset))))
        while True:
            decide = [i for i, r in self._items(subset) if r[0] == "decide"]
            if decide:
                by_kind: Dict[str, List[int]] = {}
                for i in decide:
                    by_kind.setdefault(self.pending[i][1], []).append(i)
                td = time.perf_counter()
                for kind, idx in by_kind.items():
                    self.stats["decide_calls"] += 1
                    rows = machine._decide(kind, [(i, self.pending[i][2]) for i in idx])
                    for i, row in zip(idx, rows):
                        self._advance(i, int(row))
                self.stats["seconds_decide"] += time.perf_counter() - td
                continue
            waiting = [i for i, r in self._items(subset) if r[0] == "observe"]
            if waiting and (len(waiting) >= observe_min or not self.plays(subset)):
                if machine.observer is None:
                    raise RuntimeError("ragged scheduler: an observe request without an observer (kernel wiring)")
                waiting.sort()
                to = time.perf_counter()
                answers = machine.observer([(i, self.pending[i][1]) for i in waiting])
                dt = time.perf_counter() - to
                self.stats["seconds_observe"] += dt
                self.stats["observe_calls"] += 1
                self.stats["observes"] += len(waiting)
                machine.stats["seconds_observe"] += dt
                machine.stats["observe_calls"] += 1
                machine.stats["observes"] += len(waiting)
                self.stats["kernels"] = machine.stats["kernels"] = machine.observer.report()
                for i, ans in zip(waiting, answers):
                    self._advance(i, ans)
                continue
            for i, r in self._items(subset):
                if r[0] not in ("learner", "play", "observe"):
                    raise RuntimeError(f"slot {i}: unknown request {r[0]!r}")
            return

    def ready(self) -> List[int]:
        return sorted(i for i, r in self.pending.items() if r[0] == "learner")

    def plays(self, subset=None) -> List[int]:
        return [i for i, r in self._items(subset) if r[0] == "play"]

    def act(self, slots: Sequence[int], actions) -> None:
        for i, a in zip(slots, np.asarray(actions).reshape(-1)):
            if self.pending.get(int(i), ("",))[0] != "learner":
                raise RuntimeError(f"slot {i}: an action without a pending learner decision")
            self._advance(int(i), int(a))

    def step(self, draining: bool = False, subset=None) -> int:
        """One EngineBatch.step over every slot with an engine move pending (subset: only those slots; the others
        are SKIPped); returns the number of moves."""
        from pol_env.Tribes.py.batched import engine_batch as EB

        plays = self.plays(subset)
        if not plays:
            return 0
        rows = np.full(self.G, EB.SKIP, dtype=np.int64)
        for i in plays:
            rows[i] = int(self.pending[i][1])
        te = time.perf_counter()
        applied = self.machine.eb.step(rows)
        self.stats["seconds_engine"] += time.perf_counter() - te
        self.stats["engine_steps"] += 1
        self.stats["plays"] += len(plays)
        self.stats["ticks"] += 1
        if draining:
            self.stats["drain_ticks"] += 1
        for i in plays:
            self._advance(i, int(applied[i]))
        return len(plays)

    def take_events(self):
        closed, final = self.closed, self.final
        self.closed, self.final = [], []
        return closed, final

    def state(self) -> dict:
        return {"episode": self.episode.copy(), "decision": self.decision.copy()}


class _RaggedRows:
    """The learner side shared by RaggedScheduler and ShardedRaggedScheduler: the RolloutStore, one forward per
    group of ready slots, open rows per slot, and closing them."""

    def _init_rows(self, G: int, obs_dim: int, legal_trim: int, max_legal: int, priv: bool, feat_dim, store):
        from py_rl.cleanrl.cleanrl.rollout_store import RolloutStore

        self.G = int(G)
        self.obs_dim = int(obs_dim)
        self.legal_trim, self.max_legal = int(legal_trim), int(max_legal)
        self.priv = bool(priv)
        self.feat_dim = feat_dim
        self.store = store
        self._store_cls = RolloutStore
        self.open_row = np.full(self.G, -1, dtype=np.int64)
        self.group = 0
        self.rstats = {"learner_plays": 0, "forwards": 0, "seconds_policy": 0.0, "seconds_total": 0.0}

    def _new_store(self):
        if self.store is None:
            self.store = self._store_cls(self.obs_dim, self.feat_dim, priv=self.priv, capacity=1024)
        self.store.clear()
        return self.store

    def _close_rows(self, closed) -> None:
        """closed: [(global slot, reward, done_next)] in close order."""
        for i, r, d in closed:
            row = int(self.open_row[i])
            if row < 0:
                raise RuntimeError(f"slot {i}: a step closed without an open learner row")
            self.store.set_reward([row], [r], [d])
            self.open_row[i] = -1

    def _act_rows(self, policy, slots, obs, priv, legal, done, turn_count, episode, decision) -> np.ndarray:
        """One forward group: slots int64 [L] (global), obs float32 [L, D], priv [L, D] or None, legal [(n, ids,
        feats)], done / turn_count / episode / decision [L]. Appends the L open rows; returns the actions."""
        from py_rl.cleanrl.cleanrl.rollout_store import LearnerRows, pad_csr

        if self.feat_dim is None and legal and legal[0][2] is not None:
            self.feat_dim = int(legal[0][2].shape[1])
            self.store = None
            self._new_store()
        cnt = np.array([l[0] for l in legal], dtype=np.int64)
        width = round_legal_width(int(cnt.max()), self.legal_trim, self.max_legal) if self.legal_trim else self.max_legal
        offsets = np.zeros(len(slots) + 1, dtype=np.int64)
        np.cumsum(cnt, out=offsets[1:])
        gid = np.concatenate([l[1] for l in legal]).astype(np.int32)
        feats = None if self.feat_dim is None else np.concatenate([l[2] for l in legal])
        ids_w, valid_w, feats_w = pad_csr(offsets[:-1], cnt, gid, feats, width)
        idx = np.asarray(slots, dtype=np.int64)
        keys = (idx, np.asarray(episode, dtype=np.int64).copy(), np.asarray(decision, dtype=np.int64).copy())
        t0 = time.perf_counter()
        sel, act, logp, value = policy(obs, (ids_w, valid_w, feats_w), keys)
        self.rstats["seconds_policy"] += time.perf_counter() - t0
        self.rstats["forwards"] += 1
        self.rstats["learner_plays"] += len(idx)
        act = np.asarray(act, dtype=np.int64).reshape(-1)
        L = len(idx)
        rows = LearnerRows(obs=obs, legal_offsets=offsets, legal_gid=gid, legal_feats=feats,
                           selected_slot=np.asarray(sel).reshape(-1), action=act, logprob=np.asarray(logp).reshape(-1),
                           value=np.asarray(value).reshape(-1), done=np.asarray(done, dtype=bool),
                           turn_count=np.asarray(turn_count), slot=idx, episode=keys[1], decision=keys[2],
                           forward_group_id=np.full(L, self.group, dtype=np.int32),
                           group_width=np.full(L, width, dtype=np.int16), priv_obs=priv)
        self.group += 1
        self.open_row[idx] = self.store.append(rows)
        return act


class RaggedScheduler(_RaggedRows):
    """Ragged scheduling over one slot machine (plan M3).

    Every tick, each slot plays exactly one engine decision, whoever is to move: slots whose learner is to move get
    their action from ONE policy forward over all such slots (a forward group), the others answer their opponent's
    decision (batched "decide" requests, as in the lockstep machine), and then one `EngineBatch.step` plays every
    slot's move. No slot waits for the others' opponent turns (the lockstep inner-loop barrier). With kernel wiring
    (`--kernels ...=vec`, batched/wiring.py) the observations every slot needs are computed by one ObservePipeline
    call per tick over all of them (see _RaggedSlots).

    A learner row opens when the learner acts (its observation, legal rows, sampled action, logprob and value go
    into the RolloutStore) and closes when that slot is next asked for a learner decision or its game ends: the row
    then gets the legacy `step`'s reward (the slot runs PolybotsCombatEnv.step itself, so the reward, including its
    close-time terms such as capital_hold (E3), is computed exactly where the legacy env computes it) and done_next.

    Drain: once the store holds `budget_rows` closed rows, no new learner decision is served; slots with an open row
    keep playing opponent decisions until their learner is to move again (or their game ends and the next one is
    reset). Then every slot waits at a learner decision, every row is closed, and each slot's current observation is
    its bootstrap (`boot_obs`, `boot_done`). No action therefore spans two parameter versions, and nothing is carried
    across the cut.

    Per slot, the sequence of resets, observations, actions and rewards is exactly the legacy env's (the same
    coroutines as LockstepScheduler, autoreset with seed None like gymnasium's SAME_STEP); only the interleaving
    across slots changes. With a sampler keyed by (slot, episode, decision) (batched_sampler.GumbelSampler on a
    CounterRng) and batch-invariant logits, lockstep and ragged give identical per-slot rows (gate T3).

    policy(obs float32 [L, D], (ids int64 [L, W], valid bool [L, W], feats float32 [L, W, F] or None), keys) ->
    (selected_slot, gid, logprob, value) numpy [L]; keys = (slot, episode, decision) int arrays (an extension of the
    frozen RowPolicy: the counter sampler needs them). W = round_legal_width(max n in the group, legal_trim, 512)
    (ppo.py's --trim-legal-padding rule; legal_trim=0 keeps max_legal)."""

    def __init__(self, machine, legal_trim: int = 32, max_legal: int = 512, priv: Optional[bool] = None,
                 feat_dim: Optional[int] = None, store=None, observe_min: float = 0.0):
        self.machine = machine
        first = machine.slots[0]
        priv = bool(getattr(first, "privileged_obs", False)) if priv is None else bool(priv)
        self._init_rows(machine.G, int(np.prod(first.observation_space.shape)), legal_trim, max_legal, priv,
                        feat_dim, store)
        self.core = _RaggedSlots(machine, observe_min=observe_min)
        self.observation_space, self.action_space = first.observation_space, first.action_space
        self._final: List[tuple] = []
        self._episode_base = None
        self._state_cache = None

    # read-only views kept from the M3 API
    @property
    def cur(self):
        return self.core.cur

    @property
    def episode(self):
        return self.core.episode

    @property
    def decision(self):
        return self.core.decision

    @property
    def stats(self) -> dict:
        return {**self.core.stats, **self.rstats}

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> None:
        """Start every slot's first game (seeds seed + i, as gymnasium's vector reset(seed)); the resets run inside
        the first collect's ticks (batched like any other engine decision)."""
        seeds = [None if seed is None else int(seed) + i for i in range(self.G)]
        self.core.reset(seeds, options, episode_base=self._episode_base)
        self._episode_base = None
        self.open_row[:] = -1
        self._state_cache = self.core.state()

    def load_state(self, state: dict) -> None:
        """Resume (call before reset()): games in progress when the run stopped are not continued, so each slot's
        next game takes the episode counter after the saved one (no sampler key is reused)."""
        self._episode_base = np.asarray(state["episode"], dtype=np.int64).reshape(self.G) + 1

    def set_shaping_scale(self, scale: float) -> int:
        """Call between collects (CHANGELOG 159): every slot's reward uses `scale` from its next step."""
        return set_slots_shaping_scale(self.machine, scale)

    def _act(self, ready: List[int], policy) -> None:
        cur = self.core.cur
        legal = [slot_legal(cur[i][1]) for i in ready]
        obs = np.stack([cur[i][0] for i in ready]).astype(np.float32, copy=False)
        priv = None
        if self.priv:
            from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_INFO_KEY
            priv = np.stack([np.asarray(cur[i][1][PRIVILEGED_OBS_INFO_KEY], dtype=np.float32) for i in ready])
        idx = np.asarray(ready, dtype=np.int64)
        act = self._act_rows(policy, idx, obs, priv, legal, [cur[i][2] for i in ready],
                             [int(cur[i][1].get("turn_count", 0)) for i in ready], self.core.episode[idx],
                             self.core.decision[idx])
        self.core.act(ready, act)

    def _flush(self) -> None:
        closed, final = self.core.take_events()
        self._close_rows(closed)
        self._final += final

    def settle(self) -> List[dict]:
        """After reset(): play the opening opponent moves (learner in seat 2) until every slot waits at its first
        learner decision; returns the slots' reset infos (for the trainer's interface checks). Optional: collect
        does the same inside its first ticks."""
        if self.store is None:
            self._new_store()
        self._loop(None, 0, draining=True)
        return [self.core.cur[i][1] for i in range(self.G)]

    def collect(self, policy, budget_rows: int) -> RaggedBatch:
        """Run ticks until `budget_rows` rows are closed, then drain (see the class docstring)."""
        if not self.core.gens:
            raise RuntimeError("RaggedScheduler.collect before reset()")
        t_start = time.perf_counter()
        self._new_store()
        self.group = 0
        self._final = []
        self._loop(policy, int(budget_rows), draining=False)
        if (self.open_row >= 0).any():  # pragma: no cover - guaranteed by the drain
            raise RuntimeError("ragged scheduler: rows still open after the drain")
        cur = self.core.cur
        boot_obs = np.stack([cur[i][0] for i in range(self.G)]).astype(np.float32, copy=False)
        boot_priv = None
        if self.priv:
            from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_INFO_KEY
            boot_priv = np.stack([np.asarray(cur[i][1][PRIVILEGED_OBS_INFO_KEY], dtype=np.float32)
                                  for i in range(self.G)])
        boot_done = np.array([cur[i][2] for i in range(self.G)], dtype=bool)
        self._state_cache = self.core.state()
        self.rstats["seconds_total"] += time.perf_counter() - t_start
        return RaggedBatch(self.store, boot_obs, boot_priv, boot_done, dict(self.stats), list(self._final))

    def _loop(self, policy, budget_rows: int, draining: bool) -> None:
        core = self.core
        while True:
            core.resolve()
            self._flush()
            if not draining and self.store.closed_count >= int(budget_rows):
                draining = True
            if not draining:
                ready = core.ready()
                if ready:
                    self._act(ready, policy)
                    continue
            if not core.plays():
                if draining:
                    break
                raise RuntimeError("ragged scheduler: no slot can move")
            core.step(draining=draining)

    def state(self) -> dict:
        """The per-slot counters a resume needs with CounterRng (the games themselves are not resumable), as of the
        end of the last reset() or collect(): safe to call from a signal handler mid-collect (see
        ShardedRaggedScheduler.state)."""
        cache = getattr(self, "_state_cache", None)
        if cache is None:
            return self.core.state()
        return {k: v.copy() for k, v in cache.items()}

    def close(self) -> None:
        pass


# --- multi-shard ragged scheduling ----------------------------------------------------------------------------------

def build_ragged_machine(G: int, offset: int = 0, spec: Optional[dict] = None, encoder=None):
    """A slot-machine shard of G slots for the ragged scheduler (in process, or in a shard process). spec: the
    ppo_batched options (champion_batch, snapshot_batch, snapshot_pool, engine_workers), `privileged` (bool),
    `kernels` (default: POLYVISION_BATCHED_KERNELS) and `league_seed` (seed slot offset + k's CombatLeague with
    LegacyRng(league_seed).league_rng(offset + k); default: unseeded, as the legacy env). `encoder`: a base encoder
    to reuse (a shard resized by the size curriculum keeps its one JVM wrapper); None starts one. Returns (machine,
    encoder)."""
    from pol_env.Tribes.py.batched import slot_machine as SM
    from pol_env.Tribes.py.batched.vector_env import isolated_global_rngs

    spec = dict(spec or {})
    modes = {"champion": spec.get("champion_batch", "exact"), "snapshot": spec.get("snapshot_batch", "batch1")}
    deciders = None
    if modes["champion"] != "exact" or modes["snapshot"] != "batch1":
        from pol_env.Tribes.py.batched.opponents import deciders as make_deciders
        deciders = make_deciders(modes)
    leagues = None
    if SM.league_enabled():
        if spec.get("league_seed") is not None:
            from pol_env.Tribes.py.batched.rng import LegacyRng
            lr = LegacyRng(int(spec["league_seed"]), 1)
            leagues = [("auto", lr.league_rng(int(offset) + k)) for k in range(int(G))]
        else:
            leagues = "auto"
    with isolated_global_rngs():
        machine, encoder = SM.build_shard(int(G), workers=int(spec.get("engine_workers", 1)), leagues=leagues,
                                          privileged_obs=spec.get("privileged"), modes=modes, deciders=deciders,
                                          snapshot_pool=bool(spec.get("snapshot_pool")),
                                          kernels=spec.get("kernels"), board_size=spec.get("board_size"),
                                          encoder=encoder)
    set_pfsp_state_keys(machine, offset)
    return machine, encoder


def set_pfsp_state_keys(machine, offset: int = 0) -> int:
    """POLYVISION_COMBAT_LEAGUE_PFSP_STATE (CHANGELOG 225): name each league table's file after this shard's slot
    offset, pfsp_shard<offset>.json (one per shard when the slot leagues share a table; pfsp_shard<offset + k>.json
    for slot k's own table otherwise). A shard rebuilt by the size curriculum keeps its offset, so its name. Returns
    the number of files named (0 without the variable)."""
    named = 0
    for k, env in enumerate(getattr(machine, "slots", ()) or ()):
        st = getattr(getattr(env, "league", None), "pfsp_state", None)
        if st is not None and st.key is None:
            st.key = f"shard{int(offset) + k}"
            named += 1
    return named


def shard_board_sizes(shards: int, environ=None):
    """POLYVISION_ANY_SIZE=1 (CHANGELOG 184): each shard's board size (any_size.assign_shard_sizes over the
    POLYVISION_POLYBOTS_SIZES mix); None per shard when any-size is off (the configured size, unchanged)."""
    from pol_env.Tribes.py.environment_contract import resolve_any_size

    if not resolve_any_size(environ):
        return [None] * int(shards)
    from pol_env.Tribes.py import any_size as AS
    return AS.assign_shard_sizes(AS.size_mix(environ), int(shards))


def _small_info(info: dict) -> dict:
    """The scalar entries of a final info (outcome, opponent, counters) for the main process."""
    out = {}
    for k, v in info.items():
        if isinstance(v, (str, bool, int, float, np.integer, np.floating)) or v is None:
            out[k] = v
    return out


def set_slots_shaping_scale(machine, scale: float) -> int:
    """Every slot env of `machine` uses `scale` as its reward's shaping scale from its next reward (ppo_batched
    --shaping-scale-schedule, CHANGELOG 159; PolybotsCombatEnv.set_shaping_scale). Returns the number of slots."""
    for env in machine.slots:
        env.set_shaping_scale(float(scale))
    return len(machine.slots)


def _ragged_shard_main(pipe, shard: int, G: int, offset: int, obs_name: str, priv_name: Optional[str],
                       n_total: int, obs_dim: int, spec: dict):
    """Shard process of ShardedRaggedScheduler: G slots (global offset + k), one engine Batch, its own drivers.
    Observations (and privileged observations) of slots that become ready are written to shared memory; their legal
    rows, keys and flags, the closed steps and the finished games go through the pipe."""
    import signal
    import traceback
    from multiprocessing import shared_memory

    # The trainer process owns stop/terminate signals (SLURM signals the whole process group): a shard keeps serving
    # until the trainer has saved and sends "close", and exits on EOF if the trainer is gone.
    for _sig in (signal.SIGTERM, getattr(signal, "SIGUSR1", None)):
        if _sig is not None:
            try:
                signal.signal(_sig, signal.SIG_IGN)
            except (ValueError, OSError):  # pragma: no cover
                pass
    try:
        machine, _encoder = build_ragged_machine(G, offset, spec)
        core = _RaggedSlots(machine, observe_min=float(spec.get("observe_min", 0.0)))
        shm_o = shared_memory.SharedMemory(name=obs_name)
        mine = np.ndarray((n_total, obs_dim), dtype=np.float32, buffer=shm_o.buf)[offset:offset + G]
        shm_p, mine_p = None, None
        if priv_name:
            from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_INFO_KEY
            shm_p = shared_memory.SharedMemory(name=priv_name)
            mine_p = np.ndarray((n_total, obs_dim), dtype=np.float32, buffer=shm_p.buf)[offset:offset + G]
        first = machine.slots[0]
        if int(np.prod(first.observation_space.shape)) != int(obs_dim):
            raise RuntimeError(f"observation shape {first.observation_space.shape} != ({obs_dim},)")
        pipe.send(("ready", (first.observation_space, first.action_space)))
        if int(spec.get("pipeline", 1) or 1) > 1:  # --ragged-pipeline K (PipelinedShardedRaggedScheduler)
            _pipelined_shard_loop(pipe, core, machine, mine, mine_p, shm_o, shm_p, offset, G,
                                  int(spec["pipeline"]))
            return
        announced = np.zeros(G, dtype=bool)
        n_resizes = 0

        def payload():
            out = []
            for i in core.ready():
                if announced[i]:
                    continue
                announced[i] = True
                o, info, done = core.cur[i]
                mine[i] = o
                if mine_p is not None:
                    mine_p[i] = np.asarray(info[PRIVILEGED_OBS_INFO_KEY], dtype=np.float32)
                n, ids, feats = slot_legal(info)
                out.append((i, n, ids, feats, bool(done), int(info.get("turn_count", 0)), int(core.episode[i]),
                            int(core.decision[i])))
            return out

        def run(drain: bool):
            while True:
                core.resolve()
                if drain:
                    if not core.plays():
                        return
                else:
                    if any(not announced[i] for i in core.ready()) or not core.plays():
                        return
                core.step(draining=drain)

        def events():
            closed, final = core.take_events()
            return ([(offset + i, r, d) for i, r, d in closed], [(offset + i, _small_info(inf)) for i, inf in final])

        while True:
            cmd, data = pipe.recv()
            if cmd == "reset":
                seeds, options, base = data
                core.reset(seeds, options, episode_base=base)
                announced[:] = False
                run(True)
                closed, final = events()
                pipe.send(("ok", (closed, final, payload(), core.cur[0][1])))
            elif cmd == "tick":
                slots, actions, drain = data
                core.act(slots, actions)
                announced[np.asarray(slots, dtype=np.int64)] = False
                run(bool(drain))
                closed, final = events()
                pipe.send(("ok", (closed, final, payload(), None)))
            elif cmd == "state":
                pipe.send(("ok", core.state()))
            elif cmd == "shaping_scale":  # CHANGELOG 159: only sent between collects (no reply in flight)
                pipe.send(("ok", set_slots_shaping_scale(machine, data)))
            elif cmd == "resize":  # POLYVISION_SIZE_CURRICULUM (sizecurr): only sent between collects; a reset follows
                n_resizes += 1
                st = core.state()
                machine, core, spec = _resize_shard(machine, _encoder, G, offset, spec, int(data), n_resizes,
                                                    old_core=core)
                if int(np.prod(machine.slots[0].observation_space.shape)) != int(obs_dim):
                    raise RuntimeError(f"resized shard: observation shape {machine.slots[0].observation_space.shape} "
                                       f"!= ({obs_dim},)")
                announced[:] = False
                pipe.send(("ok", st))
            elif cmd == "stats":
                from pol_env.Tribes.py.batched.shards import _opponent_path_stats   # read-only counters
                pipe.send(("ok", {**dict(core.stats), "machine": dict(machine.stats),
                                  "opponent_paths": _opponent_path_stats()}))
            elif cmd == "close":
                del mine, mine_p
                shm_o.close()
                if shm_p is not None:
                    shm_p.close()
                pipe.send(("ok", None))
                break
    except BaseException:
        try:
            pipe.send(("error", traceback.format_exc()))
        except Exception:
            pass


def _resize_shard(machine, encoder, G: int, offset: int, spec: dict, size: int, n_resizes: int, old_core=None):
    """POLYVISION_SIZE_CURRICULUM (pol_env/Tribes/py/size_curriculum.py): a new engine Batch and slot envs of board
    side `size` for this shard, on the same base encoder (no JVM start). The old games are dropped (the trainer resets
    the slots next, with episode counters after the old ones). The slot leagues' PFSP win-rate table is carried over
    when they share one (CombatLeague.share_stats); the league RNG streams move on (league_seed + n * 1000003).
    The tick counters (core and machine stats) continue from the old ones, so the trainer's per-rollout deltas stay
    right. Returns (machine, core, spec)."""
    import gc

    old = [getattr(env, "league", None) for env in machine.slots]
    # --shaping-scale-schedule (CHANGELOG 159): the new slot envs start at 1.0, and the trainer only re-sends the
    # scale when it changes, so carry the old slots' scale over (CHANGELOG 227; 1.0 without a schedule: unchanged)
    old_scale = next((float(env.reward.shaping_scale) for env in machine.slots
                      if getattr(getattr(env, "reward", None), "shaping_scale", None) is not None), 1.0)
    old_mstats = dict(getattr(machine, "stats", {}) or {})
    old_cstats = dict(old_core.stats) if old_core is not None else None
    spec = dict(spec, board_size=int(size))
    if spec.get("league_seed") is not None:
        spec["league_seed"] = int(spec["league_seed"]) + 1_000_003 * int(n_resizes)
    observe_min = float(spec.get("observe_min", 0.0))
    machine = None
    gc.collect()  # the old engine Batch (the caller still holds its core until this returns)
    machine, _enc = build_ragged_machine(G, offset, spec, encoder=encoder)
    if old_scale != 1.0:
        set_slots_shaping_scale(machine, old_scale)
    keep = next((lg for lg in old if lg is not None), None)
    if keep is not None:
        for env in machine.slots:
            lg = getattr(env, "league", None)
            if lg is None:
                continue
            try:
                lg.share_stats(keep)
            except ValueError:  # leagues that keep one table per slot (no mix, no role): nothing to carry
                break
    del old, keep
    core = _RaggedSlots(machine, observe_min=observe_min)
    for dst, src in ((getattr(machine, "stats", None), old_mstats), (core.stats, old_cstats)):
        if dst is None or not src:
            continue
        for k, v in src.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(dst.get(k, 0), (int, float)):
                dst[k] = dst.get(k, 0) + v
    return machine, core, spec


def _pipelined_shard_loop(pipe, core, machine, mine, mine_p, shm_o, shm_p, offset: int, G: int, lanes: int) -> None:
    """The shard side of PipelinedShardedRaggedScheduler (--ragged-pipeline K): the shard's G slots form K lanes of
    G / K contiguous slots, each lane served like one shard of ShardedRaggedScheduler (it reports as soon as one of
    its slots waits at a learner decision, then waits for its actions; a drain plays it until no engine move is
    left). While one lane waits for the trainer's forward, the shard keeps stepping the others. The lanes that are
    running at the same moment share one observation pipeline call and one EngineBatch.step per tick, so the batch
    width is only lost while a lane waits.

    Per slot nothing changes: a lane's tick resolves and steps exactly its slots, whichever other lanes run beside
    it, and each slot's sequence depends only on its own game and its sampler keys. Replies carry the lane id:
    ("ok", (lane, closed, final, payload, reset_info)). Commands: ("tick", (lane, slots, actions, drain)), "reset"
    (every lane settles; one reply per lane, slot 0's reset info in lane 0's), "state", "stats", "close" (sent
    only while every lane waits)."""
    PRIV = None
    if mine_p is not None:
        from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_INFO_KEY as PRIV
    Gl = G // lanes
    lane_of = np.arange(G) // Gl
    masks = [lane_of == l for l in range(lanes)]
    announced = np.zeros(G, dtype=bool)
    running: Dict[int, bool] = {}  # lane -> draining

    def payload(lane: int, ready: List[int]):
        out = []
        for i in ready:
            if lane_of[i] != lane or announced[i]:
                continue
            announced[i] = True
            o, info, done = core.cur[i]
            mine[i] = o
            if mine_p is not None:
                mine_p[i] = np.asarray(info[PRIV], dtype=np.float32)
            n, ids, feats = slot_legal(info)
            out.append((i, n, ids, feats, bool(done), int(info.get("turn_count", 0)), int(core.episode[i]),
                        int(core.decision[i])))
        return out

    def reply(lane: int, ready: List[int], info=None) -> None:
        closed = [(offset + i, r, d) for i, r, d in core.closed if lane_of[i] == lane]
        final = [(offset + i, _small_info(inf)) for i, inf in core.final if lane_of[i] == lane]
        core.closed = [e for e in core.closed if lane_of[e[0]] != lane]
        core.final = [e for e in core.final if lane_of[e[0]] != lane]
        pipe.send(("ok", (lane, closed, final, payload(lane, ready), info)))

    while True:
        block = not running
        while block or pipe.poll():
            cmd, data = pipe.recv()
            block = False
            if cmd == "tick":
                lane, slots, actions, drain = data
                core.act(slots, actions)
                announced[np.asarray(slots, dtype=np.int64)] = False
                running[int(lane)] = bool(drain)
            elif cmd == "reset":
                seeds, options, base = data
                core.reset(seeds, options, episode_base=base)
                announced[:] = False
                while True:  # every slot settles at its first learner decision (the unpipelined run(True))
                    core.resolve()
                    if not core.plays():
                        break
                    core.step(draining=True)
                ready = core.ready()
                for lane in range(lanes):
                    reply(lane, ready, core.cur[0][1] if lane == 0 else None)
            elif cmd == "state":
                pipe.send(("ok", core.state()))
            elif cmd == "shaping_scale":  # CHANGELOG 159: only sent between collects (no reply in flight)
                pipe.send(("ok", set_slots_shaping_scale(machine, data)))
            elif cmd == "stats":
                from pol_env.Tribes.py.batched.shards import _opponent_path_stats   # read-only counters
                pipe.send(("ok", {**dict(core.stats), "machine": dict(machine.stats),
                                  "opponent_paths": _opponent_path_stats()}))
            elif cmd == "close":
                del mine, mine_p
                shm_o.close()
                if shm_p is not None:
                    shm_p.close()
                pipe.send(("ok", None))
                return
            else:  # pragma: no cover
                raise RuntimeError(f"pipelined shard: unknown command {cmd!r}")
        if not running:
            continue
        subset = np.logical_or.reduce([masks[l] for l in running]) if len(running) > 1 else masks[next(iter(running))]
        core.resolve(subset)
        ready = core.ready()
        # A lane is busy while any of its slots waits at an engine move or at an observe request that observe_min
        # holds back (resolve() holds observes only while another running slot still has a move, so the held ones
        # are answered by a later tick). A busy lane must not reply as drained: its held slots are inside step_gen
        # with their learner rows still open, and a drained lane is never ticked again.
        busy_slots = [i for i, r in core._items(subset) if r[0] in ("play", "observe")]
        busy = np.zeros(lanes, dtype=bool)
        if busy_slots:
            busy[np.unique(lane_of[busy_slots])] = True
        fresh = np.zeros(lanes, dtype=bool)
        new = [i for i in ready if not announced[i]]
        if new:
            fresh[np.unique(lane_of[new])] = True
        for lane in sorted(running):
            drain = running[lane]
            if (not busy[lane]) if drain else (fresh[lane] or not busy[lane]):
                reply(lane, ready)
                del running[lane]
        if running:
            subset = (np.logical_or.reduce([masks[l] for l in running]) if len(running) > 1
                      else masks[next(iter(running))])
            draining = any(running.values())
            moved = core.step(draining=draining, subset=subset)
            # the overlap itself: an engine step while at least one other lane waited for the trainer's forward.
            # Only ticks with no lane draining count (once a lane has drained it waits for nothing, so a tick after
            # it would count even if nothing ever overlapped a forward).
            if moved and not draining and len(running) < lanes:
                core.stats["pipeline_partial_ticks"] = core.stats.get("pipeline_partial_ticks", 0) + 1


# Gates only: ShardedRaggedScheduler waits for every shard in flight (reproducible runs; see its docstring).
SHARD_BARRIER_ENV = "POLYVISION_RAGGED_SHARD_BARRIER"


class ShardedRaggedScheduler(_RaggedRows):
    """The ragged scheduler over S shard processes of G / S slots each (global slot = s * G / S + k).

    Each shard runs its slots' drivers as RaggedScheduler does (decides, one observation pipeline call per tick,
    one engine step per tick) and reports back as soon as any of its slots waits at a learner decision. The main
    process runs the policy over the ready slots of every shard that has reported (one forward group) and sends
    each shard its actions; shards that are still working are not waited for, so there is no barrier across shards
    either. The drain is the same as in one process: once `budget_rows` rows are closed, every shard plays on
    without new learner actions until all its slots wait at a learner decision.

    Per slot the rows are what the in-process scheduler (and lockstep) gives: the slot's sequence depends only on its
    own game and its (slot, episode, decision) sampler keys (gate T3 with --shards > 1). Seeds: slot i gets seed + i,
    as gymnasium's vector reset. Observations travel through shared memory float32 [G, D] (and privileged ones
    through a second block).

    Which shards a forward group holds, and so when the drain starts, depends on the order the replies arrive: a
    sharded run is not reproducible run to run (its rows per slot are, up to the drain point). With
    POLYVISION_RAGGED_SHARD_BARRIER=1 (gates only: tools/tests/test_ragged_async.py) each collect step waits for
    every shard in flight and serves them in shard order, so a run is reproducible; off by default (unchanged)."""

    def __init__(self, num_slots: int, shards: int, spec: Optional[dict] = None, legal_trim: int = 32,
                 max_legal: int = 512, priv: bool = False, feat_dim: Optional[int] = None, store=None,
                 context: str = "spawn", board_sizes: Optional[List[int]] = None):
        import multiprocessing as mp
        from multiprocessing import shared_memory

        from pol_env.Tribes.py.batched import spec as SP

        if shards < 1 or num_slots % shards:
            raise ValueError(f"{shards} shards must divide {num_slots} slots")
        self.S = int(shards)
        self.Gs = int(num_slots) // self.S
        self._init_rows(num_slots, SP.obs_dim_from_env(), legal_trim, max_legal, priv, feat_dim, store)
        spec = dict(spec or {}, privileged=bool(priv))
        self._shm_o = shared_memory.SharedMemory(create=True, size=self.G * self.obs_dim * 4)
        self._obs = np.ndarray((self.G, self.obs_dim), dtype=np.float32, buffer=self._shm_o.buf)
        self._shm_p, self._priv = None, None
        if self.priv:
            self._shm_p = shared_memory.SharedMemory(create=True, size=self.G * self.obs_dim * 4)
            self._priv = np.ndarray((self.G, self.obs_dim), dtype=np.float32, buffer=self._shm_p.buf)
        ctx = mp.get_context(context)
        self._pipes, self._procs = [], []
        self.closed = False
        if board_sizes is None:
            self.board_sizes = shard_board_sizes(self.S)  # None per shard unless POLYVISION_ANY_SIZE=1 (CHANGELOG 184)
        else:  # POLYVISION_SIZE_CURRICULUM (size_curriculum.py): its first per-shard split (may skip sizes)
            from pol_env.Tribes.py.environment_contract import resolve_any_size
            if not resolve_any_size() or len(board_sizes) != self.S:
                raise ValueError(f"board_sizes {board_sizes} need POLYVISION_ANY_SIZE=1 and one size per shard "
                                 f"({self.S})")
            self.board_sizes = [int(x) for x in board_sizes]
        for s in range(self.S):
            a, b = ctx.Pipe()
            spec_s = spec if self.board_sizes[s] is None else dict(spec, board_size=int(self.board_sizes[s]))
            p = ctx.Process(target=_ragged_shard_main,
                            args=(b, s, self.Gs, s * self.Gs, self._shm_o.name,
                                  self._shm_p.name if self._shm_p is not None else None, self.G, self.obs_dim, spec_s),
                            daemon=True)
            p.start()
            b.close()
            self._pipes.append(a)
            self._procs.append(p)
        # Shards ignore SIGTERM (the trainer owns it), so multiprocessing's exit handler (terminate + join of daemon
        # children) would wait on them forever if the trainer exits without close(): kill them at exit instead
        # (registered after multiprocessing's handler, so it runs first).
        import atexit
        import weakref
        _ref = weakref.ref(self)
        atexit.register(lambda: _ref() is not None and _ref().close(terminate=True))
        spaces = [self._recv(s) for s in range(self.S)]
        self.observation_space, self.action_space = spaces[0]
        self.waiting: List[list] = [[] for _ in range(self.S)]  # per shard: ready-slot payloads not yet served
        self.cur_done = np.zeros(self.G, dtype=bool)
        self._episode_base = None
        self._state_cache = None
        self._final: List[tuple] = []
        self._reset_infos: List[dict] = []
        self.mstats = {"shard_replies": 0, "seconds_wait": 0.0, "max_ready_shards": 0}
        import os
        self.barrier = os.environ.get(SHARD_BARRIER_ENV) == "1"

    def _recv(self, s: int):
        tag, data = self._pipes[s].recv()
        if tag == "error":
            self.close(terminate=True)
            raise RuntimeError(f"ragged shard {s} failed:\n{data}")
        return data

    @property
    def stats(self) -> dict:
        return {**self.rstats, **self.mstats}

    def shard_stats(self) -> List[dict]:
        for p in self._pipes:
            p.send(("stats", None))
        return [self._recv(s) for s in range(self.S)]

    def _ingest(self, s: int, reply) -> None:
        closed, final, payload, _info = reply
        self._close_rows(closed)
        self._final += final
        for item in payload:
            self.cur_done[s * self.Gs + item[0]] = item[4]
        self.waiting[s] += payload

    def load_state(self, state: dict) -> None:
        """Resume (before reset()): see RaggedScheduler.load_state."""
        self._episode_base = np.asarray(state["episode"], dtype=np.int64).reshape(self.G) + 1

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> None:
        if self.store is None:
            self._new_store()
        self.open_row[:] = -1
        base = self._episode_base
        for s, p in enumerate(self._pipes):
            seeds = [None if seed is None else int(seed) + s * self.Gs + k for k in range(self.Gs)]
            b = None if base is None else base[s * self.Gs:(s + 1) * self.Gs]
            p.send(("reset", (seeds, options, b)))
        self._episode_base = None
        self.waiting = [[] for _ in range(self.S)]
        self._reset_infos = []
        for s in range(self.S):
            reply = self._recv(s)
            self._ingest(s, reply)
            self._reset_infos.append(reply[3])
        self._state_cache = self._fetch_state()

    def settle(self) -> List[dict]:
        """The shards settle inside reset(); returns slot 0's reset info of every shard (interface checks)."""
        return list(self._reset_infos)

    def _serve(self, shards: List[int], policy) -> None:
        items = [(s, it) for s in shards for it in self.waiting[s]]
        acts = np.zeros(0, dtype=np.int64)
        if items:
            g = np.array([s * self.Gs + it[0] for s, it in items], dtype=np.int64)
            obs = self._obs[g]
            priv = self._priv[g] if self.priv else None
            acts = self._act_rows(policy, g, obs, priv, [(it[1], it[2], it[3]) for _s, it in items],
                                  [it[4] for _s, it in items], [it[5] for _s, it in items],
                                  [it[6] for _s, it in items], [it[7] for _s, it in items])
        k = 0
        for s in shards:
            n = len(self.waiting[s])
            self._pipes[s].send(("tick", ([it[0] for it in self.waiting[s]], acts[k:k + n], False)))
            k += n
            self.waiting[s] = []

    def collect(self, policy, budget_rows: int) -> RaggedBatch:
        from multiprocessing.connection import wait

        t_start = time.perf_counter()
        self._new_store()
        self.group = 0
        self._final = []
        draining = self.store.closed_count >= int(budget_rows)
        inflight, drained = set(), set()
        if not draining:
            first = [s for s in range(self.S) if self.waiting[s]]
            self._serve(first, policy)
            inflight.update(first)
        by_conn = {id(p): s for s, p in enumerate(self._pipes)}
        while True:
            if draining:
                for s in range(self.S):
                    if s not in inflight and s not in drained:
                        self._pipes[s].send(("tick", ([], np.zeros(0, dtype=np.int64), True)))
                        inflight.add(s)
                        drained.add(s)  # its reply is the drained state
                if not inflight:
                    break
            elif not inflight:  # pragma: no cover - every shard with a slot in a game reports back
                raise RuntimeError("ragged scheduler: no shard can move")
            tw = time.perf_counter()
            if self.barrier:  # every shard in flight, in shard order (reproducible; gates only)
                conns = [self._pipes[s] for s in sorted(inflight)]
            else:
                conns = wait([self._pipes[s] for s in inflight])
            self.mstats["seconds_wait"] += time.perf_counter() - tw
            got = []
            for c in conns:
                s = by_conn[id(c)]
                self._ingest(s, self._recv(s))
                inflight.discard(s)
                self.mstats["shard_replies"] += 1
                got.append(s)
            self.mstats["max_ready_shards"] = max(self.mstats["max_ready_shards"], len(got))
            if not draining and self.store.closed_count >= int(budget_rows):
                draining = True
            if not draining:
                got.sort()
                self._serve(got, policy)
                inflight.update(got)
        if (self.open_row >= 0).any():  # pragma: no cover - guaranteed by the drain
            raise RuntimeError("ragged scheduler: rows still open after the drain")
        boot_obs = self._obs.copy()
        boot_priv = self._priv.copy() if self.priv else None
        self.rstats["seconds_total"] += time.perf_counter() - t_start
        self._state_cache = self._fetch_state()
        stats = dict(self.stats)
        for st in self.shard_stats():  # the shards' tick counters, summed (one round trip per rollout)
            for k, v in st.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    stats[k] = stats.get(k, 0) + v
        return RaggedBatch(self.store, boot_obs, boot_priv, self.cur_done.copy(), stats, list(self._final))

    def _fetch_state(self) -> dict:
        """Ask every shard for its counters. Only valid when no shard has a reply in flight (end of reset/collect)."""
        for p in self._pipes:
            p.send(("state", None))
        st = [self._recv(s) for s in range(self.S)]
        return {"episode": np.concatenate([x["episode"] for x in st]),
                "decision": np.concatenate([x["decision"] for x in st])}

    def resize_shards(self, sizes: List[int], seed: Optional[int] = None) -> List[int]:
        """POLYVISION_SIZE_CURRICULUM (size_curriculum.py): give shard s board side sizes[s]. Each shard whose size
        changes rebuilds its engine Batch and slot envs (same JVM wrapper) and starts new games in every slot, with
        episode counters after its old ones (no sampler key is reused); its unfinished games end without a result.
        Only valid between collects (every slot at a learner decision, no row open, no reply in flight), and not
        under --ragged-pipeline. Returns the shards resized."""
        if type(self) is not ShardedRaggedScheduler:
            raise RuntimeError("resize_shards: not supported under --ragged-pipeline")
        if self.board_sizes[0] is None:
            raise RuntimeError("resize_shards needs POLYVISION_ANY_SIZE=1")
        if (self.open_row >= 0).any():
            raise RuntimeError("resize_shards: rows are open (only between collects)")
        sizes = [int(x) for x in sizes]
        if len(sizes) != self.S:
            raise ValueError(f"{len(sizes)} sizes for {self.S} shards")
        changed = [s for s in range(self.S) if sizes[s] != int(self.board_sizes[s])]
        for s in changed:
            self._pipes[s].send(("resize", sizes[s]))
        states = {s: self._recv(s) for s in changed}
        for s in changed:
            base = np.asarray(states[s]["episode"], dtype=np.int64).reshape(self.Gs) + 1
            seeds = [None if seed is None else int(seed) + s * self.Gs + k for k in range(self.Gs)]
            self._pipes[s].send(("reset", (seeds, None, base)))
        for s in changed:
            self.waiting[s] = []  # the old games' ready slots
            self._ingest(s, self._recv(s))
            self.board_sizes[s] = sizes[s]
        if changed:
            self._state_cache = self._fetch_state()
        return changed

    def set_shaping_scale(self, scale: float) -> int:
        """Every slot of every shard uses `scale` as its reward's shaping scale from its next step (CHANGELOG 159).
        Only valid when no shard has a reply in flight (between reset/collect calls, as _fetch_state)."""
        for p in self._pipes:
            p.send(("shaping_scale", float(scale)))
        return int(sum(self._recv(s) for s in range(self.S)))

    def state(self) -> dict:
        """The counters cached at the end of the last reset() or collect(). Never talks to the shards: a SIGTERM
        save calls this from a signal handler, possibly while shards still owe a tick reply (asking them then would
        read that reply as the state) or after SLURM has signalled them too. Rows of a collect cut short by the
        signal are never trained on, so restarting from these (older) counters + 1 reuses no key of a trained row."""
        cache = getattr(self, "_state_cache", None)
        if cache is None:
            raise RuntimeError("ShardedRaggedScheduler.state before reset()")
        return {k: v.copy() for k, v in cache.items()}

    def close(self, terminate: bool = False) -> None:
        if getattr(self, "closed", True) and (not terminate or not any(p.is_alive() for p in self._procs)):
            return
        self.closed = True
        for p in self._pipes:
            try:
                if not terminate:
                    p.send(("close", None))
                    p.recv()
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=0.5 if terminate else 10)
            if p.is_alive():
                p.kill()  # shards ignore SIGTERM (the trainer owns it), so terminate() would not stop them
                p.join(timeout=5)
        for shm in (self._shm_o, self._shm_p):
            if shm is None:
                continue
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass
        self._obs = self._priv = None


class PipelinedShardedRaggedScheduler(ShardedRaggedScheduler):
    """--ragged-pipeline K: ShardedRaggedScheduler whose shards each run their slots as K lanes, so a shard keeps
    stepping some of its games while the trainer runs the policy forward for others (pipelined inference, as in
    AlphaStar's dynamically batched inference that never stalls the games).

    The main process treats every lane as a virtual shard: V = S x K of them, G / V contiguous slots each (global
    slot = v x G / V + k, the same numbering as S x K plain shards). A lane reports as soon as one of its slots
    waits at a learner decision; the trainer serves every lane that has reported (one forward group) and sends each
    its actions, exactly as ShardedRaggedScheduler does with shards. The drain is per lane.

    Per slot the rows are what ShardedRaggedScheduler (and RaggedScheduler and lockstep) give: a slot's sequence
    depends only on its own game and its (slot, episode, decision) sampler keys (gate T3 with --ragged-pipeline).
    Like any sharded run, which lanes a forward group holds depends on reply timing, so runs are not reproducible
    run to run; with POLYVISION_RAGGED_SHARD_BARRIER=1 (gates only) each collect step waits for every lane in flight
    and serves them in lane order. Works with --shards 1 (one shard process, K lanes): the in-process
    RaggedScheduler cannot overlap anything.

    min_lanes M (--ragged-pipeline-min-lanes, default 1): a forward waits until at least M lanes have reported (or
    no other lane is still stepping), so a forward group is not split into more, smaller forwards than the
    unpipelined scheduler runs (each forward has a fixed cost). Per slot nothing changes; ignored under the
    barrier."""

    def __init__(self, num_slots: int, shards: int, lanes: int, spec: Optional[dict] = None, legal_trim: int = 32,
                 max_legal: int = 512, priv: bool = False, feat_dim: Optional[int] = None, store=None,
                 context: str = "spawn", min_lanes: int = 1):
        lanes = int(lanes)
        if lanes < 2:
            raise ValueError(f"--ragged-pipeline {lanes}: use ShardedRaggedScheduler for 1 lane")
        if shards < 1 or num_slots % shards or (num_slots // shards) % lanes:
            raise ValueError(f"{shards} shards x {lanes} lanes must divide {num_slots} slots")
        if int(min_lanes) > int(shards) * lanes:
            raise ValueError(f"min_lanes {min_lanes} > the {int(shards) * lanes} lanes")
        super().__init__(num_slots, shards, dict(spec or {}, pipeline=lanes), legal_trim=legal_trim,
                         max_legal=max_legal, priv=priv, feat_dim=feat_dim, store=store, context=context)
        self.K = lanes
        self.V = self.S * self.K
        self.Gv = self.Gs // self.K
        self.waiting = [[] for _ in range(self.V)]
        self._stash: List[Dict[int, tuple]] = [{} for _ in range(self.S)]  # barrier mode: replies read early
        self.min_lanes = max(1, int(min_lanes))
        self.mstats["lanes"] = self.K
        # forwards that started while at least one other lane was still stepping its games (the overlap the pipeline
        # exists for; 0 under the barrier or with min_lanes = V, where every forward waits for all lanes)
        self.mstats["overlapped_forwards"] = 0

    def _recv_lane(self, s: int):
        lane, closed, final, payload, info = self._recv(s)
        return int(lane), (closed, final, payload, info)

    def _get(self, v: int):
        """Lane v's next reply (blocking), keeping replies of the shard's other lanes for later (barrier mode)."""
        s, lane = divmod(v, self.K)
        stash = self._stash[s]
        while lane not in stash:
            l2, rep = self._recv_lane(s)
            if l2 in stash:  # pragma: no cover - one reply in flight per lane
                raise RuntimeError(f"shard {s} lane {l2}: two replies in flight")
            stash[l2] = rep
        return stash.pop(lane)

    def _ingest(self, v: int, reply) -> None:
        closed, final, payload, _info = reply
        self._close_rows(closed)
        self._final += final
        base = (v // self.K) * self.Gs
        for item in payload:
            self.cur_done[base + item[0]] = item[4]
        self.waiting[v] += payload

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> None:
        if self.store is None:
            self._new_store()
        self.open_row[:] = -1
        base = self._episode_base
        for s, p in enumerate(self._pipes):
            seeds = [None if seed is None else int(seed) + s * self.Gs + k for k in range(self.Gs)]
            b = None if base is None else base[s * self.Gs:(s + 1) * self.Gs]
            p.send(("reset", (seeds, options, b)))
        self._episode_base = None
        self.waiting = [[] for _ in range(self.V)]
        self._reset_infos = []
        for s in range(self.S):
            for lane in range(self.K):
                rep = self._get(s * self.K + lane)
                self._ingest(s * self.K + lane, rep)
                if lane == 0:
                    self._reset_infos.append(rep[3])
        self._state_cache = self._fetch_state()

    def _serve(self, lanes: List[int], policy) -> None:
        items = [(v, it) for v in lanes for it in self.waiting[v]]
        acts = np.zeros(0, dtype=np.int64)
        if items:
            g = np.array([(v // self.K) * self.Gs + it[0] for v, it in items], dtype=np.int64)
            obs = self._obs[g]
            priv = self._priv[g] if self.priv else None
            acts = self._act_rows(policy, g, obs, priv, [(it[1], it[2], it[3]) for _v, it in items],
                                  [it[4] for _v, it in items], [it[5] for _v, it in items],
                                  [it[6] for _v, it in items], [it[7] for _v, it in items])
        k = 0
        for v in lanes:
            n = len(self.waiting[v])
            s, lane = divmod(v, self.K)
            self._pipes[s].send(("tick", (lane, [it[0] for it in self.waiting[v]], acts[k:k + n], False)))
            k += n
            self.waiting[v] = []

    def collect(self, policy, budget_rows: int) -> RaggedBatch:
        from multiprocessing.connection import wait

        t_start = time.perf_counter()
        self._new_store()
        self.group = 0
        self._final = []
        draining = self.store.closed_count >= int(budget_rows)
        inflight, drained = set(), set()
        held: List[int] = []  # lanes that reported and wait for a forward (min_lanes)
        min_lanes = 1 if self.barrier else self.min_lanes
        if not draining:
            first = [v for v in range(self.V) if self.waiting[v]]
            self._serve(first, policy)
            inflight.update(first)
        by_conn = {id(p): s for s, p in enumerate(self._pipes)}
        while True:
            if draining:
                held = []  # their drain ticks go out below
                for v in range(self.V):
                    if v not in inflight and v not in drained:
                        s, lane = divmod(v, self.K)
                        self._pipes[s].send(("tick", (lane, [], np.zeros(0, dtype=np.int64), True)))
                        inflight.add(v)
                        drained.add(v)  # its reply is the drained state
                if not inflight:
                    break
            elif not inflight:
                if held:  # pragma: no cover - served below as soon as nothing else is in flight
                    raise RuntimeError("ragged scheduler: held lanes with nothing in flight")
                raise RuntimeError("ragged scheduler: no lane can move")  # pragma: no cover
            tw = time.perf_counter()
            replies = []
            if self.barrier:  # every lane in flight, in lane order (reproducible; gates only)
                replies = [(v, self._get(v)) for v in sorted(inflight)]
            else:
                shards = sorted({v // self.K for v in inflight})
                for c in wait([self._pipes[s] for s in shards]):
                    s = by_conn[id(c)]
                    while True:  # every reply this shard has sent so far
                        lane, rep = self._recv_lane(s)
                        replies.append((s * self.K + lane, rep))
                        if not c.poll():
                            break
            self.mstats["seconds_wait"] += time.perf_counter() - tw
            got = []
            for v, rep in replies:
                if v not in inflight:  # pragma: no cover
                    raise RuntimeError(f"lane {v}: a reply that was not asked for")
                self._ingest(v, rep)
                inflight.discard(v)
                self.mstats["shard_replies"] += 1
                got.append(v)
            self.mstats["max_ready_shards"] = max(self.mstats["max_ready_shards"], len(got))
            if not draining and self.store.closed_count >= int(budget_rows):
                draining = True
            if not draining:
                held += got
                if len(held) >= min_lanes or not inflight:
                    held.sort()
                    if inflight and any(self.waiting[v] for v in held):
                        self.mstats["overlapped_forwards"] += 1
                    self._serve(held, policy)
                    inflight.update(held)
                    held = []
        if (self.open_row >= 0).any():  # pragma: no cover - guaranteed by the drain
            raise RuntimeError("ragged scheduler: rows still open after the drain")
        boot_obs = self._obs.copy()
        boot_priv = self._priv.copy() if self.priv else None
        self.rstats["seconds_total"] += time.perf_counter() - t_start
        self._state_cache = self._fetch_state()
        stats = dict(self.stats)
        for st in self.shard_stats():
            for k, v in st.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    stats[k] = stats.get(k, 0) + v
        return RaggedBatch(self.store, boot_obs, boot_priv, self.cur_done.copy(), stats, list(self._final))


def lockstep_rows(sched: LockstepScheduler, policy, steps: int, seed: int, legal_trim: int = 32,
                  max_legal: int = 512, store=None, priv: bool = False):
    """The lockstep counterpart of RaggedScheduler.collect for gate T3: every step, all N slots act in ONE forward
    group (as ppo.py's rollout does) with the same policy/keys protocol; rows go into a RolloutStore in [T, N]
    order. Returns (store, per-slot (episode, decision) counters, final infos)."""
    from py_rl.cleanrl.cleanrl.rollout_store import LearnerRows, RolloutStore, pad_csr

    N = sched.N
    obs, infos = sched.reset(seed=seed)
    done = np.zeros(N, dtype=bool)
    episode = np.zeros(N, dtype=np.int64)
    decision = np.zeros(N, dtype=np.int64)
    finals = []
    for t in range(int(steps)):
        legal = [slot_legal(inf) for inf in infos]
        if store is None:
            store = RolloutStore(obs.shape[1], None if legal[0][2] is None else legal[0][2].shape[1], priv=priv)
        cnt = np.array([l[0] for l in legal], dtype=np.int64)
        width = round_legal_width(int(cnt.max()), legal_trim, max_legal) if legal_trim else max_legal
        offsets = np.zeros(N + 1, dtype=np.int64)
        np.cumsum(cnt, out=offsets[1:])
        gid = np.concatenate([l[1] for l in legal]).astype(np.int32)
        feats = None if legal[0][2] is None else np.concatenate([l[2] for l in legal])
        ids_w, valid_w, feats_w = pad_csr(offsets[:-1], cnt, gid, feats, width)
        idx = np.arange(N, dtype=np.int64)
        keys = (idx, episode.copy(), decision.copy())
        sel, act, logp, value = policy(np.asarray(obs, dtype=np.float32), (ids_w, valid_w, feats_w), keys)
        pv = None
        if priv:
            from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_INFO_KEY
            pv = np.stack([np.asarray(inf[PRIVILEGED_OBS_INFO_KEY], dtype=np.float32) for inf in infos])
        rows = LearnerRows(obs=np.asarray(obs, dtype=np.float32), legal_offsets=offsets, legal_gid=gid,
                           legal_feats=feats, selected_slot=np.asarray(sel), action=np.asarray(act),
                           logprob=np.asarray(logp), value=np.asarray(value), done=done.copy(),
                           turn_count=np.array([int(inf.get("turn_count", 0)) for inf in infos]), slot=idx,
                           episode=keys[1], decision=keys[2], forward_group_id=np.full(N, t, dtype=np.int32),
                           group_width=np.full(N, width, dtype=np.int16), priv_obs=pv)
        ridx = store.append(rows)
        obs, rew, term, trunc, infos = sched.step(np.asarray(act, dtype=np.int64))
        done = np.logical_or(term, trunc)
        store.set_reward(ridx, rew, done)
        for i in range(N):
            if done[i]:
                finals.append((i, infos[i]["final_info"]))
                episode[i] += 1
                decision[i] = 0
            else:
                decision[i] += 1
    return store, (episode, decision), finals
