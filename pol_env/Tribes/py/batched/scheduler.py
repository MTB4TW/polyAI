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


class RaggedScheduler:
    """Ragged scheduling over one slot machine (plan M3).

    Every tick, each slot plays exactly one engine decision, whoever is to move: slots whose learner is to move get
    their action from ONE policy forward over all such slots (a forward group), the others answer their opponent's
    decision (batched "decide" requests, as in the lockstep machine), and then one `EngineBatch.step` plays every
    slot's move. No slot waits for the others' opponent turns (the lockstep inner-loop barrier).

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
                 feat_dim: Optional[int] = None, store=None):
        from py_rl.cleanrl.cleanrl.rollout_store import RolloutStore

        self.machine = machine
        self.G = machine.G
        self.legal_trim, self.max_legal = int(legal_trim), int(max_legal)
        first = machine.slots[0]
        self.obs_dim = int(np.prod(first.observation_space.shape))
        self.priv = bool(getattr(first, "privileged_obs", False)) if priv is None else bool(priv)
        self.feat_dim = feat_dim
        self.store = store
        self._store_cls = RolloutStore
        self.gens: Dict[int, Any] = {}
        self.pending: Dict[int, tuple] = {}
        self.cur: List[Any] = [None] * self.G
        self.episode = np.zeros(self.G, dtype=np.int64)
        self.decision = np.zeros(self.G, dtype=np.int64)
        self.open_row = np.full(self.G, -1, dtype=np.int64)
        self.group = 0
        self._final: List[tuple] = []
        self.stats = {"ticks": 0, "engine_steps": 0, "plays": 0, "learner_plays": 0, "forwards": 0, "drain_ticks": 0,
                      "decide_calls": 0, "seconds_policy": 0.0, "seconds_engine": 0.0, "seconds_total": 0.0,
                      "episodes": 0}

    # -- per-slot driver ----------------------------------------------------------------------------------------------
    def _driver(self, i: int, seed, options):
        env = self.machine.slots[i]
        o, info = yield from env.reset_gen(seed=seed, options=options)
        self.cur[i] = (o, info, False)  # ppo.py: next_done starts at zeros after envs.reset
        while True:
            action = yield ("learner",)
            res = yield from env.step_gen(int(action))
            o, r, te, tr, info = res
            self._close(i, res)
            if te or tr:
                self.episode[i] += 1
                self.decision[i] = 0
                self.stats["episodes"] += 1
                self._final.append((i, info))
                ro, rinfo = yield from env.reset_gen()
                self.cur[i] = (ro, rinfo, True)
            else:
                self.decision[i] += 1
                self.cur[i] = (o, info, False)

    def _close(self, i: int, res) -> None:
        row = int(self.open_row[i])
        if row < 0:
            raise RuntimeError(f"slot {i}: a step closed without an open learner row")
        self.store.set_reward([row], [res[1]], [bool(res[2] or res[3])])
        self.open_row[i] = -1

    def _advance(self, i: int, value) -> None:
        try:
            self.pending[i] = self.gens[i].send(value)
        except StopIteration:  # pragma: no cover - drivers never return
            raise RuntimeError(f"slot {i}: driver returned")

    # -- public API ---------------------------------------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> None:
        """Start every slot's first game (seeds seed + i, as gymnasium's vector reset(seed)); the resets run inside
        the first collect's ticks (batched like any other engine decision)."""
        self.gens = {i: self._driver(i, None if seed is None else int(seed) + i, options) for i in range(self.G)}
        self.pending = {}
        for i in range(self.G):
            self._advance(i, None)

    def _new_store(self):
        if self.store is None:
            self.store = self._store_cls(self.obs_dim, self.feat_dim, priv=self.priv, capacity=1024)
        self.store.clear()
        return self.store

    def _act(self, ready: List[int], policy) -> None:
        legal = [slot_legal(self.cur[i][1]) for i in ready]
        if self.feat_dim is None and legal and legal[0][2] is not None:
            self.feat_dim = int(legal[0][2].shape[1])
            self.store = None
            self._new_store()
        cnt = np.array([l[0] for l in legal], dtype=np.int64)
        width = round_legal_width(int(cnt.max()), self.legal_trim, self.max_legal) if self.legal_trim else self.max_legal
        offsets = np.zeros(len(ready) + 1, dtype=np.int64)
        np.cumsum(cnt, out=offsets[1:])
        gid = np.concatenate([l[1] for l in legal]).astype(np.int32)
        feats = None if self.feat_dim is None else np.concatenate([l[2] for l in legal])
        from py_rl.cleanrl.cleanrl.rollout_store import LearnerRows, pad_csr

        ids_w, valid_w, feats_w = pad_csr(offsets[:-1], cnt, gid, feats, width)
        obs = np.stack([self.cur[i][0] for i in ready]).astype(np.float32, copy=False)
        priv = None
        if self.priv:
            from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_INFO_KEY
            priv = np.stack([np.asarray(self.cur[i][1][PRIVILEGED_OBS_INFO_KEY], dtype=np.float32) for i in ready])
        idx = np.asarray(ready, dtype=np.int64)
        keys = (idx, self.episode[idx].copy(), self.decision[idx].copy())
        t0 = time.perf_counter()
        sel, act, logp, value = policy(obs, (ids_w, valid_w, feats_w), keys)
        self.stats["seconds_policy"] += time.perf_counter() - t0
        self.stats["forwards"] += 1
        act = np.asarray(act, dtype=np.int64).reshape(-1)
        L = len(ready)
        rows = LearnerRows(obs=obs, legal_offsets=offsets, legal_gid=gid, legal_feats=feats,
                           selected_slot=np.asarray(sel).reshape(-1), action=act, logprob=np.asarray(logp).reshape(-1),
                           value=np.asarray(value).reshape(-1),
                           done=np.array([self.cur[i][2] for i in ready], dtype=bool),
                           turn_count=np.array([int(self.cur[i][1].get("turn_count", 0)) for i in ready]),
                           slot=idx, episode=keys[1], decision=keys[2],
                           forward_group_id=np.full(L, self.group, dtype=np.int32),
                           group_width=np.full(L, width, dtype=np.int16), priv_obs=priv)
        self.group += 1
        rows_idx = self.store.append(rows)
        self.open_row[idx] = rows_idx
        for i, a in zip(ready, act):
            self._advance(i, int(a))

    def settle(self) -> List[dict]:
        """After reset(): play the opening opponent moves (learner in seat 2) until every slot waits at its first
        learner decision; returns the slots' reset infos (for the trainer's interface checks). Optional: collect
        does the same inside its first ticks."""
        if self.store is None:
            self._new_store()
        self._loop(None, 0, draining=True)
        return [self.cur[i][1] for i in range(self.G)]

    def collect(self, policy, budget_rows: int) -> RaggedBatch:
        """Run ticks until `budget_rows` rows are closed, then drain (see the class docstring)."""
        if not self.gens:
            raise RuntimeError("RaggedScheduler.collect before reset()")
        t_start = time.perf_counter()
        self._new_store()
        self.group = 0
        self._final = []
        self._loop(policy, int(budget_rows), draining=False)
        if (self.open_row >= 0).any():  # pragma: no cover - guaranteed by the drain
            raise RuntimeError("ragged scheduler: rows still open after the drain")
        boot_obs = np.stack([self.cur[i][0] for i in range(self.G)]).astype(np.float32, copy=False)
        boot_priv = None
        if self.priv:
            from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_INFO_KEY
            boot_priv = np.stack([np.asarray(self.cur[i][1][PRIVILEGED_OBS_INFO_KEY], dtype=np.float32)
                                  for i in range(self.G)])
        boot_done = np.array([self.cur[i][2] for i in range(self.G)], dtype=bool)
        self.stats["seconds_total"] += time.perf_counter() - t_start
        return RaggedBatch(self.store, boot_obs, boot_priv, boot_done, dict(self.stats), list(self._final))

    def _loop(self, policy, budget_rows: int, draining: bool) -> None:
        from pol_env.Tribes.py.batched import engine_batch as EB

        machine = self.machine
        while True:
            while True:  # answer decides; serve learner decisions (one forward per tick)
                decide = [i for i, r in self.pending.items() if r[0] == "decide"]
                if decide:
                    by_kind: Dict[str, List[int]] = {}
                    for i in decide:
                        by_kind.setdefault(self.pending[i][1], []).append(i)
                    for kind, idx in by_kind.items():
                        self.stats["decide_calls"] += 1
                        rows = machine._decide(kind, [(i, self.pending[i][2]) for i in idx])
                        for i, row in zip(idx, rows):
                            self._advance(i, int(row))
                    continue
                if not draining:
                    ready = sorted(i for i, r in self.pending.items() if r[0] == "learner")
                    if ready:
                        self._act(ready, policy)
                        self.stats["learner_plays"] += len(ready)
                        continue
                break
            plays = [i for i, r in self.pending.items() if r[0] == "play"]
            if not plays:
                if draining:
                    break
                raise RuntimeError("ragged scheduler: no slot can move")
            rows = np.full(self.G, EB.SKIP, dtype=np.int64)
            for i in plays:
                rows[i] = int(self.pending[i][1])
            te = time.perf_counter()
            applied = machine.eb.step(rows)
            self.stats["seconds_engine"] += time.perf_counter() - te
            self.stats["engine_steps"] += 1
            self.stats["plays"] += len(plays)
            self.stats["ticks"] += 1
            if draining:
                self.stats["drain_ticks"] += 1
            for i in plays:
                self._advance(i, int(applied[i]))
            if not draining and self.store.closed_count >= int(budget_rows):
                draining = True

    def state(self) -> dict:
        """The per-slot counters a resume needs with CounterRng (the games themselves are not resumable)."""
        return {"episode": self.episode.copy(), "decision": self.decision.copy()}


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
