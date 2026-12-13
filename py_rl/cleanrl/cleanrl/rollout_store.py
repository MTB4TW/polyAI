"""Learner-row storage for the batched trainer (plan section 3.5; implemented in M3).

One row per learner decision. Observations (and privileged observations) are stored dense float32[D] (M2-M3; sparse
COO is M6). Legal rows are CSR: `legal_offsets` int64[B+1], `legal_gid` int32[R] (ascending within a row, as the
env writes them) and `legal_feats` float32[R, F], so a row with n legal actions costs n x F floats instead of
512 x F (E6: about 0.33 MB of padded features per sample today). Per row: selected_slot, action (gid), logprob,
value, reward, done (CleanRL: the row's observation starts an episode), ended_turn (gid == END_TURN), turn_count,
slot / episode / decision (ordering and the sampler keys), forward_group_id / group_width (the rollout forward the
row was sampled in and the legal width it used, for the shape-faithful old-logprob recompute), and closed /
done_next (the row's reward is final; its step ended the game).

`legal_padded(inds, width)` densifies rows to the padded tensors ppo.py's rollout builds (ids int64, valid bool,
features float32, zero beyond each row's n legal actions); `minibatch` pads to round_legal_width(max n, 32, 512)
(ppo_update.legal_batch's rule) so update shapes equal what the padded path computes. The round trip is exact
(tools/tests/test_rollout_store.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

ROW_FIELDS = ("obs", "priv_obs", "legal_offsets", "legal_gid", "legal_feats", "selected_slot", "action", "logprob",
              "value", "reward", "done", "ended_turn", "turn_count", "slot", "episode", "decision",
              "forward_group_id", "group_width")

END_TURN_GLOBAL_ID = 0

_SCALARS = {  # name -> dtype of the per-row scalar columns
    "selected_slot": np.int16, "action": np.int32, "logprob": np.float32, "value": np.float32,
    "reward": np.float32, "done": np.bool_, "ended_turn": np.bool_, "turn_count": np.int16, "slot": np.int32,
    "episode": np.int64, "decision": np.int32, "forward_group_id": np.int32, "group_width": np.int16,
    "closed": np.bool_, "done_next": np.bool_,
}


def round_legal_width(width, multiple, cap) -> int:
    """ppo_update.round_legal_width (copied so this module imports without torch)."""
    m = max(1, int(multiple))
    return min(int(cap), ((max(1, int(width)) + m - 1) // m) * m)


def pad_csr(start, cnt, gid, feats, width: int):
    """Densify CSR legal rows (row k = entries start[k] : start[k] + cnt[k] of gid / feats) to padded
    (ids int64 [m, width], valid bool [m, width], feats float32 [m, width, F] or None), zero beyond each row."""
    start = np.asarray(start, dtype=np.int64)
    cnt = np.asarray(cnt, dtype=np.int64)
    if cnt.size and int(cnt.max()) > int(width):
        raise ValueError(f"legal width {width} < a row's {int(cnt.max())} legal actions")
    m = cnt.shape[0]
    ids = np.zeros((m, int(width)), dtype=np.int64)
    valid = np.zeros((m, int(width)), dtype=bool)
    tot = int(cnt.sum())
    row = np.repeat(np.arange(m, dtype=np.int64), cnt)
    first = np.repeat(np.cumsum(cnt) - cnt, cnt)
    colk = np.arange(tot, dtype=np.int64) - first
    src = np.repeat(start, cnt) + colk
    ids[row, colk] = gid[src]
    valid[row, colk] = True
    out_f = None
    if feats is not None:
        out_f = np.zeros((m, int(width), feats.shape[1]), dtype=np.float32)
        out_f[row, colk] = feats[src]
    return ids, valid, out_f


@dataclass
class LearnerRows:
    """L learner rows as produced by one rollout forward (scheduler side)."""
    obs: np.ndarray                     # float32 [L, D]
    legal_offsets: np.ndarray           # int64 [L+1]
    legal_gid: np.ndarray               # int32 [R]
    legal_feats: Optional[np.ndarray]   # float32 [R, F] or None
    selected_slot: np.ndarray
    action: np.ndarray
    logprob: np.ndarray
    value: np.ndarray
    done: np.ndarray
    turn_count: np.ndarray
    slot: np.ndarray
    episode: np.ndarray
    decision: np.ndarray
    forward_group_id: np.ndarray
    group_width: np.ndarray
    priv_obs: Optional[np.ndarray] = None

    @staticmethod
    def legal_csr(ids, valid, feats=None):
        """CSR (offsets, gid, feats) from padded per-row legal tensors (numpy, [L, K] / [L, K, F]). The env writes
        the n valid slots first; anything else is refused (the padded layout would not be reproducible)."""
        ids = np.asarray(ids)
        valid = np.asarray(valid, dtype=bool)
        n = valid.sum(axis=1)
        K = valid.shape[1]
        if not np.array_equal(np.arange(K)[None, :] < n[:, None], valid):
            raise ValueError("legal rows must hold their valid slots first")
        offsets = np.zeros(valid.shape[0] + 1, dtype=np.int64)
        np.cumsum(n, out=offsets[1:])
        gid = ids[valid].astype(np.int32)
        f = None if feats is None else np.asarray(feats, dtype=np.float32)[valid]
        return offsets, gid, f


class RolloutStore:
    """Append-only learner rows for one rollout; `clear()` between rollouts (capacity is kept)."""

    def __init__(self, obs_dim: int, feat_dim: Optional[int], priv: bool = False, capacity: int = 1024,
                 legal_capacity: Optional[int] = None):
        self.obs_dim, self.feat_dim, self.priv = int(obs_dim), (None if feat_dim is None else int(feat_dim)), priv
        self._cap = 0
        self._lcap = 0
        self.n = 0
        self.r = 0
        self.cols: Dict[str, np.ndarray] = {}
        self.obs = np.zeros((0, self.obs_dim), dtype=np.float32)
        self.priv_obs = np.zeros((0, self.obs_dim), dtype=np.float32) if priv else None
        self.legal_offsets = np.zeros(1, dtype=np.int64)
        self.legal_gid = np.zeros(0, dtype=np.int32)
        self.legal_feats = None if self.feat_dim is None else np.zeros((0, self.feat_dim), dtype=np.float32)
        self._grow(int(capacity))
        self._grow_legal(int(legal_capacity or 64 * capacity))

    # -- capacity ---------------------------------------------------------------------------------------------------
    def _grow(self, need: int) -> None:
        if need <= self._cap:
            return
        cap = max(need, 2 * self._cap, 16)

        def ext(a, shape_tail, dtype):
            out = np.zeros((cap,) + shape_tail, dtype=dtype)
            out[: self.n] = a[: self.n]
            return out

        self.obs = ext(self.obs, (self.obs_dim,), np.float32)
        if self.priv:
            self.priv_obs = ext(self.priv_obs, (self.obs_dim,), np.float32)
        for k, dt in _SCALARS.items():
            self.cols[k] = ext(self.cols.get(k, np.zeros(0, dtype=dt)), (), dt)
        off = np.zeros(cap + 1, dtype=np.int64)
        off[: self.n + 1] = self.legal_offsets[: self.n + 1]
        self.legal_offsets = off
        self._cap = cap

    def _grow_legal(self, need: int) -> None:
        if need <= self._lcap:
            return
        cap = max(need, 2 * self._lcap, 256)
        g = np.zeros(cap, dtype=np.int32)
        g[: self.r] = self.legal_gid[: self.r]
        self.legal_gid = g
        if self.feat_dim is not None:
            f = np.zeros((cap, self.feat_dim), dtype=np.float32)
            f[: self.r] = self.legal_feats[: self.r]
            self.legal_feats = f
        self._lcap = cap

    def clear(self) -> None:
        self.n = 0
        self.r = 0
        self.legal_offsets[0] = 0

    def __len__(self) -> int:
        return self.n

    def col(self, name: str) -> np.ndarray:
        return self.cols[name][: self.n]

    # -- writing ------------------------------------------------------------------------------------------------------
    def append(self, rows: LearnerRows) -> np.ndarray:
        """Append LearnerRows; returns their row indices."""
        L = int(rows.obs.shape[0])
        lo, hi = self.n, self.n + L
        R = int(rows.legal_offsets[-1])
        self._grow(hi)
        self._grow_legal(self.r + R)
        self.obs[lo:hi] = rows.obs
        if self.priv:
            if rows.priv_obs is None:
                raise ValueError("this store keeps privileged obs; the rows have none")
            self.priv_obs[lo:hi] = rows.priv_obs
        self.legal_offsets[lo + 1: hi + 1] = self.r + np.asarray(rows.legal_offsets[1:], dtype=np.int64)
        self.legal_gid[self.r: self.r + R] = rows.legal_gid
        if self.feat_dim is not None:
            self.legal_feats[self.r: self.r + R] = rows.legal_feats
        for k in ("selected_slot", "action", "logprob", "value", "done", "turn_count", "slot", "episode",
                  "decision", "forward_group_id", "group_width"):
            self.cols[k][lo:hi] = np.asarray(getattr(rows, k)).reshape(-1)
        self.cols["ended_turn"][lo:hi] = np.asarray(rows.action).reshape(-1) == END_TURN_GLOBAL_ID
        self.cols["reward"][lo:hi] = 0.0
        self.cols["closed"][lo:hi] = False
        self.cols["done_next"][lo:hi] = False
        self.n, self.r = hi, self.r + R
        return np.arange(lo, hi, dtype=np.int64)

    def set_reward(self, row_idx: np.ndarray, reward: np.ndarray, done_next: np.ndarray) -> None:
        """Close rows: their (float32-cast) reward and whether their step ended the game."""
        row_idx = np.asarray(row_idx, dtype=np.int64).reshape(-1)
        if (row_idx >= self.n).any() or (row_idx < 0).any():
            raise IndexError("set_reward: row index out of range")
        if self.cols["closed"][row_idx].any():
            raise RuntimeError("set_reward: a row was closed twice")
        self.cols["reward"][row_idx] = np.asarray(reward, dtype=np.float64).astype(np.float32).reshape(-1)
        self.cols["done_next"][row_idx] = np.asarray(done_next, dtype=bool).reshape(-1)
        self.cols["closed"][row_idx] = True

    @property
    def closed_count(self) -> int:
        return int(self.cols["closed"][: self.n].sum())

    # -- reading ------------------------------------------------------------------------------------------------------
    def legal_counts(self, inds=None) -> np.ndarray:
        off = self.legal_offsets[: self.n + 1]
        n = np.diff(off)
        return n if inds is None else n[np.asarray(inds, dtype=np.int64)]

    def legal_padded(self, inds, width: int):
        """(ids int64 [m, width], valid bool [m, width], feats float32 [m, width, F] or None) for rows `inds`,
        exactly the padded tensors (cut at `width`) the env's padded info would give."""
        inds = np.asarray(inds, dtype=np.int64).reshape(-1)
        start = self.legal_offsets[inds]
        cnt = self.legal_offsets[inds + 1] - start
        return pad_csr(start, cnt, self.legal_gid, self.legal_feats, width)

    def width(self, inds=None, multiple: int = 32, cap: int = 512) -> int:
        """round_legal_width(max legal count over rows `inds`, multiple, cap) (ppo_update.legal_batch's rule)."""
        n = self.legal_counts(inds)
        return round_legal_width(int(n.max()) if n.size else 1, multiple, cap)

    def minibatch(self, inds: np.ndarray, device, multiple: int = 32, cap: int = 512) -> dict:
        """Padded torch tensors for rows `inds`, legal tensors at round_legal_width(max n, multiple, cap)."""
        import torch
        inds = np.asarray(inds, dtype=np.int64)
        k = self.width(inds, multiple, cap)
        ids, valid, feats = self.legal_padded(inds, k)
        out = {"obs": torch.as_tensor(self.obs[inds], device=device),
               "legal_ids": torch.as_tensor(ids, device=device),
               "legal_valid": torch.as_tensor(valid, device=device),
               "legal_features": None if feats is None else torch.as_tensor(feats, device=device)}
        if self.priv:
            out["priv_obs"] = torch.as_tensor(self.priv_obs[inds], device=device)
        for c in ("selected_slot", "action", "logprob", "value", "reward"):
            out[c] = torch.as_tensor(self.cols[c][inds], device=device)
        return out

    def segment_order(self):
        """(order, seg_offsets, seg_slots): rows sorted by (slot, append order) — one contiguous, time-ordered
        segment per slot (compute_gae_ragged's layout); seg_slots[s] is segment s's slot."""
        slot = self.col("slot")
        order = np.argsort(slot, kind="stable")
        seg_slots, counts = np.unique(slot[order], return_counts=True)
        seg_offsets = np.zeros(seg_slots.shape[0] + 1, dtype=np.int64)
        np.cumsum(counts, out=seg_offsets[1:])
        return order, seg_offsets, seg_slots

    def as_TN(self, T: int, N: int) -> dict:
        """Lockstep only: rows appended step by step, N per step in column order -> [T, N] views (scalars, obs) and
        the padded legal tensors at max_legal width 512, equal to ppo.py's rollout buffers."""
        if self.n != T * N:
            raise ValueError(f"as_TN: {self.n} rows is not {T} x {N}")
        if not (self.col("slot").reshape(T, N) == np.arange(N)[None, :]).all():
            raise ValueError("as_TN: rows were not appended in lockstep column order")
        out = {c: self.col(c).reshape(T, N) for c in _SCALARS}
        out["obs"] = self.obs[: self.n].reshape(T, N, self.obs_dim)
        if self.priv:
            out["priv_obs"] = self.priv_obs[: self.n].reshape(T, N, self.obs_dim)
        ids, valid, feats = self.legal_padded(np.arange(self.n), 512)
        out["legal_global_ids"] = ids.reshape(T, N, 512)
        out["legal_action_valid_mask"] = valid.reshape(T, N, 512)
        if feats is not None:
            out["legal_action_features"] = feats.reshape(T, N, 512, self.feat_dim)
        return out

    def nbytes(self) -> int:
        """Bytes held by the used part of the store (diagnostic)."""
        b = self.n * self.obs_dim * 4 * (2 if self.priv else 1) + self.r * 4 + (self.n + 1) * 8
        if self.feat_dim is not None:
            b += self.r * self.feat_dim * 4
        return b + self.n * sum(np.dtype(dt).itemsize for dt in _SCALARS.values())
