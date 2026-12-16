#!/usr/bin/env python
"""Elo-weighted behaviour-cloning dataset from tools/human_replay.py shards, and how well a checkpoint imitates it.

    # dataset only: counts, Elo buckets, effective sample size, held-out split
    .venv/bin/python tools/human_bc.py --data runs/human_bc/latest

    # plus a checkpoint's weighted BC loss and top-1 agreement on the held-out games, by Elo bucket
    .venv/bin/python tools/human_bc.py --data runs/human_bc/latest \
        --model runs/init/coach_s11_1500k/model_checkpoint_1500000.cleanrl_model --json runs/human_bc/coach_s11.json

    # supervised fine-tune of a checkpoint on the human moves (CPU, 2 torch threads); see `train --help`
    .venv/bin/python tools/human_bc.py train --data runs/human_bc/s11_recovered --out runs/human_bc_ft/s11_bc

The weights are recomputed from each position's `elo` and `won` (--weighting), so the shards do
not need rebuilding to try another scheme. The split holds out whole games (by source and game id), so positions of
one game never sit on both sides. `bc_loss_torch` is the loss of `train` and of the PPO auxiliary term
(py_rl/cleanrl/cleanrl/human_bc_aux.py, `ppo.py --human-bc-data`).

The shards are private derived data (they come from Kevin's real games): this tool reads them and prints only
aggregate numbers. Keep its --json output under runs/ (git-ignored) unless it holds nothing but aggregates.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import re
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

WEIGHTINGS = ("sigmoid", "elo_odds", "softmax", "replay", "none")
DEFAULT_BUCKETS = (1000.0, 1200.0, 1400.0, 1600.0, 1800.0)  # bucket edges; below the first and above the last too
NEEDED_FIELDS = ("obs", "chosen", "game", "legal_start", "ids", "feats", "teacher", "elo", "won")


# --- weights --------------------------------------------------------------------------------------------------------

def elo_weights(elo: np.ndarray, won: np.ndarray, scheme: str = "sigmoid", *, center: float = 1200.0,
                scale: float = 200.0, temperature: float = 200.0, loss_factor: float = 0.5,
                stored: Optional[np.ndarray] = None) -> np.ndarray:
    """Weight per position.

    sigmoid:  1 / (1 + exp(-(elo - center) / scale))  (bounded in 0..1: weak players fade out, strong ones saturate)
    elo_odds: clip(10 ** ((elo - 1500) / 400), 0.25, 4)  (the Elo win odds against a 1500 player)
    softmax:  exp((elo - max elo) / temperature), rescaled to mean 1 over the positions
    replay:   the `weight` the shard stored (human_replay's elo_odds times its own result factor), unchanged
    none:     1
    Every scheme except replay is multiplied by `loss_factor` for positions whose player did not win.
    """
    elo = np.asarray(elo, np.float64)
    won = np.asarray(won).astype(bool)
    if scheme == "replay":
        if stored is None:
            raise ValueError("weighting 'replay' needs the shards' stored weights")
        return np.asarray(stored, np.float64).copy()
    if scheme == "sigmoid":
        w = 1.0 / (1.0 + np.exp(-(elo - center) / float(scale)))
    elif scheme == "elo_odds":
        w = np.clip(10.0 ** ((elo - 1500.0) / 400.0), 0.25, 4.0)
    elif scheme == "softmax":
        w = np.exp((elo - (elo.max() if len(elo) else 0.0)) / float(temperature))
        w = w / w.mean() if len(w) else w
    elif scheme == "none":
        w = np.ones_like(elo)
    else:
        raise ValueError(f"unknown weighting {scheme!r} (one of {WEIGHTINGS})")
    return w * np.where(won, 1.0, float(loss_factor))


def effective_sample_size(w: np.ndarray) -> float:
    """(sum w)^2 / sum w^2: how many equally weighted positions the weighted set is worth."""
    w = np.asarray(w, np.float64)
    s2 = float((w * w).sum())
    return float(w.sum() ** 2 / s2) if s2 > 0 else 0.0


def elo_bucket_names(edges: Sequence[float] = DEFAULT_BUCKETS) -> List[str]:
    e = [int(x) for x in edges]
    return [f"<{e[0]}"] + [f"{a}-{b}" for a, b in zip(e, e[1:])] + [f">={e[-1]}"]


def elo_bucket(elo: np.ndarray, edges: Sequence[float] = DEFAULT_BUCKETS) -> np.ndarray:
    return np.searchsorted(np.asarray(edges, np.float64), np.asarray(elo, np.float64), side="right")


# --- data -----------------------------------------------------------------------------------------------------------

@dataclass
class HumanData:
    meta: dict
    obs: np.ndarray        # [n, obs_dim] float32
    chosen: np.ndarray     # [n] slot of the human's move (within the position's legal list)
    game: np.ndarray       # [n] game number (unique within a source)
    source: np.ndarray     # [n] 0 play page, 1 real game
    elo: np.ndarray        # [n]
    won: np.ndarray        # [n] 0/1
    stored_weight: np.ndarray
    start: np.ndarray      # [n] first legal row of each position
    count: np.ndarray      # [n] legal actions of each position
    ids: np.ndarray        # [rows] global action ids
    feats: np.ndarray      # [rows, feat_dim]
    teacher: np.ndarray    # [rows] one-hot (or split) on the human's slot(s)
    files: List[str]

    @property
    def n(self) -> int:
        return int(len(self.chosen))

    def game_keys(self) -> np.ndarray:
        return self.source.astype(np.int64) * (1 << 32) + self.game.astype(np.int64)


class SparseRows:
    """A float32 [rows, cols] matrix held as CSR (values, column indices, row pointers): exact, and several times
    smaller than dense for encoded positions (~7% of observation values and ~14% of legal-slot feature values are
    non-zero). Indexing with an int array or a slice gives the dense float32 rows, so padded_batch / batch_tensors and
    everything downstream see exactly what the dense array would give."""

    dtype = np.dtype(np.float32)

    def __init__(self, values: np.ndarray, indices: np.ndarray, indptr: np.ndarray, ncols: int):
        self.values, self.indices, self.indptr, self.ncols = values, indices, indptr, int(ncols)

    @classmethod
    def from_dense(cls, x: np.ndarray) -> "SparseRows":
        x = np.asarray(x, np.float32)
        r, c = np.nonzero(x)
        indptr = np.zeros(x.shape[0] + 1, np.int64)
        np.cumsum(np.bincount(r, minlength=x.shape[0]), out=indptr[1:])
        return cls(x[r, c].astype(np.float32), c.astype(np.int32), indptr, x.shape[1])

    @classmethod
    def concat(cls, parts: Sequence["SparseRows"]) -> "SparseRows":
        offs = np.cumsum([0] + [len(p.values) for p in parts])[:-1]
        indptr = np.concatenate([[0]] + [p.indptr[1:] + o for p, o in zip(parts, offs)]).astype(np.int64)
        return cls(np.concatenate([p.values for p in parts]), np.concatenate([p.indices for p in parts]), indptr,
                   parts[0].ncols)

    @property
    def shape(self):
        return (len(self.indptr) - 1, self.ncols)

    @property
    def nbytes(self) -> int:
        return int(self.values.nbytes + self.indices.nbytes + self.indptr.nbytes)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key) -> np.ndarray:
        if isinstance(key, slice):
            rows = np.arange(*key.indices(self.shape[0]))
        else:
            rows = np.asarray(key, np.int64).reshape(-1)
        lo, hi = self.indptr[rows], self.indptr[rows + 1]
        n = hi - lo
        out = np.zeros((len(rows), self.ncols), np.float32)
        if n.sum():
            which = np.repeat(np.arange(len(rows)), n)
            src = np.repeat(lo - np.concatenate([[0], np.cumsum(n)[:-1]]), n) + np.arange(int(n.sum()))
            out[which, self.indices[src]] = self.values[src]
        return out


def load_shards(folders: Sequence[str], compact: bool = False) -> HumanData:
    """compact=True (the PPO auxiliary loss): obs and feats held as SparseRows, built per shard (exact; padded_batch /
    batch_tensors give the same float32 arrays as the dense default)."""
    half = SparseRows.from_dense if compact else (lambda x: x)
    files = sorted(f for d in folders for f in glob.glob(str(Path(d) / "*.npz")))
    if not files:
        raise SystemExit(f"no shards in {list(folders)}")
    parts: Dict[str, list] = {k: [] for k in ("obs", "chosen", "game", "source", "elo", "won", "weight", "count",
                                              "ids", "feats", "teacher")}
    meta = None
    for f in files:
        d = np.load(f, allow_pickle=False)
        missing = [k for k in NEEDED_FIELDS if k not in d.files]
        if missing:
            raise SystemExit(f"{f}: not a human_replay shard (missing {missing})")
        m = json.loads(str(d["meta"])) if "meta" in d.files else {}
        if meta is None:
            meta = m
        elif m.get("phase1_environment_version") != meta.get("phase1_environment_version"):
            raise SystemExit(f"{f}: encoded with {m.get('phase1_environment_version')}, not "
                             f"{meta.get('phase1_environment_version')}")
        n = len(d["chosen"])
        parts["obs"].append(half(d["obs"].astype(np.float32)))
        parts["chosen"].append(d["chosen"].astype(np.int64))
        parts["game"].append(d["game"].astype(np.int64))
        parts["source"].append(d["source"].astype(np.int64) if "source" in d.files else np.zeros(n, np.int64))
        parts["elo"].append(d["elo"].astype(np.float64))
        parts["won"].append(d["won"].astype(np.int64))
        parts["weight"].append(d["weight"].astype(np.float64) if "weight" in d.files else np.ones(n))
        parts["count"].append(np.diff(d["legal_start"]).astype(np.int64))
        parts["ids"].append(d["ids"].astype(np.int64))
        parts["feats"].append(half(d["feats"].astype(np.float32)))
        parts["teacher"].append(d["teacher"].astype(np.float32))
    cat = {k: (SparseRows.concat(v) if compact and k in ("obs", "feats") else np.concatenate(v))
           for k, v in parts.items()}
    count = cat["count"]
    return HumanData(meta=meta or {}, obs=cat["obs"], chosen=cat["chosen"], game=cat["game"], source=cat["source"],
                     elo=cat["elo"], won=cat["won"], stored_weight=cat["weight"],
                     start=np.concatenate([[0], np.cumsum(count)])[:-1].astype(np.int64), count=count,
                     ids=cat["ids"], feats=cat["feats"], teacher=cat["teacher"], files=files)


def split_games(keys: np.ndarray, held_out: float = 0.2, salt: int = 0) -> np.ndarray:
    """True for positions in held-out games. Stable: a game's side depends only on its key (and salt), so adding
    games later never moves an existing game to the other side."""
    uniq = np.unique(keys)
    out = {int(k): (zlib.crc32(f"{salt}:{int(k)}".encode()) % 10_000) < held_out * 10_000 for k in uniq}
    return np.array([out[int(k)] for k in keys], bool)


def padded_batch(data: HumanData, rows: np.ndarray):
    """Rows as padded arrays: obs [b, d], ids/valid/teacher [b, k], feats [b, k, f], chosen [b]."""
    k = int(data.count[rows].max())
    b = len(rows)
    ids = np.zeros((b, k), np.int64)
    valid = np.zeros((b, k), bool)
    feats = np.zeros((b, k, data.feats.shape[1]), np.float32)
    teacher = np.zeros((b, k), np.float32)
    # one gather of every legal row of the batch (row-major: the same placement as filling row by row)
    counts = data.count[rows]
    valid[:] = np.arange(k)[None, :] < counts[:, None]
    src = (data.start[rows][:, None] + np.arange(k)[None, :])[valid]
    ids[valid] = data.ids[src]
    feats[valid] = data.feats[src]
    teacher[valid] = data.teacher[src]
    return SimpleNamespace(obs=data.obs[rows], ids=ids, valid=valid, feats=feats, teacher=teacher,
                           chosen=data.chosen[rows])


# --- metrics --------------------------------------------------------------------------------------------------------

def _log_softmax(logits: np.ndarray, valid: np.ndarray) -> np.ndarray:
    x = np.where(valid, logits.astype(np.float64), -np.inf)
    m = x.max(-1, keepdims=True)
    lse = m + np.log(np.exp(x - m).sum(-1, keepdims=True))
    return np.where(valid, x - lse, 0.0)


def bc_metrics(logits: np.ndarray, valid: np.ndarray, teacher: np.ndarray, weight: np.ndarray) -> dict:
    """Weighted cross-entropy of the policy against the human's move, and top-1 agreement (weighted and plain).
    A move that two slots stand for counts as agreed if the policy's top slot is either of them."""
    logp = _log_softmax(logits, valid)
    q = teacher / np.clip(teacher.sum(-1, keepdims=True), 1e-8, None)
    ce = -(q * logp).sum(-1)
    top = np.where(valid, logits, -np.inf).argmax(-1)
    agree = (q[np.arange(len(top)), top] > 0).astype(np.float64)
    top3 = np.argsort(-np.where(valid, logits, -np.inf), axis=-1)[:, :3]
    agree3 = (np.take_along_axis(q, top3, -1) > 0).any(-1).astype(np.float64)
    w = np.asarray(weight, np.float64)
    ws = max(float(w.sum()), 1e-12)
    n_legal = valid.sum(-1)
    return {"positions": int(len(w)), "weight": round(float(w.sum()), 4),
            "bc_loss": round(float((w * ce).sum() / ws), 5),
            "top1": round(float((w * agree).sum() / ws), 5), "top1_unweighted": round(float(agree.mean()), 5),
            "top3": round(float((w * agree3).sum() / ws), 5),
            "uniform_top1": round(float((w / np.maximum(n_legal, 1)).sum() / ws), 5)}


def bucketed_metrics(logits, valid, teacher, weight, elo, edges=DEFAULT_BUCKETS) -> dict:
    """bc_metrics over all positions and per Elo bucket (empty buckets left out)."""
    out = {"all": bc_metrics(logits, valid, teacher, weight)}
    b = elo_bucket(elo, edges)
    for i, name in enumerate(elo_bucket_names(edges)):
        m = b == i
        if m.any():
            out[name] = bc_metrics(logits[m], valid[m], teacher[m], np.asarray(weight)[m])
    return out


def bc_loss_torch(logits, valid, teacher, weight):
    """Weighted BC cross-entropy in torch (the auxiliary loss a PPO run would add with a decaying coefficient).
    logits/valid/teacher: [b, k]; weight: [b]. Mean over the batch weighted by `weight`."""
    import torch
    logp = torch.log_softmax(logits.masked_fill(~valid, -1e8), dim=-1)
    q = teacher / teacher.sum(-1, keepdim=True).clamp_min(1e-8)
    ce = -(q * torch.where(valid, logp, torch.zeros_like(logp))).sum(-1)
    return (weight * ce).sum() / weight.sum().clamp_min(1e-8)


# --- checkpoint -----------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def interface_environment(version):
    """Set the env vars the network sizes itself from (rules, fog memory, unit status, polybots extra inputs,
    extra action families) to what `version` says, and restore them afterwards."""
    from py_rl.cleanrl.cleanrl.init_from import rules_of_version
    from pol_env.Tribes.py import environment_contract as ec

    want = {ec.RULES_ENV_VAR: rules_of_version(version),
            ec.FOG_MEMORY_ENV_VAR: "1" if ec.fog_memory_of_version(version) else "0",
            ec.UNIT_STATUS_ENV_VAR: "1" if ec.unit_status_of_version(version) else "0",
            ec.POLYBOTS_EXTRA_ENV_VAR: "1" if ec.polybots_extra_of_version(version) else "0",
            ec.COMBAT_EXTRA_ACTIONS_ENV_VAR: ",".join(ec.extra_actions_of_version(version)) or "none"}
    if str(version or "").startswith("combat"):
        want.update(POLYVISION_COMBAT_MODE="1", POLYVISION_PHASE="2")
    old = {k: os.environ.get(k) for k in want}
    os.environ.update(want)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def load_checkpoint(model_path: Path, data_meta: dict, device="cpu"):
    """The checkpoint's policy, built from its sidecar. Refuses shards encoded for another environment version."""
    import gymnasium as gym
    import torch
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.init_from import observation_layout_for
    from py_rl.cleanrl.cleanrl.obs_normalization import observation_normalization_from_metadata

    side = Path(str(model_path) + ".action_interface.json")
    if not side.exists():
        raise SystemExit(f"checkpoint sidecar missing: {side}")
    meta = json.loads(side.read_text())
    want = data_meta.get("phase1_environment_version")
    if want and want != meta.get("phase1_environment_version"):
        raise SystemExit("the shards were encoded for another environment version than this checkpoint's; "
                         "rebuild them with tools/human_replay.py --model <this checkpoint>")
    arch = meta.get("network_arch", "mlp")
    adapter = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (int(meta["observation_dim"]),), np.float32),
        single_action_space=gym.spaces.Discrete(int(meta["action_space_n"])))
    kwargs = dict(actor_mode=meta["actor_mode"], max_legal_actions=int(meta["max_legal_actions"]),
                  legal_action_feature_dim=int(meta["legal_action_feature_dim"]))
    if arch.startswith("spatial"):
        layout = observation_layout_for(meta)  # sizes from the sidecar, not from this process's env vars
        kwargs.update(spatial_channels=layout.spatial_channels, scalar_dim=layout.scalar_dim)
    with interface_environment(meta.get("phase1_environment_version")):
        agent = make_agent(adapter, network_arch=arch,
                           observation_normalization=observation_normalization_from_metadata(meta), **kwargs)
    agent.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    agent.to(device).eval()
    return agent


def policy_logits(agent, data: HumanData, rows: np.ndarray, device="cpu", batch_size=256):
    """Per-position logits over the legal slots, padded with -inf: (logits [n, kmax], valid, teacher)."""
    import torch
    kmax = int(data.count[rows].max()) if len(rows) else 1
    L = np.full((len(rows), kmax), -np.inf, np.float64)
    V = np.zeros((len(rows), kmax), bool)
    T = np.zeros((len(rows), kmax), np.float32)
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            b = padded_batch(data, rows[i:i + batch_size])
            t = lambda a: torch.as_tensor(a).to(device)
            out = agent.get_action_and_value(t(b.obs), legal_global_ids=t(b.ids), legal_action_valid_mask=t(b.valid),
                                             legal_action_features=t(b.feats),
                                             selected_slot=torch.zeros(len(b.obs), dtype=torch.long, device=device),
                                             return_distribution=True)
            logits = out[-1].logits.float().cpu().numpy()
            k = logits.shape[1]
            L[i:i + len(b.obs), :k] = np.where(b.valid, logits, -np.inf)
            V[i:i + len(b.obs), :k] = b.valid
            T[i:i + len(b.obs), :k] = b.teacher
    return L, V, T


# --- training (supervised fine-tune) ----------------------------------------------------------------------------

def batch_tensors(data: HumanData, rows: np.ndarray, weight: np.ndarray, device="cpu"):
    """padded_batch(rows) as torch tensors, plus the rows' weights."""
    import torch
    b = padded_batch(data, rows)
    t = lambda a, dt=None: torch.as_tensor(a, dtype=dt).to(device)
    return SimpleNamespace(obs=t(np.asarray(b.obs, np.float32)), ids=t(b.ids), valid=t(b.valid), feats=t(b.feats), teacher=t(b.teacher),
                           weight=t(np.asarray(weight, np.float32)[rows]), n=len(rows))


def policy_distribution(agent, tb):
    """The policy's distribution over the legal slots of batch `tb` (with gradients)."""
    import torch
    out = agent.get_action_and_value(tb.obs, legal_global_ids=tb.ids, legal_action_valid_mask=tb.valid,
                                     legal_action_features=tb.feats,
                                     selected_slot=torch.zeros(tb.n, dtype=torch.long, device=tb.obs.device),
                                     return_distribution=True)
    return out[-1]


def bc_objective(agent, reference, tb, kl_coef: float):
    """(total, bc, kl, dist): weighted BC cross-entropy on the human's move, plus kl_coef * KL(reference || policy) over
    the legal slots (reference None or kl_coef 0: no KL term)."""
    import torch
    dist = policy_distribution(agent, tb)
    bc = bc_loss_torch(dist.logits.float(), tb.valid, tb.teacher, tb.weight)
    if reference is None or kl_coef <= 0:
        return bc, bc, torch.zeros((), device=bc.device), dist
    from py_rl.cleanrl.cleanrl.anchor_kl import anchor_kl
    kl = anchor_kl(reference, dist, tb.obs, tb.ids, tb.valid, tb.feats)
    return bc + kl_coef * kl, bc, kl, dist


def evaluate_rows(agent, reference, data: HumanData, rows: np.ndarray, weight: np.ndarray, kl_coef: float,
                  batch_size: int = 256, device="cpu") -> dict:
    """Weighted means over `rows` (no gradients): total, bc, kl, top-1 agreement."""
    import torch
    sums = {"total": 0.0, "bc": 0.0, "kl": 0.0, "top1": 0.0}
    wsum = 0.0
    n = 0
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            r = rows[i:i + batch_size]
            tb = batch_tensors(data, r, weight, device)
            total, bc, kl, dist = bc_objective(agent, reference, tb, kl_coef)
            ws = float(tb.weight.sum())
            top = dist.logits.masked_fill(~tb.valid, -1e9).argmax(-1)
            agree = (tb.teacher.gather(1, top[:, None]).squeeze(1) > 0).float()
            sums["bc"] += float(bc) * ws
            sums["kl"] += float(kl) * len(r)  # the KL is an unweighted mean
            sums["top1"] += float((agree * tb.weight).sum())
            wsum += ws
            n += len(r)
    out = {"positions": int(n), "bc": sums["bc"] / max(wsum, 1e-12), "kl": sums["kl"] / max(n, 1),
           "top1": sums["top1"] / max(wsum, 1e-12)}
    out["total"] = out["bc"] + (kl_coef * out["kl"] if reference is not None else 0.0)
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out.items()}


def _sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_finetuned(agent, src_model: Path, out_dir: Path, training_meta: dict) -> Path:
    """Write the fine-tuned checkpoint as the usual files: <name>.cleanrl_model, its .action_interface.json (the
    source's, plus `training_human_bc` and `resumed_from`) and, if the source has one, its privileged critic copied
    unchanged. The file name is the source's, in out_dir."""
    import shutil
    import torch
    from py_rl.cleanrl.cleanrl.privileged_critic import privileged_critic_path

    src_model = Path(src_model)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / src_model.name
    tmp = out_dir / f".{dst.name}.partial"
    torch.save(agent.state_dict(), tmp)
    os.replace(tmp, dst)
    meta = json.loads(Path(str(src_model) + ".action_interface.json").read_text())
    src_step = meta.get("global_step")
    if src_step is None:  # the step is in the file name, model_checkpoint_<N>.cleanrl_model
        m = re.search(r"_(\d+)\.cleanrl_model$", src_model.name)
        src_step = int(m.group(1)) if m else None
    meta["resumed_from"] = {"checkpoint": str(src_model), "global_step": src_step,
                            "how": "tools/human_bc.py train (supervised, no environment steps)",
                            "source_resumed_from": meta.get("resumed_from")}
    meta["training_human_bc"] = training_meta
    Path(str(dst) + ".action_interface.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    critic = Path(privileged_critic_path(str(src_model)))
    if critic.exists():
        shutil.copy2(critic, privileged_critic_path(str(dst)))
    return dst


def train(args) -> dict:
    import copy
    import time
    import torch

    torch.set_num_threads(max(1, int(args.torch_threads)))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = load_shards(args.data)
    w = elo_weights(data.elo, data.won, args.weighting, center=args.elo_center, scale=args.elo_scale,
                    temperature=args.temperature, loss_factor=args.loss_factor, stored=data.stored_weight)
    held = split_games(data.game_keys(), args.held_out, args.split_salt)
    tr_rows, va_rows = np.flatnonzero(~held), np.flatnonzero(held)
    if len(tr_rows) == 0:
        raise SystemExit("no training positions (every game is held out)")
    agent = load_checkpoint(args.model, data.meta, args.device)
    reference = None
    if args.kl_coef > 0:
        reference = copy.deepcopy(agent).eval()
        for p in reference.parameters():
            p.requires_grad_(False)
    agent.train()
    params = [p for p in agent.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    eval_rows = va_rows if len(va_rows) else tr_rows
    start = evaluate_rows(agent.eval(), reference, data, eval_rows, w, args.kl_coef, device=args.device)
    agent.train()
    print(f"[bc] {len(tr_rows)} train / {len(va_rows)} held-out positions "
          f"({len(np.unique(data.game_keys()[held]))} held-out games); start: {start}", flush=True)
    best = {"epoch": 0, "val": start, "state": copy.deepcopy(agent.state_dict())}
    history = [{"epoch": 0, "val": start}]
    bad = 0
    t0 = time.time()
    steps = 0
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(tr_rows)
        tot = {"total": 0.0, "bc": 0.0, "kl": 0.0}
        nb = 0
        for i in range(0, len(order), args.batch_size):
            tb = batch_tensors(data, order[i:i + args.batch_size], w, args.device)
            total, bc, kl, _ = bc_objective(agent, reference, tb, args.kl_coef)
            opt.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            opt.step()
            steps += 1
            for k, v in (("total", total), ("bc", bc), ("kl", kl)):
                tot[k] += float(v.detach())
            nb += 1
            if args.max_steps and steps >= args.max_steps:
                break
        train_m = {k: round(v / max(nb, 1), 6) for k, v in tot.items()}
        val = evaluate_rows(agent.eval(), reference, data, eval_rows, w, args.kl_coef, device=args.device)
        agent.train()
        history.append({"epoch": epoch, "train": train_m, "val": val, "seconds": round(time.time() - t0, 1)})
        improved = val[args.select] < best["val"][args.select] - 1e-6
        if improved:
            best = {"epoch": epoch, "val": val, "state": copy.deepcopy(agent.state_dict())}
            bad = 0
        else:
            bad += 1
        print(f"[bc] epoch {epoch}: train {train_m} | held-out {val}{' *' if improved else ''} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if bad >= args.patience or (args.max_steps and steps >= args.max_steps):
            break
    agent.load_state_dict(best["state"])
    agent.eval()
    report = {"schema": "human_bc_train_v1", "source_checkpoint": str(Path(args.model).resolve()),
              "shards": [{"file": str(Path(f).resolve()), "sha256": _sha256(f)} for f in data.files],
              "positions": {"train": int(len(tr_rows)), "held_out": int(len(va_rows))},
              "games": {"train": int(len(np.unique(data.game_keys()[~held]))),
                        "held_out": int(len(np.unique(data.game_keys()[held])))},
              "environment_version": data.meta.get("phase1_environment_version"),
              "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                           if k not in ("data", "out", "model", "func")},
              "best_epoch": best["epoch"], "start": start, "best": best["val"], "history": history,
              "selected_on": "held-out games" if len(va_rows) else "training positions (no held-out game)"}
    if best["epoch"] == 0:
        print("[bc] no epoch improved the held-out objective: the saved checkpoint equals the source", flush=True)
    out = Path(args.out)
    if not args.dry_run:
        meta = {k: report[k] for k in ("schema", "source_checkpoint", "shards", "positions", "games", "settings",
                                       "best_epoch", "start", "best")}
        dst = save_finetuned(agent, Path(args.model), out, meta)
        report["checkpoint"] = str(dst)
        (out / "train_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"[bc] saved {dst} (best epoch {best['epoch']})", flush=True)
    return report


def parse_train_args(argv=None):
    p = argparse.ArgumentParser(prog="human_bc.py train",
                                description="Supervised fine-tune of a checkpoint on human moves (behaviour cloning)")
    p.add_argument("--data", nargs="+", required=True, help="shard folders (tools/human_recover.py output)")
    p.add_argument("--model", type=Path, default=REPO_ROOT / "runs/init/coach_s11_1500k/model_checkpoint_1500000.cleanrl_model",
                   help="checkpoint to fine-tune (default: coach_s11_1500k, the live bot's model)")
    p.add_argument("--out", type=Path, required=True, help="output folder (under runs/: git-ignored)")
    p.add_argument("--weighting", choices=WEIGHTINGS, default="sigmoid")
    p.add_argument("--elo-center", type=float, default=1200.0)
    p.add_argument("--elo-scale", type=float, default=200.0)
    p.add_argument("--temperature", type=float, default=200.0)
    p.add_argument("--loss-factor", type=float, default=0.5)
    p.add_argument("--held-out", type=float, default=0.2, help="fraction of games held out for early stopping")
    p.add_argument("--split-salt", type=int, default=0)
    p.add_argument("--kl-coef", type=float, default=0.5,
                   help="weight of KL(start policy || policy) on the human positions, against forgetting (0: off)")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=3, help="stop after this many epochs without improvement")
    p.add_argument("--select", choices=("total", "bc"), default="total",
                   help="held-out quantity that picks the best epoch (total = bc + kl_coef * kl)")
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (0: no limit; smoke tests)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dry-run", action="store_true", help="train and report, save nothing")
    args = p.parse_args(argv)
    out = args.out.resolve()
    if REPO_ROOT in out.parents and (REPO_ROOT / "runs") not in out.parents:
        p.error("--out inside the repository must be under runs/ (git-ignored)")
    return args


def train_main(argv=None):
    return train(parse_train_args(argv))


# --- report ---------------------------------------------------------------------------------------------------------

def dataset_report(data: HumanData, w: np.ndarray, held: np.ndarray, edges=DEFAULT_BUCKETS) -> dict:
    keys = data.game_keys()
    b = elo_bucket(data.elo, edges)
    buckets = {}
    for i, name in enumerate(elo_bucket_names(edges)):
        m = b == i
        if m.any():
            buckets[name] = {"positions": int(m.sum()), "games": int(len(np.unique(keys[m]))),
                             "weight": round(float(w[m].sum()), 3)}
    return {"positions": data.n, "games": int(len(np.unique(keys))), "weight_sum": round(float(w.sum()), 3),
            "effective_positions": round(effective_sample_size(w), 1),
            "won_fraction": round(float(data.won.mean()), 4) if data.n else 0.0,
            "held_out": {"positions": int(held.sum()), "games": int(len(np.unique(keys[held])))},
            "elo_buckets": buckets, "environment_version": data.meta.get("phase1_environment_version")}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", nargs="+", required=True, help="folders of human_replay shards (runs/human_bc/...)")
    p.add_argument("--model", type=Path, default=None, help="a checkpoint to score (its .action_interface.json too)")
    p.add_argument("--weighting", choices=WEIGHTINGS, default="sigmoid")
    p.add_argument("--elo-center", type=float, default=1200.0, help="sigmoid: the Elo that gets weight 0.5")
    p.add_argument("--elo-scale", type=float, default=200.0, help="sigmoid: Elo points per e-fold")
    p.add_argument("--temperature", type=float, default=200.0, help="softmax: Elo temperature")
    p.add_argument("--loss-factor", type=float, default=0.5, help="weight multiplier for a player who did not win")
    p.add_argument("--held-out", type=float, default=0.2, help="fraction of games held out (by game)")
    p.add_argument("--split-salt", type=int, default=0)
    p.add_argument("--all-positions", action="store_true", help="score every position, not only held-out games")
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", type=Path, default=None, help="write the report here (aggregates only)")
    return p.parse_args(argv)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "train":
        return train_main(argv[1:])
    args = parse_args(argv)
    data = load_shards(args.data)
    w = elo_weights(data.elo, data.won, args.weighting, center=args.elo_center, scale=args.elo_scale,
                    temperature=args.temperature, loss_factor=args.loss_factor, stored=data.stored_weight)
    held = split_games(data.game_keys(), args.held_out, args.split_salt)
    report = {"weighting": vars(args)["weighting"], "dataset": dataset_report(data, w, held)}
    if args.model is not None:
        rows = np.arange(data.n) if args.all_positions else np.flatnonzero(held)
        if len(rows) == 0:
            raise SystemExit("no positions to score (no held-out game; try --all-positions)")
        agent = load_checkpoint(args.model, data.meta, args.device)
        L, V, T = policy_logits(agent, data, rows, args.device)
        report["model"] = str(args.model)
        report["scored"] = "all positions" if args.all_positions else "held-out games"
        report["metrics"] = bucketed_metrics(L, V, T, w[rows], data.elo[rows])
    text = json.dumps(report, indent=2)
    print(text)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n")
    return report


if __name__ == "__main__":
    main()
