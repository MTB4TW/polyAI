#!/usr/bin/env python
"""Elo-weighted behaviour-cloning dataset from tools/human_replay.py shards, and how well a checkpoint imitates it.

    # dataset only: counts, Elo buckets, effective sample size, held-out split
    .venv/bin/python tools/human_bc.py --data runs/human_bc/latest

    # plus a checkpoint's weighted BC loss and top-1 agreement on the held-out games, by Elo bucket
    .venv/bin/python tools/human_bc.py --data runs/human_bc/latest \
        --model runs/init/coach_s11_1500k/model_checkpoint_1500000.cleanrl_model --json runs/human_bc/coach_s11.json

No training here. The weights are recomputed from each position's `elo` and `won` (--weighting), so the shards do
not need rebuilding to try another scheme. The split holds out whole games (by source and game id), so positions of
one game never sit on both sides. `bc_loss_torch` is the loss a later PPO auxiliary term would use.

The shards are private derived data (they come from Kevin's real games): this tool reads them and prints only
aggregate numbers. Keep its --json output under runs/ (git-ignored) unless it holds nothing but aggregates.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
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


def load_shards(folders: Sequence[str]) -> HumanData:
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
        parts["obs"].append(d["obs"].astype(np.float32))
        parts["chosen"].append(d["chosen"].astype(np.int64))
        parts["game"].append(d["game"].astype(np.int64))
        parts["source"].append(d["source"].astype(np.int64) if "source" in d.files else np.zeros(n, np.int64))
        parts["elo"].append(d["elo"].astype(np.float64))
        parts["won"].append(d["won"].astype(np.int64))
        parts["weight"].append(d["weight"].astype(np.float64) if "weight" in d.files else np.ones(n))
        parts["count"].append(np.diff(d["legal_start"]).astype(np.int64))
        parts["ids"].append(d["ids"].astype(np.int64))
        parts["feats"].append(d["feats"].astype(np.float32))
        parts["teacher"].append(d["teacher"].astype(np.float32))
    cat = {k: np.concatenate(v) for k, v in parts.items()}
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
    for i, r in enumerate(rows):
        s, c = data.start[r], data.count[r]
        ids[i, :c] = data.ids[s:s + c]
        valid[i, :c] = True
        feats[i, :c] = data.feats[s:s + c]
        teacher[i, :c] = data.teacher[s:s + c]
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
