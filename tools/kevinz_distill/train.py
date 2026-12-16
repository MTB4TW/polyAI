#!/usr/bin/env python
"""Fit our combat network to kevinz917's champion: its move distribution over our legal actions, its value.

    python tools/kevinz_distill/train.py --data runs/distill_data/selfplay --out runs/distill/d332k \
        --interface runs/league4m/combat_pcritic_t1_league_swap_4m.cleanrl_model --network-arch spatial_resnet_composed

Policy loss: the cross-entropy of our policy against the teacher's distribution renormalised over the legal
actions we can express (equal to KL(teacher || ours) up to the teacher's entropy), each position weighted by the
share of the teacher's mass we can express. Value loss: the actor's own critic head and (if the data has privileged
observations) a privileged critic regress on  --value-mix * teacher value + (1 - --value-mix) * outcome  (both about
-1..1 from the mover's side; --value-mix defaults to 0.5), times --value-scale. The policy's network is ours (the interface checkpoint's
environment version, any --network-arch); its weights start fresh, or from --init-from.

Writes X.cleanrl_model, X.cleanrl_model.action_interface.json (the interface checkpoint's sidecar, with this
network and a "distillation" record) and X.cleanrl_model.privileged_critic.pt, plus X.train.json with the held-out
metrics per epoch. Held out: 5% of the games (by game id), never trained on.

The same trainer distils one of OUR checkpoints (tools/policy_distill/generate.py shards, e.g. coach-v1 s11; see
docs/policy-distill.md). Opt-in flags for that (the defaults keep the kevinz recipe unchanged):
  --network-arch          any architecture agent_factory.make_agent builds (checked there, not by a fixed list)
  --value-norm-from P     standardise the value loss by the return statistics (PopArt mean/std) in the privileged-
                          critic file P: MSE((v - target) / std), for value targets in return units
  --copy-privileged-critic P  (with --no-priv-critic) copy P byte for byte as X.cleanrl_model.privileged_critic.pt
  --ema-decay F           keep an exponential moving average of the weights; at each checkpoint the EMA weights are
                          written when their held-out KL is lower (the history records both)
  --interface-env         set the interface checkpoint's wrapper settings (unit status, polybots extra, extra action
                          families; POLYVISION_COMBAT_MODE=1) before building the network; automatic for shards whose
                          meta says "interface_env": "checkpoint" (tools/policy_distill)
For tools/policy_distill data (return-unit values) --value-mix defaults to 1.0, other values are refused, and
--value-norm-from is required with a value loss (resolve_value_args); shards from two teachers, two runs of one
worker or two runs of one game id are refused (check_policy_distill_shard).
  --feats-dtype float32   keep the legal-action features in float32 (default float16, as before)
Positions carrying an `opponent` code (tools/policy_distill) also get held-out top-1 agreement per opponent.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DISTILL_VERSION = "kevinz_distill_v1"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", nargs="+", required=True, help="folders of generate.py shards")
    p.add_argument("--out", type=Path, required=True, help="X: writes X.cleanrl_model and its sidecar files")
    p.add_argument("--interface", type=Path, required=True, help="the checkpoint whose interface the data was encoded with")
    p.add_argument("--network-arch", default="spatial_resnet_composed",
                   help="any architecture agent_factory.make_agent builds (an unknown name is refused there)")
    p.add_argument("--init-from", type=Path, default=None, help="start from these weights (same architecture)")
    p.add_argument("--epochs", type=float, default=6.0)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--value-mix", type=float, default=None,
                   help="weight of the teacher's value against the outcome (default 0.5 for kevinz data; "
                        "tools/policy_distill data: 1.0, the only value allowed, see resolve_value_args)")
    p.add_argument("--value-scale", type=float, default=1.0, help="value targets in units of the RL returns")
    p.add_argument("--min-expressed", type=float, default=0.2, help="drop positions where we can express less mass")
    p.add_argument("--student-weight", type=float, default=1.0, help="loss weight of student-seat (DAgger) positions")
    p.add_argument("--no-priv-critic", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--eval-every", type=float, default=0.5, help="epochs between held-out evaluations")
    p.add_argument("--max-positions", type=int, default=0, help="use at most this many positions (0: all)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--value-norm-from", type=Path, default=None,
                   help="privileged-critic file whose return_mean/return_sq_mean standardise the value loss")
    p.add_argument("--copy-privileged-critic", type=Path, default=None,
                   help="with --no-priv-critic: copy this privileged-critic file next to the checkpoint")
    p.add_argument("--ema-decay", type=float, default=0.0, help="EMA of the weights (0: off)")
    p.add_argument("--interface-env", action="store_true",
                   help="set the interface checkpoint's wrapper settings before building the network")
    p.add_argument("--feats-dtype", choices=["float16", "float32"], default="float16",
                   help="in-memory dtype of the legal-action features (float16, the default, rounds them by up to "
                        "~5e-4; float32 keeps exactly what the teacher saw, at twice the memory)")
    args = p.parse_args(argv)
    if args.copy_privileged_critic is not None and not args.no_priv_critic:
        p.error("--copy-privileged-critic needs --no-priv-critic (the copied critic replaces the distilled one)")
    if not 0.0 <= args.ema_decay < 1.0:
        p.error("--ema-decay must be in [0, 1)")
    return args


# --- data ------------------------------------------------------------------------------------------------------------

class CSR:
    """Rows of a mostly-zero float matrix (our observations are ~3% non-zero)."""

    def __init__(self, dim: int):
        self.dim, self.parts, self.indptr, self.indices, self.values = dim, [], None, None, None

    def add(self, dense: np.ndarray):
        r, c = np.nonzero(dense)
        self.parts.append((np.bincount(r, minlength=len(dense)), c.astype(np.int16), dense[r, c].astype(np.float32)))

    def finish(self):
        counts = np.concatenate([p[0] for p in self.parts])
        self.indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.indices = np.concatenate([p[1] for p in self.parts])
        self.values = np.concatenate([p[2] for p in self.parts])
        self.parts = []

    def dense(self, rows: np.ndarray) -> np.ndarray:
        out = np.zeros((len(rows), self.dim), np.float32)
        starts, ends = self.indptr[rows], self.indptr[rows + 1]
        n = ends - starts
        take = np.repeat(starts - np.concatenate([[0], np.cumsum(n)[:-1]]), n) + np.arange(n.sum())
        out[np.repeat(np.arange(len(rows)), n), self.indices[take]] = self.values[take]
        return out


def check_policy_distill_shard(path, meta: dict, first: dict, games: np.ndarray, runs_of_writer: dict,
                               run_of_game: dict):
    """tools/policy_distill shards only: one teacher across all files; one generator run per (folder, worker) (stale
    shards of an earlier run left in the folder are refused); and each game id (map seed) from one run only (a
    rerun into the same folder, or seed ranges of two rounds that overlap, would otherwise duplicate or merge games).
    Shards written before `run_id` existed fall back to (folder, worker) as their run."""
    if meta.get("teacher_sha256") != first.get("teacher_sha256"):
        raise SystemExit(f"{path}: teacher {meta.get('teacher_sha256')} differs from {first.get('teacher_sha256')} "
                         "(labels from two teachers)")
    writer = (str(Path(path).parent.resolve()), meta.get("worker"))
    run = meta.get("run_id") or "%s#w%s" % writer
    if runs_of_writer.setdefault(writer, run) != run:
        raise SystemExit(f"{path}: worker {meta.get('worker')} in {writer[0]} holds shards of two generator runs "
                         f"({runs_of_writer[writer]} and {run}): stale shards from an earlier run")
    for g in np.unique(games).tolist():
        if run_of_game.setdefault(int(g), run) != run:
            raise SystemExit(f"{path}: game {g} also comes from run {run_of_game[int(g)]} (duplicated or overlapping "
                             "map seeds across runs)")


class Data:
    def __init__(self, folders, max_positions=0, feats_dtype="float16"):
        files = sorted(f for d in folders for f in glob.glob(str(Path(d) / "*.npz")))
        if not files:
            raise SystemExit(f"no shards in {folders}")
        self.meta = json.loads(str(np.load(files[0])["meta"]))
        dim = None
        scal = {k: [] for k in ("value", "unexpressed", "outcome", "seat", "role", "turn", "game", "chosen")}
        leg = {"ids": [], "feats": [], "teacher": [], "count": []}
        self.obs = self.priv = None
        have_priv = True
        opponents, have_opponent = [], True
        n = 0
        ours = self.meta.get("interface_env") == "checkpoint"
        runs_of_writer, run_of_game = {}, {}
        for f in files:
            d = np.load(f)
            meta = json.loads(str(d["meta"]))
            if meta.get("phase1_environment_version") != self.meta.get("phase1_environment_version"):
                raise SystemExit(f"{f}: encoded with {meta.get('phase1_environment_version')}, not "
                                 f"{self.meta.get('phase1_environment_version')}")
            if ours:
                check_policy_distill_shard(f, meta, self.meta, d["game"], runs_of_writer, run_of_game)
            if dim is None:
                dim = d["obs"].shape[1]
                self.obs = CSR(dim)
                self.priv = CSR(dim)
            self.obs.add(d["obs"])
            have_priv = have_priv and "priv" in d.files
            if have_priv:
                self.priv.add(d["priv"])
            for k in scal:
                scal[k].append(d[k])
            have_opponent = have_opponent and "opponent" in d.files
            if have_opponent:
                opponents.append(d["opponent"].astype(np.int64))
            leg["ids"].append(d["ids"])
            leg["feats"].append(d["feats"].astype(feats_dtype))
            leg["teacher"].append(d["teacher"])
            leg["count"].append(np.diff(d["legal_start"]))
            n += len(d["obs"])
            if max_positions and n >= max_positions:
                break
        self.obs.finish()
        if have_priv:
            self.priv.finish()
        else:
            self.priv = None
        for k, v in scal.items():
            setattr(self, k, np.concatenate(v))
        # tools/policy_distill shards: the opponent code of each position (None for kevinz data)
        self.opponent = np.concatenate(opponents) if have_opponent and opponents else None
        self.ids = np.concatenate(leg["ids"])
        self.feats = np.concatenate(leg["feats"])
        self.teacher = np.concatenate(leg["teacher"])
        self.count = np.concatenate(leg["count"]).astype(np.int64)
        self.start = np.concatenate([[0], np.cumsum(self.count)])[:-1]
        self.files = files
        self.n = len(self.value)
        self.dim = dim
        # the teacher's mass on actions we can express (the data stores it per slot, unnormalised)
        self.expressed = np.add.reduceat(self.teacher, self.start) if self.n else np.zeros(0)

    def batch(self, rows, torch, device):
        k = int(self.count[rows].max())
        b = len(rows)
        ids = np.zeros((b, k), np.int64)
        valid = np.zeros((b, k), bool)
        feats = np.zeros((b, k, self.feats.shape[1]), np.float32)
        teach = np.zeros((b, k), np.float32)
        for i, r in enumerate(rows):
            s, c = self.start[r], self.count[r]
            ids[i, :c] = self.ids[s:s + c]
            valid[i, :c] = True
            feats[i, :c] = self.feats[s:s + c]
            teach[i, :c] = self.teacher[s:s + c]
        t = lambda a, dt=None: torch.as_tensor(a, dtype=dt).to(device)
        out = SimpleNamespace(obs=t(self.obs.dense(rows)), ids=t(ids), valid=t(valid), feats=t(feats),
                              teacher=t(teach), value=t(self.value[rows]), outcome=t(self.outcome[rows].astype(np.float32)),
                              role=t(self.role[rows].astype(np.int64)), expressed=t(self.expressed[rows].astype(np.float32)))
        out.priv = t(self.priv.dense(rows)) if self.priv is not None else None
        return out


# --- training ------------------------------------------------------------------------------------------------------

def check_agent_interface(agent, arch: str):
    """train.py needs get_action_and_value(..., selected_slot=, return_distribution=True) (value fifth, a
    distribution with .logits sixth) and get_action_distribution(...): refuse an architecture without them up front."""
    import inspect

    missing = []
    gav = getattr(agent, "get_action_and_value", None)
    if gav is None or "return_distribution" not in inspect.signature(gav).parameters:
        missing.append("get_action_and_value(..., return_distribution=True)")
    if not callable(getattr(agent, "get_action_distribution", None)):
        missing.append("get_action_distribution(...)")
    if missing:
        raise SystemExit(f"--network-arch {arch}: the network lacks {', '.join(missing)} (needed by train.py)")


def resolve_value_args(args, data_meta: dict):
    """The value target's defaults by data kind. kevinz data: --value-mix 0.5 (unchanged). tools/policy_distill
    data: the teacher value is in return units (about -50..+90) while outcomes are +-1, so the only coherent target
    is the teacher value (--value-mix 1.0, the default there; anything else is refused), and with a value loss
    (--value-coef > 0) the loss must be standardised (--value-norm-from), else MSE ~ 10^2-10^3 swamps the policy CE."""
    ours = data_meta.get("interface_env") == "checkpoint"
    if not ours:
        if args.value_mix is None:
            args.value_mix = 0.5
        return args
    if args.value_mix is None:
        args.value_mix = 1.0
    if args.value_mix != 1.0:
        raise SystemExit(f"--value-mix {args.value_mix}: tools/policy_distill values are in return units and "
                         "outcomes are +-1; use --value-mix 1.0 (the default for this data)")
    if args.value_coef > 0 and args.value_norm_from is None:
        raise SystemExit("tools/policy_distill data has value targets in return units: pass --value-norm-from "
                         "TEACHER.cleanrl_model.privileged_critic.pt (or --value-coef 0)")
    return args


def make_networks(args, meta, torch):
    import gymnasium as gym
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.init_from import rules_of_version

    os.environ["POLYVISION_RULES"] = rules_of_version(str(meta["phase1_environment_version"]))
    if getattr(args, "interface_env", False):
        from pol_env.Tribes.py.polybots_env import use_checkpoint_interface

        os.environ.setdefault("POLYVISION_COMBAT_MODE", "1")
        use_checkpoint_interface(meta, source="interface checkpoint")
    adapter = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (int(meta["observation_dim"]),), np.float32),
        single_action_space=gym.spaces.Discrete(int(meta["action_space_n"])))
    try:
        agent = make_agent(adapter, network_arch=args.network_arch, actor_mode=meta["actor_mode"],
                           max_legal_actions=int(meta["max_legal_actions"]),
                           legal_action_feature_dim=int(meta["legal_action_feature_dim"]))
    except ValueError as e:
        raise SystemExit(f"--network-arch {args.network_arch}: {e}")
    check_agent_interface(agent, args.network_arch)
    if args.init_from is not None:
        agent.load_state_dict(torch.load(args.init_from, map_location="cpu", weights_only=True))
    critic = None
    if not args.no_priv_critic:
        from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic
        critic = PrivilegedCritic(int(meta["observation_dim"]), value_norm=False)
    return agent, critic


def losses(agent, critic, b, args, torch):
    F = torch.nn.functional
    # The trainers' interface (any architecture): for the spatial ResNets this is exactly encode_state +
    # _distribution + critic(combined), the arithmetic this function used before (tools/tests/test_policy_distill).
    zeros = torch.zeros(b.ids.shape[0], dtype=torch.long, device=b.ids.device)
    _, _, _, _, v, dist = agent.get_action_and_value(b.obs, legal_global_ids=b.ids, legal_action_valid_mask=b.valid,
                                                     legal_action_features=b.feats, selected_slot=zeros,
                                                     return_distribution=True)
    v = v.view(-1)
    logp = torch.log_softmax(dist.logits, dim=-1)
    q = b.teacher / b.teacher.sum(-1, keepdim=True).clamp_min(1e-8)
    ce = -(q * torch.where(b.valid, logp, torch.zeros_like(logp))).sum(-1)
    ent_q = -(q * torch.log(q.clamp_min(1e-12))).sum(-1)
    w = b.expressed * torch.where(b.role == 1, args.student_weight, 1.0)
    target = args.value_scale * (args.value_mix * b.value + (1 - args.value_mix) * b.outcome)
    norm = getattr(args, "value_norm", None)  # (mean, std) from --value-norm-from: the loss in standardised units
    value_mse = F.mse_loss(v, target) if norm is None else F.mse_loss((v - target) / norm[1], torch.zeros_like(v))
    out = {"ce": (w * ce).sum() / w.sum(), "kl": (w * (ce - ent_q)).sum() / w.sum(),
           "value_mse": value_mse,
           "top1": ((dist.logits.argmax(-1) == q.argmax(-1)).float() * w).sum() / w.sum(),
           "value_sign": ((v * b.outcome > 0).float()[b.outcome != 0]).mean() if bool((b.outcome != 0).any()) else v.new_zeros(()),
           "teacher_value_sign": ((b.value * b.outcome > 0).float()[b.outcome != 0]).mean() if bool((b.outcome != 0).any()) else v.new_zeros(())}
    total = out["ce"] + args.value_coef * out["value_mse"]
    if critic is not None and b.priv is not None:
        pv = critic(b.priv).view(-1)
        out["priv_value_mse"] = (F.mse_loss(pv, target) if norm is None
                                 else F.mse_loss((pv - target) / norm[1], torch.zeros_like(pv)))
        total = total + args.value_coef * out["priv_value_mse"]
    out["total"] = total
    return out


def stable_held_out(games: np.ndarray, share: float = 0.05) -> np.ndarray:
    """The games held out by id alone (about `share` of them): a hash of each id, not the run's rng. Possibly none
    for a small set: there is no fallback, so a game is held out in every data set that contains it or in none."""
    games = np.asarray(games, np.int64)
    h = (games.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    held = games[(h % np.uint64(10_000)).astype(np.int64) < int(round(share * 10_000))]
    return held


def held_out_missing(data, train_rows, held_rows) -> dict:
    """Roles (and opponent codes, when the data has them) present in training but absent from the held-out rows."""
    out = {}
    role_name = {0: "teacher", 1: "student"}
    roles = sorted(set(data.role[train_rows].tolist()) - set(data.role[held_rows].tolist()))
    if roles:
        out["roles"] = [role_name.get(int(r), str(int(r))) for r in roles]
    if data.opponent is not None:
        names = {int(v): k for k, v in (data.meta.get("opponent_codes") or {}).items()}
        opps = sorted(set(data.opponent[train_rows].tolist()) - set(data.opponent[held_rows].tolist()))
        if opps:
            out["opponents"] = [names.get(int(o), str(int(o))) for o in opps]
    return out


def evaluate(agent, critic, data, rows, args, torch, device):
    agent.eval()
    if critic is not None:
        critic.eval()
    sums, n = {}, 0
    with torch.no_grad():
        for i in range(0, len(rows), 1024):
            r = rows[i:i + 1024]
            out = losses(agent, critic, data.batch(r, torch, device), args, torch)
            for k, v in out.items():
                sums[k] = sums.get(k, 0.0) + float(v) * len(r)
            n += len(r)
    agent.train()
    if critic is not None:
        critic.train()
    return {k: round(v / max(1, n), 5) for k, v in sums.items()}


def row_top1(agent, data, rows, torch, device) -> np.ndarray:
    """Per held-out row: 1 when the student's highest logit is the teacher's most likely slot."""
    agent.eval()
    hits = []
    with torch.no_grad():
        for i in range(0, len(rows), 1024):
            b = data.batch(rows[i:i + 1024], torch, device)
            dist = agent.get_action_distribution(b.obs, legal_global_ids=b.ids, legal_action_valid_mask=b.valid,
                                                 legal_action_features=b.feats)
            hits.append((dist.logits.argmax(-1) == b.teacher.argmax(-1)).cpu().numpy())
    agent.train()
    return np.concatenate(hits) if hits else np.zeros(0, bool)


def top1_by_group(agent, data, rows, torch, device) -> dict:
    """Held-out top-1 agreement by opponent code (tools/policy_distill shards) and by role; {} without codes."""
    if data.opponent is None or len(rows) == 0:
        return {}
    hits = row_top1(agent, data, rows, torch, device)
    names = {int(v): k for k, v in (data.meta.get("opponent_codes") or {}).items()}
    out = {"by_opponent": {}, "by_role": {}}
    for code in np.unique(data.opponent[rows]):
        m = data.opponent[rows] == code
        out["by_opponent"][names.get(int(code), str(int(code)))] = {"positions": int(m.sum()),
                                                                    "top1": round(float(hits[m].mean()), 5)}
    for role in np.unique(data.role[rows]):
        m = data.role[rows] == role
        out["by_role"]["student" if int(role) == 1 else "teacher"] = {"positions": int(m.sum()),
                                                                     "top1": round(float(hits[m].mean()), 5)}
    return out


def value_norm_from(path: Path, torch) -> tuple:
    """(mean, std) of the returns from a privileged-critic file's PopArt statistics (std floored at 1, as the
    critic's own value_norm_min_std)."""
    state = torch.load(path, map_location="cpu")
    if "return_mean" not in state or "return_sq_mean" not in state:
        raise SystemExit(f"{path} has no return statistics (return_mean, return_sq_mean)")
    mean = float(state["return_mean"])
    std = max(1.0, math.sqrt(max(0.0, float(state["return_sq_mean"]) - mean * mean)))
    return mean, std


def ema_decay_at(decay: float, step: int) -> float:
    """The EMA decay at optimizer step `step` (1-based): min(decay, (1 + step) / (10 + step)), so the average does
    not keep most of its weight on the random initialisation in short runs (at decay 0.999 over 374 steps a plain EMA
    still holds ~0.69 of it)."""
    return min(float(decay), (1.0 + step) / (10.0 + step))


def ema_update(ema, agent, decay: float, torch):
    with torch.no_grad():
        for pe_, p in zip(ema.parameters(), agent.parameters()):
            pe_.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
        for be, b in zip(ema.buffers(), agent.buffers()):
            be.copy_(b)


def file_sha256(path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def held_out_of(history: list, weights: str):
    """The last held-out metrics of the weights actually written (EMA: its metrics, the raw ones under "raw")."""
    if not history:
        return None
    last = history[-1]
    if weights == "ema" and "ema" in last:
        raw = {k: v for k, v in last.items() if k not in ("ema", "step", "epoch")}
        return {**{k: last[k] for k in ("step", "epoch") if k in last}, **last["ema"], "raw": raw}
    return last


# sidecar entries that describe the interface checkpoint's own training, not the distilled network
_OWN_TRAINING_KEYS = ("resumed_from", "training_async_update", "training_legal_padding")


def write_checkpoint(path: Path, agent, critic, meta_src: dict, args, data: Data, history: list, torch,
                     weights: str = "raw"):
    path.parent.mkdir(parents=True, exist_ok=True)
    model = Path(str(path) + ".cleanrl_model")
    torch.save(agent.state_dict(), model)
    side = {k: v for k, v in meta_src.items() if k not in ("init_from", "privileged_critic_init", "training_teacher")}
    ours = data.meta.get("interface_env") == "checkpoint"  # tools/policy_distill data (a checkpoint of ours teaches)
    if ours:
        for k in _OWN_TRAINING_KEYS:
            side.pop(k, None)
    side["network_arch"] = args.network_arch
    side["distillation"] = {
        "version": DISTILL_VERSION, "teacher": data.meta.get("teacher"), "teacher_path": data.meta.get("teacher_path"),
        "teacher_credit": data.meta.get("teacher_credit",
                                        "kevinz917/superhuman-polytopia-bot (Apache-2.0), champion weights"),
        "data": [str(d) for d in args.data], "positions": int(data.n), "epochs": args.epochs, "lr": args.lr,
        "value_mix": args.value_mix, "value_scale": args.value_scale, "init_from": str(args.init_from or ""),
        "held_out": held_out_of(history, weights)}
    if ours:
        side["distillation"].update({"teacher_sha256": data.meta.get("teacher_sha256"), "weights": weights,
                                     "network_arch": args.network_arch, "value_coef": args.value_coef,
                                     "value_norm_from": str(args.value_norm_from or ""),
                                     "ema_decay": args.ema_decay, "label": "diagnostic distillation",
                                     "held_out_note": ("raw/EMA chosen by KL on this held-out set: its metrics are "
                                                       "slightly optimistic" if args.ema_decay > 0 else "")})
    if args.copy_privileged_critic is not None:
        import shutil

        shutil.copyfile(args.copy_privileged_critic, str(model) + ".privileged_critic.pt")
        side["privileged_critic"] = meta_src.get("privileged_critic", "privileged_critic_v2")
        side["privileged_critic_init"] = "copied:" + file_sha256(args.copy_privileged_critic)
    elif critic is not None:
        torch.save(critic.state_dict(), str(model) + ".privileged_critic.pt")
        side["privileged_critic"] = meta_src.get("privileged_critic", "privileged_critic_v2")
        side["privileged_critic_init"] = "distilled"
    else:
        side.pop("privileged_critic", None)
    Path(str(model) + ".action_interface.json").write_text(json.dumps(side, indent=2, sort_keys=True) + "\n")
    return model


def main(argv=None):
    args = parse_args(argv)
    import torch

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata

    meta_src = read_checkpoint_metadata(str(args.interface))
    t0 = time.time()
    data = Data(args.data, args.max_positions, args.feats_dtype)
    resolve_value_args(args, data.meta)
    from pol_env.Tribes.py.polybots_env import tribes_base_version

    if (tribes_base_version(data.meta.get("phase1_environment_version", ""))
            != tribes_base_version(meta_src["phase1_environment_version"])):
        raise SystemExit("the data was encoded with another interface than --interface")
    # the checkpoint is labelled with the engine its data came from (their engine: the kevinz marker), so loaders
    # treat it as they treat any checkpoint trained there (polybots_env.checkpoint_origin)
    meta_src = dict(meta_src, phase1_environment_version=data.meta["phase1_environment_version"])
    print(json.dumps({"event": "data", "positions": data.n, "files": len(data.files), "seconds": round(time.time() - t0, 1),
                      "student_positions": int((data.role == 1).sum()), "expressed_mean": round(float(data.expressed.mean()), 4)}),
          flush=True)
    games = np.unique(data.game)
    if data.meta.get("interface_env") == "checkpoint":
        # tools/policy_distill: game ids are map seeds, unique across rounds, so the held-out games are a fixed
        # function of the id (stable when a later round adds data: no game trained on earlier is held out later)
        held = set(stable_held_out(games).tolist())
    else:
        held = set(rng.choice(games, size=max(1, len(games) // 20), replace=False).tolist())
    is_held = np.isin(data.game, list(held))
    keep = data.expressed >= args.min_expressed
    train_rows = np.flatnonzero(~is_held & keep)
    held_rows = np.flatnonzero(is_held & keep)
    missing = held_out_missing(data, train_rows, held_rows)
    if missing:
        print(json.dumps({"event": "warning", "held_out_missing": missing,
                          "note": "groups with training positions but none held out: their agreement is unmeasured"}),
              flush=True)
    args.interface_env = bool(args.interface_env or data.meta.get("interface_env") == "checkpoint")
    args.value_norm = value_norm_from(args.value_norm_from, torch) if args.value_norm_from is not None else None
    if data.priv is None and not args.no_priv_critic:
        print("[DISTILL] the data has no privileged observations: no privileged critic")
        args.no_priv_critic = True
    device = torch.device(args.device)
    agent, critic = make_networks(args, meta_src, torch)
    agent.to(device)
    params = list(agent.parameters())
    if critic is not None:
        critic.to(device)
        params += list(critic.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    ema = None
    if args.ema_decay > 0:
        import copy

        ema = copy.deepcopy(agent)
        for p in ema.parameters():
            p.requires_grad_(False)

    def chosen():
        """The weights to write: the EMA's when its last held-out KL is lower than the raw weights'."""
        last = history[-1] if history else {}
        if ema is not None and "ema" in last and last["ema"].get("kl", math.inf) < last.get("kl", math.inf):
            return ema, "ema"
        return agent, "raw"

    steps = int(math.ceil(args.epochs * len(train_rows) / args.batch_size))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    eval_every = max(1, int(args.eval_every * len(train_rows) / args.batch_size))
    print(json.dumps({"event": "start", "train": len(train_rows), "held_out": len(held_rows), "steps": steps,
                      "params": sum(p.numel() for p in agent.parameters()), "arch": args.network_arch}), flush=True)
    history = [{"step": 0, **evaluate(agent, critic, data, held_rows, args, torch, device)}]
    print(json.dumps({"event": "eval", **history[-1]}), flush=True)
    order = rng.permutation(train_rows)
    at, run = 0, {}
    started = time.time()
    for step in range(1, steps + 1):
        if at + args.batch_size > len(order):
            order, at = rng.permutation(train_rows), 0
        rows = order[at:at + args.batch_size]
        at += args.batch_size
        out = losses(agent, critic, data.batch(rows, torch, device), args, torch)
        opt.zero_grad(set_to_none=True)
        out["total"].backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if ema is not None:
            ema_update(ema, agent, ema_decay_at(args.ema_decay, step), torch)
        for k, v in out.items():
            run[k] = run.get(k, 0.0) + float(v.detach())
        if step % 200 == 0:
            print(json.dumps({"event": "train", "step": step, "epoch": round(step * args.batch_size / len(train_rows), 3),
                              "samples_per_s": round(step * args.batch_size / (time.time() - started), 1),
                              **{k: round(v / 200, 4) for k, v in run.items()}}), flush=True)
            run = {}
        if step % eval_every == 0 or step == steps:
            history.append({"step": step, "epoch": round(step * args.batch_size / len(train_rows), 3),
                            **evaluate(agent, critic, data, held_rows, args, torch, device)})
            if ema is not None:
                history[-1]["ema"] = evaluate(ema, critic, data, held_rows, args, torch, device)
            print(json.dumps({"event": "eval", **history[-1]}), flush=True)
            net, weights = chosen()
            write_checkpoint(args.out, net.cpu(), critic.cpu() if critic is not None else None, meta_src, args,
                             data, history, torch, weights)
            net.to(device)
            agent.to(device)
            if critic is not None:
                critic.to(device)
    net, weights = chosen()
    net.to(device)
    groups = top1_by_group(net, data, held_rows, torch, device)
    if groups:
        print(json.dumps({"event": "held_out_top1", "weights": weights, **groups}), flush=True)
    model = write_checkpoint(args.out, net.cpu(), critic.cpu() if critic is not None else None, meta_src, args, data,
                             history, torch, weights)
    extra = {"weights": weights, "held_out_top1_groups": groups} if (groups or ema is not None) else {}
    if missing:
        extra["held_out_missing"] = missing
    Path(str(args.out) + ".train.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(args).items()}, "positions": data.n, "train": len(train_rows),
         "held_out": len(held_rows), "history": history, "seconds": round(time.time() - started, 1), **extra},
        indent=2) + "\n")
    print(f"wrote {model}")


if __name__ == "__main__":
    main()
