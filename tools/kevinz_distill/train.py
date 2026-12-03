#!/usr/bin/env python
"""Fit our combat network to kevinz917's champion: its move distribution over our legal actions, its value.

    python tools/kevinz_distill/train.py --data runs/distill_data/selfplay --out runs/distill/d332k \
        --interface runs/league4m/combat_pcritic_t1_league_swap_4m.cleanrl_model --network-arch spatial_resnet_composed

Policy loss: the cross-entropy of our policy against the teacher's distribution renormalised over the legal
actions we can express (equal to KL(teacher || ours) up to the teacher's entropy), each position weighted by the
share of the teacher's mass we can express. Value loss: the actor's own critic head and (if the data has privileged
observations) a privileged critic regress on  --value-mix * teacher value + (1 - --value-mix) * outcome  (both about
-1..1 from the mover's side), times --value-scale. The policy's network is ours (the interface checkpoint's
environment version, any --network-arch); its weights start fresh, or from --init-from.

Writes X.cleanrl_model, X.cleanrl_model.action_interface.json (the interface checkpoint's sidecar, with this
network and a "distillation" record) and X.cleanrl_model.privileged_critic.pt, plus X.train.json with the held-out
metrics per epoch. Held out: 5% of the games (by game id), never trained on.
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
                   choices=["spatial_resnet_composed", "spatial_resnet_composed_wide", "spatial_resnet_local"])
    p.add_argument("--init-from", type=Path, default=None, help="start from these weights (same architecture)")
    p.add_argument("--epochs", type=float, default=6.0)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--value-mix", type=float, default=0.5, help="weight of the teacher's value against the outcome")
    p.add_argument("--value-scale", type=float, default=1.0, help="value targets in units of the RL returns")
    p.add_argument("--min-expressed", type=float, default=0.2, help="drop positions where we can express less mass")
    p.add_argument("--student-weight", type=float, default=1.0, help="loss weight of student-seat (DAgger) positions")
    p.add_argument("--no-priv-critic", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--eval-every", type=float, default=0.5, help="epochs between held-out evaluations")
    p.add_argument("--max-positions", type=int, default=0, help="use at most this many positions (0: all)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--disagree-only", action="store_true",
                   help="expert iteration: train only on positions where the teacher's move differs from the "
                        "--init-from network's argmax, plus --anchor-frac agreeing positions")
    p.add_argument("--anchor-frac", type=float, default=0.2, help="with --disagree-only: share of agreeing anchors")
    p.add_argument("--macro-only", default="",
                   help="targeted learning (mission phase 3 #3): comma list of action families (TRAIN, RESEARCH_TECH, "
                        "...): the teacher's cross-entropy counts only at positions where the teacher's move or the "
                        "--init-from network's argmax is in one of them; --anchor-kl keeps every other decision")
    p.add_argument("--anchor-kl", type=float, default=0.0,
                   help="weight of KL(init || student) over the legal slots of every position (a frozen copy of "
                        "--init-from): the student stays the initial policy where the teacher's loss does not reach")
    return p.parse_args(argv)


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


class Data:
    def __init__(self, folders, max_positions=0):
        files = sorted(f for d in folders for f in glob.glob(str(Path(d) / "*.npz")))
        if not files:
            raise SystemExit(f"no shards in {folders}")
        self.meta = json.loads(str(np.load(files[0])["meta"]))
        dim = None
        scal = {k: [] for k in ("value", "unexpressed", "outcome", "seat", "role", "turn", "game", "chosen")}
        leg = {"ids": [], "feats": [], "teacher": [], "count": []}
        self.obs = self.priv = None
        have_priv = True
        n = 0
        for f in files:
            d = np.load(f)
            meta = json.loads(str(d["meta"]))
            if meta.get("phase1_environment_version") != self.meta.get("phase1_environment_version"):
                raise SystemExit(f"{f}: encoded with {meta.get('phase1_environment_version')}, not "
                                 f"{self.meta.get('phase1_environment_version')}")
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
            leg["ids"].append(d["ids"])
            leg["feats"].append(d["feats"].astype(np.float16))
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

def make_networks(args, meta, torch):
    import gymnasium as gym
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.init_from import rules_of_version

    os.environ["POLYVISION_RULES"] = rules_of_version(str(meta["phase1_environment_version"]))
    from pol_env.Tribes.py.environment_contract import unit_status_of_version

    if unit_status_of_version(str(meta["phase1_environment_version"])):  # e.g. B0-US: the network has its planes
        os.environ.update({"POLYVISION_UNIT_STATUS": "1", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_PHASE": "2"})
    adapter = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (int(meta["observation_dim"]),), np.float32),
        single_action_space=gym.spaces.Discrete(int(meta["action_space_n"])))
    agent = make_agent(adapter, network_arch=args.network_arch, actor_mode=meta["actor_mode"],
                       max_legal_actions=int(meta["max_legal_actions"]),
                       legal_action_feature_dim=int(meta["legal_action_feature_dim"]))
    if args.init_from is not None:
        agent.load_state_dict(torch.load(args.init_from, map_location="cpu", weights_only=True))
    critic = None
    if not args.no_priv_critic:
        from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic
        critic = PrivilegedCritic(int(meta["observation_dim"]), value_norm=False)
    return agent, critic


def losses(agent, critic, b, args, torch):
    F = torch.nn.functional
    h, combined, grid = agent.encode_state(b.obs, return_grid=True)
    dist = agent._distribution(h, grid, b.ids, b.valid, b.feats)
    logp = torch.log_softmax(dist.logits, dim=-1)
    q = b.teacher / b.teacher.sum(-1, keepdim=True).clamp_min(1e-8)
    ce = -(q * torch.where(b.valid, logp, torch.zeros_like(logp))).sum(-1)
    ent_q = -(q * torch.log(q.clamp_min(1e-12))).sum(-1)
    w = b.expressed * torch.where(b.role == 1, args.student_weight, 1.0)
    if getattr(b, "macro", None) is not None:
        w = w * b.macro
    target = args.value_scale * (args.value_mix * b.value + (1 - args.value_mix) * b.outcome)
    v = agent.critic(combined).view(-1)
    ws = w.sum().clamp_min(1e-8)
    out = {"ce": (w * ce).sum() / ws, "kl": (w * (ce - ent_q)).sum() / ws,
           "value_mse": F.mse_loss(v, target),
           "top1": ((dist.logits.argmax(-1) == q.argmax(-1)).float() * w).sum() / ws,
           "value_sign": ((v * b.outcome > 0).float()[b.outcome != 0]).mean() if bool((b.outcome != 0).any()) else v.new_zeros(()),
           "teacher_value_sign": ((b.value * b.outcome > 0).float()[b.outcome != 0]).mean() if bool((b.outcome != 0).any()) else v.new_zeros(())}
    total = (out["ce"] if float(w.sum()) > 0 else out["ce"] * 0) + args.value_coef * out["value_mse"]
    if getattr(b, "anchor_logp", None) is not None:
        pa = b.anchor_logp.exp()
        kl_a = (pa * (b.anchor_logp - torch.where(b.valid, logp, torch.zeros_like(logp)))).where(b.valid, torch.zeros_like(logp)).sum(-1)
        out["anchor_kl"] = kl_a.mean()
        total = total + args.anchor_kl * out["anchor_kl"]
    if getattr(b, "macro", None) is not None:
        out["macro_share"] = b.macro.mean()
    if critic is not None and b.priv is not None:
        pv = critic(b.priv).view(-1)
        out["priv_value_mse"] = F.mse_loss(pv, target)
        total = total + args.value_coef * out["priv_value_mse"]
    out["total"] = total
    return out


def augment(b, rows, data, anchor, torch):
    """Targeted learning: the per-row macro weight and the frozen initial policy's log-probabilities."""
    if getattr(data, "macro_row", None) is not None:
        b.macro = torch.as_tensor(data.macro_row[rows], dtype=torch.float32).to(b.obs.device)
    if anchor is not None:
        with torch.no_grad():
            h, _, grid = anchor.encode_state(b.obs, return_grid=True)
            b.anchor_logp = torch.log_softmax(anchor._distribution(h, grid, b.ids, b.valid, b.feats).logits, -1).clamp_min(-1e4)
    return b


ANCHOR = {"net": None}


def evaluate(agent, critic, data, rows, args, torch, device):
    agent.eval()
    if critic is not None:
        critic.eval()
    sums, n = {}, 0
    with torch.no_grad():
        for i in range(0, len(rows), 1024):
            r = rows[i:i + 1024]
            out = losses(agent, critic, augment(data.batch(r, torch, device), r, data, ANCHOR["net"], torch), args, torch)
            for k, v in out.items():
                sums[k] = sums.get(k, 0.0) + float(v) * len(r)
            n += len(r)
    agent.train()
    if critic is not None:
        critic.train()
    return {k: round(v / max(1, n), 5) for k, v in sums.items()}


def init_argmax_agrees(agent, data, rows, torch, device):
    """Whether the (initial) network's highest-logit legal action is the teacher's choice, per row."""
    agent.eval()
    out = np.zeros(len(rows), bool)
    with torch.no_grad():
        for i in range(0, len(rows), 1024):
            b = data.batch(rows[i:i + 1024], torch, device)
            h, _, grid = agent.encode_state(b.obs, return_grid=True)
            logits = agent._distribution(h, grid, b.ids, b.valid, b.feats).logits
            out[i:i + 1024] = (logits.argmax(-1) == b.teacher.argmax(-1)).cpu().numpy()
    agent.train()
    return out


def family_ranges(meta, families):
    """[(first, end)) global-id ranges of the named action families in the checkpoint's catalog."""
    from py_rl.cleanrl.cleanrl.action_types import action_type_table_for_action_space
    from py_rl.cleanrl.cleanrl.init_from import rules_of_version

    n = int(meta["action_space_n"])
    table = action_type_table_for_action_space(n, int(meta.get("map_width", 11)), int(meta.get("map_height", 11)),
                                               rules_of_version(str(meta["phase1_environment_version"])))
    out = []
    for i, (name, start, _) in enumerate(table):
        end = table[i + 1][1] if i + 1 < len(table) else n
        if name.split("/")[0] in families:
            out.append((int(start), int(end)))
    if not out:
        raise SystemExit(f"--macro-only {sorted(families)}: no such family in the catalog")
    return out


def in_ranges(gids, ranges):
    gids = np.asarray(gids)
    hit = np.zeros(gids.shape, bool)
    for a, b in ranges:
        hit |= (gids >= a) & (gids < b)
    return hit


def init_argmax_gids(agent, data, rows, torch, device):
    """The (initial) network's highest-logit legal action, as a global id, per row."""
    agent.eval()
    out = np.zeros(len(rows), np.int64)
    with torch.no_grad():
        for i in range(0, len(rows), 1024):
            b = data.batch(rows[i:i + 1024], torch, device)
            h, _, grid = agent.encode_state(b.obs, return_grid=True)
            slot = agent._distribution(h, grid, b.ids, b.valid, b.feats).logits.argmax(-1)
            out[i:i + 1024] = b.ids.gather(1, slot[:, None])[:, 0].cpu().numpy()
    agent.train()
    return out


def write_checkpoint(path: Path, agent, critic, meta_src: dict, args, data: Data, history: list, torch):
    path.parent.mkdir(parents=True, exist_ok=True)
    model = Path(str(path) + ".cleanrl_model")
    torch.save(agent.state_dict(), model)
    side = {k: v for k, v in meta_src.items() if k not in ("init_from", "privileged_critic_init", "training_teacher")}
    side["network_arch"] = args.network_arch
    side["distillation"] = {
        "version": DISTILL_VERSION, "teacher": data.meta.get("teacher"), "teacher_path": data.meta.get("teacher_path"),
        "teacher_credit": "kevinz917/superhuman-polytopia-bot (Apache-2.0), champion weights",
        "data": [str(d) for d in args.data], "positions": int(data.n), "epochs": args.epochs, "lr": args.lr,
        "value_mix": args.value_mix, "value_scale": args.value_scale, "init_from": str(args.init_from or ""),
        "held_out": history[-1] if history else None}
    if critic is not None:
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
    data = Data(args.data, args.max_positions)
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
    held = set(rng.choice(games, size=max(1, len(games) // 20), replace=False).tolist())
    is_held = np.isin(data.game, list(held))
    keep = data.expressed >= args.min_expressed
    train_rows = np.flatnonzero(~is_held & keep)
    held_rows = np.flatnonzero(is_held & keep)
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
    held_disagree = None
    if args.disagree_only:
        if args.init_from is None:
            raise SystemExit("--disagree-only needs --init-from (the policy whose disagreements are trained on)")
        agree_train = init_argmax_agrees(agent, data, train_rows, torch, device)
        agree_held = init_argmax_agrees(agent, data, held_rows, torch, device)
        dis = train_rows[~agree_train]
        anchors = train_rows[agree_train]
        n_anchor = min(len(anchors), int(round(len(dis) * args.anchor_frac / max(1e-9, 1 - args.anchor_frac))))
        anchors = rng.choice(anchors, size=n_anchor, replace=False) if n_anchor else anchors[:0]
        print(json.dumps({"event": "disagree", "train_positions": len(train_rows),
                          "init_agreement_train": round(float(agree_train.mean()), 4),
                          "init_agreement_held": round(float(agree_held.mean()), 4),
                          "disagree": len(dis), "anchors": len(anchors)}), flush=True)
        train_rows = np.concatenate([dis, anchors])
        held_disagree = held_rows[~agree_held]
    if args.macro_only or args.anchor_kl:
        if args.init_from is None:
            raise SystemExit("--macro-only / --anchor-kl need --init-from")
        import copy
        if args.anchor_kl:
            ANCHOR["net"] = copy.deepcopy(agent).eval()
            for q in ANCHOR["net"].parameters():
                q.requires_grad_(False)
        if args.macro_only:
            fams = {f.strip().upper() for f in args.macro_only.split(",") if f.strip()}
            ranges = family_ranges(meta_src, fams)
            everything = np.arange(data.n)
            teacher_gid = data.ids[data.start + data.chosen.astype(np.int64)]
            init_gid = init_argmax_gids(agent, data, everything, torch, device)
            t_macro, i_macro = in_ranges(teacher_gid, ranges), in_ranges(init_gid, ranges)
            data.macro_row = (t_macro | i_macro).astype(np.float32)
            print(json.dumps({"event": "macro", "families": sorted(fams), "positions": int(data.n),
                              "teacher_macro": int(t_macro.sum()), "init_macro": int(i_macro.sum()),
                              "either": int(data.macro_row.sum()),
                              "disagree_on_macro": int(((t_macro | i_macro) & (teacher_gid != init_gid)).sum())}),
                  flush=True)
            # batches: every macro position, plus as many others (they carry only the anchor KL)
            m = data.macro_row[train_rows] > 0
            rest = train_rows[~m]
            rest = rng.choice(rest, size=min(len(rest), int(m.sum())), replace=False) if len(rest) else rest
            train_rows = np.concatenate([train_rows[m], rest])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps = int(math.ceil(args.epochs * len(train_rows) / args.batch_size))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    eval_every = max(1, int(args.eval_every * len(train_rows) / args.batch_size))
    print(json.dumps({"event": "start", "train": len(train_rows), "held_out": len(held_rows), "steps": steps,
                      "params": sum(p.numel() for p in agent.parameters()), "arch": args.network_arch}), flush=True)
    def held_eval():
        out = evaluate(agent, critic, data, held_rows, args, torch, device)
        if held_disagree is not None and len(held_disagree):  # top-1 on the teacher's departures from the init policy
            d = evaluate(agent, critic, data, held_disagree, args, torch, device)
            out.update(disagree_top1=d["top1"], disagree_ce=d["ce"])
        return out

    history = [{"step": 0, **held_eval()}]
    print(json.dumps({"event": "eval", **history[-1]}), flush=True)
    order = rng.permutation(train_rows)
    at, run = 0, {}
    started = time.time()
    for step in range(1, steps + 1):
        if at + args.batch_size > len(order):
            order, at = rng.permutation(train_rows), 0
        rows = order[at:at + args.batch_size]
        at += args.batch_size
        out = losses(agent, critic, augment(data.batch(rows, torch, device), rows, data, ANCHOR["net"], torch), args, torch)
        opt.zero_grad(set_to_none=True)
        out["total"].backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        for k, v in out.items():
            run[k] = run.get(k, 0.0) + float(v.detach())
        if step % 200 == 0:
            print(json.dumps({"event": "train", "step": step, "epoch": round(step * args.batch_size / len(train_rows), 3),
                              "samples_per_s": round(step * args.batch_size / (time.time() - started), 1),
                              **{k: round(v / 200, 4) for k, v in run.items()}}), flush=True)
            run = {}
        if step % eval_every == 0 or step == steps:
            history.append({"step": step, "epoch": round(step * args.batch_size / len(train_rows), 3),
                            **held_eval()})
            print(json.dumps({"event": "eval", **history[-1]}), flush=True)
            write_checkpoint(args.out, agent.cpu(), critic.cpu() if critic is not None else None, meta_src, args,
                             data, history, torch)
            agent.to(device)
            if critic is not None:
                critic.to(device)
    model = write_checkpoint(args.out, agent.cpu(), critic.cpu() if critic is not None else None, meta_src, args, data,
                             history, torch)
    Path(str(args.out) + ".train.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(args).items()}, "positions": data.n, "train": len(train_rows),
         "held_out": len(held_rows), "history": history, "seconds": round(time.time() - started, 1)}, indent=2) + "\n")
    print(f"wrote {model}")


if __name__ == "__main__":
    main()
