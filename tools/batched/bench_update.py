"""Update-throughput benchmark for the coach network (batched pipeline M0a; extended in M4). Diagnostic only.

Times ppo_update.run_ppo_update (the trainer's real update code) on the coach geometry: the
spatial_resnet_composed policy loaded from a checkpoint (default: allfeat 1M), the privileged critic with PopArt,
legal_features with 161 features per slot, gamma per turn, clip-vloss off. The rollout batch is synthetic, with
the real shapes: sparse 0/1 observations (about 4% non-zero) and per-sample legal counts from a log-normal
calibrated to the coach runs (mean about 20 legal moves, and the widest of 512 samples around 224 slots, the
median `charts/update_legal_width_max` of the s11 L4 run). Network cost does not depend on the observation values,
but the epochs that target_kl lets run do, so epochs are read from real runs' TensorBoard logs (--epochs-from).

Reports samples/s = epochs x batch / time of the epoch loop (trainer/ppo_update) and of the whole update call
(including GAE, the old-logprob check and the critic diagnostics), for each combination of
--devices x --minibatches x --precisions x --trim.

    python tools/batched/bench_update.py --devices mps cpu --minibatches 512 2048 --precisions fp32 bf16 \
        --trim on off --json out.json
    python tools/batched/bench_update.py --epochs-from /path/to/run_dir [...]

Needs the polybots coach environment variables (observation layout) and POLYVISION_COMBAT_MODE=1.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DEFAULT_INIT = os.path.join(REPO, "runs", "init", "allfeat_1m", "model_checkpoint_1000000.cleanrl_model")


class _Profiler:
    def __init__(self):
        self.t = defaultdict(float)

    def add(self, name, dt):
        self.t[name] += dt


class _NoGradScaler:
    def scale(self, loss):
        return loss

    def unscale_(self, _o):
        pass

    def step(self, o):
        o.step()

    def update(self):
        pass


def legal_counts(n, rng, mu=2.485, sigma=1.015, cap=512):
    return np.clip(np.round(np.exp(rng.normal(mu, sigma, n))), 1, cap).astype(np.int64)


def synth_rollout(T, N, obs_dim, K, F, action_n, rng, device):
    import torch
    B = T * N
    obs = (rng.random((B, obs_dim)) < 0.04).astype(np.float32)
    priv = (rng.random((B, obs_dim)) < 0.04).astype(np.float32)
    counts = legal_counts(B, rng)
    ids = np.zeros((B, K), dtype=np.int64)
    valid = np.zeros((B, K), dtype=bool)
    feats = np.zeros((B, K, F), dtype=np.float32)
    for b in range(B):
        c = int(counts[b])
        ids[b, :c] = rng.choice(action_n - 1, size=c, replace=False) + 1
        valid[b, :c] = True
        feats[b, :c] = (rng.random((c, F)) < 0.1)
    slots = (rng.random(B) * counts).astype(np.int64)
    actions = ids[np.arange(B), slots]
    t = lambda a, dt=None: torch.as_tensor(a, dtype=dt).to(device)  # noqa: E731
    R = {
        "obs": t(obs).view(T, N, obs_dim), "actions": t(actions.astype(np.float32)).view(T, N),
        "logprobs": t(-np.log(counts).astype(np.float32)).view(T, N),
        "rewards": t(rng.normal(0, 0.3, B).astype(np.float32)).view(T, N),
        "dones": t((rng.random(B) < 0.003).astype(np.float32)).view(T, N),
        "values": torch.zeros(T, N, device=device), "priv_obs": t(priv).view(T, N, obs_dim),
        "selected_slots": t(slots).view(T, N), "teacher_slots": None,
        "legal_global_ids": t(ids).view(T, N, K), "legal_action_valid_mask": t(valid).view(T, N, K),
        "legal_action_features": t(feats).view(T, N, K, F), "action_masks": None, "legal_width": [K] * T,
    }
    boot = {"next_obs": R["obs"][-1].clone(), "next_done": torch.zeros(N, device=device),
            "next_priv_obs": R["priv_obs"][-1].clone()}
    return R, boot, counts


def build_nets(init, device):
    import gymnasium as gym
    import torch
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic, privileged_critic_path
    with open(init + ".action_interface.json") as f:
        meta = json.load(f)
    obs_dim, action_n = int(meta["observation_dim"]), int(meta["action_space_n"])
    K, F = int(meta["max_legal_actions"]), int(meta["legal_action_feature_dim"])
    envs = SimpleNamespace(single_observation_space=gym.spaces.Box(-1e9, 1e9, (obs_dim,)),
                           single_action_space=gym.spaces.Discrete(action_n))
    agent = make_agent(envs, network_arch=meta["network_arch"], actor_mode=meta["actor_mode"], max_legal_actions=K,
                       legal_action_feature_dim=F)
    agent.load_state_dict(torch.load(init, map_location="cpu", weights_only=False))
    critic = PrivilegedCritic(obs_dim, norm_obs=False, value_norm=True)
    pc = privileged_critic_path(init)
    if os.path.exists(pc):
        critic.load_state_dict(torch.load(pc, map_location="cpu", weights_only=False))
    return agent.to(device), critic.to(device), obs_dim, action_n, K, F


def bench_one(base_agent, base_critic, R, boot, *, device, minibatch, precision, trim, epochs, T, N, K, F, action_n,
              obs_dim, repeats):
    import torch
    from py_rl.cleanrl.cleanrl.ppo_update import UpdateBatch, UpdateState, run_ppo_update
    from py_rl.cleanrl.cleanrl.privileged_critic import FlatCriticGuard
    if device.type != "cpu":
        torch.distributions.Distribution.set_default_validate_args(False)
    dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    args = SimpleNamespace(
        anneal_lr=False, num_iterations=1000, learning_rate=2.5e-4, gamma=0.99, gae_lambda=0.95, gamma_per_turn=True,
        num_steps=T, num_envs=N, critic_warmup_steps=0, max_legal_actions=K, actor_mode="legal_features",
        legal_action_feature_dim=F, trim_legal_padding=trim, old_logprob_recompute_tol=1e9,
        old_logprob_recompute_mode="legacy", recompute_sample_every=1, batch_size=T * N, minibatch_size=minibatch,
        update_epochs=epochs, norm_adv=True, clip_coef=0.2, clip_vloss=False, ent_coef=0.01, vf_coef=0.5,
        max_grad_norm=0.5, target_kl=None, norm_obs=False, privileged_critic_flat_action="reinit",
        privileged_critic_max_reinits=1000)
    results = []
    for rep in range(repeats + 1):  # the first call warms up (MPS compiles kernels per shape)
        agent, critic = copy.deepcopy(base_agent), copy.deepcopy(base_critic)
        opt = torch.optim.Adam(list(agent.parameters()) + list(critic.parameters()), lr=2.5e-4, eps=1e-5)
        prof = _Profiler()
        state = UpdateState(agent=agent, optimizer=opt, device=device, obs_shape=(obs_dim,), action_shape=(),
                            action_n=action_n, legal_trim=32 if trim else 0, grad_scaler=_NoGradScaler(),
                            update_autocast_dtype=dtype, non_critic_params=list(agent.parameters()), profiler=prof,
                            privileged_critic=critic, privileged_critic_guard=FlatCriticGuard(10 ** 9))
        Rc = dict(R, values=R["values"].clone())
        np.random.seed(rep)
        if device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        stats = run_ppo_update(state, UpdateBatch(R=Rc, boot=boot, it=1, rollout_step=10 ** 7, teacher_coef_now=0.0,
                                                  behaviour_net=agent), args)
        if device.type == "mps":
            torch.mps.synchronize()
        total = time.perf_counter() - t0
        logs = dict(stats.logs)
        if rep > 0:
            n = int(logs["losses/epochs_completed"]) * T * N
            results.append({"update_s": total, "epoch_loop_s": prof.t["trainer/ppo_update"],
                            "samples_per_s_epochs": n / prof.t["trainer/ppo_update"], "samples_per_s_total": n / total,
                            "width_max": logs.get("charts/update_legal_width_max")})
    best = max(results, key=lambda r: r["samples_per_s_epochs"])
    return {"samples_per_s_epochs": best["samples_per_s_epochs"],
            "samples_per_s_total": best["samples_per_s_total"],
            "samples_per_s_epochs_all": [round(r["samples_per_s_epochs"], 1) for r in results],
            "epoch_loop_s": best["epoch_loop_s"], "update_s": best["update_s"]}


def epochs_from(run_dirs):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    out = {}
    for d in run_dirs:
        acc = EventAccumulator(d, size_guidance={"scalars": 0})
        acc.Reload()
        tags = acc.Tags().get("scalars", [])
        row = {}
        for tag in ("losses/epochs_completed", "perf/update_s", "charts/update_legal_width_max", "charts/SPS",
                    "losses/old_logprob_recompute_max_abs_diff"):
            if tag in tags:
                v = np.array([e.value for e in acc.Scalars(tag)])
                row[tag] = {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
                            "max": float(v.max())}
        if "losses/epochs_completed" in tags:
            v = np.array([e.value for e in acc.Scalars("losses/epochs_completed")]).astype(int)
            row["epochs_hist"] = {int(k): int(c) for k, c in zip(*np.unique(v, return_counts=True))}
        out[d] = row
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default=DEFAULT_INIT)
    ap.add_argument("--devices", nargs="+", default=["cpu"])
    ap.add_argument("--minibatches", nargs="+", type=int, default=[512, 2048])
    ap.add_argument("--precisions", nargs="+", default=["fp32", "bf16"])
    ap.add_argument("--trim", nargs="+", default=["on", "off"], choices=["on", "off"])
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--num-steps", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=2, help="epochs per timed update (target_kl off)")
    ap.add_argument("--repeats", type=int, default=1, help="timed updates per configuration (after one warm-up)")
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs-from", nargs="*", default=[], help="run dirs whose TensorBoard logs give epochs")
    ap.add_argument("--json", default=None)
    ns = ap.parse_args(argv)

    report = {"config": vars(ns), "results": [], "epochs_from_logs": {}}
    if ns.epochs_from:
        report["epochs_from_logs"] = epochs_from(ns.epochs_from)
        for d, row in report["epochs_from_logs"].items():
            print(f"[EPOCHS] {d}: {json.dumps(row)}", flush=True)
    if ns.devices:
        import torch
        torch.set_num_threads(int(ns.torch_threads))
        torch.backends.cudnn.deterministic = True
        rng = np.random.default_rng(ns.seed)
        T, N = int(ns.num_steps), int(ns.num_envs)
        for dev_name in ns.devices:
            device = torch.device(dev_name)
            agent, critic, obs_dim, action_n, K, F = build_nets(ns.init, device)
            R, boot, counts = synth_rollout(T, N, obs_dim, K, F, action_n, np.random.default_rng(ns.seed), device)
            mb_max = [int(np.max(counts[rng.permutation(T * N)[:512]])) for _ in range(200)]
            print(f"[DATA] legal count mean={counts.mean():.1f} p99={np.percentile(counts, 99):.0f} "
                  f"max={counts.max()}; widest of 512 samples: median {np.median(mb_max):.0f}", flush=True)
            report["legal_counts"] = {"mean": float(counts.mean()), "p99": float(np.percentile(counts, 99)),
                                      "max": int(counts.max()), "widest_of_512_median": float(np.median(mb_max))}
            for mb in ns.minibatches:
                for prec in ns.precisions:
                    for trim in ns.trim:
                        cfg = {"device": dev_name, "minibatch": mb, "precision": prec, "trim": trim,
                               "batch": T * N, "epochs": ns.epochs, "torch_threads": ns.torch_threads}
                        try:
                            r = bench_one(agent, critic, R, boot, device=device, minibatch=mb, precision=prec,
                                          trim=trim == "on", epochs=ns.epochs, T=T, N=N, K=K, F=F,
                                          action_n=action_n, obs_dim=obs_dim, repeats=ns.repeats)
                            cfg.update(r)
                        except Exception as e:  # e.g. out of memory: recorded, the sweep continues
                            cfg["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                        report["results"].append(cfg)
                        print("[BENCH] " + json.dumps(cfg), flush=True)
                        if ns.json:
                            with open(ns.json, "w") as f:
                                json.dump(report, f, indent=1)
            del agent, critic, R, boot
            if dev_name == "mps":
                torch.mps.empty_cache()
    if ns.json:
        with open(ns.json, "w") as f:
            json.dump(report, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
