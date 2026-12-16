"""Profile the ragged PPO update against the lockstep-shaped one on the same rows (diagnostic, batched-pipeline M3).

Collects K real ragged rollouts (rush, G slots, B rows each, allfeat 1M policy on the CPU), then times
`run_ppo_update` on the chosen device (MPS on the Mac) for several ways of feeding the same rows:

  lockstep   the first B rows as ppo.py's [T, N] buffers (T = B / G), padded legal tensors on the device,
             compute_gae, shuffle-and-slice minibatches: what the lockstep trainer runs
  ceil       the trainer's default ragged path (CSR legal rows, ceil minibatches, variable row count)
  fixed      --ragged-minibatch fixed
  padded     --ragged-update-rows: rows padded to a constant count with masked rows, fixed minibatches

Each mode runs the K rollouts once (the first is a warm-up, left out of the median), from the same starting weights.
Phase timers (synchronised): inputs (host -> device), the whole update.

    python tools/batched/profile_ragged_update.py --slots 16 --rows 512 --rollouts 6 --device mps
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sync(device):
    import torch
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def collect(G: int, B: int, K: int, seed: int = 30900, max_turns: str = "20"):
    import torch

    from tools.batched import ragged_invariance as RI
    from tools.batched.record_traces import ALLFEAT_1M

    RI.setup("rush")
    from pol_env.Tribes.py.batched.rng import CounterRng
    from pol_env.Tribes.py.batched.scheduler import RaggedScheduler
    from py_rl.cleanrl.cleanrl.batched_sampler import GumbelSampler, TorchRowPolicy

    os.environ["POLYVISION_MAX_TURNS"] = max_turns
    torch.set_num_threads(2)
    m = RI.build("rush", G, 0)
    agent, meta = RI.load_agent(ALLFEAT_1M, m.slots[0].observation_space, m.slots[0].action_space)
    sched = RaggedScheduler(m, legal_trim=32, priv=True)
    sched.reset(seed=seed)
    sched.settle()
    pol = TorchRowPolicy(agent, "cpu", GumbelSampler(CounterRng(seed + 1)), features=True)
    out = []
    for _ in range(K):
        b = sched.collect(pol, B)
        out.append(copy.deepcopy(b))
    return out, meta, m.slots[0].observation_space, m.slots[0].action_space


def make_state(meta, obs_space, act_space, device):
    import torch
    from types import SimpleNamespace

    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic, load_privileged_critic_for_init
    from py_rl.cleanrl.cleanrl.ppo_update import UpdateState
    from tools.batched.record_traces import ALLFEAT_1M

    from tools.batched import ragged_invariance as RI

    agent, _ = RI.load_agent(ALLFEAT_1M, obs_space, act_space)
    agent = agent.to(device).train()
    pc = PrivilegedCritic(int(np.prod(obs_space.shape)), norm_obs=False, value_norm=False).to(device)
    load_privileged_critic_for_init(pc, str(ALLFEAT_1M), map_location=device)
    opt = torch.optim.Adam(list(agent.parameters()) + list(pc.parameters()), lr=2.5e-4, eps=1e-5)

    class _S:
        def scale(self, l):
            return l

        def unscale_(self, o):
            pass

        def step(self, o):
            o.step()

        def update(self):
            pass

    class _P:
        def add(self, *a, **k):
            pass

    from py_rl.cleanrl.cleanrl.privileged_critic import FlatCriticGuard
    return UpdateState(agent=agent, optimizer=opt, device=device, obs_shape=obs_space.shape, action_shape=(),
                       action_n=act_space.n, legal_trim=32, grad_scaler=_S(), update_autocast_dtype=None,
                       non_critic_params=list(agent.parameters()), profiler=_P(), privileged_critic=pc,
                       privileged_critic_guard=FlatCriticGuard(1000))


def base_args(epochs: int, minibatches: int):
    from py_rl.cleanrl.cleanrl import ppo as P
    a = P.Args()
    a.actor_mode, a.max_legal_actions, a.legal_action_feature_dim = "legal_features", 512, 161
    a.gamma, a.gamma_per_turn, a.trim_legal_padding, a.trim_legal_padding_multiple = 0.99, True, True, 32
    a.old_logprob_recompute_mode, a.old_logprob_recompute_tol = "legacy", 0.02
    a.update_epochs, a.num_minibatches, a.num_iterations = epochs, minibatches, 100
    a.target_kl, a.clip_vloss, a.norm_obs, a.privileged_critic = None, False, False, True
    a.critic_warmup_steps, a.anneal_lr = 0, False
    return a


def lockstep_inputs(batch, device, G: int, B: int):
    """The first B rows (segment order) as [T, G] buffers with padded legal tensors (the lockstep layout)."""
    import torch

    st = batch.store
    order, _, _ = st.segment_order()
    order = order[:B]
    T = B // G
    t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt).to(device)  # noqa: E731
    ids, valid, feats = st.legal_padded(order, 512)
    R = {"obs": t(st.obs[order]).view(T, G, -1), "actions": t(st.col("action")[order].astype(np.float32)).view(T, G),
         "logprobs": t(st.col("logprob")[order]).view(T, G), "rewards": t(st.col("reward")[order]).view(T, G),
         "dones": t(st.col("done")[order].astype(np.float32)).view(T, G),
         "values": t(st.col("value")[order]).view(T, G), "priv_obs": t(st.priv_obs[order]).view(T, G, -1),
         "selected_slots": t(st.col("selected_slot")[order].astype(np.int64)).view(T, G), "teacher_slots": None,
         "legal_global_ids": t(ids).view(T, G, 512), "legal_action_valid_mask": t(valid).view(T, G, 512),
         "legal_action_features": t(feats).view(T, G, 512, -1), "action_masks": None, "legal_width": [512] * T}
    boot = {"next_obs": t(batch.boot_obs), "next_done": t(batch.boot_done.astype(np.float32)),
            "next_priv_obs": t(batch.boot_priv)}
    return R, boot, T


class PhaseTimer:
    """--phases: synchronised timers around the update's parts (patched in for one mode, then removed). The syncs
    stop MPS from overlapping the parts, so the phase sum is above the plain update time; use it for shares."""

    def __init__(self, device):
        self.device, self.t, self.n, self._undo = device, {}, {}, []

    def wrap(self, obj, name: str, label: str):
        orig = getattr(obj, name)
        had_own = name in getattr(obj, "__dict__", {})
        timer = self

        def timed(*a, **k):
            _sync(timer.device)
            t0 = time.perf_counter()
            out = orig(*a, **k)
            _sync(timer.device)
            timer.t[label] = timer.t.get(label, 0.0) + time.perf_counter() - t0
            timer.n[label] = timer.n.get(label, 0) + 1
            return out

        setattr(obj, name, timed)
        self._undo.append((obj, name, orig, had_own))

    def undo(self):
        for obj, name, orig, had_own in reversed(self._undo):
            if had_own or isinstance(obj, type):
                setattr(obj, name, orig)
            else:
                delattr(obj, name)
        self._undo = []

    def take(self):
        out = {k: (round(v, 3), self.n[k]) for k, v in sorted(self.t.items())}
        self.t, self.n = {}, {}
        return out


def run_mode(mode: str, batches, state0, args0, device, G: int, B: int, minibatches: int, phases: bool = False):
    import torch

    from py_rl.cleanrl.cleanrl import ppo_ragged as PR
    from py_rl.cleanrl.cleanrl.ppo_update import UpdateBatch, run_ppo_update

    state = copy.copy(state0)
    state.agent = copy.deepcopy(state0.agent)
    state.privileged_critic = copy.deepcopy(state0.privileged_critic)
    state.optimizer = torch.optim.Adam(list(state.agent.parameters()) + list(state.privileged_critic.parameters()),
                                       lr=2.5e-4, eps=1e-5)
    state.non_critic_params = list(state.agent.parameters())
    behaviour = state0.agent  # the weights that collected every rollout (the recompute check uses them)
    timer = None
    if phases:
        import torch
        from py_rl.cleanrl.cleanrl import ppo_update as PU
        timer = PhaseTimer(device)
        timer.wrap(state.agent, "get_action_and_value", "train_forward")
        timer.wrap(behaviour, "get_action_and_value", "recompute_forward")
        timer.wrap(state.privileged_critic, "values", "critic_full_batch_values")
        timer.wrap(state.privileged_critic, "forward", "critic_minibatch_forward")
        timer.wrap(state.optimizer, "step", "optimizer_step")
        timer.wrap(torch.Tensor, "backward", "backward")
        timer.wrap(PU, "compute_gae", "gae")
        timer.wrap(PR.CSRLegalOnDevice, "padded", "csr_densify")
    res = []
    for k, batch in enumerate(batches):
        np.random.seed(30000 + k)
        torch.manual_seed(30000 + k)
        a = copy.copy(args0)
        _sync(device)
        t0 = time.perf_counter()
        if mode == "lockstep":
            R, boot, T = lockstep_inputs(batch, device, G, B)
            a.num_steps, a.num_envs, a.batch_size = T, G, B
            a.minibatch_size = B // minibatches
            ub = UpdateBatch(R=R, boot=boot, it=k + 1, rollout_step=B * (k + 1), teacher_coef_now=0.0,
                             behaviour_net=behaviour)
            rows = B
        else:
            pad = PR.update_rows_for(B, G) if mode == "padded" else 0
            inp = PR.ragged_update_inputs(batch, device, a, 32, pad_rows=pad)
            R, boot, gae_fn, groups, rows, width, csr = inp[:7]
            n_real = inp[7] if len(inp) > 7 else rows
            a.num_steps, a.num_envs, a.batch_size = rows, 1, rows
            mb_fn = None
            if mode in ("fixed", "padded"):
                a.minibatch_size = max(2, B // minibatches)
                mb_fn = PR.fixed_minibatches(n_real, a.minibatch_size, minibatches)
            else:
                a.minibatch_size = PR.minibatch_size_for(rows, minibatches)
            if timer is not None:
                gae_inner = gae_fn

                def gae_fn(*a_, **k_):
                    _sync(device)
                    t_ = time.perf_counter()
                    o_ = gae_inner(*a_, **k_)
                    _sync(device)
                    timer.t["gae"] = timer.t.get("gae", 0.0) + time.perf_counter() - t_
                    timer.n["gae"] = timer.n.get("gae", 0) + 1
                    return o_
            ub = UpdateBatch(R=R, boot=boot, it=k + 1, rollout_step=B * (k + 1), teacher_coef_now=0.0,
                             behaviour_net=behaviour, gae_fn=gae_fn, forward_groups=groups, legal_csr=csr,
                             minibatch_indices=mb_fn, **({"real_rows": n_real} if mode == "padded" else {}))
            rows = n_real
        _sync(device)
        t1 = time.perf_counter()
        run_ppo_update(state, ub, a)
        _sync(device)
        t2 = time.perf_counter()
        res.append({"rows": int(rows), "inputs_s": round(t1 - t0, 3), "update_s": round(t2 - t1, 3)})
        if timer is not None:
            res[-1]["phases"] = timer.take()
    if timer is not None:
        timer.undo()
    use = res[1:] if len(res) > 1 else res
    if timer is not None:
        keys = sorted({k for x in use for k in x["phases"]})
        phase_med = {k: round(statistics.median(x["phases"].get(k, (0.0, 0))[0] for x in use), 3) for k in keys}
        calls = {k: use[-1]["phases"].get(k, (0, 0))[1] for k in keys}
    return {"mode": mode, **({"phases_median_s": phase_med, "phase_calls": calls} if timer is not None else {}), "update_s_median": round(statistics.median(x["update_s"] for x in use), 3),
            "inputs_s_median": round(statistics.median(x["inputs_s"] for x in use), 3), "per_rollout": res}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--slots", type=int, default=16)
    p.add_argument("--rows", type=int, default=512)
    p.add_argument("--rollouts", type=int, default=6)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--device", default="mps")
    p.add_argument("--modes", nargs="+", default=["lockstep", "ceil", "fixed", "padded"])
    p.add_argument("--repeat", type=int, default=1, help="run the mode list this many times (interleaved)")
    p.add_argument("--phases", action="store_true", help="after the plain timings, one more pass per mode with "
                   "synchronised timers around the update's parts (forwards, backward, optimizer, GAE, CSR densify)")
    p.add_argument("--max-turns", default="20")
    p.add_argument("--out", default=None, help="write the JSON result here")
    a = p.parse_args(argv)
    import torch

    batches, meta, obs_space, act_space = collect(a.slots, a.rows, a.rollouts, max_turns=a.max_turns)
    device = torch.device(a.device)
    state0 = make_state(meta, obs_space, act_space, device)
    args0 = base_args(a.epochs, a.minibatches)
    out = {"slots": a.slots, "rows": a.rows, "rollouts": a.rollouts, "device": a.device,
           "rollout_rows": [len(b.store) for b in batches], "results": []}
    for _ in range(a.repeat):
        for mode in a.modes:
            r = run_mode(mode, batches, state0, args0, device, a.slots, a.rows, a.minibatches)
            print(f"[PROFILE] {mode}: update_s={r['update_s_median']} inputs_s={r['inputs_s_median']} "
                  f"{[x['update_s'] for x in r['per_rollout']]}", flush=True)
            out["results"].append(r)
    if a.phases:
        for mode in a.modes:
            r = run_mode(mode, batches, state0, args0, device, a.slots, a.rows, a.minibatches, phases=True)
            print(f"[PHASES] {mode}: update_s={r['update_s_median']} {r['phases_median_s']} calls={r['phase_calls']}",
                  flush=True)
            out.setdefault("phases", []).append(r)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
