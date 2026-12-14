#!/usr/bin/env python
"""Parameter count and forward / forward+backward cost of spatial_transformer_kq vs spatial_resnet_composed
(CHANGELOG 150, docs/transformer-policy.md). Diagnostic, not canonical: synthetic inputs, coach-v1 interface.

    python tools/bench_transformer_arch.py --batch 170 --legal 128 --devices cpu mps --reps 10

Per arch and device: params; forward (no grad) of get_action_and_value; one training step (forward, a PPO-like
loss on log-prob + entropy + value, backward, Adam step). Median milliseconds over --reps after 3 warm-ups.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from tools.arch_golden import COACH_INTERFACE_ENV  # noqa: E402

os.environ.update(COACH_INTERFACE_ENV)

import torch  # noqa: E402


def _sync(dev):
    if dev == "mps":
        torch.mps.synchronize()


def bench(arch, dev, B, K, reps, threads):
    import gymnasium as gym

    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    torch.set_num_threads(threads)
    sp = SimpleNamespace(single_observation_space=gym.spaces.Box(-1e9, 1e9, (22423,)),
                         single_action_space=gym.spaces.Discrete(108821))
    torch.manual_seed(0)
    agent = make_agent(sp, network_arch=arch, actor_mode="legal_features", max_legal_actions=512,
                       legal_action_feature_dim=161).to(dev)
    g = torch.Generator().manual_seed(1)
    x = torch.rand(B, 22423, generator=g).to(dev)
    ids = torch.randint(0, 108821, (B, K), generator=g).to(dev)
    valid = torch.ones(B, K, dtype=torch.bool).to(dev)
    feats = torch.rand(B, K, 161, generator=g).to(dev)
    slot = torch.zeros(B, dtype=torch.long).to(dev)
    opt = torch.optim.Adam(agent.parameters(), lr=1e-5)

    def fwd():
        with torch.no_grad():
            return agent.get_action_and_value(x, legal_global_ids=ids, legal_action_valid_mask=valid,
                                              legal_action_features=feats, selected_slot=slot)

    def step():
        _, _, lp, ent, v = agent.get_action_and_value(x, legal_global_ids=ids, legal_action_valid_mask=valid,
                                                      legal_action_features=feats, selected_slot=slot)
        loss = -lp.mean() - 0.01 * ent.mean() + 0.5 * v.pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    out = {"arch": arch, "device": dev, "batch": B, "legal": K, "threads": threads,
           "params": int(sum(p.numel() for p in agent.parameters()))}
    for name, fn in (("forward_ms", fwd), ("train_step_ms", step)):
        for _ in range(3):
            fn()
        _sync(dev)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            _sync(dev)
            ts.append((time.perf_counter() - t0) * 1000)
        out[name] = round(statistics.median(ts), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", nargs="+", default=["spatial_resnet_composed", "spatial_transformer_kq"])
    ap.add_argument("--devices", nargs="+", default=["cpu", "mps"])
    ap.add_argument("--batch", type=int, default=170)
    ap.add_argument("--legal", type=int, default=128)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    for dev in a.devices:
        if dev == "mps" and not torch.backends.mps.is_available():
            print(json.dumps({"device": "mps", "skipped": "unavailable"}))
            continue
        for arch in a.archs:
            print(json.dumps(bench(arch, dev, a.batch, a.legal, a.reps, a.threads)), flush=True)


if __name__ == "__main__":
    main()
