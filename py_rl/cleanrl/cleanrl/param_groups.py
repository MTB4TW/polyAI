"""Second Adam group for parameters new to --init-from (ppo_ragged --new-param-lr-mult / --new-param-lr-updates,
CHANGELOG 183, DESIGN section 5 "Learning rate").

A warm start copies most of the network from the init checkpoint; the parameters it adds (spatial_resnet_any's
global pooling biases, shrink-and-grow level, opponent encoder, heads) start at zero or fresh and can learn faster
for a while. `build_optimizer` puts them in a second group at `mult` x the learning rate; `set_learning_rate` sets
every group from the schedule's rate, the second at `mult` x for its first `updates` updates and at 1 x after.
With one group (the default, no flag) `set_learning_rate` is exactly `param_groups[0]["lr"] = lr`.
"""

from __future__ import annotations

import torch

LR_MULT_KEY = "lr_mult"
LR_MULT_UPDATES_KEY = "lr_mult_updates"


def build_optimizer(agent, critic, lr: float, new_names, mult: float, updates: int, eps: float = 1e-5):
    """Adam over the agent (+ critic) with the agent parameters named in `new_names` in a second group."""
    names = set(new_names)
    new, old = [], []
    for name, p in agent.named_parameters():
        (new if name in names else old).append(p)
    if critic is not None:
        old += list(critic.parameters())
    groups = [{"params": old, "lr": float(lr)}]
    if new:
        groups.append({"params": new, "lr": float(lr) * (float(mult) if int(updates) > 0 else 1.0),
                       LR_MULT_KEY: float(mult), LR_MULT_UPDATES_KEY: int(updates)})
    return torch.optim.Adam(groups, lr=float(lr), eps=eps)


def set_learning_rate(optimizer, lr: float, update_index: int) -> None:
    """Every group's rate for update `update_index` (0-based iteration) at schedule rate `lr`."""
    for group in optimizer.param_groups:
        if LR_MULT_KEY in group:
            mult = group[LR_MULT_KEY] if int(update_index) < int(group[LR_MULT_UPDATES_KEY]) else 1.0
            group["lr"] = float(lr) * float(mult)
        else:
            group["lr"] = lr
