#!/usr/bin/env python3
"""Fog critic v2 (mission phase 4, track H2): the fog critic plus unit health for every visible unit.

B0's observation (and so the v1 fog critic, tools/fog_critic.py) has no unit status: a 1 HP army looks the same as
a healthy one. v2 = the v1 network on B0's observation + a small health branch on planes computed straight from the
engine view (unit_health, unit_veteran, unit_moved, unit_attacked; ab.planes), so it does not depend on the
policy's encoder. The branch's last layer starts at zero: v2 == v1 at initialisation.

    health_features(turn)  -> float32 [HEALTH_DIM]  (HEALTH_CHANNELS planes over the 11x11 board, then 4 scalars)
    HealthCritic(base)     -> forward(cat(obs, health)) in return units, like PrivilegedCritic
    load_health_critic(path, obs_dim)
    hp_material(turn)      -> sum over visible units of cost x HP fraction, ours minus theirs (stars)

polybots diagnostic only (not canonical). The features read only our own view (fair).
"""
from __future__ import annotations

import numpy as np

from pol_env.Tribes.py import polybots_env as pe

ab = pe.ab
SIZE = 11
HEALTH_CHANNELS = ("our_hp_frac", "our_hp_abs", "our_veteran", "our_can_move", "our_can_attack",
                   "their_hp_frac", "their_hp_abs", "their_veteran", "signed_cost_x_hp_frac")
HEALTH_SCALARS = ("our_army_cost_x_hp", "their_army_cost_x_hp", "our_units", "their_units")
HEALTH_DIM = len(HEALTH_CHANNELS) * SIZE * SIZE + len(HEALTH_SCALARS)
HP_SCALE, ARMY_SCALE, COUNT_SCALE, COST_SCALE = 15.0, 20.0, 10.0, 10.0

_KIND_STATS = None


def _kind_stats():
    """engine unit kind -> (cost, max HP without veteran bonus), from polybots_env.UNIT_STATS."""
    global _KIND_STATS
    if _KIND_STATS is None:
        _KIND_STATS = {}
        for kind, name in ab.UNIT_TO_OURS.items():
            cost, hp, _, _ = pe.UNIT_STATS.get(name, pe.UNIT_STATS["WARRIOR"])
            _KIND_STATS[int(kind)] = (float(cost), float(hp))
    return _KIND_STATS


def _unit_arrays(turn):
    p = ab.planes(turn)
    me = int(ab._field(turn, "scalar_fields", turn.scalars, "viewer"))
    kind = np.asarray(p["unit_kind"])
    present = kind > 0
    stats = _kind_stats()
    cost = np.zeros(kind.shape, np.float32)
    maxhp = np.ones(kind.shape, np.float32)
    for x, y in zip(*np.nonzero(present)):
        c, h = stats.get(int(kind[x, y]), (2.0, 10.0))
        cost[x, y] = c
        maxhp[x, y] = h + (pe.VETERAN_HEALTH if int(p["unit_veteran"][x, y]) == 1 else 0)
    hp = np.maximum(np.asarray(p["unit_health"], np.float32), 0.0) * present
    frac = np.clip(hp / maxhp, 0.0, 1.0) * present
    ours = present & (np.asarray(p["unit_owner"]) == me)
    theirs = present & ~ours
    return p, ours, theirs, hp, frac, cost


def health_features(turn) -> np.ndarray:
    """Health planes of every unit visible in `turn` (our own view), then army scalars. float32 [HEALTH_DIM]."""
    p, ours, theirs, hp, frac, cost = _unit_arrays(turn)
    if ours.shape != (SIZE, SIZE):
        raise ValueError(f"health features need an {SIZE}x{SIZE} board, got {ours.shape}")
    vet = (np.asarray(p["unit_veteran"]) == 1)
    moved, attacked = np.asarray(p["unit_moved"]), np.asarray(p["unit_attacked"])
    o, t = ours.astype(np.float32), theirs.astype(np.float32)
    planes = np.stack([
        frac * o, hp / HP_SCALE * o, vet * o, (moved == 0) * o, (attacked == 0) * o,
        frac * t, hp / HP_SCALE * t, vet * t,
        cost * frac * (o - t) / COST_SCALE,
    ]).astype(np.float32)
    scalars = np.array([(cost * frac * o).sum() / ARMY_SCALE, (cost * frac * t).sum() / ARMY_SCALE,
                        o.sum() / COUNT_SCALE, t.sum() / COUNT_SCALE], np.float32)
    return np.concatenate([planes.reshape(-1), scalars])


def hp_material(turn) -> float:
    """Sum over visible units of cost x HP fraction, ours minus theirs (stars), from `turn`'s viewer."""
    _, ours, theirs, _, frac, cost = _unit_arrays(turn)
    return float((cost * frac * ours).sum() - (cost * frac * theirs).sum())


def _torch():
    import torch

    return torch


def make_health_critic(base):
    """v2 around a v1 fog critic `base` (a PrivilegedCritic): standardised value = base + health branch."""
    torch = _torch()
    nn = torch.nn

    class HealthCritic(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.obs_dim = int(base.obs_dim)
            c = len(HEALTH_CHANNELS)
            self.conv = nn.Sequential(nn.Conv2d(c, 32, 3, padding=1), nn.ReLU(inplace=True),
                                      nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(inplace=True))
            self.head = nn.Sequential(nn.Linear(64 + len(HEALTH_SCALARS), 64), nn.ReLU(inplace=True),
                                      nn.Linear(64, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

        # PopArt statistics live in the base
        @property
        def return_mean(self):
            return self.base.return_mean

        @property
        def return_sq_mean(self):
            return self.base.return_sq_mean

        def return_std(self):
            return self.base.return_std()

        def health_delta(self, h):
            n = len(HEALTH_CHANNELS) * SIZE * SIZE
            planes = h[:, :n].reshape(-1, len(HEALTH_CHANNELS), SIZE, SIZE)
            z = self.conv(planes)
            pooled = torch.cat([z.mean(dim=(2, 3)), z.amax(dim=(2, 3)), h[:, n:]], dim=1)
            return self.head(pooled)

        def normalized(self, x):
            return self.base.normalized(x[:, :self.obs_dim]) + self.health_delta(x[:, self.obs_dim:])

        def forward(self, x):
            return self.base.return_mean + self.base.return_std() * self.normalized(x)

        def value_loss(self, x, returns):
            pred = self.normalized(x).view(-1)
            return 0.5 * ((pred - self.base.normalize_returns(returns.view(-1))) ** 2).mean()

    return HealthCritic(base)


def load_health_critic(path, obs_dim: int):
    torch = _torch()
    from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic

    sd = torch.load(path, map_location="cpu", weights_only=True)
    base = PrivilegedCritic(obs_dim, norm_obs=any(k.startswith("base.obs_normalizer") for k in sd), value_norm=True)
    critic = make_health_critic(base)
    critic.load_state_dict(sd, strict=True)
    return critic.eval()
