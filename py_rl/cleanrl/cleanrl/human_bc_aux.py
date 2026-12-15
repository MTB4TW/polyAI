"""Auxiliary behaviour-cloning loss on human moves during PPO (`--human-bc-data DIR`, default off; ppo.py and
ppo_batched.py --scheduler ragged, both through ppo_update.run_ppo_update, CHANGELOG 128 / 162).

At every PPO minibatch (outside the critic warm-up) the loss gains

    coef(t) * weighted_cross_entropy(pi(. | s_h), a_h)   over the legal slots of a human position s_h

on `--human-bc-batch` positions drawn uniformly from the human shards (tools/human_recover.py or
tools/human_replay.py output), weighted by Elo (tools/human_bc.elo_weights, `--human-bc-weighting`). coef(t) starts at
`--human-bc-coef` and decays linearly to 0 over `--human-bc-decay-steps` environment steps (0: constant). Games held
out by tools/human_bc.split_games (`--human-bc-held-out`, the same split tools/human_bc.py scores on) are never trained
on. The shards are loaded once at start-up and must match the run's action interface (environment version without
the engine marker, observation and legal-feature sizes). Training only: what a checkpoint sees and does is unchanged.

The human batch is separate from the PPO rows (it is drawn whatever --adv-filter-* kept) and is drawn from a generator
seeded by (--seed, iteration) at the start of each update (update_rng), so the draws do not touch numpy's or torch's
global generators (the PPO shuffle and the rollout sampler are unchanged) and a --resume run draws the same batches
for the same iterations. The update runs it on the learner's device (under --async-update in the learner thread,
inside its DeviceTurn on MPS).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

HUMAN_BC_LOSS_VERSION = "human_bc_aux_v1"


class HumanBCAux:
    def __init__(self, folders: Sequence[str], *, coef: float, decay_steps: int = 0, batch: int = 256,
                 weighting: str = "sigmoid", held_out: float = 0.2, split_salt: int = 0, seed: int = 0,
                 device="cpu", expected_meta: Optional[dict] = None):
        from tools import human_bc as hb

        self.hb = hb
        self.folders = [str(f) for f in folders]
        # obs / feats held sparse (exact; ~90 KB per position dense on the 11x11 interface, ~7x less sparse); the
        # network gets the same float32 rows either way (padded_batch / batch_tensors), so the loss is the same
        self.data = hb.load_shards(self.folders, compact=True)
        self.obs_dtype = "sparse float32"
        if expected_meta is not None:
            self.check_interface(expected_meta)
        self.weights = hb.elo_weights(self.data.elo, self.data.won, weighting, stored=self.data.stored_weight)
        held = hb.split_games(self.data.game_keys(), held_out, split_salt)
        self.rows = np.flatnonzero(~held)
        if len(self.rows) == 0:
            raise RuntimeError("--human-bc-data: every human game is held out; lower --human-bc-held-out")
        self.coef, self.decay_steps, self.batch = float(coef), int(decay_steps), int(batch)
        self.weighting, self.held_out, self.split_salt = weighting, float(held_out), int(split_salt)
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.device = device

    def update_rng(self, iteration: int) -> np.random.Generator:
        """The generator of one update's human batches: depends only on (seed, iteration), so it survives --resume."""
        return np.random.default_rng([self.seed & 0xFFFFFFFF, int(iteration) & 0xFFFFFFFF, 0x4855424D])

    def describe(self) -> str:
        return (f"[HUMAN_BC] {self.data.n} positions ({len(self.rows)} trained on) coef={self.coef} "
                f"decay_steps={self.decay_steps} batch={self.batch} weighting={self.weighting} "
                f"({self.obs_dtype}: {(self.data.obs.nbytes + self.data.feats.nbytes) / 2**20:.0f} MiB)")

    def check_interface(self, meta: dict) -> None:
        from py_rl.cleanrl.cleanrl.anchor_kl import _base_version

        want = meta.get("phase1_environment_version")
        have = self.data.meta.get("phase1_environment_version")
        if want and have and _base_version(want) != _base_version(have):
            raise RuntimeError(f"--human-bc-data: shards encoded for {have!r}, the run is {want!r}; rebuild them with "
                               "tools/human_recover.py --model <a checkpoint of this interface>")
        if meta.get("observation_dim") is not None and int(meta["observation_dim"]) != self.data.obs.shape[1]:
            raise RuntimeError(f"--human-bc-data: observation size {self.data.obs.shape[1]} != {meta['observation_dim']}")
        fd = meta.get("legal_action_feature_dim")
        if fd is not None and int(fd) != self.data.feats.shape[1]:
            raise RuntimeError(f"--human-bc-data: legal-action feature size {self.data.feats.shape[1]} != {fd}")
        mx = meta.get("max_legal_actions")
        if mx is not None and int(self.data.count.max()) > int(mx):
            raise RuntimeError(f"--human-bc-data: a position has {int(self.data.count.max())} legal actions > {mx}")

    def coef_at(self, global_step: int) -> float:
        if self.decay_steps <= 0:
            return self.coef
        return self.coef * max(0.0, 1.0 - float(global_step) / float(self.decay_steps))

    def loss(self, agent, rng: Optional[np.random.Generator] = None, device=None) -> torch.Tensor:
        """The weighted BC cross-entropy of `agent` on one random batch of training positions (with gradients).
        rng: the generator to draw the batch from (default: this object's own); device: default self.device."""
        rng = self.rng if rng is None else rng
        rows = np.sort(rng.choice(self.rows, size=min(self.batch, len(self.rows)), replace=False))
        tb = self.hb.batch_tensors(self.data, rows, self.weights, self.device if device is None else device)
        dist = self.hb.policy_distribution(agent, tb)
        return self.hb.bc_loss_torch(dist.logits.float(), tb.valid, tb.teacher, tb.weight)

    def metadata(self) -> dict:
        return {"loss": HUMAN_BC_LOSS_VERSION, "data": self.folders, "shard_files": len(self.data.files),
                "positions": int(self.data.n), "train_positions": int(len(self.rows)), "coef": self.coef,
                "decay_steps": self.decay_steps, "batch": self.batch, "weighting": self.weighting,
                "held_out": self.held_out, "split_salt": self.split_salt, "storage": self.obs_dtype,
                "environment_version": self.data.meta.get("phase1_environment_version")}


def from_args(args, device, expected_meta: Optional[dict]) -> Optional[HumanBCAux]:
    """The auxiliary loss for a ppo.py run, or None when --human-bc-data is unset or --human-bc-coef is 0."""
    if not getattr(args, "human_bc_data", None) or float(getattr(args, "human_bc_coef", 0.0)) <= 0.0:
        return None
    folders = [f for f in str(args.human_bc_data).split(",") if f]
    return HumanBCAux(folders, coef=args.human_bc_coef, decay_steps=args.human_bc_decay_steps,
                      batch=args.human_bc_batch, weighting=args.human_bc_weighting, held_out=args.human_bc_held_out,
                      seed=int(args.seed), device=device, expected_meta=expected_meta)


__all__ = ["HUMAN_BC_LOSS_VERSION", "HumanBCAux", "from_args"]
