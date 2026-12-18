"""Placement cross-entropy for the per-seat heads (ppo.py --seat-placement-coef C; nplayers, docs/tribes-maps/REPORT.md
section 4.10 item 4).

The per-seat value head of spatial_resnet_any ("+nseat_value", one logit per seat: who finishes first) learned only
through the PPO value loss on V = 2 p_0 - 1, and not at all under --privileged-critic, whose value replaces the
policy's in GAE and in the value loss. This module gives the seat heads their own supervised target, the game's final
ranking, as in vector-valued multiplayer AlphaZero (Petosa & Balch 2019), so they train whatever critic is in use:

- "+nseat_value" (win head, logits [B, 4] over seats): cross-entropy to the first-place marginal of the final
  ranking (one-hot on the winner; uniform over the seats tied for first, e.g. every survivor of a timeout).
- "+seat_rank" (ranking head, logits [B, 4 seats, 4 places]): per present seat, cross-entropy over places to that
  seat's final place; a group of m seats tied at mean place q holds the places q - (m-1)/2 .. q + (m-1)/2, so each
  of them gets 1/m on each of those places (n_players.placements gives ties their mean place).

Seat j is the seat j places after the learner in turn order (0 = the learner): the order of the opponent slots.

Labels. The env writes every seat's place at the game's end into the final info (`polybots_place_off0..3`,
POLYVISION_N_PLAYERS=1; a game without them is read from `combat_outcome` as a 2-seat game: win 1/2, loss 2/1,
timeout 1.5/1.5). `row_place_targets` gives each rollout row the places of the game it belongs to: walking each
slot's time-ordered segment backwards, the k-th row whose step ended a game takes that slot's k-th final info, and
every earlier row of the same game takes it too. Rows of games still running at the rollout's end have no label
(NaN) and are left out of the loss (a Monte-Carlo target; nothing is bootstrapped).

The loss is skipped during the critic warm-up (as the other auxiliary losses) and with no labelled row in the
minibatch. Off (C = 0, the default) nothing here runs.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

N_SEATS = 4  # spatial_any.N_MAX_SEATS
PLACE_INFO_KEY = "polybots_place_off{}"
SEATS_INFO_KEY = "polybots_n_seats"


def places_from_info(info: dict) -> Optional[np.ndarray]:
    """float32 [N_SEATS] places by seat offset (0 = the learner; 0.0 for absent seats) from a final info, or None
    when the info names no outcome."""
    if not isinstance(info, dict):
        return None
    out = np.zeros(N_SEATS, dtype=np.float32)
    if PLACE_INFO_KEY.format(0) in info:
        n = int(info.get(SEATS_INFO_KEY, 0) or 0)
        for k in range(N_SEATS):
            v = info.get(PLACE_INFO_KEY.format(k))
            out[k] = float(v) if v is not None and (n == 0 or k < n) else 0.0
        if int((out > 0).sum()) < 2:
            return None
        return out
    o = info.get("combat_outcome")
    if o == "win":
        out[:2] = (1.0, 2.0)
    elif o == "loss":
        out[:2] = (2.0, 1.0)
    elif o == "timeout":
        out[:2] = (1.5, 1.5)
    else:
        return None
    return out


def row_place_targets(slots: np.ndarray, done_next: np.ndarray, seg_off: np.ndarray, seg_slots: np.ndarray,
                      final_infos: Iterable) -> Tuple[np.ndarray, dict]:
    """(targets float32 [n, N_SEATS], stats): each row's game places (NaN rows: the game had not ended by the
    rollout's end, or its final info named no outcome). Rows are in segment order (RolloutStore.segment_order):
    `slots` / `done_next` per row, `seg_off` [S + 1] segment offsets, `seg_slots` [S] each segment's slot.
    final_infos: [(slot, info)] in the order the games ended (RaggedBatch.final_infos)."""
    n = int(np.asarray(slots).shape[0])
    out = np.full((n, N_SEATS), np.nan, dtype=np.float32)
    by_slot: Dict[int, List[Optional[np.ndarray]]] = {}
    for slot, info in final_infos:
        by_slot.setdefault(int(slot), []).append(places_from_info(info))
    done_next = np.asarray(done_next, dtype=bool)
    stats = {"games": 0, "mismatched_slots": 0}
    for s in range(len(seg_slots)):
        lo, hi = int(seg_off[s]), int(seg_off[s + 1])
        finals = by_slot.get(int(seg_slots[s]), [])
        ends = np.flatnonzero(done_next[lo:hi])
        if len(ends) != len(finals):  # never expected; the slot's rows stay unlabelled rather than mislabelled
            stats["mismatched_slots"] += 1
            continue
        start = lo
        for e, places in zip(ends, finals):
            end = lo + int(e) + 1
            if places is not None:
                out[start:end] = places
                stats["games"] += 1
            start = end
    return out, stats


def rank_targets(places: torch.Tensor) -> torch.Tensor:
    """[B, N_SEATS, N_SEATS] soft targets over places (index p - 1) per seat from places [B, N_SEATS] (0 = absent seat:
    an all-zero row). Ties at mean place q among m seats spread 1/m over places q - (m-1)/2 .. q + (m-1)/2."""
    pl = places.float()
    present = pl > 0
    tie = (pl.unsqueeze(2) == pl.unsqueeze(1)) & present.unsqueeze(2) & present.unsqueeze(1)
    m = tie.sum(dim=2).clamp_min(1).float()                       # [B, S] seats sharing each seat's place
    lo = pl - (m - 1.0) / 2.0
    hi = pl + (m - 1.0) / 2.0
    p = torch.arange(1, N_SEATS + 1, device=pl.device, dtype=torch.float32).view(1, 1, -1)
    inside = (p >= lo.unsqueeze(-1) - 1e-4) & (p <= hi.unsqueeze(-1) + 1e-4) & present.unsqueeze(-1)
    return inside.float() / m.unsqueeze(-1)


def win_targets(places: torch.Tensor) -> torch.Tensor:
    """[B, N_SEATS] soft target over seats for "who finishes first": the place-1 column of rank_targets, normalised
    (uniform over the seats tied for first)."""
    first = rank_targets(places)[..., 0]
    return first / first.sum(dim=1, keepdim=True).clamp_min(1e-8)


def _soft_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """-sum target * log_softmax(logits) over the last axis; -inf logits (masked seats / places) carry zero target."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    logp = torch.where(target > 0, logp, torch.zeros_like(logp))
    return -(target * logp).sum(dim=-1)


class SeatPlacementAux:
    """Labels of one rollout batch ([B, N_SEATS] places, NaN rows unlabelled); `loss` per minibatch, `scalars` once."""

    def __init__(self, places: torch.Tensor):
        self.places = places.float()
        self.labelled = torch.isfinite(self.places).all(dim=1)
        self.n_seats = (torch.nan_to_num(self.places, nan=0.0) > 0).sum(dim=1)
        self.sums = {"ce_win": [0.0, 0], "ce_rank": [0.0, 0], "win_acc": [0.0, 0], "brier_win0": [0.0, 0],
                     "rank0_acc": [0.0, 0], "exp_reward0_err": [0.0, 0]}
        self.rows_labelled = int(self.labelled.sum())
        self.rows = int(self.places.shape[0])

    def loss(self, win_logits, rank_logits, mb_inds, record: bool = False):
        """The minibatch's placement cross-entropy (win head + ranking head, each the mean over labelled rows), or
        None without a labelled row or a seat head."""
        idx = torch.as_tensor(np.asarray(mb_inds), device=self.places.device, dtype=torch.long)
        lab = self.labelled[idx]
        if not bool(lab.any()) or (win_logits is None and rank_logits is None):
            return None
        pl = self.places[idx][lab]
        n = self.n_seats[idx][lab]
        seat = torch.arange(N_SEATS, device=pl.device).unsqueeze(0)
        total = None
        if win_logits is not None:
            wl = win_logits.float()[lab].masked_fill(seat >= n.view(-1, 1), float("-inf"))
            tgt = win_targets(pl)
            ce = _soft_ce(wl, tgt).mean()
            total = ce
            self._add("ce_win", float(ce.detach()), int(lab.sum()))
            if record:
                with torch.no_grad():
                    p = torch.softmax(wl, dim=-1)
                    hit = tgt.gather(1, p.argmax(dim=1, keepdim=True)).squeeze(1) > 0
                    self._add("win_acc", float(hit.float().mean()), int(lab.sum()))
                    self._add("brier_win0", float(((p[:, 0] - tgt[:, 0]) ** 2).mean()), int(lab.sum()))
        if rank_logits is not None:
            rl = rank_logits.float()[lab]
            place = torch.arange(N_SEATS, device=pl.device).view(1, 1, -1)
            rl = rl.masked_fill(place >= n.view(-1, 1, 1), float("-inf"))
            tgt = rank_targets(pl)
            present = (pl > 0).float()
            per_seat = _soft_ce(torch.where(present.unsqueeze(-1) > 0, rl, torch.zeros_like(rl)), tgt)
            ce = ((per_seat * present).sum(dim=1) / present.sum(dim=1).clamp_min(1.0)).mean()
            total = ce if total is None else total + ce
            self._add("ce_rank", float(ce.detach()), int(lab.sum()))
            if record:
                with torch.no_grad():
                    p0 = torch.softmax(rl[:, 0], dim=-1)
                    hit = tgt[:, 0].gather(1, p0.argmax(dim=1, keepdim=True)).squeeze(1) > 0
                    self._add("rank0_acc", float(hit.float().mean()), int(lab.sum()))
                    from py_rl.cleanrl.cleanrl.spatial_any import placement_rewards
                    r = placement_rewards(n)
                    err = (p0 * r).sum(dim=1) - (tgt[:, 0] * r).sum(dim=1)
                    self._add("exp_reward0_err", float(err.abs().mean()), int(lab.sum()))
        return total

    def _add(self, key: str, value: float, n: int) -> None:
        if math.isfinite(value):
            self.sums[key][0] += value * n
            self.sums[key][1] += n

    def scalars(self) -> List[Tuple[str, float]]:
        out = [("seat_placement/rows_labelled_frac", self.rows_labelled / max(1, self.rows))]
        for k, (s, n) in self.sums.items():
            if n:
                out.append((f"seat_placement/{k}", s / n))
        return out


def seat_heads_of(agent) -> Tuple[bool, bool]:
    """(has the win head, has the ranking head) of a (possibly wrapped) agent."""
    pol = getattr(agent, "policy", agent)
    return bool(getattr(pol, "nseat_value", False)), bool(getattr(pol, "seat_rank", False))


def check_args(args, network_arch: str) -> None:
    """--seat-placement-coef > 0 needs a seat head ("+nseat_value" or "+seat_rank") on spatial_resnet_any."""
    coef = float(getattr(args, "seat_placement_coef", 0.0) or 0.0)
    if coef <= 0.0:
        return
    from py_rl.cleanrl.cleanrl.spatial_any import NSEAT_VALUE_ARCH_SUFFIX, SEAT_RANK_ARCH_SUFFIX, parse_any_arch
    arch = str(network_arch)
    is_any, nseat, _ = parse_any_arch(arch)
    suffixes = {"+" + p for p in arch.split("+")[1:]}
    if not is_any or not (nseat or SEAT_RANK_ARCH_SUFFIX in suffixes):
        raise SystemExit(f"--seat-placement-coef needs --network-arch spatial_resnet_any with "
                         f"{NSEAT_VALUE_ARCH_SUFFIX} and/or {SEAT_RANK_ARCH_SUFFIX} (got {arch})")
