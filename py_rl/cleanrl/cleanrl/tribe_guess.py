"""Auxiliary loss for the opponent-tribe guess head (ppo.py --opponent-tribe-aux-coef, CHANGELOG 123).

The head (SpatialResNetAgent(opponent_tribe_guess=True), network_arch "...+tribe_guess") predicts the opponent's
tribe, 16-way over the game's tribe ids, from the policy's own features. Its label is the opponent's one-hot in the
privileged observation, which shows the tribe whether or not we have met it (a training-time label only: the policy
never sees the privileged observation). The policy observation's "opponent_met" bit and turn scalar split the
accuracy into before / after first contact and by turn.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from pol_env.Tribes.py.environment_contract import (
    N_GAME_TRIBES, TRIBE_MET_OFFSET, TRIBE_OPPONENT_OFFSET, observation_layout,
)

# Turn-scalar position inside the economy scalars (register_env._dict_to_array: stars, spt, turn / max_turns, ...).
TURN_FRACTION_OFFSET = 2


def layout_for_dim(dim: int, width: int = 11, height: int = 11):
    """The observation layout whose size is `dim`: the plain width x height layout, or under POLYVISION_ANY_SIZE=1 the
    any-size layout padded to P (8..30), whose tribe block and turn scalar sit elsewhere (CHANGELOG 192). Raises when
    nothing matches, so the aux loss can never read unrelated columns."""
    from pol_env.Tribes.py.environment_contract import resolve_any_size

    candidates = [observation_layout(width, height)]
    if resolve_any_size():
        candidates = [observation_layout(p, p, any_size=True) for p in range(8, 31)] + candidates
    dims = [int(dim)]
    from py_rl.cleanrl.cleanrl.strategy_z import STRATZ_DIM, stratz_enabled
    if stratz_enabled():  # strategy z appends STRATZ_DIM columns after the layout (CHANGELOG 215, 223)
        dims.append(int(dim) - STRATZ_DIM)
    for d in dims:
        for layout in candidates:
            if int(layout.expected_obs_dim) == d:
                return layout
    raise RuntimeError(f"opponent-tribe guess: no observation layout has {dim} values "
                       f"(any_size={resolve_any_size()}); cannot locate the tribe block")


class TribeGuessAux:
    """Labels and contact state of one rollout batch; `loss` per minibatch, `scalars` once per update."""

    def __init__(self, b_obs: torch.Tensor, b_priv_obs: torch.Tensor, max_turns: int = 20, width: int = 11,
                 height: int = 11, all_slots: bool = False):
        layout = layout_for_dim(int(b_obs.shape[1]), width, height)
        priv_layout = layout_for_dim(int(b_priv_obs.shape[1]), width, height)
        if layout.tribe_scalar_end <= layout.tribe_scalar_start or \
                priv_layout.tribe_scalar_end <= priv_layout.tribe_scalar_start:
            raise RuntimeError("the opponent-tribe guess needs POLYVISION_TRIBE_INPUTS=1")
        start = priv_layout.tribe_scalar_start + TRIBE_OPPONENT_OFFSET
        onehot = b_priv_obs[:, start:start + N_GAME_TRIBES].float()
        self.labelled = onehot.sum(dim=1) > 0.5          # a known opponent tribe
        self.label = onehot.argmax(dim=1)
        self.met = b_obs[:, layout.tribe_scalar_start + TRIBE_MET_OFFSET].float() > 0.5
        frac = b_obs[:, layout.economy_scalar_start + TURN_FRACTION_OFFSET].float()
        self.turn = torch.round(frac * float(max_turns)).long().clamp(0, int(max_turns))
        self.max_turns = int(max_turns)
        self.ce_sum, self.ce_n = 0.0, 0
        self.correct: Dict[Tuple[bool, int], List[int]] = {}  # (met, turn) -> [correct, total]
        # --opponent-tribe-aux-all-slots (nplayers): opponent slots 1.. of the N-player observation as well; each
        # slot's label is its tribe one-hot in the privileged observation's opponent slots (every seat's tribe under
        # POLYVISION_ALL_OPPONENT_VIEWS=1, otherwise only met seats'), present where the policy observation has the
        # slot, met from the policy observation's slot. Off (the default): slot 0 only, exactly as before.
        self.all_slots = bool(all_slots)
        self.slot_correct: Dict[bool, List[int]] = {}
        if self.all_slots:
            from pol_env.Tribes.py import environment_contract as EC
            if int(layout.opponent_slot_scalar_end) <= int(layout.opponent_slot_scalar_start) or \
                    int(priv_layout.opponent_slot_scalar_end) <= int(priv_layout.opponent_slot_scalar_start):
                raise RuntimeError("--opponent-tribe-aux-all-slots needs the N-player observation (POLYVISION_N_PLAYERS=1)")
            k, d = EC.OPPONENT_SLOTS, EC.OPPONENT_SLOT_DIM
            a0, p0 = int(layout.opponent_slot_scalar_start), int(priv_layout.opponent_slot_scalar_start)
            o = b_obs[:, a0:a0 + k * d].float().reshape(-1, k, d)[:, 1:]
            po = b_priv_obs[:, p0:p0 + k * d].float().reshape(-1, k, d)[:, 1:]
            slot_onehot = po[..., EC.OPP_TRIBE_OFFSET:EC.OPP_TRIBE_OFFSET + N_GAME_TRIBES]
            present = o[..., EC.OPP_SEAT_OFFSET:EC.OPP_SEAT_OFFSET + 3].sum(dim=-1) > 0.5
            self.slot_labelled = present & (slot_onehot.sum(dim=-1) > 0.5)   # [N, K-1]
            self.slot_label = slot_onehot.argmax(dim=-1)
            self.slot_met = o[..., EC.OPP_MET_OFFSET] > 0.5

    def loss(self, logits: torch.Tensor, mb_inds, record: bool = False, slot_logits: torch.Tensor = None):
        """Cross-entropy over the minibatch's labelled steps, balanced between before and after contact: the mean of
        the two groups' means (after contact the answer is in the inputs, and those steps are most of the batch, so a
        plain mean would leave the pre-contact guess, the one that matters, barely trained). None without labels.
        With `record`, add the minibatch's predictions to the accuracy counts."""
        if logits is None:
            raise RuntimeError("the network has no opponent-tribe guess head (network_arch ...+tribe_guess)")
        idx = torch.as_tensor(mb_inds, device=self.label.device, dtype=torch.long)
        lab = self.labelled[idx]
        if self.all_slots and slot_logits is not None:
            return self._loss_all_slots(slot_logits, idx, lab, record)
        if not bool(lab.any()):
            return None
        target = self.label[idx][lab]
        pred = logits.float()[lab]
        per_step = F.cross_entropy(pred, target, reduction="none")
        met = self.met[idx][lab]
        ce = torch.stack([per_step[m].mean() for m in (~met, met) if bool(m.any())]).mean()
        self.ce_sum += float(ce.item()) * int(lab.sum())
        self.ce_n += int(lab.sum())
        if record:
            with torch.no_grad():
                hit = (pred.argmax(dim=1) == target).cpu().numpy()
                met = self.met[idx][lab].cpu().numpy()
                turn = self.turn[idx][lab].cpu().numpy()
                for h, m, t in zip(hit, met, turn):
                    c = self.correct.setdefault((bool(m), int(t)), [0, 0])
                    c[0] += int(h)
                    c[1] += 1
        return ce

    def _loss_all_slots(self, slot_logits, idx, lab, record: bool):
        """The balanced cross-entropy over every labelled (step, slot) pair of the minibatch: slot 0 as `loss`, slots
        1.. from the N-player slots (slot_logits [B, K, 16], the head's per-slot logits)."""
        sl = slot_logits.float()
        preds, targets, mets = [sl[:, 0][lab]], [self.label[idx][lab]], [self.met[idx][lab]]
        slab = self.slot_labelled[idx]                                   # [B, K-1]
        preds.append(sl[:, 1:][slab])
        targets.append(self.slot_label[idx][slab])
        mets.append(self.slot_met[idx][slab])
        pred, target, met = torch.cat(preds), torch.cat(targets), torch.cat(mets)
        n = int(target.shape[0])
        if n == 0:
            return None
        per_step = F.cross_entropy(pred, target, reduction="none")
        ce = torch.stack([per_step[m].mean() for m in (~met, met) if bool(m.any())]).mean()
        self.ce_sum += float(ce.item()) * n
        self.ce_n += n
        if record:
            with torch.no_grad():
                n0 = int(lab.sum())
                hit = (pred.argmax(dim=1) == target).cpu().numpy()
                m_np, turn = met.cpu().numpy(), self.turn[idx][lab].cpu().numpy()
                for h, m, t in zip(hit[:n0], m_np[:n0], turn):  # slot 0: the same counts as `loss`
                    c = self.correct.setdefault((bool(m), int(t)), [0, 0])
                    c[0] += int(h)
                    c[1] += 1
                for h, m in zip(hit[n0:], m_np[n0:]):
                    c = self.slot_correct.setdefault(bool(m), [0, 0])
                    c[0] += int(h)
                    c[1] += 1
        return ce

    def scalars(self) -> List[Tuple[str, float]]:
        out: List[Tuple[str, float]] = []
        if self.ce_n:
            out.append(("tribe_guess/cross_entropy", self.ce_sum / self.ce_n))
        for met, name in ((False, "precontact"), (True, "postcontact")):
            rows = [v for (m, _), v in self.correct.items() if m == met]
            n = sum(v[1] for v in rows)
            if n:
                out.append((f"tribe_guess/acc_{name}", sum(v[0] for v in rows) / n))
                out.append((f"tribe_guess/steps_{name}", float(n)))
        for (met, turn), (hit, n) in sorted(self.correct.items()):
            if not met and n:
                out.append((f"tribe_guess/acc_precontact_turn_{turn:02d}", hit / n))
        for met, name in ((False, "precontact"), (True, "postcontact")):
            hit, n = self.slot_correct.get(met, (0, 0))
            if n:
                out.append((f"tribe_guess/acc_slots12_{name}", hit / n))
                out.append((f"tribe_guess/steps_slots12_{name}", float(n)))
        return out


def precontact_accuracy(scalars) -> float | None:
    """The overall pre-contact accuracy in a `scalars()` list, if any."""
    return next((v for k, v in scalars if k == "tribe_guess/acc_precontact"), None)
