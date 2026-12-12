"""Generalized advantage estimation, with optional per-step discounts.

Kept free of torch imports so it can be unit-tested with numpy; it works on torch tensors or numpy
arrays of shape [num_steps, num_envs].
"""

END_TURN_GLOBAL_ID = 0  # stable global action ID of END_TURN in the flat-v1 catalog


def compute_gae(rewards, values, dones, next_value, next_done, gamma, gae_lambda, step_discounts=None):
    """Return (advantages, returns).

    dones[t] marks that the observation at step t starts a new episode (CleanRL convention);
    next_value/next_done describe the state after the last stored step.
    step_discounts[t], if given, replaces gamma for the transition after step t. With
    per-turn discounting it is gamma when step t ended the turn and 1.0 otherwise.
    """
    num_steps = rewards.shape[0]
    advantages = rewards * 0
    lastgaelam = 0
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            nextnonterminal = 1.0 - next_done
            nextvalues = next_value
        else:
            nextnonterminal = 1.0 - dones[t + 1]
            nextvalues = values[t + 1]
        discount = gamma if step_discounts is None else step_discounts[t]
        delta = rewards[t] + discount * nextvalues * nextnonterminal - values[t]
        advantages[t] = lastgaelam = delta + discount * gae_lambda * nextnonterminal * lastgaelam
    return advantages, advantages + values


def per_turn_discounts(actions, gamma, end_turn_id=END_TURN_GLOBAL_ID):
    """gamma where the selected global action is END_TURN, else 1.0 (same type as `actions`)."""
    ended_turn = (actions == end_turn_id)
    return ended_turn * gamma + (1 - ended_turn * 1.0) * 1.0


def _as_index(x):
    """A numpy int64 array from a list, numpy array or (CPU or device) torch tensor."""
    import numpy as np
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.int64)


def ragged_layout(seg_offsets):
    """(index [L, S], lengths [S]) for rows grouped into S contiguous segments (seg_offsets int64[S+1]): index[t, s]
    is the row of step t of segment s, or -1 past the segment's end (left-aligned, time ascending)."""
    import numpy as np
    off = _as_index(seg_offsets)
    lengths = np.diff(off)
    if (lengths < 0).any():
        raise ValueError("seg_offsets must be non-decreasing")
    L = int(lengths.max()) if lengths.size else 0
    t = np.arange(L, dtype=np.int64)[:, None]
    index = np.where(t < lengths[None, :], off[:-1][None, :] + t, -1)
    return index, lengths


def compute_gae_ragged(rewards, values, dones, ended_turn, gamma, lam, seg_offsets, boot_value, boot_done):
    """GAE over ragged per-slot segments (batched-pipeline plan M3). Returns (advantages, returns) in row order.

    Rows are grouped into S segments, rows seg_offsets[s]:seg_offsets[s+1] being one slot's learner rows in time
    order (they may cross episode boundaries). dones[r] marks that row r's observation starts an episode (CleanRL
    convention, as compute_gae); boot_value[s] / boot_done[s] describe the state after segment s's last row (the
    slot's observation at the end of the rollout and whether it starts a new episode). ended_turn[r] (or None)
    selects gamma-per-turn: the transition after row r is discounted by gamma when r ended the turn, else 1.0
    (per_turn_discounts); with None every transition uses gamma.

    The arithmetic is compute_gae's, element for element, run over a [L, S] left-aligned layout: with S equal
    segments of length T, the result is bitwise equal to compute_gae on the [T, S] arrays. Works on numpy arrays or
    torch tensors (any device); segments with no rows are allowed.
    """
    import numpy as np
    index, lengths = ragged_layout(seg_offsets)
    S = lengths.shape[0]
    L = index.shape[0]
    is_torch = hasattr(rewards, "detach")
    B = int(rewards.shape[0])
    if B != int(lengths.sum()):
        raise ValueError(f"{B} rows but seg_offsets cover {int(lengths.sum())}")
    if is_torch:
        import torch
        dev, dt = rewards.device, rewards.dtype
        idx = torch.as_tensor(index, device=dev)
        valid = idx >= 0
        safe = idx.clamp(min=0)

        def lay(x):
            x = torch.as_tensor(x, device=dev).to(dt)
            return torch.where(valid, x[safe], torch.zeros((), dtype=dt, device=dev))

        bv = torch.as_tensor(boot_value, device=dev).to(dt).reshape(-1)
        bd = torch.as_tensor(boot_done, device=dev).to(dt).reshape(-1)
        zeros = lambda shape: torch.zeros(shape, dtype=dt, device=dev)  # noqa: E731
    else:
        dt = np.asarray(rewards).dtype
        valid = index >= 0
        safe = np.maximum(index, 0)

        def lay(x):
            x = np.asarray(x).astype(dt, copy=False)
            return np.where(valid, x[safe], dt.type(0))

        bv = np.asarray(boot_value).astype(dt, copy=False).reshape(-1)
        bd = np.asarray(boot_done).astype(dt, copy=False).reshape(-1)
        zeros = lambda shape: np.zeros(shape, dtype=dt)  # noqa: E731
    if bv.shape[0] != S or bd.shape[0] != S:
        raise ValueError(f"boot_value/boot_done must have one entry per segment ({S})")
    r, v, d = lay(rewards), lay(values), lay(dones)
    if ended_turn is None:
        disc = None
    else:
        e = lay(ended_turn)
        disc = e * gamma + (1 - e * 1.0) * 1.0  # per_turn_discounts, on the laid-out rows
    # Next value / non-terminal flag of each step: the segment's next row, or the bootstrap at its last row.
    last = np.zeros((L, S), dtype=bool)
    if S:
        nz = lengths > 0
        last[lengths[nz] - 1, np.flatnonzero(nz)] = True
    if is_torch:
        last_t = torch.as_tensor(last, device=dev)
        nv = zeros((L, S))
        nd = zeros((L, S))
        if L > 1:
            nv[:-1] = v[1:]
            nd[:-1] = d[1:]
        nv = torch.where(last_t, bv.unsqueeze(0).expand(L, S), nv)
        nd = torch.where(last_t, bd.unsqueeze(0).expand(L, S), nd)
    else:
        nv = zeros((L, S))
        nd = zeros((L, S))
        if L > 1:
            nv[:-1] = v[1:]
            nd[:-1] = d[1:]
        nv = np.where(last, np.broadcast_to(bv[None, :], (L, S)), nv)
        nd = np.where(last, np.broadcast_to(bd[None, :], (L, S)), nd)
    nd = np.where(valid, nd, 1) if not is_torch else torch.where(valid, nd, torch.ones((), dtype=dt, device=dev))
    adv = zeros((L, S))
    lastgaelam = 0
    for t in reversed(range(L)):
        nextnonterminal = 1.0 - nd[t]
        discount = gamma if disc is None else disc[t]
        delta = r[t] + discount * nv[t] * nextnonterminal - v[t]
        adv[t] = lastgaelam = delta + discount * lam * nextnonterminal * lastgaelam
    out = zeros((B,))
    if is_torch:
        out[idx[valid]] = adv[valid]
        return out, out + torch.as_tensor(values, device=dev).to(dt)
    out[index[valid]] = adv[valid]
    return out, out + np.asarray(values).astype(dt, copy=False)
