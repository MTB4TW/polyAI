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


def compute_vtrace_ragged(rewards, values, dones, ended_turn, gamma, lam, seg_offsets, boot_value, boot_done,
                          log_rhos, rho_bar=1.0, c_bar=1.0):
    """V-trace (Espeholt et al. 2018, IMPALA, eq. 1 and section 4.2) over the same ragged per-slot segments as
    compute_gae_ragged, for off-policy rollouts (ragged --vtrace). Returns (pg_advantages, vs, stats) in row order.

    log_rhos[r] = log pi(a_r | x_r) - log mu(a_r | x_r): the learner's current policy pi against the behaviour policy
    mu that sampled the row. With rho_r = min(rho_bar, exp(log_rhos[r])) and c_r = lam * min(c_bar, exp(log_rhos[r]))
    (lam as in the paper's remark on c_i = lambda min(1, pi/mu)), per segment and backwards in time:

        delta_t = rho_t (r_t + d_t V(x_{t+1}) - V(x_t))
        vs_t - V(x_t) = delta_t + d_t c_t (vs_{t+1} - V(x_{t+1}))

    where d_t is the transition's discount times its non-terminal flag (gamma, or gamma-per-turn through ended_turn,
    and 0 when the next row starts an episode, exactly as compute_gae_ragged), and after a segment's last row
    V(x_{t+1}) = vs_{t+1} = boot_value. The policy-gradient advantage is rho_t (r_t + d_t vs_{t+1} - V(x_t)).

    On-policy (log_rhos == 0, so rho = 1 and c = lam) vs is bitwise compute_gae_ragged's returns (the TD(lambda)
    targets; with lam = 1 the n-step Bellman targets, as the paper states), and with lam = 1 the advantages equal
    GAE's (up to rounding). stats: rho_mean, rho_clipped_frac (log pi/mu > log rho_bar + 1e-4, so that the noise of a
    recompute in other batch shapes does not count), abs_log_rho_mean, abs_log_rho_max.
    Works on numpy arrays or torch tensors (any device)."""
    import numpy as np
    index, lengths = ragged_layout(seg_offsets)
    S = lengths.shape[0]
    L = index.shape[0]
    is_torch = hasattr(rewards, "detach")
    B = int(rewards.shape[0])
    if B != int(lengths.sum()):
        raise ValueError(f"{B} rows but seg_offsets cover {int(lengths.sum())}")
    if int(log_rhos.shape[0]) != B:
        raise ValueError(f"log_rhos has {int(log_rhos.shape[0])} rows, expected {B}")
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
        lr = torch.as_tensor(log_rhos, device=dev).to(dt)
        ratio = torch.exp(lr)
        rho_f, c_f = torch.clamp(ratio, max=float(rho_bar)), torch.clamp(ratio, max=float(c_bar))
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
        lr = np.asarray(log_rhos).astype(dt, copy=False)
        ratio = np.exp(lr)
        rho_f, c_f = np.minimum(ratio, dt.type(rho_bar)), np.minimum(ratio, dt.type(c_bar))
    if bv.shape[0] != S or bd.shape[0] != S:
        raise ValueError(f"boot_value/boot_done must have one entry per segment ({S})")
    r, v, d = lay(rewards), lay(values), lay(dones)
    rho, cs = lay(rho_f), lay(c_f)
    if ended_turn is None:
        disc = None
    else:
        e = lay(ended_turn)
        disc = e * gamma + (1 - e * 1.0) * 1.0  # per_turn_discounts, on the laid-out rows
    last = np.zeros((L, S), dtype=bool)
    if S:
        nz = lengths > 0
        last[lengths[nz] - 1, np.flatnonzero(nz)] = True
    nv = zeros((L, S))
    nd = zeros((L, S))
    if L > 1:
        nv[:-1] = v[1:]
        nd[:-1] = d[1:]
    if is_torch:
        last_t = torch.as_tensor(last, device=dev)
        nv = torch.where(last_t, bv.unsqueeze(0).expand(L, S), nv)
        nd = torch.where(last_t, bd.unsqueeze(0).expand(L, S), nd)
        nd = torch.where(valid, nd, torch.ones((), dtype=dt, device=dev))
    else:
        nv = np.where(last, np.broadcast_to(bv[None, :], (L, S)), nv)
        nd = np.where(last, np.broadcast_to(bd[None, :], (L, S)), nd)
        nd = np.where(valid, nd, 1)
    acc = zeros((L, S))  # vs - V
    pg = zeros((L, S))
    for t in reversed(range(L)):
        nextnonterminal = 1.0 - nd[t]
        discount = gamma if disc is None else disc[t]
        delta = rho[t] * (r[t] + discount * nv[t] * nextnonterminal - v[t])
        # nxt is vs_{t+1} - V(x_{t+1}) of the same segment, 0 after its last row (vs = V there: the bootstrap)
        if t == L - 1:
            nxt = zeros((S,))
        else:
            nxt = torch.where(last_t[t], zeros((S,)), acc[t + 1]) if is_torch else np.where(last[t], dt.type(0), acc[t + 1])
        # written as GAE's `delta + gamma * lam * nonterminal * lastgaelam` with lastgaelam -> c_t (vs_{t+1} - V_{t+1})
        # so that c = 1 (on-policy) reproduces compute_gae_ragged bit for bit
        acc[t] = delta + discount * lam * nextnonterminal * (cs[t] * nxt)
        pg[t] = rho[t] * (r[t] + discount * (nv[t] + nxt) * nextnonterminal - v[t])
    adv_out, vs_out = zeros((B,)), zeros((B,))
    clip_at = float(np.log(rho_bar)) + 1e-4  # rows truncated by more than forward-shape noise
    if is_torch:
        sel = idx[valid]
        adv_out[sel] = pg[valid]
        vs_out[sel] = acc[valid]
        vs_out = vs_out + torch.as_tensor(values, device=dev).to(dt)
        a = lr.detach().abs()
        stats = {"rho_mean": float(rho_f.mean().item()) if B else 0.0,
                 "rho_clipped_frac": float((lr > clip_at).to(dt).mean().item()) if B else 0.0,
                 "abs_log_rho_mean": float(a.mean().item()) if B else 0.0,
                 "abs_log_rho_max": float(a.max().item()) if B else 0.0}
    else:
        adv_out[index[valid]] = pg[valid]
        vs_out[index[valid]] = acc[valid]
        vs_out = vs_out + np.asarray(values).astype(dt, copy=False)
        a = np.abs(lr)
        stats = {"rho_mean": float(rho_f.mean()) if B else 0.0,
                 "rho_clipped_frac": float((lr > clip_at).mean()) if B else 0.0,
                 "abs_log_rho_mean": float(a.mean()) if B else 0.0,
                 "abs_log_rho_max": float(a.max()) if B else 0.0}
    return adv_out, vs_out, stats
