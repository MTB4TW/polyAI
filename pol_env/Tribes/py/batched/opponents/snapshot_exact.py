"""Exact batched forward of a league snapshot (SpatialResNetAgent) for many slots (batched-pipeline plan M5h).

`SnapshotOpponent.act` runs `get_action_distribution` on ONE state: obs [1, D], legal rows [1, W, 161] at the legacy
width W (512). This module computes the same probability row for k states of one snapshot at once, bit for bit,
by keeping every floating-point operation's per-state arithmetic:

- **Convolutions.** On this CPU build (no oneDNN) a batch-1 `Conv2d` is `_slow_conv2d_forward`: unfold (im2col,
  [C*9, 121] in (channel, ky, kx) order), then ONE GEMM `out[O, 121] = bias + W[O, C*9] @ cols` (beta = 1 on the
  bias). Here the im2col of every state is written by plain copies (a strided view of a zero-padded buffer; no
  arithmetic) side by side as [C*9, k*121] and multiplied by the same weight with `torch.addmm(bias, W, cols)`: the
  same operand roles, the same K order, only a wider N. The unfold is what makes the batch-1 conv slow (~70% of it).
  ReLU and the residual add are elementwise.
- **Per-state layers.** Pooling, the spatial head, the scalar MLP and the fusion layer run per state on [1, ...]
  slices with the agent's own modules (they are ~5% of the cost; a [k, d] @ [d, e] GEMM is not guaranteed to give
  the [1, d] row's bits).
- **Action scorer.** The batch-1 call runs the feature encoder and the scorer on [W, d] row blocks, every row on its
  own (masked rows included). Here only the valid rows of all k states are packed, in blocks of exactly W rows (zero
  rows pad the last block), so every Linear sees the batch-1 GEMM shape [W, d]; tanh, embedding lookups, gathers and
  the masked fill are per element. The logits go back to a [k, W] tensor, invalid entries are set to -1e8 by the
  same `masked_fill`, and `Categorical` normalizes per row (the row-wise logsumexp / softmax of [k, W] equals the
  [1, W] call's).

Nothing above is assumed: `ExactForward.selftest()` compares, bitwise, this forward with the snapshot's own batch-1
`get_action_distribution` on synthetic states (sparse and dense obs, 1 to W legal rows, repeated states, k across
the chunk sizes) once per model, and the first `VERIFY_FIRST` live decisions per model are recomputed at batch 1 as
well; any differing bit turns the model's exact path off for the process (the pool then uses batch 1). A model
whose agent is not SpatialResNetAgent's own forward (an MLP snapshot, an overridden method, oneDNN convolutions on
another platform: the selftest fails) keeps batch 1.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

STATS = {"selftest_pass": 0, "selftest_fail": 0, "verified": 0, "verify_fail": 0, "states": 0, "calls": 0,
         "scorer_blocks": 0, "scorer_rows": 0}
VERIFY_FIRST = 32     # live decisions per model recomputed at batch 1 (any mismatch: the model goes back to batch 1)
CONV_CHUNK = 16       # states per conv pass (bounds the im2col buffer; columns are independent)


def eligible(agent) -> bool:
    """SpatialResNetAgent's own forward with the composed / local legal-feature scorer (or the per-id embedding)."""
    try:
        from py_rl.cleanrl.cleanrl.spatial_agent import ResBlock, SpatialResNetAgent, SpatialResNetBackbone
    except Exception:
        return False
    if not isinstance(agent, SpatialResNetAgent) or agent.actor_mode != "legal_features":
        return False
    cls = type(agent)
    for name in ("get_action_distribution", "encode_state", "_distribution", "gather_local_features",
                 "action_types"):
        if getattr(cls, name) is not getattr(SpatialResNetAgent, name):
            return False
    bb = agent.spatial_backbone
    if type(bb).forward is not SpatialResNetBackbone.forward:
        return False
    import torch.nn as nn
    convs = [bb.stem[0]] + [getattr(bb, f"res{i}").conv1 for i in range(1, bb.blocks + 1)] + \
            [getattr(bb, f"res{i}").conv2 for i in range(1, bb.blocks + 1)]
    for i in range(1, bb.blocks + 1):
        if type(getattr(bb, f"res{i}")).forward is not ResBlock.forward:
            return False
    for c in convs:
        if not (isinstance(c, nn.Conv2d) and c.kernel_size == (3, 3) and c.padding == (1, 1) and c.stride == (1, 1)
                and c.dilation == (1, 1) and c.groups == 1 and c.bias is not None and c.padding_mode == "zeros"):
            return False
    return (isinstance(bb.stem[1], nn.ReLU) and isinstance(bb.pool, nn.AdaptiveAvgPool2d)
            and len(agent.action_scorer) == 3 and isinstance(agent.action_scorer[1], nn.Tanh))


class ExactForward:
    """Batch-1-exact probabilities for many states of one SpatialResNetAgent (see the module doc)."""

    def __init__(self, agent, torch_module=None):
        import torch
        self.torch = torch_module or torch
        self.agent = agent
        self._pad = {}
        self._cols = {}
        self.fp = _fingerprint(agent)       # models with the same class and weights share checks
        rec = _CHECKS.setdefault(self.fp, {"ok": None, "verified": 0})
        self._rec = rec

    @property
    def ok(self) -> Optional[bool]:
        """None: selftest not run yet; False: this path is off for these weights."""
        return self._rec["ok"]

    @ok.setter
    def ok(self, v):
        self._rec["ok"] = v

    @property
    def verified(self) -> int:
        return self._rec["verified"]

    @verified.setter
    def verified(self, v):
        self._rec["verified"] = v

    # --- convolutions ---------------------------------------------------------------------------------------------
    def _conv(self, conv, x):
        """conv on x laid out [C, k, H, W] -> [O, k, H, W] (im2col copies + one addmm)."""
        torch = self.torch
        c, k, h, w = x.shape
        pad = self._pad.get((c, k, h, w))
        if pad is None:
            pad = self._pad[(c, k, h, w)] = torch.zeros(c, k, h + 2, w + 2)
            self._cols[(c, k, h, w)] = torch.empty(c, 3, 3, k, h, w)
        cols = self._cols[(c, k, h, w)]
        pad[:, :, 1:h + 1, 1:w + 1] = x
        s = pad.stride()
        cols.copy_(pad.as_strided((c, 3, 3, k, h, w), (s[0], s[2], s[3], s[1], s[2], s[3])))
        o = conv.out_channels
        out = torch.addmm(conv.bias[:, None].expand(o, k * h * w), conv.weight.reshape(o, c * 9),
                          cols.view(c * 9, k * h * w))
        return out.view(o, k, h, w)

    def grid(self, spatial):
        """spatial_backbone's grid (the last residual block's output) for [k, C, H, W] -> [k, O, H, W]."""
        torch = self.torch
        bb = self.agent.spatial_backbone
        parts = []
        for a in range(0, spatial.shape[0], CONV_CHUNK):
            x = spatial[a:a + CONV_CHUNK].transpose(0, 1)
            out = torch.relu(self._conv(bb.stem[0], x))
            for i in range(1, bb.blocks + 1):
                blk = getattr(bb, f"res{i}")
                residual = out
                o = torch.relu(self._conv(blk.conv1, out))
                o = self._conv(blk.conv2, o)
                out = torch.relu(o + residual)
            parts.append(out.permute(1, 0, 2, 3).contiguous())
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    # --- encode_state ---------------------------------------------------------------------------------------------
    def encode(self, x):
        """(h [k, H], grid [k, O, 11, 11]) as encode_state(x[i:i+1], return_grid=True) gives them per state."""
        torch = self.torch
        ag = self.agent
        from py_rl.cleanrl.cleanrl.spatial_agent import BOARD_HEIGHT, BOARD_WIDTH
        spatial = x[:, :ag.spatial_dim].contiguous().view(-1, ag.spatial_channels, BOARD_HEIGHT, BOARD_WIDTH)
        scalar = x[:, ag.spatial_dim:].contiguous()
        grid = self.grid(spatial)
        bb = ag.spatial_backbone
        hs = []
        for i in range(x.shape[0]):
            spatial_emb = bb.head(bb.pool(grid[i:i + 1]).flatten(1))
            scalar_emb = ag.scalar_backbone(scalar[i:i + 1])
            hs.append(ag.state_fusion(torch.cat([spatial_emb, scalar_emb], dim=-1)))
        return torch.cat(hs), grid

    # --- the distribution -----------------------------------------------------------------------------------------
    def probs(self, vecs, idss, valids, featss):
        """[k, W] probabilities, each row bitwise SnapshotOpponent.act's dist.probs[0] for that state."""
        torch = self.torch
        ag = self.agent
        with torch.inference_mode():
            x = torch.as_tensor(np.stack([np.asarray(v, dtype=np.float32).reshape(-1) for v in vecs]))
            ids = torch.as_tensor(np.stack([np.asarray(i) for i in idss]), dtype=torch.long)
            valid = torch.as_tensor(np.stack([np.asarray(v, dtype=bool) for v in valids]), dtype=torch.bool)
            feats = torch.as_tensor(np.stack([np.asarray(f, dtype=np.float32) for f in featss]), dtype=torch.float32)
            if not valid.any(dim=-1).all():
                raise ValueError("Each policy decision requires at least one valid legal action")
            k, W = ids.shape
            h, grid = self.encode(x)
            si, sj = torch.nonzero(valid, as_tuple=True)          # valid rows, state-major (row order is free)
            rid = ids[si, sj]
            rfeat = feats[si, sj]                                 # [R, F]
            if ag.composed_actions:
                types = ag.action_types(rid)
                legal_emb = ag.action_type_embedding(types)
            else:
                legal_emb = ag.action_embedding(rid)
            parts_h = h[si]
            # gather_local_features per row: coords from the row's features, the row's state's grid
            coords = rfeat[..., 43:47].clamp(0, 1)
            from py_rl.cleanrl.cleanrl.spatial_agent import BOARD_HEIGHT, BOARD_WIDTH
            xy = (coords * (BOARD_WIDTH - 1)).round().long()
            flat = grid.flatten(2).transpose(1, 2)                 # [k, 121, O]
            local = None
            if ag.composed_actions or ag.local_action_features:
                loc = [flat[si, xy[:, off] * BOARD_HEIGHT + xy[:, off + 1]] for off in (0, 2)]
                local = torch.cat(loc, dim=-1)
                if ag.composed_actions:
                    local = local * ag.action_type_has_tile[types].unsqueeze(-1).to(local.dtype)
            R = int(rid.shape[0])
            nb = (R + W - 1) // W
            logit_rows = torch.empty(R)
            for b in range(nb):                                   # blocks of exactly W rows: the batch-1 GEMM shape
                a, e = b * W, min(R, (b + 1) * W)
                fe = torch.zeros(W, rfeat.shape[1])
                fe[:e - a] = rfeat[a:e]
                feat_emb = ag.action_feature_encoder(fe)
                pieces = [_padded(parts_h[a:e], W), _padded(legal_emb[a:e], W), feat_emb]
                if local is not None:
                    pieces.append(_padded(local[a:e], W))
                out = ag.action_scorer(torch.cat(pieces, dim=-1)).squeeze(-1)
                logit_rows[a:e] = out[:e - a]
            STATS["scorer_blocks"] += nb
            STATS["scorer_rows"] += R
            logits = torch.zeros(k, W)
            logits[si, sj] = logit_rows
            from torch.distributions.categorical import Categorical
            d = Categorical(logits=logits.float().masked_fill(~valid, -1e8))
            STATS["states"] += k
            STATS["calls"] += 1
            return d.probs

    def batch1(self, vec, ids, valid, feats):
        """The probability row SnapshotOpponent.act samples from."""
        torch = self.torch
        with torch.inference_mode():
            return self.agent.get_action_distribution(
                torch.as_tensor(np.asarray(vec, np.float32), dtype=torch.float32).reshape(1, -1),
                legal_global_ids=torch.as_tensor(np.asarray(ids), dtype=torch.long).reshape(1, -1),
                legal_action_valid_mask=torch.as_tensor(np.asarray(valid, bool), dtype=torch.bool).reshape(1, -1),
                legal_action_features=torch.as_tensor(np.asarray(feats, np.float32), dtype=torch.float32)[None],
            ).probs[0]

    # --- checks ---------------------------------------------------------------------------------------------------
    def selftest(self, obs_dim: int, W: int, feat_dim: int) -> bool:
        """Bitwise against the agent's own batch-1 forward on synthetic states (run once per model)."""
        if self.ok is not None:
            return self.ok
        torch = self.torch
        ok = eligible(self.agent)
        if ok:
            try:
                ok = self._selftest(obs_dim, W, feat_dim)
            except Exception:
                ok = False
        self.ok = bool(ok)
        STATS["selftest_pass" if ok else "selftest_fail"] += 1
        del torch
        return self.ok

    def _selftest(self, obs_dim: int, W: int, feat_dim: int) -> bool:
        rng = np.random.default_rng(4242)
        ag = self.agent
        n = 2 * CONV_CHUNK + 5
        vecs = (rng.random((n, obs_dim)) < 0.05).astype(np.float32) * rng.standard_normal((n, obs_dim)).astype(np.float32)
        vecs[1::4] = rng.random((len(vecs[1::4]), obs_dim)).astype(np.float32)
        vecs[7] = vecs[2]
        n_types = int(ag.action_type_starts[-1]) + 64 if ag.composed_actions else int(ag.action_embedding.num_embeddings)
        hi = max(1, min(n_types, 60000))
        idss, valids, featss = [], [], []
        for j in range(n):
            cnt = [1, W, 2, 37, W - 1][j % 5] if W > 2 else 1
            ids = np.zeros(W, np.int64)
            ids[:cnt] = np.sort(rng.choice(hi, size=cnt, replace=cnt > hi))
            valid = np.zeros(W, bool)
            valid[:cnt] = True
            if j % 7 == 3 and cnt > 3:   # a hole in the valid prefix
                valid[1] = False
            feats = np.zeros((W, feat_dim), np.float32)
            feats[:cnt] = rng.random((cnt, feat_dim)).astype(np.float32)
            if feat_dim >= 47:
                feats[:cnt, 43:47] = rng.integers(0, 11, (cnt, 4)) / 10.0
                feats[0, 43:47] = 0.0
            idss.append(ids)
            valids.append(valid)
            featss.append(feats)
        ref = [self.batch1(vecs[j], idss[j], valids[j], featss[j]) for j in range(n)]
        for a, b in ((0, n), (0, 1), (3, 5), (5, 5 + CONV_CHUNK + 1)):
            p = self.probs(vecs[a:b], idss[a:b], valids[a:b], featss[a:b])
            for r in range(b - a):
                if not self.torch.equal(p[r], ref[a + r]):
                    return False
        return True

    def verify(self, p, vecs, idss, valids, featss) -> bool:
        """The first VERIFY_FIRST live decisions: recompute at batch 1 and compare (False: stop using this path)."""
        if self.verified >= VERIFY_FIRST:
            return True
        for r in range(len(vecs)):
            if self.verified >= VERIFY_FIRST:
                break
            ref = self.batch1(vecs[r], idss[r], valids[r], featss[r])
            self.verified += 1
            STATS["verified"] += 1
            if not self.torch.equal(ref, p[r]):
                STATS["verify_fail"] += 1
                self.ok = False
                return False
        return True


_CHECKS: dict = {}


def _fingerprint(agent) -> str:
    """Class + parameter/buffer names, shapes and bytes (one hash of ~1.3 MB per model; snapshots loaded per slot
    without the pool share their checks)."""
    import hashlib
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{type(agent).__module__}.{type(agent).__qualname__}".encode())
    for name, t in list(agent.state_dict().items()):
        h.update(name.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode())
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def _padded(t, rows: int):
    if t.shape[0] == rows:
        return t
    import torch
    out = torch.zeros((rows,) + tuple(t.shape[1:]), dtype=t.dtype)
    out[:t.shape[0]] = t
    return out


def forward_for(model) -> Optional[ExactForward]:
    """The model's ExactForward (cached on the shared SnapshotOpponent), or None when it is not eligible."""
    fw = getattr(model, "_m5h_exact", None)
    if fw is None:
        agent = getattr(model, "agent", None)
        if agent is None or not eligible(agent):
            return None
        fw = ExactForward(agent, getattr(model, "_torch", None))
        model._m5h_exact = fw
    return fw if fw.ok is not False else None


def exact_probs(model, vecs: Sequence, idss: Sequence, valids: Sequence, featss: Sequence):
    """[k, W] batch-1-exact probabilities, or None (the caller then runs batch 1)."""
    fw = forward_for(model)
    if fw is None:
        return None
    W = int(np.asarray(idss[0]).shape[0])
    if not fw.selftest(int(np.asarray(vecs[0]).size), W, int(np.asarray(featss[0]).shape[-1])):
        return None
    p = fw.probs(vecs, idss, valids, featss)
    if not fw.verify(p, vecs, idss, valids, featss):
        return None
    return p


__all__: List[str] = ["ExactForward", "eligible", "exact_probs", "forward_for", "STATS", "VERIFY_FIRST"]
