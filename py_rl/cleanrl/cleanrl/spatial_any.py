"""network_arch spatial_resnet_any: any board size, any number of opponents, size-free actions (CHANGELOG 183).

The build spec is docs/tribes-maps/DESIGN.md section 1. In short, econ11's composed network
(spatial_agent.SpatialResNetAgent(composed_actions=True)) with:

- a board mask M (1 on board tiles, 0 on padding): every conv output is multiplied by M, so a position padded to any
  size computes what it computes unpadded (means divide by the board area, maxima skip padding);
- a KataGo global-pooling bias (GPB) inside every residual block: masked mean, size-scaled mean and max of the
  block's first 32 channels -> Linear -> one bias per channel added between conv1 and conv2 (zero-initialised);
- one shrink-and-grow level (U): stride-2 conv 64->128, two 128-channel blocks at half size, nearest x2, crop, a
  zero-initialised conv 128->64 added to the full-size features (a no-op at the start);
- the final pool [masked mean | masked mean * (sqrt(area) - 11) / 10 | masked max] -> Linear(192 -> 128), econ11's
  head weights on the mean third and zeros on the other two;
- an opponent set encoder (DeepSets): the same small MLP phi on every opponent slot vector o_k, masked mean + max
  over the present slots, a zero-initialised projection added to the scalar branch's first layer;
- the opponent-tribe guess (CHANGELOG 182's head) per opponent slot: g_k = head([pool, scalar, tribe block, phi(o_k)]);
  slot 0's detached softmax feeds back through a zero-initialised Linear(16 -> 64) as before;
- "+nseat_value": an extra head with one logit per seat (N_MAX_SEATS); with more than two seats the baseline is
  2 p(our seat) - 1; with two seats econ11's tanh critic is used unchanged;
- "+seat_rank" (opt-in, nplayers): a per-seat ranking head, N_MAX_SEATS x N_MAX_SEATS logits (seat j, place p),
  softmax over places, trained by ppo_update's placement cross-entropy (--seat-placement-coef, seat_placement.py);
  with more than two seats the baseline becomes our seat's expected placement reward sum_p P_0(p) r_n(p) (vector-valued
  multiplayer AlphaZero, Petosa & Balch 2019); with two seats econ11's critic is used unchanged;
- a scorer that reads each legal action's (type_id, src, tgt) from three integer columns the env appends after the
  161 features, never from the global id. Until the env provides them (`legal_int_columns=False`, today's env),
  `derive_legal_columns` computes them from the 11x11 global id and feature columns 43:47, exactly as econ11's
  scorer did; its catalog table is a non-persistent buffer, so it is never saved nor copied by --init-from;
- slots scored in chunks of SCORER_CHUNK (512), so peak memory is bounded whatever the legal-action count;
- "+coord_planes_v1" (opt-in, CHANGELOG 213-214): three coordinate planes computed from the mask
  (x / (W - 1), y / (H - 1), tiles to the nearest board edge / 15, zero on padding) through a zero-initialised 3x3
  conv added to the stem's pre-activation (CoordConv, Liu et al. 2018). They add no information (they are a function
  of the mask the network already reads), only direct access to absolute position; see `coord_planes`.

"+factored_scorer" (opt-in, CHANGELOG 211-212): the policy picks a source (the action's source tile,
or one shared "no tile" group for tile-less actions), then an action of that source:
log p(a) = log p(src(a)) + log p(a | src(a)), where p(src) is a softmax over the row's source groups from a small
source scorer (state, the source tile's trunk features, the group's mean type embedding and its size) and p(a | src)
a softmax of the usual per-action scorer within the group. The Categorical over the legal slots is that exact
distribution (same slots, same order). In the PPO update (grad on, selected slot known) every per-action score is
computed without autograd and only the selected action's group is re-scored with it, so training memory grows with
the row's group count and its largest group, not with K: log_prob(selected) has its exact value and gradient; the
entropy and the full logits have exact values, with the gradient through other groups' within-group terms omitted.
- "+stratz_v1" (strategy z, strategy_z.py): a strategy target z (STRATZ_DIM values) appended after the observation
  by ppo_ragged is read through a zero-initialised Linear(z -> 64, bias=False) added to the scalar branch's first
  layer; rows without the z columns (evaluators, the arena, league opponents) play the free z (nothing added).

With no padding, M = 1 everywhere, and every new parameter that feeds an existing path is zero, so a network
warm-started from econ11 (init_from.apply_init_from) gives econ11's logits and value (tools/tests/
test_spatial_any.py checks 1e-5 on real positions, unpadded and padded).

Observation: the flat vector is the planes (C x P x P, x-major: cell = x * P + y) followed by the scalars, with
P = `board_size` (11 today). The true board extent of each row (W along x, H along y) is passed as `board_hw`
([B, 2] ints) where a caller knows it; without it the whole P x P grid is the board (today's 11x11 env).
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical

from py_rl.cleanrl.cleanrl.spatial_agent import DEFAULT_WIDTHS, layer_init

ANY_ARCH = "spatial_resnet_any"
NSEAT_VALUE_ARCH_SUFFIX = "+nseat_value"
FACTORED_SCORER_ARCH_SUFFIX = "+factored_scorer"  # agent_factory.FACTORED_SCORER_ARCH_SUFFIX
SEAT_RANK_ARCH_SUFFIX = "+seat_rank"   # the per-seat ranking head (nplayers; seat_placement.py)
ANY_ARCH_VERSION = "spatial_resnet_any_v1"   # sidecar network_arch_version
COORD_PLANES_ARCH_SUFFIX = "+coord_planes_v1"  # opt-in coordinate planes (sizecurr); absent: the trunk is unchanged
COORD_PLANES = ("x_rel", "y_rel", "edge_distance")
COORD_EDGE_SCALE = 15.0  # tiles to the nearest edge / 15 (at most 14.5 / 15 on a 30x30 board)
# The env appends three integer columns (type_id, src = x*H + y or -1, tgt or -1) to each legal row under
# POLYVISION_ANY_SIZE=1 (DESIGN section 2); the network then reads them instead of deriving them.
ANY_SIZE_ENV_VAR = "POLYVISION_ANY_SIZE"
LEGAL_INT_COLUMNS = 3
SCORER_CHUNK = 512
GPB_POOLED_CHANNELS = 32
N_MAX_SEATS = 4
SIZE_REFERENCE = 11.0
# ppo_ragged under spatial_resnet_any: --max-legal-actions is a safety ceiling (DESIGN "no 512 cap"); the env keeps
# building each position's arrays at ENV_LEGAL_BASE_WIDTH (the vec kernels' spec.MAX_LEGAL) and widens a position
# above it up to the ceiling (polybots_env.LEGAL_CEILING_ENV_VAR).
ANY_LEGAL_CEILING_DEFAULT = 16384
ENV_LEGAL_BASE_WIDTH = 512
_COORD_COLUMNS = slice(43, 47)  # legal feature columns: source x, y, target x, y, divided by (board side - 1)


def parse_any_arch(network_arch: str):
    """(is spatial_resnet_any, +nseat_value, +tribe_guess) of a network_arch string (suffixes in any order)."""
    from py_rl.cleanrl.cleanrl.agent_factory import TRIBE_GUESS_ARCH_SUFFIX

    parts = str(network_arch).split("+")
    suffixes = {"+" + p for p in parts[1:]}
    return parts[0] == ANY_ARCH, NSEAT_VALUE_ARCH_SUFFIX in suffixes, TRIBE_GUESS_ARCH_SUFFIX in suffixes


def has_coord_planes(network_arch: str) -> bool:
    """Whether a network_arch string carries COORD_PLANES_ARCH_SUFFIX (any position among the suffixes)."""
    return COORD_PLANES_ARCH_SUFFIX in {"+" + p for p in str(network_arch).split("+")[1:]}


def has_seat_rank(network_arch: str) -> bool:
    """Whether a network_arch string has the per-seat ranking head ("+seat_rank", any position among the suffixes)."""
    return SEAT_RANK_ARCH_SUFFIX in {"+" + p for p in str(network_arch).split("+")[1:]}


def strip_arch_suffix(network_arch: str, suffix: str):
    """(network_arch without `suffix`, whether it had it): the suffix may stand anywhere among the suffixes."""
    parts = str(network_arch).split("+")
    name = suffix.lstrip("+")
    if name not in parts[1:]:
        return str(network_arch), False
    rest = [p for p in parts[1:] if p != name]
    return "+".join([parts[0]] + rest), True


def placement_rewards(n_seats: torch.Tensor, places: int = N_MAX_SEATS) -> torch.Tensor:
    """[B, places] placement reward r_n(p) = 1 - 2 (p - 1) / (n - 1) of place p = 1..places for each row's seat count n
    (n_players.placement_reward); 0 for places past n."""
    n = n_seats.view(-1, 1).clamp_min(2).to(torch.float32)
    p = torch.arange(1, int(places) + 1, device=n_seats.device, dtype=torch.float32).unsqueeze(0)
    r = 1.0 - 2.0 * (p - 1.0) / (n - 1.0)
    return torch.where(p <= n, r, torch.zeros_like(r))


def legal_int_columns_default(environ=None) -> bool:
    """Whether the env appends the integer legal columns (POLYVISION_ANY_SIZE=1)."""
    environ = os.environ if environ is None else environ
    return str(environ.get(ANY_SIZE_ENV_VAR, "") or "").strip().lower() in ("1", "true")


# --- pure helpers -------------------------------------------------------------------------------------------------

def derive_legal_columns(legal_ids: torch.Tensor, features: torch.Tensor, type_starts: torch.Tensor,
                         type_has_tile: torch.Tensor, width: int = 11, height: int = 11, type_of_id=None):
    """(type_id, src, tgt) int64 [B, K] of each legal slot from today's env: the action type is the catalog block
    holding the global id (bucketize over `type_starts`), the tiles come from feature columns 43:47 (coordinates /
    (side - 1)), flat index x * height + y; tile-less types get src = tgt = -1. This reproduces econ11's scorer
    input exactly (spatial_agent.action_types and gather_local_features times action_type_has_tile)."""
    ids = legal_ids.long().clamp(min=0).contiguous()
    if type_of_id is not None:
        # a gather from the id -> type table (built on the CPU): MPS torch.bucketize returned garbage types mid-run
        # (CHANGELOG 194); ids past the table map to the last type, as bucketize does
        types = type_of_id[ids.clamp(max=type_of_id.numel() - 1)].long()
    else:
        types = torch.bucketize(ids, type_starts, right=True) - 1
    coords = features[..., _COORD_COLUMNS].float().clamp(0, 1)
    xy = (coords * (int(width) - 1)).round().long()
    src = xy[..., 0] * int(height) + xy[..., 1]
    tgt = xy[..., 2] * int(height) + xy[..., 3]
    has = type_has_tile[types]
    neg = torch.full_like(src, -1)
    return types, torch.where(has, src, neg), torch.where(has, tgt, neg)


def append_legal_int_columns(features, type_id, src, tgt):
    """Features [.., K, F] with the three integer columns appended as floats (exact below 2**24): the env-side form."""
    extra = torch.stack([type_id, src, tgt], dim=-1).to(features.dtype)
    return torch.cat([features, extra], dim=-1)


def size_scale(area: torch.Tensor) -> torch.Tensor:
    """KataGo's size scaling with our 11x11 at zero: (sqrt(area) - 11) / 10, per row."""
    return (area.float().clamp_min(1.0).sqrt() - SIZE_REFERENCE) / 10.0


def board_mask(batch: int, p_x: int, p_y: int, board_hw=None, device=None, dtype=torch.float32) -> torch.Tensor:
    """[B, 1, P_x, P_y] mask: 1 where x < W and y < H (board_hw [B, 2] = (W, H)), all ones without board_hw."""
    if board_hw is None:
        return torch.ones(batch, 1, p_x, p_y, device=device, dtype=dtype)
    hw = torch.as_tensor(board_hw, device=device).long().view(-1, 2)
    xs = torch.arange(p_x, device=device).unsqueeze(0) < hw[:, 0:1]
    ys = torch.arange(p_y, device=device).unsqueeze(0) < hw[:, 1:2]
    return (xs.unsqueeze(2) & ys.unsqueeze(1)).unsqueeze(1).to(dtype)


def coord_planes(mask: torch.Tensor) -> torch.Tensor:
    """[B, 1, X, Y] board mask -> [B, 3, X, Y]: x / (W - 1), y / (H - 1) and min(x, y, W-1-x, H-1-y) / 15 on board
    tiles, 0 on padding (W, H: the mask's extent along x and y; the board sits in the top-left corner).

    What they add: nothing the observation lacks (W and H are in the size scalars and the mask is a stem input). A
    3x3 conv stack is translation-equivariant, so a tile can only infer where it is from edges inside its receptive
    field (about 7 tiles through the full-size blocks, about 18 with the U level, by DESIGN's estimate), by counting
    tiles through many nonlinear layers; and the global-pooling biases pool without position. These planes give the
    position directly at the first layer, so pooled features can carry 'where' (CoordConv). Whether that helps play
    is unmeasured."""
    m = mask.to(torch.float32)
    B, _, X, Y = m.shape
    W = m.amax(dim=3).sum(dim=2).view(B, 1, 1, 1)  # board columns along x
    H = m.amax(dim=2).sum(dim=2).view(B, 1, 1, 1)
    xs = torch.arange(X, device=m.device, dtype=torch.float32).view(1, 1, X, 1)
    ys = torch.arange(Y, device=m.device, dtype=torch.float32).view(1, 1, 1, Y)
    w1, h1 = (W - 1.0).clamp_min(1.0), (H - 1.0).clamp_min(1.0)
    cx = (xs / w1).expand(B, 1, X, Y)
    cy = (ys / h1).expand(B, 1, X, Y)
    edge = torch.minimum(torch.minimum(xs, ys), torch.minimum(W - 1.0 - xs, H - 1.0 - ys)) / COORD_EDGE_SCALE
    return (torch.cat([cx, cy, edge.expand(B, 1, X, Y)], dim=1) * m).to(mask.dtype)


def masked_pool3(x: torch.Tensor, mask: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[B, C, X, Y] -> [B, 3C]: masked mean, masked mean * scale (per row), masked max."""
    m = mask.to(x.dtype)
    cnt = m.sum(dim=(2, 3)).clamp_min(1.0)                       # [B, 1]
    mean = (x * m).sum(dim=(2, 3)) / cnt
    scaled = mean * scale.to(x.dtype).view(-1, 1)
    mx = x.masked_fill(m == 0, float("-inf")).amax(dim=(2, 3))
    mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    return torch.cat([mean, scaled, mx], dim=1)


def source_groups(src: torch.Tensor, valid: torch.Tensor, no_tile_key: int):
    """Compact per-row source groups of the legal slots ("+factored_scorer").

    src [B, K] (padded tile index, -1 for tile-less actions), valid [B, K] bool; every tile-less action shares the
    group keyed `no_tile_key` (P * P). Returns (gidx [B, K]: each slot's group 0..S-1, invalid slots S (a dummy group),
    group_key [B, S]: the group's tile or no_tile_key (-1 on padding groups), group_valid [B, S], counts [B, S]),
    S = the batch's largest group count. Integer work only."""
    B, K = src.shape
    big = int(no_tile_key) + 1
    key = torch.where(src >= 0, src, torch.full_like(src, int(no_tile_key)))
    key = torch.where(valid, key, torch.full_like(key, big))
    sk, order = key.sort(dim=1, stable=True)
    first = torch.ones_like(sk, dtype=torch.bool)
    first[:, 1:] = sk[:, 1:] != sk[:, :-1]
    first &= sk < big
    n_groups = first.sum(dim=1)
    S = max(1, int(n_groups.max()))
    cg = first.long().cumsum(dim=1) - 1
    gidx = torch.empty_like(cg).scatter_(1, order, cg)
    gidx = torch.where(valid, gidx, torch.full_like(gidx, S))
    group_key = torch.full((B, S + 1), -1, dtype=sk.dtype, device=sk.device)
    group_key.scatter_(1, torch.where(first, cg, torch.full_like(cg, S)), torch.where(first, sk, torch.full_like(sk, -1)))
    group_key = group_key[:, :S]
    group_valid = torch.arange(S, device=src.device).unsqueeze(0) < n_groups.unsqueeze(1)
    counts = torch.zeros(B, S + 1, dtype=torch.long, device=src.device).scatter_add_(1, gidx, valid.long())[:, :S]
    return gidx, group_key, group_valid, counts


def group_log_softmax(scores: torch.Tensor, gidx: torch.Tensor, valid: torch.Tensor, n_groups: int) -> torch.Tensor:
    """log softmax of `scores` [B, K] within each slot's group (gidx from source_groups; invalid slots -> 0).
    Differentiable through scatter_add; the per-group max is a detached shift (it cancels in the gradient)."""
    neg = torch.full_like(scores, float("-inf"))
    s = torch.where(valid, scores, neg)
    with torch.no_grad():
        m = torch.full((scores.shape[0], n_groups + 1), float("-inf"), dtype=scores.dtype, device=scores.device)
        m = m.scatter_reduce(1, gidx, s, reduce="amax", include_self=True)
        m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    e = torch.exp(s - m.gather(1, gidx))
    ssum = torch.zeros(scores.shape[0], n_groups + 1, dtype=scores.dtype, device=scores.device).scatter_add(1, gidx, e)
    lse = torch.log(ssum.clamp_min(torch.finfo(scores.dtype).tiny)) + m
    return torch.where(valid, scores - lse.gather(1, gidx), torch.zeros_like(scores))


def _zero(layer):
    nn.init.zeros_(layer.weight)
    if getattr(layer, "bias", None) is not None:
        nn.init.zeros_(layer.bias)
    return layer


# --- trunk --------------------------------------------------------------------------------------------------------

class GlobalPoolBias(nn.Module):
    """KataGo global pooling bias: pool the first `pooled` channels (mean, scaled mean, max) -> one bias per channel."""

    def __init__(self, channels: int, pooled: int = GPB_POOLED_CHANNELS):
        super().__init__()
        self.pooled = min(int(pooled), int(channels))
        self.fc = _zero(nn.Linear(3 * self.pooled, int(channels)))

    def forward(self, t, mask, scale):
        return self.fc(masked_pool3(t[:, : self.pooled], mask, scale))[:, :, None, None]


class MaskedResBlock(nn.Module):
    """econ11's ResBlock (conv1, conv2: the same keys) with the mask after every conv and a GPB between the convs."""

    def __init__(self, channels: int, gpb: bool = True):
        super().__init__()
        self.conv1 = layer_init(nn.Conv2d(channels, channels, kernel_size=3, padding=1))
        self.conv2 = layer_init(nn.Conv2d(channels, channels, kernel_size=3, padding=1))
        self.gpb = GlobalPoolBias(channels) if gpb else None

    def forward(self, x, mask, scale):
        out = F.relu(self.conv1(x)) * mask
        if self.gpb is not None:  # relu(out + 0) == out at init (out >= 0)
            out = F.relu(out + self.gpb(out, mask, scale)) * mask
        out = self.conv2(out)
        return F.relu(out + x) * mask


class AnySpatialTrunk(nn.Module):
    """Planes [B, C_in, X, Y] (+ mask) -> (embedding [B, out_dim], grid [B, C, X, Y]). Keys stem / res{i} / head as
    SpatialResNetBackbone (head.0 reads 3C pooled values instead of C), plus res{i}.gpb and u_*."""

    def __init__(self, in_channels: int, hidden_channels: int = 64, out_dim: int = 128, blocks: int = 3,
                 u_net: bool = True, coord: bool = False):
        super().__init__()
        C = int(hidden_channels)
        self.hidden_channels = C
        self.stem = nn.Sequential(layer_init(nn.Conv2d(in_channels, C, kernel_size=3, padding=1)), nn.ReLU(inplace=True))
        # "+coord_planes_v1": built only when asked (no parameter, no RNG draw otherwise); zero-initialised
        self.coord_stem = _zero(nn.Conv2d(len(COORD_PLANES), C, kernel_size=3, padding=1)) if coord else None
        self.blocks = int(blocks)
        for i in range(1, self.blocks + 1):
            setattr(self, f"res{i}", MaskedResBlock(C))
        self.u_net = bool(u_net)
        if self.u_net:
            self.u_down = layer_init(nn.Conv2d(C, 2 * C, kernel_size=3, stride=2, padding=1))
            self.u_res1 = MaskedResBlock(2 * C)
            self.u_res2 = MaskedResBlock(2 * C)
            self.u_up = _zero(nn.Conv2d(2 * C, C, kernel_size=3, padding=1))
        self.head = nn.Sequential(layer_init(nn.Linear(3 * C, out_dim)), nn.ReLU(inplace=True))
        with torch.no_grad():
            self.head[0].weight[:, C:] = 0.0  # scaled mean and max start unread (init_from copies econ11's mean third)

    def _u(self, f, mask, scale):
        md = F.max_pool2d(mask, kernel_size=2, stride=2, ceil_mode=True)
        d = F.relu(self.u_down(f)) * md
        d = self.u_res2(self.u_res1(d, md, scale), md, scale)
        # nearest x2 upsample as plain indexing: MPS's resize op asserted / misbehaved mid-run (CHANGELOG 193)
        up = d.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)[:, :, : f.shape[2], : f.shape[3]] * mask
        return self.u_up(up) * mask

    def forward(self, x, return_grid=False, mask=None):
        if mask is None:
            mask = x.new_ones(x.shape[0], 1, x.shape[2], x.shape[3])
        mask = mask.to(x.dtype)
        scale = size_scale(mask.sum(dim=(1, 2, 3)))
        # the input is masked too, so nothing stored on padding reaches the board's edge tiles through the stem's 3x3
        # window (x * 1 == x exactly: unpadded rows are unchanged)
        if self.coord_stem is None:
            out = self.stem(x * mask) * mask
        else:
            out = F.relu(self.stem[0](x * mask) + self.coord_stem(coord_planes(mask))) * mask
        for i in range(1, self.blocks + 1):
            out = getattr(self, f"res{i}")(out, mask, scale)
        if self.u_net:
            out = out + self._u(out, mask, scale)
        grid = out
        emb = self.head(masked_pool3(grid, mask, scale))
        return (emb, grid) if return_grid else emb


# --- opponents ----------------------------------------------------------------------------------------------------

def opponent_slots_from_tribe_block(tribe_raw, batch: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """[B, OPPONENT_SLOTS, OPPONENT_SLOT_DIM] opponent vectors for today's 1v1 observation: slot 0 is the one
    opponent (next seat, alive), filled from the tribe-input block when there is one (tribe one-hot, met, score,
    climate seen); slots 1 and 2 are absent."""
    from pol_env.Tribes.py import environment_contract as C

    o = torch.zeros(batch, C.OPPONENT_SLOTS, C.OPPONENT_SLOT_DIM, device=device, dtype=dtype)
    o[:, 0, C.OPP_SEAT_OFFSET] = 1.0
    o[:, 0, C.OPP_ALIVE_OFFSET] = 1.0
    if tribe_raw is not None and tribe_raw.shape[-1] >= C.TRIBE_INPUTS_SCALAR_DIM:
        t = tribe_raw.to(dtype)
        n = C.N_GAME_TRIBES
        o[:, 0, C.OPP_TRIBE_OFFSET:C.OPP_TRIBE_OFFSET + n] = t[:, C.TRIBE_OPPONENT_OFFSET:C.TRIBE_OPPONENT_OFFSET + n]
        o[:, 0, C.OPP_MET_OFFSET] = t[:, C.TRIBE_MET_OFFSET]
        o[:, 0, C.OPP_SCORE_OFFSET] = t[:, C.TRIBE_SCORE_OFFSET]
        o[:, 0, C.OPP_CLIMATE_OFFSET:C.OPP_CLIMATE_OFFSET + n] = t[:, C.TRIBE_CLIMATE_OFFSET:C.TRIBE_CLIMATE_OFFSET + n]
    return o


def opponent_present(o: torch.Tensor) -> torch.Tensor:
    from pol_env.Tribes.py import environment_contract as C

    return o[..., C.OPP_SEAT_OFFSET:C.OPP_SEAT_OFFSET + 3].sum(dim=-1) > 0.5


class OpponentSetEncoder(nn.Module):
    """DeepSets over opponent slots: phi on each slot, masked mean + max (64), zero-initialised projection to `out`."""

    def __init__(self, slot_dim: int, hidden: int = 32, out: int = 64):
        super().__init__()
        self.phi = nn.Sequential(layer_init(nn.Linear(slot_dim, hidden)), nn.ReLU(),
                                 layer_init(nn.Linear(hidden, hidden)), nn.ReLU())
        self.proj = _zero(nn.Linear(2 * hidden, out))

    def forward(self, o, present):
        """o [B, K, D], present [B, K] bool -> (projection [B, out], phi [B, K, hidden])."""
        phi = self.phi(o)
        pm = present.unsqueeze(-1).to(phi.dtype)
        mean = (phi * pm).sum(dim=1) / pm.sum(dim=1).clamp_min(1.0)
        mx = phi.masked_fill(~present.unsqueeze(-1), float("-inf")).amax(dim=1)
        mx = torch.where(present.any(dim=1, keepdim=True), mx, torch.zeros_like(mx))
        return self.proj(torch.cat([mean, mx], dim=-1)), phi


# --- agent --------------------------------------------------------------------------------------------------------

def type_vocabulary(n_actions: int, legal_int_columns: bool):
    """[(type_name, start, has_tile)] of the composed action types (101 rows for econ11). The names do not depend on
    the board size; the starts are the 11x11 catalog's (used only by derive_legal_columns)."""
    from py_rl.cleanrl.cleanrl.action_types import (action_type_table, action_type_table_for_action_space,
                                                    build_global_action_catalog)

    try:
        return action_type_table_for_action_space(int(n_actions), 11, 11)
    except ValueError:
        if not legal_int_columns:
            raise
    from pol_env.Tribes.py.environment_contract import COMBAT_EXTRA_ACTION_FAMILIES, COMBAT_EXTRA_ACTIONS_ENV_VAR
    raw = os.environ.get(COMBAT_EXTRA_ACTIONS_ENV_VAR, "").strip()
    names = set(COMBAT_EXTRA_ACTION_FAMILIES) if raw.lower() == "all" else {n.strip().upper() for n in raw.split(",") if n.strip()}
    extra = tuple(n for n in COMBAT_EXTRA_ACTION_FAMILIES if n in names) if raw.lower() != "none" else ()
    from pol_env.Tribes.py.environment_contract import resolve_full_game
    # the full game's families (CHANGELOG 185) follow every other type, so the econ11 rows keep their indices
    return action_type_table(build_global_action_catalog(11, 11, True, None, extra, full_game=resolve_full_game()))


class SpatialAnyAgent(nn.Module):
    """network_arch spatial_resnet_any (module docstring). Same call interface as SpatialResNetAgent."""

    def __init__(self, envs=None, action_space_n: int = 63913, actor_mode: str = "legal_features",
                 max_legal_actions: int = 256, legal_action_feature_dim: int = 47, spatial_channels: int | None = None,
                 scalar_dim: int | None = None, widths: dict | None = None, opponent_tribe_guess: bool = False,
                 nseat_value: bool = False, legal_int_columns: bool | None = None, board_size: int | None = None,
                 scorer_chunk: int = SCORER_CHUNK, u_net: bool = True, any_size: bool | None = None,
                 factored_scorer: bool = False, coord_planes: bool = False, strategy_z: bool = False,
                 seat_rank: bool = False):
        super().__init__()
        from pol_env.Tribes.py import environment_contract as EC

        self.actor_mode = str(actor_mode).strip().lower()
        if self.actor_mode != "legal_features":
            raise ValueError(f"{ANY_ARCH} needs --actor-mode legal_features (got {actor_mode})")
        w = {**DEFAULT_WIDTHS, **(widths or {})}
        self.widths = w
        self.composed_actions = True
        self.local_action_features = True
        # POLYVISION_ANY_SIZE=1 (CHANGELOG 184): the env's any-size observation (planes padded to P, a mask plane last,
        # the any-size scalars last) and the integer legal columns; P is read from each batch's width
        self.any_size = legal_int_columns_default() if any_size is None else bool(any_size)
        obs_dim = None
        if envs is not None and getattr(envs, "single_observation_space", None) is not None:
            obs_dim = int(torch.tensor(envs.single_observation_space.shape).prod())
        if self.any_size:
            if board_size is None:
                board_size = any_size_pad_of(obs_dim) if obs_dim is not None else 11
            layout = EC.observation_layout(int(board_size), int(board_size), any_size=True)
        else:
            layout = EC.observation_layout(11, 11)  # channel and scalar counts do not depend on the board size
        board_size = 11 if board_size is None else int(board_size)
        channels = layout.spatial_channels if spatial_channels is None else int(spatial_channels)
        scalar_dim = layout.scalar_dim if scalar_dim is None else int(scalar_dim)
        if channels != layout.spatial_channels or scalar_dim != layout.scalar_dim:
            raise ValueError(f"{ANY_ARCH} needs the active rules' {layout.spatial_channels} channels and "
                             f"{layout.scalar_dim} scalars")
        self.board_size = int(board_size)
        self.spatial_channels = channels
        self.spatial_dim = channels * self.board_size * self.board_size
        self.scalar_dim = scalar_dim
        self._pad_of_dim = {}  # observation width -> P (any-size)
        if obs_dim is not None and obs_dim != self.spatial_dim + scalar_dim:
            raise ValueError(f"{ANY_ARCH} got a {obs_dim}-dim observation; expected {channels} x "
                             f"{self.board_size} x {self.board_size} + {scalar_dim}")
        self.legal_int_columns = legal_int_columns_default() if legal_int_columns is None else bool(legal_int_columns)
        if self.any_size and not self.legal_int_columns:
            raise ValueError(f"{ANY_ARCH} on the any-size observation needs the integer legal columns")
        self.size_scalar_index = (layout.any_size_scalar_start - layout.legacy_scalar_start) if self.any_size else None
        self.max_legal_actions = int(max_legal_actions)
        self.legal_action_feature_dim = int(legal_action_feature_dim)
        self.feature_dim = self.legal_action_feature_dim - (LEGAL_INT_COLUMNS if self.legal_int_columns else 0)
        self.scorer_chunk = max(1, int(scorer_chunk))
        n_actions = envs.single_action_space.n if envs is not None else action_space_n

        # scalar offsets (relative to the first scalar): tribe block, optional opponent slots and seat count
        s0 = layout.legacy_scalar_start
        self.tribe_slice = (layout.tribe_scalar_start - s0, layout.tribe_scalar_end - s0) \
            if layout.tribe_scalar_end > layout.tribe_scalar_start else None
        # the N-player observation's opponent slots (CHANGELOG 186), when the layout has them (end > start)
        opp_start = int(getattr(layout, "opponent_slot_scalar_start", 0) or 0) \
            if int(getattr(layout, "opponent_slot_scalar_end", 0) or 0) > int(
                getattr(layout, "opponent_slot_scalar_start", 0) or 0) else 0
        self.opponent_slice = (opp_start - s0, opp_start - s0 + EC.OPPONENT_SLOTS * EC.OPPONENT_SLOT_DIM) \
            if opp_start else None
        seats = getattr(layout, "n_seats_scalar", None)  # absolute index of n_seats / 4 (the any-size stage)
        self.n_seats_index = None if seats is None else int(seats) - s0

        C, S, H, A = w["channels"], w["spatial"], w["state"], w["scorer"]
        self.coord_planes = bool(coord_planes)
        self.spatial_backbone = AnySpatialTrunk(channels, C, S, w["blocks"], u_net=u_net, coord=self.coord_planes)
        self.scalar_backbone = nn.Sequential(layer_init(nn.Linear(scalar_dim, 64)), nn.ReLU(inplace=True),
                                             layer_init(nn.Linear(64, 64)), nn.ReLU(inplace=True))
        self.opponent_encoder = OpponentSetEncoder(EC.OPPONENT_SLOT_DIM, 32, 64)

        self.opponent_tribe_guess = bool(opponent_tribe_guess)
        self.last_tribe_guess_logits = None       # slot 0 [B, 16] (ppo_update's auxiliary loss)
        self.last_tribe_guess_slot_logits = None  # [B, K, 16]
        self.last_opponent_present = None         # [B, K]
        if self.opponent_tribe_guess:
            if self.tribe_slice is None:
                raise ValueError("the opponent-tribe guess head needs POLYVISION_TRIBE_INPUTS=1")
            self.tribe_input_dim = self.tribe_slice[1] - self.tribe_slice[0]
            # [spatial S | scalar 64 | tribe block | phi(o_k) 32]: CHANGELOG 182's input columns first, so its head
            # warm-starts by column prefix (init_from) with the phi columns at zero
            self.tribe_guess_head = nn.Sequential(layer_init(nn.Linear(S + 64 + self.tribe_input_dim + 32, 64)),
                                                  nn.ReLU(), _zero(nn.Linear(64, 16)))
            self.tribe_guess_input = _zero(nn.Linear(16, 64, bias=False))

        # +stratz_v1: z enters beside the scalars, zero-initialised (a warm start computes the same function)
        self.strategy_z_dim = 0
        if strategy_z:
            from py_rl.cleanrl.cleanrl.strategy_z import STRATZ_DIM
            self.strategy_z_dim = int(STRATZ_DIM)
            self.stratz_input = _zero(nn.Linear(self.strategy_z_dim, 64, bias=False))
        self._z_of_width = {}  # observation width -> whether it carries the z columns

        combined_dim = S + 64
        self.state_fusion = nn.Sequential(layer_init(nn.Linear(combined_dim, H)), nn.Tanh())
        self.critic = nn.Sequential(layer_init(nn.Linear(combined_dim, A)), nn.Tanh(), layer_init(nn.Linear(A, A)),
                                    nn.Tanh(), layer_init(nn.Linear(A, 1), std=1.0))
        self.nseat_value = bool(nseat_value)
        if self.nseat_value:
            self.seat_value_head = nn.Sequential(layer_init(nn.Linear(combined_dim, A)), nn.Tanh(),
                                                 layer_init(nn.Linear(A, N_MAX_SEATS), std=0.01))
        # the minibatch's seat logits (ppo_update's placement loss reads them right after the forward, as the
        # tribe-guess logits): win [B, N_MAX_SEATS] (+nseat_value), rank [B, N_MAX_SEATS, N_MAX_SEATS] (+seat_rank)
        self.last_seat_win_logits = None
        self.last_seat_rank_logits = None

        table = type_vocabulary(n_actions, self.legal_int_columns)
        self.action_type_names = [name for name, _, _ in table]
        if not self.legal_int_columns:
            if self.board_size != 11:
                raise ValueError(f"{ANY_ARCH} without the env's integer legal columns runs on 11x11 only")
            # derive_legal_columns' catalog: never saved, never copied (DESIGN: action_type_* buffers stay out)
            self.register_buffer("legacy_type_starts", torch.tensor([s for _, s, _ in table], dtype=torch.long),
                                 persistent=False)
            self.register_buffer("legacy_type_has_tile", torch.tensor([t for _, _, t in table], dtype=torch.bool),
                                 persistent=False)
            n_ids = int(n_actions)
            self.register_buffer("legacy_type_of_id", torch.bucketize(torch.arange(n_ids), self.legacy_type_starts,
                                                                      right=True) - 1, persistent=False)
        self.action_type_embedding = nn.Embedding(len(table), H)
        nn.init.normal_(self.action_type_embedding.weight, mean=0.0, std=0.02)
        self.action_feature_encoder = nn.Sequential(layer_init(nn.Linear(self.feature_dim, 32)), nn.Tanh(),
                                                    layer_init(nn.Linear(32, 32)), nn.Tanh())
        self.action_scorer = nn.Sequential(layer_init(nn.Linear(H + H + 32 + 2 * C, A)), nn.Tanh(),
                                           layer_init(nn.Linear(A, 1), std=0.01))
        # "+factored_scorer": p(source) from [state H | source tile's trunk features C | mean type embedding of the
        # group's actions H | log1p(group size) / 4 | no-tile flag], then the scorer above within the source
        self.factored_scorer = bool(factored_scorer)
        self.factored_exact_grad = False  # True: score every slot with autograd (memory grows with K again)
        if self.factored_scorer:
            self.source_scorer = nn.Sequential(layer_init(nn.Linear(H + C + H + 2, A)), nn.Tanh(),
                                               layer_init(nn.Linear(A, 1), std=0.01))
        # "+seat_rank" (nplayers): logits [seat j, place p] of every seat's final place, seat 0 = us, then the next
        # seats in turn order (the opponent slots' order); the placement cross-entropy trains it (seat_placement.py);
        # built last, so every other parameter draws the same initial values as without it
        self.seat_rank = bool(seat_rank)
        if self.seat_rank:
            self.seat_rank_head = nn.Sequential(layer_init(nn.Linear(combined_dim, A)), nn.Tanh(),
                                                layer_init(nn.Linear(A, N_MAX_SEATS * N_MAX_SEATS), std=0.01))

    # --- state ----------------------------------------------------------------------------------------------------
    def opponent_slots(self, scalar_raw: torch.Tensor):
        """(o [B, K, D], present [B, K]) from the observation's opponent block, or derived from the tribe block."""
        from pol_env.Tribes.py import environment_contract as EC

        if self.opponent_slice is not None:
            a, b = self.opponent_slice
            o = scalar_raw[:, a:b].reshape(-1, EC.OPPONENT_SLOTS, EC.OPPONENT_SLOT_DIM)
        else:
            tribe = scalar_raw[:, self.tribe_slice[0]:self.tribe_slice[1]] if self.tribe_slice is not None else None
            o = opponent_slots_from_tribe_block(tribe, scalar_raw.shape[0], scalar_raw.device, scalar_raw.dtype)
        return o, opponent_present(o)

    def scalar_embedding(self, spatial_emb, scalar_raw, o=None, present=None, strategy_z=None):
        if o is None:
            o, present = self.opponent_slots(scalar_raw)
        opp, phi = self.opponent_encoder(o, present)
        first, rest = self.scalar_backbone[0], self.scalar_backbone[1:]
        pre = first(scalar_raw) + opp
        if strategy_z is not None:  # +stratz_v1 (None: the free z, nothing added)
            pre = pre + self.stratz_input(strategy_z.to(pre.dtype))
        if not self.opponent_tribe_guess:
            return rest(pre)
        tribe_raw = scalar_raw[:, self.tribe_slice[0]:self.tribe_slice[1]]
        common = torch.cat([spatial_emb, rest(pre.clone()), tribe_raw], dim=-1)
        k = phi.shape[1]
        logits = self.tribe_guess_head(torch.cat([common.unsqueeze(1).expand(-1, k, -1), phi], dim=-1))
        self.last_tribe_guess_slot_logits = logits
        self.last_tribe_guess_logits = logits[:, 0]
        self.last_opponent_present = present
        guess = torch.softmax(logits[:, 0].float(), dim=-1).to(pre.dtype).detach()
        return rest(pre + self.tribe_guess_input(guess))

    def obs_norm_spec(self) -> dict:
        """obs_normalization.ChannelObsNormalizer's layout for this network (--norm-obs under any-size): the mask plane
        (the last plane) and every scalar read by value stay raw: W/30, H/30, area/900, n_seats/4 and each opponent
        slot's seat one-hot and alive flag (opponent_present thresholds the seat flags)."""
        from pol_env.Tribes.py import environment_contract as EC

        raw = []
        if self.size_scalar_index is not None:
            raw += [self.size_scalar_index + j for j in range(EC.ANY_SIZE_N_SEATS_OFFSET + 1)]
        if self.n_seats_index is not None:
            raw.append(self.n_seats_index)
        if self.opponent_slice is not None:
            for k in range(EC.OPPONENT_SLOTS):
                base = self.opponent_slice[0] + k * EC.OPPONENT_SLOT_DIM
                raw += [base + EC.OPP_SEAT_OFFSET + j for j in range(3)] + [base + EC.OPP_ALIVE_OFFSET]
        return {"channels": self.spatial_channels, "scalar_dim": self.scalar_dim,
                "mask_channel": self.spatial_channels - 1 if self.any_size else None,
                "raw_scalars": sorted(set(int(i) for i in raw))}
    def _env_width_ok(self, width: int) -> bool:
        if not self.any_size:
            return width == self.spatial_dim + self.scalar_dim
        c = self.spatial_channels
        p = int(round(max(0.0, (width - self.scalar_dim) / c) ** 0.5))
        return p > 0 and c * p * p + self.scalar_dim == width

    def split_z(self, x):
        """(observation, z or None): +stratz_v1 rows carry STRATZ_DIM z columns after the observation (recognised by
        the width, which no observation layout has: the planes' sizes differ by far more than STRATZ_DIM)."""
        Z = self.strategy_z_dim
        if not Z:
            return x, None
        width = int(x.shape[1])
        has = self._z_of_width.get(width)
        if has is None:
            has = width > Z and self._env_width_ok(width - Z) and not self._env_width_ok(width)
            self._z_of_width[width] = has
        return (x[:, :-Z], x[:, -Z:]) if has else (x, None)

    def pad_of(self, x) -> int:
        """The padded board side P of a batch (any-size: from its width; otherwise board_size)."""
        if not self.any_size:
            return self.board_size
        width = int(x.shape[1])
        p = self._pad_of_dim.get(width)
        if p is None:
            c = self.spatial_channels
            p = int(round(((width - self.scalar_dim) / c) ** 0.5))
            if c * p * p + self.scalar_dim != width:
                raise ValueError(f"{ANY_ARCH}: a {width}-wide observation is no {c} x P x P + {self.scalar_dim} layout")
            self._pad_of_dim[width] = p
        return p

    def split_obs(self, x):
        p = self.pad_of(x)
        d = self.spatial_channels * p * p
        planes = x[:, :d].contiguous().view(-1, self.spatial_channels, p, p)
        return planes, x[:, d:].contiguous()

    def scalars_of(self, x):
        return x[:, self.spatial_channels * self.pad_of(x) ** 2:]

    def board_hw_from(self, scalar_raw):
        """[B, 2] true (W, H) from the any-size scalars (W / 30, H / 30)."""
        from pol_env.Tribes.py.environment_contract import ANY_SIZE_SCALE

        i = self.size_scalar_index
        return torch.round(scalar_raw[:, i:i + 2].float() * ANY_SIZE_SCALE).long()

    def encode_state(self, x, return_grid=False, board_hw=None, strategy_z=None):
        if strategy_z is None:
            x, strategy_z = self.split_z(x)
        planes, scalar_raw = self.split_obs(x)
        if self.any_size:  # the mask plane (the last plane) is M; the stem reads it too (zero weight at warm start)
            mask = planes[:, -1:]
        else:
            mask = board_mask(planes.shape[0], self.board_size, self.board_size, board_hw, planes.device, planes.dtype)
        spatial_emb, grid = self.spatial_backbone(planes, return_grid=True, mask=mask)
        combined = torch.cat([spatial_emb, self.scalar_embedding(spatial_emb, scalar_raw, strategy_z=strategy_z)],
                             dim=-1)
        h = self.state_fusion(combined)
        return (h, combined, grid) if return_grid else (h, combined)

    def n_seats(self, scalar_raw):
        """[B] seat count from the observation's n_seats / 4 scalar, None when the observation has none (2 seats)."""
        if self.n_seats_index is None:
            return None
        return torch.round(scalar_raw[:, self.n_seats_index].float() * N_MAX_SEATS).long()

    def seat_win_logits(self, combined, n_seats=None):
        """[B, N_MAX_SEATS] logits (seat 0 = us, then the next seats in turn order); seats past n_seats masked."""
        logits = self.seat_value_head(combined).float()
        if n_seats is not None:
            seat = torch.arange(N_MAX_SEATS, device=logits.device).unsqueeze(0)
            logits = logits.masked_fill(seat >= n_seats.view(-1, 1).clamp(2, N_MAX_SEATS), float("-inf"))
        return logits

    def seat_rank_logits(self, combined, n_seats=None):
        """[B, N_MAX_SEATS, N_MAX_SEATS] logits (seat j, place p = 1..N_MAX_SEATS); places past n_seats masked."""
        logits = self.seat_rank_head(combined).float().view(-1, N_MAX_SEATS, N_MAX_SEATS)
        if n_seats is not None:
            place = torch.arange(N_MAX_SEATS, device=logits.device).view(1, 1, -1)
            logits = logits.masked_fill(place >= n_seats.view(-1, 1, 1).clamp(2, N_MAX_SEATS), float("-inf"))
        return logits

    def seat_expected_rewards(self, combined, n_seats):
        """[B, N_MAX_SEATS] each seat's expected placement reward sum_p P_j(p) r_n(p) (the vector value)."""
        probs = torch.softmax(self.seat_rank_logits(combined, n_seats), dim=-1)
        return (probs * placement_rewards(n_seats).unsqueeze(1)).sum(dim=-1)

    def value_from(self, combined, scalar_raw):
        v = self.critic(combined)
        if not (self.nseat_value or self.seat_rank):
            return v
        n = self.n_seats(scalar_raw)
        if self.nseat_value:
            win = self.seat_win_logits(combined, n)
            self.last_seat_win_logits = win
        if self.seat_rank:
            rank = self.seat_rank_logits(combined, n)
            self.last_seat_rank_logits = rank
        if n is None:
            return v
        if self.seat_rank:  # the expected placement reward of our seat
            probs = torch.softmax(rank[:, 0], dim=-1)
            base = (probs * placement_rewards(n)).sum(dim=-1, keepdim=True)
        else:
            p = torch.softmax(win, dim=-1)[:, :1]
            base = 2.0 * p - 1.0
        return torch.where((n > 2).view(-1, 1), base.to(v.dtype), v)

    def get_value(self, x, board_hw=None):
        x, z = self.split_z(x)
        _, combined = self.encode_state(x, board_hw=board_hw, strategy_z=z)
        return self.value_from(combined, self.scalars_of(x))

    # --- actions --------------------------------------------------------------------------------------------------
    def legal_columns(self, legal_ids, features):
        """(features [B, K, 161], type_id, src, tgt [B, K] int64)."""
        if self.legal_int_columns:
            ints = features[..., self.feature_dim:self.feature_dim + LEGAL_INT_COLUMNS].round().long()
            return features[..., : self.feature_dim], ints[..., 0], ints[..., 1], ints[..., 2]
        t, s, g = derive_legal_columns(legal_ids, features, self.legacy_type_starts, self.legacy_type_has_tile,
                                       type_of_id=self.legacy_type_of_id)
        return features, t, s, g

    @staticmethod
    def _gather(flat, tiles):
        idx = tiles.clamp(min=0)
        out = flat.gather(1, idx.unsqueeze(-1).expand(-1, -1, flat.shape[-1]))
        return out * (tiles >= 0).unsqueeze(-1).to(out.dtype)

    def _padded_tiles(self, tiles, board_hw, pad=None):
        """Env tile index x * H + y (true H) -> index into the padded P x P grid (x * P + y)."""
        if board_hw is None:
            return tiles
        pad = self.board_size if pad is None else int(pad)
        h = torch.as_tensor(board_hw, device=tiles.device).long().view(-1, 2)[:, 1:2].clamp_min(1)
        return torch.where(tiles >= 0, (tiles // h) * pad + tiles % h, tiles)

    def _bad_type_report(self, bad, type_id, legal_ids, raw, valid, n_types):
        """The out-of-range error's message; with POLYVISION_DEBUG_DUMP_DIR set, the offending tensors are saved there."""
        rows = bad.any(dim=1).nonzero().view(-1)[:8].tolist()
        msg = (f"legal action type id outside the network's {n_types} types: {int(bad.sum())} slot(s) in rows {rows}; "
               f"type ids {type_id[bad][:8].tolist()}, global ids {legal_ids[bad][:8].tolist()}, "
               f"int_columns={self.legal_int_columns}, feature width {raw.shape[-1]}, K={valid.shape[1]}, "
               f"device {type_id.device}")
        out = os.environ.get("POLYVISION_DEBUG_DUMP_DIR")
        if out:
            path = os.path.join(out, f"bad_type_{os.getpid()}.pt")
            torch.save({"type_id": type_id.cpu(), "legal_ids": legal_ids.cpu(), "features": raw.cpu(),
                        "valid": valid.cpu(), "starts": getattr(self, "legacy_type_starts", torch.empty(0)).cpu()}, path)
            msg += f"; tensors saved to {path}"
        return msg

    def _slot_scores(self, h, flat, type_id, features, src, tgt, step):
        """The per-action scorer over [B, K] slots, in chunks of `step` -> [B, K]."""
        K = int(type_id.shape[1])
        parts = []
        for k0 in range(0, K, step):
            sl = slice(k0, min(K, k0 + step))
            kc = sl.stop - sl.start
            x = torch.cat([h.unsqueeze(1).expand(-1, kc, -1), self.action_type_embedding(type_id[:, sl]),
                           self.action_feature_encoder(features[:, sl]), self._gather(flat, src[:, sl]),
                           self._gather(flat, tgt[:, sl])], dim=-1)
            parts.append(self.action_scorer(x).squeeze(-1))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    def _source_log_probs(self, h, flat, type_id, src, valid, pad):
        """("+factored_scorer") (log p(source) of each slot's group [B, K], gidx [B, K], group count S)."""
        gidx, gkey, gvalid, counts = source_groups(src, valid, pad * pad)
        B, S = gkey.shape
        H = h.shape[-1]
        # mean type embedding per group as (group x type counts) @ embedding table: autograd keeps the [B, S, types]
        # count matrix, not a [B, K, H] embedding per slot (invalid slots sit in the dummy group S, dropped)
        W = self.action_type_embedding.weight
        T = W.shape[0]
        with torch.no_grad():
            cnt = torch.zeros(B, (S + 1) * T, dtype=W.dtype, device=h.device).scatter_add_(
                1, gidx * T + type_id, valid.to(W.dtype))[:, : S * T].view(B, S, T)
            cnt = cnt / counts.clamp_min(1).unsqueeze(-1).to(W.dtype)
        pooled = torch.matmul(cnt, W).to(h.dtype)
        tile = torch.where(gvalid & (gkey < pad * pad), gkey, torch.full_like(gkey, -1))
        no_tile = (gvalid & (gkey == pad * pad)).to(h.dtype).unsqueeze(-1)
        size = (torch.log1p(counts.to(h.dtype)) / 4.0).unsqueeze(-1)
        x = torch.cat([h.unsqueeze(1).expand(-1, S, -1), self._gather(flat, tile), pooled, size, no_tile], dim=-1)
        g = self.source_scorer(x).squeeze(-1)
        lpg = torch.log_softmax(g.masked_fill(~gvalid, float("-inf")), dim=-1)
        lpg = torch.where(gvalid, lpg, torch.zeros_like(lpg))
        lpg = torch.cat([lpg, lpg.new_zeros(B, 1)], dim=1)
        return lpg.gather(1, gidx), gidx, S

    def _factored_logits(self, h, flat, type_id, features, src, tgt, valid, pad, step, selected_slot=None):
        """("+factored_scorer") log p(a) = log p(src(a)) + log p(a | src(a)) over the legal slots [B, K]."""
        lp_src, gidx, S = self._source_log_probs(h, flat, type_id, src, valid, pad)
        if not (torch.is_grad_enabled() and selected_slot is not None) or self.factored_exact_grad:
            cond = self._slot_scores(h, flat, type_id, features, src, tgt, step)
        else:
            # the PPO update: every score without autograd, then the selected action's group again with it
            B, K = type_id.shape
            with torch.no_grad():
                cond_det = self._slot_scores(h.detach(), flat.detach(), type_id, features, src, tgt, step)
            sel_g = gidx.gather(1, selected_slot.long().view(-1, 1))
            in_sel = (gidx == sel_g) & valid
            n_sel = in_sel.sum(dim=1)
            ks = max(1, int(n_sel.max()))
            idx = (~in_sel).long().sort(dim=1, stable=True)[1][:, :ks]
            ok = torch.arange(ks, device=idx.device).unsqueeze(0) < n_sel.unsqueeze(1)
            fidx = idx.unsqueeze(-1).expand(-1, -1, features.shape[-1])
            sc = self._slot_scores(h, flat, type_id.gather(1, idx), features.gather(1, fidx), src.gather(1, idx),
                                   tgt.gather(1, idx), step)
            base = torch.cat([cond_det.to(sc.dtype), sc.new_zeros(B, 1)], dim=1)
            cond = base.scatter(1, torch.where(ok, idx, torch.full_like(idx, K)),
                                torch.where(ok, sc, torch.zeros_like(sc)))[:, :K]
        return lp_src + group_log_softmax(cond, gidx, valid, S)

    def _distribution(self, h, grid, legal_global_ids, legal_action_valid_mask, legal_action_features,
                      board_hw=None, chunk=None, selected_slot=None):
        valid = legal_action_valid_mask.bool()
        if not valid.any(dim=-1).all():
            raise ValueError("Each policy decision requires at least one valid legal action")
        raw = legal_action_features.double() if h.dtype == torch.float64 else legal_action_features.float()
        features, type_id, src, tgt = self.legal_columns(legal_global_ids, raw)
        n_types = self.action_type_embedding.num_embeddings
        bad = ((type_id < 0) | (type_id >= n_types)) & valid
        if bool(bad.any()):
            raise ValueError(self._bad_type_report(bad, type_id, legal_global_ids, raw, valid, n_types))
        type_id = type_id.clamp(0, n_types - 1)
        pad = int(grid.shape[2])
        src, tgt = self._padded_tiles(src, board_hw, pad), self._padded_tiles(tgt, board_hw, pad)
        flat = grid.flatten(2).transpose(1, 2)
        step = self.scorer_chunk if chunk is None else max(1, int(chunk))
        if self.factored_scorer:
            logits = self._factored_logits(h, flat, type_id, features, src, tgt, valid, pad, step, selected_slot)
        else:
            logits = self._slot_scores(h, flat, type_id, features, src, tgt, step)
        return Categorical(logits=logits.float().masked_fill(~valid, -1e8))

    def _board_hw(self, x, board_hw):
        if self.any_size and board_hw is None:
            return self.board_hw_from(self.scalars_of(x))
        return board_hw

    def get_action_distribution(self, x, action_mask=None, legal_global_ids=None, legal_action_valid_mask=None,
                                legal_action_features=None, board_hw=None):
        x, z = self.split_z(x)
        board_hw = self._board_hw(x, board_hw)
        h, _, grid = self.encode_state(x, return_grid=True, board_hw=board_hw, strategy_z=z)
        return self._distribution(h, grid, legal_global_ids, legal_action_valid_mask, legal_action_features,
                                  board_hw=board_hw)

    def get_action_and_value(self, x, action=None, action_mask=None, legal_global_ids=None,
                             legal_action_valid_mask=None, legal_action_features=None, selected_slot=None,
                             return_distribution=False, board_hw=None):
        x, z = self.split_z(x)
        board_hw = self._board_hw(x, board_hw)
        h, combined, grid = self.encode_state(x, return_grid=True, board_hw=board_hw, strategy_z=z)
        value = self.value_from(combined, self.scalars_of(x))
        legal_ids = legal_global_ids.long()
        # "+factored_scorer": the selected-group shortcut gives exact gradients for log_prob(selected) only; a caller
        # that takes the whole distribution (the anchor KL, the kickstart cross-entropy) differentiates every slot's
        # log p, so it gets the exact path (every slot scored with autograd)
        probs = self._distribution(h, grid, legal_global_ids, legal_action_valid_mask, legal_action_features,
                                   board_hw=board_hw, selected_slot=None if return_distribution else selected_slot)
        selected_slot = probs.sample() if selected_slot is None else selected_slot.long()
        if selected_slot.ndim != 1:
            selected_slot = selected_slot.view(-1)
        selected_global_id = legal_ids.gather(1, selected_slot.unsqueeze(1)).squeeze(1)
        out = (selected_global_id, selected_slot, probs.log_prob(selected_slot), probs.entropy(), value)
        return out + (probs,) if return_distribution else out


def any_size_pad_of(obs_dim: int) -> int:
    """The padded board side P of an any-size observation width (environment_contract.observation_layout with
    any_size=True and the active settings); ValueError if no engine size matches."""
    from pol_env.Tribes.py import environment_contract as EC

    for p in (8,) + tuple(range(11, 31)):
        if EC.observation_layout(p, p, any_size=True).expected_obs_dim == int(obs_dim):
            return p
    raise ValueError(f"{ANY_ARCH}: no any-size layout of side 8 or 11..30 has {obs_dim} values")


def new_parameter_names(agent: nn.Module, init_report: dict) -> list:
    """Names of the agent's parameters that --init-from left at their fresh initialisation (absent from, or not
    shaped as in, the init checkpoint): the second Adam group of --new-param-lr-mult."""
    fresh = set(init_report.get("kept_fresh") or ())
    return [n for n, _ in agent.named_parameters() if n in fresh]

