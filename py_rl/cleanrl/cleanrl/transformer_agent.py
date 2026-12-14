"""Encoder-only transformer policy with a key-query move head (network_arch spatial_transformer_kq, CHANGELOG 150).

Inspired by Ataraxos (Stratego): the board is a sequence of tokens with learned absolute positional embeddings, a
pre-LN transformer encoder mixes them, and a move is scored by the dot product of a query from its source tile and
a key from its target tile. See docs/transformer-policy.md.

Tokens (fixed length, no padding mask): [CLS, 121 tile tokens, scalar tokens].
  - Tile token t = x*11 + y reads the C grid-plane values of tile (x, y) (planes are flattened [x, y], the
    convention of SpatialResNetAgent.gather_local_features), through one Linear plus a learned position.
  - Scalar tokens: one per contiguous observation block (legacy+economy, tech, one per city slot, diplomacy, fog
    memory, one per polybots-extra group), each through its own Linear plus a learned token identity. The groups
    come from observation_layout() at construction time, so the class works under any 11x11 layout.
  - CLS is the global state: the actor critic head and the tile-less actions read it.

Action head, for each legal slot (type, 161 features, source tile s, target tile t; has_tile = 0 for END_TURN,
RESEARCH_TECH, diplomacy, DECLARE_WAR and SEND_STARS; s and t come from features[..., 43:47], except for BUILD_ROAD,
DISBAND, BURN_FOREST, DESTROY, MAKE_VETERAN, HEAL_OTHERS (s = t = the id's tile) and CONVERT, INFILTRATE (s, t from
the id's pair), whose features carry no coordinates):
    logit = has_tile * <q(tile_s) + type_query[type], k(tile_t)> / sqrt(d_key)
          + head_out(tanh(cls_proj(cls) + type_embedding[type] + feat_proj(enc(features))
                          + has_tile * (src_proj(tile_s) + tgt_proj(tile_t))))
The second term reads everything the composed ResNet scorer reads (state, type, features, the two tiles); the
first is the Ataraxos pair term. Masking is the ResNet's: float32 logits, -1e8 on invalid slots.

Deliberately NOT a SpatialResNetAgent subclass and without the attributes action_scorer, composed_actions,
spatial_backbone and encode_state: ResNet-only tools (polybots_trim_policy, batched snapshot_exact, arena_bot,
init_from's raw-observation remaps) key on those, and must fall back or refuse instead of misreading this network.
No dropout and no BatchNorm, so train() and eval() compute the same function (the ragged recompute gate needs it).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical

from py_rl.cleanrl.cleanrl.spatial_agent import BOARD_HEIGHT, BOARD_WIDTH, layer_init, observation_sizes

KQ_WIDTHS = {"d_model": 128, "heads": 4, "layers": 4, "ff": 512, "d_key": 64, "scorer": 128, "feat": 64}
KQ_WIDE_WIDTHS = {"d_model": 192, "heads": 6, "layers": 6, "ff": 768, "d_key": 96, "scorer": 192, "feat": 64}
TRANSFORMER_ARCHS = ("spatial_transformer_kq", "spatial_transformer_kq_wide")
N_TILES = BOARD_WIDTH * BOARD_HEIGHT
TILE_FROM_FEATURES, TILE_FROM_ID, PAIR_FROM_ID = 0, 1, 2


def tile_source_of(type_name: str) -> int:
    """TILE_FROM_ID for the extra "tile" families, PAIR_FROM_ID for the extra "pair" families and INFILTRATE,
    TILE_FROM_FEATURES otherwise."""
    from pol_env.Tribes.py.environment_contract import COMBAT_EXTRA_ACTION_FAMILIES

    family = type_name.split("/", 1)[0]
    kind = "pair" if family == "INFILTRATE" else COMBAT_EXTRA_ACTION_FAMILIES.get(family)
    return {"tile": TILE_FROM_ID, "pair": PAIR_FROM_ID}.get(kind, TILE_FROM_FEATURES)


def scalar_token_groups(layout):
    """[(name, start, end)] of the scalar tokens in absolute observation indices; empty blocks are skipped.
    City slots are returned as city_0..city_{n-1} (they share one projection)."""
    groups = [("core", layout.legacy_scalar_start, layout.economy_scalar_end),
              ("tech", layout.tech_vector_start, layout.tech_vector_end)]
    for i in range(layout.city_slots):
        a = layout.city_block_start + i * layout.city_slot_dim
        groups.append((f"city_{i}", a, a + layout.city_slot_dim))
    groups.append(("diplomacy", layout.diplomacy_scalar_start, layout.diplomacy_scalar_end))
    groups.append(("fog", layout.fog_scalar_start, layout.fog_scalar_end))
    a, b = layout.polybots_extra_scalar_start, layout.polybots_extra_scalar_end
    if b > a:
        from pol_env.Tribes.py import polybots_extra
        names = polybots_extra.scalar_names()
        if len(names) != b - a:
            raise ValueError(f"polybots extra scalars: {len(names)} names for a {b - a}-wide block")
        prefixes = [n.split(".", 1)[0] for n in names]
        start = 0
        for j in range(1, len(prefixes) + 1):
            if j == len(prefixes) or prefixes[j] != prefixes[start]:
                name = f"pbx.{prefixes[start]}"
                if any(g[0] == name for g in groups):
                    raise ValueError(f"polybots extra scalar group {prefixes[start]} is not contiguous")
                groups.append((name, a + start, a + j))
                start = j
    groups = [g for g in groups if g[2] > g[1]]
    covered = sum(e - s for _, s, e in groups)
    if covered != layout.scalar_dim:
        raise ValueError(f"scalar token groups cover {covered} of {layout.scalar_dim} scalars")
    return groups


class EncoderBlock(nn.Module):
    """Pre-LN transformer block: z + O(SDPA(LN(z))), then z + W2(GELU(W1(LN(z))))."""

    def __init__(self, d, heads, ff):
        super().__init__()
        if d % heads:
            raise ValueError(f"d_model={d} is not divisible by heads={heads}")
        self.heads = int(heads)
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ff)
        self.ff2 = nn.Linear(ff, d)

    def forward(self, z):
        b, n, d = z.shape
        q, k, v = self.qkv(self.ln1(z)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)  # [b, heads, n, d/heads]; no mask, no dropout
        z = z + self.out(a.transpose(1, 2).reshape(b, n, d))
        return z + self.ff2(F.gelu(self.ff1(self.ln2(z))))


class SpatialTransformerKQAgent(nn.Module):
    """Transformer policy with the SpatialResNetAgent interface (get_value, get_action_distribution,
    get_action_and_value), for actor_mode legal_features only."""

    # Read by ppo.py's structural checks in place of action_embedding / action_scorer.
    kq_action_head = True

    def __init__(self, envs=None, action_space_n: int = 63913, actor_mode: str = "legal_features",
                 max_legal_actions: int = 256, legal_action_feature_dim: int = 47,
                 spatial_channels: int | None = None, scalar_dim: int | None = None,
                 local_action_features: bool = False, composed_actions: bool = False, widths: dict | None = None):
        super().__init__()
        del local_action_features, composed_actions  # accepted for interface parity; always tile-gathered
        w = {**KQ_WIDTHS, **(widths or {})}
        self.widths = w
        self.actor_mode = str(actor_mode).strip().lower()
        if self.actor_mode != "legal_features":
            raise ValueError(f"spatial_transformer_kq supports actor_mode=legal_features only, not {actor_mode}")
        from pol_env.Tribes.py.environment_contract import observation_layout

        expected_channels, expected_scalar = observation_sizes()
        spatial_channels = expected_channels if spatial_channels is None else int(spatial_channels)
        scalar_dim = expected_scalar if scalar_dim is None else int(scalar_dim)
        if spatial_channels != expected_channels or scalar_dim != expected_scalar:
            raise ValueError(
                f"Spatial agent requires the {expected_channels}-channel 11x11 observation contract "
                f"with {expected_scalar} scalars for the active rules")
        if envs is not None and getattr(envs, "single_observation_space", None) is not None:
            obs_dim = int(np.array(envs.single_observation_space.shape).prod())
            if obs_dim != spatial_channels * N_TILES + scalar_dim:
                raise ValueError(f"Spatial agent got a {obs_dim}-dim observation; expected "
                                 f"{spatial_channels} x 11 x 11 + {scalar_dim}")
        layout = observation_layout(BOARD_WIDTH, BOARD_HEIGHT)
        if layout.legacy_scalar_start != spatial_channels * N_TILES:
            raise ValueError("grid planes must form one block before the scalars")
        self.spatial_channels = spatial_channels
        self.n_planes = spatial_channels * N_TILES
        self.max_legal_actions = int(max_legal_actions)
        self.legal_action_feature_dim = int(legal_action_feature_dim)
        n_actions = envs.single_action_space.n if envs is not None else action_space_n

        d, dk, A, fe = w["d_model"], w["d_key"], w["scorer"], w["feat"]
        # --- tokens
        self.tile_embed = nn.Linear(spatial_channels, d)
        self.tile_pos = nn.Parameter(torch.zeros(N_TILES, d))
        groups = scalar_token_groups(layout)
        city = [g for g in groups if g[0].startswith("city_")]
        other = [g for g in groups if not g[0].startswith("city_")]
        self.scalar_group_names = [g[0] for g in other]
        self.scalar_group_bounds = [(int(s), int(e)) for _, s, e in other]
        self.scalar_group_embed = nn.ModuleList([nn.Linear(e - s, d) for _, s, e in other])
        self.n_city_slots = len(city)
        self.city_block = (city[0][1], city[-1][2]) if city else (0, 0)
        self.city_slot_dim = (city[0][2] - city[0][1]) if city else 0
        if city:
            self.city_slot_proj = nn.Linear(self.city_slot_dim, d)  # shared; scalar_token_embed tells slots apart
        self.n_scalar_tokens = len(other) + len(city)
        self.scalar_token_embed = nn.Parameter(torch.zeros(self.n_scalar_tokens, d))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        # --- encoder
        self.blocks = nn.ModuleList([EncoderBlock(d, w["heads"], w["ff"]) for _ in range(w["layers"])])
        self.final_ln = nn.LayerNorm(d)
        self._init_trunk(w["layers"])
        # --- critic (auxiliary under --privileged-critic; same name as the ResNet's for the ".critic." filters)
        self.critic = nn.Sequential(layer_init(nn.Linear(d, A)), nn.Tanh(), layer_init(nn.Linear(A, A)), nn.Tanh(),
                                    layer_init(nn.Linear(A, 1), std=1.0))
        # --- action head
        from py_rl.cleanrl.cleanrl.action_types import action_type_table_for_action_space

        table = action_type_table_for_action_space(n_actions, BOARD_WIDTH, BOARD_HEIGHT)
        self.action_type_names = [name for name, _, _ in table]
        self.register_buffer("action_type_starts", torch.tensor([s for _, s, _ in table], dtype=torch.long))
        self.register_buffer("action_type_has_tile", torch.tensor([t for _, _, t in table], dtype=torch.bool))
        # Where each type's tiles come from (review finding 1): TILE_FROM_FEATURES reads features[..., 43:47];
        # the extra tile/pair families and INFILTRATE get coordinates (0, 0, 0, 0) from both feature paths
        # (register_env._extract_action_coordinates, batched legal_features COORDS_OF), so their tiles are decoded
        # from the global id instead. Derived from the catalog, so not saved in the state dict.
        self.register_buffer("action_type_tile_source",
                             torch.tensor([tile_source_of(name) for name, _, _ in table], dtype=torch.long),
                             persistent=False)
        self.action_type_embedding = nn.Embedding(len(table), A)
        nn.init.normal_(self.action_type_embedding.weight, mean=0.0, std=0.02)
        self.type_query = nn.Embedding(len(table), dk)
        nn.init.zeros_(self.type_query.weight)
        self.action_feature_encoder = nn.Sequential(
            layer_init(nn.Linear(self.legal_action_feature_dim, fe)), nn.Tanh(), layer_init(nn.Linear(fe, fe)),
            nn.Tanh())
        self.q_proj = nn.Linear(d, dk)
        self.k_proj = nn.Linear(d, dk)
        self.src_proj = nn.Linear(d, A)
        self.tgt_proj = nn.Linear(d, A, bias=False)
        self.cls_proj = nn.Linear(d, A)
        self.feat_proj = nn.Linear(fe, A)
        for m in (self.q_proj, self.k_proj, self.src_proj, self.tgt_proj, self.cls_proj, self.feat_proj):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        self.head_out = layer_init(nn.Linear(A, 1), std=0.01)
        self.d_key = dk

    def _init_trunk(self, layers):
        mods = [self.tile_embed, *self.scalar_group_embed]
        if self.n_city_slots:
            mods.append(self.city_slot_proj)
        for blk in self.blocks:
            mods += [blk.qkv, blk.out, blk.ff1, blk.ff2]
        for m in mods:
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        with torch.no_grad():
            for blk in self.blocks:
                blk.out.weight.mul_(1.0 / math.sqrt(2 * layers))
                blk.ff2.weight.mul_(1.0 / math.sqrt(2 * layers))
        for p in (self.tile_pos, self.scalar_token_embed, self.cls_token):
            nn.init.normal_(p, std=0.02)

    # ------------------------------------------------------------------ trunk
    def encode(self, x: torch.Tensor):
        """(cls [B, d], tiles [B, 121, d]); tile t is (x, y) with t = x*11 + y."""
        b = x.shape[0]
        planes = x[:, :self.n_planes].reshape(b, self.spatial_channels, N_TILES).transpose(1, 2)
        tokens = [self.cls_token.expand(b, -1, -1), self.tile_embed(planes) + self.tile_pos]
        scal = []
        for i, lin in enumerate(self.scalar_group_embed):
            s, e = self.scalar_group_bounds[i]
            scal.append(lin(x[:, s:e]).unsqueeze(1))
        if self.n_city_slots:
            s, e = self.city_block
            cities = x[:, s:e].reshape(b, self.n_city_slots, self.city_slot_dim)
            scal.append(self.city_slot_proj(cities))
        tokens.append(torch.cat(scal, dim=1) + self.scalar_token_embed)
        z = torch.cat(tokens, dim=1)
        for blk in self.blocks:
            z = blk(z)
        z = self.final_ln(z)
        return z[:, 0], z[:, 1:1 + N_TILES]

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        cls, _ = self.encode(x)
        return self.critic(cls)

    # ------------------------------------------------------------------ head
    def action_types(self, legal_ids):
        """Global action IDs -> action-type indices (identical to SpatialResNetAgent.action_types)."""
        ids = legal_ids.long().clamp(min=0).contiguous()
        return torch.bucketize(ids, self.action_type_starts, right=True) - 1

    @staticmethod
    def tile_indices(features):
        """(source, target) tile indices [B, K] from features[..., 43:47] (as gather_local_features)."""
        xy = (features[..., 43:47].clamp(0, 1) * (BOARD_WIDTH - 1)).round().long()
        return xy[..., 0] * BOARD_HEIGHT + xy[..., 1], xy[..., 2] * BOARD_HEIGHT + xy[..., 3]

    def action_tiles(self, legal_global_ids, features, types=None):
        """(source, target) tile indices [B, K]: from features[..., 43:47], except for the types whose features
        carry no coordinates, where the catalog id encodes them (tile = id - start; pair = divmod(id - start, 121),
        both with tile = x*11 + y, the plane order)."""
        ids = legal_global_ids.long().clamp(min=0)
        types = self.action_types(ids) if types is None else types
        src, tgt = self.tile_indices(features)
        mode = self.action_type_tile_source[types]
        off = (ids - self.action_type_starts[types]).clamp(0, N_TILES * N_TILES - 1)
        tile = off.clamp(max=N_TILES - 1)
        src = torch.where(mode == TILE_FROM_ID, tile, torch.where(mode == PAIR_FROM_ID, off // N_TILES, src))
        tgt = torch.where(mode == TILE_FROM_ID, tile, torch.where(mode == PAIR_FROM_ID, off % N_TILES, tgt))
        return src, tgt

    def scores(self, cls, tiles, legal_global_ids, legal_action_valid_mask, legal_action_features):
        """Masked float32 logits [B, K] (invalid slots -1e8)."""
        valid = legal_action_valid_mask.bool()
        if not valid.any(dim=-1).all():
            raise ValueError("Each policy decision requires at least one valid legal action")
        types = self.action_types(legal_global_ids)
        features = legal_action_features.float()
        src, tgt = self.action_tiles(legal_global_ids, features, types)
        has_tile = self.action_type_has_tile[types].unsqueeze(-1).to(tiles.dtype)

        def gather(t, idx):
            return t.gather(1, idx.unsqueeze(-1).expand(-1, -1, t.shape[-1]))

        kq = (((gather(self.q_proj(tiles), src) + self.type_query(types)) * gather(self.k_proj(tiles), tgt))
              .sum(-1, keepdim=True) * (has_tile / math.sqrt(self.d_key)))
        hidden = torch.tanh(self.cls_proj(cls).unsqueeze(1) + self.action_type_embedding(types)
                            + self.feat_proj(self.action_feature_encoder(features))
                            + has_tile * (gather(self.src_proj(tiles), src) + gather(self.tgt_proj(tiles), tgt)))
        logits = (kq + self.head_out(hidden)).squeeze(-1)
        return logits.float().masked_fill(~valid, -1e8)

    def get_action_distribution(self, x, action_mask=None, legal_global_ids=None, legal_action_valid_mask=None,
                                legal_action_features=None) -> Categorical:
        cls, tiles = self.encode(x)
        return Categorical(logits=self.scores(cls, tiles, legal_global_ids, legal_action_valid_mask,
                                              legal_action_features))

    def get_action_and_value(self, x, action=None, action_mask=None, legal_global_ids=None,
                             legal_action_valid_mask=None, legal_action_features=None, selected_slot=None,
                             return_distribution=False):
        """(global id, slot, log-prob, entropy, value[, distribution]) as SpatialResNetAgent.get_action_and_value."""
        cls, tiles = self.encode(x)
        value = self.critic(cls)
        legal_ids = legal_global_ids.long()
        probs = Categorical(logits=self.scores(cls, tiles, legal_global_ids, legal_action_valid_mask,
                                               legal_action_features))
        selected_slot = probs.sample() if selected_slot is None else selected_slot.long()
        if selected_slot.ndim != 1:
            selected_slot = selected_slot.view(-1)
        selected_global_id = legal_ids.gather(1, selected_slot.unsqueeze(1)).squeeze(1)
        out = (selected_global_id, selected_slot, probs.log_prob(selected_slot), probs.entropy(), value)
        return out + (probs,) if return_distribution else out
