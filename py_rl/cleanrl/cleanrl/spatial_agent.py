"""Spatial ResNet Agent for Polytopia (PolyVision).

Implements 2D multi-channel convolutional/residual spatial encoding
alongside scalar feature networks to preserve map topology, road connectivity,
and spatial adjacency on the 11x11 board grid.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

# Observation sizes under the default (tribes_2020) rules. The 2.15 rules append Diplomacy channels and scalars
# (pol_env/Tribes/py/environment_contract.py), so the agent reads its sizes from observation_layout().
SPATIAL_CHANNELS = 52
BOARD_WIDTH = 11
BOARD_HEIGHT = 11
SPATIAL_DIM = SPATIAL_CHANNELS * BOARD_WIDTH * BOARD_HEIGHT  # 6292
SCALAR_DIM = 132  # 6424 - 6292


def observation_sizes(rules_version=None):
    """(spatial channels, scalar dim) of the 11x11 observation under the given (default: active) rules."""
    from pol_env.Tribes.py.environment_contract import observation_layout

    layout = observation_layout(BOARD_WIDTH, BOARD_HEIGHT, rules_version)
    return layout.spatial_channels, layout.scalar_dim


# Layer sizes of SpatialResNetAgent. DEFAULT_WIDTHS are those of every checkpoint before CHANGELOG 101; WIDE_WIDTHS
# are network_arch spatial_resnet_composed_wide's (2,064,226 parameters instead of 331,682).
DEFAULT_WIDTHS = {"channels": 64, "blocks": 3, "spatial": 128, "state": 64, "scorer": 64}
WIDE_WIDTHS = {"channels": 128, "blocks": 6, "spatial": 256, "state": 128, "scorer": 128}


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    if hasattr(layer, "weight") and layer.weight is not None:
        torch.nn.init.orthogonal_(layer.weight, std)
    if hasattr(layer, "bias") and layer.bias is not None:
        torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ResBlock(nn.Module):
    """Basic 2D Residual Block with orthogonal initialization."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = layer_init(nn.Conv2d(channels, channels, kernel_size=3, padding=1))
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = layer_init(nn.Conv2d(channels, channels, kernel_size=3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        out = self.relu(out + residual)
        return out


class SpatialResNetBackbone(nn.Module):
    """Processes 52-channel 11x11 grid planes into a spatial embedding vector."""

    def __init__(self, in_channels: int = SPATIAL_CHANNELS, hidden_channels: int = 64, out_dim: int = 128,
                 blocks: int = 3):
        super().__init__()
        self.stem = nn.Sequential(
            layer_init(nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)),
            nn.ReLU(inplace=True),
        )
        self.blocks = int(blocks)
        for i in range(1, self.blocks + 1):  # res1, res2, ...: the keys of every checkpoint with 3 blocks
            setattr(self, f"res{i}", ResBlock(hidden_channels))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            layer_init(nn.Linear(hidden_channels, out_dim)),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, return_grid=False):
        # x: [B, 52, 11, 11]
        out = self.stem(x)
        for i in range(1, self.blocks + 1):
            out = getattr(self, f"res{i}")(out)
        grid = out
        out = self.head(self.pool(out).flatten(1))
        return (out, grid) if return_grid else out


class SpatialResNetAgent(nn.Module):
    """Superhuman candidate agent architecture combining spatial ResNet and scalar MLP.

    Compatible with existing PolyVision action spaces and checkpoint loaders.
    """

    def __init__(
        self,
        envs=None,
        action_space_n: int = 63913,
        actor_mode: str = "legal_features",
        max_legal_actions: int = 256,
        legal_action_feature_dim: int = 47,
        spatial_channels: int | None = None,
        scalar_dim: int | None = None,
        local_action_features: bool = False,
        composed_actions: bool = False,
        widths: dict | None = None,
        opponent_tribe_guess: bool = False,
    ):
        super().__init__()
        # widths (network_arch spatial_resnet_composed_wide, CHANGELOG): trunk channels, residual blocks, spatial
        # embedding, state (fusion) and action-scorer sizes. The defaults are every earlier checkpoint's.
        w = {**DEFAULT_WIDTHS, **(widths or {})}
        self.widths = w
        # composed_actions replaces the per-ID embedding with action type + local grid features.
        self.composed_actions = bool(composed_actions)
        self.local_action_features = bool(local_action_features) or self.composed_actions
        expected_channels, expected_scalar = observation_sizes()
        spatial_channels = expected_channels if spatial_channels is None else int(spatial_channels)
        scalar_dim = expected_scalar if scalar_dim is None else int(scalar_dim)
        if spatial_channels != expected_channels or scalar_dim != expected_scalar:
            raise ValueError(
                f"Spatial agent requires the {expected_channels}-channel 11x11 observation contract "
                f"with {expected_scalar} scalars for the active rules"
            )
        if envs is not None and getattr(envs, "single_observation_space", None) is not None:
            obs_dim = int(np.array(envs.single_observation_space.shape).prod())
            if obs_dim != spatial_channels * BOARD_WIDTH * BOARD_HEIGHT + scalar_dim:
                raise ValueError(f"Spatial agent got a {obs_dim}-dim observation; expected "
                                 f"{spatial_channels} x 11 x 11 + {scalar_dim}")
        self.spatial_channels = spatial_channels
        self.spatial_dim = spatial_channels * BOARD_WIDTH * BOARD_HEIGHT
        self.actor_mode = str(actor_mode).strip().lower()
        if self.actor_mode not in ("legal_only", "legal_features"):
            raise ValueError(f"Unsupported actor_mode={actor_mode}")

        if self.local_action_features and self.actor_mode != "legal_features":
            raise ValueError("Local spatial action features require legal_features actor mode")
        if self.composed_actions and self.actor_mode != "legal_features":
            raise ValueError("Composed action representations require legal_features actor mode")
        self.max_legal_actions = int(max_legal_actions)
        self.legal_action_feature_dim = int(legal_action_feature_dim)
        n_actions = envs.single_action_space.n if envs is not None else action_space_n

        C, S, H, A = w["channels"], w["spatial"], w["state"], w["scorer"]
        self.spatial_backbone = SpatialResNetBackbone(in_channels=spatial_channels, hidden_channels=C, out_dim=S,
                                                      blocks=w["blocks"])
        self.scalar_backbone = nn.Sequential(
            layer_init(nn.Linear(scalar_dim, 64)),
            nn.ReLU(inplace=True),
            layer_init(nn.Linear(64, 64)),
            nn.ReLU(inplace=True),
        )

        # Opt-in guess of the opponent's tribe (network_arch "...+tribe_guess", ppo.py --opponent-tribe-aux-coef): a
        # 16-way head on the fused spatial + scalar features and, directly, the raw tribe inputs (the last scalars:
        # own tribe, contact, climate seen; on a warm start the trunk reads those through zero weights at first, so
        # without the direct path the head could not use the climate early on). Trained against the true tribe; its
        # detached softmax is added to the scalar branch's first layer. Head and input start at zero: the head
        # predicts uniform and the guess has no effect, so a warm start computes exactly what its source did.
        self.opponent_tribe_guess = bool(opponent_tribe_guess)
        self.last_tribe_guess_logits = None
        if self.opponent_tribe_guess:
            from pol_env.Tribes.py.environment_contract import observation_layout

            layout = observation_layout(BOARD_WIDTH, BOARD_HEIGHT)
            self.tribe_input_dim = int(layout.tribe_scalar_end - layout.tribe_scalar_start)
            if self.tribe_input_dim <= 0:
                raise ValueError("the opponent-tribe guess head needs POLYVISION_TRIBE_INPUTS=1")
            self.tribe_guess_head = nn.Sequential(
                layer_init(nn.Linear(S + 64 + self.tribe_input_dim, 64)),
                nn.ReLU(),
                nn.Linear(64, 16),
            )
            self.tribe_guess_input = nn.Linear(16, 64, bias=False)
            for layer in (self.tribe_guess_head[2], self.tribe_guess_input):  # zero output, no effect at first
                nn.init.zeros_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

        # Combined state representation
        combined_dim = S + 64  # 192 by default
        self.state_fusion = nn.Sequential(
            layer_init(nn.Linear(combined_dim, H)),
            nn.Tanh(),
        )

        # Critic evaluates combined spatial + scalar state
        self.critic = nn.Sequential(
            layer_init(nn.Linear(combined_dim, A)),
            nn.Tanh(),
            layer_init(nn.Linear(A, A)),
            nn.Tanh(),
            layer_init(nn.Linear(A, 1), std=1.0),
        )

        # Action representations
        if self.composed_actions:
            # No per-ID table: an action is its type (catalog block) plus the grid features at
            # its source/target tiles plus the hand-made legal-action features.
            from py_rl.cleanrl.cleanrl.action_types import action_type_table_for_action_space

            table = action_type_table_for_action_space(n_actions, BOARD_WIDTH, BOARD_HEIGHT)
            self.action_type_names = [name for name, _, _ in table]
            self.register_buffer("action_type_starts", torch.tensor([s for _, s, _ in table], dtype=torch.long))
            self.register_buffer("action_type_has_tile", torch.tensor([t for _, _, t in table], dtype=torch.bool))
            self.action_embedding = None
            self.action_type_embedding = nn.Embedding(len(table), H)
            nn.init.normal_(self.action_type_embedding.weight, mean=0.0, std=0.02)
        else:
            self.action_embedding = nn.Embedding(n_actions, H)
            nn.init.normal_(self.action_embedding.weight, mean=0.0, std=0.02)

        if self.actor_mode == "legal_features":
            self.action_feature_encoder = nn.Sequential(
                layer_init(nn.Linear(self.legal_action_feature_dim, 32)),
                nn.Tanh(),
                layer_init(nn.Linear(32, 32)),
                nn.Tanh(),
            )
            self.action_scorer = nn.Sequential(
                layer_init(nn.Linear(H + H + 32 + (2 * C if self.local_action_features else 0), A)),
                nn.Tanh(),
                layer_init(nn.Linear(A, 1), std=0.01),
            )
        else:
            self.action_feature_encoder = None
            self.action_scorer = None

    def scalar_embedding(self, spatial_emb: torch.Tensor, scalar_raw: torch.Tensor) -> torch.Tensor:
        """The scalar branch's output, with the opponent-tribe guess fed back when the head is on (+tribe_guess).
        Every forward that re-implements encode_state (batched/opponents/snapshot_exact.py, arena_bot.SizedPolicy)
        calls this, so none of them can skip the guess input (CHANGELOG 182 review)."""
        if not self.opponent_tribe_guess:
            return self.scalar_backbone(scalar_raw)
        first, rest = self.scalar_backbone[0], self.scalar_backbone[1:]
        pre = first(scalar_raw)
        tribe_raw = scalar_raw[:, scalar_raw.shape[1] - self.tribe_input_dim:]
        guess_logits = self.tribe_guess_head(torch.cat([spatial_emb, rest(pre.clone()), tribe_raw], dim=-1))
        self.last_tribe_guess_logits = guess_logits  # read by ppo_update's auxiliary loss
        guess = torch.softmax(guess_logits.float(), dim=-1).to(pre.dtype).detach()
        return rest(pre + self.tribe_guess_input(guess))

    def encode_state(self, x: torch.Tensor, return_grid=False):
        """Splits the raw obs (6424-dim under 2020 rules) into spatial grid and scalars, returning fused representation and combined embedding."""
        spatial_raw = x[:, :self.spatial_dim].contiguous().view(-1, self.spatial_channels, BOARD_HEIGHT, BOARD_WIDTH)
        scalar_raw = x[:, self.spatial_dim:].contiguous()

        spatial_emb, grid = self.spatial_backbone(spatial_raw, return_grid=True)
        scalar_emb = self.scalar_embedding(spatial_emb, scalar_raw)
        combined = torch.cat([spatial_emb, scalar_emb], dim=-1)
        h = self.state_fusion(combined)
        return (h, combined, grid) if return_grid else (h, combined)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        _, combined = self.encode_state(x)
        return self.critic(combined)

    def get_action_distribution(
        self,
        x: torch.Tensor,
        action_mask=None,
        legal_global_ids=None,
        legal_action_valid_mask=None,
        legal_action_features=None,
    ) -> Categorical:
        h, _, grid = self.encode_state(x, return_grid=True)
        return self._distribution(h, grid, legal_global_ids, legal_action_valid_mask, legal_action_features)

    @staticmethod
    def gather_local_features(grid, features):
        # Observation planes are flattened as [x, y], not [y, x].
        coords = features[..., 43:47].clamp(0, 1)
        xy = (coords * (BOARD_WIDTH - 1)).round().long()
        flat = grid.flatten(2).transpose(1, 2)
        parts = []
        for offset in (0, 2):
            index = xy[..., offset] * BOARD_HEIGHT + xy[..., offset + 1]
            parts.append(flat.gather(1, index.unsqueeze(-1).expand(-1, -1, flat.shape[-1])))
        # Missing coordinates share (0,0) in the established feature contract;
        # action-type features allow the scorer to distinguish global actions.
        return torch.cat(parts, dim=-1)

    def action_types(self, legal_ids):
        """Map global action IDs to action-type indices (catalog block containing each ID)."""
        ids = legal_ids.long().clamp(min=0).contiguous()
        return torch.bucketize(ids, self.action_type_starts, right=True) - 1

    def _distribution(self, h, grid, legal_global_ids, legal_action_valid_mask, legal_action_features):
        legal_ids = legal_global_ids.long()
        valid = legal_action_valid_mask.bool()
        if not valid.any(dim=-1).all():
            raise ValueError("Each policy decision requires at least one valid legal action")
        if self.composed_actions:
            types = self.action_types(legal_ids)
            legal_emb = self.action_type_embedding(types)
        else:
            legal_emb = self.action_embedding(legal_ids)
        if self.actor_mode == "legal_only":
            logits = torch.einsum("bd,bkd->bk", h, legal_emb)
        else:
            features = legal_action_features.float()
            feat_emb = self.action_feature_encoder(features)
            parts = [h.unsqueeze(1).expand(-1, legal_ids.shape[1], -1), legal_emb, feat_emb]
            if self.composed_actions:
                # Tile-less actions (END_TURN, RESEARCH_TECH) have zero coordinates; do not let
                # them read tile (0,0).
                local = self.gather_local_features(grid, features)
                parts.append(local * self.action_type_has_tile[types].unsqueeze(-1).to(local.dtype))
            elif self.local_action_features:
                parts.append(self.gather_local_features(grid, features))
            logits = self.action_scorer(torch.cat(parts, dim=-1)).squeeze(-1)
        # float() is a no-op in float32; under --update-precision bf16/fp16 the distribution is still float32.
        return Categorical(logits=logits.float().masked_fill(~valid, -1e8))

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action=None,
        action_mask=None,
        legal_global_ids=None,
        legal_action_valid_mask=None,
        legal_action_features=None,
        selected_slot=None,
        return_distribution=False,
    ):
        """return_distribution=True appends the policy distribution (over legal slots) as a sixth value."""
        h, combined, grid = self.encode_state(x, return_grid=True)
        value = self.critic(combined)

        legal_ids = legal_global_ids.long()
        valid = legal_action_valid_mask.bool()

        probs = self._distribution(h, grid, legal_global_ids, legal_action_valid_mask, legal_action_features)

        if selected_slot is None:
            selected_slot = probs.sample()
        else:
            selected_slot = selected_slot.long()
        if selected_slot.ndim != 1:
            selected_slot = selected_slot.view(-1)

        selected_global_id = legal_ids.gather(1, selected_slot.unsqueeze(1)).squeeze(1)
        out = (selected_global_id, selected_slot, probs.log_prob(selected_slot), probs.entropy(), value)
        return out + (probs,) if return_distribution else out
