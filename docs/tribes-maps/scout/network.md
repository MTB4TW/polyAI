# Network and trainer report (tribes12 worktree, branch exp/kevin-econ-12tribes)

All paths are relative to `/Users/kevinlai/repos/polyAI/.worktrees/tribes12/` and `cc/` means `py_rl/cleanrl/cleanrl/`. Nothing was edited. No rule data was opened. I loaded econ11 on CPU and printed only key names and shapes.

## (1) Forward pass of spatial_resnet_composed

**VERIFIED (read the code, plus the econ11 shapes I loaded):**
- **Factory.** `spatial_resnet_composed` builds `SpatialResNetAgent(envs, composed_actions=True)` (`cc/agent_factory.py:28-30`).
  - `--norm-obs` wraps it in `ObsNormalizedAgent`, which adds `policy.` and `obs_normalizer.*` keys (`cc/agent_factory.py:10-18`, `cc/obs_normalization.py:85-103`).
  - Default widths are C=64, 3 blocks, S=128, H=64, A=64 (`cc/spatial_agent.py:34`).
- **econ11 sizes.** Observation 22423 = 182 channels × 11 × 11 (22022) + 401 scalars. The stem weight is (64,182,3,3) and `scalar_backbone.0` is (64,401).
- **Forward pass, B = rows, K = legal slots:**
  1. `x[:, :spatial_dim].view(-1, C_in, BOARD_HEIGHT, BOARD_WIDTH)` gives [B,182,11,11] (`cc/spatial_agent.py:207`). The planes are flattened [x,y], so dim 2 is x (`:233`).
  2. Stem: conv3x3(182→64)+ReLU (`:69-72`). Then res1..res3, each conv3x3, ReLU, conv3x3, +skip, ReLU (`:46-60,85-86`). This gives `grid` [B,64,11,11] (`:87`).
  3. AdaptiveAvgPool(1) → Linear(64→128)+ReLU gives `spatial_emb` [B,128] (`:76-80,88`).
  4. Scalars: Linear(401→64)+ReLU → Linear(64→64)+ReLU gives [B,64] (`:149-154`). `combined` = [B,192] (`:212`).
  5. `h = tanh(Linear(192→64))` (`:158-161`). Critic: 192→64→64→1 with tanh, reading `combined` rather than `h` (`:164-170,290`).
  6. Action type = `bucketize(gid, action_type_starts, right=True) - 1` (`:245-248`). Then `action_type_embedding(types)` gives [B,K,64] (`:183,256-257`).
  7. Legal features [B,K,161] → `action_feature_encoder` Linear(161→32)/tanh/Linear(32→32)/tanh gives [B,K,32] (`:190-195,263-264`).
  8. Local features: `gather_local_features(grid, features)` reads columns 43:47, clamps to [0,1], computes `xy = round(coords*(BOARD_WIDTH-1))` and `index = x*BOARD_HEIGHT + y`, then gathers the source and target grid vectors: [B,K,128] (`:232-243`). These are multiplied by `action_type_has_tile[types]` so tile-less types read nothing (`:269-270`).
  9. Scorer input is concat[h, type_emb, feat_emb, local] = 64+64+32+128 = **288**. Then Linear(288→64)/tanh/Linear(64→1, std 0.01) (`:196-200,265,273`). Logits are masked with -1e8 (`:275`).
- **Every place 11×11 is built in:**
  - Constants `BOARD_WIDTH = BOARD_HEIGHT = 11` (`cc/spatial_agent.py:18-19`). `observation_sizes()` calls `observation_layout(11,11)` (`:24-29`).
  - The observation-dim check (`:129-131`), `spatial_dim` (`:133`) and the reshape (`:207`).
  - The action-type table: `action_type_table_for_action_space(n_actions, 11, 11)` (`:178`). It looks for the catalog whose size equals `action_space_n` for that width and height and raises otherwise (`cc/action_types.py:106-127`).
    - Block starts grow with n_tiles: MOVE and CAPTURE are n*n blocks, most families are n (`cc/action_types.py:58-93`).
    - So `action_type_starts` (101 entries in econ11) holds offsets for one board size only. The number of rows (101) depends on variants, not tiles.
  - Coordinates in 43:47:
    - Network side: ×10 = BOARD_WIDTH-1 (`:235`), flat index ×11 (`:239`).
    - Legacy wrapper: divides by `dims-1` (`pol_env/Tribes/py/register_env.py:2667-2677`).
    - Fast kernel the ragged trainer uses: hard-codes `/ 10.0` (`pol_env/Tribes/py/batched/kernels/legal_features.py:28,472-475`). On a board larger than 11 the coordinates go above 1 and are clamped, so the gather is wrong.
  - The batched pipeline is fixed to 11×11:
    - `spec.py:26-30`: OBS_DIM=22423, LEGAL_FEAT_DIM=161, MAX_LEGAL=512, BOARD=11, NT=121.
    - The kernels check `tiles.shape[-1] != NT` (`kernels/legal_features.py:62,338`).
    - `polybots_env.py:28` says the network and the Tribes catalog must have the same size. The env does accept sizes 8 and 11..30 (`polybots_env.py:1508-1509`).
  - Norm-obs: per-index `mean`/`var` of length obs_dim (`cc/obs_normalization.py:51-52`). This depends on the size, but **econ11 did not use it**: its sidecar has `norm_obs=False` and the state dict has no `obs_normalizer.*` keys.
  - Privileged critic:
    - imports BOARD_W/H (`cc/privileged_critic.py:21-23`), sets `spatial_dim = C*11*11` and raises if obs_dim differs (`:220-223`);
    - reshapes at `:274` and `:330`;
    - input growth uses `observation_layout(11,11)` (`:133`);
    - trainer import at `cc/ppo_ragged.py:846`.
  - `init_from`: `OBS_DIM=6424`, `SCALAR_OFFSET=6292` are legacy 2020 constants (`cc/init_from.py:45-46`). Width and height default to 11 (`:78-79,339-340`). `check_equal` on `map_width`/`map_height` (`:316`) refuses any warm start across board sizes.

**INFERRED:** Everything after the stem works at any H×W (convolutions, global pool, gather), except the constants above. A multi-size model needs:
- coordinates in tile units or a per-board divisor;
- flat index = x*H + y with the real H;
- `action_type_starts` per board size, or ids independent of the board.

## (2) Legal actions in ppo_ragged

**VERIFIED:**
- **Storage.** The rollout store keeps legal actions in CSR form: `legal_offsets`, `legal_gid`, `legal_feats` (`cc/ppo_ragged.py:359-383`).
  - `csr_legal_host` raises if any row has more than `cap = args.max_legal_actions` actions (`:381-382`).
  - Padding rows get one END_TURN entry, gid 0 (`:371-378`).
- **Update-time densification.** `CSRLegalOnDevice.padded(rows, k)` densifies minibatch rows to width k on the device: ids int64, a valid mask, features zeroed past each row's count (`:388-443`).
  - Width k is trimmed to a multiple of `--trim-legal-padding-multiple` (default 32), capped at max_legal: `round_legal_width` (`pol_env/Tribes/py/batched/scheduler.py:91-93`, used at `:370-373`).
  - Trainer: `legal_trim` at `cc/ppo_ragged.py:758`.
- **The 512 cap is in several places:**
  - `spec.MAX_LEGAL=512` (`batched/spec.py:28`);
  - scheduler defaults `max_legal=512` (`scheduler.py:373,800,1051,1215`);
  - `POLYVISION_MAX_LEGAL_ACTIONS` is set from the args (`cc/ppo_ragged.py:131`);
  - `polybots_env.legal_slot_tensors` raises above the cap unless `POLYVISION_EVAL_LEGAL_OVERFLOW=1`, which evaluation alone sets (`polybots_env.py:1120-1135`; CHANGELOG 181);
  - the catalog kernel refuses more than max_legal (`kernels/catalog.py:13,26`);
  - econ11's sidecar has `max_legal_actions=512`. The Args default is 256 (`cc/ppo.py:249`).
  - CHANGELOG 181 records real positions with 514 and 516 legal actions on 11×11. Larger maps and more seats will exceed 512 more often (inferred).
- **How the scorer gets each action's type, source and target:**
  - Type comes only from the global id, by bucketize over the catalog block starts (`cc/spatial_agent.py:245-248`).
  - Source and target come only from feature columns 43-46 (`:234`).
  - The engine's raw row is not used. Global ids index a 108,821-entry catalog for 11×11.

## (3) Optimiser, LR, KL, clip, anchor, --init-from

**VERIFIED:**
- **Optimiser.** One Adam param group holds all agent params plus the privileged-critic params, lr=`--learning-rate`, eps=1e-5 (`cc/ppo_ragged.py:873-874`). There are no per-module LRs.
- **LR schedule.** `--anneal-lr` (default True, `cc/ppo.py:166`): `lr_now = (1 - global_step/total_timesteps) * lr0`. It is linear to **0** at total_timesteps, computed by step (`cc/ppo_ragged.py:1530-1534`) and applied to `param_groups[0]` inline or in the async learner (`:1305`). There is no floor or warmup flag.
- **PPO settings and econ11's values:**
  - `clip_coef` default 0.2 (`cc/ppo.py:206`), used at `cc/ppo_update.py:749,757,776`.
  - `target_kl` default None (`cc/ppo.py:216`). The early stop checks `approx_kl > target_kl` after each **epoch**, not each minibatch (`cc/ppo_update.py:677,817-818`).
  - econ11: lr 2.5e-4 annealed, target_kl 0.02, clip 0.2, 8 epochs × 8 minibatches, ent 0.01, vf 0.5, grad-norm 0.5, privileged critic on with value norm, async update, adv filter q0.75/min0.01, 4096 rows/rollout, 512 slots, 4 shards.
  - econ11 was a resume (`resumed_from` 4975278) with `init_from=None` in its args.
- **Teacher and anchor KL.**
  - `--teacher checkpoint:PATH` adds coef·KL(anchor‖π) over the legal slots (`cc/ppo_ragged.py:62-69,908-960`; `cc/ppo_update.py:493,721-723`).
  - The coefficient decays linearly to 0 at `decay_frac` × total steps (`cc/ppo_ragged.py:339-347,1526-1528`).
  - The anchor must match `INTERFACE_KEYS`: catalog fingerprint, feature version and dim, obs dim, action_space_n, actor_mode, env version (`cc/anchor_kl.py:47-48,62-68`). An 11×11 econ11 anchor therefore cannot anchor a run on a different board size or catalog.
  - econ11 itself used an anchor (`model_checkpoint_1000895`, coef 1.0, decay_frac 1.0) with exploration boosts on ROADS and BUILD_ROAD.
  - Any other `--teacher` form is refused by the ragged trainer (`:133-139`).
- **How `--init-from` loads** (`cc/init_from.py:301-458`):
  - It matches keys by name after stripping `policy.`. Same shape is copied (`:394-396`).
  - It remaps observation-input layers when the layout grows, with zero weight on new inputs (`:233-258,397-398`).
  - It extends `action_feature_encoder.0` with zero columns (`:399-403`) and matches `action_type_embedding` rows by type name (`:404-410`).
  - Any target key missing from the source, or any shape mismatch, goes to `kept_fresh` (`:377-380,416-417`), followed by `agent.load_state_dict(target_state)` (`:432`). So new parameters are tolerated.
  - "Fresh" means the module's own init: `layer_init`, orthogonal √2 (`cc/spatial_agent.py:38-43`). It is not zero. A zero-init U-Net branch has to zero itself in its constructor.
- **What blocks or breaks a warm start:**
  - `ALLOWED_ARCH_CHANGES = {("spatial_resnet_local","spatial_resnet_composed")}` (`:61`). A new `network_arch` name fails `check_equal` (`:314-315`) unless it is added there.
  - `map_width`/`map_height` must be equal (`:316`).
  - Both sides must agree on norm-obs (`:363-366`).
  - `reset="auto"` resets the critic when the reward version changes (`:211`, docstring `:16-20`).
  - **Hazard:** the buffers `action_type_starts` and `action_type_has_tile` are in the state dict with shape (101,). The copy rule (`:394`) would overwrite a target's freshly computed starts with the 11×11 offsets if the size check were relaxed.
- **Privileged critic.** It loads from `<ckpt>.privileged_critic.pt` (`cc/ppo_ragged.py:851-871`, `cc/privileged_critic.py:145-210`), with its own input growth (`:116-143`).

## (4) What econ11 contains and what would transfer to a U-Net

**VERIFIED. Checkpoint `.../lev_econ11_5002k/model_checkpoint_5002649.cleanrl_model`, 425,068 values:**
- buffers: `action_type_starts` (101), `action_type_has_tile` (101);
- `spatial_backbone.stem.0.{weight (64,182,3,3), bias}`;
- `spatial_backbone.res{1,2,3}.conv{1,2}.{weight (64,64,3,3), bias}`;
- `spatial_backbone.head.0` (128,64);
- `scalar_backbone.0` (64,401) and `scalar_backbone.2` (64,64);
- `state_fusion.0` (64,192);
- `critic.0` (64,192), `critic.2` (64,64), `critic.4` (1,64);
- `action_type_embedding.weight` (101,64);
- `action_feature_encoder.0` (32,161) and `action_feature_encoder.2` (32,32);
- `action_scorer.0` (64,288) and `action_scorer.2` (1,64).

**Sidecar:**
- arch `spatial_resnet_composed`, map 11×11, action_space_n 108821, max_legal 512, legal features 161 (`v1_4_parity_spatial_and_cost+attack_outcome_v1+polybots_extra_features_v1`), obs 22423;
- env version `combat_v5_scaled_scalars_horizon_20+unit_status_v1+polybots_extra_v1+extra_actions_...+polybots_r124_v1+...+rules_polytopia_2_15_r2`;
- privileged critic `privileged_critic_v2+actor_pbx_v1`.

**Privileged critic file:** `return_mean`, `return_sq_mean`, `return_stats_initialised`. Its spatial and scalar backbones have the same shapes as the actor's, plus `value_head.{0,2,4}` of (64,192), (64,64), (1,64).

**Transfer to a U-Net that keeps 64 channels at full resolution:**

| Part | Status | Why |
|---|---|---|
| stem, res1-3 | VERIFIED: copy unchanged | 3×3 convolutions do not depend on board size. They copy by name if the U-Net keeps the keys `spatial_backbone.stem.0` and `spatial_backbone.res{i}`. |
| `head.0` | VERIFIED: copy unchanged | It follows a global pool. |
| scalar backbone, `state_fusion`, critic | VERIFIED: copy unchanged | Same shapes. INFERRED: some of the 401 scalars may encode tribe or seat count in an 11×11 or 2-player way. Not checked. |
| `action_feature_encoder` | copies | Only if the feature width stays 161, or grows by zero-padded columns with a version string that starts with the old one (`cc/init_from.py:320-325`). |
| `action_type_embedding` | VERIFIED: copies | Matched by name. 101 rows regardless of board size. |
| `action_scorer.0` (64,288) | copies | Only if the gathered per-tile vectors stay 2×64 (a 64-channel decoder output). INFERRED: zero-initialised decoder and skip residuals added to the encoder grid keep the starting function identical. |
| `action_type_starts` / `action_type_has_tile` | must NOT be copied | Must be recomputed per board size. |
| stem input channels | INFERRED | If tribe or climate planes are added (origin/main's tribe inputs are not on this line), the stem grows through `_remap_input_layer` with zero weights for new channels (`cc/init_from.py:233-241`). That needs an `observation_layout_for` that contains the source layout. |

**INFERRED: what has to change before econ11 can warm-start a U-Net on any board size:**
- add the arch pair to `ALLOWED_ARCH_CHANGES`;
- relax the `map_width`/`map_height` check;
- skip the `action_type_*` buffers on copy;
- make the batched kernels and the 43:47 scaling work at any size;
- change the `/ 10.0` in `kernels/legal_features.py:472-475` and the constants `BOARD`/`NT`/`OBS_DIM` in `batched/spec.py:26-30`;
- size the privileged critic per board size;
- replace the anchor KL to econ11: its interface keys tie it to the 11×11 catalog of 108,821 ids.