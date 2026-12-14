# Transformer policy: `spatial_transformer_kq`

An opt-in replacement for the coach-v1 ResNet (`spatial_resnet_composed`), inspired by the Stratego agent
Ataraxos: an encoder-only transformer over board tokens and a key-query move head. CHANGELOG 150. Code:
`py_rl/cleanrl/cleanrl/transformer_agent.py`, selected by `--network-arch spatial_transformer_kq` (about 1.02M
parameters) or `spatial_transformer_kq_wide` (about 3.08M, meant for a GPU). Nothing else changes: the observation,
legal rows, legal features and action ids are the ones the ResNet sees, so there is no environment contract bump.
The new arch name in the sidecar is what makes older code refuse these checkpoints
(`ValueError: Unknown network architecture`).

## Network

Tokens, fixed length 142 under the coach-v1 interface, no padding mask:

| tokens | count | input |
|---|---|---|
| CLS | 1 | learned; the global state (actor critic and tile-less actions read it) |
| tiles | 121 | the 182 grid-plane values of tile (x, y), token `x*11 + y` (planes are flattened [x, y]), one Linear plus a learned absolute position |
| scalars | 20 | one per observation block: legacy+economy, tech, 9 city slots (one shared Linear plus a slot embedding), diplomacy, and the 8 polybots-extra groups; each its own Linear plus a token identity |

The scalar groups come from `observation_layout()` at construction time (`scalar_token_groups`), so the same class
builds 11 scalar tokens under the default 2020 layout. Encoder: `layers` pre-LN blocks (own module around
`F.scaled_dot_product_attention`, GELU MLP), final LayerNorm. No dropout, no BatchNorm: `train()` and `eval()` give
identical outputs, which the ragged trainer's recompute gate needs.

| widths | d_model | heads | layers | ff | d_key | scorer | params (coach-v1) |
|---|---|---|---|---|---|---|---|
| `spatial_transformer_kq` | 128 | 4 | 4 | 512 | 64 | 128 | 1,020,162 |
| `spatial_transformer_kq_wide` | 192 | 6 | 6 | 768 | 96 | 192 | 3,076,258 |
| (ResNet `spatial_resnet_composed`) | | | | | | | 424,866 |

## Move head

For each legal slot with action type `a`, 161 features `f`, source tile `s`, target tile `t` (from `f[43:47]`, as
the ResNet's `gather_local_features`) and `has_tile` (0 for END_TURN, RESEARCH_TECH and diplomacy):

```
logit = has_tile * <q(tile_s) + type_query[a], k(tile_t)> / sqrt(d_key)                  # Ataraxos pair term
      + head_out(tanh(cls_proj(cls) + type_emb[a] + feat_proj(enc(f))
                      + has_tile * (src_proj(tile_s) + tgt_proj(tile_t))))                # the ResNet scorer's inputs
```

Masking is the ResNet's: float32 logits, `-1e8` on invalid slots, `ValueError` when a row has no valid slot.
`type_query` (zero-initialised) lets MOVE, ATTACK and CAPTURE on the same tile pair score differently. A BUILD with
no target reads tile (0, 0) as the target, as in the ResNet (the feature contract cannot tell it apart).

## Compatibility

- Same methods and signatures as `SpatialResNetAgent` (`get_value`, `get_action_distribution`,
  `get_action_and_value(..., selected_slot, return_distribution)`), so `ppo.py`, `ppo_batched.py` (lockstep and
  ragged, `--async-update`), `ppo_update`, the evaluator, the league and `ObsNormalizedAgent` use it unchanged.
  `ppo.py`'s structural check reads the class attribute `kq_action_head` in place of `action_scorer`.
- Not a `SpatialResNetAgent` subclass, and no `action_scorer`, `composed_actions`, `spatial_backbone` or
  `encode_state`: `polybots_trim_policy` leaves its distribution alone, the batched snapshot pool's `stacked` mode
  counts it ineligible and plays batch 1, and `arena_bot`'s larger boards refuse it (it is 11x11 only).
- The critic head is named `critic` (the `.critic.` filters work). Under `--privileged-critic` (the coach recipe) PPO
  never trains it; the privileged critic is built from the observation size alone and is unchanged.
- `--init-from`: transformer to transformer copies every key. A ResNet source is refused (`ALLOWED_ARCH_CHANGES` is
  unchanged), and so is a transformer warm start across an observation change or an action catalog change (the
  ResNet remaps do not apply to per-token input layers, and `type_query` has no name-matched growth).
- Existing archs and checkpoints are bitwise unchanged: `tools/arch_golden.py` recorded on the base commit
  (`tools/tests/data/arch_golden.json`) the seeded fresh weights of every existing arch under both environments and
  the logits, values and log-probs of allfeat 1M and s11 1.5M on synthetic inputs; the unit tests re-check it.

## Tests

- `tools/tests/test_transformer_agent.py` (CPU, no JVM; coach and default environments): shapes, sampling, masking
  under bf16 autocast, slot-permutation equivariance, padding invariance, batch independence, tile-less actions
  never read tiles, the x-major coordinate convention, size and isolation from ResNet tools, checkpoint round trip,
  train/eval/deepcopy identity, the obs-normalisation wrapper, scalar-group coverage, init_from, the golden file.
- `tools/tests/test_transformer_integration.py` (opt-in `POLYVISION_RUN_BATCHED_EQUIV=1`, part of
  `tools/batched/run_suite.sh combat`): ragged training from scratch, with `--async-update` and with `--init-from`
  (zero recompute difference on the CPU), reload from the sidecar, a 4-game evaluator smoke (argmax and sampled),
  league snapshot `act` / `act_batch` and the stacked-pool fallback.

## Cost on this Mac (diagnostic)

`tools/bench_transformer_arch.py --batch 170 --legal 128` (synthetic inputs, fp32, 4 threads, load average about 2):

| arch | device | forward ms | train step ms (fwd+bwd+Adam) |
|---|---|---|---|
| ResNet | CPU | 30.0 | 139.9 |
| transformer | CPU | 102.1 | 296.8 |
| ResNet | MPS | 11.0 | 20.6 |
| transformer | MPS | 48.4 | 136.5 |

Three-iteration ragged runs, the A/B configuration (`ppo_batched.py` all-on, `--shards 4 --mps`, 512 slots, 4096
rows per rollout, `--async-update`, the coach recipe with `target_kl 0.02`, one run each; the transformer from fresh
weights, the ResNet from s11 1.5M). `sps_now` and the update seconds of the `[RAGGED]` lines (under
`--async-update` the update on line k is the one that overlapped rollout k):

| arch | it 1 sps_now | it 2 sps_now (epochs) | it 3 sps_now (epochs) | update s at 8 epochs | rollout s (it 3) |
|---|---|---|---|---|---|
| ResNet | 1982 | 1084 (2) | 932 (8) | 10.4 | 4.8 |
| transformer | 883 | 136 (8) | 101 (8) | 45.0-46.5 | 14.6 |

The transformer run is learner-bound (the rollout waits 29-46 s per iteration for the update), about 100-140 SPS
against the ResNet's roughly 900 at 8 epochs: about 4.5x the update time, and the MPS contention also slows the
rollout. Three iterations are too few for a steady-state number (the ResNet stopped early under `target_kl` in its
first two updates); treat these as an order of magnitude. Recompute differences were at most 2.4e-07 on MPS.

Distillation from s11 and the RL A/B are separate work (the design spec's sections 5 and 6).
