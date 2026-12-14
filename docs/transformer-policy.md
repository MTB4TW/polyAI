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
| scalars | 20 | one per observation block: legacy+economy, tech, 9 city slots (one shared Linear), diplomacy, and the 8 polybots-extra groups; each its own Linear (city slots share theirs) plus a learned token identity |

The scalar groups come from `observation_layout()` at construction time (`scalar_token_groups`), so the same class
builds 11 scalar tokens under the default 2020 layout. Encoder: `layers` pre-LN blocks (own module around
`F.scaled_dot_product_attention`, GELU MLP), final LayerNorm. No dropout, no BatchNorm: `train()` and `eval()` give
identical outputs, which the ragged trainer's recompute gate needs.

| widths | d_model | heads | layers | ff | d_key | scorer | params (coach-v1) |
|---|---|---|---|---|---|---|---|
| `spatial_transformer_kq` | 128 | 4 | 4 | 512 | 64 | 128 | 1,019,010 |
| `spatial_transformer_kq_wide` | 192 | 6 | 6 | 768 | 96 | 192 | 3,074,530 |
| (ResNet `spatial_resnet_composed`) | | | | | | | 424,866 |

## Move head

For each legal slot with action type `a`, 161 features `f`, source tile `s`, target tile `t` and `has_tile` (0 for
END_TURN, RESEARCH_TECH, diplomacy, DECLARE_WAR and SEND_STARS). `s` and `t` come from `f[43:47]`, as the ResNet's
`gather_local_features`, except for the eight types whose legal features carry coordinates (0, 0, 0, 0) on both
feature paths (`register_env._extract_action_coordinates` falls through, the batched kernel's `COORDS_OF` has no
entry): BUILD_ROAD, DISBAND, BURN_FOREST, DESTROY, MAKE_VETERAN and HEAL_OTHERS take `s = t =` the id's tile
(`id - type_start`), CONVERT and INFILTRATE take `(s, t) = divmod(id - type_start, 121)`; tile `x*11 + y` is the
plane order (`GlobalActionCatalog.tile_id`). `action_tiles()` does this; the per-type choice is a non-persistent
buffer derived from the catalog. The ResNet reads tile (0, 0) for these eight types (unchanged, so its checkpoints
act as before):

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
  under bf16 autocast, slot-permutation equivariance, padding invariance, batch independence, tile-less types
  (has_tile 0) never read tiles, the eight id-tiled types read their own tiles and not tile 0, MOVE keeps its
  feature tiles, the x-major coordinate convention, MPS bf16 autocast (float32 masked logits, drift, finite bf16
  gradients; skipped without MPS), size and isolation from ResNet tools, checkpoint round trip,
  train/eval/deepcopy identity, the obs-normalisation wrapper, scalar-group coverage, init_from, the golden file
  (with `--require-checkpoints` when both checkpoints are present; on a machine without them only the fresh-weight
  digests are checked, and `--check` lists the skipped entries).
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

These two rows are not like-for-like, and the SPS is optimistic for a real coach run (diagnostic):
- The transformer started from fresh weights and the ResNet from s11 1.5M, so they played different games (156 vs
  23 finished by iteration 3). The ResNet's "about 930" is a single 8-epoch iteration. Only the update time at 8
  epochs (45-46.5 s vs 10.4 s, about 4.4x) is a fair comparison.
- The league held allfeat 1M only (`bench_combined`'s coach env, `--save-frequency 1e8`), so every snapshot
  decision used the ResNet's stacked path. In a real run `LEAGUE_MAX_SELF` puts the run's own checkpoints in the
  league; transformer snapshots are not `stacked`-eligible and play at batch 1 (synthetic, CPU, 1 thread, K=96:
  1.39 ms per decision against 0.62 ms for a batch-1 ResNet decision), so self-play SPS will be lower.

## Known limits

- bf16 (`--rollout-autocast bf16`, `--update-precision bf16`) on MPS: logits stay float32 and masked. The largest
  log-prob drift over all valid slots against fp32 was 0.006 (fresh weights), 0.045 (head scaled to logit std 1.2)
  and 0.28 (logit std 4.8), the last above `ROLLOUT_AUTOCAST_MIN_TOL` = 0.15 (calibrated on the ResNet). No trained
  transformer exists yet to measure; a sharp policy may stop a bf16 run at the recompute check (it fails loudly, it
  does not train on wrong old log-probs). Use fp32 rollouts until measured.
- Distillation: since the merge of feat/s11-distill (CHANGELOG 151) `tools/kevinz_distill/train.py` takes any
  `--network-arch` and computes its loss through `get_action_and_value(..., return_distribution=True)`, so it trains
  this arch (docs/policy-distill.md). Integration check (diagnostic, CHANGELOG 152): 283 steps on the 25,356-position
  s11 smoke shards gave held-out KL 1.37 to 0.42 and top-1 0.20 to 0.58; the checkpoint loads in
  `tools/evaluate_polybots.py` and in `ppo_batched.py --scheduler ragged --init-from`.

The RL A/B is separate work (the design spec's section 6). Distillation from s11 is below.

## Distillation from s11 (Mac, 2026-12-14, diagnostic)

All numbers here are diagnostics: one data seed range, one training seed, 200 games per opponent in the parity check.
Tooling: `tools/policy_distill/run_generate.sh` (4 workers) and `tools/kevinz_distill/train.py`
(docs/policy-distill.md). Teacher: coach-v1 s11 1.5M (ours). Learner tribe Oumaji, coach opponent mix
(champion 0.25, champion `:sample` 0.25, rush 0.175, allfeat 1M sampled 0.325). Data, logs and weights are under
`runs/policy_distill/` (not in git).

**Throughput.** Pilot, 4 workers × 15 games (seed base 3,900,000, not used for training): about 150-170 positions/s
per worker, about 98 positions per game, 30.5 legal slots on average. The full round ran slower, about 111
positions/s per worker.

**Data.**

| round | who plays | games | positions | map seeds | wall time |
|---|---|---:|---:|---|---|
| r0 | s11 (argmax in half the games, sampled T=1 otherwise) | 6,000 | 597,552 | 3,000,000 + W·100,000 + g, g < 1,500 | 22.6 min |
| r1 (DAgger) | the r0 student, sampled, beta 0; s11 labels every position | 1,600 | 161,549 | 4,000,000 + W·100,000 + g, g < 400 | 8.4 min |

s11's labels: mean entropy 1.44 nats, top slot 0.57 of the mass on average, so held-out top-1 cannot reach 1.

**Training** (`--network-arch spatial_transformer_kq`, 1,019,010 parameters, fresh weights, batch 256, weight decay
1e-4, value coef 0.25 on s11's privileged-critic value standardised by its PopArt statistics, s11's
`.privileged_critic.pt` copied byte for byte, EMA 0.999, MPS, about 700-770 samples/s).

- r0: 4 epochs = 8,833 steps, lr 5e-4, seed 30001, about 54 min including 2 min of data loading. Held out: 32,277
  positions (5% of games by id hash).
- r1: from r0, data r0 + r1, 1.5 epochs = 4,214 steps, lr 2e-4, seed 30002, about 31 min. Held out: 40,036 positions
  (the 32,277 r0 ones plus 7,759 from student games).

| point | held-out KL (raw / EMA) | top-1 (raw / EMA) | value MSE (std.) | value sign (teacher 0.855) |
|---|---|---|---:|---:|
| r0 step 0 | 1.256 | 0.206 | 0.795 | 0.489 |
| r0 epoch 0.5 | 0.279 / 0.270 | 0.603 / 0.609 | 0.135 | 0.840 |
| r0 epoch 1.0 | 0.259 / 0.251 | 0.617 / 0.622 | 0.110 | 0.839 |
| r0 epoch 1.5 | 0.242 / 0.237 | 0.630 / 0.631 | 0.112 | 0.833 |
| r0 epoch 2.0 | 0.228 / 0.226 | 0.636 / 0.637 | 0.102 | 0.834 |
| r0 epoch 2.5 | 0.222 / 0.219 | 0.640 / 0.642 | 0.096 | 0.837 |
| r0 epoch 3.0 | 0.215 / 0.214 | 0.647 / 0.645 | 0.097 | 0.836 |
| r0 epoch 3.5 | 0.211 / 0.212 | 0.648 / 0.647 | 0.094 | 0.834 |
| r0 epoch 4.0 (written: raw) | 0.211 / 0.211 | 0.647 / 0.646 | 0.093 | 0.837 |
| r1 step 0 (r0 weights, r1 held-out set) | 0.215 | 0.653 | 0.095 | 0.839 |
| r1 epoch 0.5 | 0.217 / 0.213 | 0.652 / 0.655 | 0.097 | 0.840 |
| r1 epoch 1.0 | 0.210 / 0.208 | 0.657 / 0.658 | 0.092 | 0.841 |
| r1 epoch 1.5 (written: raw) | 0.208 / 0.208 | 0.659 / 0.660 | 0.092 | 0.839 |

r1 held-out top-1 by opponent: champion 0.653, champion `:sample` 0.633, rush 0.716, allfeat 1M 0.667; on the
teacher-played positions (the r0 held-out set) 0.654 (r0 ended at 0.647), on the student-played ones 0.682. The r0
curve was flattening (KL 0.215 to 0.211 over the last epoch); the DAgger round moved the shared held-out
positions by less than a point of top-1.

**Parity check** (`tools/evaluate_polybots.py`, argmax, Oumaji, DEV-2 seeds 5001-5100, both seats, 200 games per
opponent; the student paired with `--baseline` against s11 run in the same session on the same seeds):

| opponent | s11 1.5M | student tkq_r1 | paired difference (SE) | only s11 won / only student won |
|---|---:|---:|---|---|
| champion_polybots | 26.0% | 30.0% | +4.0 points (4.0) | 28 / 36 |
| rush | 97.0% | 98.0% | +1.0 points | 2 / 4 |

- The s11 run reproduces the 2026-12-04 reference folder exactly: all 400 rows have the same outcome and decision
  count as `polybots_diag_coach_devin_coach_v1_modal_s11_1500000_dev_dev2_20261204` on these seeds.
- The design spec's go rule (student vs champion at least s11 minus 8 points, rush at least 90%) is met. The +4.0 is
  within 1 SE: the student plays at s11's level on this check, not better.
- Folders: `outputs/evaluations/polybots_diag_tkq_parity_s11_1500k_dev2_20261214` and
  `outputs/evaluations/polybots_diag_tkq_parity_tkq_r1_dev2_20261214` (`paired.json`).

## RL A/B on the Mac: ResNet vs transformer (2026-12-14, diagnostic)

All numbers here are diagnostics: one training seed per arm, one evaluation seed set, policy lag 1, no replicates.

**Setup.** `tools/batched/ab_arm.py` runs `ppo_batched.py` with the batched coach-v1 recipe of
`tools/batched/bench_combined.py` (`recipe()`: s11's arguments; `coach_env(True)`: the coach opponent mix of
`cluster/combat_coach_v1.env` without the anchor, champion scripted p 0.5, rush 0.35 of the rest, league = the
allfeat 1M snapshot only, seat swap 0.5, 20 turns), ragged all-on, 512 slots, 4 shards, 4096 rows per rollout,
`--async-update`, `--mps`, lr 2.5e-4 annealed to 0, 8 epochs capped by target_kl 0.02, ent 0.01. Seed 30801 and
750k env steps for both arms, checkpoints every 250k. The two arms differ only in `--init-from` / `--network-arch`:

- ResNet arm: s11 1.5M, `spatial_resnet_composed` (424,866 parameters).
- Transformer arm: the distilled student `tkq_r1`, `spatial_transformer_kq` (1,019,010 parameters).

Both arms load s11's privileged critic (the student's critic file is a byte copy of s11's) and start from a fresh
Adam state.

**Budget choice.** I measured each arm first over 8 iterations (about 36k steps). The ResNet reached 833 cumulative
SPS and the transformer 245. The transformer's 8-epoch updates took about 50 s per 4.5k rows (about 90 SPS when every
update runs 8 epochs). At that worst case, 750k steps take about 0.5 h (ResNet) plus 2.3 h (transformer), plus about
5 min per 1,200-game evaluation. That fits the 8-hour window, so I used the default 750k for both arms.

**Training** (TensorBoard scalars; "first/last 10%" are means over that share of the run's steps):

| | ResNet arm | transformer arm |
|---|---:|---:|
| wall time | 26 min | 90 min |
| cumulative SPS at the end | 482 | 140 |
| iterations / mean epochs per update | 165 / 4.70 | 166 / 3.87 |
| approx_kl max / last 10% / final | 0.065 / 0.0047 / 0.0002 | 0.085 / 0.0086 / 0.0010 |
| entropy first 10% / last 10% / final | 1.169 / 1.263 / 1.387 | 1.352 / 1.238 / 1.235 |
| explained variance last 10% | 0.919 | 0.915 |
| training win rate (last 100 games) first 10% / last 10% / final | 0.561 / 0.361 / 0.40 | 0.546 / 0.389 / 0.37 |
| old-logprob recompute max (log lines) | 1.9e-06 | 1.9e-06 |
| kernel fallbacks | 0 | 0 |

The transformer arm did not diverge: no NaN, the KL stayed under 0.09, and the entropy never collapsed (lowest
around 1.2). The training win rate mixes every opponent, and the early numbers lean towards short games (wins
against rush finish first), so a falling curve does not by itself mean the policy got worse. A first ResNet run with
the same settings saved no checkpoints: the launcher lacked `--save-model`, which is now fixed. That run reached 501
SPS, final entropy 1.273 and a last-10% training win rate of 0.349. It is kept under `runs/tab/nosave_tab_resnet_run`
and was not evaluated.

**Evaluation** (`tools/evaluate_polybots.py`, argmax, Oumaji, DEV 1-100 + DEV-2 5001-5100, both seats, 400 games per
opponent; the 2026-12-04 coach-table protocol, run as two workers merged with `tools/merge_polybots_evals.py`):

| checkpoint | vs champion | vs champion:sample | vs rush | folder (`outputs/evaluations/`) |
|---|---:|---:|---:|---|
| s11 1.5M (2026-12-04 reference) | 26.75% | 38.75% | 96.5% | `polybots_diag_coach_devin_coach_v1_modal_s11_1500000_dev_dev2_20261204` |
| student tkq_r1 (before RL) | 29.75% | 41.0% | 98.5% | `polybots_diag_tab_tkq_r1_student_dev_dev2_20261214` |
| ResNet arm 251k | 29.75% | 39.75% | 95.75% | `polybots_diag_tab_resnet_rl_251434_dev_dev2_20261214` |
| ResNet arm 503k | 30.0% | 38.25% | 96.5% | `polybots_diag_tab_resnet_rl_502758_dev_dev2_20261214` |
| ResNet arm 754k (final) | 22.5% | 36.5% | 94.0% | `polybots_diag_tab_resnet_rl_753604_dev_dev2_20261214` |
| transformer arm 251k | 28.5% | 33.25% | 96.0% | `polybots_diag_tab_tkq_rl_250532_dev_dev2_20261214` |
| transformer arm 500k | 9.75% | 12.0% | 96.25% | `polybots_diag_tab_tkq_rl_500262_dev_dev2_20261214` |
| transformer arm 754k (final) | 15.0% | 19.25% | 97.75% | `polybots_diag_tab_tkq_rl_753596_dev_dev2_20261214` |

Paired differences in points (SE; games only the baseline won / only the candidate won):

| candidate vs baseline | champion | champion:sample | rush |
|---|---|---|---|
| student vs s11 1.5M | +3.00 (2.89; 61 / 73) | +2.25 (3.13; 74 / 83) | +2.00 (0.93; 3 / 11) |
| **transformer final vs ResNet final** | **-7.50 (2.50; 66 / 36)** | **-17.25 (2.89; 107 / 38)** | +3.75 (1.38; 8 / 23) |
| ResNet final vs s11 1.5M | -4.25 (2.77; 70 / 53) | -2.25 (3.13; 83 / 74) | -2.50 (1.41; 21 / 11) |
| transformer final vs student | -14.75 (2.72; 93 / 34) | -21.75 (2.92; 121 / 34) | -0.75 (0.90; 8 / 5) |
| transformer 251k vs ResNet 251k | -1.25 (2.95) | -6.50 (3.17) | +0.25 (1.30) |
| transformer 500k vs ResNet 503k | -20.25 (2.58) | -26.25 (2.74) | -0.25 (1.25) |

The first three rows are stored in the candidates' `paired.json`. The last three are not stored in any `paired.json`:
they were computed with `evaluate_polybots.paired()` from the committed `episodes.jsonl` files of the two folders
(re-checked 2026-12-14). For reference, transformer final vs s11 1.5M is -11.75 (2.64) against the champion, -19.50
(2.93) against champion:sample and +1.25 (1.20) against rush, computed the same way.

**What happened to the transformer against the champion.** By 500k it had changed how it plays the champion. It
held 0.78 cities at turn 10 (the student 2.2, s11 2.3), and its games lasted about 116 decisions (s11 247) and mostly
ended in losses. At the final checkpoint: 1.1 cities at turn 10, 133 decisions, 3.7 units lost per game (s11 13.9),
loss rate 84.5%. Against rush it plays as before (3.3 cities, about 96 decisions, 97.75% wins). This is not an argmax
artefact. A sampled-policy check against the champion (`--policy sampled --seed 42`, the same 400 games;
`polybots_diag_tab_{resnet_rl_753604,tkq_rl_753596}_sampled_vs_champion_dev_dev2_20261214`) gave the transformer
7.75% with 0.87 cities at turn 10, and the ResNet final 13.0% with 1.79 cities (paired -5.25, SE 2.00).

The overall training win rate does not show this collapse (last 10%: 0.389 transformer vs 0.361 ResNet). The
training logs have no per-opponent win rate, so I could not check whether the training champion games went the same
way. The cause is not established.

**Reading** (diagnostic):
- The distilled student is at s11's level on the full 400-game protocol (+3.0 points against the champion, within
  noise).
- Under this RL recipe the transformer got worse against the champion after 250k steps, while the ResNet stayed
  within noise of s11 up to 503k. The ResNet's 754k checkpoint is 4.25 points below s11 (1.5 SE).
- On this evidence, the A/B does not support replacing the ResNet with the transformer for RL fine-tuning on the Mac
  with this recipe. The student itself is a usable policy.
- The transformer trains about 3.4x slower on this Mac (140 vs 482 SPS).

### Lower-LR rerun of the transformer arm (2026-12-14, diagnostic)

Same as the transformer arm above (start tkq_r1, seed 30801, 750k steps, same recipe and evaluation) except
`--learning-rate 1e-4` instead of 2.5e-4 (`tools/batched/ab_arm.py --learning-rate`), and with the per-opponent
training win rates of CHANGELOG 154. Run dir `runs/PolybotsCombat-v0__tab_tkq_lr1e4__30801__1797264837` (local).
Wall time 3 h 26 min (61 SPS at the end): the Mac was short of memory (trainer about 30 GB footprint on 24 GB of RAM,
13-14 GB of swap), so this run's speed is not comparable with the 140 SPS above. approx_kl max 0.040 (2.5e-4 arm:
0.085).

| checkpoint | vs champion | vs champion:sample | vs rush | cities at turn 10 (vs champion) | folder (`outputs/evaluations/`) |
|---|---:|---:|---:|---:|---|
| student tkq_r1 (start) | 29.75% | 41.0% | 98.5% | 2.20 | `polybots_diag_tab_tkq_r1_student_dev_dev2_20261214` |
| lr 1e-4, 250k | 21.5% | 24.0% | 97.75% | 1.70 | `polybots_diag_tab_tkq_lr1e4_rl_250090_dev_dev2_20261214` |
| lr 1e-4, 500k | 11.25% | 18.5% | 97.75% | 1.03 | `polybots_diag_tab_tkq_lr1e4_rl_500093_dev_dev2_20261214` |
| lr 1e-4, 750k | 11.5% | 17.0% | 97.5% | 0.98 | `polybots_diag_tab_tkq_lr1e4_rl_750218_dev_dev2_20261214` |

Paired differences in points (SE), computed with `evaluate_polybots.paired()` from the committed `episodes.jsonl`
files (the 250k/500k folders' `paired.json` hold the comparison with the student, the 750k folder's with the ResNet
arm's final checkpoint):

| candidate vs baseline | champion | champion:sample | rush |
|---|---|---|---|
| lr 1e-4 250k vs lr 2.5e-4 251k | -7.00 (2.85) | -9.25 (2.83) | +1.75 (1.09) |
| lr 1e-4 500k vs lr 2.5e-4 500k | +1.50 (1.90) | +6.50 (2.38) | +1.50 (1.06) |
| lr 1e-4 750k vs lr 2.5e-4 754k | -3.50 (2.34) | -2.25 (2.63) | -0.25 (0.97) |
| lr 1e-4 750k vs ResNet arm 754k | **-11.00 (2.54)** | **-19.50 (2.93)** | +3.50 (1.31) |
| lr 1e-4 250k vs student | -8.25 (2.79) | -17.00 (2.90) | -0.75 (0.83) |
| lr 1e-4 500k vs student | -18.50 (2.68) | -22.50 (3.00) | -0.75 (0.83) |
| lr 1e-4 750k vs student | -18.25 (2.72) | -24.00 (2.99) | -1.00 (0.87) |

Training win rates per opponent family (last 200 games, sampled policy):

| step | snapshot (allfeat 1M) | champion | built-in (rush) |
|---|---:|---:|---:|
| 45k | 0.559 | 0.379 | 0.968 |
| 182k | 0.565 | 0.105 | 0.920 |
| 364k | 0.665 | 0.085 | 0.965 |
| 546k | 0.690 | 0.080 | 0.955 |
| 750k | 0.660 | 0.075 | 0.975 |

**Reading** (diagnostic, one seed):
- The lower learning rate did not prevent the collapse: it reached the same place (about one city at turn 10 against
  the champion, 11.5% wins) and was already lower at 250k. The step size is not the cause.
- The new logging shows the drop happens in the training games too: champion win rate down from about 0.38 to under
  0.11 by 182k, while the snapshot win rate rose from 0.56 to about 0.69. The policy moves towards a play that beats
  the allfeat snapshot and rush but loses to the champion. The ResNet under the same recipe does not do this.
- (Correction to an earlier summary: the 2.5e-4 arm's approx_kl peaked at 0.085, and its first updates were
  0.02-0.03, not 0.08-0.13.)
