# M5h: opponent cost (champion and league snapshots)

Status: implemented, opt-in, default off. `--champion-batch exact` and `--snapshot-batch batch1` (the defaults,
and what parity and evaluation use) run exactly the code they ran before. The two batched modes this milestone
speeds up are **bitwise equal** to the exact modes on every gate: `--champion-batch pairsafe` and the new
`--snapshot-batch stacked`. No contract change, no change to what a checkpoint sees, no edit to an oracle file,
`slot_machine.py`, `wiring.py`, `kernels/__init__.py` or `CHANGELOG.md`. Every speed number is a **diagnostic**
from the shared 10-core MacBook, measured while other agents' jobs were running (load average 4-6). Repeat runs of
the same configuration differ by 10-30%, and the offline phase timings sometimes by 2-4x, because the BLAS matrix
units are shared with other processes. Ratios measured in the same process are the reliable numbers.

## What was built

| file | what |
|---|---|
| `pol_env/Tribes/py/batched/opponents/snapshot_exact.py` (new) | `ExactForward`: the batch-1 probability rows of a SpatialResNetAgent snapshot for k states at once, bitwise; `eligible`, per-model `selftest`, live verification of the first decisions, `exact_probs` |
| `opponents/snapshot_pool.py` | `stacked` mode: one `ExactForward` call per snapshot per round (the M2 `stacked` draft, which batched only the scorer and was not faster, was replaced); `batch1` and `grouped` are unchanged |
| `opponents/champion_fast.py` (new) | exact batched champion arithmetic: `trunk_gemm` (one GEMM per conv over blocks of states, `gemm_ok` selftest), `encode_stacked` (pooled / global / critic as stacked matmuls), `heads_stacked`, `selftest` |
| `opponents/champion_slots.py` | `pairsafe` uses `champion_fast` (else the M2 per-state loops); `act_many` hands `prepare_many` turns that share one engine-names dict (its batched view builder needs that); switches `POLYVISION_BATCHED_CHAMPION_STACKED`, `_GEMM`, `_SHARE_NAMES` (default 1, set 0 for A/B) |
| `opponents/__init__.py` | docstring |
| `py_rl/cleanrl/cleanrl/ppo_batched.py` | `--snapshot-batch` accepts `stacked` (choices and help text only) |
| `tools/batched/bench_opponents.py` (new) | `capture` (champion / snapshot decision inputs from live slot-machine games), `champion` and `snapshot` (offline bitwise checks and phase timings on captured states), `live` (env-only opponent ms per learner row), `trainer` (trainer SPS through bench_wiring) |
| `tools/batched/opponents_parity.py` (new) | L3 (vecenv_parity) with the batched side's opponents in the given modes, plus counts of decisions through each batched path |
| `pol_env/Tribes/py/tests/test_batched_opponents_m5h.py` (new) | champion_fast vs the champion's per-state code; snapshot_exact vs batch 1 (no JVM); the stacked replay of every recorded snapshot game (JVM) |
| `tools/tests/test_train_equivalence_m5h.py` (new) | T1 with the league on (`stacked` + pool, legacy and vec kernels) and with `pairsafe` |

## Where the opponent time went

The wiring profile (N=128, all=vec) puts about 1.7 ms per learner row outside the observation pipeline: about 40%
in the champion's `move_game` and about 25% in the league snapshot's forward. Broken down further:

**League snapshot (allfeat 1M, SpatialResNetAgent, 64 channels, 3 blocks, 182 input planes).** A batch-1 decision
cost about 1.0-1.3 ms on one thread. About 60% of that was the convolutions, and most of the convolution time was
not arithmetic. This CPU torch build has no oneDNN, so a batch-1 `Conv2d` is `_slow_conv2d_forward`: `unfold` (the
im2col) and then one GEMM. The unfold took about 170-240 µs of the stem's 270 µs, and the GEMM about 40 µs. About
40% was the action scorer, which runs at the legacy width of 512 rows while the captured states average 21 legal
rows. `tanh` on [512, 64] alone took about 17%.

**Champion (numpy).** About 590 µs per exact decision offline: view and planes (`prepare`) about 190 µs, the
trunk about 340 µs, the heads about 90 µs. Inside the slot machine it costs more, because `ChampionSeat.prepare_many`
took its batched fast path on only 17 of 105 calls: every slot game carries its own engine-names dict, and the
fast path needs every turn to share ONE names object. On the other calls it ran `prepare` item by item (about
0.8 ms per state in the live profile).

## How each piece stays exact

**Snapshot `stacked` (`snapshot_exact.ExactForward`).**
- Convolutions: the im2col of every state is written by plain copies, into a strided view of a zero-padded buffer,
  side by side as [C*9, k*121] in unfold's (channel, ky, kx) order. It is then multiplied by the same weight with
  `torch.addmm(bias, W[O, C*9], cols)`. The operands play the same roles as in the batch-1 GEMM and the K order is
  the same; only N is wider. Each output column is one state's pixel. This was checked to equal the module conv
  per state (stem and residual convs, k = 1, 8, 64). It is about 3x cheaper per conv, and the saving comes from the
  im2col, not from batching. Torch's own batched conv switches to NNPACK at a batch of 16 or more and then differs
  in the last bits. A forced `_slow_conv2d_forward` on a batch is per-item exact but no faster.
- Pooling, the spatial head, the scalar MLP and the fusion layer run per state on [1, ...] slices with the
  agent's own modules. A [k, d] @ [d, e] linear does NOT reproduce the [1, d] row's bits (0/8 equal), so these
  layers are not batched. They cost about 5% of the forward.
- Scorer: only the valid legal rows of all k states are computed, packed in blocks of exactly W = 512 rows (zero
  rows pad the last block). Every Linear therefore sees the batch-1 GEMM shape [512, d]. Measured: row results do
  not depend on the row's position in the block, and they do not depend on M at all for M >= 64. The last layer
  (64 -> 1) differs at M = 32, which is why the block is kept at W. `tanh`, embedding lookups, the local-feature
  gathers and the tile mask are elementwise or indexing. The logits go back to a [k, W] tensor, invalid entries get
  the same `masked_fill(-1e8)`, and `Categorical` normalises per row. Each slot then draws
  `torch.multinomial(probs[row], 1, generator=its own)`, as `SnapshotOpponent.act` does.
- Safety net: `eligible` accepts only SpatialResNetAgent's own forward. That means no overridden method, 3x3 /
  pad 1 / stride 1 convs with bias, ReLU stem, average pooling and a Linear-Tanh-Linear scorer. `selftest` (once per
  distinct weights, keyed by a hash of the state dict) compares the forward bitwise with the agent's own batch-1
  `get_action_distribution` on synthetic states: sparse and dense obs, 1, 2, 37, W-1 and W legal rows, a hole in
  the valid mask, repeated states, and k across the conv chunk. The first 32 live decisions per weights are
  recomputed at batch 1 as well. Any differing bit turns the path off for those weights, and the pool uses batch 1.
  On a platform where batch-1 convs use oneDNN (Linux with MKL-DNN), the selftest fails and batch 1 is used.
  E5 snapshots (strip, id_map, deterministic, tempered) keep the legacy route, as before.

**Champion `pairsafe` (`champion_fast` + `champion_slots`).**
- `trunk_gemm`: champion's `_conv3x3_fast` multiplies im2col rows as a stacked matmul with core [11, 9c] @ [9c, 64],
  one GEMM per (state, board row). `trunk_gemm` multiplies the same rows (same values, same K order) as one
  [CH*121, 9c] @ [9c, 64] GEMM per block of CH in {1, 2, 4, 8, 16} states. The last block is padded with zero states
  up to a power of two, so only selftested shapes are ever used. `ln_silu` and the residual add are champion's own
  per-row ufunc calls. Whether Accelerate gives the same bits for M = 11 and M = CH*121 is a property of the BLAS,
  so `gemm_ok` checks it once per network and shape, on random normal and sparse states, every block size,
  duplicates and padding. Otherwise `champion._trunk_fast` is used.
- pooled / global / critic and the three heads as stacked [k, 1, d] @ [d, e] matmuls with the per-state core
  shapes (numpy loops the BLAS call per stack item). The masked log-softmax runs on [k, m] rows, and each state
  picks with its own policy and rng in the order f, s, t. `selftest(net)` compares all of it with the per-state
  `Network.encode` / `*_logits`.
- `act_many` gives `prepare_many` shallow copies of the turns, with `names` replaced by one canonical dict of equal
  contents. The champion reads names by value, and the slot's own turn objects are not touched. `prepare_many`
  then builds all views and planes with the champion's batched fast path, which is bit-exact by the champion's own
  tests (`tools/tests/test_fast_champion.py`). This one change is most of the live champion speed-up.

**Not exact, kept as before (opt-in training modes).** `--champion-batch batched` (one network pass over the
batch, plan E1) has a max |logit diff| of 1.1e-5 and |g| of 5.0e-6 against the per-state code. On 2,000 captured
states its triples were equal at k = 8, 32 and 128, but 0/2,000 network outputs were bitwise equal. It is no faster
than the exact `pairsafe`, so there is no reason to use it. `--snapshot-batch grouped` differs from batch 1 by up
to 1.2e-5 in probabilities and 1.0e-4 in logits (k = 32 on 1,024 captured states). 1,024/1,024 sampled ids agreed
from the same Generator state, but only 82/1,024 probability rows were bitwise. It is slower than `stacked`
(845 vs 370 µs per state). Both stay available for A/B. Neither is used by any gate or by evaluation.

## Gates

All with JDK 11, champion weights, seeds >= 30000 (the recorded traces and the vecenv_parity seeds 30400/30401).

| gate | what | result |
|---|---|---|
| unit (no JVM) | `test_batched_opponents_m5h.py`: trunk_gemm vs `_trunk_fast` per state (k = 1..41), encode_stacked vs `Network.encode` (GEMM on and off), heads; ExactForward vs batch 1 (random-init and allfeat 1M weights, 40 synthetic states, 5 slicings); ineligible agent; failed live verification turns the path off | 6 passed |
| snapshot replay (L1-type) | every recorded snapshot game (smoke + edge + full, 56 games, 16 slots) replayed with `stacked` + pool, each decision also recomputed at batch 1 | games exact; **4,212/4,212** decisions bitwise (2,708 forwards), 0 ineligible |
| E1 champion | `test_batched_champion.py` on 14,504 captured champion states, pairsafe at N in {1, 8, 32, 128} (now through champion_fast) + slot-machine replays with the pairsafe / batched deciders | pairsafe triples **14,504/14,504** at every N, network outputs bitwise 14,504/14,504; replays exact |
| offline champion | `bench_opponents.py champion`, 2,000 captured live states (all `:sample`), pairsafe at k in {1, 8, 32, 128} | rows, memories, net outputs and every head's logits bitwise **2,000/2,000** at every k |
| offline snapshot | `bench_opponents.py snapshot`, 1,024 captured live states (allfeat 1M, mean 20.7 legal rows), threads 1 | stacked bitwise **1,024/1,024** at k in {1, 3, 8, 17, 32, 64} |
| L3 league, N=8 | `opponents_parity.py --config league --snapshot-pool`, batched side pairsafe + stacked, 300 steps, legacy kernels and all=vec | **OK** both: 68 episodes (snapshot 20, champion 34, rush 14), no RNG leak; 2,847 champion states through act_many (2,813 stacked heads, 2,826 through trunk_gemm), 1,173 snapshot decisions in 965 stacked forwards, 0 ineligible, 32 live verifications passed |
| L3 champion_shm, N=8 | same, champion:sample fixed opponent, privileged rows through shared memory | **OK** both kernel settings: 146 episodes, 4,282 champion states through pairsafe |
| T1 | `test_train_equivalence_m5h.py`: ppo.py (async) vs ppo_batched.py, N=4, 384 steps, `--async-update`. League on with the allfeat 1M snapshot as the only league opponent (simple and scripted prob 0, no self snapshots, no league seat swap, so the unseeded legacy league rng cannot change a game), `--snapshot-batch stacked --snapshot-pool`, legacy and all=vec kernels; and champion:sample with `--champion-batch pairsafe` + all=vec. Plus the existing `test_t1_champion_pairsafe` and `test_t1_vec_kernels_champion_pairsafe` | **5 passed** (all items bitwise, at least 8 finished games per run) |
| P7 | `test_batched_eval_slots.py` (default exact modes; DEV seeds, diagnostic) | 3 passed: unchanged |
| regression | `test_batched_snapshot.py` (batch1 pool exact, grouped agreement 4,212/4,212, max |p| diff 3.1e-6) | passed |

The JVM gates ran twice, before and after the names-sharing change in `act_many`, with the same results. Counts
above are from the second run.

## Speed (diagnostic)

Load average 1.5-6 during these runs. The opponent ms are inclusive wall time of the opponent entry points
(`move_game` / `act_many`, `SnapshotOpponent.act` / `SnapshotPool.act`, `load_snapshot`). They include fetching the
turn views from the engine.

### Offline, per decision (captured live states, one thread)

| | per state | notes |
|---|---|---|
| snapshot batch1 (legacy) | 950 µs | 1,024 states, mean 20.7 legal rows |
| snapshot `stacked`, k = 1 / 8 / 32 | 683 / 270 / 279 µs | bitwise 1,024/1,024; k = 1 includes the one-time selftest |
| snapshot `grouped`, k = 32 (not exact) | 534 µs | 82/1,024 rows bitwise |
| champion exact `move` | 560-890 µs | same 2,000 states, two runs (shared matrix units) |
| champion `pairsafe` M2 code, k = 32 | 400 µs | prepare 57, net 286, heads 56 |
| champion `pairsafe` M5h, k = 32 / 128 | 337 / 379 µs | prepare 68, net 236, heads 32 (k = 32); bitwise 2,000/2,000 |
| champion `batched`, k = 128 (not exact) | 326 µs | |
| champion trunk alone, same-process A/B (k = 8 / 32 / 128) | `_trunk_fast` 291 / 322 / 307 vs `trunk_gemm` 222 / 259 / 242 µs | the GEMMs drop 2-3x; champion's `ln_silu` (about 100 µs per state, 5 calls) is now the largest part and is left exactly as it is |

Offline, the champion gain is modest. Live, it is larger, because the names fix lets `prepare_many` batch the
views: in the N=128 run the champion's batched view builder passed on 221 more calls and failed on none, while the
M2 configuration failed on 183 of 221.

### Env only (`bench_opponents.py live`, coach mix, `--kernels all=vec`, one process, random legal learner actions, `--snapshot-pool` unless marked)

| N | configuration | env steps/s | opponents ms/row | champion | snapshot fwd | snapshot load |
|---|---|---|---|---|---|---|
| 128 | exact / batch1, no pool (the default) | 485 (454) | 0.860 (0.908) | 0.530 | 0.324 | 0.006 |
| 128 | exact / batch1 | 490 (417) | 0.842 (0.970) | 0.525 | 0.317 | 0 |
| 128 | M2: pairsafe / grouped (M2 champion code) | 533 (451) | 0.681 (0.782) | 0.500 | 0.181 | 0 |
| 128 | **M5h: pairsafe / stacked** | **602 (499)** | **0.462 (0.557)** | 0.339 | 0.123 | 0 |
| 512 | exact / batch1, no pool | 517 | 0.786 | 0.482 | 0.304 | 0 |
| 512 | exact / batch1 | 515 | 0.766 | 0.471 | 0.295 | 0 |
| 512 | M2: pairsafe / grouped | 599 | 0.562 | 0.412 | 0.150 | 0 |
| 512 | **M5h: pairsafe / stacked** | **723** | **0.347** | 0.258 | 0.089 | 0 |

Figures in parentheses are a second run of the same matrix. 15 steps after 3 warm-up steps at N=128, and 6 after 3
at N=512. All configurations play the same games (same seeds, every mode exact except grouped). Against the exact
modes, the opponent cost per learner row drops by 43-45% at N=128 and 55% at N=512. Against the best M2
configuration it drops by 29-38%. Env steps/s rise by 20-23% (N=128) and 40% (N=512) over exact, and by 11-21%
over M2. At N=128 the snapshot loads are rare in a 15-step window, which is why no pool costs only 0.006 ms here.
The cProfile in the wiring doc saw much more of it over longer runs.

### Trainer SPS (`bench_opponents.py trainer`: bench_wiring's ppo.py runs, coach mix from allfeat 1M, `--mps --async-update`, all=vec, 1 shard, 4096 samples per iteration)

Median `sps_now` over the steady iterations (run 1: 3, run 2: 4).

| N | exact / batch1, no pool | M2 pairsafe / grouped | M5h pairsafe / stacked |
|---|---|---|---|
| 128 | 307 / 360 | 316 / 308 | 263 / 301 |
| 512 | 277 / 408 | 324 / 464 | **492 / 495** |

At N=128 the three configurations are within the run-to-run noise. Iterations of one run range over 2x, because
games get longer, and other agents' jobs come and go. The opponent saving there (about 0.4 ms of about 3.3 ms per
row) is below that noise. At N=512, M5h was the fastest in both runs: a mean of 493 against 394 (M2) and 342 (the
default), i.e. +25% over M2 and +44% over the default. That is still from only two runs on a shared machine. The
rollout remains the bottleneck: the async update takes 3-8 s of a 9-15 s iteration.

## How to use it

```
python py_rl/cleanrl/ppo_batched.py --champion-batch pairsafe --snapshot-batch stacked --snapshot-pool ...
```

Both modes are exact, so they can replace `exact` / `batch1` in training without a divergence entry. Evaluation and
the parity gates keep the exact modes (rule E1). The switches `POLYVISION_BATCHED_CHAMPION_STACKED=0`,
`POLYVISION_BATCHED_CHAMPION_GEMM=0` and `POLYVISION_BATCHED_CHAMPION_SHARE_NAMES=0` go back to the M2 champion code
for A/B. `--snapshot-pool` matters on its own as well: without it every slot loads its own copy of the snapshot at
each league choice (torch load plus an orthogonal init of a fresh module, ~4 of 10 s in an N=128 cProfile).
`stacked` without the pool works too (its checks are shared across copies with the same weights), but only the
pool lets one round's requests to the same snapshot share a forward.

Rerun:

```
export PATH=<jdk11>/bin:$PATH POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots KEVINZ_CHAMPION_WEIGHTS=... OMP_NUM_THREADS=1
python -m pytest -q pol_env/Tribes/py/tests/test_batched_opponents_m5h.py          # + POLYVISION_RUN_JAVA_TESTS=1
POLYVISION_RUN_JAVA_TESTS=1 python -m pytest -q pol_env/Tribes/py/tests/test_batched_champion.py
python tools/batched/opponents_parity.py --config league champion_shm --num-envs 8 --steps 300 --snapshot-pool [--kernels all=vec]
POLYVISION_RUN_BATCHED_EQUIV=1 python -m pytest -q tools/tests/test_train_equivalence_m5h.py
python tools/batched/bench_opponents.py capture --config league --num-envs 32 --steps 250
python tools/batched/bench_opponents.py champion --states runs/positions/batched/opponents/champion_league.pkl
python tools/batched/bench_opponents.py snapshot --states runs/positions/batched/opponents/snapshot_league.pkl --threads 1
python tools/batched/bench_opponents.py live --num-envs 128 --steps 15 --pool --kernels all=vec \
    --modes exact/batch1@nopool exact/batch1 pairsafe/grouped@m2 pairsafe/stacked
python tools/batched/bench_opponents.py trainer --slots 128 512 --kernels all=vec \
    --configs exact/batch1@nopool pairsafe/grouped@m2 pairsafe/stacked
```

## Changelog note (folded into CHANGELOG.md, entry 139)

> Batched pipeline M5h, opponent cost: `--snapshot-batch stacked` runs one batched league-snapshot forward per
> snapshot per round that is bitwise equal to the batch-1 forward: im2col by copies + one addmm per conv, small
> layers per state, scorer on the valid legal rows packed in blocks of the legacy width. It has a selftest per model
> and live verification of the first decisions, and falls back to batch 1. `--champion-batch pairsafe` now runs the
> champion trunk as one GEMM per conv over blocks of states, pooled / global / critic and heads as stacked
> matmuls (each selftested), and the champion's batched view builder (turns share one engine-names dict). Both
> modes are bitwise equal to the exact modes (L3 league and champion, T1 league and champion, E1 on 14,504 states,
> replay of 4,212 snapshot decisions). Opt-in, defaults unchanged. No change to the environment, observation,
> action space, reward or network; no contract bump.

## Incomplete

- The snapshot forward is now mostly arithmetic. The convolution GEMMs are FLOP-bound (about 170 GFLOP/s), and
  the stem's im2col copy is about 50 µs. Batching cannot remove either exactly. The small per-state layers (about
  5%) stay per state, because batched linears are not bitwise.
- The champion's `ln_silu` (about 100 µs per state) and the stem im2col (about 35 µs) are now its largest exact
  costs. Both are already the champion's own minimal ufunc sequence.
- Exactness rests on selftests of BLAS behaviour: one GEMM vs many for the champion, and addmm vs the slow conv for
  the snapshot. They pass on this Mac (numpy and torch on Accelerate). On another platform (the L4 box, oneDNN
  convolutions) they decide at run time. When they fail, the code falls back to the per-state paths, with less or no
  gain. They have not been run there.
- Not gated: `stacked` / `pairsafe` with `--shards > 1`, with the ragged scheduler (`ppo_ragged.py`), and with
  `POLYVISION_FAST_ENCODER_EXTRA=1`. The decide path is the same in all of them, but no run covered them.
- Trainer SPS: two runs per cell. N=128 is unresolved within the noise. No sharded trainer runs.
- `grouped` and `batched` are unchanged and now dominated by the exact modes. Removing them, or making `stacked` /
  `pairsafe` the batched pipeline's recommended setting, is the integrator's or a human's decision. Defaults stay
  exact / batch1.
- One edit outside opponents/: `ppo_batched.py`'s `--snapshot-batch` choices (and help line). `slot_machine.py`
  needed no hook.
- The worktree held an uncommitted M5h draft from an earlier attempt: a `stacked` mode that batched only the scorer
  and was measured no faster at one thread, plus `champion_fast` and `bench_opponents`. This work kept and gated
  champion_fast, extended it (`trunk_gemm`, names sharing) and replaced the draft's snapshot forward with
  `snapshot_exact`.
