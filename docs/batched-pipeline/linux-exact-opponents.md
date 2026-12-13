# Exact batched opponents on Linux (CHANGELOG 145)

The two exact batched opponent paths of M5h (`--snapshot-batch stacked`, `--champion-batch pairsafe`) check
themselves against the per-game code at run time and fall back when one bit differs. On the first L4 run
(benchmark.md section 4) both checks failed on Linux, so the stacked snapshot never ran there and the champion
pairsafe path ran without its trunk GEMM. This note says why, what changed, and what could not be changed.
All timings are diagnostics (single runs on Modal CPU containers, 1 torch / BLAS thread unless stated).

## What the references compute on Linux x86

Probed with `tools/batched/linux_exact_probe.py` (and two throw-away probes for the champion's rows,
`tools/batched/_champion_rows_probe.py`, `_champion_tiles_probe.py`) on Modal CPU containers, torch 2.5.1+cu121
(the L4 image's torch: MKL 2024.2, oneDNN 3.5.3) and numpy 2.4.6 (OpenBLAS 0.3.31, DYNAMIC_ARCH). Modal's CPU
containers land on different hosts: one probe ran on an AVX2 AMD host (OpenBLAS core `Haswell`), another on an
AVX-512 host (`SkylakeX`).

**Snapshot (SpatialResNetAgent, batch-1 `get_action_distribution`).** torch's batch-1 `Conv2d` does not dispatch
the same way for every layer:

| conv | input | batch-1 kernel on Linux x86 | batch-1 kernel on the Mac |
|---|---|---|---|
| stem | 182 x 11 x 11 (22,022 > 20,480) | `mkldnn_convolution` (oneDNN `jit:avx2` direct conv) | `_slow_conv2d_forward` |
| res1-3 conv1/conv2 | 64 x 11 x 11 | `_slow_conv2d_forward` (im2col + MKL sgemm) | `_slow_conv2d_forward` |

torch sends a batch-1 float conv to oneDNN when C*H*W > 20480 (`ONEDNN_VERBOSE=1` shows `jit:avx2,
alg:convolution_direct` for the stem at minibatch 1, 4 and 16, and no oneDNN call for a 64-channel conv at minibatch 1). The M5h formulation (im2col of all states + ONE
addmm, "wide") reproduces `_slow_conv2d_forward`, so on Linux it was exact for the six residual convs and wrong
for the stem only (max difference 1e-6). Calling the conv module on the stacked batch was exact for the stem
(oneDNN keeps the same direct kernel and reduction order for every minibatch on that host) and inexact for the
residual convs (at batch > 1 they go to oneDNN too). The per-state GEMM formulation (below) was exact for the residual convs.
The rest of the M5h forward (per-state small layers, the scorer in W-row blocks) was already exact on Linux.

**Champion (numpy, `champion._trunk_fast`).** The reference multiplies the im2col rows of one board row at a time:
one OpenBLAS sgemm of 11 rows x K (K = 9*138 = 1242 for the stem, 576 for the blocks) x 64 per (state, board row).
Its M x N x K is below 1e6, so OpenBLAS takes its **small-matrix kernel** (no packing). The probes show:

- the small kernel computes the rows of full 4-row tiles differently from the rows of the last partial tile (rows 8-10
  of an 11-row call); calls of 4 and 8-11 rows match the 11-row call row for row, 5-7 and 12+ do not;
- calls above the 1e6 threshold (any GEMM over several board rows, as `trunk_gemm` does) take the packed kernel,
  whose bits differ from the small kernel's full tiles on both hosts, and from its partial tiles on SkylakeX;
- grouping only the full-tile rows (rows 0-7 of several board rows) into one call stays exact while the call stays
  below the threshold (12 rows for the stem, 24 for the blocks on SkylakeX), but the small kernel's cost is
  proportional to its rows, so this gains nothing.

There is therefore no batched formulation that gives the reference's bits faster on these hosts. The packed GEMM is not faster
per core either where it would matter: single-threaded on the SkylakeX host, the stem took 195 us per state as one
big GEMM against 191 us in the reference's per-row calls (blocks: 89 vs 88). The 2-4x of `trunk_gemm` on Linux
comes from OpenBLAS threads (Modal sets `OPENBLAS_NUM_THREADS` to the container's cores), which a shard process
should not use anyway. Only the AVX2 / `Haswell` host has a real single-thread gap (stem 545 vs 229 us per state).
**The champion trunk GEMM therefore still falls back on Linux, by design.** Its selftest (`gemm_ok`) is unchanged
and remains the safety net. The champion's pairsafe batching (stacked heads, the per-state trunk in chunks) is
unaffected and still runs.

A deterministic formulation that both sides use only when switched on (for example one GEMM of 121 rows per
state, invariant to the batch by construction) would change the champion's own arithmetic, i.e. the opponent,
everywhere it runs. It was not built: on the AVX-512 host it would not be faster, and the gain on AVX2 hosts does
not justify a second champion. That is an open option.

## What changed: per-conv batching modes for the stacked snapshot

`snapshot_exact.ExactForward` now chooses, **per convolution**, the first of these formulations whose output equals
the module's own batch-1 output bit for bit on the selftest's states. The check uses the batch-1 forward's
activations as inputs and every chunk size `grid()` can use, k = 1 to 16 (`CONV_CHUNK`), at two offsets each. A
backend can switch kernels at some batch size: on the Mac, `stacked` is exact for k = 1 to 15 and not at k = 16
(torch changes its conv backend there), so checking a few sizes only would leave a host where the switch happens
at, say, k = 8 unchecked:

| mode | what it does | exact where |
|---|---|---|
| `wide` | im2col of all states side by side, one `addmm` [O, C*9] @ [C*9, k*121] (M5h's formulation) | Mac: every conv. Linux: the residual convs |
| `stacked` | the conv module on the stacked [k, C, H, W] batch | Linux: the stem, when oneDNN keeps its kernel across minibatch sizes |
| `state_gemm` | the same im2col, then one `addmm` per state on its own contiguous [C*9, 121] block, 64-byte aligned: the batch-1 `_slow_conv2d_forward` GEMM call itself | any BLAS whose result depends only on the call |
| `state_module` | the conv module on each [1, C, H, W] state: the reference's own call | everywhere (the last resort) |

Then the whole-forward selftest runs as before, and the first 32 live decisions per model are still recomputed at
batch 1. Any differing bit still turns the path off. On the Mac every conv picks `wide`, and `grid()` then runs the original
M5h code unchanged, so the Mac's arithmetic and speed do not change. `POLYVISION_BATCHED_SNAPSHOT_CONV_MODES`
(a comma list) restricts the candidates. `wide` alone is the pre-145 behaviour.

The chosen modes are in `snapshot_exact.STATS["conv_modes"]` (`<fingerprint>:<modes>` per model whose selftest
passed, `;`-separated). A `state_module` there means that conv runs at batch-1 cost. `python tools/batched/linux_exact_probe.py --summary
[--bench]` prints both paths' decisions on the machine at hand (and per-state timings).

## Results (Modal CPU containers, 2026-12-12; diagnostic)

Command: `POLYAI_MODAL_TORCH_INDEX=cu121 [POLYAI_MODAL_DEV_CPU=8 POLYAI_MODAL_DEV_MEM_GIB=16] bash cluster/modal/run.sh
dev --java --env "POLYVISION_COMBAT_MODE=1,POLYVISION_ENGINE=polybots,POLYVISION_RUN_JAVA_TESTS=1,POLYVISION_RUN_BATCHED_EQUIV=1,CUDA_VISIBLE_DEVICES=" --cmd "..."`
(`cluster/modal/train_app.py::dev`, a small CPU container that mounts the tree and compiles Java at start).

- **Decisions.** On both host types (OpenBLAS `SkylakeX` AVX-512 and `Haswell` AVX2), the snapshot selftest passes with
  conv modes `stacked` (stem) + `wide` (the six residual convs). The champion's pairsafe selftest passes and
  `gemm_ok` is False (the trunk GEMM falls back as described above).
- **Every chunk size (2026-12-13, Haswell host, 4 cores, after the layer check was widened to k = 1 to 16):** per
  conv and mode, the stem's `stacked` is exact for every k = 1 to 16, `wide` and `state_gemm` for none; each
  residual conv's `wide` and `state_gemm` for every k, `stacked` for k = 1 only. The choice is unchanged (`stacked` +
  6 x `wide`, random-init and allfeat 1M weights), the selftest takes 0.8 s, and `test_batched_opponents_m5h.py`
  gives 8 passed, 2 skipped (`gemm_ok` False; `StackedReplayTest`, now skipped off macOS).
- **Gates (8 cores, SkylakeX host):** `tools/tests/test_batched_combined.py` + `tools/tests/test_ragged_async.py` +
  `pol_env/Tribes/py/tests/test_batched_opponents_m5h.py`: **31 passed, 1 failed, 1 skipped** in 10.4 min. All 25
  tests of the first two files pass, including the 8 that assert the stacked snapshot path ran (CombinedL3 league
  1 and 2 shards, CombinedRaggedT3 league 1 and 2, CombinedLockstepT1 league-snapshot 1 and 2, RaggedAsyncGate
  all-on league 1 and 2), and the champion_shm L3 test that hit the JVM race on the L4. The skip is
  `test_gemm_trunk_equals_per_state_trunk` (its own skip when `gemm_ok` is False). The failure,
  `StackedReplayTest.test_stacked_replays_exactly`, is not caused by this change. It fails identically with
  `POLYVISION_BATCHED_SNAPSHOT_CONV_MODES=wide` (the pre-145 behaviour, batch 1 on Linux) with
  `global action id 74027 is not legal in this state`: its fixture (`pol_env/Tribes/py/tests/data/batched/smoke`) was recorded on the
  Mac, and on Linux the batch-1 snapshot's own probabilities differ in the last bits, so the replayed game leaves
  the recording. It cannot pass on Linux on any path.
- **Per decision (Haswell host, 1 thread, 16 states, 20-200 legal rows):** snapshot batch-1 forward 3,324 us,
  stacked exact forward 1,622 us (2.05x; the convs are 1,269 us of it). Champion trunk: per-row reference
  1,833 us per state, the (inexact here) block GEMM 943 us.
- **Cost.** All the Modal work of this change came to about $0.10 of container time, with the dev image reusing the GPU image's
  cached layers.

What this buys on the L4 (estimate, not measured): the profiler's `--sim-linux` run on the Mac put the snapshot
batch-1 fallback at +0.41 s of 2.82 s shard compute per collect (0.58 s of batch-1 forwards against 0.17 s
stacked). Removing that is about 15% of shard compute, more if the L4's host is as slow per batch-1 forward
as these containers. The champion GEMM's share (+0.18 s of the +1.06 s there) stays.
