### Size curriculum and time-shared shard sizes (`POLYVISION_SIZE_CURRICULUM=rotate|weak`)

Until now the board sizes of an any-size run were a fixed split, one size per shard (`any_size.assign_shard_sizes`).
That had three limits. The weights the shard count could not split were rounded away: 2 shards with `11:3,14:1` play
`[11, 14]`, which is 50/50. A mix needed at least as many shards as sizes. And nothing leaned toward the sizes the
learner loses on, although the tracker logged per-size win rates (only for pairing games).

**Why per game is not possible.** `engine_fast.Batch` takes the board side once, in its constructor
(`Batch(games, size, ...)`; its docstring says "games slots of one board size"). Every per-tick array it returns is
dense over that side (`views()` tiles are `int16[games, planes, size * size]`), and `reset` has no size argument.
One engine Batch therefore cannot hold games of two sizes. Sampling a size per game inside a shard would need an
engine change (a padded Batch), or several Batches per shard process with the slot machine and kernels taught to
span them. Neither exists.

**What was built instead (the closest feasible approximation).** A shard's size can now change between rollouts.
- `ShardedRaggedScheduler.resize_shards(sizes, seed)` sends `("resize", size)` to each shard whose size changes. That
  shard process rebuilds its engine Batch and slot envs at the new size (`scheduler._resize_shard`), reusing its one
  JVM wrapper (`build_ragged_machine(..., encoder=)`, so no JVM restart). Its slots then start new games, with episode
  counters after the old ones, so no sampler key is reused.
- The league PFSP table carries over (`CombatLeague.share_stats`), and so do the tick counters (the trainer's
  per-rollout deltas stay right). `resize_shards` is valid only between collects, and is refused under
  `--ragged-pipeline`.
- `pol_env/Tribes/py/size_curriculum.py` decides the sizes. A deficit scheduler gives each size `weight × shards`
  shard-periods per rollout. Over time the realised shares follow the weights to within one shard-period: in the
  test, 2 shards with `11:3,14:1` give 75/25. This also works with fewer shards than sizes, down to `--shards 1`,
  since the trainer then uses the sharded scheduler with one shard process.
  - `rotate`: the weights are the configured mix.
  - `weak`: each size's weight is its configured weight times `clip(((1 - p_s) / mean_q(1 - p))^power, lo, hi)`.
    Here `p_s` is the learner's score over that size's last `window` finished games, from every game and not only
    pairing games: Laplace-smoothed, win 1, loss 0, timeout `TIMEOUT` (default 0.5), and in N-seat games the
    placement score. The bounds default to [0.5, 2]. A size with fewer than `MIN_GAMES` recent games keeps 1.
- Churn is bounded. A shard may move only after its slots finished `GAMES_PER_SLOT` games on average since it was
  built (default 2, so at most about a quarter of its games are cut). At most `MAX_MOVES` shards move per rollout
  boundary (default 1). The debt is clipped to ±shards, so a period without moves causes no burst later.
- Logging: `size_curriculum/{weight,base_weight,multiplier,score,games,shards,realised_share}/<size>`, `resizes` and
  `moves` go to TensorBoard/W&B. Each rollout also prints one `[SIZE_CURRICULUM]` line and writes
  `<run dir>/size_curriculum.json`, and the sidecar records `training_size_curriculum` (informational).
- Launcher: `tools/batched/launch_league.py --size-curriculum rotate|weak`. It needs `--sizes`, and with it fewer
  shards than sizes is allowed.

**Honest costs.**
- A resized shard's unfinished games end without a result. Their last rows were bootstrapped from the post-drain
  value, as at any rollout end, but there is no win/loss reward and no final info, and their late states go unseen.
- The rebuilt shard's snapshot pool and champion start with empty caches.
- `--resume` restarts the curriculum from the configured mix; its state is logged, not checkpointed.
- `weak` treats a hopeless size like a hard one, capped at `hi`. It is not a learning-progress curriculum.

**Flags:** `POLYVISION_SIZE_CURRICULUM` (0/unset = off), plus `_BOUNDS`, `_POWER`, `_WINDOW`, `_MIN_GAMES`,
`_TIMEOUT`, `_GAMES_PER_SLOT` and `_MAX_MOVES`. It needs `POLYVISION_ANY_SIZE=1` and `--scheduler ragged`.

**Contract:** none. Only sizes of the configured mix are ever played, and the padded size P is unchanged, so what a
checkpoint sees and does is the same. Off, the trainer builds exactly the scheduler it built before: the new hook
returns None and the `board_sizes` argument defaults to the old split.

**Tests:**
- `tools/tests/test_size_curriculum.py`, pure: mode switch, scores, deficit shares with 1 and 2 shards, bounded
  debt, placement limits, the progress gate, weak multipliers within bounds, the launcher flag, and the off path
  returning None.
- Same file, real engine: 2 shards on 11+14, shard 0 resized 11→14 between collects. Its episode counters move on
  while shard 1's stay, and the next rollout's rows are all 14×14.
- Smoke (diagnostic, CPU, 4-turn games, seed 1000001, warm start econ11): 1 shard alternating 11 and 14 under
  `weak`, and 2 shards under `rotate` with `+coord_planes_v1`, 10 updates each, end to end, checkpoint saved.

### Optional coordinate planes for `spatial_resnet_any` (`--network-arch spatial_resnet_any+coord_planes_v1`)

The A3 audit listed "edge planes" as partly built: edges came from the mask plane and the convs' zero padding.

**Do coordinate planes add information? No.** They are a deterministic function of the mask, which is a stem input,
and of the board size, which is in the size scalars. What they add is direct access to position:
- A 3×3 conv stack is translation-equivariant, so a tile can locate itself only from edges inside its receptive
  field: about 7 tiles through the full-size blocks, and about 18 with the U level (DESIGN's estimate, untested). Even
  there it has to count tiles through many nonlinear layers, which CoordConv (Liu et al. 2018) shows plain convs do
  poorly.
- The global-pooling biases pool without position. With coordinates in the channels, a pooled feature can carry
  "where", for example the location of the enemy capital broadcast to every tile.
- The action scorer already gets each action's absolute source and target coordinates (legal feature columns
  43:47), so the gain, if any, is in the trunk's state reading.

Whether this helps play is **unmeasured**.

**Why in the network, not the observation.** Since the planes carry no information, sending them through the env
would only add `3 × P²` floats per row to the rollout store and shared memory. It would also touch the layout, the
batched kernels and init_from's index map, and the planes could drift from the mask. Computing them from the mask in
`AnySpatialTrunk` avoids all of that.

**What it is.** `spatial_any.coord_planes(mask)` gives three planes, each 0 on padding:
- `x / (W - 1)` and `y / (H - 1)` (relative to the board);
- tiles to the nearest edge / 15 (absolute: two tiles from the edge means the same at every size).

They go through `coord_stem`, a zero-initialised 3×3 conv (3 → 64, 1,792 parameters) added to the stem's
pre-activation. At the start the network is therefore exactly the network without them, and it stays
padding-invariant, because W and H are read from the mask per row.

**Contract:** the arch suffix `+coord_planes_v1` is stored in the sidecar's `network_arch`, and every evaluator and
league loader builds from that. Old code rejects the suffix (unknown `spatial_resnet_any` suffix), and a strict load
into a network without it fails. `init_from` may add it (the new conv is kept fresh) and never drops it. Without the
suffix the network is the base revision's bit for bit: same parameters from the same seed and same outputs, checked
against the base revision's source. The privileged critic's any trunk does not get the planes.

**Tests:** `tools/tests/test_coord_planes.py`:
- plane values, including two sizes in one batch, and suffix parsing;
- flag off is bit-identical to the base revision;
- flag on: zero start is exact, the result is padding-invariant at 14 and 16 (float64, 1e-5), and a non-zero conv
  changes the value;
- factory suffixes, and the init_from add/drop rules.
