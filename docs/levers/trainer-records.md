# Trainer records (CHANGELOG 163 and 164)

Entries to paste into `CHANGELOG.md` (newest first). Branch `process/trainer-records`, from `exp/kevin-levers-overnight`
(000f1611). Metadata and logging only: no change to what a run computes, sees or saves as weights; no contract
version bump (old checkpoints load, and new ones load in older code, since every loader ignores unknown sidecar keys).

## [Phase2-CPU_Speed_Limit_Log-164] - (2026-12-14)

The training log line records the macOS thermal throttle, so slow runs on Kevin's Mac can be told apart from slow
code (`pmset -g therm` read 20-54% during this work; benchmarks earlier saw 20-35%).

- `training_records.CpuSpeedLimitMonitor`: reads CPU_Speed_Limit from `pmset -g therm` (`subprocess`, 2 s timeout)
  every 30 s on a daemon thread. The training loop only reads the newest value, so a hung pmset never blocks it.
  It is off on other platforms (no thread, no field). The parser is `training_records.parse_cpu_speed_limit`, which
  `tools/batched/bench_combined.cpu_speed_limit` now also uses (its 10 s timeout is unchanged).
- `ppo_ragged.py`: ` cpu_limit=<N>` is appended to each `[RAGGED] it=...` line (after `wait_s/overlap_s/lag/...`
  under `--async-update`, using the value read at that rollout). The TensorBoard scalar is `charts/cpu_speed_limit`.
- `ppo.py`: ` cpu_limit=<N>` is appended to the `SPS: ...` line, and `charts/cpu_speed_limit` is logged through
  `log_scalar` (TensorBoard, and W&B when tracking).
- Both are left out until the first sample arrives, and always off macOS. `bench_combined.RAG_ASYNC_RE` accepts the
  optional field. The other `[RAGGED]` / `SPS:` parsers (speed_report, bench_ragged, the ragged tests) do not anchor
  at the end of the line and are unaffected.
- `tools/batched/train_equivalence.TIMING_TAG` treats `charts/cpu_speed_limit` as a timing tag (not compared).

## [Phase2-Checkpoint_Training_Records-163] - (2026-12-14)

Each checkpoint sidecar (`X.cleanrl_model.action_interface.json`), from both `ppo.py` and `ppo_ragged.py`, now records
how the checkpoint was trained. Nothing reads these keys back to configure a run; `read_checkpoint_metadata`,
`validate_checkpoint_compatibility`, `--init-from`, `use_checkpoint_interface` (snapshots, the bot, the evaluators)
look only at their own keys.

- `training_reward_weights` + `training_reward_weights_sha256`: the resolved combat reward weights of the run's
  environment, with `POLYVISION_COMBAT_REWARD_SHAPING_SCALE` applied. They come from
  `TribesGymWrapper._load_combat_reward_weights`, which `polybots_env.load_combat_reward_weights` also calls. The
  hash is the sha256 of the canonical JSON (sorted keys, compact). An invalid setting is recorded as `{"error": ...}`
  rather than raised. The first 16 hex digits are printed once at the start of a run:
  `[RECORDS] reward_weights_sha256=... run_config_sha256=... polyvision_vars=N`.
- `training_wallclock_seconds` + `training_started_at`: wall-clock seconds trained, summed across `--resume` legs, and
  the ISO time the first leg started. The resume bundle gets top-level keys of the same names
  (`resume.save_resume_bundle(records=...)`), and the next leg reads them back. A bundle written before this change
  starts the count at 0. Hours to a given win rate are `training_wallclock_seconds / 3600` of the first checkpoint
  that reaches that rate.
- `training_run_config` + `training_run_config_sha256`: a typed record, `run_config.RunConfig` (`run_config_v1`). It
  holds every `POLYVISION_*` variable in effect (sorted), the parsed CLI arguments, and the ragged trainer's batched
  options (`extra`). It is read-only: the environment variables are still the source of truth. This is the first step
  toward replacing the ~191 `POLYVISION_*` variables with one typed config. Variables, arguments and options whose
  name contains KEY, TOKEN, SECRET or PASSWORD are dropped, and only their names are listed under
  `skipped_secret_names`.
- `python -m py_rl.cleanrl.cleanrl.run_config show A` prints a checkpoint's run config and records.
  `python -m py_rl.cleanrl.cleanrl.run_config diff A B` lists the differences in env, args, extra and reward weights.
  It exits 0 when they are equal and 1 otherwise. A and B can each be a checkpoint, a sidecar or a run directory
  (the newest checkpoint is used).
- `tools/batched/train_equivalence.compare_runs` skips the keys that differ between any two runs. In the sidecar
  these are `training_wallclock_seconds`, `training_started_at`, `training_run_config` and its sha. The run config
  carries the exp name and, for example, the serial-reference switch. In the bundle they are the two wall-clock keys
  (`RESUME_SKIP`). The reward-weight keys are still compared.
- The sidecar's other contents and every tensor, RNG state and scalar are unchanged. The threaded-vs-serial bitwise
  gate and the ppo.py-vs-ragged sidecar gate pass (below).

Tests and measurements (diagnostic sizes, CPU, Kevin's Mac at CPU speed limit 20):
- `tools/tests/test_trainer_records.py` (new, 11 tests): RunConfig secret filtering, sha stability and order
  independence (with a pinned canonical form), diff/show CLI, reward-weights hash = loader and the shaping scale,
  invalid setting recorded, wall clock across a simulated resume, bundle round trip, the compare skip sets, the
  pmset parser, `RAG_ASYNC_RE` with the field, a monitor that never blocks on a hung sampler, off-macOS.
- Existing: `test_resume.py`, `test_ragged_resume.py` (combat env), `test_ragged_async.py`, `test_ragged_decoupled.py`,
  `test_learner_uploads.py`, `test_train_equivalence_batched.py`, `test_train_equivalence_m5h.py`, `test_adv_filter.py`,
  `test_batched_sidecar.py`, `test_polybots_env.py -k Checkpoint`: all pass, with the opt-in gates skipped.
- Opt-in gates, run with `POLYVISION_RUN_BATCHED_EQUIV=1` and winter_B_250k standing in for the allfeat 1M init
  (`POLYVISION_POLYBOTS_MONUMENTS=1`): `test_ragged_async::test_one_shard_and_lag_semantics` (threaded vs serial,
  compare_runs bitwise) passed in 153 s. `test_ragged_trainer::test_ragged_end_to_end_and_sidecar` and
  `::test_ragged_resume` passed in 237 s.
- Ragged smoke: `--slots 32 --shards 1 --rows-per-rollout 256`, 2 rollouts from winter_B_250k, MONUMENTS=1,
  MAX_TURNS=4, then a 1-rollout `--resume` leg. The `[RAGGED]` lines end with `cpu_limit=20`, and
  `charts/cpu_speed_limit` = 20 at steps 272, 556 and 839. Sidecar wall clock was 54.6 s at 272 and 91.0 s at 556.
  After the resume it was 144.0 s at 839 (bundle 143.97 s), with the same `training_started_at`. The reward weights
  were 44 terms, sha `0f4ebcf7bc517d63...`, the same in the ppo.py smoke. The run config held 69 `POLYVISION_*`
  variables and 78 args. `run_config diff` of 556 vs 839 showed exactly init_from, num_iterations, resume and
  total_timesteps.
- ppo.py smoke (4 envs x 16 steps, 1 iteration, same init): the `SPS:` line ends with `cpu_limit=20`, and both the
  periodic and the final sidecar carry the records.
