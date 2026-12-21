## [Phase2-Ragged_Teacher_Anchor-160] - (2026-12-14)

Opt-in `--teacher checkpoint:PATH` under `ppo_batched.py --scheduler ragged` (`ppo_ragged.py`): the annealed KL
anchor to a frozen checkpoint that `ppo.py` already has (`anchor_kl.py`, `run_ppo_update`'s anchor term). Until now
the ragged trainer refused every `--teacher`. The PPO loss gains

    coef(step) * mean_over_minibatch( KL(anchor(. | s) || pi(. | s)) )   over the legal slots of s

with the anchor a frozen copy of the checkpoint (its own architecture from its sidecar, interface checked against
the run's by `anchor_kl.check_interface`). As in `ppo.py`, the teacher's log-probs are not stored per row at rollout
time: the update recomputes them with one no-grad forward of the frozen net, on each minibatch it already holds.
`run_ppo_update` is unchanged. The ragged loop now sets `UpdateBatch.teacher_coef_now` (also on the
`--learner-uploads` `DeferredUpdateBatch`) and `UpdateState.anchor_agent`.

- Schedule: `ppo_ragged.teacher_coef_at_step(step, total_timesteps, coef, decay_frac)` =
  `coef * max(0, 1 - (step / total) / decay_frac)`, where step is the global step before the rollout. It goes by
  step, as ragged `--anneal-lr` does, and equals `teacher_kickstart.teacher_coef_at` per iteration when every
  rollout has B rows. After `--resume` the schedule continues from the restored step (`teacher`, `teacher_coef` and
  `teacher_decay_frac` are already in `resume.SCHEDULE_ARGS`). With coef at 0 (or during critic warm-up) the anchor
  does not run.
- Rows: the anchor runs on the same minibatch rows as the policy loss, so the rows that `--adv-filter-quantile` /
  `--adv-filter-min` drop are dropped from the anchor term too. Padding rows (`--ragged-update-rows`) never enter a
  minibatch.
- `--async-update`: the anchor forward runs in the learner thread, inside its MPS `DeviceTurn` (between the
  minibatch `yield_()` calls). It draws no random numbers. Its construction draws from torch's CPU generator, which is
  saved and restored around `load_anchor`, so the run's RNG streams are the same as without the anchor.
- Logged: `losses/anchor_kl` (from `run_ppo_update`, as in ppo.py), `charts/teacher_coef`, and
  `anchor_kl=... teacher_coef=...` before `wait_s` on the `[RAGGED]` line. Sidecar: `training_teacher`
  `{"mode": "checkpoint", "path", "coef", "decay_frac", "loss": "anchor_kl_v1"}` (same as ppo.py, informational).
- Contract: unchanged. The anchor is used in training only: it changes neither what a checkpoint sees nor what it
  does at inference.
- `--teacher-floor F` (ppo_batched, ragged; CHANGELOG 227; default 0 = unchanged): the coefficient decays as above but
  never below min(F, `--teacher-coef`); recorded as `training_teacher.floor`. Refused without `--teacher` and under
  lockstep. The league launcher passes it to main only: `launch_league.py --main-teacher --main-teacher-floor F`.
- Still refused under ragged: the env-side kickstart teacher (`--teacher lookahead_visible` / combat search).
- Off (no `--teacher`): nothing on the code path changes (`anchor_agent` None, `teacher_coef_now` 0.0 as before; the
  `[RAGGED]` line is unchanged).
- Tests: `tools/tests/test_ragged_anchor.py` (no JVM). Covers the schedule against the per-iteration one and
  resume, build_args accepting / refusing, coef 0 bitwise equal to no anchor on the CSR update, KL 0 for
  anchor == policy before any step, and the anchor seeing exactly the adv-filtered rows every epoch.
- Smoke (diagnostic, not a result): small config on MPS with B_250k as both `--init-from` and anchor
  (`POLYVISION_POLYBOTS_MONUMENTS=1`, `--shards 2 --slots 64 --rows-per-rollout 512`, vec kernels,
  `--async-update` threaded with DeviceTurn, adv filter 0.75 / 0.01, `--learner-uploads`, `--teacher-coef 0.5
  --teacher-decay-frac 0.5`, 1536 steps). The coefficient followed the schedule: 0.5000 at step 0, 0.1348 at 561,
  0 at 1116. anchor_kl was 0.0116 / 0.0109, a mean over every minibatch of the epochs, so not the KL before the
  first step, which the unit test pins to 0. `--resume` to 3900 steps with decay_frac 1.0 restarted at step 3383
  with coef 0.0663 = 0.5 * (1 - 3383 / 3900).
