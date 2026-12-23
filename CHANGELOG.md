# Changelog

All notable changes to this project are documented in this file.

## [Phase2-League_Pool_History-231] - (2026-12-23)

**AlphaStar historical players for the league roles; variance PFSP for the league exploiter**

Why: in stage 2 of allfeat_v1 (diagnostic, live training numbers) main's Elo stayed flat (about 530-560) for 1.5M
steps while both exploiters' frozen copies beat it (main scores 0.19 against mexp_c0 and lexp_c0). Main's "own
history" was every `model_checkpoint_*` in its run folder (89 by 2.1M, written every 25k steps): ~13 of them (after
the MIX_MAX_SELF=8 cap) sat in the PFSP pool next to the 8 published `pool/main_*` copies of the same agent, so the
two exploiter snapshots were 2 of ~25 members. AlphaStar's Historical players are only the snapshots each agent
publishes. The league exploiter, with squared PFSP at power 4, spent 68% of its games against the champion, which it
beats 9% of the time.

What (both opt-in, default off; `combat_selfplay.CombatLeague`):
- `POLYVISION_COMBAT_LEAGUE_HISTORY=pool` (needs `POLYVISION_LEAGUE_ROLE` and `POLYVISION_LEAGUE_ROOT`): a role's own
  history is the ANCESTOR plus its published snapshots `<root>/pool/<prefix>_*.cleanrl_model` (main_*, mexp_c*,
  lexp_c*, ordered by the step / cycle in the name) instead of its SELF_DIR checkpoints. This feeds the PFSP pool,
  main's forgetting check (verification) and the self-play curriculum; `latest` still comes from SELF_DIR. With
  MIX_MAX_SELF the own snapshots the cap drops are also kept out of the GLOB part of the pool (pool/* matches them).
- `POLYVISION_LEAGUE_EXPLOITER_PFSP_WEIGHTING=squared|variance|linear`: the league exploiter's PFSP weighting
  (default squared, unchanged). Other roles ignore it, so it can go through `launch_league.py --set-env`.
- Nothing changes what a checkpoint sees or does (matchmaking only): no contract bump.

Use (stage 2b of allfeat_v1): `--set-env POLYVISION_COMBAT_LEAGUE_HISTORY=pool --set-env
POLYVISION_LEAGUE_EXPLOITER_PFSP_WEIGHTING=variance`, with `POLYVISION_COMBAT_LEAGUE_PFSP_POWER=2` (AlphaStar) and
`POLYVISION_COMBAT_LEAGUE_MIX_MAX_SELF=0` (AlphaStar keeps every historical player).

Tests: `tools/tests/test_league_history_pool.py` (default unchanged, main / exploiter history from the pool, cap not
undone by the GLOB, verification over pool history, errors, prefixes equal league_roles', the weighting read only by
the league exploiter and playing an unbeatable bot less).

## [Fix-Batched_Flag_Abbrev-230] - (2026-12-21)

**`--teacher` no longer read as `--teacher-floor`**

Why: ppo_batched splits its own flags from the trainer's with `parse_known_args`, and argparse matches prefixes by
default. Once CHANGELOG 227 added `--teacher-floor`, the trainer's `--teacher checkpoint:PATH` became an abbreviation
of it ("invalid float value"). Every `--teacher` run through ppo_batched failed to start, and the resume loop
restarted it again and again.

What: the batched parser is built with `allow_abbrev=False`, so only exact batched flags are taken and everything else
passes to the trainer unchanged. No behaviour change for exact flags; no contract change. Test:
test_ragged_anchor `test_teacher_floor_flag` (`--teacher` passes through with and without `--teacher-floor`).

## [Phase2-Elo_Per_Wall_Hour-229] - (2026-12-21)

**Elo change per wall-clock hour**

Why: the live Elo charts (CHANGELOG 223) plot `elo/estimate` against `time/wall_hours`, but how fast the model is
improving had to be read off the slope by eye.

What (opt-in, default off; `combat_metrics.EloRate`, wired in ppo_ragged):
- `POLYVISION_ELO_RATE_HOURS=H` (H > 0): after every Elo update the trainer records (`time/wall_hours`,
  `elo/estimate`) and logs `elo/per_hour`, the least-squares slope of the estimate over the last H wall hours (needs at
  least 3 samples spanning max(0.25, H/4) hours), `elo/per_hour_since_start` ((latest - first estimate) / the hours
  between them, from 0.25 h) and `elo/change_since_start`. All are under `elo/`, so the live wall-clock run gets them.
- The samples are saved in `<run dir>/elo_rate.json` (atomic) and reloaded on `--resume`; wall hours already survive a
  resume (`WallClock`), so the rate continues across crash-restarts. A clock that goes backwards (a lost
  `wall_clock.json`) starts the samples over. When an exploiter's weights reset after a publish and its Elo windows are
  emptied (CHANGELOG 228), the rate starts over too.
- `launch_league.py --elo-v2` sets `POLYVISION_ELO_RATE_HOURS=2`.
- Diagnostic: the estimate is a windowed MLE over sampled training games, so the rate inherits its window lag.

Tests: `tools/tests/test_elo_tracker.py` (off by default, slope over the window, since-start rate, pruning, clock
reset, save/load), `tools/tests/test_league_extensions.py` (`--elo-v2` sets it).

## [Phase2-Elo_Snapshot_Anchors-228] - (2026-12-20)

**Training Elo that updates often: rated pool snapshots as anchors, a step-bounded window, intervals and splits**

Why: in the league the training Elo scored only games against the champion (`POLYVISION_ELO_ANCHORS=
champion_polybots=1000`), about 1% of games, so its 300-game window spanned ~1M steps and `elo/estimate` was flat and
stale; the main exploiter, which never plays the champion, had no estimate at all.

What (all opt-in, default off; `combat_metrics.EloTracker`, wired in ppo_ragged):
- `POLYVISION_ELO_SNAPSHOT_ANCHORS=1`: when a role publishes a pool snapshot (main's `main_<step>`, the exploiters'
  `mexp_c<k>` / `lexp_c<k>`) it writes `<pool>/<stem>.elo.json` with its current `elo/estimate` (`publish_rating`;
  only with at least `POLYVISION_ELO_SNAPSHOT_MIN_GAMES` = 20 games in the window; temporary file + `os.replace`, one
  writer per sidecar, so no lock). Games against a snapshot with a sidecar (combat_selfplay labels pool files
  `pool/<stem>`) are then games against an anchor at that frozen rating, each snapshot with its own 300-game window;
  sidecars are rescanned every `POLYVISION_ELO_SNAPSHOT_RELOAD` (10) rollouts. For main, `self/model_checkpoint_<N>`
  (its own checkpoint, which PFSP and verification pick far more often than the pool copy) counts as `pool/main_<N>`
  when that snapshot is rated (`EloTracker(self_alias="main")`, `snapshot_stem`). Never anchors: `self/latest` (the
  role's own current weights), `main/latest` (main's live weights), the exploiters' `self/*` run checkpoints, unrated
  snapshots. The fixed `POLYVISION_ELO_ANCHORS` stay the scale (and win a name clash). Prior: each fixed anchor keeps
  its one virtual draw, while all snapshots share one virtual draw split evenly (`_elo_rows(fixed_ratings=...)`, used
  by the estimate, its interval, the per-tribe estimates and `publish_rating`); a prior per snapshot would grow with
  the pool and pull the estimate toward the snapshots (60 snapshots at 1100 with 2 games each: 1226 instead of 1300),
  and that shrunken value would be frozen into the next sidecar. When an exploiter's weights reset after a publish,
  its windows are emptied (`EloTracker.reset_windows`, then `elo_window.json` is saved), so the next snapshot's rating
  holds only the new agent's games. Pool folder: `POLYVISION_ELO_SNAPSHOT_DIR`,
  else the league role's `<root>/pool`. The per-tribe windows include the snapshot games when this is on. New
  scalars: `elo/games_snapshots`, `elo/snapshots_rated`, `elo/estimate_fixed_only` (the old fixed-anchor estimate on
  the same window).
- `POLYVISION_ELO_WINDOW_STEPS=K`: each game carries its global step; games more than K steps behind the newest leave
  every window (fixed, snapshot, per-tribe); the maxlen caps stay. Logs `elo/window_oldest_step`.
- `POLYVISION_ELO_DETAIL=1`: `elo/ci95_low` / `elo/ci95_high` (estimate +- 1.96 / sqrt(Fisher information), sum over
  anchors of (n + prior) p (1 - p) (ln10/400)^2, `combat_metrics.elo_fit`); `elo/win_rate_<a>`, `elo/timeout_rate_<a>`,
  `elo/loss_rate_<a>` beside the 0.5-scored `elo/score_<a>`; over the fixed-anchor games `elo_split/<name>` (at least
  20 games) and `elo_split_games/<name>` for `size<N>` (`polybots_board_size`, any-size runs only), `seat<N>`
  (`polybots_learner_seat`) and `oumaji` / `non_oumaji` (`polybots_learner_tribe` 10). The W&B live run (CHANGELOG
  223) also takes `elo_split*`.
- `elo_window.json` carries the steps, game details and snapshot games in new keys beside the old ones (an older
  reader still loads it). Older files load with every game dated at the resume step (`load(path, step=start_step)`),
  so under a step window they leave it K steps after the resume; a saved step past the resume step is clamped to it.
- Launcher: `launch_league.py --elo-v2 [--elo-window-steps K]` (default 200000) sets the three variables for every
  role. docs/league-stage2.md uses it.
- `tools/league_backfill_elo.py --pool <root>/pool --run ROLE=RUN_DIR [--history ROLE=FILE.csv|.jsonl]
  [--tolerance 50000] [--overwrite] [--dry-run]`: rates snapshots published before from the role's logged
  `elo/estimate` (TensorBoard events in its run folder, every resume merged) at the step nearest the snapshot's
  (sidecar `league_published.step`, else `main_<step>`), only within the tolerance. Not run against a live league.

Contract: unchanged (logging only; no observation, action, reward or checkpoint change). Phase 1 untouched.
Tests: tools/tests/test_elo_tracker.py (snapshot labels incl. main's self checkpoints, sidecar read/write incl.
concurrent writers, latest and unrated excluded, rescans, the shared snapshot prior (many lightly played snapshots stay
near the one-anchor estimate; without snapshots the fit is unchanged), reset_windows, snapshot-only role, step window incl. snapshot and tribe windows, Fisher CI, rates, splits,
save/load incl. old files), tools/tests/test_league_backfill_elo.py, tools/tests/test_league_extensions.py
`LauncherEloV2Test`.

## [Phase2-Stage2_Restart_Knobs-227] - (2026-12-20)

**Stage-2 restart knobs: timeout = loss, a teacher floor, the shaping scale kept across size-curriculum resizes**

Why: a stage-2 restart of league allfeat_v1's main wants a timeout to cost as much as a loss (the league's reward has
loss -15, timeout -10, so a 20-turn stall is cheaper than fighting), an anchor-KL teacher that fades but never fully
lets go, and the shaping faded with `--shaping-scale-schedule`. The weight check (`loss < timeout < win`) refused
`POLYVISION_COMBAT_REWARD_TIMEOUT=-15`, and `--teacher-coef` always decayed to 0.

What (all opt-in, default off):
- `POLYVISION_COMBAT_REWARD_TIMEOUT_AS_LOSS=1` (register_env `_load_combat_reward_weights`, so every combat path incl.
  the polybots env workers): a timeout pays the `loss` weight (it replaces any `_TIMEOUT`); the only way timeout may
  equal loss (an explicit equal `_TIMEOUT` is still refused). Not a weight (not in the weights dict, never scaled).
  In a league: `launch_league.py --set-env POLYVISION_COMBAT_REWARD_TIMEOUT_AS_LOSS=1` (every role; the exploiters'
  outcome-only reward then also scores a timeout as a loss). Games of more than two seats still pay the placement
  reward plus the timeout weight, so there a timeout now adds the loss weight to the placement.
- `ppo_batched --teacher-floor F` (ragged, with `--teacher checkpoint:PATH`; `ppo_ragged.teacher_coef_at_step(...,
  floor)`): the coefficient decays as before but never below min(F, `--teacher-coef`); recorded as
  `training_teacher.floor` (key only when F > 0). Refused without `--teacher` and under lockstep. Launcher:
  `launch_league.py --main-teacher-floor F` (main only; needs `--main-teacher`; default 0).
- Fix (`--shaping-scale-schedule`, CHANGELOG 159, with `--size-curriculum`): a shard resized by the size curriculum
  rebuilt its slot envs at scale 1.0 while the trainer re-sends the scale only when it changes, so a resized shard
  trained at full shaping until the scale next moved (on the schedule's flat parts, never). `_resize_shard` now
  carries the old slots' scale over. Without a schedule the scale is 1.0 and nothing is sent (unchanged). Otherwise
  the schedule already works in a league: given after `--` it reaches every role, and the exploiters' shaping is
  already 0 (`OUTCOME_ONLY_REWARD_ENV`), so it only acts on main.
- docs/league-stage2.md: the stage-2 command for allfeat_v1 main and its untested risks.

Contract: unchanged (training only; no observation, action or checkpoint change). Phase 1 untouched.
Tests: tools/tests/test_combat_reward_shaping.py `test_timeout_as_loss`, tools/tests/test_ragged_anchor.py
(`test_teacher_floor`, `test_teacher_floor_flag`), tools/tests/test_shaping_schedule.py
`test_resized_shard_keeps_the_scale`, tools/tests/test_league_extensions.py `LauncherStage2KnobsTest` (floor on
main only, the variable reaches every role's environment and its reward weights).

## [Phase2-Size_Curriculum_Resume-226] - (2026-12-20)

**A --resume continues the size curriculum instead of restarting it from the first split**

Why: `CurriculumDriver` wrote `<run dir>/size_curriculum.json` after every rollout, but nothing read it back: every
trainer --resume rebuilt `SizeCurriculum` from scratch (zero debt, the first split, empty recent scores, every shard
needing `GAMES_PER_SLOT` games before it may move). The league's resume loop restarts often, so each restart put the
shards back on the heaviest sizes and the big maps got about 2% of the games instead of their configured share.

What (pol_env/Tribes/py/size_curriculum.py, py_rl/cleanrl/cleanrl/ppo_ragged.py):
- The state file is now written atomically (temporary name, then `os.replace`), so a crash mid-write never leaves a
  torn file. It also records `shards` and the raw recent scores per size (`recent`; the window's newest games).
- `SizeCurriculum.load_state` restores the deficit debt, periods, resizes, realised counts (`slot_rollouts`) and the
  recent scores; `restore` also returns the saved per-shard sizes, which `build_scheduler_with_curriculum(...,
  restore_dir=)` uses as the shards' first sizes. The per-shard game counts are not restored (a resumed shard starts
  new games, so the progress gate starts again; the debt carries what was owed).
- `ppo_ragged` passes the run folder as `restore_dir` only on `--resume` (`build_scheduler(...,
  curriculum_restore_dir=)`).
- Fallback: a missing or unreadable file, or one that does not fit (other mode, sizes or shard count, shard sizes
  outside the mix, bad shapes or values) prints one `[SIZE_CURRICULUM] resume:` line and starts from the first split,
  exactly as before, with the curriculum untouched. A file from before this change (no `recent` / `shards`) restores
  everything but the recent scores.

Why no flag: restoring is the intended behaviour of a resume (it continues a run, and every other piece of trainer
state is already restored); the old restart was a known limitation (CHANGELOG 213 "Honest costs"), not a setting
anyone relied on. Without `--resume` nothing is read and the first split, schedule and random stream are identical
(the file only gains two keys and an atomic write). The file is written after every rollout, so it can be a few
rollouts ahead of the checkpoint resumed from; it is a schedule, not learned state, so that only means the schedule
continues from where the crashed process left it. Contract: unchanged (only sizes of the mix are assigned, as
before). Phase 1 untouched.
Tests: tools/tests/test_size_curriculum.py `ResumeTest` (atomic write leaves no temporary, round trip restores debt,
counts, recent scores and shard sizes and plans what the uninterrupted run would, missing / torn / mismatched /
older files, the build hook restores only with `restore_dir`).

## [Phase2-PFSP_State_And_Own_Cap-225] - (2026-12-20)

**The PFSP win-rate table survives a --resume; the league mix's PFSP pool can cap its own snapshots**

Why: the league's PFSP table (CombatLeague.stats, one per shard process) lived only in memory, so every resume of a
role (the resume loop restarts often) started PFSP from 0.5 against every member: the strongest opponents were no
longer favoured until each was replayed. And with a mix the PFSP pool holds every own checkpoint, uncapped: with
--save 25,000 a long run has hundreds, most of them near-identical old weights that dilute PFSP.

What (both opt-in, default off; no champion share is added):
- `POLYVISION_COMBAT_LEAGUE_PFSP_STATE=<folder>` (`combat_selfplay.PfspStatePersistence`): every table owner writes
  `<folder>/pfsp_<key>.json` after every `POLYVISION_COMBAT_LEAGUE_PFSP_STATE_EVERY` (default 50) results it records
  (temporary name, then `os.replace`). The key is `shard<slot offset>` in the ragged trainer
  (`scheduler.set_pfsp_state_keys`, called by `build_ragged_machine`): one file per shard, since the slot leagues
  of a shard share one table (`share_stats` now also shares the persistence object; a shard rebuilt by the size
  curriculum keeps its offset and its table); a slot's own table (no mix, no role, no SHARE) gets `shard<offset+k>`;
  `worker` when nothing names it (legacy env workers then share one file, the last writer's). On start, lazily
  before the first pick or result, the table is the average over every `pfsp_*.json` in the folder (the shards'
  tables estimate the same win rates, and this works when the shard count changes), with games and wins halved.
  Files of an earlier shard layout stay and keep being averaged in (delete the folder to start over). Read / write
  errors print once and never stop a worker. A relative folder is taken inside the run folder:
  `ppo_ragged` calls `resolve_pfsp_state_dir(run_dir)` before it builds the shards (a --resume reuses the run
  folder). The 'latest' / target windows are not saved.
- `tools/batched/launch_league.py --pfsp-persist`: `POLYVISION_COMBAT_LEAGUE_PFSP_STATE=pfsp_state` for every role,
  so `<role run folder>/pfsp_state/`.
- `POLYVISION_COMBAT_LEAGUE_MIX_MAX_SELF=N` (with a mix or a role): `mix_candidates` keeps, of the own history
  (ANCESTOR, then own checkpoints by step), the newest N, those of age 2N, 4N, 8N, ... (snapshots back from the
  newest, age 0) and the oldest (the ANCESTOR when set): `cap_own_history`, e.g. N=4 of 20 keeps ages 0-3, 8, 16
  and 19. GLOB snapshots and fixed bots are untouched; verification, the curriculum and the self-play fallback still
  use the whole own history; `stats` keeps every member's results. Unset / 0: every own snapshot (unchanged).

Flags: the three variables above and `--pfsp-persist`, all off by default (no variable set: no file is read or
written, and the pool and random stream are unchanged). Contract: unchanged (matchmaking only; no observation, action
or checkpoint change). Phase 1 untouched.
Tests: tools/tests/test_league_pfsp_state.py (cap_own_history's choice, the capped pool with verification uncapped,
off by default, periodic atomic writes, averaged and halved reload loaded once, one file per shared shard table and
one per unshared slot, broken / other-version files skipped, the relative folder, the launcher flag).

## [Phase2-Refused_Start_Recovery-224] - (2026-12-20)

**A refused game no longer crashes reset; an opt-in clamp keeps the scaled engine action limit inside the engine's range**

Why: the main learner crash-restarted on games of 3 seats with `polybots game did not start for the learner:
configuration outside the environment's scope`. Probing the installed engine_fast build: it refuses every game whose
action limit is above 10,000 (any side, any seat count; 10,000 plays). With POLYVISION_SCALE_EPISODE_CAPS the
per-game limit is ACTION_LIMIT x area x seats/2 x turns/horizon, e.g. 3000 x 256/121 x 1.5 x 29/20 = 13,800 for 3
seats on 16x16 with POLYVISION_GAME_TURNS=side, so every such game was refused. Reset already redrew the whole
configuration on a refusal (map seed; then the map preset, the tribes or league pairing pick, and from
`seat_rng(map_seed)` the seat count, the learner's seat and the extra tribes), but only 5 times: in a seat mix where
every 3+ seat game is refused, 5 refusals in a row happen often enough to kill a long run.

What:
- `POLYVISION_ENGINE_ACTION_LIMIT_CLAMP=1` (opt-in, default off): `map_scaling.game_action_limit` clamps the scaled
  limit to `ENGINE_ACTION_LIMIT_MAX = 10000` (only with POLYVISION_SCALE_EPISODE_CAPS; without it the configured
  limit is passed as before). Those games then play, with an engine action limit of 10,000 (shorter than the scaled
  cap intended, so more of them end as timeouts).
- `PolybotsCombatEnv.RESET_ATTEMPTS` 5 -> 25, and a refused start goes through `_note_refused_start`: it counts the
  refusals per reason (`env.reset_refusals`) and prints one warning per reason per process (with the refused game's
  episode info) instead of a line per attempt. The final `RuntimeError` is unchanged. With `options["map_seed"]`
  (evaluation) there is still exactly one attempt. `SlotEnv.reset_gen` (the ragged trainer's path) mirrors it, and
  `slot_machine.ORACLE_SOURCE_SHA256["reset"]` is re-pinned (the L1 traces are unaffected: their games start on the
  first attempt).

The attempts and the warning are on by default: attempts 6-25 run only after 5 refusals in a row, where reset used to
raise, and a game that starts consumes exactly the same draws from the env's RNG as before (the redraw is the existing
per-attempt draw), so a run that did not crash plays the same configurations. The clamp is opt-in because it does
change a run that did not crash: wherever a start used to be refused and recovered on a later attempt (most refusals:
in league allfeat_v1, 207 of 343 refusals were first attempts and only 16 ended in a crash), the clamped game now
plays instead of a fresh draw, so the realised seat / size mix (3+ seat games on big boards appear) and the RNG stream
from that reset on differ; a run resumed with the clamp is not a continuation of its old game distribution. The
opponent pick (league snapshot, champion) is drawn before the attempts and is kept: it does not decide whether the
engine accepts the game.

Flags: `POLYVISION_ENGINE_ACTION_LIMIT_CLAMP` (default off; RESET_ATTEMPTS is a class constant). Contract: unchanged
(no observation, action or checkpoint change; with the clamp, games that used to be refused play with the clamped
limit).
Tests: tools/tests/test_polybots_env.py (a fake batch refusing the first 7 starts: 8 distinct configurations, the
first draw equal to a non-refusing env's, one warning; always refused: raises after RESET_ATTEMPTS; fixed map seed:
one attempt; opt-in real-engine check that 10,000 plays and 10,001 is refused), tools/tests/test_map_scaling.py (the
clamp only with the variable), pol_env/Tribes/py/tests/test_batched_slot_machine.py (re-pinned oracle; reset_gen shares the bound and the
refusal note).

## [Phase2-Wall_Clock_Elo-223] - (2026-12-19)

**Live wall-clock Elo on W&B, per-tribe Elo**

What: the ragged trainer logs `time/wall_hours` after every rollout: training hours summed over every process of the
run folder (`combat_metrics.WallClock`, saved in `<run dir>/wall_clock.json`, so `--resume` continues it; time with
no trainer running is not counted). With `POLYVISION_WANDB_LIVE=1` and `--track`, a second W&B run `<run name>-live`
(same group, id kept in `<run dir>/wandb_live_run_id.txt`) receives the Elo scalars, `time/wall_hours` and
`global_step` after every rollout at once, with `time/wall_hours` as its x-axis. The main run is unchanged: its rows
still wait for a checkpoint (CHANGELOG 166), which made its Elo chart move only every `--save` steps. The live run
uses W&B's own row counter as Step, so the steps a resume repeats are appended rather than dropped. A W&B failure
stops the live run, never the training. `EloTracker` also keeps a window per learner tribe (`polybots_learner_tribe`)
and, when more than one tribe plays, logs `elo_tribe/<tribe>` (at least 20 games in the window) and
`elo_tribe_games/<tribe>`; the windows are saved in `elo_window.json` (older files load without them).

Why: in a 12-tribe mix `elo/estimate` pools every tribe (the Oumaji collapse of the tribes12 run was invisible in it),
and it could only be watched with a checkpoint's delay, against environment steps rather than time.

Fix: with `--opponent-tribe-aux-coef`, ppo.py appended `+tribe_guess` unless the arch ended with it, so an arch with
the suffix in the middle (`spatial_resnet_any+tribe_guess+coord_planes_v1`, which agent_factory accepts) got it twice
and was refused at startup; the check (and the "needs --opponent-tribe-aux-coef" check, in ppo.py and ppo_ragged.py)
now looks at every suffix. Fix: with strategy z on (POLYVISION_STRATZ=1, which appends its 79 inputs after the
observation layout) the opponent-tribe guess found no layout for the observation, raised in every update, and with
`--fault-recovery` every batch was dropped; `tribe_guess.layout_for_dim` now also matches the size without z.

Launcher: `tools/batched/launch_league.py --set-env KEY=VALUE` (repeatable) sets a variable for every role after the
launcher's own. The launcher drops the calling shell's `POLYVISION_*` variables (the coach recipe), so the map flags
(CHANGELOG 205-210), POLYVISION_ALL_OPPONENT_VIEWS, POLYVISION_BATCHED_ANY_SIZE_VEC, the diversity bandwidth and
POLYVISION_WANDB_LIVE, which have no launcher flag, were silently off in a league launched with them exported.

Flags: POLYVISION_WANDB_LIVE (default off); launcher --set-env (default none). `time/wall_hours` and `elo_tribe/*` are new scalars only.
Contract: unchanged (logging only).
Tests: tools/tests/test_elo_tracker.py, tools/tests/test_wandb_track.py (W&B faked).

## [Phase2-Map_Scaled_Interface_Checks-222] - (2026-12-18)

**Map-scaled settings and all-opponent critics checked when a checkpoint's interface is taken (review fix)**

What: `polybots_env.use_checkpoint_interface` now treats the map-scaled settings that fold a suffix into the
environment version (POLYVISION_SCALE_EPISODE_CAPS, POLYVISION_UNCAPPED_CITIES, POLYVISION_RELATIVE_FEATURES,
POLYVISION_GAME_TURNS; CHANGELOG 205-210) like the full game and N players: one given on over a checkpoint without its
suffix is refused unless the caller lists it as growable (ppo.py --init-from lists all four), and a checkpoint with
`+game_turns_v1` needs POLYVISION_GAME_TURNS given, since the sidecar does not record its value (a warm start may drop
it). The ragged trainer's `--resume` now applies `check_all_opponent_views_source` as `--init-from` already did.

Why: a `--resume` (the Spot launcher restarts with a clean environment) restored the episode-caps, uncapped-cities and
relative-features flags from the version but silently dropped POLYVISION_GAME_TURNS and POLYVISION_ALL_OPPONENT_VIEWS,
so the run continued with another game length, or with a critic trained on every opponent's view now fed one, and its
next sidecar lost the suffix. Turning a map flag on at resume was likewise not refused. Evaluators were already safe
(the learner's version check rejects the mismatch), but only after the JVM started; they now stop at the interface
check.

Flags: none new; nothing changes with every flag off.
Contract: unchanged (no version string changes).
Tests: tools/tests/test_tribes12_flags_off_contracts.py (also pins the default networks' initial weights to the digests
6272e6de's code gives; the merged code was checked against that commit for bit-identical init, sampling, log-probs,
values and a two-epoch PPO update, and for bit-identical real-engine rollouts at 11x11, 16x16, non-any-size and
3 seats, diagnostic of the code only).

Test hygiene (no behaviour change): the digest test builds the default networks in a fresh interpreter, since
modules read `POLYVISION_*` at import time; `test_rules_version.py::RulesVersionWrapperTests` drops every `POLYVISION_*`
variable it does not set, because several earlier test modules leave `POLYVISION_COMBAT_MODE` / `PHASE` set (in the
combined suite the wrapper then asked for a two-player combat map pool).

## [Phase2-Tribes12_ML_Review_Fixes-221] - (2026-12-18)

**Review fixes: ML correctness of the tribes12 merge (factored scorer gradients, strategy-z bank, curriculum logging)**

**What.** Three fixes from an adversarial review of everything merged after 6272e6de (CHANGELOG 197-220):

- `+factored_scorer` (212): in the PPO update the head scores only the selected action's source group with
  autograd, which gives `log_prob(selected)` its exact gradient and nothing more. The anchor KL (`--teacher
  checkpoint:`) and the kickstart cross-entropy take the whole distribution (`return_distribution=True`) and
  differentiate every slot's log p, so they silently lost the within-group terms of every other source group: their
  values were exact, their gradients biased. `SpatialAnyAgent.get_action_and_value` now takes the exact path (every
  slot scored with autograd) whenever the distribution is returned. Cost: with a teacher or anchor loss the
  factored head's training memory grows with K again, as the plain scorer's does.
- Strategy z (215): under `POLYVISION_STRATZ_TURN=N` a game's statistic holds its counts at turn N, but the bank also
  took end-of-game counts (fingerprint vectors of any league file, this run's games without by-turn fields), so
  many targets asked for end-of-game roads / cities at turn N: the count half of `match` was about 0 for them and the
  z input mixed two scales. `load_bank(..., by_turn=)` keeps only targets of the run's kind (turn N with the setting,
  the game's end without it; hand-written statistics either way), `append_games` records `by_turn`, and
  `StratZRuntime` reads the kind from `POLYVISION_STRATZ_TURN`.
- Size curriculum (213): `initial()` counted the first split in `slot_rollouts` and the trainer's `plan()` before
  the first rollout counted it again, so `size_curriculum/realised_share/*` included a period that was never played.
  Logging only.

**Flags.** None new; every fix is inside an opt-in path (`+factored_scorer` with `--teacher`, `POLYVISION_STRATZ=1`,
`POLYVISION_SIZE_CURRICULUM`). With those off nothing changes.

**Contract.** Unchanged: no checkpoint sees or does anything different (the first fix changes gradients only).

**Tests.** `test_netobs.FactoredScorerTest.test_whole_distribution_losses_get_exact_gradients` (fails before the fix),
`test_strategy_z.BankTests.test_bank_keeps_only_targets_of_the_runs_count_kind`,
`test_size_curriculum.SchedulerTest.test_realised_counts_are_the_rollouts_played`.

## [Phase2-Tribes12_Merge-220] - (2026-12-17)

**The tribes12 builder branches merged together** (evaluator, fullgame, veckernel, league, mapsenv, netobs, sizecurr,
stratz, nplayers; CHANGELOG 197-219).

What: `spatial_resnet_any` takes any combination of its optional suffixes (`+nseat_value`, `+factored_scorer`,
`+coord_planes_v1`, `+stratz_v1`, `+seat_rank`, in any order; `agent_factory._make_policy`), and `--init-from` strips
and guards each of them (added: allowed; dropped: refused). The new constructor keywords (`factored_scorer`,
`coord_planes`, `strategy_z`, `seat_rank`) are keyword-only in practice and default off; each new module is built only
when asked, so the plain arch draws the same initial weights as before. `ragged_update_host` keeps both the stratz
observation augmentation and the seat-placement targets; the trainer sets up `--fault-recovery` (CHANGELOG 195) and
the stratz anchor strip one after the other. The launcher's `NEW_MODEL_KEYS` holds `size_curriculum`, `stratz_coef`
and `stratz_turn`.

Batched vec kernels: under `POLYVISION_UNCAPPED_CITIES=1` (CHANGELOG 207) every slot takes the legacy observation path
(`wiring.wrapper_eligible`), as the full game already does: the vec kernels (CHANGELOG 199) were certified on the
9-city cap only, and nobody has checked them for parity with the uncapped translation. Unset: nothing changes.

League critic reset (`POLYVISION_LEAGUE_RESET_CRITIC`, CHANGELOG 202) with `+seat_rank` (CHANGELOG 216): `league_roles.is_value_head_key` also
counts `seat_rank_head.*`, since above two seats the value is that head's expected placement reward; without
`+seat_rank` the key set is unchanged.

Test hygiene (no behaviour change): `tools/tests/test_league_mix_batched.py` and
`pol_env/Tribes/py/tests/test_batched_snapshot.py::ExactRouteTest` no longer leave `POLYVISION_COMBAT_MODE` /
`POLYVISION_ENGINE` set for the modules collected after them (in the combined run the latter made
`test_rules_version` and `test_combat_h2h::LiveTiny` fail; both pass alone). The slot machine's oracle source hashes
for `_start_game` and `_play_opponent` are updated for CHANGELOG 205 / 208 (both additions are off by default).

Contract: no new suffix. Every suffix in the codebase is distinct and none is a substring of another (they are matched
with `in`). Tests: `tools/tests/test_merged_flags_compose.py` (CPU, no engine): suffix uniqueness; every map-scaled
env flag with any-size, N players and all-opponent views folds into one version string, before `+rules_`, and does so
idempotently; a network with every new head at once, 7 relative legal-feature columns and the z columns runs a forward pass
and one PPO update (seat-placement loss on), and the update stays finite and moves the new heads; the same without z under the
per-channel observation normaliser; with the flags off, no new module is built and the weights match a direct build bit for bit.

## [Phase2-All_Opponent_Views-219] - (2026-12-17)

**Every opponent on the training side (`POLYVISION_ALL_OPPONENT_VIEWS=1`)** (tribes12/nplayers)

- **What.** The engine's `Batch.other_views()` returns only the seat after the mover, so with 3-4 seats the reward's
  per-side state and the privileged critic's merged view described one opponent (REPORT §4.10 item 1).
  - `EngineGame` keeps each seat's last fetched own view (only with the flag and more than two seats);
    `other_turn()` attaches `extra_views` (every live seat other than the mover and the next seat, in turn order) and
    `seat_tribes`. A further view is **live** from `Batch.seat_views` when the engine has it, else **stale** (the
    seat's view at its last decision), and a stale view is patched with the learner's current view on every tile the
    learner has explored (`patch_stale_view`; explored tiles stay visible in Polytopia).
  - `merge_views` merges each further view after the next seat's and sets `reveal_seat_tribes`;
    `n_players.observation_block` then names every opponent slot's tribe in the privileged observation (met flags
    untouched). Nothing here reaches the actor's observation.
  - Reward state (`_combat_states` → `combat_states_from_seat_views`): the enemy side (tribe 1) is every opponent:
    units, cities and territory of all, kills summed, best opponent score. One opponent view: exactly
    `combat_states_from_views`. No hashed oracle method (`slot_machine.ORACLE_SOURCE_SHA256`) was changed.
  - Engine: polybots-engine 0.2.0 has no call for an arbitrary seat's view and its installed package was not
    modified. `docs/tribes-maps/engine-seat-views.md` specifies `Batch.seat_views(seats)` and gives the Rust patch
    (`view::write` for any seat, the function `other_view` already uses; no rule change, untested without a Rust
    build); the Python side uses it automatically when present (`EngineGame._live_seat_view`,
    `engine_batch._CachedBatch.seat_views`).
- **Flags.** `POLYVISION_ALL_OPPONENT_VIEWS=1` (default off; needs `POLYVISION_N_PLAYERS=1`). Two-seat games are
  unchanged with it on (no extra views, nothing kept), except that the privileged observation's slot 0 names the
  opponent's tribe (the tribe block already did).
- **Contract.** The privileged critic's version gains `+all_opp_views_v1`; a critic saved with it is refused by a run
  without the flag (`check_all_opponent_views_source`); a one-opponent critic may warm-start an all-opponent run.
  The actor's observation and the environment version are unchanged. The reward change is training-only.
- **Known limits.** Stale views are stale on tiles the learner never explored; kills of one opponent on another count
  as enemy kills (as before with the next seat); hidden units the learner's view does not show on explored tiles are
  dropped from a patched view.
- **Tests.** `AllOpponentViewsPureTest` (flag requirements and critic suffix, merge_views unchanged without the new
  attributes and filling from every opponent, reward state with a stale patched view, kills summed, best score,
  reveal only with the attribute) and `AllOpponentViewsEngineTest` (engine_fast, dev seeds 3-6: 3- and 4-seat games
  carry further views never naming the mover or the next seat; flag off and 2 seats keep nothing).

## [Phase2-Tribe_Guess_All_Slots-218] - (2026-12-17)

**Opponent-tribe guess on every opponent slot (`--opponent-tribe-aux-all-slots`)** (tribes12/nplayers)

- **What.** The guess head already ran per slot (`last_tribe_guess_slot_logits`) but only slot 0 was trained. With the
  flag, slots 1.. join the balanced pre/post-contact cross-entropy: label = the slot's tribe one-hot in the privileged
  observation's N-player slots, present where the policy observation has the slot, met from that slot's met flag.
  Without `POLYVISION_ALL_OPPONENT_VIEWS=1` only met seats have labels (post-contact only); with it every seat's
  tribe is revealed in the privileged slots (below), so pre-contact guesses train too. Slot 0's feedback into the
  trunk is unchanged. New logs `tribe_guess/acc_slots12_{pre,post}contact`, `steps_slots12_*`; slot 0's existing
  logs are unchanged.
- **Flags.** `--opponent-tribe-aux-all-slots` (default off: the slot-0 loss exactly as before), needs
  `--opponent-tribe-aux-coef > 0` and the N-player observation.
- **Contract.** None (training-only loss).
- **Tests.** `TribeGuessAllSlotsTest`: off equals the slot-0 loss bit for bit (slot logits ignored), on labels the
  right slots and sends gradient to slots 1..; refused without the N-player layout. Smoke: slot 1-2 accuracies logged.

## [Phase2-Seat_Heads_Privileged_Critic-217] - (2026-12-17)

**Seat heads trained under the privileged critic** (tribes12/nplayers)

- **What.** With `--privileged-critic`, the privileged critic's value replaces the policy's in GAE and the value loss,
  so the seat heads were neither used nor trained (REPORT §4.10 4b). The placement loss above does not go through the
  value loss: the heads train with any critic, and their predictions (win / ranking probabilities, expected placement
  reward) are logged. Under the privileged critic they remain auxiliary (representation learning + diagnostics); the
  baseline is the privileged critic, which now sees every opponent (below).
- **Flags / contract.** None beyond `--seat-placement-coef`.
- **Tests.** `SeatPlacementUpdateTest.test_privileged_critic_heads_frozen_without_and_trained_with_the_loss`: with a
  privileged critic the seat heads stay bit-identical at coefficient 0 and move at coefficient > 0.

## [Phase2-Seat_Placement_Loss-216] - (2026-12-17)

**Placement cross-entropy for the per-seat heads (`--seat-placement-coef`, arch suffix `+seat_rank`)** (tribes12/nplayers)

- **What.** The per-seat heads of `spatial_resnet_any` now get their own supervised target: the game's final ranking
  (vector-valued multiplayer AlphaZero, Petosa & Balch 2019). New `py_rl/cleanrl/cleanrl/seat_placement.py`.
  - `+nseat_value` (win head, one logit per seat): cross-entropy to the first-place marginal (one-hot on the winner;
    uniform over the seats tied for first, e.g. every survivor of a timeout).
  - New `+seat_rank` (ranking head, `seat_rank_head`, 4 seats x 4 places, softmax over places, last layer std 0.01):
    per present seat, cross-entropy to its final place; m seats tied at mean place q share places
    q-(m-1)/2 .. q+(m-1)/2 at 1/m each. With more than two seats the baseline becomes our seat's expected placement
    reward `sum_p P_0(p) r_n(p)` (exact for the linear placement reward; `2 p_0 - 1` ignored 2nd vs 3rd);
    two seats keep econ11's critic bit for bit. `seat_expected_rewards()` gives the whole vector value.
  - Labels: the env writes every seat's place by offset into the end info (`polybots_place_off0..3`, with
    `POLYVISION_N_PLAYERS=1`; info only). `ragged_update_host` gives each rollout row its own game's places (the k-th
    game-ending row of a slot takes that slot's k-th final info, earlier rows of the game too); rows of games still
    running at the rollout's end, padding rows and a slot whose counts disagree stay unlabelled (NaN) and are left out.
    A Monte-Carlo target: nothing is bootstrapped. Without the N-player keys a final info is read as a 2-seat game
    from `combat_outcome`.
  - The loss is added as `C * (CE_win + CE_rank)`, read right after the minibatch forward, skipped in the critic
    warm-up. Logged: `seat_placement/ce_win`, `ce_rank`, `win_acc`, `rank0_acc`, `brier_win0`, `exp_reward0_err`,
    `rows_labelled_frac` (the accuracies are trivially 1 when every seat ties, as in short timeout games).
- **Why.** The head learned only through the PPO value loss on V = 2p_0 - 1 (bounded, regressed onto returns in
  reward units) and not at all under `--privileged-critic` (REPORT §4.10 item 4).
- **Flags.** `--seat-placement-coef C` (default 0: off, nothing runs; ragged trainer only, ppo.py refuses it; needs
  `+nseat_value` and/or `+seat_rank`). `+seat_rank` is opt-in; it is built after every other parameter, so the rest
  of the network draws the same initial values as without it. `init_from`: may be added (fresh head), never dropped.
- **Contract.** `+seat_rank` is a network_arch suffix recorded in the sidecar (a checkpoint with it is rejected by a
  network without it). No environment-version change: the actor's observation is unchanged.
- **Scale caveat (unchanged).** Without the privileged critic, a seat-head baseline in [-1, 1] still regresses onto
  returns in reward units; use the privileged critic (usual) or `--norm-returns`.
- **Tests.** `tools/tests/test_nplayers_seat_heads.py`: labels and tie targets, row labelling (several games per
  slot, open game, mismatch), the ragged host's labels and padding, end-info places by offset, `+seat_rank`
  parameters equal to `+nseat_value`'s for the same seed and 2-seat values bit-identical, the expected-reward value,
  factory / init_from, coefficient 0 bit-identical with or without labels, coefficient > 0 trains the heads.
  Smoke (diagnostic): ragged CPU run, 3-4 seats, 4-turn games, 669 steps, privileged critic + all-opponent views +
  all-slot tribe guess: losses finite, 59-80% rows labelled per rollout.

## [Phase2-Strategy_Z-215] - (2026-12-17)

**Strategy-target z conditioning (stratz_v1)** (tribes12/stratz)

AlphaStar-style strategy targets, built only from our own games (no human data). Everything is opt-in. With
`POLYVISION_STRATZ` unset, every stream, info dict, fingerprint file, update input and checkpoint is as before.

**What z is.** Each game gets a statistic z:
- the first 3 techs researched, in order;
- our roads (in territory), giants and cities when the learner's turn N starts. N comes from
  `POLYVISION_STRATZ_TURN`, which the env reads. Without it, the game's end counts are used.

**How z is sampled.** Each game draws its z when its first decision is taken, using the trainer's own RNG (the global
streams are untouched):
- with probability `POLYVISION_STRATZ_FREE_PROB` (0.25), the free z (all zeros);
- otherwise a uniform draw from a bank of games scored >= `POLYVISION_STRATZ_BANK_MIN_SCORE` (0.5).

**Where the bank comes from.** Games are read from:
- league fingerprint files (the default when a league role is set: `<root>/fingerprints/*.jsonl`; old rows are
  decoded from their fingerprint vector);
- hand-written bank rows (`{"techs": [...], "roads", "giants", "cities"}`);
- this run's own finished games (`<run>/stratz/games.jsonl`).

`POLYVISION_STRATZ_SOURCES` overrides the globs. The bank reloads every `POLYVISION_STRATZ_RELOAD` (10) rollouts.

**The vector (79 values).** `[active | 3 x 25 tech one-hots (league_roles.FP_TECHS) | roads/10 | giants/2 | cities/5]`.
A tech outside FP_TECHS (a raw id) has no column.

**The network.** `spatial_resnet_any+stratz_v1` (canonical order `spatial_resnet_any[+nseat_value]+stratz_v1+tribe_guess`)
adds a zero-initialised `Linear(79 -> 64, bias=False)`, `stratz_input`, to the scalar branch's first layer. ppo_ragged
appends z after each observation row in three places:
- rollout forwards (`StratZRowPolicy`);
- update inputs and bootstrap rows (`ragged_update_host`);
- `UpdateState.obs_shape`, which grows to match.

The env observation, `observation_dim` and the environment contract are unchanged. The agent recognises the z
columns by the observation width. So evaluators, the arena bot and league opponents, which feed the env observation
alone, play the free z, and that adds exactly 0. A `--teacher` anchor gets the rows without z
(`strategy_z.stripped_anchor`, which keeps its boost groups).

**Pseudo-reward.** `POLYVISION_STRATZ_COEF` (default 0: conditioning only) times match(game, z) is added to the
game's last learner row before GAE. It is paid only for an active z, and only when the game's score >=
`POLYVISION_STRATZ_GATE` (0.5: not lost), mirroring the novelty gate. match is in [0, 1]:
- 0.5 x (1 - Levenshtein(our first 3 techs, z's) / len(z's techs));
- plus 0.5 x the mean over roads / giants / cities of max(0, 1 - |diff| / tol), with tol = 5 / 2 / 3.

TensorBoard logs `stratz/games_paid`, `bonus_sum`, `match_mean` (over active-z games), `active_games` and
`bank_size`.

**Contract.** The arch suffix `+stratz_v1` (sidecar `strategy_z`: version, dim, coef, gate, free share, sources).
Code without this change rejects the checkpoint as an unknown `spatial_resnet_any` suffix rather than
mis-evaluating it. `--init-from` may add `+stratz_v1` (the z layer stays at zero, listed as fresh, so it joins
`--new-param-lr-mult`'s group) but never drop it.

**Env and league.**
- New info-only fields `league_fp_byturn_{roads,giants,cities,turn}` appear only with `POLYVISION_STRATZ_TURN > 0`
  and the league fingerprint on. They are written from `_fingerprint_action` / `_fingerprint_info`, which are not
  pinned SlotEnv oracle methods; the pins are unchanged.
- `league_roles.append_fingerprints` adds a `stratz` key only when those fields are present, so the file is
  byte-identical otherwise.

**Launcher.** `launch_league.py --stratz-coef C [--stratz-turn N]` (needs `--arch ...+stratz_v1`):
- every role gets `POLYVISION_STRATZ=1`, `POLYVISION_STRATZ_TURN=N` (default 10) and the fingerprint;
- main gets coef C and the 0.25 free share;
- the exploiters get coef 0 and free share 1, so they always play the free z, as AlphaStar's exploiters are not
  conditioned.

Without the flag the commands are unchanged.

**Checks.** `POLYVISION_STRATZ=1` and `+stratz_v1` must go together. It requires spatial_resnet_any, refuses
`--norm-obs`, and needs `POLYVISION_LEAGUE_FINGERPRINT=1` or a league role (for the tech order).

**Limits.**
- The privileged critic does not see z, so the critic estimates the value of a z-dependent reward without knowing
  z.
- No training run or evaluation has been made with it.

**Tests.** `tools/tests/test_strategy_z.py` (23) covers:
- warm-start equality bit for bit (atol 0) from `spatial_resnet_any+nseat_value` by `--init-from`, with no z, zero z,
  random z and a real z;
- with a trained z layer: no z or zero z still equals the plain network, a real z changes it, and the gradient
  reaches the z layer;
- any-size width detection at 11 and 16;
- the statistic, vector, Levenshtein, match and gate (a loss and the free z pay 0);
- the bank formats and score filter, and the fingerprint file byte-identical without the turn setting;
- the runtime (one z per game, free share, global RNGs untouched, update / bootstrap rows, prune, the reward on each
  game's last row, the slot skipped on mismatched counts);
- `ragged_update_host` gaining z only with the runtime (every other input equal);
- the env hooks recording only with the turn set;
- the trainer checks, the anchor strip and the launcher flags.

Existing suites give the same pass/fail set as the base commit 6272e6de: 17 related files, with the compiled Tribes
classes linked in; the one remaining failure, `test_league_snapshot_plays_the_opponent_seat`, also fails on the base.

**Smoke (CPU, diagnostic).** ppo_batched `--scheduler ragged`, 8 slots, 4 iterations, 4-turn games, from scratch,
seed 1000001:
- With `spatial_resnet_any+stratz_v1`, a 2-row hand bank and coef 1, it ran end to end with `recompute_max=0` on
  every update, which shows the rollout and the update fed the same z.
- 5-12 active-z games were paid per rollout, with mean match about 0.53. The bank grew from this run's own games.
- The sidecar carries `strategy_z`, `observation_dim` stays 22423, and `stratz_input` moved off zero.
- With the flags off, the same run on this branch and on 6272e6de gave bit-identical checkpoints, and sidecars equal
  except the wall-clock fields.

## [Phase2-Coord_Planes-214] - (2026-12-17)

**Optional coordinate planes for `spatial_resnet_any` (`--network-arch spatial_resnet_any+coord_planes_v1`)** (tribes12/sizecurr)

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

## [Phase2-Size_Curriculum-213] - (2026-12-17)

**Size curriculum and time-shared shard sizes (`POLYVISION_SIZE_CURRICULUM=rotate|weak`)** (tribes12/sizecurr)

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
- `--resume` restarts the curriculum from the configured mix; its state is logged, not checkpointed. (Fixed in CHANGELOG 226: a --resume restores it from `size_curriculum.json`.)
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

## [Phase2-Factored_Scorer-212] - (2026-12-17)

**Factorised "pick the source, then its action" scorer (`--network-arch spatial_resnet_any+factored_scorer`)** (tribes12/netobs)

The per-action scorer's chunking (CHANGELOG 183) bounds inference memory only. Under autograd, every chunk's
activations are kept for the backward pass, so PPO update memory grows with the legal-action count K (REPORT §2.9).
The opt-in suffix `+factored_scorer` adds a factorised head to `spatial_resnet_any`:

- log p(a) = log p(src(a)) + log p(a | src(a)). The source is the action's source tile. All tile-less actions share
  one "no tile" group.
- p(src) is a softmax over the row's source groups from a new `source_scorer`. Its input is the state h, the source
  tile's trunk features, the group's mean action-type embedding (a group-by-type count matrix times the embedding
  table), log1p(group size)/4 and a no-tile flag.
- p(a | src) is the existing per-action scorer (`action_scorer`, unchanged inputs) with a softmax inside the group.
- The `Categorical` returned is that exact distribution over the same legal slots in the same order. It is still
  normalised over the legal set. Tests: exp(logits) sums to 1, and the decomposition is checked by brute force row by
  row.
- In the PPO update (grad on, selected slot given), every per-action score is computed without autograd. Only the
  selected action's group is re-scored with autograd and spliced in. Training memory then grows with the row's group
  count and its largest group, not with K. `log_prob(selected)` has its exact value and exact gradient (tested
  against the all-autograd path, `factored_exact_grad = True`). The entropy and the full logits (the anchor KL) have
  exact values. Their gradient through the other groups' within-group terms is left out; their gradient through
  p(src) is kept. Rollouts and the old-logprob recompute run under no_grad and score everything.
- Memory (diagnostic, synthetic, CPU, P = 30, 240 source tiles, B = 2): autograd's saved bytes per extra legal action
  are about 47 for the factored head and about 1,900 for the full scorer. Going from K = 512 to 4096 adds about 0.3 MB
  with the factored head and 13.6 MB with the full scorer.

Flags: arch suffix `+factored_scorer`, in any order among `spatial_resnet_any`'s suffixes; put `+tribe_guess` last as
usual. Off by default. Without the suffix, the scorer code path is bit-identical to 6272e6de: forward, entropy, value
and every gradient compared with `torch.equal` against the base commit, and the state_dict keys are unchanged.

Contract: the suffix is part of the sidecar's `network_arch`. Older code refuses it (`agent_factory`: unknown
spatial_resnet_any suffix), and the `source_scorer.*` keys make `strict` loading fail both ways. `--init-from` may
add the suffix: `action_scorer` is copied and `source_scorer` starts fresh, in `--new-param-lr-mult`'s group. That
warm start does **not** preserve the function, because the fresh source scorer starts near uniform over the groups.
Dropping the suffix is refused.

Tests: `tools/tests/test_netobs.py` (FactoredScorerTest, including the saved-tensor memory scaling test;
FlagsOffTest; RealMixedSizeTest: a ragged rollout on 11 + 14 boards, dev seed 5001, recomputes the stored logprobs on
both paths, then runs one finite backward pass).

## [Phase2-Channel_Obs_Norm-211] - (2026-12-17)

**Per-channel observation normalisation under any-size (`--norm-obs` with `POLYVISION_ANY_SIZE=1`)** (tribes12/netobs)

Until now `ppo_ragged` refused `--norm-obs` under any-size. The existing normaliser keeps one mean and variance per
index of the flat observation, so it would also rescale the mask plane and the W/30, H/30 scalars that
`spatial_resnet_any` reads by value. Its statistics also depend on the padded width. With `POLYVISION_ANY_SIZE=1`,
`--norm-obs` now selects a new mode instead, `per_channel_masked_v1` (`obs_normalization.ChannelObsNormalizer`):

- One running mean and variance per plane channel, merged over **real tiles only** (mask plane = 1), plus one per
  scalar. Garbage on the padding is never counted. The statistics do not depend on the padded side P, so one
  checkpoint's statistics serve every board size. Tested: the same board padded to 11, 14, 16 and 30 gives the same
  normalised values, and spatial_resnet_any gives the same logits and value.
- These pass through bit for bit and are never rescaled: the mask plane, W/30, H/30, area/900, n_seats/4, and each
  opponent slot's seat one-hot and alive flag (`opponent_present` thresholds the seat flags). The network declares
  this list itself (`SpatialAnyAgent.obs_norm_spec`). Normalised planes are multiplied by the mask, so padding stays
  exactly 0, not -mean/std.
- The statistics live in the checkpoint as `obs_normalizer.channel_{mean,var,count}`,
  `obs_normalizer.scalar_{mean,var,count}`, and the exemption flags `channel_raw` / `scalar_raw`. Loading a
  checkpoint whose exemptions differ from the network's raises an error instead of mis-normalising.
- The statistics change only after each update (`ppo_update`'s existing `agent.obs_normalizer.update(b_obs[:n_real])`),
  as for the per-index mode.
- The privileged critic gets the same normaliser under any-size (`PrivilegedCritic(obs_norm="channel")`, with the mask
  plane raw). It is kept by `reinitialize_critic` through `extra_init_kwargs`. The default `obs_norm="per_index"` is
  unchanged.

Flags: `--norm-obs` with `POLYVISION_ANY_SIZE=1` and `--network-arch spatial_resnet_any...`. This combination was
refused before. With `--norm-obs` off, or without any-size, nothing changes: the per-index `running_mean_std_v1`
behaves as before. Tests: `FlagsOffTest`, `test_privileged_critic_channel_normaliser`.

Contract: the sidecar records `"observation_normalization": "per_channel_masked_v1"`. Older code rejects that value
(`observation_normalization_from_metadata` raises on unknown values). The state_dict keys also differ, so a normalised
checkpoint and a plain one never load into each other (`strict=True`). Every loader (league, arena bot, evaluators)
already builds through `make_agent(observation_normalization=...)` from the sidecar, so they pick the mode up.

Limits:
- `--init-from` still needs the source and the run to agree on normalisation (init_from's existing rule). So an
  unnormalised checkpoint such as econ11 cannot warm-start a `--norm-obs` run. Normalisation that keeps the warm
  start's function would need the stem conv and the first scalar layer to absorb each statistics update. That is not
  exact for a 3x3 conv at the board edge, so it was not built.
- `POLYVISION_CRITIC_ACTOR_PBX` together with the channel normaliser does not reset the always-zero block's
  statistics. The per-index reset in `zero_actor_pbx_weights` is skipped for this mode.

Tests: `tools/tests/test_netobs.py` (ChannelNormalizerTest, AnySizeNormalizedAgentTest, RaggedArgsTest,
RealMixedSizeTest). `tools/tests/test_any_size.py::test_ragged_norm_obs_is_per_channel_and_ppo_refuses_any_size`
replaces the old refusal test.

## [Phase2-Map_Scaled_Off_Identity-210] - (2026-12-17)

**All map-scaled settings off: bit-identical; on at 11x11 / 2 seats: the same game** (tribes12/mapsenv)

`tools/tests/test_map_scaling.py::RealMapScalingTest::test_same_game_at_11` plays the same seeded 11x11 game twice:
- once with every new flag off;
- once with all five on (caps, area shaping, uncapped cities, `GAME_TURNS=side`, relative features).

The two runs give identical observations, legal ids, masks, wrapper features, integer columns and rewards at every
step. Only the appended relative columns differ, and the versions, which differ by exactly the four suffixes.
`ConfigTest.test_all_off_is_unchanged` checks that the config (caps, `game_turns`, `cap_base`, turn limit, action limit
for 4 seats) is unchanged with the flags off. With the flags off no new code runs past a flag check. The existing suites
(`test_any_size`, `test_arena_bot`, `test_full_game`, `test_n_players` and the golden traces) pass unchanged.

## [Phase2-Relative_Features-209] - (2026-12-17)

**Relative per-action features (`POLYVISION_RELATIVE_FEATURES=1`, `+relative_features_v1`)** (tribes12/mapsenv)

The REPORT §A3 item "relative features (e.g. distance to capital)". Each legal row gains 7 columns, after the
wrapper's features and before the three any-size integer columns:
- `has_tile`, `has_capital`, `has_enemy_city`;
- the Chebyshev distance of the row's source tile and of its target tile to our capital;
- the same two distances to the nearest seen enemy city.

Each distance is divided by side − 1, so it lies in [0, 1] at every board size. Polytopia moves in 8 directions, so
Chebyshev is the move distance. Rows without such a tile, or with an unknown reference, get 0, and the flags tell
those cases apart.

The tiles come from the catalog decode of the row's global id (`map_scaling.action_tiles`), not from the integer
columns, because the wrapper writes tile 0 for the extra families' coordinates. The references come from the
translated, fog-limited observation (our capital; enemy cities on explored tiles), so nothing hidden is used.

Code:
- `map_scaling.relative_features`, called in `AnySizeEncoder.finish`.
- The metadata's `legal_action_feature_dim` grows by 7, and `legal_action_feature_version` gains
  `+relative_features_v1`.
- `ppo_ragged.build_args` adds the 7 to `--legal-action-feature-dim` (a 3-line hunk next to the integer columns'
  line).
- `init_from` now grows `spatial_resnet_any`'s action-feature encoder (width = legal width − 3) by its prefix, with
  the new columns at zero, so econ11 or any any-size checkpoint warm-starts with unchanged logits.

Flags: opt-in, needs `POLYVISION_ANY_SIZE=1`. Contract: the environment version and the legal feature version both
gain `+relative_features_v1`, because the change alters what the checkpoint sees. `checkpoint_interface` sets the
flag back. Tests:
- `RelativeFeatureTest`: hand-built 14x14 position with exact distances, padding, and no references.
- `RaggedArgsTest`: width +7.
- `RealMapScalingTest.test_same_game_at_11`: the other columns are identical, the new ones lie in [0, 1], the
  capital flag is always set.
- `test_econ11_warm_start_unchanged_with_relative_features`: econ11's logits are reproduced to 1e-5 on 11x11
  positions with the relative columns present.

## [Phase2-Game_Turns-208] - (2026-12-17)

**Game length decoupled from the 20-turn horizon (`POLYVISION_GAME_TURNS=N | side | "11:20,16:30"`, `+game_turns_v1`)** (tribes12/mapsenv)

`POLYVISION_MAX_TURNS` (default 20) sets three things together:
- the game length;
- the observation's turn scalars (`turn / N`, turns remaining) and the reward's `early_win` and
  `capital_proximity_late`;
- the version string (`combat_v5_scaled_scalars_horizon_N`).

So a longer game meant a different observation, and an incompatible checkpoint, at every size.
`POLYVISION_GAME_TURNS` now sets only the game length, in learner turns. The horizon keeps everything else, so the
observation function and the version base are those of the horizon:
- `N`: a fixed length;
- `side`: max(horizon, round(horizon · side / 11)), linear in the side, since distances grow with the side. With a
  horizon of 20 that gives 11 → 20, 14 → 25, 16 → 29, 20 → 36, 30 → 55;
- a per-size table, where sizes not listed play the horizon.

The maximum is 200 (engine_fast's round cap). Past the horizon, the clipped economy turn scalars stay at their end
values, the legacy turn scalar goes past 1, and the any-size unclipped scalars (`turn/30`, `log1p(turn)/log 61`)
keep counting. `early_win` is 0 past the horizon.

Code:
- `PolybotsConfig.game_turns` and the `turn_limit` property.
- The three truncation checks (env `_turn_limit_reached`, env and slot-machine opponent loops) read `turn_limit`.
- `tools/batched/eval_slots.py` already had the same split (`--max-turns` over the checkpoint's horizon) for evaluation.

Flags: opt-in, needs `POLYVISION_ANY_SIZE=1`. Contract: the environment version gains `+game_turns_v1`, because the
checkpoint sees turns past its horizon. The value itself is not in the version (one run can use several sizes), so
evaluating such a checkpoint needs the flag set by hand. Tests: `FormulaTest.test_game_turns`,
`ConfigTest.test_game_turns_and_caps`, `RealMapScalingTest.test_16_reports_scaled_settings` (16x16 → 29 turns, horizon
20).

## [Phase2-Uncapped_Cities-207] - (2026-12-17)

**9-city cap removed outside the full game (`POLYVISION_UNCAPPED_CITIES=1`, `+uncapped_cities_v1`)** (tribes12/mapsenv)

Without `POLYVISION_FULL_GAME`, translate's `_cap_owned_cities` hid our cities beyond `MAX_OWNED_CITIES` (9) and
**dropped their actions**, so on big boards the bot could not train units in, level up or build around its 10th
city onward. The full game already keeps those actions (CHANGELOG 185).

With the flag:
- `tools/arena_bot.translate` keeps the hidden cities' actions outside the full game too (new parameter
  `uncapped_cities`, default from the flag).
- Translate records our true city count as `tribes["0"]["ownCitiesTotal"]`, and only then, so the dict without the
  flag stays exactly as before (golden traces).
- `AnySizeEncoder` uses that count in the any-size `cities_per_area` scalar, which therefore no longer saturates at
  9 cities.
- The 9 city slots and the 9 territory / home-city planes are unchanged: cities 10+ stay out of the slots, as under
  the full game.

What is not done: the full game's two overflow planes (territory and home units of the hidden cities) are not added
outside it. That would be a new observation block (layout, network stem, privileged critic, batched fallbacks) for
a case the full game already covers. Use `POLYVISION_FULL_GAME=1` for it. The batched kernels already fall back to
the legacy path for rows with more than 9 own cities (`base_obs.py:268`, `legal_features.py:356`), so those rows go
through translate and get the flag.

Flags: opt-in, needs `POLYVISION_ANY_SIZE=1`. It also works with `POLYVISION_FULL_GAME=1`, where the actions are kept
already and only the count is new. Contract: the environment version gains `+uncapped_cities_v1`, because the change
alters the legal set and a scalar. `checkpoint_interface` sets the flag back. Tests:
`UncappedCitiesTranslateTest` (20x20 hand-built turn with 12 cities: flag off gives the same dict and the same 9
SPAWNs as before, flag on gives 12 SPAWNs, the count, and otherwise the same dict; the scalar counts 12).

## [Phase2-Area_Shaping-206] - (2026-12-17)

**Shaping scaled by map size (`POLYVISION_AREA_SHAPING=1` or an exponent α in (0, 2])** (tribes12/mapsenv)

The potential terms count things over the whole board: cities, score, kills, units, unit value, giants, territory
tiles, roads, riders, per-unit capital proximity and zone-of-control tiles. Their typical size grows roughly with the
board area. On a 20x20 board a 0.05-per-tile territory lead can be worth several times as much as on 11x11, while the
win stays at +30, so on big boards the shaping drowns out the outcome.

With the flag, each weight in `environment_contract.MAP_SCALED_SHAPING_TERMS` becomes w_k · (121 / (W·H))^α (α = 1
for "1"). This is a per-area normalisation of the count-based potential terms. The scaled shaping is still
potential-based, so it pays its terminal potential as before.

Not scaled:
- the outcome terms (win, loss, timeout, early_win, terminal_potential, turn_penalty);
- every per-step event, because it rewards one action, whose size does not grow with the board;
- `unit_types`, which is bounded by the number of unit kinds;
- the parameters.

At 11x11 the factor is exactly 1.0. `map_scaling.area_scaled_weights` returns the same dict when the flag is off, and
a copy otherwise. It is applied once per env at its board size, in `PolybotsCombatEnv.__init__`, and so in every slot
of a sized shard. It runs before the existing static `POLYVISION_COMBAT_REWARD_SHAPING_SCALE` and the dynamic
`--shaping-scale-schedule`, which multiply on top.

Flags: opt-in, needs `POLYVISION_ANY_SIZE=1`. Contract: none. It is a training reward only, so what a checkpoint
sees and does is unchanged. Tests: `FormulaTest.test_area_shaping`, `RealMapScalingTest.test_16_reports_scaled_settings`
(16x16: city weight × 121/256, win unchanged) and `test_same_game_at_11` (identical rewards at 11x11).

## [Phase2-Scale_Episode_Caps-205] - (2026-12-17)

**Episode caps scale with board area, seat count and game length (`POLYVISION_SCALE_EPISODE_CAPS=1`, `+episode_caps_v1`)** (tribes12/mapsenv)

The two episode caps were fixed at 1000 learner decisions (`POLYVISION_POLYBOTS_MAX_DECISIONS`) and 3000 engine
actions (`POLYVISION_POLYBOTS_ACTION_LIMIT`) at every board size and seat count. REPORT §3.8 calls this the biggest
blocker for 20x20+ training: at 30x30 the per-turn cap is already 1488, more than the whole 1000-decision episode
budget, and the action limit counts every seat's moves, so a 4-seat game uses it up about twice as fast as a 1v1.

With the flag, the configured values become the 11x11 / 2-seat / horizon reference, and each game gets:
- learner decision cap = round(MAX_DECISIONS · a · t);
- engine action limit = round(ACTION_LIMIT · a · s(n) · t);
- where a = max(1, W·H/121), s(n) = max(1, n/2) for the game's seat count n, and t = max(1, game turns / horizon)
  (`POLYVISION_GAME_TURNS`, below).

The learner cap does not scale with seats, because one learner's own turns do not get longer with more opponents. No
cap goes below its configured value, so size 8 keeps the defaults. Examples:

| board, seats | learner decisions | engine actions |
|---|---|---|
| 20x20, 2 seats | 3306 | 9917 |
| 20x20, 4 seats | 3306 | 19835 |
| 30x30, 2 seats | 7438 | 22314 |

Code:
- `pol_env/Tribes/py/map_scaling.py` (new): `apply_to_config` and `game_action_limit`.
- `PolybotsConfig` gains `cap_base` (the configured caps, kept so `any_size.config_for_size` can re-apply them at
  another size; `()` when off).
- The env and the slot machine pass `_game_action_limit(tribes)` to `game.reset` in place of `cfg.action_limit`.

Flags: opt-in, needs `POLYVISION_ANY_SIZE=1` (polybots combat), otherwise `ValueError`. Contract: the environment
version gains `+episode_caps_v1`, because the change alters where games are truncated. `checkpoint_interface` sets
the flag back from that suffix. Off: the config, the caps and the `game.reset` arguments are unchanged.
Tests: `tools/tests/test_map_scaling.py` (`FormulaTest.test_caps`, `ConfigTest`, `RealMapScalingTest`).

## [Phase2-League_Diversity-204] - (2026-12-17)

**Population diversity over the fingerprint archive (league/diversity/*)** (tribes12/league)

`POLYVISION_LEAGUE_DIVERSITY_EVERY=N` (rollouts; launcher `--diversity-every N` sets it on main) logs a population
diversity measure to TensorBoard. `POLYVISION_LEAGUE_DIVERSITY_BANDWIDTH` sets the RBF length scale (default 1.0).
`league_roles.diversity_metrics` / `league_diversity` read every `<root>/fingerprints/*.jsonl` (one league member per
file: main, mexp_c0, lexp_c1, …; the newest 500 games of each). They standardise all the games together, in the
novelty archive's space (per-feature z-score, std floored at 1, divided by √D), and take each member's mean
fingerprint as its embedding. Following DvD (Parker-Holder et al. 2020), they log:

- `population_logdet`: log det of the RBF kernel exp(−d²/2l²) over the member embeddings. It is ≤ 0: 0 means the
  members are mutually far apart, very negative means near-duplicates. Needs ≥ 2 members.
- `population_mean_distance`.
- `games_logdet_per_game` and `games_mean_distance`: the same over up to 256 games (a fixed-seed sample), with the
  log det divided by the number of games. It is comparable only at a fixed sample size, i.e. once the archive holds
  256 games or more.
- `games`, `population_members`.

Offline: `tools/batched/league_diversity.py <root>` prints the same values as JSON, labelled diagnostic.

- In the smoke, RMS distances between members were about 0.1 to 0.4. At l = 1 the kernel is then close to all ones,
  so try `BANDWIDTH` 0.1 to 0.3 before reading much into the absolute level. The trend over time is what to watch.
- Contract: none (logging only). Tests: `DiversityTests`. CPU smoke (diagnostic): `population_logdet` −4.7 → −9.6 as
  members accumulated over 3 exploiter cycles.

## [Phase2-League_New_Param_LR_Cycle-203] - (2026-12-17)

**New-parameter LR window restarted per exploiter cycle** (tribes12/league)

`POLYVISION_LEAGUE_NEW_PARAM_LR_PER_CYCLE=cycle|reset` (exploiters; launcher `--new-param-lr-per-cycle`). It needs
`--new-param-lr-updates` (`league_role_setup` refuses it otherwise). The group's window used to count global updates,
so it ran only in the first cycle (REPORT §A3, CHANGELOG 191).

- `param_groups.restart_window(optimizer, update_index)` stores the window's start as a group key, `lr_mult_start`.
  `set_learning_rate` counts the window from that key. A group key travels with `optimizer.state_dict()`, so a
  resumed run keeps it. Without the key the window starts at update 0, exactly as before (tested).
- `role_step` restarts the window at the next update: at every new cycle with `cycle`, or only after a reset with
  `reset`.
- Caveat (REPORT §8): mult 3 gave approx_kl 1.1 on the first update. After a main-exploiter reset the "new"
  parameters are main's trained weights, not zeros, so use mult ≤ 1 here as well.
- Contract: none. Tests: `NewParamWindowTests`.

## [Phase2-League_Reset_Critic-202] - (2026-12-17)

**Exploiter reset also resets the critic** (tribes12/league)

`POLYVISION_LEAGUE_RESET_CRITIC=1` (exploiters; launcher `--reset-critic`). Before, a reset took the whole network
from its source. For the main exploiter that source is main's latest weights, so the value head came from main,
which is fit to main's *shaped* return. The privileged critic kept its weights from the previous cycle. Only Adam's
state was cleared (REPORT §A3 "Exploiter reset also resets the critic ❌"). With the option on:

- the network's value heads (`critic.*`, `seat_value_head.*`; `league_roles.is_value_head_key`) come from the
  exploiter's own start weights (`league_reset_state.pt`) instead of from the reset source
  (`with_start_value_heads`; the actor still comes from main);
- the privileged critic is reloaded from `<run dir>/league_critic_reset_state.pt`, saved at the first start (so a
  `--resume` resets to the same critic), and the flat-critic guard's counter restarts;
- Adam's state is cleared for every parameter, as before.

So every cycle starts its critic the way cycle 0 did. The log line says how many value-head tensors were replaced.

- Contract: none (training only). Tests: `CriticResetTests`. CPU smoke (diagnostic): 3 resets, each "critic reset to
  the start (6 value-head tensors, privileged critic)".

## [Phase2-League_Pairing_Groups-201] - (2026-12-17)

**League pairing grouped by starting tech** (tribes12/league)

`POLYVISION_LEAGUE_PAIRING_GROUPS=branch|start_tech` (launcher `--pairing-groups`). `PairingSampler(groups=...)`
first draws a cell of tribe *groups*, then a tribe uniformly inside each group. The group cell's games and scores
are summed over the allowed tribes in both groups, so a 5-game floor is reached sooner than on 256 single cells
(REPORT §A3 "Pairing grouped by starting tech ❌"). Extra seats in N-player games pick a group the same way, given
our group. The table itself stays per tribe, so saved tables do not depend on the grouping.

- `tribe_groups(mode)` takes the groups from our own tables in `polybots_extra/opponent.py` (`TRIBE_START_TECH`,
  `TECH_PARENT`; arena tech ids checked against the engine by `test_polybots_extra_opponent.py`), not from rules data.
  - `start_tech` groups tribes by their exact starting tech.
  - `branch` groups them by the root of that tech's branch: climbing {Ai-Mo, Vengir, Xin-xi}, organization
    {Imperius, Quetzali, Zebasi, Cymanti}, hunting {Bardur, Hoodrick}, riding {Oumaji, Yadakk}, fishing {Kickoo},
    none {Luxidoor}.
  - The special tribes' own starting techs (raw ids 45, 28, 30) stay raw ids and form their own groups.
  - That gives 9 groups over the 16 tribes (the "~8x8" of the plan) and 6 over the 12 standard tribes.
- Draws include `learner_group` / `opponent_group`. Without the variable, nothing changes.
- Contract: none. Tests: `TribeGroupTests`. The CPU smoke ran with `branch`.

## [Phase2-League_Pairing_Persist-200] - (2026-12-17)

**League pairing table: persisted, merged over shards, handed back to main with each exploiter snapshot** (tribes12/league)

Before this, every shard process kept its own in-memory `PairingTable`. Nothing saved it, a restart lost it, and
main never learned at the matchup level where an exploiter had won (REPORT §A3 "Hand the pairing table back to main
with each snapshot ❌", Part 1b §4). Everything below is opt-in. With the variables unset, sampling is bit for bit
as before (golden draws recorded on 6272e6de are tested).

- `PairingTable` (`pol_env/Tribes/py/combat_selfplay.py`) gains `to_dict` / `from_dict` (JSON format
  `pairing_table_v1`), `merge`, `copy`, `opponent_view` (cell (b, a) holds cell (a, b)'s games with their score
  complement), and `rebase` with an optional `delta` table. `rebase` replaces the contents in place, because every
  slot league in a process holds the same object. Module helpers: `save_pairing_table` (temporary file then
  `os.replace`), `load_pairing_table` (returns None for a missing, unreadable or other-version file),
  `merge_pairing_tables`, and `pair_record_from_info`. The last one is the tracker's old `_add_pair` parsing, moved
  out unchanged so the hand-back reuses it.
- **Merged over shards and kept across restarts:** `POLYVISION_LEAGUE_PAIRING_SHARED=<file>`. The trainer's
  `LeagueStatsTracker.pairs` already sees every shard's finished games, so it is the merged table.
  `PairingPersistence` loads it at start: from the resumed checkpoint's `<model>.pairing.json` if there is one,
  otherwise from the shared file. It writes the shared file after every rollout and `<model>.pairing.json` beside
  every checkpoint. On the shard side, `PairingSync` checks the file every `POLYVISION_LEAGUE_PAIRING_RELOAD_EVERY`
  samples (default 20). When the file has changed, the shard's table becomes the file plus the shard's own games
  since its last rebase. A game finished between the trainer's write and the shard's reload is missing from that
  shard's view until the next write, never counted twice. `share_stats` shares one `PairingSync` per process.
- **Hand-back:** an exploiter keeps a per-cycle table of its games against main and writes it to
  `pool/<name>.cleanrl_model.pairing.json` (`kind: vs_main`) when it publishes. Its games against main are the
  `target` / `target_history` branches for the main exploiter, and opponents labelled `pool/main_<step>` or
  `main/latest` for the league exploiter (`league_roles.observe_handback` / `is_main_opponent`). The per-cycle table
  is saved in the resume bundle (`extras.league_pairing_handback`). Main's shards read the newest
  `POLYVISION_LEAGUE_PAIRING_HANDBACK_MAX` (4) files matching `POLYVISION_LEAGUE_PAIRING_HANDBACK` (globs separated
  by ':'), seen from main's side (`opponent_view`) and multiplied by `POLYVISION_LEAGUE_PAIRING_HANDBACK_WEIGHT`
  (0.5). The sampler adds them to each cell's own games and scores as pseudo-games. Example (tested): main has won
  every cell 10/10, but an exploiter beat it 40/40 at (Oumaji vs Bardur). That cell's smoothed rate drops from 0.92
  to 0.34, and it takes more than 90% of the draws. Main's own pool snapshots also get a pairing file
  (`kind: main`), as a record.
- In "weak" mode an unvisited cell already has weight 1, the maximum. A hand-back therefore only matters for cells
  main has played and won, which is the case it is meant for.
- Launcher: `--pairing-persist` sets `POLYVISION_LEAGUE_PAIRING_PERSIST=1` (`RoleConfig.pairing_persist`). Each
  role's table goes to `<root>/pairing/<role>.json`, and main gets the hand-back globs `pool/mexp_c*.pairing.json`
  and `pool/lexp_c*.pairing.json`.
- Limits: hand-back files never expire (main's own newer games in the cell outweigh them over time; `_MAX` caps
  how many are read). A league exploiter's games against an *old* main snapshot count as games against main. For
  N-player games, the complement `1 - placement score` is an approximation. A fresh start in an existing league
  root continues from that root's saved tables, by design.
- Contract: none. This changes which tribes are drawn, not what a checkpoint sees or does.
  `training_league_role.extensions` records the option in the sidecar (only when it is on).
- Tests: `tools/tests/test_league_extensions.py` (`PairingTableIOTests`, `PairingSyncTests`,
  `PairingPersistenceTests`, `DefaultsUnchangedTests`). CPU smoke (diagnostic): a league-exploiter run wrote the
  shared table and `pairing.json` files beside its checkpoints and its 3 pool snapshots, and a `--resume` loaded 24
  games from the checkpoint's file. A main run with a hand-back file present ran to the end.

## [Phase2-Batched_Any_Size_Vec-199] - (2026-12-17)

**Batched vec kernels at any board size (opt-in `POLYVISION_BATCHED_ANY_SIZE_VEC=1`)** (tribes12/veckernel)

What: the batched observation kernels (`pol_env/Tribes/py/batched/kernels/`: catalog, base_obs, legal_features,
privileged, pbx.{units,cities,territory,terrain,threat,memory,opponent,actions}) assumed an 11x11 board through
module constants. They now derive the side from the tile count and use per-side cached tables:
`tables.for_side`, `base_obs.layout`, `spec.Spec(side)` block slices (new `side_of`, `Spec.blocks/pbx_obs/...`),
`bitboard.Boards(side)` (ceil(n²/64) uint64 lanes; `boards(11)` returns the unchanged two-lane module),
`memory_bank.geom(side)` / `MemoryBank(side=)`, and per-side neighbour/distance tables in units, cities,
territory, opponent, actions and threat. The module-level 11x11 constants are kept and used at 11, so the 11x11 path
runs the same code on the same arrays.

Why: under `POLYVISION_ANY_SIZE=1` every non-11 shard (8, 12..30) fell back to the legacy per-slot path
(REPORT §A5 item 4, Part 2 §2.10/2.11), which is about 2x slower per step.

Flags: `POLYVISION_BATCHED_ANY_SIZE_VEC=1` makes non-11 wrappers eligible for the vec kernels in `wiring.py`
(default off: non-11 shards stay on the legacy path exactly as before; bad values raise). Nothing in the
compiled engine needed changing (engine_fast already serves any size).

Contract: none. The vec kernels give bit-identical observations, rewards and infos to the legacy path at every
size tested, so checkpoints see the same inputs whether or not the flag is on.

Tests: `pol_env/Tribes/py/tests/test_batched_any_size_vec.py`:
- `DigestTest`: sha256 of every kernel's output on the 8 stacked smoke golden traces (1322 states) equals the digest
  computed on the base commit 6272e6de (11x11 bit identity).
- `SizeTablesTest`, `BitboardTest` (`Boards` vs brute force at 8/14/16/30, `Boards(11)` vs the two-lane functions),
  `OptInTest` (default off, eligibility per side, MemoryBank side mismatch raises).
- `LockstepParityTest` (JVM, `POLYVISION_RUN_JAVA_TESTS=1`): vec and legacy envs in lockstep at 11, 14 and 16,
  every slot on vec, observations/rewards/infos bitwise equal.
- `tools/tests/test_any_size.py::test_spec_factory_and_kernel_side` updated (196 tiles now accepted; non-square
  raises).
Tools: `tools/batched/any_size_vec_parity.py` (lockstep parity + `--bench`), `tools/batched/veckernel_digest.py`.

Diagnostic checks (dev seeds, rush opponent, econ11 interface, CPU): long lockstep parity, 8 slots x 400 steps,
seed 5011: 11x11 56 episodes, 14x14 47 episodes, 16x16 40 episodes, no mismatch. Speed (diagnostic, 32 slots x 40 steps,
2 rounds, seed 5001, median env steps/s legacy -> vec): 11x11 130.5 -> 239.2 (1.83x); 14x14 84.0 -> 154.5 (1.84x), all 32 slots on vec, 0 fallbacks.

Not generalised (not pipeline components, still 11-only): `unit_safety`, `kernels/legacy.py` `ObsSliceKernel`.
Limits: the catalog pair tables are built with a Python loop, O(NT²) per pair family (0.16 s at 11, 0.46 s at 16,
once per shard); actions stores row distances as int8 (fine up to side 100); bitboards need side < 64.

## [Phase2-Full_Game_Coverage-198] - (2026-12-17)

**Full game: real-position coverage of DISEMBARK / FREEZE_AREA / BOOST, branch audit, naming checks** (tribes12/fullgame)

What: new tests in `tools/tests/test_full_game_coverage.py`, plus one small fix in `tools/arena_bot.translate_moves`
and comments in `tools/arena_bot.py`. All numbers are diagnostic and come from dev seeds 1-4 and 61-100.

- **DISEMBARK and FREEZE_AREA on real positions.** Special-tribe games on water maps are steered: seat 1 prefers
  research, training, upgrades and building, and seat 2 only ends its turns. The steering runs until the engine
  has offered each move in 3 positions. For every offered move the test checks:
  - it is translated onto the engine's source tile, where our unit stands;
  - it canonicalises, through the wrapper's own canonicaliser, to that tile's id in its family;
  - the id decodes back to that row and tile, encodes again, and the integer columns carry the tile;
  - playing the move acts on that tile. Disembark turns the boat there (kinds 42, 43, 44) into its passenger on
    the same tile and clears the passenger. FreezeArea turns only tiles next to the unit into ice (6).

  These moves have target -1. The engine gives only the unit's tile, and the translator uses it.
- **BOOST is never legal in engine play.** I steered about 200k decisions: all 16 tribes in mode 4 (Cymanti
  also in modes 1-3), dry and water maps, every tech researched, every trainable unit trained about 3 times,
  units gathered near the capital. The engine never offered Boost. Without the rule data (forbidden) or the engine source (outside the project
  folder) I cannot tell which unit or condition enables it.

  Instead, the test appends rows shaped like the engine's other unit abilities (source = our unit's tile;
  target, option, opponent and price -1) to a real 14x14 Cymanti position. Those rows translate to BOOST on that
  tile and pass the same round trip. The real moves in that position translate exactly as before. The
  real-position steering also checks BOOST wherever the engine does offer it.
- **Whole legal sets.** Every visited seat-1 position (seeds 81-84) canonicalises to distinct ids, so no two moves
  share an id and none is silently dropped. Each tile family's tile is the engine's tile:
  - the source for the unit abilities, UPGRADE and CLEAR_TILE_EFFECT;
  - the target for DECOMPOSE, which `engine_fast.TABLE_SCHEMA` lists in its per-tile block;
  - one of our cities for GAME_TRAIN.

  These positions also produced GAME_TRAIN/BUILD/RESEARCH, UPGRADE, CLEAR_TILE_EFFECT, BREAK_ICE, SWARM and
  DECOMPOSE. The test needs no JVM: the canonicaliser reads only the catalog.
- **Branch audit of `full_game_move`** (pure tests, sizes 11/14/16/30), checked with the canonicaliser, decode and
  integer-column round trips:
  - tile choice: the source first, then the target (GAME_TRAIN uses the target first); no tile gives `_NO_FAMILY`;
  - Upgrade and ClearTileEffect ids outside their families give `_NO_FAMILY`;
  - Train, Research and Build: trainable, mapped and basic ids go to the ordinary branches; unmapped ids get raw-id
    rows; ids outside the families give `_NO_FAMILY`;
  - Build 10/14 canonicalises to the same id with and without a ruling city;
  - per-seat offsets for every (me, opponent, seats) pattern up to 4 seats, with `_NO_FAMILY` for no seat or
    our own seat; PeaceRequestResponse option 1 is accept and anything else is decline; negative prices give
    star cost 0;
  - every other kind is not handled by the full game.
- **Fix:** under the full game, `translate_moves` read the move's `opponent` column unconditionally. A turn whose
  `move_fields` lack that column raised a KeyError on the first move that reached the full-game branch. Now:
  - the column is read only when present, as the N-player BreakPeace branch already did;
  - without it, per-seat moves have no seat and are left out (noted in `unmapped`), and everything else
    translates as before.

  Every engine and arena format seen so far has the column, so no checkpoint or training run is affected.
- **Temple and monument naming, engine-checked without rule data.** Base-tribe games, seat 1 builds and never
  attacks, dev seeds 1-4:
  - Build 17 / 18 / 19 / 20 are offered only on field / forest / water or ocean / mountain, which matches
    TEMPLE / FOREST_TEMPLE / WATER_TEMPLE / MOUNTAIN_TEMPLE;
  - 24 is offered only once no Research move is left, and first right after the last one (TOWER_OF_WISDOM);
  - 25 is offered only with 5 or more cities connected to the capital, and first right after the fifth connects at
    least once (GRAND_BAZAR);
  - 26 is offered only with 100 or more stars (EMPERORS_TOMB);
  - 23 is offered only with Meditation researched (ALTAR_OF_PEACE). Its peace condition is not isolated: seat 1
    never attacks in these games.

  The current mapping agrees with all of these, so no table changed. The names remain only labels of catalog rows.
  The full game's own families (`GAME_BUILD/B<id>`, `fg_improvement_<id>`) and `winter_rewards`' monument terms
  decide by raw id. The `arena_bot.py` comments record this evidence.

Why: REPORT §A3 listed DISEMBARK / FREEZE_AREA / BOOST as "code but no asserted real-position coverage" and the
temple / monument naming as unverifiable.

Flags: none new. The fix is inside the `POLYVISION_FULL_GAME` branch and changes nothing when the column is
present. With the full game off the column is never read; the test checks that translations with and without the
column are identical.

Contract: unchanged. No checkpoint sees or does anything different.

Tests: `tools/tests/test_full_game_coverage.py` has 12 tests: 6 pure and 6 engine (skipped without engine_fast).
They take about 95 s on CPU. `tools/tests/test_full_game.py` and `tools/tests/test_arena_bot.py` still pass.

Open:
- Which unit enables Boost.
- The peace part of 23's condition.
- `full_game.seat_count` falls back to the seats the view names when a turn has no `n_seats`. `EngineGame` sets
  `n_seats` only for 3+ seats; live arena turns do not set it. In a 3-4 seat live game before everyone has been met,
  the per-seat offsets could therefore be computed modulo too small a count. This is not reachable in training.

## [Phase2-Polybots_Eval_Tribes_Sizes-197] - (2026-12-17)

**Polybots evaluator: 12-tribe sweep, interface from the sidecar (any size), other board sizes and N seats** (tribes12/evaluator)

`tools/evaluate_polybots.py` can now evaluate what the 12-tribe architecture trains. Everything new is opt-in. With the
default options, the schedule, every episode row (except its wall-clock duration), the summary and the pairing are
exactly what the evaluator gave before (checked against the pre-port module at 6272e6de).

- **12 tribes** (ported from `exp/kevin-allfeat-f3`, plus the uncommitted `LEARNER_TRIBES` edit in `polyAI-wt-f3`).
  `--learner-tribe` takes any of the 12 standard tribes (game ids 2, 4, 6-15, named from
  `environment_contract.GAME_TRIBE_NAMES`, e.g. `aimo`, `xinxi`). It also takes several tribes, or `all`, which runs
  the 12-tribe sweep in one folder; `summary.json` then adds `by_learner_tribe` (per tribe: games, win rate, per-opponent
  summary). Each tribe's games keep the indices a single-tribe run gives them, so sweep rows pair game by game with the
  36 single-tribe `tribesweep_*` folders. The special tribes (3, 5, 16, 17) are not offered.
- **Interface from the checkpoint's sidecar.** Tribe inputs, full game and N-player inputs were already set from the
  environment version (`polybots_env.use_checkpoint_interface`). Now `POLYVISION_ANY_SIZE` is set too:
  - an `+any_size_v1` checkpoint is encoded with `any_size.AnySizeEncoder`. P is the larger of `--size` and the
    sidecar's `any_size_padded_size`, and the context gives the any-size scalars the eval's seat count and map preset;
  - `checkpoint_settings` checks everything before the engine or JVM starts, and refuses a hand-set
    `POLYVISION_ANY_SIZE`, `POLYVISION_TRIBE_INPUTS`, `POLYVISION_N_PLAYERS` etc. that differs from the sidecar.
  `polybots_env.checkpoint_interface` itself is unchanged, so league snapshots and training behave as before; the
  CHANGELOG 184 known gap ("ANY_SIZE must be set by hand to evaluate") is closed for this evaluator only.
- **Other board sizes.** `--size N` (8 or 11-30) is for any-size checkpoints. An 11x11 checkpoint is refused off
  11x11, from its sidecar. Off 11x11 the per-turn decision cap follows the area (`any_size.decisions_per_turn`), as in
  training. `config.json` records `any_size` (padded size, the training mix and whether `--size` is in it).
- **N seats.** `--n-seats N` (2-4) plays N-seat games on the polybots engine:
  - the learner plays each of `--seats` (default: every seat), and the opponent spec plays every other seat, each seat
    with its own policy object;
  - opponent k's tribe is the (seed - 1 + k)-th entry of `--opponent-tribes` (k = 0 is the 1v1 opponent's tribe);
  - the game stops when the learner is eliminated (outcome `loss`);
  - rows add `n_seats`, `extra_opponent_tribes`, `placement` (`n_players.placements`: eliminated seats last, the
    winner first, survivors of a timeout share the places left), `placement_reward` (+1 first, -1 last),
    `eliminated_seats` and `learner_eliminated`;
  - summaries add mean placement, first- and last-place rates, mean placement reward and per-seat win rate/placement.
    `paired.json` adds the paired placement difference.
  The champion and kevinz bots are 1v1 only and are refused there. A checkpoint without N-player inputs may play N
  seats (it sees every other seat as "the enemy"); `config.json` records `n_player_inputs`.
- **Pairing.** `paired` keys games on opponent, seed, seat, map, learner tribe and seat count (`pair_key`; rows
  without the last two are Bardur 1v1 rows). `--baseline` refuses a folder whose `config.json` played another board
  size or seat count.

Flags: `--learner-tribe T [T ...] | all`, `--size N`, `--n-seats N`, `--seats` (now 1-4). There is no contract or
version change: the evaluator changes neither what a checkpoint sees nor what it does. Each checkpoint is encoded with
its own recorded interface, and a mismatch is refused.

Tests: `tools/tests/test_evaluate_polybots_tribes_sizes.py` covers the tribe table (equal to the f3 table), the sweep
schedule, sidecar settings and refusals, N-seat schedule/placement/summary/pairing on a duck-typed N-seat game, and
`FlagsOffBitIdenticalTest` (schedule, rows, summary, pairing and CLI defaults against the 6272e6de module, through
`git show`). The existing `test_evaluate_polybots.py` is unchanged and passes.

Smokes (polybots diagnostic, CPU, not canonical, run outside `outputs/evaluations/`):
- the 12-tribe main run's 400k checkpoint (`model_checkpoint_400625`, tribe inputs set from its sidecar) vs
  `champion_polybots`, dev seeds 5001-5004, seat 1: 0 wins in 4 games;
- a 2-tribe sweep (aimo, vengir) vs rush;
- 3-seat games vs rush and heuristic, with eliminations seen and placements written;
- random-weight any-size checkpoints made for the smoke (never a result) at 14x14, and with N-player inputs at 16x16
  with 3 seats, without hand-set env;
- the refusals (`POLYVISION_ANY_SIZE=0` on an any-size checkpoint, and `--size 14` on the 11x11 checkpoint).

## [Phase2-Fault_Recovery_MPS_Segfault-196] - (2026-12-17)

Fix for the opt-in `--fault-recovery` (CHANGELOG 195); nothing changes without the flag.
- On this Mac's MPS GPU the first real run with `--fault-recovery` segfaulted within a minute, every time, inside the
  AMD Metal driver (`amdMtl_RsrcMemMove`, from `torch.stack` -> MPS `cat`). The caller was
  `fault_recovery.tensors_finite` via `FaultRecovery.state_finite` after the first update. It stacked the
  finiteness flags of the parameters (MPS) together with Adam's `step` counters (0-dim CPU tensors); a stack of
  mixed CPU scalars and MPS tensors crashes the driver (reproduced standalone with 300 CPU scalars + MPS tensors).
- `tensors_finite` no longer stacks: it AND-s the flags per device and reads each device's result back once. Same
  answer, no cross-device copy. The CPU tests were blind to this (every tensor on one device).

## [Phase2-Fault_Recovery-195] - (2026-12-17)

Opt-in recovery from transient GPU faults, so a long ragged run survives them and a corrupted update never reaches the
weights or a checkpoint. Motivation: this Mac's GPU silently drops Metal work under MPS (docs/tribes-maps/REPORT.md
A4); the 12-tribe run died every ~40-50k steps on wrong old log-probabilities, garbage action-type ids and NaN logits.
Everything is off by default; without the flags the trainer, the rollout and the launcher behave exactly as before.

`--fault-recovery` (ppo.py Args; `ppo_batched.py --scheduler ragged` only, ppo.py refuses it), in
`py_rl/cleanrl/cleanrl/fault_recovery.py`:
- **Old-logprob check (legacy recompute):** the recompute runs in minibatch-sized chunks, each checked against the
  stored log-probs. Failing chunks (raised, non-finite or over `--old-logprob-recompute-tol`) are recomputed on a CPU
  copy of the behaviour net. CPU agrees -> the device recompute glitched: it is retried once, and the update goes
  ahead if the retry passes (`fault/recompute_retry`); if it fails again the batch is dropped. CPU disagrees -> the
  rollout data is corrupt: the batch is dropped (`fault/batch_dropped`). The grouped recompute, the pre-update slot
  invariants and `--old-logprob-from-recompute` drop the batch on failure without the CPU check.
- **The update:** a RuntimeError / ValueError inside it (e.g. an out-of-range type id or NaN logits in a minibatch),
  non-finite losses, or non-finite parameters / buffers / Adam state after the optimizer steps restore the agent, the
  privileged critic and the optimizer from an in-memory last-good copy (on the CPU, refreshed after every good update;
  the learning rate the schedule set is kept) and skip the update (`fault/param_restore`, `fault/update_skipped`).
- **Abort:** after `--fault-max-dropped-batches` (default 5) consecutive dropped batches the run stops (FaultAbort,
  exit non-zero), so a fresh process can take over.
- **Rollout forwards** (batched_sampler.TorchRowPolicy) that raise or return non-finite log-probs / values are redone
  once on the device from the host inputs, then on a CPU copy of the acting net (`fault/inference_retry`,
  `fault/inference_cpu`).
- **Checkpoints** with non-finite weights are never written; the previous one stays LATEST_RESUME
  (`fault/checkpoint_refused`).
- The cumulative counters go to TensorBoard each iteration and the `[RAGGED]` line ends with
  `faults=retry:R,drop:D,restore:P,infer:I`. Frequent checkpoints already exist (`--save-frequency`, the launcher's
  `--save`, e.g. 20000).

`tools/batched/resume_loop.py` (new): runs one league role (the launcher's own command, `launch_league.parse_args` +
`build_all`) in the foreground and, when it exits non-zero, restarts it after `--delay` (30 s) from the newest
checkpoint that has a resume bundle and finite weights (`--resume <file>`), up to `--max-restarts` (20) times.
`--run RUN_DIR` resumes an existing run; `--fault-recovery` passes the trainer flag; `--dump-dir` sets
POLYVISION_DEBUG_DUMP_DIR. Exit 0, exit 3 (STOP file / SIGTERM) and a signal to the loop (forwarded to the trainer)
end it. `launch_league.py` only gained `parse_args` (same arguments).

Review hardening (same entry, before any push):
- The last-good copy also holds the grad scaler's state, the flat-critic guard counter and the critic re-init count.
  Taking it reads the device state back a second time and compares exactly (a dropped device->host copy keeps the
  previous copy, `fault/snapshot_mismatch`); a restore is read back and compared too, retried once, else FaultAbort
  (a restore that silently did not land would otherwise train on the faulty weights). An exploiter's league reset
  drops the copy, so a later restore cannot bring back the pre-reset weights.
- IndexError (garbage ids indexing out of range on the CPU) counts as a fault like RuntimeError / ValueError.
- `cpu_clone` also moves plain tensor attributes, so the CPU check cannot fail on a device mismatch.
- Rollout forwards: the chosen slot must be a valid legal slot and map to the returned global id (host rows), so a
  glitched forward never sends an illegal action to the games; else retried as above.
- Checkpoints with non-finite Adam state are refused too; resume_loop also loads the resume bundle and skips one that
  is unreadable or holds non-finite Adam state, and gives up after `--max-no-progress` (5) restarts in a row from the
  same checkpoint (a crash that recurs before the next save: run with a `--save-frequency` well under the crash
  interval, e.g. 20000).

What it cannot catch: a dropped write that leaves finite but wrong weights after an update that passed every check,
finite but wrong rollout data outside the log-probabilities (rewards, values, critic inputs), and hard aborts (a Metal
assertion kills the process; resume_loop restarts it). No contract change: checkpoints are unchanged. Tests:
`tools/tests/test_fault_recovery.py` (CPU; injected corrupt logprobs, glitched recomputes, NaN parameters, IndexError,
dropped restores and snapshots, flaky rollout forwards and illegal slots, the resume loop's checkpoint choice and
no-progress stop; opt-in with POLYVISION_RUN_BATCHED_EQUIV=1: the real trainer with the flag on a clean run is bitwise
the run without it).

## [Phase2-Any_Type_Table_MPS-194] - (2026-12-17)

Harmless hardening, not the root cause (corrected in 195). When this entry was written, `torch.bucketize` on MPS
(torch 2.11) looked like the cause of the 12-tribe run's crashes (see 193): in one crash, 409,212 legal slots got
type ids near -1.1e12 while their global ids were ordinary (4159, 5481, ...), in a single-threaded run, and
out-of-range garbage could also explain the old-logprob mismatches (0.1 to 10.6). The run crashed the same way after
this change. Per docs/tribes-maps/REPORT.md A4, the root cause is this Mac's GPU (AMD Radeon Pro 5500M) silently
dropping Metal work: an offline replay of a chunk the live recompute got wrong was correct on the CPU and on MPS
(3e-6), so the garbage came from the live process, not from bucketize. Recomputing the dumped rows on the CPU
matched the stored rollout log-probs to 1e-6.

`spatial_resnet_any` without the integer legal columns now maps id -> type with a gather from a table built once on
the CPU (`legacy_type_of_id`, a non-persistent buffer). It is exactly equal to the bucketize for every id. Test:
`TypeTableTest` in `tools/tests/test_spatial_any.py`. There is no contract change.

Also: `ppo_update` saves the worst rows and the behaviour weights when the old-logprob check fails, and the
out-of-range type error names the ids, both when `POLYVISION_DEBUG_DUMP_DIR` is set.

Not changed: econ11's `SpatialResNetAgent.action_types` still uses bucketize. The live bot runs on the CPU, but MPS
training of the composed network may have the same exposure.

## [Phase2-Any_Upsample_MPS-193] - (2026-12-17)

`spatial_resnet_any`'s U level upsampled with `F.interpolate(mode="nearest")`. On MPS (torch 2.11) the 12-tribe
training run failed three times between steps 334k and 373k:
- a Metal assertion in `GPUResizeOps` ("data layout to resample should be nchw or nhwc");
- an old-logprob mismatch of 7.5;
- an "impossible" out-of-range action type.

The upsample is now `repeat_interleave` along both axes, which is bit-identical to nearest x2 (checked on CPU and MPS).
Checkpoints and the econ11 warm start are unchanged, and there is no contract change.

## [Phase2-Tribe_Guess_Any_Size-192] - (2026-12-17)

Bug fix found while writing docs/tribes-maps/REPORT.md. `TribeGuessAux` (`py_rl/cleanrl/cleanrl/tribe_guess.py`,
`--opponent-tribe-aux-coef`) always located the tribe block with the plain 11x11 layout. Under
`POLYVISION_ANY_SIZE=1` the planes are padded to P and gain a mask plane, so the label, the met bit and the turn were
read from unrelated values. It now picks the layout whose size matches the observation (`layout_for_dim`: the plain
layout, or under any-size the padded layout for P = 8..30), separately for the policy and the privileged observation,
and raises if none matches. Runs without any-size read the same columns as before. No contract change: the loss is
training-only and checkpoints are unaffected. Test: `test_aux_reads_the_any_size_layout` in
`tools/tests/test_combat_tribe_inputs.py`.

## [Phase2-League_New_Model-191] - (2026-12-17)

Merge of `exp/kevin-league-roles` (CHANGELOG 190) into `exp/kevin-econ-12tribes` (182-186), and the league roles on
the new model (spatial_resnet_any, `POLYVISION_ANY_SIZE`, `POLYVISION_FULL_GAME`, `POLYVISION_N_PLAYERS`). Everything
is opt-in; with no new flag every stream, info dict and command is as before. No contract change (`+league_roles_v1`
stays informational: roles change rewards and info, never what a checkpoint sees).
- Merge: `ppo_ragged` keeps both the second Adam group for new parameters (183) and the role LR schedules (190):
  every schedule rate goes through `param_groups.set_learning_rate`, so the new-parameter multiplier applies to the
  warmup / floor / per-cycle rate too (its window counts global updates, it does not restart with an exploiter
  cycle); the resume bundle keeps both `new_param_names` and `league_role`. `ppo_batched` has both flag sets. The
  SlotEnv oracle pins are re-derived for the merged `_start_game` / `step` (seat hooks 186 + pairing and
  fingerprints 190 + the seat count below); the generators were checked line for line against the oracle.
- Pairing sampler drives the seat count: `PolybotsCombatEnv._pairing_pick` (new, not pinned; the oracle and its
  generator both call it). With `POLYVISION_N_PLAYERS=1` the sampler picks the seat count from the configured mix's
  counts and each extra opponent from its own `SEAT_TRIBES` list (`PairingSampler.sample(seat_lists=...)`), passed
  to the seat setup as `n_seats` / `seat_tribes`; kevinz917's bots stay 1v1. The board size is the shard's (an
  engine Batch holds one size), so the sampler is conditioned on it and records it. N-seat games are recorded by
  place (1st 1.0, last 0.0) against every opponent tribe (`league_pair_score`, `league_pair_opponent_tribes` in the
  end info, read by `LeagueStatsTracker`).
- Tribe table and labels cover all 16 tribes (`TRIBE_LABELS` from `GAME_TRIBE_NAMES`, lower case without hyphens;
  the old four keep their keys, other tribes change from `tribe<id>` to their names in W&B keys).
- Any-size league snapshots: `load_snapshot` with an `AnySizeEncoder` checks and builds the snapshot against the
  any-size interface (`SnapshotOpponent(any_size_encoder=...)`); before, every any-size checkpoint (main/latest, the
  pool) was refused by the 11x11 wrapper's legal-feature width, so an any-size league played only the fixed bots.
  The batched `SnapshotPool` of an any-size shard gets its size's encoder. `ppo_ragged` no longer makes an 11x11
  `--init-from` the league ancestor under any-size (every slot would reject it).
- `POLYVISION_RUNS_DIR` (opt-in): parent folder of the run folder (default `runs/`).
- `tools/batched/launch_league.py`: `--arch`, `--sizes` (any-size; pool-only GLOB, no ancestor, `--snapshot-batch
  batch1`, needs shards >= sizes), `--full-game` (with monuments), `--seats` (needs `--sizes`), `--tribe-inputs`,
  `--runs-dir`, `--cpu`, trainer flags after `--`.
- `test_league_roles.py` / `test_league_new_model.py` set combat mode for their own module only (restored after
  import and in `tearDownModule`).
Tests: `tools/tests/test_league_new_model.py` (new, 13: sampler seat lists and weak seat counts, 16 labels,
`_pairing_pick`, N-seat tracker rows, launcher overlay and refusals, runs dir and ancestor rule; engine: an any-size
checkpoint loads and acts as a snapshot at 11 and 14, and the sharded scheduler plays a league-exploiter role with
pairing on 2-4 seat games at sizes 11 and 14 against it). Full suites: the same failures as the pre-merge branch
(48368f8d) and nothing new. Smoke (diagnostic, CPU, main role, spatial_resnet_any from econ11, 2 shards x 8 slots,
256 rows, sizes 11 + 14, full game + tribe inputs, learner tribes the 12 standard ones, 4 minutes): about 50 steps/s,
31 updates, every loss finite, a checkpoint every 1050 steps, pool copies published, `self/latest` played 28 times
with no snapshot rejected.

## [Phase2-League_Roles-190] - (2026-12-17)

League engine (docs/tribes-maps/DESIGN.md section 5): three learners share `runs/league/<name>/` (`pool/`,
`main/latest`, `fingerprints/`). Everything is opt-in; with no new variable or flag every run, info dict and random
stream is as before. Contract: `+league_roles_v1`, recorded in the sidecar as `training_league_role` (informational:
roles change rewards and info, never what a checkpoint sees, so it is not added to the environment version, which
would refuse econ11 as a warm start and every pool snapshot without it).
- `py_rl/cleanrl/cleanrl/league_roles.py`: `RoleConfig.from_env` (`POLYVISION_LEAGUE_ROLE` = main | main_exploiter |
  league_exploiter, `POLYVISION_LEAGUE_ROOT`, cycle / publish / novelty settings), `publish` (sidecar first, each
  file moved into place with `os.replace`), `ExploiterCycle` (rolling score against the target set: publish at >= 0.7
  after `MIN_GAMES` or after `CYCLE_STEPS`; reset always for the main exploiter, with probability 0.25 for the league
  exploiter; state kept in the resume bundle), `lr_at` / `cycle_lr`, behaviour `fingerprint` (econ end stats, units
  trained and alive by type, techs' first-research turns and top-6 order, first attack / contact, end turn, cities,
  kills), `NoveltyArchive` (kNN in the archive's standardised space), `novelty_bonus` (beta x min(distance, cap), only
  for games scored >= the gate: wins for the main exploiter, wins and timeouts for the league exploiter) and
  `apply_novelty_bonus` (on each finished game's last row, before GAE).
- `combat_selfplay.py`: role branches. Main (needs the mix): its verification branch first checks the main
  exploiters (`POLYVISION_COMBAT_LEAGUE_EXPLOITER_GLOB`, squared PFSP while the lowest win rate is < 0.3, branch
  `verify_exploiter`). Main exploiter: plays `POLYVISION_COMBAT_LEAGUE_TARGET` (main/latest, branch `target`) while its
  win rate there is > 0.1, else variance PFSP over `_TARGET_HISTORY_GLOB` (`target_history`, non-absorbing as the
  mix's curriculum). League exploiter: squared PFSP over the GLOB pool plus the fixed bots (champion, simple). Role
  results are scores (timeout 0.5). `POLYVISION_COMBAT_LEAGUE_SHARE=process` (and any role) lets the slot leagues of a
  shard share one table without a mix. `PairingTable` (16 x 16 learner x opponent tribe, + size, + seats) and
  `PairingSampler` (`POLYVISION_LEAGUE_PAIRING=1`: toward weak cells for main, toward 20-60% cells for exploiters,
  unvisited cells weigh 1, 10% uniform); `LeagueStatsTracker` logs `league/pair_win_rate/<l>_v_<o>`,
  `league/size_win_rate/*`, `league/seats_win_rate/*` for games that report a pairing.
- `polybots_env.py`: info only, with `POLYVISION_LEAGUE_FINGERPRINT=1` or any role: the full unit mix alive at the end,
  `league_fp_trained_<unit>`, `league_fp_first_attack_turn`, `league_fp_tech_turn_<tech>`, `league_fp_tech_order`,
  `league_fp_end_turn`; with a role `combat_league_score`; with pairing `league_pair_size` / `league_pair_seats`, and
  the sampler picks the tribes (this env still plays one size and two seats).
- `ppo_ragged.py`: `--lr-warmup-updates`, `--lr-floor` (fraction of the rate), `--lr-scale`, `--lr-cycle-decay`
  (`ppo_batched.py` flags, recorded only when not default; with none the rate is exactly the old anneal). Main:
  writes `main/latest` beside the run's latest, a frozen `pool/main_<step>` every `PUBLISH_EVERY` steps and its games'
  fingerprints. Exploiters: per-cycle warmup + linear decay to the floor; publish `pool/<mexp|lexp>_c<k>` (finishing
  the update in flight), reset (main exploiter to main's latest weights, league exploiter to its start) with Adam's
  state cleared and the acting copy replaced at once; novelty bonus before GAE; refused with shaped rewards, a teacher
  or decoupled acting.
- `SnapshotPool`: `POLYVISION_SNAPSHOT_POOL_MAX` caps the shared models (least recently used evicted; default
  unlimited, as before).
- `tools/batched/launch_league.py`: the three roles (MPS, MPS, CPU), training seeds from 1,000,001, `--dry-run`.
Tests: `tools/tests/test_league_roles.py`. Smoke (diagnostic, CPU, 4-turn games, 1.6k steps per role from econ11):
each role published and the exploiters reset and paid novelty.

## [Phase2-N_Players-186] - (2026-12-17)

Games of 2, 3 or 4 seats on polybots-engine (docs/tribes-maps/DESIGN.md section 4, stage 5). Opt-in with
`POLYVISION_N_PLAYERS=1`; it needs combat, `POLYVISION_ENGINE=polybots` and `POLYVISION_ANY_SIZE=1` (the seat count
reaches the network through the any-size `n_seats` scalar). With the flag off nothing changes (every existing test
passes unchanged). Contract suffix: environment `+n_players_v1`.

### Seats (`pol_env/Tribes/py/n_players.py` new, `polybots_env.py`)
- `POLYVISION_POLYBOTS_SEATS="2,3:2,4"`: seat-count mix with optional weights (default 2).
  `POLYVISION_POLYBOTS_SEAT_TRIBES="4,7;10,13;2"`: one tribe list per opponent in turn order after the learner
  (a missing list falls back to `POLYVISION_POLYBOTS_OPPONENT_TRIBES`; opponent 1 keeps the existing opponent-tribe
  draw). `PolybotsConfig.seats` / `seat_tribes`; reset options `n_seats`, `learner_seat`, `seat_tribes`.
- The seat count, the learner's seat (uniform when the env would swap seats: a league or `swap_prob` > 0) and the
  extra tribes come from a generator derived from the map seed (`n_players.seat_rng`), never from the env's own
  stream: a 2-seat game drawn from any mix is the game the flag-off env plays (same rewards, legal sets and
  observation once the N-player block is removed; tested).
- `opponent = 3 - me` replaced: `_setup_seats` sets `opponent_seat` to the next seat in turn order;
  `_setup_seat_policies` gives every other seat its own policy (the next seat keeps the env's pick; each further seat
  draws its own league snapshot, else plays the scripted opponent); `_play_opponent` asks `_seat_policy(seat)`.
  kevinz917's bots (champion) are 1v1 only: a game that picks one is played with 2 seats.
  `EngineGame.tribe_pair` names the next seat as "the opponent" above two seats (opponent slot 0).
- Elimination: polybots-engine skips an eliminated seat's turns, so `EngineGame.note_turn_passed` records the seats
  the turn passes over (`eliminated`, `eliminated_turns`; checked against the engine on 3- and 4-seat games). When the
  learner is eliminated its episode ends (terminated, outcome "loss") while the others would play on.

### Reward and info
- Placement reward at the end of a game of more than two seats: `n_players.placements` (k-th eliminated places n - k,
  the winner first, the others share the mean of the places left, so a timeout ranks the survivors equal) and
  `placement_reward` (+1 first, -1 last, linear). `CombatReward.step` pays it as `v * win` for v >= 0, `-v * loss`
  below (plus `timeout` on a timeout) through `reward.pending_placement`, set by the env's `_outcome`. Two seats: the
  existing win / loss / timeout, bit for bit.
- End info (flag on): `polybots_n_seats`, `polybots_eliminated_seats`, `polybots_eliminated_turns`,
  `combat_end_eliminated_count`, `combat_end_learner_eliminated`, `combat_end_placement`,
  `combat_end_placement_reward`; reset info `polybots_n_seats`, `polybots_seat_tribes` (more than two seats).
- League (more than two seats): one result per seat's snapshot, by place (ahead 1, behind 0, tie 0.5 with a mix).

### Observation (`environment_contract.py`, `tools/arena_bot.py`, `any_size.py`)
- `N_PLAYERS_PLANES` (6) after every other plane, before the any-size mask plane: per opponent slot k (the seat k
  places after ours) its units and its territory on explored tiles. The econ line's aggregate enemy planes are kept.
- The opponent slot vectors o_k (`OPPONENT_SLOTS` x `OPPONENT_SLOT_DIM` = 120 scalars, layout
  `opponent_slot_scalar_*`) after the full game's scalars, before the any-size scalars: tribe one-hot and score once
  met, met, cities seen / 10, at peace, seat-offset one-hot, alive, climate evidence (climates of the slot's
  territory). spatial_resnet_any's opponent set encoder reads them instead of deriving slot 0 from the tribe inputs,
  so 1, 2 or 3 opponents use the same network (tested on real observations).
- Translator (flag on): each unit and city carries `seatOffset` (0 = us, 1..3); `tribeID` / `tribeId` stay 0 / 1
  (econ11's encoder reads every other seat as the enemy). BreakPeace targets the move's seat offset (1 in a 1v1).
- The batched vec kernels fall back to the legacy path under the flag (`wiring.wrapper_eligible`).

### Network, warm start, checkpoints
- `init_from`: the N-player blocks, the any-size mask plane and scalars are layout blocks (an any-size source
  without the blocks now maps into a target with them); `+n_players_v1` keeps the critic ("auto"): a 2-seat game's
  reward is unchanged and more seats use `+nseat_value`. econ11 warm-started into
  `spatial_resnet_any+nseat_value+tribe_guess` with the flag on gives econ11's value and logits on 2-seat 11x11
  positions padded to 16x16, within 1e-5 (tested).
- `checkpoint_interface` records `POLYVISION_N_PLAYERS=1`; a checkpoint without it refuses the flag unless a warm start
  lists it as growable (`ppo.py --init-from` does).
- `ppo_ragged` warns when the seat mix has more than two seats and the arch lacks `+nseat_value`.
- `spatial_any` reads the opponent slots only when the layout's slot range is non-empty (the new layout fields are
  present, empty, on every other layout).
- Slot machine: `_start_game`, `step`, `_play_opponent` re-derived (pins updated); the L1 replays give the same
  result as before this change (3 pre-existing fixture mismatches, unchanged in number).

### Tests (`tools/tests/test_n_players.py`, new: 16 tests)
- Pure: seat mix / tribe lists, elimination by skipped turns, placements, layout off / on, flag requirements,
  version and interface, block round trip and init_from map, CombatReward's placement payout.
- Engine: 12 scripted 3- / 4-seat games to the end (eliminations recorded once, in order, never moving again).
- Engine + JVM: 3- and 4-seat envs with rush / heuristic / random seats finish with consistent placements; options;
  2-seat identity with the flag on and off; the set encoder sees 1/2/3 opponents and the seat head is used above
  two seats; econ11 warm-start equality; the batched scheduler finishes 3- and 4-seat games.

### Review fixes
- `polybots_extra/opponent.py`: before contact the opponent block's enemy seat fell back to `3 - me`, which names
  seat 0 (no owner) for seat 3 and seat -1 for seat 4, so every unowned explored tile was read as enemy territory
  (tech evidence from neutral improvements and roads). It now falls back to the next seat in turn order
  (`me % n + 1`, `3 - me` in every 1v1 view). The vectorised pbx kernel keeps `3 - me`: it never runs under the flag.
- `POLYVISION_POLYBOTS_SEAT_TRIBES`: the first list (opponent 1) was silently ignored (opponent 1 kept the
  `POLYVISION_POLYBOTS_OPPONENT_TRIBES` draw). It now sets that list; a different explicit `OPPONENT_TRIBES` is an
  error.
- Tests: `OpponentBlockSeatTest` (2/3/4 seats, every seat before contact) and the config cases (17 -> 18 tests).

### Known gaps
- `other_views` returns only the next seat: the reward's shaping state and the privileged critic see one opponent.
  When neither view is the learner's (it is out, or a seat further on stopped at the turn limit) the last state
  stands.
- The tribe-input block's single "opponent" is the next seat; its met flag is any met seat (the slot vectors are
  per seat).
- `tools/evaluate_polybots.py` still evaluates 1v1 only.

## [Phase2-Full_Game-185] - (2026-12-17)

The full game on polybots-engine (docs/tribes-maps/DESIGN.md section 3, stage 4): every tribe, unit, terrain,
improvement and action kind the engine offers, keyed by raw game id. Opt-in with `POLYVISION_FULL_GAME=1`; it needs
combat, `POLYVISION_ENGINE=polybots`, `POLYVISION_ANY_SIZE=1`, the polytopia_2_15 rules and the seven econ extra
families (BUILD_ROAD, DISBAND, BURN_FOREST, DESTROY, MAKE_VETERAN, HEAL_OTHERS, CONVERT). With the flag off nothing
changes (every existing test passes unchanged). Contract suffix: environment `+full_game_v1`.

### Observation (`environment_contract.py`, `full_game.py` new, `tools/arena_bot.py`)
- 118 new planes after the polybots extra planes, before the board mask: unit kinds by raw id that the 11 mapped
  kinds miss (naval, special-tribe and giant units), ice / wetland / mangrove terrain, the climate one-hot,
  resources 7-9, unmapped improvements, 8 tile-effect and unit-effect bit planes, embarked units and passengers,
  and two city overflow planes (territory and home tiles of own cities beyond the 9 city slots).
- New scalars after the tribe block: overflow cities / 10, own cities / 20, researched techs outside the mapped
  set, and met / at peace per seat offset 1-3.
- Cities beyond 9 are no longer hidden: their actions stay legal (the overflow planes describe them).
- Special tribes are identified by the existing tribe one-hots (tribe inputs, polybots extra inputs).

### Actions (`register_env.py`, `action_types.py`, `any_size.py`)
- New families, appended after the extra families so every existing global id and action-type row keeps its
  index, named by raw game id: GAME_TRAIN/U<id>, GAME_BUILD/B<id>, GAME_RESEARCH/T<id>, UPGRADE/U<id> (39-46),
  CLEAR_TILE_EFFECT/E<id>, tile families DISEMBARK, FREEZE_AREA, BREAK_ICE, EXPLODE, BOOST, DECOMPOSE, SWARM, and
  DECLINE_PEACE per seat. Diplomacy reuses the 2.15 OFFER_PEACE / ACCEPT_PEACE / BREAK_PEACE / BUILD_EMBASSY per
  seat families (seat offset from the engine's `opponent` field).
- Build options 10 / 14 map to CLEAR_FOREST / GROW_FOREST (engine check: 10 turns forest into field, 14 the reverse).
- The fishing mask is off under the flag (fast and slow encoders).
- Translator (`full_game_move`) and canonicaliser branches for each family; the any-size integer columns carry the
  true tile of every tile family (the float features use coordinate 0).

### Warm start (`init_from.py`)
- New planes, scalars and action-type rows start at zero, so econ11 warm-starts with equal value and logits on
  positions where no new action is legal (elsewhere only the legal-set summaries `actions.*` of the extra inputs
  differ: `n_legal_log`, `only_end_turn`, the per-family counts). `_type_row_pairs` builds
  the source table at the source's own board size.
- `checkpoint_interface` records `POLYVISION_FULL_GAME=1` for full-game checkpoints; the flag is growable.

### Tests (`tools/tests/test_full_game.py`, new: 19 tests)
- Catalog and layout, flag resolution, engine forest check, observation block on special tribes, translator
  coverage on special-tribe water-map games (dev seeds 1-60: nothing dropped but Resign / EndMatch, canonicaliser
  round trip, no collision), city overflow with 12 cities, fishing on a lakes map, econ11 warm start (zero rows,
  equal value / logits, fast encoder equals slow).

### Known gaps
- The vectorised batched kernels fall back to the legacy path under the flag (slower).
- DISEMBARK is a tile family (the engine gives only the source tile).

### Review fixes (adversarial review of stage 4)
- The full game translates the monuments always (building planes and Build moves), so `enable_full_game` now
  refuses to start without `POLYVISION_POLYBOTS_MONUMENTS=1` instead of changing the observation behind the version
  (a warm start from a source without monuments would not have been function-preserving).
- It also always offers DIPLOMACY research: `polybots_environment_version` now adds `+diplomacy_tech_v1` to a
  full-game version, so the checkpoint's interface records it and a league snapshot without it gets the DIPLOMACY
  mask as in a `POLYVISION_POLYBOTS_DIPLOMACY_TECH=1` run. Versions without the full game are unchanged.
- `test_wrapper_part_of_the_observation_is_econ11s` allowed only `actions.n_legal_log` to differ where the legal
  set grows; on special tribes `actions.only_end_turn` differs too (expected). It now allows the `actions.*`
  legal-set summaries.
- New regression tests: `Econ11SpecialTribesMixedBatchTest` (econ11 warm start on Aquarion / Polaris vs Elyrion /
  Cymanti on a lakes map, full-game planes set, value and logits equal within 1e-5 when scored in one batch with
  14x14 rows that have new actions and more legal slots) and `test_monuments_required_and_diplomacy_in_the_version`.
- Checked, no change needed: fast encoder equals slow on 2,400 special-tribe water-map positions (dev seeds 61-100,
  every new family present), integer columns carry each full-game tile family's decoded tile, overflow cities'
  BUILD / LEVEL_UP / RESOURCE_GATHERING / SPAWN all canonicalise and stay legal, the privileged critic warm start
  zeroes the full-game planes and scalars, PeaceRequestResponse option 1 = accept (as the champion port reads it).
- Noted, not changed (pre-existing, stage 3): the integer src / tgt of BUILD_ROAD, BURN_FOREST and DISBAND come
  from the wrapper's feature coordinates and differ from the tile decoded from their global id; econ11's composed
  scorer read the same columns, so changing it would break the function-preserving warm start.

## [Phase2-Env_Any_Size-184] - (2026-12-17)

Board sizes other than 11x11 on polybots-engine (docs/tribes-maps/DESIGN.md section 2, stage 3). Opt-in with
`POLYVISION_ANY_SIZE=1` (combat only); with the flag off nothing changes (every existing test passes unchanged).
Contract suffixes: environment `+any_size_v1`, legal-feature `+legal_int_columns_v1`.

### Environment (`pol_env/Tribes/py/any_size.py`, new; `polybots_env.py`)
- `POLYVISION_POLYBOTS_SIZES="11,14:2,16"`: size mix (sizes 8 or 11..30, optional weights); falls back to
  `POLYVISION_POLYBOTS_SIZE`. A single env plays one size (`POLYVISION_POLYBOTS_SIZE`, else the smallest of the mix);
  the run's padded size P is the largest of the mix.
- Per-size catalog and wrapper with no JVM level: `sized_wrapper` copies the 11x11 wrapper with a fresh
  `GlobalActionCatalog(W, H)`, fingerprint, spaces and empty per-catalog caches. `size_spec` caches the action-type
  table per size (`decode` / `encode` of global ids).
- `AnySizeEncoder` wraps the env's encoder (hook in `__init__` only; the oracle-pinned methods are untouched):
  observation padded to P x P plus a board-mask plane (last plane), then 15 scalars (`ANY_SIZE_SCALARS`: W/30, H/30,
  area/900, seats/4, 6-way map preset one-hot, unclipped turn/30 and log1p(turn)/log1p(60), cities/score/kills per
  area). Legal features gain 3 integer columns (type_id, src, tgt; flat x*H+y on the true board, -1 when the type has
  no tile), computed from the same feature columns econ11's scorer reads, so an 11x11 row reproduces econ11 exactly.
- Decisions per turn: `max(200, round(200 * area / 121))`.
- Checkpoint compatibility: when both versions carry `+any_size_v1`, the geometry keys (map size, observation dim,
  action space sizes, catalog fingerprint, offset hash) and `max_legal_actions` are exempt. The sidecar records
  `supported_sizes` and `any_size_padded_size`.

### Batched pipeline
- `batched/spec.py`: `Spec(size)` (board, layout, obs dims, coordinate scale) cached per size.
- `kernels/legal_features.py`: coordinates use `Spec(side).coord_scale` and distances `side` instead of `/10.0` and
  `/11.0` (identical at 11). The kernel refuses other sizes; those slots take the legacy path, logged by
  `attach_kernels`.
- `scheduler.shard_board_sizes` / `any_size.assign_shard_sizes`: each shard plays one size (an EngineBatch per size,
  every size gets at least one shard). `ppo_ragged` requires `spatial_resnet_any`, adds the 3 columns to the
  legal-feature dim and refuses a multi-size mix with in-process shards (`--shards 1`).

### Network / warm start
- `spatial_any.py`: P is read from the batch width, so one network serves any padded size; the mask comes from
  the mask plane and `board_hw` from the size scalars. `privileged_critic.py` builds the any-size layout for the
  `any` trunk. `init_from.observation_index_map` maps an 11x11 source into the top-left of the padded planes, with
  zero weights for the mask and new scalars; econ11 warm-starts with logits equal within 1e-5.

### Tests
`tools/tests/test_any_size.py` (19): size mix, layout and padding round trips (11/14/16/20/30), per-size catalogs
and decode round trip for 11/14/16/20/30, int columns vs `derive_legal_columns`, compatibility exemption, Spec and
kernel refusal, padding invariance of the network, real envs at 11/14/16/20/30, econ11 warm-start equality, and a
random-policy rollout through `ShardedRaggedScheduler` on an 11+14 mix with `spatial_resnet_any`.

### Known gaps
- The vec kernels stay 11x11; other sizes run the legacy per-slot path (slower).
- Seat count is always 2 (N-player is the next stage); league snapshots of non-any checkpoints and `snapshot_exact`
  are not supported under any-size; an econ11 anchor is refused by interface keys.
- `checkpoint_interface` does not carry `POLYVISION_ANY_SIZE`: set the flag when evaluating an any-size checkpoint.
- The extra action families (DISBAND, BUILD_ROAD, ...) carry tile (0, 0) in the int columns, as econ11's scorer saw.

### Review fixes (adversarial review of stage 3)
- `PrivilegedCritic.diagnostics()` (called by `ppo_update` after every update) viewed the padded any-size planes as
  11x11 and crashed on the first PPO update of an any-size run with a privileged critic. Forward and diagnostics now
  share one `_features` helper; the any-size mask plane is read from the raw observation, before any normaliser.
- `ppo_ragged` refuses `--norm-obs` under `POLYVISION_ANY_SIZE=1` (a running normaliser would rescale the actor's
  mask plane and the W/H scalars it reads the true board from); `ppo.py` (and the lockstep slot machine that runs it)
  refuses `POLYVISION_ANY_SIZE=1`, which only the ragged trainer wires (integer legal columns, a Batch per size).
- `batched.spec.Spec(size).layout` passes `tribe_inputs=False` explicitly: the cached layout read
  `POLYVISION_TRIBE_INPUTS` at first use, so `obs_dim_tribe(True)` could count the tribe block twice.
- Tests: `ReviewRegressionTest` (4) in `tools/tests/test_any_size.py`. Flags-off behaviour unchanged.

## [Phase2-Network_Spatial_Resnet_Any-183] - (2026-12-17)

New network `--network-arch spatial_resnet_any` (optional suffixes `+nseat_value`, `+tribe_guess`), built as
docs/tribes-maps/DESIGN.md section 1 says (stage 2 of the any-tribe / any-size / N-player plan). Opt-in: nothing
changes for any other architecture, checkpoint or flag.

### Network (`py_rl/cleanrl/cleanrl/spatial_any.py`, `SpatialAnyAgent`)
- Trunk `AnySpatialTrunk` (keys `spatial_backbone.stem/res{i}/head` as econ11):
  - a board mask multiplies every conv output, so padding never reaches features, means or maxima;
  - a KataGo global-pooling bias in every residual block (masked mean, size-scaled mean, max of the first 32
    channels -> Linear -> per-channel bias between conv1 and conv2), output layer zero-initialised;
  - one shrink-and-grow level (stride-2 conv 64->128, two 128-channel blocks with their own GPB, nearest x2, crop,
    zero-initialised conv 128->64 added to the full-size features);
  - final pool [masked mean | mean x (sqrt(area)-11)/10 | masked max] -> Linear(192 -> 128): econ11's head on the
    mean third, zeros on the other two.
- Opponent set encoder (DeepSets): the same MLP phi (40 -> 32 -> 32) on each of up to 3 opponent slot vectors, masked
  mean + max, zero-initialised projection added to the scalar branch's first layer. Slot layout:
  `environment_contract.OPPONENT_SLOT_*` (constants only). Until an observation carries the slots, slot 0 is derived
  from the tribe inputs (CHANGELOG 182) and slots 1-2 are absent.
- `+tribe_guess`: CHANGELOG 182's head per opponent slot, input [spatial, scalar, tribe block, phi(o_k)]; slot 0's
  logits go to the existing auxiliary loss, and its detached softmax feeds back through the zero-initialised input.
- `+nseat_value`: a 4-logit seat head; with more than two seats the baseline is 2 p(our seat) - 1, with two seats
  econ11's critic unchanged. The seat count is read from an `n_seats / 4` scalar once the layout has one
  (`n_seats_scalar`); today every row is 2 seats.
- Scorer: [h | type embedding | feature encoder (first 161 columns) | grid at src | grid at tgt] -> econ11's scorer,
  run over slots in chunks of 512. type_id/src/tgt are read from 3 integer columns after the features when the env
  appends them (`POLYVISION_ANY_SIZE=1`, the next stage); until then `derive_legal_columns` (a pure function) computes
  them from the 11x11 global id and feature columns 43:47, exactly econ11's scorer input. Its catalog table is a
  non-persistent buffer: never saved, never copied.
- `board_hw` ([B, 2]) gives each row's true board extent inside the padded planes (P x P, `board_size`).

### Warm start, critic, trainer
- `init_from`: (`spatial_resnet_composed` -> `spatial_resnet_any`) allowed; `+nseat_value` may be added, never
  dropped; `action_type_starts` / `action_type_has_tile` are never copied into the new arch; `head.0` grows 64 -> 192
  columns and a CHANGELOG 182 `tribe_guess_head.0` grows by the 32 phi columns, both with zeros; an input layer that
  cannot be mapped is an error rather than an orthogonal fresh init.
- Privileged critic: `PrivilegedCritic(trunk="any")` under the new arch (version suffix `+any_trunk_v1`);
  `load_privileged_critic_for_init` grows a saved ResNet critic into it (new trunk tensors at their zero init, head
  columns zero), so V is unchanged.
- `ppo_ragged`, `--network-arch spatial_resnet_any`: `--max-legal-actions` is a safety ceiling, default 16384. The
  env keeps 512-wide arrays (vec kernels unchanged) and widens a position above that up to the ceiling
  (`POLYVISION_LEGAL_CEILING`, set by the trainer; `polybots_env.legal_slot_tensors` raises above it);
  `--trim-legal-padding` is forced on so every batch is as wide as its own longest row. A row over the ceiling in
  the update store raises naming its batch and store rows. Sidecar: `network_arch_version`, `legal_ceiling`.
- `ppo_batched --new-param-lr-mult M (default 3) --new-param-lr-updates N` (ragged, with `--init-from`): the
  parameters the warm start left fresh go in a second Adam group at M x the rate for the first N updates
  (`param_groups.py`); the names are kept in the resume bundle. Off by default (one group, as before).

### Validation (`tools/tests/test_spatial_any.py`)
- econ11 warm-started into `spatial_resnet_any+nseat_value+tribe_guess` with the tribe inputs on: same logits and
  value as econ11 to 1e-5 on real positions (dev seeds 5001-5006), row by row, in padded legal batches, and with the
  board padded to 16x16 plus the integer legal columns; the any-trunk privileged critic grown from econ11's gives V.
- Masked-pool invariance across padding 11/14/16/30 (float64, all zero-init parameters randomised); opponent
  encoder permutation invariance with 1/2/3 opponents; chunked == unchunked; 3000 legal actions forward and
  backward; init_from round trip composed -> any -> any; second-group learning rates; the legal ceiling.
- Smoke (diagnostic): 4-iteration ragged runs from econ11 with legacy and vec kernels finish.

### Stage review fixes (Dec 17)
- Batched pipeline (`batched/wiring.py`): every slot was packed into `spec.MAX_LEGAL` (512) rows, so a position the
  legacy catalog widened up to the safety ceiling crashed there (numpy broadcast error) under `--kernels all=vec`.
  `padded_slot_arrays` now packs such a slot exactly as wide as `legal_slot_tensors` widens it (512 otherwise, so
  nothing changes without the ceiling). Diagnostic check: a ragged run with the env base width shrunk to 32 trains
  through widened positions (widths 64/96) with the same statistics as the 512-wide run.
- `--new-param-lr-updates N` gave N - 1 boosted updates: ppo_ragged's iteration counter is 1-based and
  `set_learning_rate` takes a 0-based index; the trainer now passes `it - 1`.
- The trunk masks its input planes too, not only every conv output: values stored on the padding (for example
  `--norm-obs` turning padded zeros into -mean/std) no longer reach the board's edge tiles through the stem's 3x3
  window. Unpadded rows are unchanged (x * 1 == x), so the econ11 equality holds as before.
- `POLYVISION_POLICY_TRIM=1` (approximate, opt-in) took any composed legal_features policy and called
  SpatialResNetAgent-only methods: it now leaves `spatial_resnet_any` on its own chunked forward.
- `[INIT_FROM]` labels the any-arch grown input columns as such (they were printed as "action ids ... first rows").
- Regression tests in `tools/tests/test_spatial_any.py` (`ReviewRegressionTest`, and the padding-junk test now asserts
  exact equality).

## [Phase2-Combat_Tribe_Inputs-182] - (2026-12-17)

Ported from origin/main (PR #53, written there as CHANGELOG 123) onto the econ line; the text below is main's entry
as written, followed by "Port to the econ line". References to entries 112-124 below are main's numbering.


### Scope (combat only, opt-in: `POLYVISION_TRIBE_INPUTS=1`, `--opponent-tribe-aux-coef`; Phase 1 and every default are untouched)
- New observation inputs, the last 50 scalars:
  - a one-hot of the tribe the policy plays (always shown);
  - a one-hot of the opponent's tribe, zero until first contact;
  - `opponent_met` (1 once we have met it);
  - the opponent's score / 1000, zero until first contact;
  - `climate_seen_*`: for each tribe, 1 once we have explored a tile of its climate. In polybots-engine every tile
    has a climate, the tribe whose land it is, visible once explored as in the real game. So the opponent's land can
    show before contact; with random play it does on 67% of pre-contact steps.
    - Encoded as 16 flags, not 16 spatial planes: the guess needs which tribes' land we have seen, not where, and
      planes would add 1,936 mostly-zero inputs and widen the ResNet's first layer.
    - Flags, not shares of the board: a few foreign tiles out of 121 are worth about 0.02. An offline probe
      (pre-contact steps from 160 random-play games, a small MLP, Adam 2.5e-4, 4,000 steps of 10) reached 29%
      held-out accuracy with shares and 84% with flags (own tribe alone: 29%).
    - The arena's turn message carries the same `climate` tile plane (`tools/arena_bot.translate` counts it).
    - The Tribes engine has no climate: zeros there.

  A single network can then play by its own tribe and adapt to the opponent's once it knows it. Before, it saw only
  its starting tech and units and the enemy units it had seen. (Run 1 as Oumaji got better as Oumaji and worse as
  Bardur, which suggests it mixed the tribes up.)
  - First contact is the real game's rule. polybots-engine `src/viewer.rs` shows tribe and score only for
    `known_players`: the first sight of a unit or of territory on our own turn, or a diplomatic message / embassy.
    The arena's player table is the same view, and its messages carry nothing more. The Tribes engine uses
    `Tribe.tribesMet`, the same rule under the 2.15 rules. `PythonEnv.setTribesMetDetail` adds it to the tribe
    JSON, only with the flag on.
  - The one-hots cover the real game's 16 tribe ids (2..17, the rule data's and the arena's), so the same inputs
    work on the Tribes engine (its 12 tribes, `TRIBES_ENGINE_TO_GAME_TRIBE`), polybots-engine, the arena and the
    special tribes.
  - polybots-engine: tribes come from the game's setup (`EngineGame.tribe_pair`) for the learner, a snapshot in
    the other seat, the privileged critic and `tools/evaluate_polybots.py`. `tools/arena_bot.translate` writes
    `gameTribe` / `met` into the tribe records only with the flag on, so the dict without the flag is
    byte-identical.
  - The privileged critic's view shows the opponent's tribe from turn 1 (`revealOpponentTribe`).
- Contract: the environment version gains `+tribe_inputs_v3`, after `+unit_status_v1`. v1 and v2 were local-only
  smoke layouts without the contact rule or the climate; they are refused. Observation 6,695 -> 6,745 under the
  2.15 rules (7,300 -> 7,350 with unit status).
- Opponent-tribe guess (opt-in, `ppo.py --opponent-tribe-aux-coef C`, needs the tribe inputs and
  `--privileged-critic`):
  - A 16-way head is trained with weight C on the cross-entropy to the opponent's true tribe. It reads the
    policy's fused features and, directly, the 50 tribe inputs. On a warm start the trunk reads those inputs through
    zero weights, so without the direct path the head could not use the climate at first. The label comes from the
    privileged observation and is used in training only.
  - Its detached softmax is added to the scalar branch's first layer, so the policy can act on a guess before
    contact.
  - `network_arch` gains `+tribe_guess`, so every loader rebuilds the head and older code refuses the checkpoint.
  - Head and input weights start at zero, so a warm start plays exactly like its source. `--init-from` may add the
    head and never drops it.
  - Logged: `tribe_guess/cross_entropy`, `acc_precontact`, `acc_postcontact`, `steps_*` and
    `acc_precontact_turn_NN`, from each update's first epoch (`py_rl/cleanrl/cleanrl/tribe_guess.py`).
- Checkpoints without the inputs:
  - `--init-from` remaps the scalar input layer with zero weight on the new inputs (new layout block
    `tribe_scalar`), so the warm-started policy chooses exactly as its source.
  - `--init-from-reset auto` no longer resets the critic when the versions differ only by the tribe-input suffix.
  - The privileged critic grows its scalar input the same way, including its observation-normalisation statistics.
  - On polybots-engine, `--init-from` takes the checkpoint's interface but may add tribe inputs
    (`use_checkpoint_interface(growable=...)`). It never removes them, and evaluation still follows the
    checkpoint.
  - League snapshots without the inputs still play on both engines: `combat_selfplay.without_tribe_inputs` drops
    the block before their network sees the observation. `polybots_env.load_snapshot` now checks such a snapshot
    against the adapted interface; before, it would have been refused and silently left out of the league.
- Every tool that encodes observations takes the setting from the checkpoint:
  - `tools/evaluate_combat.py`
  - `tools/evaluate_combat_h2h.py` (follows A; a B without the inputs is adapted)
  - `tools/evaluate_polybots.py`
  - `tools/arena_bot.py`
  - `tools/play_vs_agent.py` (recorded with each saved game)
- `tools/evaluate_polybots.py`: `--learner-tribe` (default 4 Bardur) and `--opponent-tribes` (default 7 13 10),
  recorded in config.json. The defaults reproduce the earlier schedule.
- `cluster/cloud/train.sh`: `TRIBE_INPUTS=1`, `TRIBE_GUESS=C`, `LEARNER_TRIBES`, `OPPONENT_TRIBES` (game tribe
  ids). `launch.sh` saves them with the run's settings.
- Fix: `--init-from` remapping an input layer failed when the agent was on a GPU (MPS/CUDA). The source tensor is
  now moved to the target's device first. CPU runs were not affected.
- Docs: docs/environment.md "Combat tribe inputs", docs/polybots-engine.md.

### Validation
- `tools/tests/test_combat_tribe_inputs.py` (18 tests):
  - pure:
    - layout and sizes, version suffix (v1 refused), combat-only, the tribe table against `arena_bot.TRIBE_TO_OURS`
      and the rule-data names;
    - the encoder in both seats, before and after contact, revealed for the critic, failing closed without a
      contact state;
    - the arena translation with and without the flag, met and not met (special tribes keep their id), and its
      climate counts over explored tiles only;
    - warm starts with identical logits and value (atol 1e-6), with and without adding the guess head;
    - the privileged critic with identical V;
    - the league adapter;
    - the guess head: architecture names, the guess changing the policy once non-zero, the cross-entropy reaching
      the head and trunk but not the detached input, `--init-from` refusing to drop the head, the loss and the
      accuracy by contact and turn.
  - Tribes engine (`POLYVISION_RUN_JAVA_TESTS=1`):
    - 10 league games with seat swap 0.5, random play;
    - at every step, the one-hots, met bit and score match the engine (`tribesMet`, types, score): zero before
      contact, the true tribe after, in both seats;
    - the privileged observation always shows the opponent;
    - the climate block is zero (no climate on this engine);
    - flag off: 6,695 values, no suffix, no `tribesMet` in the JSON.
  - polybots-engine (engine_fast too):
    - the same check against the view's player table and the game's setup, learner Oumaji or Bardur against
      Imperius / Xin-xi / Oumaji, both seats, before and after contact;
    - the climate block equals the view's explored climate counts at every step, and the opponent's land shows
      before contact in some games;
    - a snapshot without the inputs loads through `load_snapshot` and plays.
- Flag off, unchanged:
  - polybots golden traces (default and riders interfaces, fresh JDK 11 build) pass;
  - Phase 1 trajectory and feature hashes (`tools/hash_env_trajectory.py --steps 1500`, seeds 7 and 11) are
    identical to main.
- `d332k_sp` and its warm start with the inputs and the guess head, on real polybots-engine turns: 240 decisions
  (Bardur and Oumaji against Bardur, Imperius and Xin-xi, both seats). The largest logit difference was 0.0, with
  the same argmax every time.
- Smoke (diagnostic): `cluster/cloud/train.sh` from `d332k_sp` with `TRIBE_INPUTS=1 TRIBE_GUESS=0.5
  LEARNER_TRIBES=4,10 OPPONENT_TRIBES=4,7,13,10`, league on, MPS, 4 envs, 131,072 steps.
  - Exit 0; sidecar `spatial_resnet_composed+tribe_guess`, `+tribe_inputs_v3`, 6,745.
  - `d332k_sp` stayed in the league as an old-interface snapshot.
  - Pre-contact guess accuracy in the last quarter of updates: 52.9% over 3,074 steps (chance 25%; first quarter
    32.0%; all 40.3% over 10,987).
  - By turn (last quarter): turn 0 41%, turn 1 49%, turn 2 55%, turn 3 63%, turn 4 67%.
  - After contact: 85.0%. Cross-entropy 2.17 -> 0.71.
  - Earlier smokes on the way, each 32-65k steps and at chance before contact: v2 with no climate (25.4%); climate
    as shares of the board (23.9%); with the direct path and the balanced loss but shares (28.5%). The offline probe
    above explains the last one.
- Board size: the network is fixed at 11x11 (`spatial_agent.BOARD_WIDTH`, the privileged critic, the arena and
  evaluator checks), so a larger board for more pre-contact steps would need a new network. Before contact is about
  8% of learner steps here.
- The existing suites pass: polybots env and speed, arena bot, unit status, init-from, seat swap, optional rules,
  anchor KL, PPO options, resume, learner speed, and the CI tests.

### Review fixes
- `--privileged-critic` without the tribe guess no longer drops `POLYVISION_PRIVILEGED_OBS` (the clearing `elif` had
  moved under the tribe-guess `if`); the setup is now `ppo._configure_privileged_obs_and_tribe_guess`, with a test.
- Tribes engine: contact means the opponent's id is in `tribesMet`. Under `tribes_2020` a tribe meets itself at load,
  which showed the opponent's tribe and score from turn 0.
- `--teacher checkpoint:...` cannot anchor a tribe-input run with a checkpoint trained without them (different
  `observation_dim`; `anchor_kl.check_interface` refuses it). There is no tribe-input adapter for anchors yet.

### Merge with main (polybots extra inputs 117, monuments 121, fast paths 116)
- Written as entry 113; renumbered 123 at the merge (main's 113 is World_Search). The contract suffix stays
  `+tribe_inputs_v3`: nothing changes for a checkpoint with only one of the two input sets.
- With `POLYVISION_POLYBOTS_EXTRA=1` too, the tribe inputs follow the extra polybots scalars (they stay the last
  values of the observation) and `+tribe_inputs_v3` follows `+polybots_extra_v1` in the version.
  `observation_layout(..., polybots_extra, tribe_inputs=...)`: tribe inputs are a keyword argument.
- League and evaluation snapshots without tribe inputs drop them before main's unit-status / extra-input ranges
  (`SnapshotOpponent._strip_inputs`, `act_batch` included); `load_snapshot` checks them after main's monuments and
  unit-status adaptations. `use_checkpoint_interface` growables: main's list plus `POLYVISION_TRIBE_INPUTS`;
  `init_from` "auto" keeps the critic when only tribe inputs are added (main's `_reward_version`).
- polybots: a tribe-input seat bypasses main's turn memo (the translation depends on the game's tribes) and the
  fast encoder hands tribe-input wrappers to the slow path. `polybots_env.seat_move` gives the game's tribes only
  to a `PolicySeat`, so the search's candidate seats (`move(turn, turns_ended)`) still play through
  `evaluate_polybots.play_game`.
- `evaluate_polybots.py --learner-tribe` is main's (a tribe name); this entry's `--opponent-tribes` (game ids) stays.

### Port to the econ line
- Cherry-pick of PR #53 (`git cherry-pick -m1 3f26f6ff`) onto `exp/devin-econ-roads` @ 5e9f8189. Conflicts resolved:
  import lists unioned; `init_from._reward_version` strips `+monuments_v1`, `+diplomacy_tech_v1` and
  `+tribe_inputs_v3`; `arena_bot.translate(..., diplomacy_tech=None, game_tribes=None)`; the turn-memo key gains
  `tribe_inputs;` only with the flag on (unchanged without); `evaluate_polybots` config keeps the econ fields plus
  `opponent_tribes`; `use_checkpoint_interface` growables are econ's list plus `POLYVISION_TRIBE_INPUTS`.
- The econ line's update body lives in `ppo_update.run_ppo_update`, so main's inline aux loss is not taken; see the
  follow-up items in this entry (aux loss in `ppo_update.py`, ragged trainer, batched kernels, anchor adapter).
- **Aux loss in the shared update.** `--opponent-tribe-aux-coef` is read by `ppo_update.run_ppo_update` (both
  `ppo.py` and the ragged trainer): `TribeGuessAux` on the rollout's privileged observation, the cross-entropy read
  right after each minibatch's forward (before the human-BC forward, which would overwrite the head's logits), added
  with the coefficient outside the critic warm-up, `tribe_guess/*` logged. 0 (the default): nothing runs.
  `ppo_ragged.build_args` runs `ppo._configure_privileged_obs_and_tribe_guess` when the flag or the arch suffix is
  given (adds `+tribe_guess`, needs tribe inputs and `--privileged-critic`).
- **Batched path (vec kernels).** `batched/spec.py`: `TRIBE_DIM`, `TRIBE_SCALARS` (after the coach-v1 observation),
  `OBS_DIM_TRIBE`, `obs_dim(tribe)`, `obs_dim_from_env()`; the sharded scheduler and `ShardedVecEnv` size their rows
  and shared memory with it. `kernels/tribe.py` (new): the 50 scalars vectorised from the tick arrays (player table,
  explored and climate planes) and the game's setup; for the privileged rows on the merged tiles with the opponent
  revealed. No fallback is needed. `wiring`: `wrapper_eligible` accepts the tribe width, `_WrapperConfig` keys on the
  tribe flag and sizes its rows, `ObservePipeline` writes the block after the other kernels, `ObsRequest.game_tribes`
  reaches `translate` and the legacy privileged kernel (`legacy_privileged_vector(..., game_tribes)`, which now sets
  `revealOpponentTribe` as `_info` does; a no-op without tribe inputs). Without the flag every width, key and value is
  as before.
- **Slot machine.** `SlotEnv._observe_gen` passes `game.tribe_pair(learner_seat)`, `_snapshot_move` passes the
  seat's tribes (`pe.seat_move` in batch1 mode); `snapshot_pool.policy_seat_move_gen` and
  `wiring.policy_seat_move_gen` re-express the new `PolicySeat._move` (game_tribes, the tribe bypass of the memo);
  `tools/batched/eval_slots.py` follows `evaluate_polybots.play_game`'s new learner line. Pins re-derived:
  `ORACLE_SOURCE_SHA256` (`_play_opponent`, `_observe`, `_info`) and `POLICY_SEAT_MOVE_SHA256`.
- **Anchor adapter.** `--teacher checkpoint:X` where X has no tribe inputs and the run has them (econ11 as the
  anchor): `anchor_kl.tribe_strip` finds the run's block, `check_interface` compares the versions without
  `+tribe_inputs_v3` and the observation sizes without the 50, `load_anchor` builds X at its own size (tribe inputs
  off for the construction only) and wraps it in `TribeStrippedAnchor`, which drops the columns before each forward.
  Any other interface difference is still refused.
- **Privileged critic with actor pbx.** Checked, no change needed: the tribe block follows both actor-pbx ranges, so
  `actor_pbx_ranges` is the same with and without it, and `load_privileged_critic_for_init` grows econ11's
  `privileged_critic_v2+actor_pbx_v1` by layout with zero weights on the 50 columns.
- `tools/batched/vecenv_parity.py`: configs `rush_tribes` (special tribes, both seats) and `league_tribes`.

### Port validation (diagnostic; dev seeds 5001-5040)
- `tools/tests/test_econ11_tribe_warm_start.py` (new, 6 tests): on 200+ real 11x11 positions (learner tribes 10/4/3/16
  against 7/13/17/5/10, both seats, before and after contact), econ11 warm-started into
  `spatial_resnet_composed+tribe_guess` with tribe inputs gives the same logits over the legal slots and the same value
  as econ11 (atol 1e-5), row by row, in padded batches (trimmed to 32 and the full 512); scrambling the tribe block
  changes nothing at the start; econ11's privileged critic grown by layout gives the same normalised V (atol 1e-5);
  the anchor adapter gives econ11's own logits and KL 0 to the warm start.
- `pol_env/Tribes/py/tests/test_batched_tribe_inputs.py` (new, 7 tests): spec, the kernel on hand-built arrays, the
  vec block equal to the legacy env's observation and privileged view at every learner decision (12 games), and L3
  bitwise parity of the all-vec wired vector env against the legacy one with tribe inputs (rush with special tribes;
  the league with the allfeat 1M snapshot through the strip adapter; the league with a tribe-input snapshot), zero
  fallbacks.
- `tools/tests/test_tribe_aux_update.py` (new, 3 tests): the aux loss in `run_ppo_update` (off: no scalars, the head
  output stays exactly zero; on: logged and the head learns) and the ragged preamble.
- `tools/tests/test_combat_tribe_inputs.py` (from the patch): 22 of 23 pass with `POLYVISION_RUN_JAVA_TESTS=1` (23 after
  the stage review fix below);
  `test_tribes_2020_hides_the_opponent_at_reset` fails identically on origin/main's own 3f26f6ff (Tribes engine,
  `tribes_2020`: a tribe does not always meet itself at load), so it is pre-existing, not a port defect.

### Stage review fixes (Dec 17)
- **The tribe guess in re-implemented forwards.** `batched/opponents/snapshot_exact.ExactForward.encode` (league
  snapshots on the batched path) and `tools/arena_bot.SizedPolicy.logits` (the arena bot above 11x11) called
  `scalar_backbone` directly, so a `+tribe_guess` checkpoint whose guess input had trained off zero lost the guess
  there: the exact forward failed its self-test (silent fall back to batch 1) and SizedPolicy played a different
  policy. `SpatialResNetAgent.scalar_embedding` (new; `encode_state` calls it, same operations) is now used by all
  three. Warm starts and checkpoints without the head are unchanged. Test: `tools/tests/test_tribe_guess_forwards.py`
  (fails on the code before the fix).
- `test_combat_tribe_inputs.test_tribes_2020_hides_the_opponent_at_reset` (Tribes engine, `POLYVISION_RUN_JAVA_TESTS=1`):
  the self-meeting precondition is required in at least one reset instead of every one (seat 1 can list only the
  opponent: real contact at load); the met-bit assertions are unchanged. All 23 now pass.

## [Phase2-Eval_Legal_Overflow-181] - (2026-12-16)

`tools/evaluate_polybots.py` no longer crashes on a position with more legal actions than the checkpoint's
`max_legal_actions` (512): it sets `POLYVISION_EVAL_LEGAL_OVERFLOW=1`, and `polybots_env.legal_slot_tensors` then
widens that position's arrays to its legal-action count instead of raising, and `WrapperEncoder.encode` builds its
features at that width. The legal_features actor scores each candidate on its own, so the width does not change
its choice: with the cap forced down to 24, econ12 5M chose the same action at all 547 decisions of two games
(425 of them over the cap). Training never sets the variable and still raises, since its batches need the fixed
width. This fixes the crashes in the econ11 ladder (514 actions) and econ12's 2M S0 (516). No contract change.
Test: `tools/tests/test_legal_overflow.py`.

## [Phase2-Elo_Window_Resume-180] - (2026-12-16)

The running Elo's game windows (CHANGELOG 179) survive `--resume`: `ppo_ragged.py` writes them to
`<run dir>/elo_window.json` each time it logs `elo/*` and reloads them when resuming, so a restart no longer
empties `elo/games_in_window`. The file can hold a few games past the checkpoint the run resumes from. Logging
only. Test: `tools/tests/test_elo_tracker.py`.

## [Phase2-Running_Elo-179] - (2026-12-16)

Running Elo on W&B for ragged runs (`combat_metrics.EloTracker`, logged once per rollout from `ppo_ragged.py`).
`POLYVISION_ELO_ANCHORS` (`launch_lever_run.py --elo-anchors`, default `champion_polybots=1000`) names league
opponents with fixed ladder ratings. From the last 300 training games against each, the trainer logs
`elo/estimate` (maximum-likelihood Elo against those ratings, win 1 / timeout 0.5 / loss 0, one virtual draw per
anchor as in `tools/league_ladder.py`), `elo/score_<opp>` and `elo/games_<opp>`. Training games sample actions,
so this is a diagnostic that tracks progress, not a ladder rating. Plot it against wall-clock time in W&B to see
Elo per hour. Logging only: no contract bump. Test: `tools/tests/test_elo_tracker.py`.

## [Phase2-Econ_End_Stats-178] - (2026-12-16)

Per-game economy stats on W&B for polybots combat runs (`polybots_env.econ_end_stats`, called from `_end_info`).
Each finished game's final info gets `combat_end_raw_*` keys, which `combat_metrics.CombatMetrics` already logs as
`combat_end_raw/<key>_last100` and `_ema`: `numCities_ours`, `roads_ours` (road tiles in our territory),
`giants_ours`, `city_level_mean_ours`, `city_level_max_ours`, `city_level_sum_ours`, `cities_level5plus_ours`,
`connected_ours` (cities connected to the capital, the capital not counted, from the learner's last own view) and
`ruins_examined_ours` (EXAMINE actions this game, counted by `CombatReward`). Logging only: rewards, observations
and actions are unchanged, so no contract bump. Test: `tools/tests/test_econ_end_stats.py`.

## [Phase2-Focus_Rewards-177] - (2026-12-16)

Opt-in combat reward terms from Devin's review of econ11's games (`pol_env/Tribes/py/focus_rewards.py`; every weight
defaults to 0, so existing runs are unchanged). `POLYVISION_COMBAT_REWARD_<NAME>`:
- `ruin_step`: per learner unit MOVE onto a ruin tile, each ruin tile at most once per game.
- `ruin_examine`: per EXAMINE (examine ruins) action.
- `city_level_focus`: at our END_TURN, per level an own city reached this turn (cities held at the turn's start),
  weight x (level - 2)^2: level 3 pays 1, 4 pays 4, 5 (a giant) 9. Convex, so growth concentrated in one city beats
  the same population spread over several (on top of `level_up`'s linear pay).
- `focus_build`: on a BUILD or RESOURCE_GATHERING (farms, monuments, every building) with at least 2 own cities,
  weight x clip(that city's level - mean own city level, -2, 2).
- `village_bounce`: penalty when a learner unit standing on a village that is not ours moves off it while no enemy
  unit is visible, last seen or possibly hidden (polybots_extra memory planes `memory.last_seen_enemy`,
  `memory.enemy_ghost`) within `village_bounce_radius` (parameter, default 3; 0 = whole map) tiles of it.
The view-based terms are polybots only; `city_level_focus` reads the combat state. All five are act-time
(`batched/kernels/reward_split.py`). `tools/batched/launch_lever_run.py --focus 1` sets ruin_step 0.5, ruin_examine
1.0, city_level_focus 0.5, focus_build 0.3, village_bounce 1.0 (radius 3). Rewards only: no observation or action
change, so no contract bump. Test `tools/tests/test_focus_rewards.py`.

## [Phase2-Econ_Probe-176] - (2026-12-15)

`tools/econ_probe.py`: the roads/farms probe of Kevin's econ runs. It runs `tools/evaluate_polybots.py` with the same
arguments (so the same games) and adds `roads_turn`, `end_roads`, `end_connected` and `end_farms` to each
`episodes.jsonl` row, read from the learner's own view with `econ_rewards.Board` (the board the econ rewards read), then
writes `econ_probe_summary.json`. On v7 it reproduces Kevin's probe exactly (13/40 Roads at turn 12.3, 0.88 roads,
1.95 farms, 0 connected). Evaluation only; training and `evaluate_polybots.py` are unchanged.

## [Phase2-Econ_Preset_Roads-175] - (2026-12-15)

`tools/batched/launch_lever_run.py --econ 5` (Run R): econ preset 4 (v7's) with stronger road terms. `ECON_CONNECT`
6.0 -> 15.0, `ECON_CONNECT_PROGRESS` 0.8 -> 2.5, `ECON_TECH_MISSED` 2.0 -> 3.0, and `ECON_WINDOW_END` 14 (the default)
-> 10, so the Roads purchase bonus and the missed-tech penalty apply on turns 4-10. Farm, road-attack and boost terms
are as in preset 4. Why: in a 40-game probe vs the champion (seeds 5001-5020, both seats), v7 researched Roads in
13/40 games, built 0.88 roads/game and connected 0 cities; road rewards were about 4-5% of its return. Reward weights
only, set by the launcher's environment: no observation, action or network change, so no contract bump. Presets 1-4
are unchanged. Test `tools/tests/test_launch_lever_run.py`.

## [Phase2-WandB_Step_Is_Global_Step-174] - (2026-12-15)

`--track` (CHANGELOG 166) and `tools/wandb_backfill_tb.py` log every W&B row with `step=global_step`, so W&B's own Step
axis is the environment step instead of the number of rows logged (one per iteration, about 4,500 steps). The
`global_step` metric and `define_metric("*", step_metric="global_step")` stay. Rows go out in step order and a resumed
run sends only steps after its checkpoint, so the steps W&B receives always increase. A run that already logged rows
the old way keeps them at its first few Step values. Logging only: training is unchanged.
`py_rl/cleanrl/cleanrl/wandb_track.py`, `tools/wandb_backfill_tb.py`; test `tools/tests/test_wandb_track.py`.

## [Phase2-Critic_Actor_Extra_Inputs-173] - (2026-12-15)

Opt-in, ragged trainer only (`POLYVISION_PRIVILEGED_CRITIC_ACTOR_PBX=1`, needs `--privileged-critic` and
`POLYVISION_POLYBOTS_EXTRA=1`). The privileged critic's input is the unfogged merged view, but its extra polybots block
(123 planes and 240 scalars: unit kills and stats, threat maps, city levels and `own_city_connected`, enemy techs,
memory, legal-move counts including road tiles) was always zero, to save a third of a step. With this on, that block
is copied from the actor's own observation of the same row (fogged, but already computed, so no extra cost) when the
update batch is built (`ragged_update_host`, rollout rows and bootstrap rows). The rest of the input stays unfogged.
At `--init-from`, a loaded critic saved without it gets its first-layer weights on the block zeroed
(`zero_actor_pbx_weights`; a critic that never saw the block already has them at zero), so V(s) is unchanged at the
start (with `--norm-obs`, the block's normaliser statistics restart at mean 0 / var 1). The critic version in the
checkpoint sidecar gains `+actor_pbx_v1`, and a critic saved with it is refused (`--init-from` or `--resume`, ragged
trainer and `ppo.py`) unless the run merges the block too, so it never silently reads zeros there. Training only: the
policy, its checkpoint and evaluation are unchanged. `ppo.py` does not merge the block.
`py_rl/cleanrl/cleanrl/privileged_critic.py`, `py_rl/cleanrl/cleanrl/ppo_ragged.py`; tests
`tools/tests/test_critic_actor_pbx.py`.

Why: the critic had no input saying whether a city is connected, so it had to infer connections from the road plane
and city territory, through 3 small conv blocks. That is a weak value signal for road building, the behaviour the econ
rewards (CHANGELOG 167-172) are trying to teach.

## [Phase2-Anchor_Boost_Families-172] - (2026-12-15)

The anchor exploration boost (CHANGELOG 171) takes several groups, each with its own eps, applied in turn: a later
group takes its eps from the already boosted distribution, so a research group is not diluted across many road tiles.
`POLYVISION_ANCHOR_BOOST_FAMILIES` (comma-separated action families, e.g. `BUILD_ROAD`) adds one group holding every id
of those families' catalog blocks, and `POLYVISION_ANCHOR_BOOST_FAMILY_EPS` (default 0.1) sets its eps, split over the
legal ones in each row. Unknown families stop the run. Training only, opt-in; without the variable nothing changes.
`py_rl/cleanrl/cleanrl/anchor_kl.py`, `py_rl/cleanrl/cleanrl/ppo_ragged.py`; test in `tools/tests/test_anchor_boost.py`.

Why: in v4 (research boost only) Roads started being bought, but road building and city connection rewards stayed
near zero (~196k steps: econ_connect 0.03/game, econ_connect_progress 0.09, phi_road 0.015).

## [Phase2-Anchor_Exploration_Boost-171] - (2026-12-15)

Opt-in targeted exploration for the ragged trainer's KL anchor (`--teacher checkpoint:PATH`, CHANGELOG 160).
`POLYVISION_ANCHOR_BOOST_TECHS` (comma-separated research techs) and `POLYVISION_ANCHOR_BOOST_EPS` (default 0.1)
move eps of the anchor's probability onto those RESEARCH actions, split over the ones legal in the row, on rows where
any is legal. The KL(anchor || pi) term then pulls the policy's probability on them toward eps, and decays with
`--teacher-coef` / `--teacher-decay-frac`. Training only: no checkpoint, observation, action or reward change. Without
the variables, nothing changes. Ids come from the run's catalog, checked against the action space size.
`py_rl/cleanrl/cleanrl/anchor_kl.py` (`set_boost`, `boosted`); tests `tools/tests/test_anchor_boost.py`.

Why: with the econ rewards (CHANGELOG 167-170), v1-v3 never bought Roads or Farming. A diagnostic on v2's 572k
checkpoint (sampled policy vs champion, seeds 5001-5010, both seats) found 689 decisions in turns 4-14 with Roads or
Farming offered. The policy's median probability on them was ~1e-9, and 100% of those decisions were below 0.1%, so
the action was never sampled and its reward never seen. A larger global entropy coefficient would barely move that.

## [Phase2-Econ_Missed_Fallback-170] - (2026-12-15)

`econ_tech_missed` (CHANGELOG 167): when the tech due next is not offered yet (Roads needs Riding, Farming needs
Organization), the penalty now uses the other tech if it is offered and not owned. Before, a learner with
Organization but no Riding (arm 3 always has Organization) was never penalised, because Roads was due and not on
offer. This changes econ_tech_missed only when its weight is nonzero; no other change.

The v3 econ run (kevin_lev_econ4_3, from v2's last checkpoint) uses it with a 1.0 penalty at 1x the price, and
POLYVISION_COMBAT_UNUSED_TECH_EXEMPT=ROADS,FARMING, so arm 3's unused_tech no longer penalises a road or farm tech
that waits for stars. In 572k steps, v2 bought neither tech once.

## [Phase2-Econ_Tech_Multiples-169] - (2026-12-15)

Two econ parameters (CHANGELOG 167), defaults unchanged: `ECON_TECH_BONUS_MULTIPLE` (default 2) is the stars needed,
as a multiple of the price, for the Roads / Farming purchase bonus (0 or 1: any purchase in the window pays), and
`ECON_TECH_MISSED_MULTIPLE` (default 2) is the multiple that triggers the missed-tech penalty. In the first econ
run (kevin_lev_econ2_3, 200k steps) the bonus never paid: buying at 2x price needs about 12 stars for a tier-2 tech,
but arm 3's `star_hoard` penalises holding more than 8, so the state came up about once in 6 games and the agent
never bought either tech. The v2 run pays the bonus on any purchase in the window and keeps 2x as the penalty
trigger.

## [Phase2-Ragged_Combat_Charts-168] - (2026-12-15)

The fast trainer (ppo_ragged.py) now logs the per-game combat charts ppo.py logs. The lever runs had 91 W&B keys
against 315 for a winter ppo.py run. The finished games' final infos already reached the trainer
(`RaggedBatch.final_infos`); only combat/*_rate_last100 was read from them. Logging only: no reward, observation,
action or update change, and no contract change.

- `py_rl/cleanrl/cleanrl/combat_metrics.py` (`CombatMetrics`) is ppo.py's finished-game block, ported:
  combat_outcome/* (_ema, _last100, _last500), combat/{o}_rate, episode_end_potential(_last100), the end-of-game
  distance / contact / city charts, combat_end_raw/*, combat_reward_component/* and combat_reward_share/* (_ema with
  alpha 2/101, _last100), charts/episodic_return / episodic_length (+ _last100, from the rollout rows). It logs once
  per rollout, where ppo.py logs on each env step on which a game finished, so combat/{o}_rate and
  combat/episode_end_potential are means over the rollout's finished games.
- League: `LeagueStatsTracker` gains league/loss_rate/<opp>, league/timeout_rate/<opp> and
  league/tribe_{share,win_rate,loss_rate,timeout_rate}/<tribe>, ported from the winter branch's CHANGELOG 126, which
  is not on this branch. ppo.py picks these up too. Ragged now logs league/* whenever POLYVISION_COMBAT_LEAGUE is on,
  not only under a league mix, and uses POLYVISION_COMBAT_LEAGUE_PFSP_POWER as ppo.py does.
- `losses/agent_grad_norm` (ppo_update.py, so both trainers): the pre-clip gradient norm, mean over minibatches.
- Ragged: charts/max_legal_action_count / _fraction, perf/rollout_main_cpu_s, and charts/shaping_scale on every
  rollout (the schedule times the static POLYVISION_COMBAT_REWARD_SHAPING_SCALE).
- Not ported: research/* and tactical_mistakes/* (only the Java Tribes env produces them; on polybots ppo.py logs
  constant zeros) and combat_tech_turn/* (polybots never emits it). The 8 lever runs trained before this change
  cannot be backfilled with these charts: no per-game data was saved.

## [Phase2-Econ_Roads_Farming_Rewards-167] - (2026-12-15)

Opt-in reward terms for the mid-game economy: buy Roads, then Farming, once the stars allow it; connect cities to
the capital; build roads toward the enemy; place farms that grow cities; level the capital toward giants. New module
`pol_env/Tribes/py/econ_rewards.py`, called at the end of `register_env._combat_event_rewards` (the single-env and
batched/ragged paths share it). Every weight defaults to 0, and with all of them 0 the module returns nothing and
reads nothing, so existing runs and the slot-machine oracle pins are unchanged. No contract change: observation,
action space and network are unchanged.

Weights (`POLYVISION_COMBAT_REWARD_<NAME>`); components are logged under the term in parentheses:
- `ECON_TECH_FIRST` / `ECON_TECH_SECOND` / `ECON_TECH_FARM_FIRST` (econ_tech): one-time payment for buying Roads or
  Farming between turns `ECON_WINDOW_START` and `ECON_WINDOW_END` (defaults 4 and 14) while holding at least twice its
  price. Roads first pays FIRST, then the other pays SECOND. Farming first pays FARM_FIRST, or FIRST in the farm case
  (at least `ECON_FARM_CASE_CROPS` unfarmed crops in our territory and a capped total road gap to our cities of at
  least `ECON_FARM_CASE_GAP`; defaults 4 and 6).
- `ECON_TECH_MISSED` (econ_tech_missed): -w at END_TURN when the due tech was affordable at 2x and was not bought.
- `ECON_CONNECT` (econ_connect): +w once per city when it becomes connected to the capital, paid on the BUILD_ROAD
  that connects it (the decision board with that road added). A city found connected later some other way (the
  engine's city_connected plane, else a road BFS) is paid then, only if it was already ours at the previous decision.
- `ECON_CONNECT_PROGRESS` (econ_connect_progress): on a BUILD_ROAD, w x the drop it makes in our cities' road gaps to
  the capital network (a 0-1 BFS over our and neutral explored land; each gap capped at `ECON_GAP_CAP`, default 8).
  Both gaps come from one board at the action, so opponent moves, captures and fog reveals never enter it.
- `ECON_ROAD_ATTACK` (econ_road_attack): +w for a road on a frontline tile (nearer an enemy city than our nearest
  city), doubled if it also shortens any city's (uncapped) gap, at most `ECON_ROAD_ATTACK_CAP` (default 4) per game. Meant to replace
  `FRONTLINE_ROAD`.
- `ECON_FARM` + `ECON_FARM_LEVEL` x min(city level, 4) + `ECON_FARM_LEVELUP` (econ_farm): for a farm, with the
  level-up bonus when its +2 population reaches the city's next level.
- `ECON_CAPITAL_LEVEL` (econ_capital_level): +w at END_TURN for each capital level of 3 or more reached this turn.

Turns: the learner's turn is its turns ended before the action, plus 1 (the econ state keeps that count per game). A
turn the env ends after a non-END_TURN action (the decision cap, or no legal move left) runs the END_TURN terms
(missed tech, capital levels). Unexplored tiles are impassable in the gap BFS.

All terms are act-time (`batched/kernels/reward_split.ACT_TERMS`). Tests: `tools/tests/test_econ_rewards.py`.

## [Phase2-Ragged_WandB_Track-166] - (2026-12-15)

W&B logging for the fast trainer, plus tools to backfill runs trained without it. Until now `ppo_batched.py
--scheduler ragged` (ppo_ragged.py) refused `--track` and wrote TensorBoard only, so none of the batched/ragged runs
(e.g. the Dec 14-15 lever runs) reached W&B. Opt-in and default off: without `--track` nothing changes (the module is
not imported). No contract change: what a checkpoint sees and does is unchanged.

- `--track` (ragged): `py_rl/cleanrl/cleanrl/wandb_track.py` wraps the SummaryWriter (`WandbTee`): every scalar still
  goes to TensorBoard at once and also to one W&B run, x-axis `global_step` (as ppo.py), one W&B row per step, in
  step order. With `--save-model` a row is sent only once a saved checkpoint covers its step (`save` /
  `save_snapshot` call `checkpoint(step)`, which only records the step, so it is safe in the SIGTERM handler), and
  everything at the normal end; so after a crash the W&B run ends at the last checkpoint, where `--resume` restarts,
  and the resumed run continues it with no overlapping or back-tracking steps. The W&B run id is kept in
  `<run dir>/wandb_run_id.txt` (`resume="allow"`). The run starts after the argument checks (a refused launch leaves
  no empty run) and is finished by `close()` at the end, or by `wandb_track.abort_active` (ppo_batched.py, around the
  ragged `main`) after an exception or SystemExit with its exit code (143 after SIGTERM). Config: ppo.py's args, the
  batched options (`batched_*`), the run records of CHANGELOG 163 (`training_reward_weights`, `training_run_config`
  with the `POLYVISION_*` variables), `final_global_step` and `stopped_early`; absolute paths are shortened
  (`scrub_paths`: relative to the repository, else the file name). Non-finite values stay TensorBoard-only. Project
  `--wandb-project-name`, except ppo.py's default "cleanRL" becomes `$WANDB_PROJECT` or "polyAI"; entity
  `--wandb-entity` or W&B's default. Smoke (offline W&B, diagnostic): a 1.7k-step lever-3 run sent steps 556, 1121,
  1677 and its `--resume` to 2.8k continued the same run id with 2235, 2810 (both exit 0), with the charts, losses,
  league and combat scalars and the records.
- `tools/wandb_backfill_tb.py RUN_DIR ...`: uploads a finished run folder's TensorBoard scalars in the same format
  (one W&B run per folder, tag `backfill`, the same `wandb_run_id.txt`, so a later `--resume --track` continues it).
  Event files are read oldest first; a later file (a resume) restarts at the newest checkpoint before its first
  logged step and replaces the earlier points past it (checked on the Dec 15 lever runs: arms 2, 3 and 23 resumed
  from 64100, 123419 and 64021, the checkpoints this picks). Config from the "hyperparameters" and
  "meta/action_interface" texts (paths shortened). A folder already backfilled (`wandb_backfilled.json`) or logged
  live with `--track` (`wandb_run_id.txt` without the mark) is skipped; `--force` backfills it into a new W&B run.
  Folders that fail are reported and skipped (exit 1 at the end); `--dry-run`.
- `tools/wandb_log_eval.py`: polybots combat evaluations (`summary.json` schema `polybots_eval_*`, from
  `evaluate_polybots.py` / `eval_protocol.py`): per-opponent metrics (`<opponent>/win_rate`, ...; snapshot opponents
  as `snapshot:<run>_<file>`, no local path), the folder's `paired.json` as `vs_baseline/<opponent>/...`, a
  per-opponent table, tags `polybots` + `diagnostic`, and the folder as a `polyvision-evaluation` artifact. The
  Phase 1 path is unchanged.
- Review: an independent review with adversarial verification found 9 real issues in the first version (resume
  overlap, re-logging a live-tracked folder, unfinished runs on SIGTERM, a run before the argument checks, batch
  aborts, the merge cut, snapshot labels, local paths); all are fixed above and covered by tests.
- Tests: `tools/tests/test_wandb_track.py` (no JVM, no network; W&B faked).

## [Phase2-League_Ladder_Port-165] - (2026-12-14)

Port of Kevin's league ladder (winter CHANGELOG 129, commit `b67cea9d`, `docs/winter/league-ladder.md` on the winter
branch) to the levers branch, so the levers runs (all from B_250k) can be ranked against B_250k, s11, the champion
and the scripted bots with one Elo table instead of one-opponent win rates.

- `tools/league_ladder.py` (unchanged from winter apart from the doc path in its docstring): `add NAME SPEC` builds
  a roster (`model:PATH`, `champion_polybots`, `heuristic`, `rush`; `--held-out`), `play` runs every missing pair
  through `tools/evaluate_polybots.py` (one niced subprocess per pair, `--jobs` at a time, both seats, Oumaji
  learner, argmax, CPU, `--max-turns 20`, `--unit-safety off`, seeds `--seed-start ..` restricted to 1-100 /
  5001-5200), `fit` writes `ladder.json` / `ladder.md`: Bradley-Terry Elo anchored at the champion = 1000 (one
  virtual draw per player vs the anchor), 95% bootstrap intervals, minimum win rate over non-held-out players, win
  rate vs held-out players, payoff matrix. Timeouts score 0.5; `stopped` games are left out and counted.
- No evaluator change was needed: this branch's `tools/evaluate_polybots.py` already has every flag the ladder
  passes (`--model-path` / `--learner champion_polybots`, `--opponents snapshot:PATH | champion_polybots | rush |
  heuristic`, `--seats 1 2`, `--learner-tribe oumaji`, `--max-turns`, `--unit-safety off`, `--output-root`,
  `--eval-id`) and the same `summary.json["finished"]` / `episodes.jsonl` `outcome` fields the ladder reads. Winter's
  evaluator differs only in long-game options (`--action-limit`, `timeout_reason`, encoder-horizon clamp), which the
  ladder does not use.
- `tools/tests/test_league_ladder.py` (14 tests, no games played; ported unchanged).
- `outputs/league/roster.json`: B_250k (repository-relative `runs/init/winter_B_250k/...`), s11 (absolute path in
  the winter worktree), champion (anchor), heuristic (held out), rush. Needed by `test_committed_roster_parses`.
- `docs/league-ladder.md` (from `docs/winter/league-ladder.md`): usage, protocol and caveats, adapted to this roster
  (9 pairs) and to running beside training (`nice -n 19` parent, `--nice 19`).

Smoke (polybots diagnostic, not canonical; 2 games per pair, far too few to rank anything): roster B_250k, s11,
champion, rush in a scratch `--out`, `play --seeds 1 --seed-start 5001 --jobs 2 --nice 19` then `fit` (about 2.5
minutes on this Mac under 8 training runs): all 6 pairs exit 0, 12 games, 0 stopped, including B_250k (monuments_v1)
as learner against the s11 snapshot (no monuments). Outcomes per pair (seat 1, seat 2): B_250k vs s11 win/win, vs
champion timeout/loss, vs rush win/win; s11 vs champion loss/win, vs rush win/timeout; champion vs rush win/win.
Elo: B_250k 1047 (890 to 1190), champion 1000, s11 864 (611 to 1062), rush 652 (496 to 765). Smoke only.
`tools/tests/test_league_ladder.py`: 14 passed.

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

## [Phase2-Human_BC_Shared_Update-162] - (2026-12-14)

Kevin's human behaviour-cloning auxiliary loss (winter CHANGELOG 128, commit 3c459c80 on the winter branch, which only
wired it into ppo.py's own update loop) ported into the update both trainers share, `ppo_update.run_ppo_update`, so
`ppo_batched.py --scheduler ragged` (ppo_ragged.py) can use it in its fast configuration: shards > 1, vec kernels,
`--async-update` (learner thread; DeviceTurn on MPS), `--adv-filter-quantile/--adv-filter-min`, `--learner-uploads`
and `--resume`. Opt-in and off by default (`--human-bc-data` unset): nothing changes. A training loss only: what a
checkpoint sees and does is unchanged, so there is no contract bump (the sidecar gains the informational
`training_human_bc` only when on).

- Ported from 3c459c80 unchanged except where noted: `tools/human_recover.py` (one-command, idempotent recovery of
  the human moves from the bot's saved states), `tools/human_replay.py`, `tools/human_bc.py` (shard loader, Elo
  weights, held-out split, `bc_loss_torch`, the supervised fine-tune), `py_rl/cleanrl/cleanrl/human_bc_aux.py`, their
  tests `tools/tests/test_human_bc.py` and `tools/tests/test_human_recover.py`, and the ppo.py Args
  `--human-bc-data DIR[,DIR]`, `--human-bc-coef` (0.05), `--human-bc-decay-steps` (0 = constant; linear to 0 over
  that many env steps), `--human-bc-batch` (256 positions per minibatch), `--human-bc-weighting`
  (sigmoid | elo_odds | softmax | replay | none), `--human-bc-held-out` (0.2 of the games never trained on). They pass
  through ppo_batched.py like every ppo.py flag.
- `ppo_update`: `UpdateState.human_bc` (a `HumanBCAux`, None = off). Outside the critic warm-up every minibatch adds
  `coef(rollout_step) * weighted CE(pi(.|s_h), a_h)` on its own batch of human positions, under the update's autocast.
  The batch is separate from the PPO rows, so `--adv-filter-*` filters only the PPO rows. It is drawn from a generator
  seeded by (`--seed`, iteration) (`HumanBCAux.update_rng`), never from numpy's or torch's global generators: the PPO
  shuffle and the rollout sampler are untouched, and a resumed run draws the same human batches for the same
  iterations. The coefficient follows the rollout's global step, so it keeps decaying across `--resume`. It runs in
  the learner thread under `--async-update`, inside the learner's DeviceTurn on MPS. Logged with the update's scalars:
  `charts/human_bc_coef` (every update while on) and `losses/human_bc` (mean over the update's minibatches).
- ppo.py and ppo_ragged.py build it with `human_bc_aux.from_args` after the interface is known and refuse shards of
  another interface (environment version without the engine marker, observation size, legal-feature size, legal
  count). Both print `[HUMAN_BC] N positions (M trained on) coef= decay_steps= batch= weighting= (storage: X MiB)`;
  the ragged `[RAGGED] it=` line gains `human_bc=<loss> human_bc_coef=<coef>` only when on.
- Memory: `human_bc.load_shards(..., compact=True)` (the auxiliary loss only) holds observations and legal-slot
  features as CSR rows (`SparseRows`, built per shard), exactly the dense float32 rows when indexed: 137 MiB for
  the 6,000 B_250k positions instead of about 740 MiB dense (per training process). `padded_batch` now gathers a batch's legal rows in one indexed
  copy instead of a per-row loop (same arrays; checked against the loop). `batch_tensors` casts obs to float32.
- Data for B_250k (+monuments_v1): s11's shards (winter runs/human_bc/s11_recovered) are refused against B_250k's
  interface. Rebuilt with `tools/human_recover.py --model <B_250k>` into
  `runs/human_bc/b250k_recovered/` of the ataraxos worktree (private: mode 600 files in a mode 700 folder, git-ignored,
  never uploaded; games named by index and hash only). The encoder reports exactly B_250k's environment version.
  73 games, 66 with positions, 6,000 of 6,236 human decisions labelled (0.962; s11's set: 5,604 of 5,894; monument
  builds are now labelled: not_translated:Build 137 -> 79); 3,987 positions in the trained (not held-out) games.
  Rebuild after new games with the same command (idempotent; only new or changed games are replayed):
  `POLYVISION_ENGINE=polybots ... tools/human_recover.py --out <ataraxos>/runs/human_bc/b250k_recovered --model <B_250k>`.
- The sidecar's `training_human_bc` records the folder, counts and settings (`shard_files` is a count: shard names,
  which are game-id hashes, are no longer listed as 128 did).
- Gates: `tools/tests/test_human_bc_update.py` (new): off and coefficient 0 (decayed, or critic warm-up) are bitwise
  the update of a state without the field (parameters, losses, numpy's global RNG state); on, the loss and the decayed
  coefficient are logged, numpy's global generator ends where it does without the term, the first minibatch sees the
  same PPO rows, the same iteration gives bitwise the same update (resume) and another iteration another one; it
  composes with the advantage filter; sparse storage equals dense; the ragged trainer wires it and refuses s11-style
  shards. With it off, three ragged-input updates (plain, advantage filter, norm_obs) give the same parameter and
  scalar digests on this branch and on 000f1611.
- Smoke (diagnostic, Kevin's Mac, MPS): ragged 64 slots / 2 shards / 512 rows, all=vec kernels, `--async-update`
  (DeviceTurn), `--adv-filter-quantile 0.75 --adv-filter-min 0.01 --learner-uploads --torch-threads 2`, from B_250k
  with `POLYVISION_POLYBOTS_MONUMENTS=1`, `--human-bc-coef 0.05 --human-bc-decay-steps 2048 --human-bc-batch 64`:
  losses/human_bc 6.02 / 5.66 / 5.82 at coef 0.0361 / 0.0222 / 0.0083; `--resume` continued the decay (coef 0 past
  step 2048, the term skipped), and a second resume with `--human-bc-decay-steps 8192` logged 6.69 / 6.31 / 6.55 at
  0.0292 / 0.0258 / 0.0224 on all 6,000 positions. (For scale: s11 scored 7.29 weighted BC loss on its held-out games.)
- Not measured: whether the term helps (no learning A/B, no evaluation). Cost: one extra forward and backward of the
  `--human-bc-batch` positions per minibatch on the learner.

## [Phase2-Batched_AlphaStar_League_Mix-161] - (2026-12-14)

Opt-in port of Kevin's AlphaStar main-agent league (winter CHANGELOG 130, commit `b67cea9d`,
`docs/winter/a1-alphastar-league.md` on the winter branch) to the batched ragged trainer (`ppo_batched.py --scheduler
ragged`). Only the matchmaking: not the per-turn lambda, the KL rollback or the shaping scale of 130. Default off:
with `POLYVISION_COMBAT_LEAGUE_MIX` unset every league, env and trainer path is the one before (same random streams,
same infos, same options and sidecar keys). Combat only (polybots league); Phase 1 untouched. No contract change: the
observation, actions and reward a checkpoint sees are unchanged (it only changes who the opponent is), so
checkpoints keep the init's interface (`+monuments_v1` for B_250k).

- `combat_selfplay.CombatLeague` (ported from 130 unchanged): with `POLYVISION_COMBAT_LEAGUE_MIX=SELF,PFSP,VERIFY`
  (e.g. `0.35,0.50,0.15`) one draw per game picks AlphaStar's `MainPlayer.get_match` branch: PFSP 'squared'
  `(1-x)^2` over every historical player (own `model_checkpoint_<step>` files in the run folder, uncapped; the
  ancestor `POLYVISION_COMBAT_LEAGUE_ANCESTOR`; every `LEAGUE_GLOB` snapshot; the champion and rush as fixed-bot
  members; `SIMPLE_PROB` / `SCRIPTED_PROB` are no longer shares, 0 still leaves the bot out), verification (own
  history after `remove_monotonic_suffix`, if its lowest win rate is < 0.7, else falls through), else self-play
  against `<run dir>/latest.cleanrl_model` (curriculum over own history `x(1-x)` when the learner scores <= 0.3 over
  its last 50 games against it, with at least 20; fallbacks newest own snapshot, then PFSP). A timeout scores 0.5.
  LRU cache of loaded snapshots per league (`POLYVISION_COMBAT_LEAGUE_CACHE`, default 8). The startup line is
  printed once per process (the batched path has one league per slot).
- `polybots_env.PolybotsCombatEnv`: with a mix the champion joins the league as a PFSP member (`add_fixed_bot`) instead
  of its fixed share; `reset` plays it when the league picks it; `_end_info` records the champion's results and
  reports `combat_league_branch`. Without a mix the infos are the ones before.
- Slot machine (`batched/slot_machine.py`): `SlotEnv.reset_gen` re-expresses the changed `reset` line for line, and
  `ORACLE_SOURCE_SHA256["reset"]` is updated (the change is a no-op without a mix: the same random draws, so the L1
  traces are unchanged and were not re-recorded). `combat_selfplay.py` is not pinned (neither by
  `ORACLE_SOURCE_SHA256` nor by `wiring.POLICY_SEAT_MOVE_SHA256`).
- PFSP bookkeeping: each slot keeps its own `CombatLeague` (own seeded stream), but with a mix all slot leagues of a
  shard share one win-rate table and one 'latest' window (`CombatLeague.share_stats`, `slot_machine.
  share_league_stats`, called by `build_shard`), so there is one table per shard process (as the legacy trainer has
  one per env worker; a single slot plays too few games). `POLYVISION_COMBAT_LEAGUE_SHARED_STATS=slot` keeps one per
  slot. Tables are not shared across shard processes and restart empty on `--resume` (as in 130's env workers).
- Latest weights (`--league-latest-every N`, a `ppo_batched.py` ragged option, recorded in the options only when
  given): before the first rollout and every N rollouts the trainer writes the weights that rollout acts with
  (`policy_net`, under the MPS `DeviceTurn`) as `<run dir>/latest.cleanrl_model` + sidecar (sidecar first, both via
  `os.replace`), and deletes them at the end of the run (a resume writes them again). The shards' leagues reload it
  when its (mtime, size) changes; `SnapshotPool` (`--snapshot-pool`) keys that file by its signature and reloads the
  shared model once per shard per change (`[LEAGUE] snapshot pool: latest weights loaded ...`), so the stacked exact
  snapshot forward (`snapshot_exact`) runs on the new model (its selftest runs once per new model). Refused without a
  mix and outside the ragged scheduler.
- `ppo_ragged.league_mix_setup` (before the shards are spawned): with a mix, `POLYVISION_COMBAT_LEAGUE_SELF_DIR`
  defaults to the run folder (own history and latest; the resumed run's folder on `--resume`) and
  `POLYVISION_COMBAT_LEAGUE_ANCESTOR` to `--init-from` (unset on `--resume`: set it explicitly). One `[LEAGUE] it=...`
  line per rollout counts the finished games by branch and opponent (per rollout and cumulative), and the league's
  `league/*` scalars (`LeagueStatsTracker`, with `league/branch_share/*`) go to TensorBoard.
- Startup: the slots' first games are chosen at the scheduler's reset, before the first latest file exists, so their
  self-play draws fall back to the newest own snapshot (the ancestor = the `--init-from` weights, i.e. the same
  weights as latest version 0).
- Tests: `tools/tests/test_league_mix_batched.py` (no JVM; winter's league-mix, branch-info, champion and latest-writer
  tests for the ported parts, plus shared tables, SnapshotPool latest reload, `league_mix_setup`, the flag).
- Smoke (diagnostic, not a benchmark; this Mac under load): B_250k `--init-from`, `LEAGUE_GLOB` = B_250k, monuments,
  coach env, all-on batched flags, `--shards 2 --slots 64 --rows-per-rollout 512 --async-update` on MPS,
  `--adv-filter-quantile 0.75 --adv-filter-min 0.01 --learner-uploads`, `--league-latest-every 2`, 15 rollouts:
  49 league games, by branch pfsp 25 / self 6 / self_fallback_newest 18, by opponent B_250k 25, simple 10,
  champion 8, self/latest 6; `latest.cleanrl_model` rewritten every 2 rollouts and removed at the end. `--resume`
  of that run (`--league-latest-every 1`, ancestor given explicitly): the latest file is written again, each shard
  reloads it (`snapshot pool: latest weights loaded`), and PFSP picks the run's own checkpoints
  (`self/model_checkpoint_2257`). The verification branch did not fire in the smoke (expected: with equal win rates
  `remove_monotonic_suffix` empties the history and the branch falls through to self-play).
- Gates (mix off): the batched L1 slot-machine traces, `test_batched_vecenv_parity` and the combined L3 / T3 league
  parity give the same results as the base commit 000f1611 (the same 3 L1 trace mismatches in legal-feature columns
  123-124, and the same "stacked snapshots never ran" assertion in 4 combined league tests, both also on the base:
  this machine's stacked-snapshot selftest fails, so snapshots run batch 1; the parity comparisons before that
  assertion pass).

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

## [Batched-Ragged_Shaping_Scale_Schedule-159] - (2026-12-14)

- **`ppo_batched.py --shaping-scale-schedule "F0:S0,F1:S1,..."` (ragged scheduler only; opt-in, off by default =
  bitwise unchanged).** Piecewise-linear in the fraction of `--total-timesteps`
  (`py_rl/cleanrl/cleanrl/shaping_schedule.py`; before the first point S0, after the last point the last S; e.g.
  `0:1.0,0.6:1.0,1.0:0.0`). `ppo_ragged` evaluates it at the global step of every rollout boundary (before the
  collect; every slot is then at a learner decision with no open row, so each slot's next reward uses it) and sends
  it to every slot of every shard when it changes: new shard command `("shaping_scale", s)` in both shard loops
  (plain and `--ragged-pipeline`), `ShardedRaggedScheduler.set_shaping_scale` / `RaggedScheduler.set_shaping_scale`
  -> `scheduler.set_slots_shaping_scale` -> `PolybotsCombatEnv.set_shaping_scale` -> `CombatReward.shaping_scale`.
  Logged as `charts/shaping_scale` (the scale the rollout used) and a `[SHAPING] it= step= scale= slots=` line on
  each change.
- Semantics match the static `POLYVISION_COMBAT_REWARD_SHAPING_SCALE`: everything except
  `register_env.COMBAT_OUTCOME_TERMS` is scaled, i.e. reward = win/loss/timeout + early_win + turn_penalty event +
  s x (potential shaping incl. its terminal payout + every other event). Mathematically equal to scaling the
  weights (all terms are linear in their weight) but applied to the step's shaping sum, so a scale change mid-game
  pays no spurious potential jump. It multiplies any static scale (printed at start). Scale 1.0 takes the old
  expression bit for bit. Logged components and `combat_*_reward` info fields stay unscaled (as winter 129).
  Differs from winter's `--shaping-anneal-steps` (129), which also scaled early_win.
- Sidecar / checkpoint: `training_shaping_scale_schedule` = {version `piecewise_linear_fraction_v1`, schedule,
  points, total_timesteps, scaled}. Resume bundle: `shaping_scale_schedule` is a batched objective option
  (`resume.BATCHED_OBJECTIVE_ARGS`, default None: a change across a resume is reported, not refused); `--resume`
  derives the scale from the restored global step (and the resumed run's `--total-timesteps`). Informational for
  checkpoints: nothing a checkpoint sees or does changes, no contract bump.
- `POLYVISION_COMBAT_REWARD_TERMINAL_POTENTIAL=0` is an ordinary weight read by `_load_combat_reward_weights` (0..1)
  in every slot's `CombatReward` (same loader on both paths); tested (`test_terminal_potential_zero_is_honoured`)
  and used by the `winter_long_b` parity config.
- Smoke (diagnostic): B_250k init, coach env + monuments + long_b weights, ALL_ON, --shards 2, 64 slots, 512 rows,
  --async-update on MPS, adv filter 0.75/0.01, --learner-uploads, schedule `0:1.0,0.34:1.0,1.0:0.0` over 1536 steps:
  scales 1 / 0.954861 / 0.402462 at steps 0 / 568 / 1128 (sent to 64 slots each), `charts/shaping_scale` logged,
  sidecar key written; `--resume` with --total-timesteps 2560 restarted at step 1701 with scale 0.508404 (= the
  schedule at 1701/2560), then 0.178149.
- Tests: `tools/tests/test_shaping_schedule.py` (schedule, reward scaling with outcome terms kept, scale 1 bitwise,
  set_shaping_scale validation, terminal potential 0, the shard helper, flag recorded only when given and refused
  without ragged, resume record).

## [Phase2-Winter_Reward_Terms_Batched-158] - (2026-12-14)

- **Kevin's winter reward terms (winter CHANGELOG 124, commit 90bbe128 on `exp/kevin-winter-overnight`) ported to
  this branch, so every reward weight of `cluster/winter/long_b.sh` works on the batched ragged path, bitwise equal
  to the legacy env.** Opt-in: every new weight defaults to 0 and a term with weight 0 is never computed. Reward
  only: no observation, action, network or sidecar change, so no contract version changes.
  - `pol_env/Tribes/py/winter_rewards.py` (verbatim from 90bbe128): `MONUMENT` + `MONUMENT_CITY_LEVEL` x level of the
    ruling city per monument built (learner's own view before / after the action; never on END_TURN or CAPTURE;
    each kind once per game), `EXPLORER_WASTE` (+ parameter `EXPLORER_WASTE_THRESHOLD`, default 0.85),
    `UNIT_DIVERSITY` (first unit of each non Warrior / Rider / explorer type per game), `UNIT_TYPES` (potential per
    distinct unit type owned), `GIANT_USE` / `GIANT_KILL` (per enemy HP removed / unit killed by a learner giant's
    attack), `STAR_SPEND` (per star of the chosen action's price, never END_TURN), `FRONTLINE_ROAD`.
  - `register_env.py` (as 90bbe128): `COMBAT_REWARD_DEFAULTS` entries, `explorer_waste_threshold` in
    `COMBAT_REWARD_PARAMETERS` (never scaled by `POLYVISION_COMBAT_REWARD_SHAPING_SCALE`), non-negative checks, the
    `unit_types` phi term, `COMBAT_EVENT_TERMS + winter_rewards.EVENT_TERMS`, the call at the end of
    `_combat_event_rewards`, and the per-game `_winter_paid` set (Tribes wrapper reset, `RewardHost`,
    `CombatReward.reset`).
  - `polybots_env.PolybotsCombatEnv.step` stores the learner's own view after the action
    (`reward.host._combat_learner_post_view`, None when the learner is not to move) before `reward.step`, as winter
    did. The slot machine re-expresses the same line in `SlotEnv.step_gen`, and `ORACLE_SOURCE_SHA256["step"]` is
    updated to the new source (b9b57b27... -> 78d4087b...). With the terms off the line only sets an attribute
    nobody reads, so outputs are unchanged (the L1 replays and L3 configs still pass against the recorded traces).
  - `batched/kernels/reward_split.py`: the new components are classified (close-time: `phi_unit_types`,
    `monument`, `giant_use`; act-time: `explorer_waste`, `unit_diversity`, `star_spend`, `frontline_road`), and
    `copy_reward` leaves the post-action view out of its deepcopy like the decision view.
    `tests/test_reward_term_classes.py` expects `phi_unit_types`.
  - `tools/batched/vecenv_parity.py` config `winter_long_b`: monuments on, random opponent, 20 turns, the coach-v1
    weights + every long_b weight + `TERMINAL_POTENTIAL=0`.
- Not ported: the polybots training metrics (winter 125, `POLYVISION_POLYBOTS_METRICS`).
- Tests: `pol_env/Tribes/py/tests/test_winter_rewards.py` (from 90bbe128; fake states and the polybots env on the
  fake engine).
- Validation (diagnostic sizes, data seeds 30400+, interface of winter_B_250k, random opponent): L3
  `vecenv_parity` config `winter_long_b` (long_b weights on, TERMINAL_POTENTIAL 0), legacy AsyncVectorEnv vs the
  slot machine, obs / reward / whole info dict bitwise: all=vec with 2 shards, 4 envs x 1500 steps (6000 decisions,
  72 games): 0 mismatches; legacy kernels, 1 shard, 4 x 1000 (48 games): 0 mismatches. Terms that fired (games with
  a nonzero end component, vec run): monument 14 (14 monument BUILDs chosen), unit_diversity 14, frontline_road 33,
  star_spend 72, phi_unit_types 72, level_up 56, star_hoard 13, unit_exposed 49, exposed_loss 11. giant_use /
  giant_kill / explorer_waste never fired under random play (structurally the same code on both paths, but not
  exercised live). Off: `random_monuments`, all=vec, 2 shards, 4 x 600: 0 mismatches and no winter component.

## [Phase2-Polybots_Diplomacy_Research-157] - (2026-12-14)

Opt-in `POLYVISION_POLYBOTS_DIPLOMACY_TECH=1` (combat on `POLYVISION_ENGINE=polybots` only): the game's Research move
for Diplomacy (tech 38) becomes the legal action RESEARCH_TECH DIPLOMACY. Without it, `tools/arena_bot.translate`
leaves that move out (as before), so the learner can never research Diplomacy or train cloaks (Train 38 is mapped
but locked behind the tech). The action-coverage audit for the A/B found it offered 397 times and never takeable in
22.5k random-play decisions (diagnostic). Catalog, observation and legal-feature layout are unchanged (the catalog
id exists); only what is legal changes.

- Contract: the version gains `+diplomacy_tech_v1` right after the engine marker and any `+monuments_v1`
  (`environment_contract.DIPLOMACY_TECH_ENV_VAR` / `resolve_diplomacy_tech` / `diplomacy_tech_of_version`,
  `polybots_env.polybots_environment_version`). A checkpoint without the suffix is refused under the flag
  (`use_checkpoint_interface`), except by `--init-from`, which may add it (`ppo._polybots_interface_from_init`
  growable list; `init_from._reward_version` keeps the critic). As a league snapshot, an older checkpoint is checked
  against the version it expects and is never offered the DIPLOMACY research (`load_snapshot`,
  `diplomacy_research_mask`, `hide_ids`). `arena_bot.PolicyEncoder` (bot, evaluators) takes the flag from the
  checkpoint. The turn memo key (`_turn_key`) depends on the flag; it is unchanged with the flag off.
- Batched kernels follow the flag: `CatalogSpec.diplomacy_tech` (part of the tables' cache key; the [Research, 38]
  entry is RESEARCH_TECH only with it), `pbx/actions` `_IN_TECH_DIPLO`, `pbx/units` `_RESEARCH_T_DIPLO`,
  `pbx/threat` `opt_research_diplo`. With the flag off every table is the one used before.
- `batched/spec.expected_interface(monuments, diplomacy_tech)`; `assert_interface` reads both from the sidecar.
- Not mapped (medium effort or a catalog change, left for later): PeaceTreaty (offer peace), PeaceRequestResponse
  (accept peace: the learner still auto-declines through `heuristic_move`), EstablishEmbassy, Clear / Grow Forest
  (Build 10 / 14: they need new pbx row types and legal-feature rows in every vec kernel), Ramming.
- Tests (diagnostic sizes): `pol_env/Tribes/py/tests/test_batched_new_actions.py` (no JVM: vec `pbx.actions` /
  `pbx.cities` equal the reference bitwise on smoke-trace boards with planted rows, each flag off and on; catalog
  tables; version / interface / warm start / snapshot mask). `fuzz_catalog --mode synthetic` (600 states),
  `fuzz_legal_features --mode synthetic` (400), `fuzz_pbx_actions` (3000 real + 376 synthetic states): 0
  mismatches with both flags off and on. L3 (`vecenv_parity` config `random_full`, monuments and diplomacy on, 4
  envs x 1500 steps, all components vec): bitwise, 0 fallbacks, DIPLOMACY research offered 117 times and taken 5
  times; JVM test `test_batched_wiring.test_l3_random_full_comprehension_all_vec`.
- Review fix: `pbx/opponent` `_RESEARCH_AID_DIPLO`. Opponent legal feature 0 (a research of a tech the enemy is
  known to have) now credits DIPLOMACY under the flag, as the reference does. Before the fix, `pbx_m5e.fuzz` on the
  opponent group with the enemy known to have Diplomacy (seeds 33000-33059) showed 57 mismatches; it now shows 0,
  and 0 with the flag off.

## [Fix-MPS-Ragged_Async_Device_Turn-156] - (2026-12-14)

`ppo_ragged.py --async-update` on Apple MPS gets the same guard `ppo.py` got in CHANGELOG 154: the main thread
(rollout forwards) and the learner thread no longer queue MPS work at the same time. CPU, CUDA and sync runs are
unchanged (no turn is created).

- `ppo_ragged.main`: on MPS with threaded `--async-update` it creates `ppo_update.DeviceTurn` and passes it as
  `UpdateState.device_turn` (the learner holds it for `run_ppo_update`, offering it back between minibatches).
  Unlike ppo.py, the main thread takes the turn only around its own device sections, never across scheduler waits,
  env stepping or the wait for the learner: each rollout forward (`TorchRowPolicy.device_turn`), the update-input
  uploads (`ragged_update_inputs`, `ragged_vtrace_fn`), the acting-copy refresh (`nets.acquire`), the parameter
  digest and checkpoint writes. The learner job also takes it for its own device work outside the update
  (`--learner-uploads` build, digest, kept parameter copies, `take_snapshot`).
- `batched_sampler.release_fair`: a forward that hands the device back waits until a queued learner has taken it,
  so back-to-back forwards cannot starve the learner for a whole collect; each forward waits at most one learner
  minibatch.
- SIGTERM: the handler hands the turn over if the signal landed inside a forward, and waits for the learner while
  taking and returning the turn in a loop (a learner offering the device to a main thread that was queued for it
  when the signal arrived would otherwise wait forever).
- Expected cost: GPU forwards no longer overlap the learner's GPU work; env stepping and encoding still do. Not
  benchmarked yet (compare sync vs guarded async with `tools/batched/bench_combined.py`).
- Tests: `tools/tests/test_ragged_device_turn.py` (turn taken and returned per forward, re-entrant bucketed calls,
  released on error, no overlap with a yielding learner thread, an MPS forward, the wiring in ppo_ragged).
  No contract change.

## [Phase2-Polybots_Monuments_Batched-155] - (2026-12-14)

Port of exp/kevin-winter-overnight 90bbe128's monuments (its CHANGELOG 123) to this branch, plus the batched
kernels. Opt-in `POLYVISION_POLYBOTS_MONUMENTS=1` (polybots only): the game's monument Build moves (improvements
23-29) become BUILD actions on catalog ids that already exist (`arena_bot.MONUMENT_TO_BUILDING`: 23 ALTAR_OF_PEACE,
24 TOWER_OF_WISDOM, 25 GRAND_BAZAR, 26 EMPERORS_TOMB, 27 GATE_OF_POWER, 28 PARK_OF_FORTUNE, 29 EYE_OF_GOD; 27-29 are
checked against the engine, 23-26 follow kevinz917's unlock conditions), and built monuments show in the building
channels. Observation size, catalog (fingerprint 95ed48..., 108821 ids) and legal-feature layout are unchanged.
The contract suffix is the winter branch's `+monuments_v1` (after the engine marker), so winter checkpoints stay
compatible. Only the action/observation half is ported: not the winter rewards (124), metrics (125) or the
`PolybotsCombatEnv.step` hook, so the batched slot machine's pinned oracle methods are untouched.

- Reference path (as 90bbe128): `arena_bot.building_table`, `translate(monuments=)`, `translate_moves(buildings)`,
  `PolicyEncoder` takes the flag from the checkpoint; `environment_contract.resolve_monuments`,
  `monuments_of_version`; `polybots_env` version suffix, `without_monuments_version`, `checkpoint_interface`,
  `_turn_key`, `load_snapshot` + `hide_monument_builds` (an older league snapshot is never offered a monument
  BUILD; such a snapshot goes to the batched exact, batch-1 opponent path); `ppo._polybots_interface_from_init`
  lists the flag as growable, so `--init-from` allfeat_1m works with it on (no weight growth; "added" is printed);
  `init_from._reward_version` keeps the critic.
- Batched kernels follow the flag: `CatalogSpec.monuments` (tables cache key; BUILD option set from
  `building_table`), `BaseObsConfig.monuments` (`BUILDING_LUTS`; also the privileged critic's merged view),
  `pbx/actions` `_IN_BUILDING_BY`, `pbx/cities` `_CITY_BUILD_MON`, `pbx/threat` `opt_building_mon`. `pbx/terrain`
  and `legal_features` need no change (as the reference). With the flag off every table is the one used before.
- `batched/spec.expected_interface(monuments)`; `assert_interface` reads the flag from the sidecar.
  `vecenv_parity` configs `random_monuments` / `random_full` (20-turn random games, which reach monument moves)
  count monument BUILDs offered and chosen. Fuzzer option pools include 23-29.
- Without the flag: bitwise unchanged (flag-off batched kernel tests and fuzzers as before; the committed golden
  traces still match, apart from the known pbx.threat 1-ulp failures).
- Tests (diagnostic sizes): ported `Monuments` / `MonumentsOnTheEngine` (tools/tests/test_arena_bot.py) and the
  `test_default_interface` update; `test_batched_new_actions.py` (see 157). L3 `random_monuments` (4 envs x 1500
  steps, all components vec): bitwise, 0 fallbacks, monument BUILD offered 271 times and chosen 14 times;
  `fuzz_catalog` / `fuzz_legal_features` / `fuzz_pbx_actions` with the flag: 0 mismatches. JVM test
  `test_batched_wiring.test_l3_random_full_comprehension_all_vec`. The golden traces were not re-recorded with
  monuments (their recorded arrays are flag-off); the flag-on parity is against the live reference instead.

## [Fix-MPS-Async_Update_Device_Turn-154] - (2026-12-14)

`ppo.py --async-update` on Apple MPS crashed at its first to third update with `old_logprob invariant failed`.
Cause: the learner thread and the main thread (rollout forwards) queued MPS work at the same time, and PyTorch's MPS
backend does not support that: results computed under it are wrong. Offline, the learner's stored old logprobs of
the failing rollout matched a CPU recompute to 1e-5, while the in-run MPS recompute was off by up to 4.7 on 30 of
4096 rows. So the data and weights were right; the GPU forward was corrupt, and gradients could be too.
CUDA was never affected, because it keeps the threads apart with a learner stream and an event.

- `ppo_update.DeviceTurn`: only one thread uses the device at a time, and the holder synchronizes the device
  before handing it over. With `UpdateState.device_turn` set, `run_ppo_update` holds the turn for the update and
  offers it to a waiting rollout between minibatches. Without it (the default, and on CPU and CUDA), behaviour is
  unchanged.
- `ppo.py`: on MPS with `--async-update` only. The main thread holds the turn while collecting, and gives it up
  during `envs.step` and while it waits for the learner. So the learner's GPU work overlaps env stepping,
  not the rollout's forwards.
- Not applied to `ppo_ragged.py --async-update`, which has the same unguarded pattern on MPS (its recompute checks
  have passed so far).
- Test: `tools/tests/test_device_turn.py`. No contract change.
- Check (diagnostic): the repro that crashed at update 1 (32 envs, 128 steps, 3 epochs, grouped recompute,
  `--async-update --mps`) now completes 3 updates with exit 0 and no invariant failure. Under heavy load (load 47,
  CPU speed limit 20) a rollout alone took 63 s, and rollouts overlapping an update took 160-230 s against updates
  of 95-160 s. That is about what sync would cost (rollout plus update): on MPS, guarded async is correct, but it
  saves little, because the GPU work no longer overlaps.

## [Batched-Ataraxos-Env_Parallelism_Tuning-153] - (2026-12-14)

Benchmark tooling and a re-tune of env parallelism on Kevin's Intel Mac (docs/batched-pipeline/ataraxos-speedups.md
section 4, benchmark.md section 6). No trainer, environment, observation, action space, reward or network change;
defaults unchanged; no contract bump.

- `tools/batched/bench_combined.py`: every record gains `cpu_speed_limit_before` / `cpu_speed_limit_after`
  (`CPU_Speed_Limit` from `pmset -g therm`, percent, 100 = not throttled; `None` where pmset is missing), next to
  `load_before` / `load_after`. New config suffix `_t<T>` (before `_wide`): `--torch-threads T` in place of the
  recipe's 4, e.g. `ragged_async_t2`, `ragged_async_p2m2_t6`.
- Diagnostic re-tune, rollout-bound (ragged all-on `--async-update` with `--adv-filter-quantile 0.75
  --adv-filter-min 0.01 --learner-uploads`, MPS learner, 3 fixed epochs, 1 warm-up + 3 measured iterations, 6 rotated
  rounds, 45 s cool-downs): median time-weighted SPS per run 317 (range 259-357) at 512 slots / 4 shards /
  4 torch threads; 352 (338-363) with `--torch-threads 2`, 355 (307-366) with 6, 361 (286-378) at 512 / 8,
  328 (311-354) with `--ragged-pipeline 2 --ragged-pipeline-min-lanes 2`, 305 (299-320) at 768 / 8 (3 runs),
  349 (336-350) at 512 / 8 with 2 threads (3 runs). Every alternative but 768 / 8 is within about 10% of the others;
  the Intel Mac recommendation becomes 512 / 4 with `--torch-threads 2` (6 of 6 pairs above 4 threads, paired median
  1.10x), with the caveat that 6 threads also beat 4. During every run the CPU speed limit fell from 75-100 to 22-31.

## [Batched-Ataraxos-Learner_Uploads-152] - (2026-12-14)

Ragged `--async-update`: the update inputs' host-to-device copies move from the main thread to the learner thread,
opt-in (docs/batched-pipeline/ataraxos-speedups.md section 3). Plumbing only: the same tensors are built in the same
order, so a run with the flag is bitwise equal to one without it. Nothing a checkpoint sees or does changes (no
contract bump).

- `ppo_batched.py --learner-uploads` (ragged only; `ppo_ragged` refuses it without `--async-update`). Recorded in the
  options and, informationally, as `training_batched_scheduler.learner_uploads` in the sidecar, only when given; not a
  resume option.
- `ppo_ragged.ragged_update_inputs` is now `ragged_update_host` (numpy gathers in segment order, padding, the CSR
  legal arrays via `csr_legal_host`; reads the RolloutStore) followed by `ragged_update_device` (uploads, CSR legal
  rows via `CSRLegalOnDevice.from_host`, bootstraps, segment slots, the gae_fn closure). `ragged_vtrace_fn` is split
  the same way (`ragged_vtrace_host` / `ragged_vtrace_device`). The default path calls both halves back to back, so it
  is unchanged (checked bitwise against the previous commit).
- With the flag the main thread runs only the host half (with `own=True` and copies of the bootstrap arrays, since
  the next collect reuses the store) and hands a `DeferredUpdateBatch` to the learner job, whose first step is
  `build(device)`. One update's inputs sit on the device at a time instead of two, and the host arrays are dropped
  once uploaded. The `[RAGGED]` line and TensorBoard gain `learner_inputs_s` / `perf/learner_inputs_s` (the learner
  thread's build time) only when on; `bench_combined.py` parses it.
- Gate `tools/tests/test_learner_uploads.py`: build() equals the main-thread UpdateBatch tensor by tensor and closure
  by closure (CPU and MPS; privileged obs, padding rows, V-trace), one update from each is bitwise equal, the host half
  survives the store being refilled; trainer gates (opt-in): threaded and serial-reference runs with the flag equal
  the serial reference without it (checkpoints, scalars, acting / learner-start parameter digests), plain and with
  `--vtrace --ragged-update-rows -1`.
- Diagnostic A/B on Kevin's Intel Mac (ragged all-on `--async-update` 512 / 4, MPS learner, 3 fixed epochs,
  alternating pairs): update-bound, 4 pairs, SPS 151.3 to 170.6 (1.14x, spread 1.01-1.22; main-thread inputs_s 1.68 to
  0.60 s, learner thread 0.48 s); rollout-bound (with `--adv-filter-quantile 0.75 --adv-filter-min 0.01`), 8 pairs,
  343.7 to 351.3 (1.03x, spread 0.92-1.15, inside the noise). The host gather stays on the main thread (it must finish
  before the next collect reuses the store).

## [Batched-Ataraxos-Advantage_Filtering-151] - (2026-12-14)

Advantage filtering from the Ataraxos Stratego paper, opt-in (docs/batched-pipeline/ataraxos-speedups.md section 2).
A training-loop change: it changes which rows train when switched on. With both flags absent nothing changes. It does
not change what a checkpoint sees or does, so there is no contract bump.

- `ppo.py` Args `--adv-filter-quantile q` / `--adv-filter-min m` (default `None` = off; either one turns it on, the
  other then defaults to 0; q in [0, 1), m >= 0, checked at start-up by ppo.py and ppo_ragged.py). They pass through
  `ppo_batched.py` like every ppo.py flag.
- `ppo_update.run_ppo_update`: after GAE / V-trace and the old-logprob check, `adv_filter_rows` keeps the rows with
  |adv| >= max(np.quantile(|adv|, q), m) (as Ataraxos' `adv_mask`), padded with the next-largest-|adv| rows to whole
  minibatches (one shape on MPS). Each epoch shuffles those rows instead of `np.arange(batch_size)`, so the policy,
  value and privileged-critic losses see only them. The recompute, critic values, GAE and all statistics still use
  every row. Refused with `UpdateBatch.minibatch_indices` (`--ragged-minibatch fixed`, `--ragged-update-rows`).
- Logged only when on: `losses/adv_filter_kept_frac`, `losses/adv_filter_rows_frac`, `losses/adv_filter_threshold`.
  Sidecar `training_adv_filter` {version `abs_adv_quantile_v1`, quantile, min} only when on (ppo.py and ppo_ragged).
- Gate `tools/tests/test_adv_filter.py`: q = 0, m = 0 bitwise equal to off (parameters, critic, every non-timing
  scalar; grouped and legacy recompute, with and without the privileged critic); the kept rows match a torch.quantile
  reference; with q = 0.75 the gradient forwards see exactly the selected rows once per epoch; refusals.
- Diagnostic A/B on Kevin's Intel Mac (ragged all-on 512 / 4, MPS learner, 3 fixed epochs, 4 alternating pairs, q 0.75,
  m 0.01): 25% of rows train (6 instead of 24 minibatches per update); update 20.1 to 4.6 s (sync) and 29.5 to 5.9 s
  (async); end-to-end SPS 2.22x sync (133.8 to 296.8, spread 2.03-2.34) and 2.30x async (153.8 to 351.9, spread
  2.17-2.49). The learning effect is untested: the last update's approx_kl was 2-4x lower (the policy moves less per update). It needs a learning A/B on the coach
  recipe (dev-seed win-rate diagnostics) before it is used in a run.

## [Batched-L4-Ideas_Benchmark-149] - (2026-12-13)

L4 benchmark of the five AlphaStar-style ideas (docs/batched-pipeline/benchmark.md section 5) and the tooling it
needed. Benchmark and logging tooling only: no change to the environment, observation, action space, reward, network
or training loop; no contract bump.

- `tools/batched/bench_combined.py`: a cell `CONFIG:N:S:E` sets its own fixed epochs (0 = `target_kl`); new suffixes
  `_k<K>` (`--actor-param-refresh-updates K`), `_pin` (`--rollout-pin-memory`) and `_bf16` (`--rollout-autocast
  bf16 --old-logprob-recompute-tol 0.15 --recompute-sample-every 1`), full order `_q`, `_k`, `_vt`, `_p`, `_pin`,
  `_bf16`, `_cpu`. Each record carries `policy_iter_s` (the per-iteration difference of the cumulative `policy_s` of
  the [RAGGED] line), the shards' batched-path counters summed (`paths`) and the extra flags (`argv_extra`); the
  summary table gains a "policy s / iteration" column.
- `py_rl/cleanrl/cleanrl/ppo_ragged.py`: the end-of-run `[RAGGED] batched paths` line appends
  `champion_gemm_states`, `champion_gemm_selftest` and `snapshot_selftest_fail` (printed after training, read-only;
  the existing fields and their order are unchanged).
- `cluster/modal/train_app.py`: `POLYAI_MODAL_BENCH_TIMEOUT_MIN` (at most 55) sets `batched_bench`'s hard timeout, so a
  call's worst-case cost is bounded at launch (printed); `--minutes` is clamped below it, per-cell timeouts shrink to
  the time left, and a cell that times out no longer aborts the call. Cells with their own epochs run once.
- `bench_combined.py` keeps `POLYVISION_JVM_OPTS` when it builds the coach environment (it dropped every
  `POLYVISION_*` variable, so `batched_bench`'s `-XX:-UsePerfData` never reached the JVMs: the first cell of the first
  L4 ideas call died on the `/tmp/hsperfdata` lock warning that py4j read as the gateway port).
- `bench_combined.py`: suffix `_wide` (last, after `_cpu`) runs the cell with
  `POLYVISION_BATCHED_SNAPSHOT_CONV_MODES=wide`, the stacked snapshot's pre-145 conv batching, as the A/B for 145
  (env only; the training flags are unchanged).
- Results (benchmark.md section 5; raw `docs/batched-pipeline/l4/results_ideas_*_20261213.jsonl`; diagnostic, 1 run
  per cell, 2 warm-up + 6 measured iterations): ragged all-on `--async-update` at 512 / 8 now runs about 990 SPS
  (section 4: 950); exact stacked snapshots on Linux (145) are worth +8% there in an interleaved A/B (998 vs 924).
  More shards and slots are the big lever: 512 / 32 about 1.48k and 1024 / 32 about 1.56-1.69k SPS on the 16-core
  L4 container (6.4-6.9x ppo.py); a 32-core container adds nothing. Pipelined inference, pinned memory and bf16
  rollouts bought 0-5% and the decoupled learner (Q=4, V-trace) nothing measurable; 8 epochs are free while the
  update is shorter than the rollout (512 / 8, 504 / 14) and cost 11% at 1024 / 32. README's L4 recommendation now
  says 32 shards on `cpu=16`. About $1.88 of Modal (Metered Cost $25.72 to $27.60).

## [Batched-AlphaStar-Ideas_Integration-148] - (2026-12-13)

Integration of three opt-in ideas on `feat/batched-alphastar-ideas`: pipelined inference (144), exact stacked
snapshot opponents on Linux (145), decoupled learner and V-trace (146, 147). Entries renumbered on merge: Linux-exact
144 -> 145, decoupled 144/145 -> 146/147. The default path is unchanged; no contract bump.

- **Merge fix in `ppo_update.py` (opt-in paths only).** 146 binds the PPO ratio's denominator
  (`b_ratio_logprobs = b_logprobs`) before the old-logprob check, and 144's `--rollout-autocast bf16` rebinds
  `b_logprobs` to the fp32 recompute inside that check. Merged as is, the ratio silently kept the stored bf16 logprobs,
  undoing 144's review fix (`OldLogprobFromRecomputeTest` failed 2 of 3). After the check the ratio now follows
  `b_logprobs` again, unless V-trace takes it against the learner's policy (`--vtrace-ratio target`). On every other
  path `b_logprobs` is not rebound, so this assigns the same tensor.
- **Known limitation:** with `--rollout-autocast bf16 --vtrace`, V-trace's log rho = log pi - log mu still uses the
  stored bf16 behaviour logprobs (rounding about 0.05 in log rho, inside rho_bar's clip). Not validated.
- Flag parsing, resume options (`BATCHED_INFORMATIONAL_ARGS`), help text and the README flags table are the union of
  both branches.
- New gate `tools/tests/test_ragged_ideas_combined.py` (opt-in, champion weights, run by `run_suite.sh`): 2 shards x
  2 lanes, all-on, `--async-update --rollout-queue 2 --vtrace` against champion:sample, under the shard barrier, is
  bitwise equal to its serial reference and to the same flags on 4 plain shards (only shards / pipeline differ); lag
  reaches 2, V-trace log rho is non-zero, pairsafe and vec kernels run in both shards with no fallback.
- `tools/batched/bench_combined.py`: cell suffixes `_q<Q>` (`--rollout-queue Q`, ragged_async only) and `_vt`
  (`--vtrace`), in the order `_q`, `_vt`, `_p`, `_cpu` (e.g. `ragged_async_q2_vt_p2:512:8`, usable from
  `train_app.py l4bench --cells`); the async line parser accepts the decoupled ` lag=N` ending (before, wait_s and
  overlap_s were dropped from such lines).

## [Batched-Ragged-Decoupled_Review_Follow_Ups-147] - (2026-12-13)

Review follow-ups to CHANGELOG 146, all inside the opt-in decoupled / V-trace paths of the ragged trainer. The
default path and `--async-update` without the new flags are unchanged, bitwise (Q = 1 makes the same two copies and
writes the same files). No contract bump.

- **Fix: `--actor-param-refresh-seconds` with `--rollout-queue` >= 2 could die with a KeyError.** The main thread
  chose the newest kept copy under the lock, released it, and popped that copy later; an update finishing in between
  replaced the copy. `async_schedule.KeptVersions.take_newest` now chooses and takes in one critical section. A
  stand-alone replay of the old pattern raised 27 KeyErrors in 3 s; `test_vtrace` hammers the new one.
- **Fix: the learner's RNG capture for a deferred checkpoint (Q > 1) takes `TORCH_RNG_LOCK`**, so it cannot store
  the temporarily advanced torch state of an in-process snapshot load running on the main thread.
- **Fix: `ActingNets` no longer deep-copies the live agent while the learner updates it.** `ppo_ragged` preallocates
  max(2, Q + 1) copies (the most ever held); a copy beyond that is made from a frozen copy.
- **SIGTERM with Q > 1** first writes the periodic checkpoints that finished updates still owed (from their
  snapshots), then the SIGTERM save as before; the handler comment now says what holds for Q = 1 only.
- **A learner exception re-raised by the main thread** sets `terminating`, so the updates queued behind it return at
  once instead of running before the interpreter exits.
- **Resume bundle:** `vtrace_rho_bar`, `vtrace_c_bar` and `vtrace_ratio` are recorded too. V-trace options are noted
  as changing the training objective (not "scheduling only"), and the decoupled and V-trace options are noted when
  they are turned on or off across a resume (a missing key means the default).
- **`--vtrace-ratio behaviour`** is marked experimental in the help and with a startup warning (pi/mu weighs twice).
- **Gates.** `POLYVISION_RAGGED_PARAM_DIGEST=1` (test diagnostic, off by default) appends `acting=` (digest of the
  parameters that collected the rollout) and `learner_start=` (the learner's live parameters when the update started)
  to the `[RAGGED]` line. `test_ragged_decoupled.py` now checks the acting version on the networks, not only through
  the bookkeeping that threaded and serial share: Q = K = 1 acts with version it - 2 (threaded and serial), Q = 2 /
  K = 2 with `acting_version`, every snapshot checkpoint holds its rollout's version, and a new Q = 2 +
  `--actor-param-refresh-seconds` gate checks the version each lag names. A Q = 3 SIGTERM gate (checkpoint after
  every rollout) checks that no finished update's checkpoint is dropped and that each equals the serial reference's.
  Unit tests for `KeptVersions`, the `ActingNets` preallocation (replaying the trainer's acquire / release order) and
  the resume notes. Mutations checked by hand: a kept acting copy or a checkpoint snapshot taken before the update,
  and the old SIGTERM handler, each fail the new gates (the old gates passed the first two).
- Q = K = 1 re-compared with the unmodified branch (3c34298c), threaded, 1 shard and all-on 2 shards against the
  champion: `compare_runs` 156 items each, 0 differences.

## [Batched-Ragged-Decoupled_Learner_VTrace-146] - (2026-12-12)

Opt-in training-loop change on the ragged trainer (`ppo_batched.py --scheduler ragged`). The default path and
`--async-update` without the new flags are unchanged, bitwise. No observation, action or network change, and no
contract bump: the new sidecar keys are informational.

- **Decoupled actor-learner** (`py_rl/cleanrl/cleanrl/async_schedule.py`, `ppo_ragged.py`), with `--async-update`:
  - `--rollout-queue Q`: after collecting rollout k, the main thread waits only for update k-Q. Up to Q updates
    queue on the learner thread.
  - `--actor-param-refresh-updates K`: rollout k acts with the parameters after update k-1-Q, rounded down to a
    multiple of K, so the policy lag is at most Q + K - 1. The lag is fixed by the schedule, not by timing, and the
    threaded run equals the serial reference (`POLYVISION_RAGGED_ASYNC_SERIAL=1`) bitwise.
  - `--actor-param-refresh-seconds T`: refresh to the newest finished update at rollout boundaries every T seconds.
    Not reproducible; the serial reference refuses it.
  - Every queued update keeps the parameter copy that collected its rollout (`ActingNets`; its old-logprob check stays
    exact). With Q > 1:
    - checkpoints come from a learner snapshot taken right after their update (weights, critic, Adam, RNG states);
    - `resume.save_resume_bundle` takes optional pre-captured `rng` (`resume.capture_rng`);
    - the new options are informational resume arguments.
  - Logs `async/policy_lag` and `async/behaviour_version`, and appends `lag=` to the `[RAGGED]` line.
  - Sidecar `training_async_update` = `async_update_v2_decoupled` (Q, K or T, maximum lag). Q = K = 1 keeps
    `async_update_v1`, and spelling those flags out records nothing new.
- **`--vtrace`** (any ragged run), with `--vtrace-rho-bar 1`, `--vtrace-c-bar 1` and `--vtrace-ratio target|behaviour`:
  - `gae.compute_vtrace_ragged` implements V-trace over the per-slot segments, with the same bootstraps and
    gamma-per-turn discounts as `compute_gae_ragged`. It uses rho = min(rho_bar, pi/mu) and
    c = lambda min(c_bar, pi/mu), and gives policy-gradient advantages rho_s (r_s + gamma v_{s+1} - V(x_s)).
  - It plugs into `run_ppo_update` through `UpdateBatch.vtrace_fn` (default `None`: nothing changes). Before the
    epochs, the update runs one no-grad forward of the current agent over the batch for pi and V. Without a
    privileged critic, V replaces the stored behaviour values.
  - PPO's clipped surrogate stays. With `target`, its ratio is taken against pi at the start of the update.
  - Sidecar `training_vtrace`.
  - Scalars: `vtrace/rho_mean`, `rho_clipped_frac`, `abs_log_rho_mean`, `abs_log_rho_max`.
- **Gates.**
  - `tools/tests/test_vtrace.py` (always on):
    - on-policy V-trace targets are bitwise `compute_gae_ragged`'s returns (TD(lambda));
    - with lambda = 1 the advantages equal GAE's;
    - off-policy results match the paper's sum in float64;
    - schedule properties, `ActingNets`, and the flag checks.
  - `tools/tests/test_ragged_decoupled.py` (opt-in `POLYVISION_RUN_BATCHED_EQUIV=1`, about 2.5 min):
    - Q = K = 1 spelled out equals today's serial reference bitwise;
    - Q = 2, K = 2 (8 rollouts, checkpoints written from snapshots) threaded equals serial bitwise, with each
      update's lag as scheduled and recompute 0;
    - Q = 3 + V-trace, all-on with 2 shards against the champion: threaded equals serial bitwise.
  - Q = K = 1 was also compared with runs of the unmodified branch (threaded, serial, all-on 2 shards): equal.
  - `run_suite.sh` selects `vtrace`.
- **Learning sanity (diagnostic, Mac, one seed, 200k steps; README section "Decoupled actor-learner and V-trace").**
  - Lag 4 without V-trace makes PPO's ratio start far from 1 (clip fraction 0.31-0.34), so `target_kl` stops updates
    after 1-2 epochs.
  - With V-trace, lag 4 trains like lag 1 (3.5 -> 7.2 epochs, clip fraction 0.14 -> 0.11).
  - Win rate: no difference that can be separated from noise.
  - No throughput gain from the queue on the learner-bound Mac. On the L4 the update is already hidden.

## [Batched-Linux-Exact-Opponents-145] - (2026-12-12)

The stacked snapshot opponent (`--snapshot-batch stacked`) is now exact, and runs, on Linux x86. Nothing changes on
the default path (no batched flags), and the Mac's arithmetic is unchanged: every conv there keeps M5h's
formulation, and `grid()` runs the original code. No change to the environment, reward, observation, action space,
network or training loop; no contract bump. docs/batched-pipeline/linux-exact-opponents.md.

- **Why it failed on Linux.** torch's batch-1 `Conv2d` sends the snapshot's 182-channel stem to oneDNN
  (`mkldnn_convolution`, C*H*W > 20480) but keeps `_slow_conv2d_forward` (im2col + MKL sgemm) for the 64-channel
  residual convs. M5h's im2col + one wide `addmm` reproduces the second only, so the stem differed (max 1e-6).
- **Fix: per-conv batching modes** (`snapshot_exact.CONV_MODES`). Each conv uses the first of `wide` (M5h), `stacked`
  (the module on the stacked batch), `state_gemm` (one `addmm` per state on its own contiguous, 64-byte-aligned
  im2col block: the batch-1 GEMM call itself) and `state_module` (the module per [1, C, H, W] state: the reference's
  own call) whose output equals the module's batch-1 output bit for bit on the selftest's states, for every chunk
  size k = 1 to 16 that `grid()` can use (on the Mac `stacked` is exact for k <= 15 and not at 16, so backends do
  switch kernels with k). Then the unchanged whole-forward selftest and the 32 live verifications decide as before.
  `POLYVISION_BATCHED_SNAPSHOT_CONV_MODES` restricts the candidates (`wide` = before 145). `STATS["conv_modes"]`
  reports the choice per model whose selftest passed (`<fingerprint>:<modes>`, `;`-separated). On Modal CPU containers
  (torch 2.5.1+cu121, the L4 image's), both host types tried (OpenBLAS `SkylakeX` and `Haswell`) choose `stacked`
  for the stem and `wide` for the rest.
- **Champion trunk GEMM: still falls back on Linux, by design.** The champion's per-board-row GEMMs (11 rows) run
  in OpenBLAS's small-matrix kernel, whose full-tile and partial-tile rows round differently, and no larger GEMM
  reproduces them (probed on both host types). Single-threaded, the larger GEMM is not faster on the AVX-512 host
  anyway (stem 195 vs 191 us per state). `gemm_ok` and its fallback are unchanged; pairsafe batching still runs.
- **Gates on Linux (Modal, 8 cores, diagnostic):** `test_batched_combined.py` + `test_ragged_async.py` 25/25 (the 8
  tests asserting that the stacked path ran failed on the L4 before). `test_batched_opponents_m5h.py` 6 passed, 1
  skipped (`gemm_ok` False), 1 failed: `StackedReplayTest`, which fails identically with the pre-145 behaviour,
  because its Mac-recorded fixture diverges on Linux's batch-1 bits.
- **Per decision (Haswell host, 1 thread, diagnostic):** snapshot batch 1 3.3 ms against stacked 1.6 ms.
- New tests in `SnapshotExactTest`: `test_every_conv_mode_is_exact_when_its_layer_check_passes` (each mode forced
  alone), `test_layer_check_covers_every_chunk_size` (a mode wrong only at k = 7 or 15 is rejected), and
  `test_conv_modes_stat_lists_only_passing_models`; on the Mac `test_probabilities_are_batch1_bitwise` asserts
  every conv picks `wide` (a slower mode would still pass every bitwise gate). `StackedReplayTest` is skipped off
  macOS (its fixture's batch-1 bits are the Mac's).
- Tools: `tools/batched/linux_exact_probe.py` (per-conv / per-row exactness of candidate formulations, `--summary
  [--bench]`), the champion row probes `tools/batched/_champion_rows_probe.py` / `_champion_tiles_probe.py`.
  `cluster/modal/train_app.py::dev` runs a command on a small CPU container (`POLYAI_MODAL_DEV_CPU`, default 4,
  at most 16; `POLYAI_MODAL_DEV_MEM_GIB` at most 32; at most 20 min; a failed javac stops it; on timeout the whole
  process group is killed; a separate app `polyai-coach-dev` whose image mounts the tree and reuses the cached layers;
  `--java` compiles at start). `POLYAI_MODAL_TORCH_INDEX` picks the image's torch wheel index (default unchanged:
  cu121 with a GPU, else cpu; `cpu` together with `POLYAI_MODAL_GPU` is refused, it would pay for an unused GPU).

## [Batched-Ragged-Pipelined_Inference-144] - (2026-12-13)

Opt-in. With the new flags off the scheduler and trainer code paths are the old ones, and the options, resume bundle
and sidecar of a default run gain no key. No change to the environment, reward, observation, action space or network,
and no contract bump (per-slot rows are unchanged).

- **`ppo_batched.py --scheduler ragged --ragged-pipeline K`** (pipelined inference): `PipelinedShardedRaggedScheduler`
  runs each shard's slots as K lanes. A lane reports as soon as one of its slots waits at a learner decision, and the
  shard keeps stepping its other lanes while the trainer runs the forward for it. Running lanes share one observation
  pipeline call and one engine step per tick. The trainer treats lanes as virtual shards. With `--shards 1`, K > 1
  runs one shard process.
  - `--ragged-pipeline-min-lanes M`: a forward waits until M lanes have reported. M larger than the S x K lanes is
    refused.
  - With `--ragged-observe-min`, a lane whose slots wait at held observe requests counts as busy and does not
    report as drained (review fix: it could, and the collect stopped with "rows still open after the drain").
  - Sidecar `training_batched_scheduler.pipeline`; the resume options `pipeline` / `pipeline_min_lanes` are
    informational.
- **Gates** (`tools/tests/test_ragged_pipeline.py`):
  - T3 with the pipeline (`ragged_invariance.py --pipeline K [--pipeline-min-lanes M]`): per slot, pipelined rows
    equal the lockstep reference rows (so the unpipelined ragged rows). Covered: all-on league and champion at 1 x 2
    and 2 x 2, champion with min lanes 3, rush legacy at 2 x 3, rush vec with `--ragged-observe-min 0.9` at 1 x 3.
    Each run must actually overlap: trainer counter `overlapped_forwards > 0` (forwards started while another lane
    was stepping) and shard counter `pipeline_partial_ticks > 0` (non-drain ticks only). Min lanes 3 must run fewer
    forwards per learner row than min lanes 1.
  - Drain with held observe requests: `_pipelined_shard_loop` with fake games (no JVM).
  - Trainer: `--shards S --ragged-pipeline K` is bitwise equal to `--shards S*K` under the shard barrier (plain 1 x 2
    vs 2, all-on champion 2 x 2 vs 4).
  - A run without the barrier trains to the end.
- **`--rollout-pin-memory`** (CUDA only, exact): rollout forward inputs go through reused pinned host buffers with
  `non_blocking` uploads.
- **`--rollout-autocast bf16`** (not exact): the rollout forward runs under bf16 autocast. Measured `recompute_max` is
  0.05-0.08 per update, so the flag is refused unless `--old-logprob-recompute-tol >= 0.15`.
  - Under the flag the PPO ratio uses the learner's fp32 recompute as the old logprobs (`ppo_update.py`,
    `args.old_logprob_from_recompute`, set only by this flag), so epoch-0 ratios are 1 and `approx_kl` /
    `--target-kl` carry no bf16 offset. A recompute difference over tol warns and logs
    `losses/old_logprob_recompute_margin`; the run stops only when it is not finite or over 10 x tol. Grouped
    recompute needs `--recompute-sample-every 1`. The 0.15 floor is not validated on a long run.
- **Tools.** `tools/batched/bench_pipeline.py`: a collect-only A/B that alternates layouts per collect; every
  counter in its JSONL is per collect; `--pin-memory` / `--autocast bf16` select the rollout forward flags.
  `bench_combined.py` gains the `<config>_p<K>[m<M>]` cells.
- **Measured on the Mac (diagnostic, overloaded shared machine; README "Pipelined inference"):**
  - no clear gain in the collect-only A/B. Paired rows/s ratios: 4 x 2 vs 4 x 1 0.97-1.00; with min lanes 2,
    1.02-1.05; 2 x 2 vs 2 x 1 1.02-1.07.
  - end to end (one round each) the pipeline was slower: synchronous 1,495 vs 1,938 rows/s (-23%), `--async-update`
    1,198 vs 1,278 (-6%).
  - Two lanes double the forwards, and the trainer process is the bound on MPS.
  - bf16 autocast is slower on MPS and CPU.
  - `torch.compile` gained under 10% on MPS and was not added.
  - The L4, where the shards are the bound, is not measured.

## [Batched-L4-Benchmark-143] - (2026-12-12)

Tooling and documentation only. No change to the environment, reward, observation, action space, network or
training loop, and no contract bump.

- `tools/batched/bench_combined.py --device mps|cuda|cpu`: the learner device of the non-`_cpu` configurations. The
  JSON rows and the summary table record it.
- `cluster/modal/train_app.py::l4bench` / `batched_bench`: on a Modal GPU container (`POLYAI_MODAL_GPU=L4`), first
  the CPU-exact gates of `test_batched_combined.py` and `test_ragged_async.py`, then `bench_combined.py --device
  cuda` over the given cells. Results go to the Volume under `bench_l4/`; cells that would start after the time
  budget are skipped. Sets `POLYVISION_JVM_OPTS=-XX:-UsePerfData` (JVM hsperfdata race when many JVMs start at
  once). `pytest` is added to the image.
- First L4 measurement (docs/batched-pipeline/benchmark.md section 4, diagnostic, 1 run per cell): ragged all-on with
  `--async-update`, 512 slots on 8 shards, at about 940 SPS, against 244 for today's ppo.py on the same container
  (3.8x; 4.2x at 3 fixed epochs). Lockstep 512/1 ran at 142.
- On Linux the stacked snapshot and champion trunk-GEMM selftests fail, so those paths fall back to the exact
  per-game code. 16 gates passed and 9 failed: 8 are the assertions that the stacked path ran, and 1 is the JVM
  launch race.

## [Batched-M3-Ragged_Async_Benchmark-142] - (2026-12-12)

- **Ragged `--async-update` (entry 141), summarised.** `ppo_batched.py --scheduler ragged --async-update` overlaps
  the update with collection, with `ppo.py`'s semantics (policy lag 1). The update of rollout k runs in a 1-worker
  learner thread (CUDA: its own stream) while rollout k+1 is collected by `policy_net`, a copy holding the parameters
  from before update k. The update recomputes its old logprobs with `behaviour_net`, the parameters that collected
  rollout k. Its `--anneal-lr` rate is the one the synchronous loop would set, and it is set inside the job. Its
  scalars are logged at rollout k's step. Checkpoints that fall due during an update are deferred until it finishes,
  and STOP, SIGUSR1 and SIGTERM finish (or wait for) the update in flight before saving. Sidecar
  `training_async_update` (informational, no contract bump).
  - **Gate** (`tools/tests/test_ragged_async.py`, opt-in `POLYVISION_RUN_BATCHED_EQUIV=1`, about 1.6 min): the
    threaded run is bitwise equal to the serial reference `POLYVISION_RAGGED_ASYNC_SERIAL=1` (the same schedule with
    the update inline) on the CPU, comparing checkpoints, optimizer state, resume bundle, sidecar and every
    non-timing scalar. It covers 1 shard, 2 shards (under `POLYVISION_RAGGED_SHARD_BARRIER=1`), and all-on (all=vec,
    pairsafe, stacked + pool, FE=1) against champion:sample and the snapshot league, with 1 and 2 shards each.
    STOP-file and SIGTERM checkpoints equal the reference's.
  - Every threaded update but the last must overlap the next collect. The serial reference checks that the main
    thread draws nothing from the python, numpy or torch global RNG outside the update.
  - With `--async-update` off nothing changes.
- **Mac benchmark (diagnostic, not canonical; benchmark.md section 3).** Coach-v1 recipe, 12 measured iterations per
  run, references measured again in the same window. `tools/batched/bench_combined.py` gains:
  - the `ragged_async` and `<config>_cpu` configurations;
  - `--cells`, `--fixed-epochs E` (no `target_kl`) and `--summarize`, which adds time-weighted SPS, epoch-bucketed
    SPS, `wait_s`, `overlap_s` and env rows/s;
  - per-iteration alignment of async ragged lines like `ppo.py`'s.
  - **Fixed 3 epochs, time-weighted SPS:** ragged all-on async 512 slots / 4 shards 823, which is 2.11x `ppo.py`
    async N=32 (390), 1.43x lockstep all-on 512/1 (575) and 1.14x synchronous ragged 512/4 (723).
  - **Under `target_kl` 0.02:** 1,021 against 681 (lockstep) and 496 (`ppo.py`) in iterations whose update ran
    <= 3 epochs. Over the whole window, 529-570 against 514 and 380. At 8 epochs every configuration is
    learner-bound (ragged async 356-361, lockstep 374).
  - **The epoch confound of section 2 is explained.** With policy lag 1, ragged runs 4.3-4.9 epochs per update under
    `target_kl`, against 6.3 synchronous.
  - **On MPS the learner thread slows the rollout about 2x.** The policy forwards go from 6 to 19 ms per tick because
    they share the GPU queue and the GIL; env rows/s fall from 2.06k to 0.98k. The update itself is about 1.4x slower.
  - **Without `--mps` (CPU learner):** 75-80 time-weighted SPS, because the 8-epoch update takes about 85 s
    against 12.5 s on MPS. Not viable; `--mps` stays in the recipe.
- **Docs.** README recommended configuration: ragged all-on async 512/4 is the fastest measured Mac configuration.
  Lockstep 512/1 stays the conservative choice, the only one whose training is bitwise equal to `ppo.py`; M3-AB is
  still not run.
- No change to the environment, observation, action space, reward, network or training loop in this entry; no
  contract bump.

## [Batched-M3-Ragged_Async_Update-141] - (2026-12-12)

- **`--scheduler ragged --async-update`** (opt-in; was refused): the update of rollout k runs in a learner thread
  (CUDA: its own stream) while rollout k+1 is collected, with ppo.py's semantics (policy lag 1). The rollout acts
  with a copy of the policy (`policy_net`) refreshed after each update; the update recomputes its old logprobs with
  `behaviour_net` (the parameters that collected its rollout); its `--anneal-lr` rate is the one the serial loop sets
  (by the step before its rollout), set inside the job; its scalars are logged at its rollout's step and its
  `[RAGGED]` line (now with `wait_s`) is printed when it finishes. Checkpoints that fall due while it runs are written
  once it finishes; a STOP file / SIGUSR1 finishes it first; a SIGTERM save waits for it under a lock the job holds,
  and the job advances the resume point inside that lock, so a bundle always holds the weights after update k with
  rollout k's step. The update inputs no longer share memory with the scheduler's reused `RolloutStore` in this mode
  (`CSRLegalOnDevice(own=True)`). `POLYVISION_RAGGED_ASYNC_SERIAL=1` runs the same schedule with the update inline
  (the reference; it also checks every collect leaves the python / numpy / torch global RNG streams untouched).
  Sidecar: `training_async_update` (informational, as ppo.py). A `[RAGGED] batched paths` line at the end of every
  ragged run reports the opponent-path counters and kernel fallbacks per shard (informational).
- **Finding: a sharded ragged run is not reproducible run to run** (sync too): `ShardedRaggedScheduler` serves shards
  in reply-arrival order, so the forward groups and the drain point depend on timing (seen: two sync 2-shard runs with
  the same seed diverged at iteration 4). Per-slot rows stay what T3 checks. New gate-only knob
  `POLYVISION_RAGGED_SHARD_BARRIER=1`: each collect step waits for every shard in flight and serves them in shard
  order, which makes 2-shard runs reproducible (4 runs bitwise equal); off by default (unchanged).
- Gate (`tools/tests/test_ragged_async.py`, opt-in): threaded bitwise equal to the serial reference (checkpoints,
  resume bundle, sidecar, every non-timing scalar) on the CPU with 1 shard, 2 shards (fixed minibatches, padded
  update rows; 2-shard runs under the barrier), all-on (all=vec, pairsafe, stacked + pool, FE=1) against champion:sample and the snapshot league, 1 and
  2 shards each; STOP-file and 2-shard SIGTERM checkpoints equal the reference's checkpoint at the same step. With
  `--async-update` off nothing changes (sync ragged runs bitwise equal to the previous code, 1 shard and 2 shards +
  all=vec + padded rows). Speed not benchmarked yet.
- Review follow-ups (same entry): the SIGTERM handler no longer logs to TensorBoard or calls into the executor (it
  could deadlock on `_AsyncWriter`'s or the executor's non-reentrant locks if the signal landed inside
  `writer.add_scalar` or `learner_pool.submit`): it waits for the update in flight, then saves under the job's lock; a
  job still queued at a SIGTERM returns without updating. The learner's privileged-critic re-init (its one draw from
  torch's global generator) takes `slot_machine.TORCH_RNG_LOCK`, which in-process snapshot loads now hold around their
  save / restore of that generator, so a restore can no longer rewind the re-init's draws (sync: uncontended, no
  change). `ppo_update.check_old_logprobs` computes the float64 difference on the CPU, so the grouped recompute check
  no longer crashes on MPS ("Cannot convert a MPS Tensor to float64", sync and async; identical numbers on CPU and
  CUDA). The async `[RAGGED]` line now ends with `wait_s` and `overlap_s` (how long the update ran while the next
  rollout was collected; `perf/learner_overlap_s`), so `bench_combined.py`'s line pattern still matches; the gate
  asserts every threaded update but the last overlapped the next collect (0 in the serial reference), and the SIGTERM
  test asserts the handler waited for an update in flight. The serial reference's RNG check now covers everything the
  main thread runs outside the update, not only the collect. Documented: the bitwise guarantee is CPU-only (on CUDA
  with grouped recompute the rollout's `no_tf32` flips process-wide TF32 flags while the update runs, as in ppo.py),
  and after `--resume` the first rollout is collected with no lag (as ppo.py).
- No change to the environment, observation, action space, reward or network; no contract bump (what a checkpoint
  sees is unchanged).

## [Batched-M3-Ragged_Follow_Ups-140] - (2026-12-12)

- **Ragged scheduler follow-ups (opt-in, `ppo_batched.py --scheduler ragged`).** Observation requests are answered
  by one vec-kernel `ObservePipeline` call per tick (`--kernels ...=vec`; `--ragged-observe-min F`, default 0,
  can hold them for wider batches; not gated or benchmarked). `--shards S > 1` runs `ShardedRaggedScheduler`
  (shard processes, shared-memory observations, no cross-shard barrier). `--ragged-update-rows N` pads every update
  to N rows with masked rows (`UpdateBatch.real_rows`, default None = unchanged). `--resume` works under ragged
  (`resume.py` `BATCHED_STRUCTURAL_ARGS` / `BATCHED_INFORMATIONAL_ARGS`; slot episode counters in the bundle,
  cached at the end of each collect so a SIGTERM save mid-collect works with shards; a resumed run restarts games
  with fresh episode counters, so no sampler key is reused).
- Gates: T3 ragged vs lockstep with `all=vec` (1 and 2 shards; rush, champion:sample, league mix) 0 mismatches and
  0 fallbacks; P8 padded rows bitwise equal to unpadded (parameters, critic, PopArt, observation normalizers);
  ragged trainer end to end incl. 2 shards + all=vec + padded update, stop / resume and SIGTERM with shards.
- Speed (diagnostic, shared Mac): at 16 slots ragged is about 0.8x lockstep; at 128 slots 1.05-1.08x in one run per
  variant, within noise. The 1.3x gate is not met on the Mac; lockstep stays the default and M3-AB (T4) is still
  not run.
- No change to the environment, observation, action space, reward or network; no contract bump.

## [Batched-M5h-Opponents_Stacked_Pairsafe-139] - (2026-12-12)

- **`--snapshot-batch stacked`** (new, opt-in): one batched league-snapshot forward per snapshot per round,
  bitwise equal to the batch-1 forward (im2col by copies + one addmm per conv, small layers per state, scorer on
  the valid legal rows packed in blocks of the legacy 512 width; `opponents/snapshot_exact.py`). It selftests each
  model and verifies the first live decisions, and falls back to batch 1 when either fails.
- **`--champion-batch pairsafe` is faster**: the champion trunk runs as one GEMM per conv over blocks of states,
  pooled / global / critic and heads as stacked matmuls (each selftested; `opponents/champion_fast.py`), and turns
  share one engine-names dict so the champion's batched view builder is used. A/B switches
  `POLYVISION_BATCHED_CHAMPION_STACKED`, `_GEMM`, `_SHARE_NAMES` (default 1).
- Both modes are bitwise equal to the exact modes: L3 league and champion, T1 league (legacy and vec kernels) and
  champion, E1 on 14,504 states, replay of 4,212 snapshot decisions.
- Exactness rests on BLAS selftests that pass on the Mac (Accelerate) and decide at run time elsewhere; they have
  not been run on Linux / the L4. Not gated: `stacked` / `pairsafe` with `--shards > 1` or the ragged scheduler.
  Defaults stay `exact` / `batch1`.
- No change to the environment, observation, action space, reward or network; no contract bump.

## [Batched-Wiring-All_Components_Vec-138] - (2026-12-12)

- **`--kernels all=vec` now covers every encode component** (catalog, base_obs, legal features 47 + 4, pbx units /
  cities / territory / terrain / threat / memory / opponent / actions, privileged), over every waiting slot of a
  shard, with per-slot legacy fallback. Each shard's `ObservePipeline` owns one M5g `MemoryBank`; fallback slots
  of the stateful groups run a bank-aware legacy kernel. `AutoLegacy` (`kernels/legacy.py`) makes the legacy
  registry independent of import order.
- `ppo_batched.py --kernels all=vec` works directly (the refusal from entry 137 is gone;
  `tools/batched/ppo_batched_kernels.py` is now a thin alias). League snapshot seats skip translate when every
  component is vec (`POLYVISION_BATCHED_LAZY_TRANSLATE=0` turns that off). With village rules ON, the catalog
  refuses per slot instead of every slot (23-32% catalog fallback on `rush_villages`; coach v1 has these rules off).
- New tool `tools/batched/forced_fallback.py` (every vec kernel refuses half or all slots; L3 must stay equal).
- Bitwise equal to legacy: L1, L3 (1 and 2 shards), forced-fallback L3, T0/T1 (incl. 2 shards and champion
  pairsafe), P7 DEV episodes (allfeat 1M and s11 1.5M, 80/80 rows each), with 0 fallbacks on every coach-v1 gate.
- The learner still translates per slot (its step and reward read the translated dicts). Speed numbers in
  `docs/batched-pipeline/wiring.md` are diagnostic (vec ahead of legacy in every pair; 1.82x at N=512 from one run
  of 6 vector steps, inside the ~2x machine noise, so not established).
- No change to the environment, observation, action space, reward or network; no contract bump.

## [Batched-Wiring-Vec_Kernels_In_Slot_Machine-137] - (2026-12-12)

- **Opt-in wiring of the vec kernels into the batched slot machine** (`--kernels` / `POLYVISION_BATCHED_KERNELS`,
  default `all=legacy`, which runs the oracle's per-slot `_observe` exactly as before). With `all=vec`, the vec
  kernels (catalog, base_obs, privileged, pbx units / cities / territory / terrain / opponent / actions) run over
  every waiting slot of a shard per tick, with per-slot legacy fallback (`pol_env/Tribes/py/batched/wiring.py`).
  At this entry, legal features 47 + 4, threat and memory stayed legacy (entry 138 made them vec).
- Bitwise equal to legacy with every available vec kernel on (L1, L3, T0/T1, P7 DEV episodes), with 0 fallbacks on
  every gate.
- Not done at this entry: `ppo_batched.py` refused vec kernels and `tools/batched/ppo_batched_kernels.py` was the
  launcher for them (entry 138: `ppo_batched.py --kernels all=vec` works directly; the launcher is a thin alias).
  The `--snapshot-batch grouped` + vec combination was not gated separately. Small observation batches lose much
  of the gain. Speed numbers in `docs/batched-pipeline/wiring.md` are diagnostic.
- No change to the environment, observation, action space, reward or network; no contract bump.

## [Batched-M5g-Memory_Bank-136] - (2026-12-12)

- **Opt-in `MemoryBank` and `pbx.memory` vec kernel** (`pol_env/Tribes/py/batched/kernels/pbx/memory_bank.py`,
  enabled with `--kernels pbx.memory=vec,...` plus a bank in `ctx.extras["pbx_bank"]`; default `all=legacy`).
  The stateful parts of `pbx.terrain` / `pbx.territory` / `pbx.opponent` now read the bank instead of running the
  legacy bookkeeping per slot.
- Bit-exact against `polybots_extra`, outputs and memory digest after every observation point, on the golden
  traces, a 500k-decision fuzz and synthetic states. The bank's once-per-tick guard is per (group, role, slot),
  like the legacy `turn_obj`. The stateful groups' legacy kernel is bank-aware whatever the import order. Bank mode
  requires explicit per-slot roles.
- Not done at this entry: the slot machine did not own a bank yet (entry 138 wired one bank per shard and ran
  T0-vec and the P7 DEV episodes check with it). Only the smoke trace set was replayed. The
  turn-boundary excess fix, unseen kills, ghost trimming at the cap, territory clears and temple destroy / back
  are covered by synthetic states, not organic play.
- No change to any default path, observation, action interface or contract version.

## [Batched-M5f-Threat_Kernel-135] - (2026-12-12)

- **Opt-in vec kernel `pbx.threat`** (`pol_env/Tribes/py/batched/kernels/pbx/threat.py`, bitboard flood fill on
  uint64[..., 2] lanes in `kernels/bitboard.py`) and a vectorized `unit_safety.exposed_units`
  (`kernels/unit_safety.py`). Bit-exact (signed zeros included) against `polybots_extra/threat.py` and
  `tools/unit_safety.py` on the golden traces and over 1M fuzzed decisions. Default stays `all=legacy`.
- Slots with more than 9 own city tiles fall back to legacy. The BLAS residue model is calibrated at run time per
  legal list length and was verified on Apple Accelerate only.
- Not done at this entry: T0-vec and the P7 DEV episodes gate (entry 138 wired the kernel and ran both).
  `exposed_units_batch` is still not called by any reward path.
- No change to any default path, observation, action interface, reward or contract version.

## [Batched-M5d-Legal_Features_Kernel-134] - (2026-12-12)

- **Opt-in vec kernel for the 47 base + 4 attack-outcome legal-feature columns**
  (`batched/kernels/legal_features.py`, board tables in `batched/kernels/tables.py`), enabled with
  `--kernels legal_features=vec` (default `all=legacy`). Bit-exact with translate + the wrapper's
  `_build_legal_action_features_padded` + `_append_attack_outcome_features` on every golden-trace state, synthetic
  states and 1,000,348 live decisions of both seats against random / rush / champion. A slot falls back to legacy
  when the viewer has more than 9 cities.
- New tools: `tools/batched/fuzz_legal_features.py`, `tools/batched/bench_legal_features.py`.
- Not done at this entry: T0-vec and the P7-style DEV episodes check (entry 138 wired the kernel and ran both). CONVERT,
  HEAL_OTHERS and BREAK_PEACE rows are rare in played games and are covered by synthetic fuzz.
- No change to any observation, legal feature, interface string or contract version; nothing on the default path
  imports it.

## [Batched-M3-Ragged_Scheduler-133] - (2026-12-12)

- **Opt-in ragged scheduler** `ppo_batched.py --scheduler ragged [--rows-per-rollout B]`
  (`pol_env/Tribes/py/batched/scheduler.py` `RaggedScheduler`, `py_rl/cleanrl/cleanrl/ppo_ragged.py`). Each slot
  plays one engine decision per tick. Learner rows are sampled by Gumbel-max from a counter-based Philox stream
  keyed by (slot, episode, decision). Legal rows are stored as CSR (`rollout_store.py`). Advantages come from
  `gae.compute_gae_ragged` (per-slot segments, gamma per turn).
- The update is the unchanged `run_ppo_update`; `UpdateBatch` gained two optional fields, `gae_fn` and
  `forward_groups`, which default to None (old behaviour). `RowPolicy` gained a `keys` argument. Sidecars equal the
  lockstep trainer's, plus an informational `training_batched_scheduler`.
- Lockstep stays the default, and ragged stays opt-in: on the Mac with one in-process shard it measured 0.87x
  lockstep (about 0.9x on the league mix, 0.8-0.9x on rush), not faster, so the plan's 1.3x gate is not met.
  Diagnostic.
- Limits at this entry: one in-process shard only and no vec kernels (entry 140 added `--shards S`, vec-kernel
  observations and `--resume` under ragged); `--async-update`, `--overlap-rollout`, `--teacher`,
  `--norm-returns` and `--track` are refused; `--stagger-resets` and `--old-logprob-source` are not implemented;
  the M3-AB 1M-step A/B (T4) has not been run, so ragged must not become a default before it passes.
- No change to the environment, observation, action space, reward or network, and no contract version bump.

## [Batched-M5e-Terrain_Territory_Opponent-132] - (2026-12-12)

- **Opt-in vec kernels `pbx.terrain`, `pbx.territory`, `pbx.opponent`**
  (`pol_env/Tribes/py/batched/kernels/pbx/`), bit-exact against `polybots_extra` on the golden traces and 1M fuzzed
  decisions. The stateful parts run the legacy bookkeeping per slot until M5g. Default stays `all=legacy`.
- Not done: T0-vec and the P7 DEV episodes gate (need the batched env). Only the committed smoke trace set was
  replayed.
- No change to any default path, observation, action interface or contract version.

## [Batched-M5e-Actions_Kernel-131] - (2026-12-12)

- **Opt-in vec kernel `pbx.actions`** (`pol_env/Tribes/py/batched/kernels/pbx/actions.py`), bitwise equal to
  `polybots_extra/actions.py` on the golden traces and on 100k fuzzed decisions, with per-slot legacy fallback
  for movers with more than 9 visible cities.
- New tools: `tools/batched/fuzz_pbx_actions.py` and `tools/batched/bench_pbx_actions.py`.
- Default stays `all=legacy`. No change to the environment, observation or checkpoints, and no contract bump.

## [Batched-M5e-Cities_Kernel-130] - (2026-12-12)

- **Opt-in vec kernel for the polybots_extra cities group** (`--kernels pbx.cities=vec`), bitwise equal to legacy
  on traces, 240k fuzzed decisions and perturbed states. At G=1 it is about 6x slower than legacy, so small
  ragged ticks lose.
- Review fixes: tests no longer depend on file order; `engine_names_of` no longer grows its layout cache per
  call; `CitiesLegacy` raises a clear `ValueError` when a LegalCSR row is not in translate's `arena_index`.
- Not done: T0-vec, the P7 DEV episodes check, L2 on `full` traces and ragged extremes. `kernels/__init__.py` does
  not import the kernel, so it registers only when `kernels.pbx.cities` is imported.
- No environment, observation or contract change.

## [Batched-M5e-Units_Kernel-129] - (2026-12-12)

- **Opt-in `pbx.units` vec kernel** (`--kernels pbx.units=vec`), bit-exact with `polybots_extra.units` on the
  golden traces and on a fuzz of 120k decisions. Default unchanged (`all=legacy`).
- Not done: T0-vec and the DEV episodes check. No fuzz game produced an own boat with a passenger (covered by
  perturbation only). The privileged view is not supported (its pbx block is zero).
- No observation, action or contract change.

## [Batched-M5c-Base_Observation_Kernels-128] - (2026-12-12)

- **Opt-in vec kernels for the base observation** (`kernels/base_obs.py`) and the privileged critic observation
  (`kernels/privileged.py`), enabled with `--kernels base_obs=vec,privileged=vec`. Bit-exact with translate +
  `_dict_to_array` and with merge_views + translate + array: golden traces, random states, and 104k distinct
  live-fuzzed engine decisions of both seats (plus 42k env re-checks) against random / rush / champion. The slot
  falls back to legacy when there are more than 9 own cities.
- Not done: T0-vec and the P7-style DEV episodes check; L2 on `full` traces (104k fuzzed decisions meets the task's
  100k gate, not the plan's 1M); snapshot opponents were not fuzzed as such.
- No change to any observation, interface string or contract version; nothing on the default path imports them.

## [Batched-M5b-Legal_List_Catalog_Kernel-127] - (2026-12-12)

- **Opt-in vec kernel for the legal list** (`batched/kernels/catalog.py`): catalog ids, type index and engine row,
  the drylands fishing filter and the 512 cap, for many slots at once. Bit-exact against legacy on every trace
  state and on more than 100k fuzzed decisions. The resource-gather filter, village / backtrack rules and more than
  9 cities fall back to legacy. Default off.
- New tools: `tools/batched/fuzz_catalog.py` and `tools/batched/bench_catalog.py`.
- Nothing changes in the env, observation, action space or contract.

## [Batched-M2-Slot_Machine_Batched_Env-126] - (2026-12-12)

- **Opt-in batched training path** `py_rl/cleanrl/cleanrl/ppo_batched.py` (or `ppo.py --env-backend batched`).
  It plays N legacy-identical envs as slots of one engine Batch per shard, in-process or in `--shards S`
  processes, with optional batched opponents (`--champion-batch pairsafe|batched`, `--snapshot-batch grouped`).
  Default off.
- With the league off, training is bitwise equal to ppo.py's async backend (T0/T1). With the league on, the env
  outputs equal the legacy envs' (L1, L3), and league snapshot loads no longer touch the trainer's torch RNG.
  Bitwise training equality is not tested with the league on, because the legacy league rng is unseeded. Only
  `pairsafe` is network-bitwise; `batched` champion mode is not.
- `ppo.py --env-backend batched` used directly refuses non-combat processes, other env ids, `--capture-video`,
  `--overlap-rollout` and env-side teachers.
- Not done: vec kernels are not wired in (`--kernels` accepts only `all=legacy`); A/B half double buffering;
  L1 ran on 624 games, not 2000. Per core the slot machine runs at the legacy speed (diagnostic).
- No change to the environment, observation, action space, reward or network, and no contract version bump.

## [Batched-M1-Multigame_Vector_Env-125] - (2026-12-12)

- **Opt-in `--env-backend multigame`** (`--games-per-worker M`) runs N = W x M combat envs in W worker processes
  with M unchanged games each (`polybots_multigame.py`, `multigame_vector_env.py`). Byte-identical per column to
  AsyncVectorEnv (gate P1, including mixed league opponents), and training is bitwise identical to the async
  backend (T0). `resume.py` treats `env_backend` and `games_per_worker` as informational.
- Combat only; the default stays `async`.
- A training-loop option only: no change to the env, observation, action interface or checkpoints, so no contract
  bump.

## [Batched-M5a-Fast_Encoder_Coach_Interface-124] - (2026-12-12)

- **Opt-in fast encoder for the coach-v1 interface** (`POLYVISION_FAST_ENCODER_EXTRA=1`, default off).
  `pol_env/Tribes/py/polybots_fast_encoder.py` used to refuse any wrapper with the extra polybots inputs
  (`POLYVISION_POLYBOTS_EXTRA`) or extra action families (`POLYVISION_COMBAT_EXTRA_ACTIONS`), so coach-v1 always
  took the slow wrapper encoder. With the new setting it encodes them too:
  - it copies the extra planes (obs 7139-22022) and scalars (22183-22423) that `polybots_extra.attach` put in the
    obs dict, as `_dict_to_array` does;
  - it copies the 110 extra legal columns, after the 47 base and 4 attack-outcome columns, as
    `_append_polybots_extra_features` does;
  - the extra families go through the wrapper's own canonicalizer and feature methods.
  A malformed extra block is handed to the slow path, which raises its own error.
- Its observation layout now passes the wrapper's `POLYBOTS_EXTRA` to `observation_layout` explicitly, as
  `_dict_to_array` does. Before, it was read from the environment.
  One default path changes with the new setting unset: a wrapper without the extra inputs, in a process where
  `POLYVISION_POLYBOTS_EXTRA=1` is set, used to fail the layout length check and take the slow path. It now stays
  on the fast path with the wrapper's own layout. `tools/tests/test_fast_encoder.py` checks that this layout is the
  wrapper's; no end-to-end test covers that mixed case.
- Behaviour is bitwise unchanged in every case tested. With the setting unset, a coach-v1 wrapper takes the slow
  path as before. With it set, `tools/tests/test_fast_encoder_coach.py` found no difference from the slow path:
  - Scripted games (random, rush, champion; both seats; data seeds 30800-30899): about 14k decisions. Obs,
    legal ids, valid mask, features[512,161] and held-back captures were compared, plus about 29k `array()` calls
    on the own and merged views.
  - `PolybotsCombatEnv` stepped in lockstep with the setting on and off (random, rush, champion and an allfeat-1M
    league snapshot; seeds 30900-30989): about 6.8k fast-path encodes. Every obs, reward, termination flag and info array,
    privileged obs included, was compared.
  - All seven extra action families got compared slots. A scripted mind-bender player against rush (seeds
    30700-30729) reaches HEAL_OTHERS (117 slots) and CONVERT (129), which the plain games never reach. Chosen plain
    seeds add BURN_FOREST (16) and DESTROY (14); MAKE_VETERAN has 31. These last three are still thin.
  - The slow-path encoders and envs have their own memo caches, so no memoized feature row crosses the paths.
  - The fast path never fell back.
- Still open: the `batched/kernels/fast_encode.py` kernel wrapper (needs M0b) and the `tools/check_fast_paths.py`
  gate (the tests require zero fallbacks instead).
- No contract change: what each checkpoint sees is unchanged. Diagnostic timing is in
  `docs/batched-pipeline/m5a-encoder.md`.

## [Batched-M0a-PPO_Update_Extraction-123] - (2026-12-12)

### Scope (training loop refactor plus two opt-in flags; defaults bitwise unchanged; no environment, observation, action, reward, network or checkpoint change, so no contract version changes)

Milestone M0a of the batched training pipeline (`docs/batched-pipeline/m0a.md`).

### Changes
- `py_rl/cleanrl/cleanrl/ppo_update.py` (new): the PPO update, moved out of `ppo.py`'s `main()` unchanged
  (`run_ppo_update(UpdateState, UpdateBatch, args)`), with `legal_batch` (the old `_legal_batch`) and the
  `legal_widths_per_row` / `round_legal_width` helpers (still importable from `ppo.py`). `ppo.py` calls it from a thin
  `_run_ppo_update` wrapper (main thread or the `--async-update` learner thread, as before).
- `--old-logprob-recompute-mode legacy|grouped` (default `legacy`, the old check). `grouped` recomputes the stored
  log-probabilities in the rollout's own shapes: each forward group (one rollout step, or one `--overlap-rollout`
  half) with exactly its rows and the legal width the rollout used, under `precision.no_tf32()` (the rollout forwards
  run with TF32 off too in this mode). It fails when the p99.9 of |diff| exceeds `--old-logprob-recompute-tol` or the
  maximum exceeds 10 x tol, and logs `losses/old_logprob_recompute_{max,p999}`. `--recompute-sample-every k` checks
  every k-th group only. `recompute_old_logprobs(behaviour_net, batch, groups, widths)` returns a [B] tensor in row
  order (plan section 3.8); the optional `group_ids=` leaves other rows NaN (`recomputed_rows` lists the filled
  rows). The PPO ratio still uses the stored log-probabilities, and an invalid slot or a slot whose id
  is not the action stays a hard error.
- `--env-backend async` (default and only backend) through the new `vector_env_factory.py`: the `async` branch is the
  old `make_training_vector_env` code (AsyncVectorEnv, or OverlappedVectorEnv with `--overlap-rollout`). Later
  backends call `register_backend` without editing `ppo.py`.
- `precision.py` (new): `no_tf32()`, thread-safe. Blocks from the rollout thread and the `--async-update` learner
  thread share a lock-protected reference count (first in turns TF32 off, last out restores), so concurrent blocks
  never see TF32 on and the flags are never left off after the last block.
- `tools/batched/train_equivalence.py` (new): runs `ppo.py` at a git commit and the working tree with identical
  arguments and compares every checkpoint (policy, privileged critic with PopArt buffers, Adam moments and steps, RNG
  states, return normaliser, sidecar) and every logged scalar except wall-clock timings (and `--ignore-tags`).
- `tools/run_core_ci_checks.py --skip-java-build` (or `POLYVISION_SKIP_JAVA_BUILD=1`): run the tests against the
  existing `pol_env/Tribes/out` without recompiling it. The default (CI) still compiles.
- `tools/batched/bench_update.py` (new): update samples/s for the coach network, and epochs completed under
  `target_kl` read from real runs' logs. Mac numbers: `docs/batched-pipeline/m0a-benchmark.md` (diagnostic).

### Evidence
- T0-extract (pre-extraction commit `c200dd6c` vs this change, real polybots env, CPU, 1 thread, N=4, T=32,
  3 iterations, init from allfeat 1M, privileged critic, gamma per turn): **bitwise identical** (every tensor and
  scalar) with `--trim-legal-padding`, with `--trim-legal-padding --async-update`, with full width, and with
  `--overlap-rollout`. A changed `--ent-coef` is detected (negative control).
- `--old-logprob-recompute-mode grouped` in the same runs: recompute difference exactly 0.0 on the CPU (legacy: 8.8e-6
  to 3.4e-5, mostly above the 1e-5 default tolerance), and weights, optimizer state and every other scalar identical to the
  legacy run.
- `tools/tests/test_ppo_update_extraction.py` (fast tests always; T0 opt-in with `POLYVISION_RUN_BATCHED_EQUIV=1`).
  The fast tests include the grouped recompute through the real `spatial_resnet_composed` network (bitwise exact;
  the legacy shape differs by 4.8e-7, so the test can fail) and the two-thread `no_tf32()` interleavings.
- Not yet verified on CUDA: the L4 run of the recompute test and the L4 update benchmark are still open
  (`docs/batched-pipeline/m0a.md`, "Still open"). The default stays `legacy`.

## [Phase2-Coach_Level_Up_Reward-122] - (2026-12-04)

- **New opt-in reward `level_up`** (`POLYVISION_COMBAT_REWARD_LEVEL_UP`, default 0 = off): at our END_TURN, the weight
  times each level our cities reached during the turn, counted by the level reached (2 -> 3 pays 3, 1 -> 3 pays 2 + 3),
  so higher-level cities pay more (Devin: "economy is very important"). Only cities we held at the turn's start count,
  so capturing a city pays nothing, and levels never go down, so it cannot be farmed. `combat_shaping.level_ups`,
  logged per game like the other event terms; test in `tools/tests/test_combat_shaping_terms.py`.
- Reward-only (no observation, action or contract change). First used by the Modal run `devin_coach_v1_modal_s13`
  (the s11 recipe: coach v1 weights, no anchor, plus `LEVEL_UP=1.0`).

## [Phase2-Coach_Metrics_And_Unit_Safety_Filter-121] - (2026-12-04)

### Scope (evaluation and play-time only, opt-in: the filter is off unless `--unit-safety` or `POLYVISION_POLYBOTS_UNIT_SAFETY` turns it on; no environment, observation, action, reward, network or training change, so no contract version changes)

Plan sections 4.1 (the play-time filter) and 6 (the extra metrics), "FOR DEVIN'S CLAUDE.md".

### Changes
- `tools/coach_metrics.py` (new): per-game coaching metrics, read only from the learner's own view.
  - Units lost: own units gone between our END_TURN and our next turn (killed or converted), plus attackers that
    die to retaliation (the engine's attack preview). Disbanded units do not count.
  - Units that made a Move this turn and end it on a threatened tile (any visible enemy in reach, from the
    `tools/unit_safety.py` threat map), and how many of them are lost by our next turn. The same for lethal tiles
    that are not exempt, which is the `unit_exposed` test.
  - Moves are followed through the moves played. The view's `unit_moved` flag is not used because a freshly
    trained unit carries it too.
  - Exposed units at each END_TURN, the turn ORGANIZATION was first owned, own cities after 10 turns, the sum of
    own city levels after 15 turns, Giants gained and owned at most, and monuments on our territory (0 while
    monuments are not in the action space).
  - `summarize` gives per-opponent means and rates. `paired` gives paired per-game differences.
- `tools/evaluate_polybots.py`:
  - Every polybots-engine game row carries the metrics. `--no-coach-metrics` leaves them out, and the kevinz
    engine never computes them.
  - `summary.json` shows the metrics per opponent. `paired.json` (`--baseline`) adds a `metrics` block with the
    paired differences.
  - `--unit-safety [basic|strict]` turns on the learner's filter (a bare flag means basic). It applies to a
    `--model-path` learner only; opponents never filter. Rows record `learner_unit_safety_vetoes`, and
    `config.json` records `unit_safety`.
- `pol_env/Tribes/py/polybots_env.py`:
  - `PolicySeat(unit_safety=...)`. The default comes from `POLYVISION_POLYBOTS_UNIT_SAFETY` (0/off, 1/basic,
    2/strict) and is off.
  - When the policy picks a MOVE the filter flags, the flagged rows are masked out of the legal slots and `act`
    chooses again: the best safe move under argmax, or a draw from the renormalised safe moves when sampling.
    Sampling this way gives the same distribution as masking first.
  - An unflagged choice is played unchanged, with no extra forward pass. The shared `Encoded` is never modified.
  - Basic uses `unit_safety.unsafe_moves`. Strict (`unsafe_moves_strict`) also stops a unit that already stands
    in lethal reach from walking onto another lethal tile when the same unit has a safe or exempt destination.
- `tools/tests/test_coach_metrics.py` (new, 11 tests): the metric bookkeeping, summaries and pairing, the veto
  and its fallback, strict versus basic, and the levels and default.

### Validation (polybots diagnostic, data seeds 30000+, allfeat 1M argmax, with the checkpoint's own interface)
- Filter off: the 8 games (seeds 30000-30001, both seats, vs champion_polybots and rush) have the same rows as
  before this change in every field (outcome, decisions, kills, cities, move counts), apart from the new fields.
- 80 games (seeds 30000-30019, both seats, vs champion_polybots and rush). Paired against filter off:

| filter | vs champion: win | vs champion: lost after exposed move / game | vs champion: exposed at END_TURN / game | vs champion: units lost / game | vs rush: win |
|---|---|---|---|---|---|
| off | 0.0% | 8.33 | 20.0 (1.34 per turn) | 18.15 | 90.0% |
| basic | 0.0% | 6.90 (-1.43 +- 0.59) | 16.9 (-3.15 +- 1.12) | 18.10 (-0.05 +- 0.61) | 87.5% (-2.5 +- 6.7 pts) |
| strict | 0.0% | 3.85 (-4.47 +- 0.53) | 13.2 (-6.83 +- 1.21) | 16.30 (-1.85 +- 0.82) | 70.0% (-20 +- 7.3 pts) |

  - Strict halves the exposed-move losses against the champion, but costs wins against rush. Basic is safe
    against rush but leaves most exposures in place. Most of the exposures that remain under basic come from
    units already in lethal reach, which the basic rule lets move anywhere in reach.
  - The other metrics on these games: Organization owned at turn 1.4 (champion) and 1.5 (rush), cities after
    10 turns 1.8 and 2.6, city levels after 15 turns 1.7 and 8.0, Giants 0.03 per game, no monuments.
  - 1M won none of the 40 champion games on these seeds, against 18.75% on the dev seeds (plan section 3), so
    this sample cannot show whether the filter changes the win rate against the champion.

## [Phase2-Coach_Unit_Safety_Rewards-120] - (2026-12-04)

### Scope (combat reward only, opt-in: every new term defaults to 0 and `train_rider` keeps its old behaviour unless `TRAIN_RIDER_TURNS` is set; no environment, observation, action, network or training-loop change, so no contract version changes; Phase 1, Tribes and every existing checkpoint are untouched)

Plan sections 4.1-4.3 ("FOR DEVIN'S CLAUDE.md"): punish units left where the visible enemy can kill them, the
fruit tech before a second village, a rider opening, and Giants (weights only).

### Changes
- `tools/unit_safety.py` (new): a threat map from one seat's own view, which other code can share.
  - Movement and attack reach come from `polybots_extra/threat.py` (`Board.reach`: terrain, roads, zone of control,
    ranged units, dash).
  - Damage uses the engine's `battle` formula, the arithmetic of `arena_bot.battle`: one attack per enemy unit,
    strongest first, with the defender's health falling after each hit. A mind bender in reach counts as lethal.
  - Our unit's defence bonus is the engine's `defence` output when the turn carries it. Otherwise it follows the
    engine's rule: terrain 1.5 with the tech, and in our own city 1.5 (walls 4) only for units with Fortify.
  - Only enemy units on explored tiles count.
  - API: `threat_map`, `ThreatMap.damage/grid/attackers_at`, `own_units`, `lethal_for`, `exempt`,
    `exposed_units`, and `unsafe_moves`/`safe_mask`, the play-time filter, which is not wired into `PolicySeat` yet.
    It flags a MOVE that ends on a lethal tile for no gain: not a village or enemy city, not our city or next to
    one under attack, and the unit's current tile not already lethal.
- `register_env.py` (`COMBAT_REWARD_DEFAULTS`, `COMBAT_EVENT_TERMS`, `_combat_event_rewards`):
  - `unit_exposed` (`POLYVISION_COMBAT_REWARD_UNIT_EXPOSED`): at our END_TURN, `-w x cost / 3` for each own unit the
    visible enemy could kill where it stands. Units in or next to an own city under attack, and units on a village
    or enemy city (capturing), are exempt.
  - `exposed_loss` (`..._EXPOSED_LOSS`): `-w x cost` for each such unit that moved this turn and is gone after the
    opponent's reply.
  - Both terms read the learner's own engine view at the decision. They are polybots-only and stay 0 on the Tribes
    engine.
  - `organization_first` (`..._ORGANIZATION_FIRST`, next to `tech_order`) pays `+w` for researching ORGANIZATION while
    we own <= 2 cities. It charges `-w` for a village capture while we own >= 2 cities and ORGANIZATION is still
    offered at no more than our stars.
  - `train_rider_turns` (`..._TRAIN_RIDER_TURNS`, a parameter, never scaled): when > 0, `train_rider` pays only while
    fewer turns than this have ended. 0 keeps the old every-turn behaviour.
  - New weights must be >= 0.
- `combat_shaping.py`: `organization_first`, `unit_exposure` and `own_city_count` (pure functions).
- `polybots_env.py`: `CombatReward.step(..., view=)` gets the learner's view at the decision, and the env passes it.
  Each of the three new terms is logged per game (`combat_end_component_*`) whenever its weight is on, even at 0.
- `cluster/combat_coach_v1.env` (new): 1M's settings (INIT_FROM allfeat 1M, unit status, extras, rules off, the 7
  extra action families, horizon 20) over `champion_polybots.env`.
  - Coaching weights: UNIT_EXPOSED 1.0, EXPOSED_LOSS 0.5, HANGING_POPULATION 1.0, ORGANIZATION_FIRST 1.0,
    TRAIN_RIDER 0.5 for turns 0-3, GIANT 3.
  - Opponents: rush in 35% of the non-champion games (was 20%).
  - Training: an anchor KL to INIT_FROM and a 100k-step critic warm-up.
  - It wraps `source`, so its weights are exported again after every file `train.sh` sources later. Without that,
    `combat_cap_all.env` would set HANGING_POPULATION back to 0.1 and GIANT back to 0.5.
  - RULES_OFF is spelled in sorted order, as the 1M checkpoint's interface stores it. `use_checkpoint_interface`
    compares the string, so the plan's order made ppo.py refuse the `--init-from`.

### Validation (diagnostics, data seeds 30100+)
- Against the engine, rush vs rush, 12 games (`pol_env/Tribes/py/tests/test_unit_safety.py`):
  - Damage formula vs the engine's attack previews: exact in 114 of 114 attacks, with the rule's defence bonus.
    It also equals `arena_bot.battle` in all 114.
  - Defence rule vs the engine's defence output: 6,416 of 6,416 own-unit readings equal.
  - Enemy attacks on our units that hit a tile the map marked threatened: 296 of 326 (91%).
  - Own units killed on a tile predicted lethal: 185 of 212 (87%). Units predicted lethal that died: 185 of 239.
- A 20-game probe, with the learner 15% random, gave 538 of 564 (95%) threatened and 330 of 351 (94%) killed units
  predicted lethal. All 26 missed attacks came from units hidden in fog at the start of the enemy turn (each
  attacker followed back to its starting tile), so the reach model missed no visible attacker.
- A smoke test of the real env, a random learner against rush, 6 games with the recipe's weights: every new term
  is non-zero in the game info (for example unit_exposed -0.7 to -3.7 and exposed_loss up to -4 per game).
  `hanging_population`, `train_rider` and the Giant potential already worked on the polybots path.
- Training path, `RECIPE=cluster/combat_coach_v1.env bash cluster/cloud/train.sh` with NUM_ENVS=2, 4,096 steps
  (CRITIC_WARMUP=1280), twice (synchronous and `--async-update`): no crash. Every coaching term is non-zero in the
  training logs (per game, last 100: unit_exposed about -10.5, exposed_loss about -7.6, hanging_population about
  -1.9, organization_first +1.0, train_rider about 1.0); the anchor KL is logged (0.005-0.023). About 75-95 steps/s.
- Step 0, all coaching terms off, 2,000 decisions vs the champion (data seeds 30000+): the network ppo.py's
  `--init-from` builds from 1M, and the run's checkpoint saved inside the critic warm-up, both give max |delta
  logit| 0.0 against 1M, with 0 argmax differences; value and privileged critic also 0.0.

## [Phase2-Real_Game_Explorer_Fix-119] - (2026-12-04)

### Scope (the real-game bot and the patched engine's state reader only; no environment, observation, action, reward, network or training change, so no contract version changes)

### Changes
- `tools/engine_patches/polybots-engine-0.2.0-scout-wire.patch` (new, applied on top of the export/import patch):
  polybots-engine's reader of the game's own state (`src/wire.rs`) refused any state with a queued action of
  wire kind 30, an explorer's walk waiting behind a pending choice (the walk stops at a popup, e.g. a city
  level-up, with its remaining steps queued). The bot could not load such a state, so the game froze on its turn
  until the turn timer skipped it. Kind 30 is now read as the engine's `Economy::Scout`: unit u32, steps left i32,
  seed u32, the tile it stands on, the path count i32 and the tiles visited (start first); the game stores no
  `behaviour` (non-zero only for the tutorial's explorer). Bounds as the engine queues it: 1 to 12 steps left, at
  most 12 tiles, path and steps left at most 13 together.
- `tools/real_game_bot.py`: a state the engine refuses is saved once to `~/.local/state/polyai-bot/unreadable/`
  (mode 600; the whole game, fog included; the bot never reads these files) and logged as `unreadable_state`.

### Validation
- Three real frozen states (games 9a65b778, a9b5ead7, 0d24b6f2) load with the patched engine; the unpatched
  engine refuses them. On 9a65b778 the bot chose the capital's level-up reward and built the 17-byte command
  (rules 124, kind 11, tile (8,3), option 7) with command index 68; live, after the restart, the game resumed with
  that move. The engine's tests pass (29). Two independent reviews derived the layout from the bytes; every other
  layout tried (64-bit steps, `behaviour` stored, path before tile, 16-bit count) fails to parse the state to its end.

## [Phase2-F3_For_Extras_Checkpoints-118] - (2026-12-04)

### Scope (evaluation only: the f3 search and evaluation of extras checkpoints; no environment, observation, action, reward, network or training change, so no contract version changes)
- Branch `exp/kevin-allfeat-f3` = the all-features branch (117) merged with `kevin/overnight-speed` (Devin's
  sampled-world search, 113, and the exact fast paths, 116). B0 and every checkpoint without the extra polybots
  inputs play exactly as before: same f3 game on data seed 30000 seat 1 (B0, 180 moves) at 9bf6387, at the merge
  and with this entry.
- New `tools/search_extras.py`: f3 (`tools/search_champion_candidates.py` flags, unchanged) for a checkpoint that
  reads `POLYVISION_POLYBOTS_EXTRA`. For any other checkpoint it runs `search_champion_candidates.py` with nothing
  installed. The search files (`search_polybots.py`, `search_champion_candidates.py`, `world_sampler.py`) are not
  edited: a subclass goes under the champion-candidates class.
  - The extras' per-seat game memory: a real memory updated from our real own view after every real decision, by
    PolicySeat's rule (not at the env's held-back village captures). Every candidate (and the unplanned argmax
    seat) plays on a copy of it as it was before the decision; each replayed world gets its own copy, updated at
    each replayed move of ours from that world's own view; the two-ply turn reads each fork's own memory. Imagined
    moves never touch the real memory.
  - The fog critic keeps B0's input (it was distilled from B0's privileged critic): built with B0's layout, it
    reads the run's observation without the unit-status planes and the extra planes and scalars.
- `polybots_extra.copy_memory`: an independent copy of a seat's memory (without the last turn object it holds by
  identity).
- Merge fixes: `PolicySeat` encodes an extras seat on the slow path without the turn memo (the extras depend on the
  seat's memory, the memo key is the turn alone); `polybots_fast_encoder.wrapper_supported` is False for extras or
  extra-action wrappers (no extra block in its layout); `SnapshotOpponent.act_batch` strips an older snapshot's
  inputs with 117's range list; `evaluate_polybots --first-seed` is an alias of `--seed-start`.

### Validation (polybots diagnostics on data seeds 30000+, not canonical)
- Extras plain evaluation unchanged by the merge: the 1M all-features checkpoint vs champion_polybots, seed 30700
  seat 1, 499 moves, identical at 98ee20f and here.
- Memory: f3's code with K=1, 1 world (the argmax policy planned in a sampled world) plays the same 499 moves as the
  plain evaluation; without `search_extras.py` (fresh memory per candidate) it departs at move 85.
- Replayed worlds: with every hidden component from the true state (ORACLE worlds, K=4, 2 worlds, seed 30701),
  46/53 replay-built memories equal the home seat's exactly; the 7 others are the forks whose own views departed
  during our turn.
- Fog critic: on 600 positions (seeds 30710-30711, random play) its input from the 1M run's observation and its
  value are bit-identical to B0's.
- `tools/tests/test_search_extras.py`.
- Speed: one f3 game of the 1M checkpoint vs champion_polybots (seed 30700 seat 1, Mac, one process beside a
  training run): 79 s of search per learner turn (B0 on the same Mac: 3-8 s). The extras take the slow encoder,
  every decision computes the extra inputs, and the replayed worlds' memory updates took 152 s of the 1351 s.

## [Phase2-Polybots_Extra_Inputs-117] - (2026-12-03)

### Scope (combat on polybots-engine only, opt-in; Phase 1, Tribes and every existing checkpoint are untouched)
- `POLYVISION_POLYBOTS_EXTRA=1`: the inputs B0 cannot see (audit: Kevin's `b0-missing-features-handoff.md`), computed
  from the mover's own view by the new package `pol_env/Tribes/py/polybots_extra` (8 groups: units, cities,
  territory, terrain, threat, memory, opponent, actions). Each group lists its planes, scalars and legal-action
  features. The order of the groups and of the names is the layout, so new names may only be appended.
- **Contract:** the environment version gains `+polybots_extra_v1` (after `+unit_status_v1`). The legal-action
  feature version gains `+polybots_extra_features_v1`. Old checkpoints are refused by an extras env, and the reverse
  holds too. Turning it on requires `POLYVISION_ENGINE=polybots`.
- **Layout:** extra planes come after the unit-status planes, and extra scalars at the very end
  (`ObservationLayout.polybots_extra*`, init_from's `_LAYOUT_BLOCKS`). Extra legal-action features come after the
  unit-status ones.
- **Warm start:** `ppo.py --init-from` B0 may add, in one step, `POLYVISION_UNIT_STATUS=1`, `POLYVISION_POLYBOTS_EXTRA=1`,
  `POLYVISION_COMBAT_RULES_OFF=<list>` and `POLYVISION_COMBAT_EXTRA_ACTIONS=<list>` (growable). New inputs start at
  zero weight, and the critic is kept, because these suffixes do not change the reward.

### Changes
- `environment_contract`: `POLYBOTS_EXTRA_*` constants, `resolve_polybots_extra`, `polybots_extra_of_version`,
  `polybots_extra_sizes`, and `observation_layout(..., polybots_extra=)`.
- `register_env.TribesGymWrapper`:
  - `POLYBOTS_EXTRA`, the version suffix, and the feature names `pbx.<group>.<name>`;
  - `_dict_to_array` copies the planes and scalars `polybots_env` put in `obs["_polybots_extra"]` (zeros when absent,
    e.g. the wrapper's own Tribes reset that sizes the observation space);
  - `_append_polybots_extra_features` fills the extra feature columns.
- `polybots_env`:
  - `attach_extra` computes the extras for the learner (one memory per game), for every `PolicySeat` (league
    snapshots, evaluations; one memory per seat per game) and for the privileged critic's merged view (no memory:
    memory features are zero);
  - `checkpoint_interface` and `use_checkpoint_interface` know the new setting, and list settings may grow over a
    checkpoint that had none;
  - `load_snapshot` lets an older snapshot (B0) play in such a run: inputs it never had are dropped, the run's extra
    action families are masked, and wrapper rules off don't matter.
- `combat_selfplay.without_unit_status`: drops unit status and/or the extra inputs (a list of observation ranges).
- `init_from._reward_version`: unit status, extra inputs, rules off and extra actions keep the critic.
- `ppo.py`: legal-action feature dim includes the extras, and the growable settings are listed.
- `tools/widen_checkpoint.py --extra` and `tools/check_widened_logits.py --extra`: the widened B0 is checked against
  B0 on real games (logits, argmax, value, privileged critic).
- `tools/diag_step0_extra_actions.py`: the policy mass per action type at step 0 of such a run (diagnostic).

### Numbers (diagnostics, data seeds 30200+)
- Sizes: 123 planes, 240 scalars and 110 legal-action features. With unit status, the observation grows from
  6,695 to 22,423 and the features from 47 to 161. With the 7 extra action families, the catalog grows from 93,454
  to 108,821.
- Step 0: B0 grown by `--init-from` vs B0, 300 decisions against the argmax champion on seeds 30200+
  (`check_widened_logits --extra`, inputs only): max |delta logit| 1.1e-5, 0 argmax differences, value 4.8e-7,
  privileged critic 1.5e-5.
- None of the seven extra action types was legal in 400 step-0 decisions against rush. Each needs a tech or 3 kills
  first.
- Cost: 1.8 ms per decision for all 8 groups (measured over 500 decisions). The learner's env step goes from about
  18 ms to about 26 ms. League snapshots that do not read the extras (B0) skip computing them, and the privileged
  critic's extras stay zero.
- Tests: `tools/tests/test_polybots_extra_*.py` (8 groups, written and adversarially reviewed one by one) and
  `test_polybots_extra_integration.py`.

## [Phase2-Fast_Paths-116] - (2026-12-03)

### Scope (speed only; every output is bit-identical, so no contract version changes)
- `tools/kevinz_bot/champion.py`: a fast inference path for the champion (views, encoding, trunk, heads), on by
  default. `POLYVISION_FAST_CHAMPION=0` runs the original code. A per-shape runtime self-test keeps the original
  trunk on a machine whose BLAS is not bit-identical; `champion.fast_stats()` reports the gates and that test.
- `pol_env/Tribes/py/polybots_fast_encoder.py` (new), used by `WrapperEncoder.encode`, `array` and `copy`: a
  vectorised encoder, on by default. `POLYVISION_FAST_ENCODER=0` runs the original code. Settings it does not
  reproduce (debug info mode, strict coordinate asserts, equivalence checks) hand back to the original path.
- `pol_env/Tribes/py/polybots_fast_policy.py` (new): `load_snapshot` wraps a snapshot's `get_action_distribution`
  with a memo keyed on the exact input bytes (batch 1, inference mode only) that returns the network's own earlier
  output. `POLYVISION_FAST_POLICY=0` turns it off; `POLYVISION_FAST_POLICY_VERIFY=1` reruns the network on every hit
  and raises on any bit difference. The training league calls `load_snapshot(..., memo=False)`.
- `WrapperEncoder.translate_encode` (used by `PolicySeat`): a memo of translate + encode per exact turn (BLAKE2b
  digest of every turn field translate reads, plus the turn count), shared by an encoder and its copies, LRU of 256.
  `POLYVISION_FAST_TURN_MEMO=0` turns it off. `PolybotsCombatEnv` (training) gives its opponent encoder no memo and
  the league loads snapshots with `memo=False`, so training uses neither memo (it still uses the bit-exact fast
  encoder and fast champion unless those are turned off).
- APPROXIMATE, opt-in, default off: `pol_env/Tribes/py/polybots_trim_policy.py` (`POLYVISION_POLICY_TRIM=1`) runs a
  composed spatial snapshot's action head on the valid slots only instead of all 512 padded slots. Not bit-exact
  (last-bit differences in about a third of logits; no argmax change on 2,699 recorded positions), so judge it by
  win rate. `tools/bench_search.py compare --fast-env POLYVISION_POLICY_TRIM=1` measures it against slow.
- `POLYVISION_FAST_CHAMPION` is read once, at import; the other toggles are read on every call. The four toggles at 0
  do not turn the trim off: `POLYVISION_POLICY_TRIM=1` trims on its own (`bench_search.py` sets it to 0 in both modes
  unless `--fast-env` asks for it).
- New tools: `tools/bench_search.py` (f3 slow vs fast: identical-games check and s/turn), `tools/check_fast_paths.py`
  and `tools/check_fast_champion.py` (equivalence on recorded positions), `tools/bench_champion_hooks.py`.
- Tests: `tools/tests/test_fast_champion.py`, `test_fast_encoder.py`, `test_fast_policy.py`, `test_trim_policy.py`,
  `test_bench_search.py`.
- The search files (`search_polybots.py`, `search_champion_candidates.py`, `world_sampler.py`) are not changed.
- Results (diagnostics): 20/20 identical f3 games fast vs slow on data seeds 30000-30009 x 2 seats
  (`outputs/evaluations/aws_bench_f3_seeds30000-30009`, champion and encoder paths: 1.27x s/turn), and 20/20 again
  with both memos too (`aws_bench_f3memo_seeds30000-30009`: 1.30x), and 20/20 at the final code
  (`aws_bench_f3x_seeds30000-30009`: 1.30x). With the opt-in trim: 1.43x on the same seeds
  (`aws_bench_f3trim_seeds30000-30009`) and 1.42x on seeds 30010-30020 (`aws_bench_f3trim_seeds30010-30020`), every
  game identical (42/42), which the trim does not guarantee. The section number
  may need renumbering when merged next to other branches' entries.

## [Phase2-Unit_Status_Growth-115] - (2026-12-02)

### Scope (combat on polybots-engine only, opt-in; Phase 1, the Tribes default and every existing run are untouched)
- Fine-tuning a polybots checkpoint trained without unit status (B0, Devin's Oumaji policy) with
  `POLYVISION_UNIT_STATUS=1` (CHANGELOG 087), with the new inputs at zero weight so step 0 is B0, and anchoring it to
  B0 with `--teacher checkpoint:PATH`. Before this `ppo.py --init-from` refused the flag on polybots, and the anchor
  check refused B0 in a unit-status run.
- No contract bump: the widened interface is the existing unit-status contract (`+unit_status_v1`,
  `+attack_outcome_v1`, 7,300 observation dims, 51 features), and the widened network computes what the source
  computes (numbers below).

### Changes
- `polybots_env.use_checkpoint_interface(..., growable=())` (the mechanism and name of PR #53, which uses it for
  tribe inputs): a setting in `growable` may be given as "1" over a checkpoint without it (logged); anything else
  that differs is still refused. Only `ppo.py --init-from` passes `growable=(POLYVISION_UNIT_STATUS,)`;
  evaluators (`start_tribes_wrapper`), `load_snapshot` (league snapshots) and the benchmarks pass none and keep
  refusing.
- `polybots_env.load_snapshot`: in a unit-status run, a snapshot without unit status is checked against the
  interface it expects (`combat_selfplay.without_unit_status`, applied before `checkpoint_origin`), and it plays with
  those inputs dropped, as `SnapshotOpponent` already did on Tribes. This covers raw B0 in the league (`cluster/cloud/
  train.sh` defaults `LEAGUE_GLOB` to `INIT_FROM`) and `finish.sh`'s head-to-head against `snapshot:$INIT_FROM`.
  Before, the check refused it, and `CombatLeague.choose` dropped it into `rejected` without a word, so B0 never
  played and snapshot games fell back to the default opponent. Any other mismatch is still refused.
- `CombatLeague.choose` prints each rejected snapshot once, with its path and the reason (`[LEAGUE] snapshot
  rejected`).
- `ppo.py --resume` on polybots re-applies the resumed checkpoint's own interface (`use_checkpoint_interface` on its
  sidecar, nothing growable) before the unit-status feature-dim adjustment. `cluster/cloud/launch.sh` also saves
  `POLYVISION_UNIT_STATUS` with the run's settings. Before, a resume with a clean environment (a Spot eviction, then
  `launch.sh resume` at boot) built 47 features against the run's 51 and `check_resume_args` exited on every boot.
  An explicit setting that differs from the run's interface is refused.
- `init_from.py`: `--init-from-reset auto` no longer resets the critic when the only version difference is
  `+unit_status_v1` (inputs only, same reward). The report names grown legal-action features as such. The tensors
  unit status widens on `spatial_resnet_composed` were already grown correctly: `spatial_backbone.stem.0.weight`
  54 → 59 channels (by layout block) and `action_feature_encoder.0.weight` 47 → 51; the scalar branch (161) and the
  action-type table are unchanged.
- `privileged_critic.load_privileged_critic_for_init`: with the checkpoint's sidecar, input layers (stem, scalar
  layer, normaliser statistics) are now remapped by observation layout with init_from's code. Before, new stem
  channels were assumed to come last (true for unit status, wrong for a rules change). Without a sidecar it falls
  back to that behaviour.
- New `tools/widen_checkpoint.py SOURCE --unit-status --output OUT`: writes the unit-status copy of a checkpoint
  with the same growth code as `--init-from` (policy, and the privileged critic when one is beside the source).
  - The sidecar gets the observation dim, feature dim, feature version and environment version a fresh unit-status
    run records (same types), plus `widened_from` (source path, SHA-256, critic SHA-256, source interface).
  - It refuses any growth that leaves a tensor fresh or a source tensor unused, and checks that the new inputs hold
    exactly zero weight and every other tensor is unchanged.
  - The copy loads as `--teacher checkpoint:OUT` in a unit-status run, as a league snapshot (`load_snapshot`) and in
    `evaluate_polybots.py`.
- New `tools/check_widened_logits.py`: two `PolybotsCombatEnv`s in lockstep from the same seeds. One has unit
  status off and plays the source; the other has it on and plays the widened copy, or the network
  `--init-from` builds in-process.
  - At every decision it asserts the same legal actions, the same observation outside the unit-status planes and
    the same base features.
  - It compares logits, argmax, the policy's value and the privileged critic's value, then steps both envs with
    the same action.
  - It exits 1 if max |Δ logit| > 1e-4 or any argmax differs. It refuses held-out (20000-29999) and training seeds.
- `tools/evaluate_polybots.py`: `--seed-start` (default 1), so `--seed-start 5001 --seeds 200` plays 5001-5200.
  Seeds 20000-29999 are held out and refused (by `schedule` and the CLI), as are training seeds. Pairing
  (`--baseline`) stays keyed by seed. The docstring no longer says to export `ENGINE_FAST_RULES` (engine_fast 0.2.0
  carries rules 124). `--engine kevinz` with another learner tribe now fails in argument parsing; before it raised a
  NameError.
- `tools/pair_polybots_evals.py` from PR #50, unchanged (self-contained: it imports only `evaluate_polybots.paired`).

### Validation (polybots diagnostics on development seeds, not canonical)
- B0 (`polybots_az_cpu_oumaji_s1_final:v0`, step 6,832,896, sha256 842b3493…) widened, then
  `check_widened_logits.py`: Oumaji learner, rush opponent, Drylands, 20 turns, argmax. The champion's weights were
  not on this machine.
  - Seeds 5001-5002, 200 decisions: max |Δ logit| 0, 0 argmax differences, Δ value 0, Δ privileged critic 0.
  - Seeds 5001-5006, 1,000 decisions:
    - widened file: max |Δ logit| 7.6e-6, 0 argmax differences, Δ value 2.1e-7, Δ critic 1.5e-5;
    - in-process `--init-from` network: the same numbers;
    - `--policy sampled`: 7.6e-6, 0 differences.
  - Seeds 1-6, 1,000 decisions: max |Δ logit| 8.6e-6, 0 differences.
  - Every decision had non-zero unit-status planes; 42-46% had attack-outcome features. A copy with 0.5 added to the
    new feature weights fails (Δ logit 1.33).
- The widened sidecar equals, field by field, the sidecar a fresh `POLYVISION_UNIT_STATUS=1` polybots run writes
  (all `CHECKPOINT_REQUIRED_FIELDS`, network arch, privileged critic).
- After the fixes above: `check_widened_logits.py` on B0 and the widened copy, seeds 5001-5002 (3 games), 200
  decisions: max |Δ logit| 0, 0 argmax differences, Δ value 0, Δ critic 0. `evaluate_polybots.py` with the widened
  copy against `snapshot:<raw B0>` (seeds 5001-5003, both seats, scratch output): 6 games completed, seat-1 win
  rate 2/3 and seat-2 1/3, as expected for two copies of one policy.
- Smoke training runs (scratch, deleted):
  - `ppo.py` with `POLYVISION_ENGINE=polybots POLYVISION_UNIT_STATUS=1 POLYVISION_POLYBOTS_LEARNER_TRIBES=10`,
    `--init-from` B0, `--teacher checkpoint:<widened B0>` and `--privileged-critic`, 2 envs.
  - It ran with observation 6,695 → 7,300 remapped and features 47 → 51 grown. The critic loaded grown
    (`privileged_critic_init: loaded`), nothing was left fresh or unused, and no source tensor was dropped.
  - With 1 epoch and 1 minibatch (the KL is taken before any optimizer step), `losses/anchor_kl` = 0.0.
  - With `--async-update --trim-legal-padding --shm-privileged-obs`, 2 iterations × 2 epochs × 2 minibatches: it
    completed and saved.
  - `--resume` smoke with the planned run's shape: league on, `LEAGUE_GLOB` = raw B0, `SIMPLE_PROB` 0,
    `--teacher checkpoint:<widened B0>`, LR 1e-4, the three speed options, 2 envs.
    - Run 1: `--init-from` B0 with `POLYVISION_UNIT_STATUS=1`, 1,024 steps, saved. Every finished game was against
      a snapshot (pool size 1, B0), and nothing was rejected. Before the `load_snapshot` fix, the same setup logged B0
      as rejected.
    - Run 2: `--resume RUN_DIR` with `POLYVISION_UNIT_STATUS` unset, to 2,048 steps. It took unit status from the
      resumed sidecar (51 features) and completed with league games (pool size 3: B0 and its own snapshots).
- `tools/tests/test_unit_status_growth.py` (new, 14 tests; the live league-snapshot test needs
  `POLYVISION_RUN_JAVA_TESTS=1`):
  - growable refusal and acceptance, and `ppo._polybots_interface_from_init`, for `--init-from` and for `--resume`
    from a clean environment (and a refusal of an explicit `POLYVISION_UNIT_STATUS=0`);
  - `launch.sh` saves `POLYVISION_UNIT_STATUS`;
  - the auto reset;
  - version insertion;
  - the widen round trip: shapes, sidecar, provenance, zero new weights, equal logits, value and critic on random
    unit-status inputs;
  - anchor and snapshot acceptance of the copy. The anchor still refuses the source, but `load_snapshot` takes it
    (offline with a stub wrapper, and live: both play a move in a unit-status env).
- `tools/tests/test_combat_selfplay.py`: a rejected snapshot is logged once.
- `tools/tests/test_evaluate_polybots.py`: `--seed-start`, held-out refusal, pairing by seed across ranges.


## [Phase2-World_Search-113] - (2026-12-02)

### Scope (evaluation tool only; no environment, observation, action, reward, network or training change)
- `tools/search_polybots.py --worlds N`: the turn search plays each candidate turn, and the reply model's turn, in N
  worlds sampled from our own view instead of in forks of the true game, and averages the score over the worlds (a
  game that ends in a world scores the outcome reward, 30 for a win and -10 for a loss). The search reaches the real
  game only through `world_sampler.OwnView`, which raises on anything but our view, our legal moves, the public
  settings, the turn counts and our own city incomes and progression row. A plan is played on the real game by move
  descriptor. It is dropped and the turn planned again when our real view departs from the world's, or when the next
  move is not legal (`--max-replans`, 8 per turn). Needs `--reply-model champion`; `--record` is refused.
- New `tools/world_sampler.py`: the sampler (priors in its docstring) and `ViewMemory` (enemy units seen walking
  into the clouds, our city rewards, our stars at the end of each turn).
- New `tools/engine_patches/`: a patch for polybots-engine 0.2.0 that adds `Batch.export_state` and
  `Batch.import_state` (the engine's own JSON checkpoint; a loaded `Batch.load` state plays only one seat). It is
  built into a separate directory; the stock engine in `.venv` is unchanged, and everything else runs without it.
- `WorldDiagnostics` (search_polybots.py) checks the worlds against the true state, for the record only. Its `diag_*`
  counters land in `episodes.jsonl`.
- Tests: `tools/tests/test_world_search.py`, skipped without the patched engine. They check that:
  - OwnView refuses the hidden state;
  - each world shows exactly our view and keeps playing;
  - two true states with the same view give the same world;
  - a world-mode game runs with the real game's other-seat view and true-state forks made to raise.

### Later the same day (search mission; diagnostics)
- `search_polybots.py --worlds`: lockstep forks with a batched champion reply, `--terminal critic`,
  `--replay-missing stop`, `--keep-argmax majority`, `--replan-on decisions`, `--world-agg`, `--watch-moves`,
  structured candidates (`--research-candidates`, `--spend-candidates`), `--temperature`, and the ORACLE ablation
  `--world-oracle` (labelled ORACLE).
- `--phase-budget` (K and worlds by turn, one batch per budget) and `--deviation-candidates` (the argmax turn with
  the second-ranked choice at one decision).
- `--two-ply` (rank 7): after the reply, the argmax policy plays our next turn in every fork or world, then the
  critic scores. In world mode the follow-up turns run in lockstep with one batched policy call per step.
- `pol_env/Tribes/py/combat_selfplay.py`: `SnapshotOpponent.temperature` (default 1.0), `.pick_rank` (default 0)
  and `act_batch` (argmax only, used by `--two-ply`), so no change to existing play. Only the
  search's sampled candidates set it. No observation, action or reward change, so no contract bump.

## [Phase2-Kevinz_Champion_On_Polybots-112] - (2026-12-01)

### Scope (combat only, opt-in; Phase 1, the Tribes default and every existing opponent are untouched)
- New `tools/kevinz_bot/champion.py`: kevinz917's champion (raw policy, Apache-2.0, audited commit 03b8dd2) plays a
  seat of a polybots-engine game (engine_fast, the game's rules 124) against any tribe. Before this it ran only on
  their own engine (rules 123, Bardur only). In numpy, in the env worker's process (no JAX, no policy server):
  - their observation (engine-rs `kernels.rs observe`, the fields observation version 1 reads), built from the
    engine_fast view of the seat to move, the other seat's view (for `detect` only), the mover's progression row
    (embassies, monuments) and city incomes (workshops of captured cities), and a per-game memory of the
    champion's own moves and views (city rewards, temples, resources under improvements)
  - their feature encoder (`rl/observation.encode_view`, 138 board channels, 397 globals)
  - their network (normalized-v2, 2 x 64 residual blocks, 519,267 parameters; weights read at run time from their
    clone or `KEVINZ_CHAMPION_WEIGHTS`, SHA-256 checked, never committed)
  - their 17-family action catalog over engine_fast's move rows (family, then source, then target, each masked to
    the legal entries), argmax by default
  - the champion always plays Bardur; the learner can be any tribe
- `pol_env/Tribes/py/polybots_env.py`:
  - `POLYVISION_POLYBOTS_OPPONENT=champion_polybots[:sample]` (fixed opponent), and
    `POLYVISION_COMBAT_LEAGUE_SCRIPTED=champion_polybots` with the league (a `_PROB` share of the games). Logged as
    the kevinz bots are (`combat_end_raw_win_vs_kevinz`, `combat_league_opponent=champion_polybots`).
  - `make_batch` also asks engine_fast for the `progression` and `city_work` outputs. They are read only by the
    ported champion; no observation, action or reward of ours changes, so no contract bump.
  - The env loads the champion when it starts, so missing weights fail at once.
- `tools/evaluate_polybots.py`: `--opponents champion_polybots` (the champion's tribe is Bardur in those games).
- `tools/kevinz_bot/validate_champion.py`: validation against their engine (below).
- `cluster/cloud/recipes/champion_polybots.env`: league recipe for an Oumaji learner against the ported champion.
- Docs: docs/kevinz-bot.md, "The champion on polybots-engine".

### Validation (kevinz diagnostics / polybots diagnostics, not canonical)
- Against their engine, 24,502 positions of 20 games (`outputs/kevinz_champion_port/validation_11x11.json`):
  - the action catalog built from engine_fast-format rows equals their legal mask at every position
  - numpy against their JAX network (their policy server's label op, 6,125 positions, 415,769 legal entries):
    largest log-probability difference 2.9e-5, same argmax at every position
  - observation fields: 35 of 40 identical everywhere; the rest differ only where engine_fast hides something
    (see the docs)
  - the champion's argmax move from the engine_fast-built view equals its move from their own view at 99.8% of
    positions
- On polybots-engine (`outputs/evaluations/polybots_diag_*_vs_champion_polybots_11`, 100 games each, 30 turns):
  riders 8M wins 1, d332k_sp 3; on their engine they won 0 and 9.
- The champion costs 0.6 ms a move on one Mac core. Their JAX server cost 2.0 ms a move here, plus a 300-400 MB
  process per env worker.
- `tools/tests/test_kevinz_champion.py` (13 tests; the ones needing their clone, their engine or engine_fast skip
  without them).

## [Phase2-Kevinz_Distillation-109] - (2026-11-30)

### Scope (combat only, opt-in; Phase 1 and the Tribes default are untouched)
- New `tools/kevinz_distill/` distils kevinz917/superhuman-polytopia-bot's champion (Apache-2.0) into our combat
  policy (docs/distillation.md). **The starting strength of a distilled checkpoint comes from their model.**
  - `generate.py`: games on their engine, either champion self-play, or a student checkpoint against the champion
    (DAgger). It records every decision: our observation and legal slots, the champion's probability of each slot,
    the mass on moves we cannot express, the champion's value, the privileged observation and the outcome.
    Shards go under `runs/`, never into git.
  - `train.py`: cross-entropy to the teacher's distribution; the actor's critic and a privileged critic regress
    on teacher value + outcome. It writes a normal checkpoint, its sidecar (with a `distillation` record) and the
    privileged critic.
  - `summarize.py`: data statistics.
- `tools/kevinz_bot/server.py`: new op `label`. It returns their policy's log-probability of every legal catalog
  entry (the product of the family, source and target softmaxes) and the value head. Client side:
  `KevinzClient.teacher_label`.
- New network architecture `spatial_resnet_composed_wide`:
  - 2,064,226 parameters: 128 channels, 6 residual blocks, 256 spatial, 128 state and scorer
  - new arguments `SpatialResNetAgent(widths=...)` and `SpatialResNetBackbone(blocks=...)`
  - the defaults build exactly the earlier network (same keys, 331,682 parameters), so every existing checkpoint
    loads unchanged
  - the sidecar records the architecture as `network_arch`, so older code refuses the unknown name and no
    contract bump is needed
- `cluster/kevinz_distill_rl.sh`: RL from a distilled checkpoint on their engine. The champion plays 50% of the
  games and the league the rest; the anchor KL (`--teacher checkpoint:INIT`, CHANGELOG 108) decays over half of
  training; the reward is outcome-only by default.
- Distilled checkpoints carry the kevinz engine marker (`+kevinz_r123_v1`), like any checkpoint trained there.
  Observation and action layouts are unchanged. Such a checkpoint initialises a polybots-engine run as it is.
- Records:
  - `d332k_sp`: 9/100 against the raw champion (riders 8M 0/100, paired +9.0 ± 2.9); polybots diagnostic vs rush
    0.93 (riders 0.90, +3.0 ± 2.5)
  - W&B `polyai-stanford/polyAI/distill_d332k_sp:v0`
  - details in docs/experiments.md
  - THIRD_PARTY_NOTICES.md credits their model for the distilled strength

### Validation
- `tools/tests/test_kevinz_distill.py` (pure):
  - sparse observation rows
  - the teacher's mass per slot and the unexpressed mass
  - sequential greedy
  - the default network's keys and parameter count
  - the wide network
- `tools/tests/test_kevinz_bot.py` (server, opt-in `KEVINZ_RUN_SERVER_TESTS=1`): the labels sum to 1 and cover
  exactly the shim's legal moves, and their sequential argmax is the move their policy plays (50/50 positions).
- `cluster/cloud/train.sh` on main from `d332k_sp`: 5,120 steps (polybots-engine, league, MPS), policy and
  privileged critic loaded.

## [Train-Anchor_KL_Teacher-108] - (2026-11-30)

### Scope (training only, opt-in: `--teacher checkpoint:PATH`; the default path is unchanged)
- `ppo.py --teacher checkpoint:PATH` (`py_rl/cleanrl/cleanrl/anchor_kl.py`) adds coef(t) × KL(anchor ‖ policy)
  over the legal slots to the PPO loss, with the existing `--teacher-coef` / `--teacher-decay-frac` schedule.
  - The anchor is a frozen checkpoint, normally the distilled start of a run (docs/distillation.md on
    `feat/kevinz-distill`): AlphaStar-style regularisation towards the supervised policy while RL takes over.
  - It runs in the learner only, one forward pass without gradients per minibatch, so it works on any engine
    (allowed with `POLYVISION_ENGINE=polybots`) and with `--async-update`. It reads the minibatch's own, possibly
    `--trim-legal-padding` trimmed, legal tensors and computes the KL in float32 (`--update-precision`).
  - The anchor is loaded once before training and is read-only. It is refused unless its action interface
    (catalog fingerprint, legal-feature version and dim, observation dim, environment version without the engine
    marker) is the run's. The anchor and kickstart modes are exclusive (asserted).
- Recorded in the sidecar as `training_teacher` (mode `checkpoint`, loss `anchor_kl_v1`). Logged as
  `losses/anchor_kl` with the update's scalars, and `charts/teacher_coef`. What a checkpoint sees or does is
  unchanged, so no contract bump.

### Validation
- `tools/tests/test_anchor_kl.py`: path parsing; the interface check (same interface on any engine passes; a riders-interface, other-catalog or other-feature-dim anchor is refused); KL of a policy against itself = 0, positive against another
  network; gradients reach only the policy.
- Smoke: 1,024 steps on polybots-engine with `--async-update --trim-legal-padding` and the 4M league as anchor and
  init (anchor KL 0.081 → 0.065, coefficient 1.0 → 0).
- `test_learner_speed`, `test_teacher_kickstart`, `test_ppo_experiment_options`, `test_polybots_env` pass.
## [Eval-Arena_Open_Table-105] - (2026-11-30)

### Problem
- PolyBot Arena's open table ("Free tribe choice, any board size, any map type") lists only bots that accept the
  `open` tribe rule (polybots-arena 0.3.0, protocol 3: each bot picks its tribe), every board size and every map
  type. The adapter accepted only 11x11 dryland under drawn tribes, and the 0.2.0 client it was written for is now
  refused by the server.

### Scope (tools/arena_bot.py only; no environment, network or training change)
- CLI defaults: every size (11-30), every map type (1-6), tribe rule `open`. The bot refuses to start with a
  polybots-arena older than 0.3.0.
- Tribe: `pick_tribe` answers the arena's pick with Bardur (then Imperius, Xin-xi, Oumaji): the learner's tribe in
  every training game, and the riders 8M checkpoint's best or near-best in its head-to-heads.
- Boards above 11x11: `SizedPolicy` runs the composed spatial network on an n x n board. Its weights are
  size-independent: the spatial reshape, the coordinate-to-tile lookup and the action-type table are redone for
  n. For each size there is one more wrapper, reset on a plain n x n level and checked to differ from the
  checkpoint's interface in geometry only, with up to 4,096 legal moves. Other architectures leave larger boards
  to the heuristic.
- More than 9 of our own cities (the observation's slots): the policy sees and is offered the capital, then
  the highest-level cities. Below 90 s of clock left in a game, the heuristic plays. The per-turn move cap scales
  with the board's area.
- `ADAPTER_VERSION` is `arena_adapter_v4`.

### Validation
- `tools/tests/test_arena_bot.py`: 41 tests pass, with `POLYVISION_RUN_JAVA_TESTS=1` too. `SizedPolicy` matches
  the agent on 11x11; 14x14 and 30x30 turns encode and play; the city cap, tribe pick, low-time fallback and
  turn cap are tested. Offline against the installed polybots_arena 0.3.0, main's hello passes the server's
  parser and a pick is answered with Bardur.
- Riders 8M checkpoint on 11x11: the same move as v3 on all 2,878 compared recorded turns.
- Local engine_fast 0.2.0 games against the scripted rush bot (diagnostic):
  - One game per size and map type (36, cut at 1,500 moves): no encoding error, no stall.
  - Full games, two per size for dryland, continents and water world: 18 wins, 18 draws, no losses. All 12
    dryland games are wins; the draws are on the water maps (no naval rules in our engine).
  - The heuristic-only bot drew all 36 of the same games.
  - Speed: 5-8 ms per move at 11x11, up to 38 ms at 30x30, at most 326 s of thinking in a 10,000-move 30x30
    game.
## [Fix-Polybots_Golden_After_Kevinz-107] - (2026-11-30)

### Problem
- Since #44 (Kevinz bot opponent, CHANGELOG 106), `tools/tests/test_polybots_speed.py` GoldenTraceTest failed on
  main for both interfaces from the first step: `want 2436451aa7785ae1df04, got fe13aed4325b4712e85e` (default).
- Cause: `PolybotsCombatEnv._start_game` added `polybots_opponent` to every game's `episode_info`, which is part of
  the info returned at reset. Observation, reward and legal features were unchanged, but the info was not, and the
  golden traces hash every info entry.

### Fix
- `polybots_opponent` is set only for games against kevinz917's bot (where it names the bot). Every other game's info
  is what it was before #44 again.

### Validation
- With a fresh JDK 11 build and `POLYVISION_RUN_JAVA_TESTS=1`, GoldenTraceTest passes for both interfaces, with the
  goldens unchanged.
- Also passing: `test_polybots_speed`, `test_kevinz_bot` (server tests on), `test_arena_bot`, `test_polybots_env`,
  `test_evaluate_polybots` (99 tests), and core CI.

## [Phase2-Combat_Polyfish_Opponent-103] - (2026-11-20)

### Problem
- The 4M seat-swap league model beats SimpleAgent, MCTS and RHEA in every game (CHANGELOG 102), so none of them
  measures progress any more, and all three play alike. We need an opponent with a different, stronger style.

### Scope (combat opponents only; default training, evaluation and Phase 1 unchanged; no contract bump)
- New `players.heuristics.PolyfishScorer` + `players.PolyfishAgent`: a Java port of the hand-written move scorer
  `score_move` (polyfish-rs/src/ai/scoring.rs, research.rs, army.rs) of HenBOMB/polyfish (Apache-2.0, commit
  5ee3497; credited and the changes listed in both file headers; the repo has no third-party-notices file).
  - Same priority bands as polyfish: city level-up rewards 200+ (by reward type), capture 100.1 (city) / 100 (ruin,
    Tribes EXAMINE) / 99.8 (village), step onto the enemy capital 99 / an enemy city 96, kill 75, damage > 5 HP 50,
    chip 30 (+15 on each when the target is on/next to our territory or a village/ruin), suicide attack 1, end turn 0.
    Kill/suicide use Tribes' own damage formula (`AttackCommand.computeAttackResults`, retaliation rules included).
  - Steps: 35 + 43 onto a village/ruin + 6 x regional openness (unexplored share of the 7x7 window) + resources
    next to the destination on unowned ground (x openness, capped) + 4 per newly revealed tile (Tribes vision) +
    20/up to 12 for approaching the nearest explored village/ruin + up to 6 pull to the centre.
  - Summons: -10 on turns 0-1; 15, +15 if a visible enemy is within 3 tiles of one of our cities, army size vs city
    count (+8 / -15), unit value x 10 (polyfish's table, mapped onto Tribes units), +15 for the super unit, screen /
    ranged / mobility composition bonuses. Build/harvest 22 with polyfish's adjacency, clustering, road-connection
    and level-up terms; research 8-18 from polyfish's tech-utility table (+5 when a unit stands on a village);
    abilities (veteran 35, recover by HP and defence bonus, convert 20, clear forest, disband -50, destroy -10, ...).
  - Turn: greedy argmax after every action (polyfish's greedy teacher at temperature threshold 0), seeded tie-break.
    Polyfish never chooses EndTurn while another move exists; here the turn ends when no action scores above 0, so it
    does not disband units, destroy buildings or buy units on turns 0-1 (all below 0 in polyfish too).
  - Dropped (no Tribes rule or counterpart): Perfection-mode temple timing and Park preference, lighthouses, Market,
    Scout skill vision (Tribes' own +1 for mountains, battleships and cloaks is used), Explode/Swarm/FreezeArea,
    Starfish, the opening book, the hidden-resource terrain proxy (Tribes shows every resource on explored tiles),
    Resign. Tribes diplomacy actions score -1 (never played); boat upgrades and heal-others score 10 (generic ability).
  - Fog: it reads only explored tiles (the tribe's obs grid), and as an opponent it plays its own fogged view.
- Java, `PythonEnv`: `setOpponentAgent("polyfish", seed)`. New `playsOwnView()` (MCTS, RHEA, polyfish): those turns
  go through `playSearchOpponentTurn` (102): player ids set, a fresh `gs.copy(tribe)` per action with seeded copies,
  100-action cap and infeasible-action counters. `setSearchOpponentFullInformation` also applies to polyfish.
  `opponentConfigJson()` describes it. SimpleAgent, MCTS and RHEA are unchanged.
- `tools/evaluate_combat.py --opponent polyfish` (ids `..._combat_eval_validation_polyfish_...`; canonical = the usual
  rule and the fogged view; `--opponent-budget` refused for it, `--opponent-full-information` allowed). New
  optional diagnostic policy `polyfish_agent`: the port plays our seat among the learner's legal actions, like
  `simple_agent`. `cluster/eval_combat_farmshare.sbatch`: `OPPONENT=polyfish`.
- League (`combat_selfplay.py`, only with `POLYVISION_COMBAT_LEAGUE=1`): `POLYVISION_COMBAT_LEAGUE_SCRIPTED=polyfish`
  adds it as a fixed opponent, picked in `POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB` of games (default 0.25, drawn
  first; SimpleAgent and the snapshots share the rest as before). Logged as `combat_league_opponent=polyfish`,
  `end_raw/win_vs_polyfish`, and kept out of the PFSP snapshot weights. Unset (default), the league draws the
  same random numbers as before. `cluster/combat_selfplay_v2.env`: `LEAGUE_SCRIPTED`, `LEAGUE_SCRIPTED_PROB`.
- Builds on the MCTS/RHEA opponents (CHANGELOG 102), which come in the same pull request.

### Validation (all diagnostics, NOT canonical: first 10 eval_validation maps x 5 repeats, seed 42, Mac)
- Wins of each policy in our seat (tribe 0), out of 50:

  | Our seat                    | vs SimpleAgent | vs Polyfish |
  |-----------------------------|----------------|-------------|
  | league 4M, ppo_argmax       | 50 (0 lost)    | 48 (2 lost) |
  | league 4M, ppo_sampled      | -              | 46 (1 lost) |
  | random_legal                | 1 (8 lost)     | 1 (38 lost) |
  | simple_agent (SimpleAgent)  | 19 (4 lost)    | 8 (25 lost) |
  | polyfish_agent (the port)   | 34 (1 lost)    | 11 (22 lost)|

  Polyfish is clearly stronger than SimpleAgent: in our seat it wins 34/50 against SimpleAgent where SimpleAgent
  wins 19/50, and as the opponent it beats SimpleAgent-in-our-seat 25 times to 8 (SimpleAgent: 4 to 19). It is the
  first opponent the 4M model loses to (ppo_argmax on maps 030004 and 030005). simple_agent vs SimpleAgent = 19/50,
  the same as in 102 (reproducible).
- Speed (Mac, one process): the model's games against polyfish 0.23 s (4.3 games/s; 0.18 s vs SimpleAgent), random
  0.12 s; polyfish_agent games are longer (more timeouts), about 1.3-2.1 s. No forced end turns or infeasible
  actions in any game.
- `tests/java/players/PolyfishAgentTest.java` (via `tools/tests/test_combat_polyfish_opponent.py`): captures the
  enemy capital rather than killing; kills a 1-HP warrior rather than chipping a defender (75 > 30/50); steps onto
  the enemy capital (99) before killing; ends the turn with nothing to do; an enemy on an unexplored tile is no
  summon threat. Passes on all 50 training maps. Python: labels and canonical rule, budget refused, league share,
  unchanged default stream, stats; live engine: reproducible games on the fogged view, league games in both seats,
  evaluator smoke. `tools/run_core_ci_checks.py` passes, as do the live `_seat_swap` and `_search_opponents` tests.
- Fixed-seed trajectory hashes (`tools/hash_env_trajectory.py --steps 3000 --seed 7`) identical between
  `origin/main` (49e3097) and this branch, for Phase 1 and for default combat: no default run changes.

## [Phase2-Combat_Eval_MCTS_RHEA_Opponents-102] - (2026-11-18)

### Problem
- The 4M seat-swap league model beats SimpleAgent in 600/600 canonical games, so the combat evaluation no longer
  measures progress. The engine ships MCTS (`players/mcts`) and RHEA (`players/rhea`), but
  `PythonEnv.setOpponentAgent` only knew `simple`, `random` and `donothing`.

### Scope (evaluation only; training, Phase 1 and the default SimpleAgent evaluation unchanged)
- Java, `PythonEnv`:
  - `setOpponentAgent("mcts"|"rhea", seed)` builds them as `Run.getAgent` does with `tournament.json`: DIFF
    heuristic, budget `STOP_FMCALLS` with the engine default of 2000 forward-model calls per move (reproducible,
    independent of node speed; `setSearchOpponentBudget(n)`), search depth 20, MCTS without rollouts and with
    `PRIORITIZE_ROOT`, RHEA population 1. Agent seeded with the episode seed.
  - Their turns go through a new `playSearchOpponentTurn`, which plays them the way `core.game.Game` does:
    player ids set (PythonEnv never set them, so a search would have evaluated tribe 0's position), and each
    action chosen on a fresh copy of the state: `gs.copy(tribe)` by default, the fogged view (unseen tiles are FOG,
    unseen enemy units and cities removed). `setSearchOpponentFullInformation(true)` gives the full state instead
    (a privileged, harder setting; diagnostic only). For comparison, SimpleAgent is handed the live, unfogged state,
    as it always has been. A turn ends when no unit or city has an action left. After 100 actions it is ended for
    the bot (counted in `getSearchForcedEndTurns`). An action that is not feasible in the real state becomes
    END_TURN (counted in `getSearchInfeasibleActions`). Both counts were 0 in every game below.
  - Reproducibility: `GameState.copy` used an unseeded `new Random()` for every copy, and moves, pushes and
    exploring draw from it, so a search could play differently on the same seed. `GameState.setCopyRandomSource`
    (package-private) seeds every copy, and copies of copies, from one source. PythonEnv sets it only on the
    search opponent's view, so the live game and every other copy are unchanged. Same seed → identical games
    (tested).
  - `opponentConfigJson()` describes the opponent (agent, heuristic, budget, visibility, seeding) for configs.
- `SimpleAgent.actAmong(gs, candidates)`: `act()` restricted to a candidate list (`act` now calls it with every
  available action; same scoring and RNG use, tested equal).
- `tools/evaluate_combat.py`: `--opponent {simple,mcts,rhea}` (default simple), `--opponent-budget`,
  `--opponent-full-information`. The opponent goes into the evaluation id (`..._combat_eval_validation_mcts_canonical`,
  `_rhea_b500_full_...` for non-default settings; a custom `--evaluation-id` must contain it), into config and summary
  (`opponent_type`, `opponent_config`), and into every episode (`opponent`, and for search opponents the forced-end
  and infeasible counts). Canonical against MCTS/RHEA = the usual rule (120 maps, 5 repeats, seed 42, three
  policies) plus the default budget and the fogged view. With `--opponent simple` ids, schedules and outcomes are
  as before.
- New optional, non-canonical policy `simple_agent`: SimpleAgent plays our seat, choosing among the learner's legal
  actions (no tech research or diplomacy, as for our models). It shows how strong an opponent is.
- `tools/compare_combat_evals.py` refuses to pair evaluations against different opponents (type, budget or
  visibility); evaluations written before this change count as SimpleAgent.
- `cluster/eval_combat_farmshare.sbatch`: `OPPONENT=simple|mcts|rhea`, optional `OPPONENT_BUDGET`.

### Cost (Mac, M-series, one process per run, 2026-11-18)
- About 15 µs per forward-model call: 2000 calls ≈ 30 ms per move. Seconds per game, league model (ppo_argmax /
  ppo_sampled / random_legal): SimpleAgent 0.21 / 0.19 / 0.24, MCTS 0.38 / 0.41 / 1.36, RHEA 0.56 / 0.49 / 2.23.
  The model wins by turn ~8, so its games are short. A canonical MCTS or RHEA evaluation (1800 games) takes about
  20-30 minutes on the Mac. Budget 20000 is about 10x slower per opponent move.

### Validation (all diagnostics, NOT canonical: first 10 eval_validation maps, seed 42)
- 5 repeats per map, default budget, fogged. Win rates of each policy (tribe 0) against the opponent:

  | Our seat                        | vs SimpleAgent | vs MCTS | vs RHEA |
  |---------------------------------|----------------|---------|---------|
  | league 4M, ppo_argmax           | 50/50          | 50/50   | 50/50   |
  | league 4M, ppo_sampled          | 49/50          | 50/50   | 50/50   |
  | random_legal                    | 1/50           | 2/50    | 1/50    |
  | simple_agent (SimpleAgent)      | 19/50          | 20/50   | 27/50   |

  Losses of random_legal: 8/50 vs SimpleAgent, 2/50 vs MCTS, 0/50 vs RHEA.
- 2 repeats per map, ppo_argmax / simple_agent: MCTS budget 20000 20/20 / 9/20, RHEA budget 20000 20/20 / 15/20,
  MCTS full information 20/20 / 5/20, RHEA full information 20/20 / 9/20.
- So with the 20-turn CAPITALS setup, MCTS and RHEA are not stronger than SimpleAgent. SimpleAgent in our seat wins
  as often or more often against them, and random play loses less to them. A 10x budget or full information does
  not change that. Their DIFF heuristic scores the whole position (score, units, cities), not the capital race.
- `tools/tests/test_combat_search_opponents.py`: id labels, the canonical rule, compare refusing different
  opponents (legacy configs pair as SimpleAgent); live engine: MCTS and RHEA finish games with no forced or
  infeasible moves and reproduce the same game from the same seed; SimpleAgent unchanged; `actAmong` = `act`.
  `tools/run_core_ci_checks.py` passes, and so do the live-engine `test_combat_eval`, `_seat_swap`, `_h2h` and
  `_integration` tests.
## [Phase2-Kevinz_Bot_Opponent-106] - (2026-11-30)

### Scope (combat only, opt-in: `--engine kevinz` / `POLYVISION_POLYBOTS_ENGINE_MODULE=tools.kevinz_bot.engine`)
- New `tools/kevinz_bot/`. It plays kevinz917/superhuman-polytopia-bot's bots (Apache-2.0: champion, hero-1v1,
  plato) against ours, on their Rust engine (the game's rules 2.17.3 = version 123, Bardur only, 11/14/18).
  - `engine.py` presents one game as an `engine_fast.Batch`, so `arena_bot.translate`, `polybots_env.py` and the
    scripted bots run on it unchanged. Its views come from their own fog-of-war observation; attack previews come
    from playing each attack on a copy of the game.
  - `server.py` runs only in their virtualenv and plays whole turns with their code: the raw argmax policy, or
    their Studio's search (16 candidates, 64 replies, determinized).
  - `client.py` (`KevinzClient`, `KevinzSeat`) replays those turns on our authoritative game.
  - Their code and weights are read from a local clone at run time and never committed.
- `tools/evaluate_polybots.py`:
  - `--engine kevinz` and `--size`
  - `kevinz:BOT[+search]` opponents, and `--learner kevinz:BOT` (their bot as the evaluated side, e.g. vs rush on
    14×14)
  - `--max-turns` overrides the game's turn limit, while the encoder keeps the checkpoint's horizon
  - `--max-rounds` sets their engine's own round cap
  - on their engine, rows also record the true end state: cities, scores, capitals held, rounds
- `polybots_env.py`:
  - `POLYVISION_POLYBOTS_OPPONENT=kevinz:BOT` makes their frozen bot the fixed opponent (an exploiter run)
  - with the league, `POLYVISION_COMBAT_LEAGUE_SCRIPTED=kevinz:BOT` and `POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB`
    (default 0.25) put it in that share of games instead of a snapshot; logged as `combat_end_raw_win_vs_kevinz`
- Contract: checkpoints trained on their engine get `+kevinz_r123_v1` (instead of `+polybots_r124_v1`) in
  `phase1_environment_version`. `checkpoint_origin` accepts the Tribes checkpoint and either engine's, and reports
  which one. Observation and action layouts are unchanged.
- `ppo.py` only prints which engine it trains on. The Tribes default and Phase 1 are untouched.
- New `THIRD_PARTY_NOTICES.md` and `docs/kevinz-bot.md`: setup, audit, their observation, actions and rules, the
  choice of shared game, 123 vs 124 (same rule data), techniques they report, results.

### Validation
- `tools/tests/test_kevinz_bot.py`:
  - pure: view and catalog widths, spec parsing
  - engine: rush games translate every turn, no fog leak, the attack previews' kill flags match the engine
  - server, opt-in: the champion plays legal turns with no replans
- Existing `test_polybots_env` (plus kevinz marker tests), `test_evaluate_polybots`, `test_arena_bot`, and core CI
  (`tools/run_core_ci_checks.py`, JDK 11).
- 2,048-step PPO smoke run against the frozen champion (`--init-from` the 4M checkpoint) trained and saved. It
  needed `--old-logprob-recompute-tol 1e-4`; the default 1e-5 tripped on 6.6e-5 float noise.
- Diagnostic matches (not canonical) are in `outputs/evaluations/kevinz_diag_*` and docs/kevinz-bot.md.
- Checkpoints with another interface (Kevin's riders 8M: `+unit_status_v1`, extra actions, wrapper rules off) play on
  their engine through main's adapter v3 and `checkpoint_interface`. The shim emits burn forest as a Build of
  improvement 11 and the Destroy tile as the target, as polybots-engine does.
- `cluster/kevinz_exploiter.sh`: exploiter runs against the frozen champion, with 25% league snapshots by default
  (interface from the checkpoint's version; a fresh critic warmed up; old-logprob tolerance 1e-3). Main's marker
  placement (before `+wrapper_rules_off_`) now applies to either engine's marker. First run: no gain against the champion and −18 points against rush (docs/experiments.md).
- Results: riders 8M 0/100 vs the raw champion and 0/50 vs it with search; 4M league 1/100 and 0/50; the champion
  beats rush 100% on 11×11 and 14×14.

## [Phase2-Polybots_Cloud_Learner-104] - (2026-11-30)

### Scope (training speed and cloud tooling; no change to what a checkpoint sees or does; no version moves)
- `ppo.py` runs the rollout inference and the PPO update on `--cuda` or `--mps` end to end. The MPS crash was a
  float64 tensor in the privileged critic's return statistics (`update_return_stats`), now computed in float64 on
  the CPU (the same computation as before on the CPU). On a GPU device `torch.distributions` argument checks are
  off (they only raise, and cost a device sync per check); the CPU path keeps them.
- `--async-update` (off by default): the PPO update of rollout k runs in a learner thread (on its own CUDA stream)
  while the envs collect rollout k+1 with the parameters from before that update, a policy lag of exactly one
  update. Two sets of rollout buffers; the rollout acts with a copy of the policy refreshed after every update; the
  old-logprob check recomputes with the parameters that collected the rollout. PPO's ratio uses the stored
  behaviour log-probabilities, so the update stays valid; `losses/first_minibatch_abs_logratio` shows the lag.
  Periodic checkpoints are written once the in-flight update is done; SIGTERM and STOP wait for it. Recorded in
  the sidecar as `training_async_update: {version: async_update_v1, policy_lag_updates: 1}` (informational).
- `--trim-legal-padding` (off by default): the network sees the legal slots up to the largest legal count of the
  step (rollout) or minibatch (update), rounded up to `--trim-legal-padding-multiple` (32; MPS compiles kernels per
  shape), instead of all 512. The buffers hold exactly what full-width writes would. Same distribution;
  log-probabilities equal to float noise. Sampling draws from fewer slots, so seeded runs differ from untrimmed
  ones. Sidecar: `training_legal_padding: trimmed_to_batch_max_v1` (informational).
- `--update-precision fp32|bf16|fp16` (fp32 default): autocast for the update's forward pass (fp16 with a gradient
  scaler); rollout inference and the old-logprob check stay fp32, and the policy's distribution is float32
  (`logits.float()`, a no-op in fp32). Sidecar: `training_update_precision` when not fp32.
- `--shm-privileged-obs` (off by default): with `--privileged-critic`, env workers pass the 27 KB privileged
  observation (nine tenths of a polybots step's pickled info) through a shared-memory row each
  (`shared_rows.py`) instead of their pipe; the trainer reads the same float32 values.
- The per-iteration `SPS:` line adds the rollout's wall time and main-thread CPU, the update's time, the wait for
  the learner and the iteration's own SPS (`sps_now`); also logged as `perf/*`. `tools/speed_report.py` summarises
  a log and prices it.
- The rollout checks `selected_global_id` against the host copy of the actions (one device sync per step instead
  of one per env) and the learning rate is set in the update (same value, it depends on the iteration only).
- New `cluster/cloud/` (any Ubuntu VM: bootstrap, `train.sh` with the init checkpoint and an optional `RECIPE`
  file as parameters, tmux launcher with automatic resume after a Spot eviction, eviction watcher, 20-minute
  benchmark with $/M steps, budget cap, finish: evaluation, W&B upload, deallocation; code push and results fetch)
  and `cluster/azure/` (VM creation, budget alert, price lookup, Spot restarter; each takes `--subscription`;
  default size Standard_NC36ds_xl_RTXPRO6000BSE_v6 in West US 2), `docs/azure.md` and the per-account runbook
  `docs/final-runs.md`. Budget cap: `BUDGET_USD` + `PRICE_PER_HOUR` + `BENCH_SPS` give the step target that fits
  90% of the budget (`tools/budget_plan.py`), and `cluster/cloud/budget_guard.sh` stops training with a checkpoint
  once the counted training time has cost that much, then evaluates, uploads and deallocates. `tools/prune_checkpoints.py` keeps a long run's
  disk bounded. `tools/wandb_checkpoint.py` also uploads (and verifies) a checkpoint's privileged critic when there
  is one. `tools/bench_polybots_vector.py --trainer-wrappers [--shm]` measures the trainer's main-process CPU per
  env step.

### Validation
- Default path bit-identical: 8 updates (2 envs, 2,048 steps, privileged critic, the 4M checkpoint on polybots, CPU)
  with the previous `ppo.py` and this one give identical policy and critic weights.
- `tools/tests/test_learner_speed.py`: trimmed legal tensors equal the full ones without their all-padding columns
  (compact and padded infos); trimmed log-probabilities and entropies equal the full-width ones within 1e-5 and the
  sampled ids and values are identical (composed, spatial and MLP networks); a bf16-autocast PPO gradient has
  cosine similarity > 0.98 with the fp32 one; checkpoint pruning keeps the newest and the milestones.

## [Phase2-Polybots_Training_Speed-099] - (2026-11-30)

### Scope (no change to what a checkpoint sees or does; no version moves)
- polybots-engine env step 1.61 → 0.93 ms on the Mac (620 → 1,090 steps/s per env; 8 envs through the vector env
  1,805 → 2,666 steps/s). The engine is about 2% of a step; the time is Python translation and encoding.
  docs/polybots-engine.md "Speed" has the profile, the scaling, a Farmshare projection and what would need Rust.
- `tools/arena_bot.translate`: board-wide work in numpy (units and cities still visited in x-major order, so the
  dicts are built in the same order), move rows as Python ints, a per-turn `planes()` cache, and `with_moves=False`
  for the privileged view. New helpers `planes`, `city_grid_mask`, `tile_index_grid`.
- `polybots_env`: the combat state is built once per step for both unit-id numberings (`combat_states_from_views`;
  `combat_state_from_views` keeps its signature), `_side_records` uses numpy masks, the privileged input skips the
  legal actions, and `WrapperEncoder.encode` takes the legal slots from the legal ids (`legal_slot_tensors`)
  instead of scanning the 93,454-entry mask.
- `register_env.TribesGymWrapper._dict_to_array` (shared with Tribes and Phase 1): the vector is gathered as numpy
  chunks (`_ObservationChunks`, same float64-then-float32 rounding as the list conversion) and the territory and
  building planes are filled per city id / building kind. Same values bit for bit, same errors.
- New tools: `tools/profile_polybots.py` (per-bucket profile of one env), `tools/bench_polybots_vector.py` (env-only
  throughput through `AsyncVectorEnv`), `tools/polybots_golden.py` (golden traces of the env).
- End-to-end training on the Mac is unchanged at ~196 SPS (8 envs): the CPU PPO update is 60–70% of the time.

### Validation
- `tools/tests/test_polybots_speed.py`: golden traces recorded before the change (697 steps on the real engine,
  default and riders interfaces; digests of observation, reward, flags, every info entry, the translated dict,
  legal actions and combat state) match after it; `legal_slot_tensors` equals `_build_legal_slot_tensors`;
  `_ObservationChunks` equals the list conversion; opt-in speed benchmark (0.92 ms per step, bound 1.3 ms).
- `_dict_to_array` against its previous version on real Tribes games: 1,339 Phase 1 and 1,157 combat observations
  identical. `tools/run_core_ci_checks.py` passes; `test_polybots_env`, `test_arena_bot`, `test_evaluate_polybots`
  pass (84 tests, Java tests on).

## [Tools-Play_Fixes_Pushed_Units_And_Level_Up-101] - (2026-11-20)

### Fixes from human games
- **"Watch the replay" did nothing.** Its click handler had been lost in an earlier edit of `play_vs_agent.html`;
  it is restored.
- **A unit could not move after being pushed.**
  - In the Tribes engine, a unit pushed off a tile (a Giant spawning on a city, a ruin's unit) starts its owner's
    next turn as if it had already moved (`GameState`: PUSHED becomes MOVED).
  - In the game it moves normally.
  - New `GameState.pushedUnitsStartFresh` / `PythonEnv.setPushedUnitsStartFresh`, off by default: training keeps
    the polytopia_2_15 r2 environment the checkpoints were trained in. Switching it on for training would be a
    rules revision.
  - The play tool turns it on. Records store `pushed_units_start_fresh`, and older records replay without it.
  - The unit still cannot act again in the turn it is pushed.
- **"A unit could not move out of a capital" while the city offered a Giant.**
  - This is the engine's (and the game's) rule: while a city's level-up reward is waiting, nothing else can be
    done, not even ending the turn.
  - The page now says so in a notice and selects that city, so its reward choices are on screen.
- **Choose your tribe.** The "New game" panel has "Your tribe" and "Agent's tribe" (Bardur, Imperius, Xin-xi, Oumaji
  or any), next to the seat.
  - Tribe 0 moves first. A pool map with that pairing is used when there is one: Bardur first against Imperius,
    Xin-xi or Oumaji.
  - Otherwise a new 11x11 Drylands map is generated for those tribes in those seats, since a tribe shapes the
    terrain and resources. It uses `core.levelgen.GenerateLevelCli`, the pools' generator, and goes to
    `runs/generated_maps/`.
  - Records store the tribes and the map path, and `--verify-record` replays generated maps.
  - A tribe cannot play itself.
- **Saved games recorded against a checkpoint with unit status, optional rules or extra actions failed
  `--verify-record`.** The replay environment ignored those settings; it now restores them from the record.

## [Tools-Play_Current_Models-100] - (2026-11-20)

### Scope
- `tools/play_vs_agent.py` and its page, replay viewer, search variants and tests are brought onto the league code:
  unit status, optional rules, extra actions and map pools.
  - From `feat/play-vs-agent` (PR #29), file by file rather than a full merge.
  - The play branch's additions to `PythonEnv.java` (`tacticalAnalyze`, `attackPreviews`) and
    `CombatTactics.analyze` come with them.
- The game environment follows the checkpoint: `POLYVISION_UNIT_STATUS`, `POLYVISION_COMBAT_RULES_OFF` and
  `POLYVISION_COMBAT_EXTRA_ACTIONS` come from its environment version.
- New options:
  - `--map-pool`, the map pool version (default `POLYVISION_COMBAT_POOL`, else `phase2_pool_1v1`);
  - `--only-models`, which offers only the `--models` globs instead of every checkpoint in `runs/`.
- Records store `map_pool` and replay with it.
- Checks:
  - The four curated checkpoints (`runs/play_models/`) load and play legal moves.
  - A full game per checkpoint in each human seat.
  - The play-tool, search-variant, optional-rules and self-play tests (29) pass.
## [Phase2-Polybots_Engine_Training-098] - (2026-11-23)

### Scope (combat only, opt-in: `POLYVISION_ENGINE=polybots` with `POLYVISION_COMBAT_MODE=1`; Tribes stays the default)
- New `pol_env/Tribes/py/polybots_env.py`: gym env `PolybotsCombat-v0` that plays combat on polybots-engine
  (`engine_fast`, the real rules, version 124) instead of the Tribes engine. Each worker holds a one-game
  `engine_fast.Batch`. The learner's view and legal moves are translated by the arena adapter
  (`tools/arena_bot.translate`) and encoded by the Tribes wrapper's own code (started once per worker for its
  catalog; the JVM plays no game), so the observation layout, action catalog and legal-action features are those of
  Tribes-trained combat checkpoints and `--init-from` works unchanged. Default game: 11x11 Drylands, mode Might
  (capitals), learner Bardur against Imperius / Xin-xi / Oumaji, 20 turns per side. The other seat is a scripted bot
  (`rush` by default, `heuristic` = the adapter's fallback, `random`) or, with `POLYVISION_COMBAT_LEAGUE=1`, a
  snapshot (Tribes checkpoints included).
- Reward: the Tribes combat reward (outcome, potential, opt-in events) through the wrapper's own `_combat_phi_terms`
  and `_combat_event_rewards`, on a `combatStateJson`-format state rebuilt from the learner's view plus the
  opponent's own view (`other_view`). Kills come from the attack previews of played moves; unit identity is followed
  through played moves so `damage_trade` and `capital_region_kill` do not mistake a move for a death. `embassy` is
  never paid (embassy moves are not offered). docs/polybots-engine.md has the table.
- Contract: polybots checkpoints get `phase1_environment_version` with `+polybots_r124_v1` inserted before `+rules_`
  (e.g. `combat_v5_scaled_scalars_horizon_20+polybots_r124_v1+rules_polytopia_2_15_r2`). The Tribes tools refuse
  them; the polybots env and evaluator explicitly accept the Tribes checkpoint whose version is the same string
  without the marker (`checkpoint_origin`). Observation and action layouts are unchanged, so no layout version moves.
- polybots-engine 0.2.0 (`73c9bc3`) carries the rules of version 124, so no copy of the game is needed;
  `ENGINE_FAST_RULES` is optional. With a rule file present (`ENGINE_FAST_RULES`, or `POLYVISION_POLYBOTS_RULES_JSON`
  for the engine clone's `rules/rules-124.json`), the adapter's unit / tech / resource / tribe ids are rebuilt from
  its names (`POLYVISION_POLYBOTS_IDS=rules`, default; the game's format and the engine's are both read) and unit
  cost, health, movement and range come from it. Without one the adapter's tables are used: on top of the arena
  adapter's `v28.json` ids (096) they agree with rules-124.json in every table (`tools/check_polybots_ids.py`).
- Arena adapter (`tools/arena_bot.py`, `ADAPTER_VERSION` `arena_adapter_v3`): city rewards. The engine puts a
  CityReward's city in the move's target (source -1, `src/menu.rs`); the adapter read the source, so on the real
  engine a city reward was never offered (a turn with a pending reward had no legal action). It now reads the
  target and maps the option id exactly (3 workshop, 4 explorer, 1 city wall, 7 resources, 8 population growth,
  5 border growth, 2 park, 6 super unit); the previous pair guess had the level-4 pair reversed. `hasWalls` now
  shows rivals' walls (engine_fast 0.2.0's `city_wall` plane has them, and Tribes' city JSON does too); neither the
  observation vector nor the reward reads it. This changes what the arena bot does (it can take city rewards), so
  restart it under a new version label.
- `ppo.py`: `_configure_polybots_engine` switches `--env-id` to `PolybotsCombat-v0` when `POLYVISION_ENGINE=polybots`
  (combat mode required; `dense_debug`, `--teacher` and `--capture-video` refused; the Tribes action-interface
  validator is skipped). Nothing changes when the variable is unset.
- Checkpoint interfaces (on top of the arena adapter's 097): `ppo.py --init-from X` and `tools/evaluate_polybots.py`
  set unit status, the wrapper rules off and the extra action families from X's environment version
  (`polybots_env.use_checkpoint_interface`; a conflicting explicit setting is refused), so Kevin's riders 8M
  checkpoint (7,300 observations, 51 features, 108,881 actions, every wrapper rule off) trains and evaluates here.
  `cluster/train_polybots_combat.sbatch` gives a fresh privileged critic 20k warm-up steps when the checkpoint has
  no saved one. No version changes: the env reports the wrapper's version for that interface plus the marker.
- `combat_selfplay.CombatLeague` takes an optional snapshot `loader` (default `SnapshotOpponent`, unchanged) and
  shortens `PolybotsCombat-v0__...` run names in league labels as it does `Tribes-v0__...`.
- New tools: `tools/evaluate_polybots.py` (fixed engine seeds 1..N below the training seeds, both seats, against
  rush / heuristic / random / a fixed snapshot; paired difference with `--baseline`; diagnostics, never canonical),
  `tools/check_polybots_ids.py` (adapter ids vs the rule data, starting unit and tech of our four tribes),
  `tools/polybots_first_run.sh` (the first run in one command), `cluster/train_polybots_combat.sbatch`.
- The rule values belong to Midjiwan: `rules.json`, `rules-*.json` and `GameLogicData*` are git-ignored and any copy
  stays outside the repository; the engine is cloned outside it. Phase 1 is untouched.

### Validation
- `tools/tests/test_polybots_env.py` and `tools/tests/test_evaluate_polybots.py` (44 tests, scripted fake engine
  and encoder, no rule data or JVM): turn packing, scripted bots, two-view state and merged privileged view, reward
  terms, unit identity, wins / losses / turn-limit truncation in both seats, deferred village captures, league
  snapshot seat, refused games, versions and checkpoint acceptance, rule-data id derivation, the ppo hook, evaluator
  schedule / games / summary / pairing. With `POLYVISION_RUN_JAVA_TESTS=1` the real Tribes wrapper encodes the fake
  engine's turns (observation and privileged observation have the checkpoint's shape; the capital capture is
  offered). With engine_fast 0.2.0 installed (it carries rules version 124): real engine games and a short real
  training rollout pass. `tools/check_polybots_ids.py` on `rules-124.json`: the adapter's ids match.
- Real engine, Mac (diagnostics, not canonical): the 4M checkpoint against the scripted bots (100 seeds × 2 seats)
  wins rush 0.895, heuristic 1.0, random 1.0 (`outputs/evaluations/polybots_diag_league4m_scripted_20261123`; the
  rerun under adapter v3, `..._v3_20261123`, is identical game for game). A 400k-step Mac fine-tune from it
  (`polybots_ft_league4m_400k_mac`, 8 envs, about 104 steps/s) wins rush 0.92: paired +2.5 ± 2.6 points
  (16 games only it won, 11 only the 4M won), heuristic and random unchanged at 1.0.
- Riders 8M (Kevin, `riders_final_4m`) with its own interface: rush 0.90, heuristic 1.0, random 0.995
  (`polybots_diag_riders8m_scripted_20261123`). The same 400k fine-tune from it, with a fresh privileged critic
  (none saved; 20k warm-up), is worse: rush 0.79, paired −11.0 ± 3.2 points (timeouts 0.10 → 0.205)
  (`polybots_diag_ft_riders8m_400k_mac_scripted_20261123`).
- Marker position: the first riders fine-tune could not be loaded back (`SnapshotOpponent` re-inserts the rules-off
  part just before `+rules_`, after the marker). The marker now goes before `+wrapper_rules_off_` when there is one
  (versions without rules off, such as the 4M line, are unchanged); that fine-tune's sidecars were rewritten to the
  new position (same interface). Test: `test_marker_survives_a_snapshot_reload`.
- `ppo.py` smoke on the fake engine (`POLYVISION_POLYBOTS_ENGINE_MODULE=tools.tests.polybots_fakes`, 256 steps, 2
  envs, `--privileged-critic --init-from combat_pcritic_t1_league_swap_4m`): policy copied (33 tensors), privileged
  critic loaded, the saved sidecar carries the polybots version. `tools/evaluate_polybots.py` ran on the fake engine
  with the 4M checkpoint as learner and as snapshot opponent.

## [Eval-Arena_Adapter_Checkpoint_Interfaces-097] - (2026-11-23)

### Problem
- The arena adapter could only play checkpoints with the default interface (the 4M league). Kevin's riders 8M
  checkpoint has unit status (PR #32: 7,300 observations, 51 features), every wrapper rule off and the extra
  action families of PR #34 (108,881 actions), so the wrapper the bot built rejected it.

### Scope (tools/arena_bot.py; merges `feat/combat-optional-rules`; no environment change of our own)
- Merges Kevin's `feat/combat-optional-rules` (PRs #30-#32, #34: unit status, optional wrapper rules and
  extra actions, map pool versions, resumable training), resolving its conflicts with main: the CHANGELOG and
  docs keep both sides, `COMBAT_EVENT_TERMS` has `riding_tech`, `roads_tech` and `star_hoard`, and
  `tools/evaluate_combat.py` keeps main's `clear_training_only_environment` with Kevin's rules and unit-status
  settings.
- The bot builds the wrapper with the checkpoint's unit status, wrapper rules and extra actions, read from its
  `.action_interface.json`, as `tools/evaluate_combat.py` does, and validates the interface before playing.
- Unit status: max HP from the arena's `max_health` output (rule data health, +5 if veteran, when absent).
- Attack outcome: damage, retaliation, kill and attacker-dies from the arena's attack preview. When the preview
  hides a number (a kill), a port of polybots-engine's `battle` formula fills it in, as our engine reports it
  (uncapped).
- New move mappings: Build road (3) and burn forest (11) to BUILD_ROAD and BURN_FOREST; Destroy, Disband and
  HealOthers to their own actions; a mind bender's Attack to CONVERT; BreakPeace to BREAK_PEACE. A checkpoint
  without a family never sees it (the wrapper's mask drops it). DECLARE_WAR and SEND_STARS have no move in the real
  game.
- City rewards (found on polybots-engine 0.2.0 by the polybots training session, `feat/polybots-engine-training`):
  the engine puts the city tile in the move's target with source -1 (`src/menu.rs`), so earlier adapters never
  offered a city reward. The option ids are now an exact table from `menu.rs` (1 city wall, 2 park, 3 workshop,
  4 explorer, 5 border growth, 6 super unit, 7 resources, 8 population growth), replacing the pair guess, which
  had the level-4 pair reversed. `hasWalls` is read for every city, not only ours (the arena hides rivals' walls
  as -1; engine_fast 0.2.0 shows them).
- `ADAPTER_VERSION` is `arena_adapter_v3`.

### Validation
- `tools/tests/test_arena_bot.py` (34 tests, all passing with `POLYVISION_RUN_JAVA_TESTS=1`): the bot's encoding
  path equals the env's on its own states with the riders 8M interface (150 steps, built from
  `tools/tests/data/riders8m_action_interface.json`; no weights) as well as the default one. Every extra move
  carries the keys PythonEnv.java writes and gets a global id in the riders catalog. Real recorded previews pin the
  attack outcome (shown, kill, attacker dies, no retaliation). The tables and `UNIT_STATS` are checked against
  `v28.json`.
- The battle port reproduces every number the recorded previews show (1,575 / 1,575 damages, 968 / 968
  retaliations) and puts every kill at or above the target's health.
- All 119,731 recorded arena turns through the riders 8M checkpoint: no error. 114,864 turns had a legal action,
  and 28,226 of 28,244 attacks carried an outcome (18 had no preview). Offered: BUILD_ROAD 155,869, CONVERT 1,119,
  HEAL_OTHERS 766, LEVEL_UP 330 (never offered before), CAPTURE 5,654 with the wrapper rules off. 29 minutes on a
  Mac CPU, about 15 ms per turn including encoding.
- 4M league checkpoint, adapter v2 against v3 on 2,873 recorded turns: the same move in 2,871. The two others are
  mind-bender attacks, now CONVERT, which the 4M's catalog lacks (our engine never offers a mind bender ATTACK).
- After the merge: 156 tests pass (arena, unit status, optional rules, selfplay, shaping terms, resume, combat
  eval environment, h2h, Phase 1 contract and parity tests), on an engine rebuilt with JDK 11.

## [Eval-Arena_Adapter_Game_Ids-096] - (2026-11-22)

### Problem
- The first arena adapter (095, `arena_adapter_v1`) used assumed game ids. The techs were off by one from id 7
  upwards (hunting is 15, not 14; climbing 20, not 19; shields 7; diplomacy 38), and the resources were wrong
  (1 game, 2 crop, 3 fish, 4 whale, 5 metal, 6 fruit). The policy saw the wrong techs (Bardur's hunting read as
  forestry), researched the wrong ones, and was never offered a fruit harvest. Games played as `league4m-a1` do
  not measure the checkpoint.

### Scope (tools/arena_bot.py only; no environment, observation or training change)
- Every id table now comes from the game's rule data for rules version 28 (GameLogicData28, the asset
  polybots-engine reads), as bundled with Kenzim/polytopia-sim (`data/rules/v28.json`). Unit and terrain ids were
  already right.
- Checked three ways: every constant in polybots-engine's source agrees; the 215 arena games the bot recorded
  (all 16 tribes) start with exactly each tribe's starting techs and unit from the rule data, Train prices match,
  and every harvest Build sits on its resource; the parsed human games (Kenzim/polytopia-matches, v120-124) agree.
- With the improvement ids known: harvests are mapped by improvement (hunting 9, harvest fruit 15, fishing 7)
  instead of by price, buildings we have (farm, mine, lumber hut, sawmill, windmill, forge, port, temples; the
  market as our Customs House) fill the building channels and are offered as BUILD. Monuments stay unmapped.
- The heuristic declines a peace request and confirms EndMatch explicitly (it already did, by move order).
- `ADAPTER_VERSION` is `arena_adapter_v2`: restart the bot under a new version label.

### Validation
- `tools/tests/test_arena_bot.py`: the tables are pinned, and checked against `v28.json` when a polytopia-sim
  clone is present; builds, harvests, building channels and the peace/EndMatch answers are tested. 21 tests pass,
  with `POLYVISION_RUN_JAVA_TESTS=1` too (BUILD and RESOURCE_GATHERING reach the policy through the env's filter).
- All 23,771 recorded arena turns translate without an error. What is still unknown is the special tribes' own
  units, techs and improvements, and the techs and units we lack.

## [Eval-Arena_Adapter-095] - (2026-11-22)

### Scope
- New `tools/arena_bot.py`: plays a combat checkpoint on PolyBot Arena (polybots-arena), the rated bot
  leaderboard that runs every game on the real rules (polybots-engine, rules version 124). It rebuilds our
  combat observation dict and Java-format legal actions from the arena's `turn`, encodes them with the wrapper's
  own methods (`_build_action_mask_and_mapping`, `_build_legal_slot_tensors`, `_build_legal_action_features_padded`,
  `_dict_to_array`, as `combat_selfplay.OpponentView` does), and plays the highest-logit legal slot. Arena moves
  we cannot express (most Builds, naval and tribe-special units and techs, diplomacy, Resign) are never offered;
  a turn that cannot be encoded falls back to a heuristic (capture, killing attack, end turn). Village captures
  held back by the env's filter (fewer than 2 cities) are played before the policy's END_TURN, as in the env.
- Accepts only 11x11 (`sizes=[11]`) and by default only dryland (`maps=[1]`); refuses fog-memory and non-11x11
  checkpoints. The token is read from `POLYBOTS_ARENA_TOKEN` only. `--record DIR` saves every turn as `.npz`.
- The game's unit, tech, resource and city-reward ids are not published; the adapter's tables mark which are
  confirmed by polybots-engine's source and which are assumed. `docs/arena.md` covers running it, the id tables,
  how to check them, and the gap list between our engine and the real game.
- Tooling only: no environment, reward, observation, action or training change; Phase 1 is untouched.

### Validation
- `tools/tests/test_arena_bot.py` (hand-built 11x11 turns, no network): board orientation and fog, cities,
  villages inside borders, territory, units, techs, every move mapping, the heuristic, turn counting, the
  deferred village capture, record/load and the CLI. With `POLYVISION_RUN_JAVA_TESTS=1`: a translated turn
  encodes to the checkpoint layout through the real wrapper, and on 25 of the env's own states the bot's
  encoding path equals the env's observation, legal ids, mask and features exactly.
- Manual: `combat_pcritic_t1_league_swap_4m` loads and plays a hand-built turn, 1.4 s start-up and about 5 ms
  per move on a Mac CPU. Not yet run against the live arena.

## [Phase2-Combat_Roads_Reward-091] - (2026-11-19)

### Problem
- With road building offered (`POLYVISION_COMBAT_EXTRA_ACTIONS`, CHANGELOG 090), the no-rules league run built
  almost no roads by 2.3M steps: 0.00–0.02 per game. It never researched Roads: 0% of games, against 0–8% in the
  rules-on run.
- The road potential (`ROAD`, 0.05 per road tile in territory) only pays once a road exists, so it gives no reason
  to research the tech first.

### Change
- New opt-in event term `roads_tech` (`POLYVISION_COMBAT_REWARD_ROADS_TECH`, default 0): a one-time bonus when the
  learner researches ROADS.
- The road potential is unchanged. A run raises `POLYVISION_COMBAT_REWARD_ROAD` to make roads worth building. It
  is a potential, so a road that is lost takes its reward back and road churn cannot be farmed.
- Defaults are unchanged, and observations and actions are unchanged, so no contract bump.
- Test: `tools/tests/test_combat_shaping_terms.py` (`test_roads_tech_bonus`).
- Also opt-in:
  - `riding_tech` (`POLYVISION_COMBAT_REWARD_RIDING_TECH`): a one-time bonus for researching RIDING, which unlocks
    Riders and leads to ROADS.
  - `POLYVISION_COMBAT_UNUSED_TECH_EXEMPT` (comma-separated techs, default none): techs exempt from the
    `unused_tech` penalty on the turn they are researched. A road or a Rider often has to wait for stars.
- Why: at 3.4M steps the no-rules run researched RIDING in 50% of games, at about turn 13; ROADS in 0%; built 0
  roads; and fielded 8.8 Warriors against 0.6 Riders. With ROADS costing about 6 stars, `tech_cost` 0.05 and
  `unused_tech` 0.5 left the roads bonus about +0.2 net.
- Test: `test_riding_tech_bonus_and_unused_tech_exemption`.


## [Phase2-Combat_Optional_Wrapper_Rules_And_Actions-090] - (2026-11-18)

### Scope
- `POLYVISION_COMBAT_RULES_OFF` (combat only; comma-separated names, `all` or `none`) switches off the wrapper's
  hard-coded rules on the learner's choices.
- The rules are listed in `environment_contract.COMBAT_OPTIONAL_RULES`:
  - `village_capture_freeze`: with fewer than 2 cities, a unit on a capturable village is frozen and captures at
    END_TURN.
  - `village_forced_moves`: with fewer than 2 cities, only moves onto a visible village are legal when one exists.
    This removes attacks, spawns, research and END_TURN.
  - `village_progress_moves`: otherwise, with villages visible, only the closest unit's moves towards them are legal.
  - `unit2_backtrack`: a Phase 1 relic; on turns 1–2, unit 2 may not step back to its previous tile.
  - `city_wall_mask`: the CITY_WALL level-up choice is never offered.
  - `fishing_mask`: Fishing is masked on Drylands.
- The default is unchanged: every rule is on, and Phase 1 is untouched (setting it outside combat is an error).
- Switching any rule off changes what a checkpoint may do. The environment version gains
  `+wrapper_rules_off_<names>`, placed before the game-rules suffix.
  - Observations and the action catalog are unchanged, so `--init-from` warm-starts as before.
- League snapshots trained with other rules play under the run's rules: `SnapshotOpponent` matches the rules-off
  part of the version.
- Evaluators:
  - `tools/evaluate_combat.py` follows the checkpoint by default.
  - `--rules-off` overrides it, and the evaluation is then labelled a diagnostic (`rules-override-diagnostic`,
    `canonical: false`). Its config records `wrapper_rules_off` and `wrapper_rules_override`.
  - `tools/evaluate_combat_h2h.py` follows checkpoint A.
  - `cluster/eval_combat_farmshare.sbatch` accepts `EXTRA_EVAL_ARGS`.
- `POLYVISION_COMBAT_EXTRA_ACTIONS` (combat only; comma-separated families or `all`) offers engine actions the
  wrapper never offered:
  - `BUILD_ROAD`: roads are rewarded but were never available.
  - `MAKE_VETERAN`: the only promotion the engine has. Without it, units with 3 kills never became veterans.
  - `DISBAND`, `BURN_FOREST`, `DESTROY`, `HEAL_OTHERS`, `CONVERT`, `DECLARE_WAR` and `SEND_STARS`.
- How the extra families are added:
  - Each gets a block of global ids after every existing block, so the ids of older checkpoints are unchanged.
    The order is `COMBAT_EXTRA_ACTION_FAMILIES`.
  - Tile families have one id per tile, `CONVERT` one per source x target tile, `DECLARE_WAR` one per target
    tribe, and `SEND_STARS` one per target tribe and star amount 1–14.
  - The environment version gains `+extra_actions_<names>`, and `action_space_n` and the catalog fingerprint grow.
- Engine: `PythonEnv` now reports the tiles of these actions (burn forest, destroy, disband, heal others,
  convert), and the target tribe and amount of declare war and send stars.
- Warm start: the composed network matches action types by name, so `--init-from` copies every old type and the
  new families start fresh.
- League snapshots with fewer extra families still play: `combat_selfplay.fewer_extra_actions` translates ids
  into their catalog and never offers them a family they have not seen.
- Evaluators set the extra families from the checkpoint.
- Remaining rules, on purpose:
  - BOAT, SHIP, BATTLESHIP, SUPERUNIT and DAGGER are never trained, because none can be on Drylands or from a
    city.
  - `UPGRADE_BOAT` / `UPGRADE_SHIP` and `CLIMB_MOUNTAIN` are never offered by the engine in these games.
- `POLYVISION_COMBAT_LEAGUE_OWN_RULES_PROB` (default 0) sets the share of snapshot games in which the snapshot keeps
  the wrapper rules it trained with, instead of playing under the run's.
  - Example: in a rules-off run, an old opponent sometimes still plays the scripted village rules.
  - Only snapshots trained with other rules are affected, and the league's random stream is untouched at 0.
  - Those games are logged under `<opponent>@own_rules` (`league/...`, `league_stats.json`), and
    `combat_end_raw/opponent_own_rules` counts them.
- `tools/evaluate_combat_h2h.py`:
  - A and B must be trained for the same game: the same turn limit and game rules. They may differ in unit status,
    optional wrapper rules and extra action families; B plays under A's settings through
    `combat_selfplay.SnapshotOpponent`'s adapters.
  - Tribe 0 now also plays through `SnapshotOpponent.act`. Before, it used `PPOPolicy` on the raw observation, so a
    checkpoint on an older contract got the wrong inputs in seat 0.
  - Sampling in seat 0 now uses `SnapshotOpponent`'s per-game generator. Results match earlier head-to-heads in
    distribution, not game for game.
- Tests: `tools/tests/test_combat_optional_rules.py`.

## [Phase2-Combat_League_Opponent_Village_Capture-089] - (2026-11-18)

### Problem
- League snapshot opponents could not capture villages while they had one city.
- The wrapper's capture rule (`_filter_allowed_raw_indices`):
  - With fewer than 2 cities, a unit standing on a village is frozen and its CAPTURE is masked.
  - `step()` then captures it when the tribe ends its turn.
- `combat_selfplay.play_external_turn` drives the opponent tribe. Its `OpponentView` applied the mask but never
  made the deferred capture. Units sat on villages for good and the opponent's economy stalled.
- The same loop plays tribe 1 in `tools/evaluate_combat_h2h.py`.

### Evidence
- The 4M league checkpoint played against itself: one side through the wrapper (as the learner plays), the other
  through `play_external_turn`, sampling, 200 games per seat.
- Before the fix the wrapper side scored 0.90 moving first and 0.69 moving second, a sum of 1.59 where equal
  paths give 1.
- After the fix it scored 0.685 and 0.320 (sum 1.005).
- Inputs matched exactly: observations and legal-action features, checked move by move in both seats, apart
  from `is_immediate_backtrack`.

### Fix
- `play_deferred_village_captures`: when a snapshot opponent chooses END_TURN with queued village captures, it
  captures them first, as `step()` does for the learner.
- Unit tests are in `tools/tests/test_combat_selfplay.py`.

### Impact
- League runs before this trained against handicapped snapshots. Their league win rates (about 0.8 against their
  own recent snapshots) are inflated.
- Combat head-to-head results before this handicapped tribe 1:
  - The "first mover scores ~0.94" was mostly this bug.
  - With it fixed, the first mover scores about 0.68 with sampled play.
- Evaluations against SimpleAgent are unaffected, because Java plays SimpleAgent.
- Copies of this loop also need the fix: `tools/play_vs_agent.py` (agent as tribe 1) and
  `tools/evaluate_search_h2h.py` on feat/play-vs-agent.

## [Phase2-Combat_Map_Pool_Version-088] - (2026-11-18)

### Scope
- `POLYVISION_COMBAT_POOL` selects the combat map pool version: a folder under `pol_env/Tribes/levels`.
  The default is `phase2_pool_1v1`, so nothing changes unless it is set.
- New pool `phase2_pool_1v1_wiki`, made by the wiki-parity generator (086) with the same seeds and tribe pairings.
  It has train 50, validation 10, eval_validation 120 and eval_test 120 maps, plus `eval_manifest.json`.
- All 50 train maps differ from the old pool.
- `tools/audit_map_generation.py` on train and eval_validation: no rule violations.
  - Terrain: Bardur field 55.0 / forest 30.8 / mountain 14.3% (wiki 55.6 / 30.4 / 14.0).
  - Ruins: 4 per map, as the wiki's table gives for 11x11.
- Wiring:
  - The training jobs (`train_combat_cpu.sbatch`, `train_farmshare_combat.sbatch`) read the setting.
  - So do `tools/evaluate_combat.py` and `tools/evaluate_combat_h2h.py`, through `tools/combat_eval_core.py`.
  - Evaluations record the manifest path and SHA-256, so results from different pool versions are never mixed up.
- `cluster/league_unit_status_wiki.sbatch`:
  - Runs a league with unit status on the new pool, warm-started from league8m segment 1 at 1.2M steps.
  - Its league settings are Devin's league8m settings.
  - It resumes itself across the time limit (AUTO_RESUME).

## [Train-Stop_And_Resume-085] - (2026-11-18)

### Scope
- `ppo.py --resume <checkpoint or run dir>` continues a stopped run exactly (`py_rl/cleanrl/cleanrl/resume.py`).
  - Every checkpoint gets a `.resume.pt` bundle holding the optimizer state, the iteration and global step (so
    the learning-rate schedule, the teacher decay and the checkpoint numbering continue), the return
    normalisation, the RNG states, the privileged-critic guard state and the arguments.
  - Structural argument changes are refused; schedule changes are warned about.
  - A resumed run writes into the same run directory. Env episodes restart with an offset seed.
  - `--resume` and `--init-from` are exclusive.
- **Stopping:**
  - `runs/<run>/STOP` or SIGUSR1: save and stop at the end of the iteration.
  - SIGTERM (`scancel`): save immediately, then exit 143.
  - An early stop writes no "final" model, so a stopped run is never mistaken for a finished one.
- **Cluster:** `cluster/trainer_signals.sh` is used by `train_combat_cpu.sbatch`, `train_farmshare_combat.sbatch`
  and `train_farmshare.sbatch`.
  - SLURM sends SIGUSR1 ten minutes before the time limit, and the batch shell forwards it to the trainer.
  - `RESUME_FROM` passes `--resume`.
  - `AUTO_RESUME=1` resubmits the job after a time-limit stop, so a run chains across the 48 h limit.
- An early stop exits with status 3 (`resume.EXIT_STOPPED_EARLY`), so `afterok` chains (such as segmented league
  runs) never start the next segment from an unfinished run.
- SPS and ETA in a resumed run count only the steps since the resume.
- No contract change: checkpoints are unchanged, and the bundle is an extra file.

### Validation
- `tools/tests/test_resume.py`:
  - a bundle round trip (Adam moments, return normaliser, RNG streams, the LATEST pointer);
  - finding the newest bundle in a run directory;
  - structural changes refused and schedule changes warned;
  - the STOP file and SIGUSR1.
- `tools/tests/test_ppo_experiment_options.py`, `test_training_autoreset.py` and core CI pass.
- Live combat smoke test (2 envs, 640 steps, privileged critic, `--norm-returns`):
  1. A STOP file stops it after iteration 1 (step 128).
  2. `--resume` continues from step 128 in the same directory.
  3. SIGTERM in iteration 5 saves at once (marked "resumes after iteration 4").
  4. A second `--resume` finishes at step 640 and writes the final model.
- The job-script test: SIGUSR1 to the batch shell reaches the trainer, and AUTO_RESUME resubmits with
  `RESUME_FROM` set.

## [Maps-Wiki_Generation_Parity-086] - (2026-11-18)

### Scope
- Audited the combat map generator against the Polytopia wiki's Map Generation page (Tiny 11×11 Drylands) with the
  new `tools/audit_map_generation.py`. It runs on the 170 maps of the train and eval_validation pools.
- **Already matched:**
  - all land;
  - capitals in different quadrants (the generator's domains);
  - village spacing and distance from the edge;
  - no ruin next to a village or ruin;
  - every resource within 2 tiles of a city or village;
  - Bardur's terrain: field 54.8 / forest 30.6 / mountain 14.6% (wiki 55.6 / 30.4 / 14.0), and Imperius's and
    Xin-xi's terrain.
- **Fixed in the generator:**
  - `terrainProbs.json` tribe modifiers, set to the wiki:
    - Imperius fruit ×2 and animal ×0.5; these were on Luxidoor, which is now base;
    - Oumaji mountain ×0.5, forest ×0.2 (was 0.1) and animal ×0.2;
    - Xin-xi metal ×1.5;
    - Quetzali metal ×1 (was 0.1).
  - **Modifiers multiply resource rates directly, and the empty share absorbs the difference** (`LevelGenerator`).
    Before, a removed resource was redistributed: Bardur's ×0 crop gave its inner fields about 56–60% fruit
    instead of 37.5%.
  - **Ruins per map size** from the wiki table: Tiny 4 (was 3), Small 5, Normal 7, Large 9, Huge 11, Massive 23.
- **After the fix,** on the same 120 seeds:
  - 4 ruins per map;
  - Bardur inner fruit 40% (wiki 37.5%);
  - Imperius inner animal 28.5% (wiki 25%);
  - Xin-xi inner metal 98% (×1.5, capped);
  - Oumaji mountain 8.2% (wiki 7%).
  - Remaining small gaps near the border come from the audit's nearest-capital ownership approximation.
- `tools/generate_phase2_maps.py`:
  - `--pool-root` writes a pool version beside the current one;
  - the bundled JDK is found on Linux too.
- **The committed pools are unchanged.** `levels/phase2_pool_1v1/*` and its manifest are files; regenerating them
  would change every training and canonical evaluation map. Moving to wiki-parity pools is a separate, deliberate
  step (a new pool version and a new reference).
- Phase 1 maps are fixed files and are unaffected.

## [Phase2-Combat_Unit_Status-087] - (2026-11-18)

### Problem
- The policy could not see unit health. `_dict_to_array` encodes each unit as type and owner only (±1).
- It also had no HP, no veteran status, and nothing saying whether a unit has already moved or attacked. The 47
  legal-action features describe no attack outcome.
- So it could not tell whether an attack kills, or order attacks. In a human game it attacked a capital's defender
  with its weakest units first and gave the finishing blow p 0.003 (`docs/human-games.md`).

### Scope (opt-in, `POLYVISION_UNIT_STATUS=1`, combat only; Phase 1 and existing combat runs unchanged)
- **Observation:** 5 planes after the fog-memory planes (`environment_contract.UNIT_STATUS_CHANNELS`):
  - HP as a fraction of max;
  - HP / 40 (absolute);
  - veteran;
  - for our own units: can still move (status FRESH) and can still attack (FRESH or MOVED).
  - Visible units only. 6,695 → 7,300 dims on 11×11 under 2.15 rules.
- **Action features:** 4 extra legal-action features for ATTACK (`UNIT_STATUS_ACTION_FEATURES`), from the engine's
  deterministic damage formula, the one the tactical search uses:
  - damage / 10;
  - retaliation / 10;
  - kills;
  - attacker dies.
  - 47 → 51 features; feature version `+attack_outcome_v1`.
- **Engine:** `PythonEnv.setCombatDetail(true)` (off by default) adds `maxHP` to the unit JSON and the attack
  outcome to ATTACK actions. No extra Py4J calls per step.
- **Contract:** the environment version gains `+unit_status_v1`, so checkpoints with and without it are told apart.
  `ppo.py` raises `--legal-action-feature-dim` to 51 by itself when the flag is on.
- **Warm start from a current checkpoint:**
  - `--init-from` maps the grown observation (a new `unit_status` layout block) and the grown feature encoder,
    with new inputs at zero weight. The warm-started policy then chooses exactly as the source did.
  - The privileged-critic warm start grows its stem's input channels the same way.
- **League and evaluation:**
  - Older snapshots still play as league opponents in a unit-status run: `combat_selfplay.without_unit_status`
    drops the new planes and features for them.
  - `evaluate_combat.py` and `evaluate_combat_h2h.py` set the flag from the checkpoint's version.

### Validation
- `tools/tests/test_combat_unit_status.py`:
  - **Contract:** layout and version suffix; refused outside combat.
  - **Live engine:**
    - the planes match the engine's HP / max HP, and a unit's can-move plane clears after it moves;
    - on real attacks, the damage, retaliation, kill and attacker-dies features equal what the attack then does;
    - a model warm-started from an old checkpoint gives identical logits on the same game;
    - an old snapshot acts in the new env.
- Existing live combat suites pass with the flag off (84 tests: self-play, seat swap, h2h, init-from, privileged
  critic, fog memory, integration, eval), and so does core CI.
- Smoke training run with the flag on, warm-started from `combat_pcritic_t1_league_swap_4m` with the privileged
  critic: observation remapped 6,695 → 7,300, features 47 → 51, critic channels 54 → 59. It ran to the end and saved.

## [Phase2-Combat_League_Seat_Swap-094] - (2026-11-16)

### Problem
- In the 2M league run `combat_pcritic_s2_league_warm_2m` (job 1989784) the learner beat its frozen opponents
  95-98% of the time all run, so prioritised self-play had nothing to weight. Every training map has the learner
  as tribe 0 (Bardur, moving first), while a snapshot always played tribe 1: a different tribe and start, moving
  second, a seat it never trained in. Diagnostic (12 validation maps, 1 game each): pcritic seed 1 against its own
  snapshot won 9 of 12 from seat 0. The snapshots were weak, not broken.
- The league also logged nothing per opponent (each env worker keeps its PFSP counts in memory), so the weighting
  could not be checked, and the pool kept the newest `MAX_SNAPSHOTS` files by mtime, which drops the fixed
  opponents (the oldest files) once a long run has saved enough checkpoints.

### Scope (combat league only, `POLYVISION_COMBAT_LEAGUE=1`; Phase 1 and evaluation unchanged)
- Seat swap, `POLYVISION_COMBAT_LEAGUE_SWAP_PROB` (default 0; `cluster/combat_selfplay_v2.env` sets 0.5 through
  `LEAGUE_SWAP_PROB`): with that probability per game the learner plays tribe 1 on the same map and the opponent
  (SimpleAgent or a snapshot) plays tribe 0 and moves first.
  - Java: `PythonEnv.setControlledTribe(int)` / `getControlledTribe()` / `playOpponentTurn()`. With controlled
    tribe 0 (always outside swapped league games) `stepByIndex` plays the Java opponent exactly as before.
  - `TribesGymEnv` (`gym_env.py`) relabels every observation (fogged and full), legal action, score list, active
    tribe and `combatStateJson` so the learner is still tribe 0; the wrapper's encoder, action mask, reward,
    outcome, shaping terms and end-of-game diagnostics run unchanged. `java_tribe_id()` maps back for the few
    direct engine reads. Fog is the learner's own (Java's POV is the active tribe).
  - Turn order and limit: in seat 1 the opponent's first turn is played in the reset, and its turn after the
    learner's last END_TURN is skipped, so each side plays `MAX_TURNS` turns in either seat, and the game ends with
    the learner's view at the start of its next turn, as in seat 0. The `tick` the learner sees is the round
    number in both seats.
  - Snapshots play whichever seat is free (`play_external_turn` uses the engine's ids, `relabel=False`). Their
    turn count is now the number of turns they have finished, as the learner's own count is: one less than the
    wrapper's when moving second. Before, a tribe-1 snapshot saw the learner's count (one ahead of what it saw
    in training).
  - The seat is drawn from the league's RNG only when the probability is above 0, so existing league configs
    sample exactly as before.
- Logging, aggregated over all env workers in `ppo.py` (`combat_selfplay.LeagueStatsTracker`), every ~200 league
  games: `league/pick_share/<opp>`, `league/snapshot_pick_share/<opp>`, `league/win_rate/<opp>` and
  `league/pfsp_weight/<opp>` (what (1-p)^2 gives on the pooled results) over the last 1000 games,
  `league/games/<opp>` cumulative, `league/win_rate_seat{0,1}`, `league/seat{0,1}_share`. Opponent names: `simple`,
  `self/model_checkpoint_N`, or the source run's experiment name. Also `runs/<run>/league_stats.json`
  (cumulative table). End-of-game infos gain `combat_end_raw_learner_seat`, `combat_end_raw_win_seat{0,1}` and
  `combat_end_raw_win_vs_{simple,snapshot}_seat{0,1}` (logged as `combat_end_raw/...` like the other end_raw keys).
- `POLYVISION_COMBAT_LEAGUE_MAX_SELF` (default 0 = old behaviour; `LEAGUE_MAX_SELF` in the env file): if > 0,
  every `LEAGUE_GLOB` opponent stays in the pool and only the newest N own checkpoints are kept.
- `tools/evaluate_combat.py` now clears `POLYVISION_COMBAT_LEAGUE*` (as the head-to-head evaluator does), so an
  evaluation launched from a shell with league settings is still the learner as tribe 0 against SimpleAgent.
- `--init-from` with `--privileged-critic`: a critic saved before value normalisation (CHANGELOG 080; every run so
  far, including the teacher seeds) now loads into a normalised critic with statistics mean 0, std 1 marked as
  initialised, so V(s) is exactly as saved and PopArt rescales from there. The reverse folds the statistics into
  the output layer.
- No contract bump: what a checkpoint sees in seat 0 is unchanged, seat-1 inputs use the same encoding, and the
  evaluators never enable the league.

### Validation
- `tools/tests/test_combat_seat_swap.py`:
  - Pure tests: seat sampling, including the RNG left untouched at 0; `swap_combat_state`; in-place swap; the
    `MAX_SELF` pool and opponent labels; tracker aggregation.
  - Live engine (`POLYVISION_RUN_JAVA_TESTS=1`): reset in seat 1 gives the learner's units and tribe as tribe 0
    with a non-empty mask that contains END_TURN. Each side plays exactly 3 turns with `MAX_TURNS=3`. Taking the
    enemy capital from seat 1 is a win with the positive win reward; losing the capital is a loss with a negative
    reward. Seat 0 is unchanged.
- `tools/tests/test_privileged_critic.py`: a critic saved before value normalisation loads with V(s) unchanged,
  including across the first statistics update, and the fold back. `tools/run_core_ci_checks.py` passes, and so do
  the live-engine combat tests (`test_combat_selfplay`, `_seat_swap`, `_h2h`, `_integration`, `_eval`,
  `_fog_memory`, `_reward_shaping`, `_shaping_terms`, `test_privileged_critic`).
- Diagnostic, 12 validation maps, 1 game each: the 2M league model (argmax) from seat 1 won 3 of 12 against the
  pcritic seed 1 snapshot (10 of 12 from seat 0) and 6 of 12 against SimpleAgent (11 of 12 from seat 0).
- Smoke league on the Mac (diagnostic; 49k steps, 8 envs, swap 0.5, warm from the 2M league model, opponents:
  pcritic seed 1 plus the run's own snapshots every 8k steps; `--old-logprob-recompute-tol 1e-3` because the Mac
  fails the 1e-5 recompute check at the first update, as in CHANGELOG 080). It ran to the end. Over the last 100
  games: win rate against snapshots 0.66 (0.98 from seat 0, 0.25 from seat 1), against SimpleAgent 0.85 (0.95 /
  0.70), learner in seat 1 in 48% of games. `league/*` and `league_stats.json` were written.

## [Eval-Combat_Head_To_Head-093] - (2026-11-16)

### Scope
- New `tools/evaluate_combat_h2h.py` (+ `cluster/eval_combat_h2h_farmshare.sbatch`): checkpoint A against
  checkpoint B, for when SimpleAgent no longer separates models (the privileged-critic runs win 95%+ against it).
  Every `eval_validation` map is played `--repeats-per-map` times in both seat orders (A as tribe 0 with B as
  tribe 1, and the reverse) with the canonical evaluator's episode seeds. Reported from A's point of view: win /
  loss / timeout per seat and overall, the margin (A's win rate minus B's) and the seat gap, with bootstrap CIs
  over maps. Writes `outputs/evaluations/<id>/` (config, episodes, per-map rates, summary). A full run (120 maps,
  5 replicates, 2 seats, seed 42, `--mode sampled`) is labelled `h2h-canonical`; `eval_test` needs
  `--confirm-test`.
- The tribe-1 player is driven like a self-play league snapshot (CHANGELOG 074: external opponent hook,
  relabelled own-POV observation). `SnapshotOpponent` gains a `deterministic` attribute (default False, so the
  league is unchanged) for `--mode argmax`.
- Caveat: every eval map has Bardur as tribe 0, so in the swapped seat A plays the opponent's tribe and moves
  second, which no model was trained for. Both models face this equally; the per-seat rates show its size.
- Evaluation tooling only: no environment, reward, observation, action or training change.

### Validation
- `tools/tests/test_combat_h2h.py`: schedule (both seats, canonical episode seeds), outcome flipping, summary and
  margin, canonical label, test-pool refusal, and a live run of a tiny checkpoint against itself (league
  environment variables are ignored). `tools/run_core_ci_checks.py` passes.

## [Train-Privileged_Critic_Warm_Start-092] - (2026-11-15)

### Scope
- `ppo.py --privileged-critic --init-from X` now loads the privileged critic saved next to the source checkpoint
  (`X.privileged_critic.pt`, `load_privileged_critic_for_init` in `privileged_critic.py`) instead of always
  starting a fresh one. It prints `[PRIVILEGED_CRITIC] init: loaded saved critic from ...`; if the file is
  missing, the critic starts fresh as before and a line says so. Loading is strict: missing or unexpected keys
  (e.g. `--norm-obs` differing from the source run) and mismatched shapes raise an error.
- The sidecar records `"privileged_critic_init": "loaded" | "fresh"` on warm starts with the flag.
- Why: earlier warm starts needed `--critic-warmup-steps 150000` only because the critic was new; a warm start
  from a privileged-critic run can now use `--critic-warmup-steps 0`.
- No contract version change: the policy checkpoint keys and what the policy sees and does are unchanged.

### Validation
- `tools/tests/test_privileged_critic.py`: loader unit test (missing file stays fresh; saved critic loaded exactly,
  normaliser included; missing keys and mismatched shapes raise) and a tiny warm-start training run from a
  privileged-critic checkpoint (loaded) and from a plain one (fresh).

## [Phase2-Combat_Star_Hoard_Penalty-081] - (2026-11-15)

### Scope
- New opt-in combat event term `POLYVISION_COMBAT_REWARD_STAR_HOARD` (default 0 = off; combat only, Phase 1 never
  reads combat reward weights): at each END_TURN, minus this weight per star above
  `POLYVISION_COMBAT_REWARD_STAR_HOARD_THRESHOLD` (default 10) that we still hold. Stars come from the observation
  before END_TURN (our own stars are never fogged). Logged as the episode component `star_hoard`.
  `STAR_HOARD_THRESHOLD` is a parameter, not a weight: `SHAPING_SCALE` leaves it alone
  (`TribesGymWrapper.COMBAT_REWARD_PARAMETERS`).
- `cluster/combat_star_hoard_v2.env`: the v2 weights plus `STAR_HOARD=0.02`, threshold 10.
- Why: the privileged-critic reference (`combat_v2b_pcritic_2m`, seed 2) researches about one tech per game and
  ends turns 13-17 holding 35-45 stars. A local diagnostic (seed-2 checkpoint, argmax, 4 validation games) found
  no action-space cause: every RESEARCH_TECH except FISHING (masked on Drylands by design) is legal and affordable
  every turn from turn 3, and SPAWN is legal whenever a city has a free slot and an empty city tile. Training is
  blocked by the engine rules (a city holds level + 1 units, and nothing can be trained while a unit stands on the
  city tile; the bot often parks units there). The reward explains the rest: v2 charges research
  (`TECH_COST` 0.05 per star, `UNUSED_TECH` 0.5 per tech not used the same turn) and nothing charges unspent
  stars, since stars are not part of the potential.
- Form: a per-turn holding cost, not a potential on stars. A potential -k * excess telescopes: over a game it pays
  only the final excess (times `TERMINAL_POTENTIAL`), so holding 30 stars for ten turns would cost the same as
  holding them for one. The threshold leaves room to save for a Swordsman, Knight or a tier-1 tech.
- Size (0.02): with `--gamma-per-turn` (0.99 per turn) a charge on every later turn counts almost in full.
  Holding 30 stars costs 0.4 per turn; a heavy hoarding game (~250 star-turns above 10) costs ~5, against win 60,
  loss -15, timeout -10 and a typical potential lead of ~20, so it cannot outweigh the outcome. Researching an
  8-star tech costs 0.4 (`TECH_COST`), plus 0.5 if it is not used that turn, and saves 0.16 per later turn the
  stars would otherwise have sat above 10: a used tech pays back in ~3 turns, an unused one in ~6, so junk
  research is only preferred to doing nothing for most of the rest of the game. A 3-star Rider saves 0.06 per turn
  on top of its existing +0.55 potential. The `AVOID_*` penalties on junk techs still apply.
- No contract version change: reward only; what a checkpoint sees and does is unchanged.

### Validation
- `tools/tests/test_combat_shaping_terms.py`: off by default, threshold, END_TURN only, own stars only, validation
  of negative values, `SHAPING_SCALE` leaves the threshold alone, and the env file sources to the expected weights.
- Live local game (seed-2 checkpoint, map_2p_030048, replicate 0, `STAR_HOARD=0.02`; diagnostic): the term fires on
  every END_TURN with more than 10 stars, e.g. 12 stars -> -0.04, 22 -> -0.24, 29 -> -0.38; nothing at 8 or fewer;
  -1.96 over that game (a loss on turn 16).

## [Train-Privileged_Critic_Value_Norm-080] - (2026-11-16)

### Problem
- 3 of the 17 `--privileged-critic` runs on W&B had the critic collapse early and stay flat for the rest of the run:
  `combat_pcritic_outcome_2m_seed3` (from ~131k steps), `combat_pcritic_fogmem_2m_seed3` (~59k) and
  `combat_v2b_pcritic_hoard_2m_seed1` (~8k). `losses/value_std` went to ~1e-6 while `losses/return_std` stayed
  0.3-15, explained variance sat at exactly 0, and only `losses/value_mean` (the output bias) still moved, so
  advantages were returns minus one constant. The healthy seeds used the same configuration.
- Cause: the critic regressed raw combat returns (mean about -12, wins +60 to +100) with a unit-scale head
  (tanh, tanh, linear) trained by Adam (lr 5e-4, 32 steps per update). To reach those values the updates drive the
  head's tanh layers into saturation; a saturated tanh passes no gradient back, and once enough units are pinned
  the output is the same for every state and cannot recover. A local rerun of the hoard recipe (8 envs, seed 1)
  showed it directly: first tanh layer 16% -> 70% saturated after one update, the second layer's output spread
  0.24 -> 0.008 by 6k steps, value_std 0.07 against return_std 1.5. The encoders were still alive (feature std
  ~0.2), so it was the head, not dead ReLUs.

### Scope (only with `--privileged-critic`; nothing changes without it, Phase 1 untouched)
- Value normalisation (PopArt, van Hasselt et al. 2016), on by default (`--privileged-critic-value-norm`): the
  critic predicts standardised returns and V = mean + std * output. Mean and second moment are EMAs over rollouts
  (weight 0.1, the first rollout taken as is), std floored at 1.0; whenever they move, the output layer is rescaled
  so every V(s) is unchanged. The value loss is computed in standardised units (`--clip-vloss`, if on, clips in
  those units); `losses/value_loss` is still logged in return units, the standardised loss as
  `privileged_critic/value_loss_normalized`. Advantages still come from V in return units.
- Flat-critic guard: if the rollout's value predictions have std < 1e-3 while the returns' std > 1e-2 for
  `--privileged-critic-flat-patience` (5) updates in a row, `--privileged-critic-flat-action reinit` (default)
  gives the critic fresh weights and drops its Adam state (observation and return statistics kept), at most
  `--privileged-critic-max-reinits` (3) times; after that, or with `stop`, the run ends with an error and a W&B
  alert. Logged: `privileged_critic/flat_updates`, `privileged_critic/reinits`.
- Health metrics every update: `privileged_critic/{tanh1_sat_frac, tanh2_sat_frac, hidden_std, feature_std,
  spatial_dead_frac, scalar_dead_frac, value_std, grad_norm, return_mean, return_scale}`.
- The critic file gains `return_mean`, `return_sq_mean`, `return_stats_initialised`; the sidecar records
  `"privileged_critic": "privileged_critic_v2"`. The policy checkpoint is unchanged (same keys), so evaluation and
  `--init-from` are unaffected. `--no-privileged-critic-value-norm` gives back the v1 critic.

### Validation
- `tools/tests/test_privileged_critic.py`: standardised targets after the first rollout, outputs preserved when the
  statistics jump, value loss independent of the reward scale, v1 behaviour with value normalisation off, health
  diagnostics flag a saturated head, guard patience/reset/disabled cases, reinitialisation keeps the statistics and
  the optimiser's parameter tensors and clears their Adam state. `tools/run_core_ci_checks.py` passes.
- Offline (diagnostic; real privileged observations from 4k random-play steps, returns with alternating no-win and
  win stretches, the runs' optimiser settings): after one update the v1 critic had 89-94% of its first tanh layer
  saturated and value_std 0.004-0.007 (value normalisation: 1-61%, 0.85-0.91); after five updates v1 was fully flat
  (value_std 1e-4, tanh layers 98%/88% saturated, explained variance 0) while the normalised critic reached
  explained variance 0.89 with under 1% saturation (seed 1).
- Local rerun of the hoard recipe (diagnostic; 8 envs, seed 1, Mac), v1 vs v2 at the same steps:

  | step | v1 value_std / return_std | v1 tanh1 sat, hidden std | v2 value_std / return_std | v2 tanh1 sat, hidden std |
  |---|---|---|---|---|
  | 2048 | 0.50 / 3.08 | 70%, 0.088 | 0.95 / 3.24 | 15%, 0.240 |
  | 4096 | 0.49 / 1.77 | 43%, 0.067 | 1.45 / 2.51 | 9%, 0.231 |
  | 6144 | 0.07 / 1.53 | 42%, 0.008 | 1.82 / 2.45 | 11%, 0.185 |
  | 8192 | (v1 run crashed at ~7k on an unrelated old-logprob tolerance check) | | 2.03 / 2.23 | 11%, 0.185 |

## [Train-Combat_Privileged_Critic-079] - (2026-11-14)

### Scope
- `ppo.py --privileged-critic` (default off, combat only): advantages come from a separate critic that sees the
  true, unfogged game state; the policy still sees only the fogged observation. This is the asymmetric
  actor-critic AlphaStar used (its value function saw the opponent's observations). The critic is only used to
  compute advantages during training, so the policy never gets information it would not have when playing.
  - Env: `POLYVISION_PRIVILEGED_OBS=1` (set by the flag; combat-only, an error in Phase 1) adds
    `info["privileged_obs"]`, the same observation layout built from `PythonEnv.observationJsonFull()` with the
    same encoder. Fog in this engine is unexplored tiles, so it mainly reveals unexplored terrain and the enemy
    units, cities and territory inside it (and hidden Cloaks under the 2.15 rules); the fog-memory block, if on,
    is zero there since nothing is hidden.
  - Network (`py_rl/cleanrl/cleanrl/privileged_critic.py`): its own spatial ResNet (3 blocks, 64 channels) +
    scalar MLP + value MLP, with its own running observation normaliser under `--norm-obs`. The policy's own
    critic head gets no loss. With `--critic-warmup-steps`, only the privileged critic trains during the warm-up.
  - Rollout values are recomputed in one batch after each rollout, so both the plain and `--overlap-rollout`
    paths are covered.
- Checkpoints: the policy `.cleanrl_model` keeps exactly the same keys, so the evaluator, `--init-from` and every
  loader are unaffected. The critic goes to a training-only third file, `X.cleanrl_model.privileged_critic.pt`
  (not needed to evaluate), and the sidecar records `"privileged_critic": "privileged_critic_v1"`. No contract
  version changes: what the policy sees and does is unchanged.

### Validation
- `tools/tests/test_privileged_critic.py`: combat-only switch, critic shapes and normaliser, info batching; a live
  2.15 combat game (300 random steps): no fog in the privileged observation, identical terrain on every seen tile,
  184 enemy-unit sightings on tiles the policy cannot see, no version change; a tiny training run with and without
  the flag: identical policy checkpoint keys, critic file and sidecar field only with the flag.
- Speed (local, Mac, 4 envs, composed, 6k steps; diagnostic): 212 steps/s without, 140 with, 171 with
  `--overlap-rollout`. The unfogged observation costs about 0.6 ms per env step; the rest is the critic's ResNet.
- `tools/run_core_ci_checks.py` and all `tools/tests` pass. Default runs unchanged (flag off: no env var, no extra
  info, no extra parameters).

## [Fix-Combat_Evaluation_Training_Settings-078] - (2026-11-17)

### Scope
- `tools/evaluate_combat.py` now clears every training-only setting before it builds the environment, not just the
  reward weights: `POLYVISION_COMBAT_LEAGUE*` (the league is forced off with `POLYVISION_COMBAT_LEAGUE=0`),
  `POLYVISION_TEACHER`, `POLYVISION_PRIVILEGED_OBS` and `POLYVISION_FOG_MEMORY_SEE_MOVES` (evaluation uses its default,
  on). Before, an evaluation started from a shell that had sourced `cluster/combat_selfplay_v2.env` played some games
  against league snapshots instead of SimpleAgent. The evaluator prints what it ignored and refuses to play if the
  wrapper still has a league, a teacher or privileged observations.
- `register_env.__init__`: the combat trackers (`_combat_prev_potential`, turn trackers, episode components) are set
  for every combat run again; the league change (074) had moved them under the league `if`. `reset()` sets them
  as well, so default runs were unaffected.
- No change to observations, actions, rewards or checkpoints; no contract bump. Earlier canonical combat
  evaluations were run without league or teacher settings and stand.

### Validation
- `tools/tests/test_combat_eval_environment.py`: the settings are removed and the league forced off; the guard
  rejects a league, a teacher and privileged observations; with Java, a wrapper built from an environment that had
  `POLYVISION_COMBAT_LEAGUE=1` has no league before or after reset.

## [Train-Critic_Warmup_Warm_Start-077] - (2026-11-15)

### Scope
- `ppo.py --critic-warmup-steps N` (default 0, off): for the first N environment steps only the critic head is
  trained (value loss only; gradients of the policy, the shared trunk and the teacher loss are dropped, so Adam
  leaves them bit for bit). For warm starts with a fresh critic: the untrained value estimate otherwise drives the
  policy updates. Logged as `charts/critic_warmup`.
- Why: warm starts from combat_cap_all_v2b seed 1 with a fresh critic (outcome-only fine-tune, fog memory) fell from
  about 60% to 17-38% training win rate in the first 150k steps (value loss 160-230 at the start, `approx_kl` about
  twice `--target-kl`), while the run that kept its critic did not.
- Warm-start settings used for the follow-up runs: `--learning-rate 1e-4 --target-kl 0.015 --ent-coef 0.005`;
  fog memory keeps the remapped source critic (`--init-from-reset none`).

### Validation
- Local warm start with the warm-up covering the whole run: every non-critic tensor identical to the source
  checkpoint (33/33); with a shorter warm-up the policy trains afterwards. Default runs unchanged (option off).

## [Phase2-Combat_Fog_Memory-076] - (2026-11-14)

### Scope
- Combat fog memory (opt-in, `POLYVISION_FOG_MEMORY=1`, combat only; `core/game/FogMemory.java`): each tribe
  remembers the enemy units it has seen and infers where the ones it cannot see can be. Fog in this engine (as in
  Polytopia) is unexplored tiles, so this is about enemy units inside the clouds and hidden Cloaks. Only what the
  tribe could know is used:
  - an enemy unit that leaves view can be on the tiles it could reach from where it was last seen; the set grows
    by a turn of movement at the start of each of its tribe's turns, and tiles the tribe sees are ruled out.
    Reach is estimated from the tribe's knowledge: unknown tiles are passable, known water blocks land units, our
    units block their tile and stop movement next to them (zone of control), so blocking shrinks the set;
  - an enemy unit that attacks one of our units is revealed where it stands;
  - a move we watched start (the unit was visible or had just attacked) is followed to its destination even in
    the fog, so a Rider that hits and retreats into the clouds is remembered where it stopped, as Polytopia
    shows it (`POLYVISION_FOG_MEMORY_SEE_MOVES=0` turns this off, leaving the reachable region instead);
  - never-seen units are estimated from the unit capacity (level + 1) of the enemy cities we know, an unfound
    capital counting as level 1, spread over the fog by distance to those cities.
- Observation (only with the flag): 4 spatial channels after the existing ones (`fog_presence`, `fog_attack`,
  `fog_last_seen`, `fog_unseen`) and 3 scalars at the end (`FOG_MEMORY_CHANNELS` / `FOG_MEMORY_SCALARS` in
  `environment_contract.py`): 7,182 dimensions under 2.15 rules, 6,911 under 2020 rules. The environment version gains
  `+fog_memory_v1` (before any rules suffix), so checkpoints with and without it are never mixed;
  `--init-from` maps a checkpoint without it into a run with it (new inputs start at zero weight).
- Tactical search: remembered units it is nearly sure about (at most 3 possible tiles) are placed in the search
  copy, so the danger term and blocking account for them (`CombatTactics.addRememberedUnits`).
- `PythonEnv`: `setFogMemory`, `fogMemoryJson`, `tacticalDanger` (diagnostic); `observationJson` carries a
  `fogMemory` block only when on. `tools/evaluate_combat.py` turns it on for checkpoints that have it and records
  `fog_memory` in `config.json`. `cluster/combat_fog_memory_v2.env`.

### Validation
- `tests/java/players/FogMemoryTest.java` (via `tools/tests/test_combat_fog_memory.py`): a watched retreat into
  the fog is pinned to one tile; without following, a reachable region that excludes seen tiles and grows next
  turn; an attacker in the fog is revealed; a seen death is forgotten; surrounding a remembered unit leaves it one
  tile; an unfound capital gives an estimate of 2 spread only over fog; the search sees danger from a remembered
  Rider and none without memory. Passes on 49 of the first 50 training maps under both rule sets; on the 50th
  the test fixture finds no city-free area to set up the puzzles.
- Live 2.15 combat game with the flag: observation 7,182, no belief on any tile we can see, remembered units
  present. Random play on 8 validation maps (diagnostic): about half the enemy units are hidden from us in turns
  4-16, and up to a third of those were seen earlier.
- Fixed-seed trajectory hashes (Phase 1, combat 2020 and combat 2.15; seed 7, 3,000 steps) identical to
  6e693b8: default runs are unchanged. Not trained or run on Farmshare.

## [Phase2-Combat_Tactical_Search_Teacher-075] - (2026-11-14)

### Scope
- `players/heuristics/CombatTactics.java`: within-turn tactical beam search for combat (depth 3, beam 8, on a copy
  with the active tribe's fog) over attacks, city captures, infiltrations and moves near the enemy. Value: result
  (holding every capital counts as a win), health-weighted material, cities, sieges, minus next-turn danger: which
  of our units the visible enemies could kill (engine pathfinder, so blocking counts; engine damage formula) and
  enemy reach to our undefended capital. Returns -1 when no tactical sequence beats stopping now.
- `PythonEnv.tacticalChooseIndex` (one method). `search_teacher.py`: combat teacher mode `tactical_search`,
  `tactical_slot`. Merged `feat/lookahead-kickstart` for the `--teacher` machinery; `--teacher tactical_search` is
  allowed in combat only, labels only tactical decisions (-1 elsewhere), and `--teacher` with `--overlap-rollout`
  is refused.
- `tools/evaluate_combat.py --policy ppo_search`: search where it applies, else ppo_argmax (opt-in, not canonical).
- `cluster/combat_teacher_v2.env`; `docs/combat-next-steps.md` (how to run 073-075).

### Validation
- `tests/java/players/CombatTacticsTest.java` (via `tools/tests/test_combat_tactics.py`): the archer attacks before
  the warrior and the enemy dies without retaliation; a unit on the enemy capital captures it; three blockers remove
  the danger to a weakened besieger; nothing tactical gives -1. Passes on all 50 training maps.
- A barely trained checkpoint on 4 eval maps: ppo_search won 3 of 4 games, ppo_argmax 0 of 4 (diagnostic only),
  at about 2.1 s per game against 0.7 s. A short PPO run with the teacher labelled, decayed and switched off.
- Fixed-seed trajectory hashes (Phase 1 seed 7, combat seed 7, 3,000 steps) identical between e612943 (before
  073-075) and this commit: none of the three features changes a default run. Not run on Farmshare.

## [Phase2-Combat_Selfplay_League-074] - (2026-11-14)

### Scope
- Self-play opponents (opt-in, `POLYVISION_COMBAT_LEAGUE=1`; `pol_env/Tribes/py/combat_selfplay.py`): in some games
  a frozen policy snapshot plays tribe 1 instead of SimpleAgent. Java needs no change: the "external" opponent type
  leaves tribe 1's turn to Python. The opponent's own fogged observation and legal actions are relabelled so it is
  tribe 0 (`swap_tribes`) and encoded by a copy of the wrapper (`OpponentView`), so a snapshot plays with exactly
  the interface it was trained on. `gym_env.py` gains a hook (one call after `stepByIndex`) that plays that turn.
- `CombatLeague`: SimpleAgent with probability `POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB` (default 0.5), otherwise a
  snapshot by prioritised fictitious self-play, weight (1 - smoothed learner win rate)^2, over the newest 8 of: the
  learner's own periodic checkpoints (`POLYVISION_COMBAT_LEAGUE_SELF=1`, wired by `ppo.py`) and
  `POLYVISION_COMBAT_LEAGUE_GLOB`. Snapshots that do not fit the environment are rejected, not crashed on.
- End-of-game info: `combat_end_raw_opponent_snapshot`, `combat_end_raw_win_vs_simple` / `_vs_snapshot`,
  `combat_end_raw_league_pool_size` (logged by the existing `end_raw/` W&B tracking).
- `cluster/combat_selfplay_v2.env`: v2 weights + league, snapshots every 100k steps, warm start via `INIT_FROM`.
- Limitation: the opponent view does not track its units' previous tiles, so the "move back to the previous
  tile" action feature is always 0 for the opponent.

### Validation
- `tools/tests/test_combat_selfplay.py`: the swap relabels tribes, units, cities, the active tribe, Diplomacy
  arrays and action fields, and is its own inverse; the pool keeps the newest snapshots; PFSP weighting;
  unloadable snapshots are rejected once.
- Live: a real 2.15 composed snapshot played tribe 1 in 6 games (120 opponent turns from Python, 269 decisions over
  3 games: it moved, trained units and grew its score; its view was relabelled to tribe 0 on every decision).
- Default runs are unchanged: no league unless `POLYVISION_COMBAT_LEAGUE=1`. Not run on Farmshare yet.

## [Phase2-Combat_Outcome_Finetune-073] - (2026-11-14)

### Scope
- `POLYVISION_COMBAT_REWARD_SHAPING_SCALE` (default 1, so no run changes) scales every combat reward term except
  the outcome terms (`TribesGymWrapper.COMBAT_OUTCOME_TERMS`: win, loss, timeout, early win, terminal potential,
  turn penalty).
- Outcome-only fine-tuning: `cluster/combat_outcome_finetune.env` (v2 weights, shaping × `SHAPING_SCALE`,
  `--init-from` with a critic reset unless `RESET_CRITIC=0`, learning rate 2e-4), `cluster/combat_finetune_stage.sbatch`
  (resolves the checkpoint when the job starts, from `INIT_FROM` or the latest run named `INIT_FROM_EXP`) and
  `cluster/run_combat_finetune.sh CHECKPOINT NAME [SEED]` (one job: outcome only, shaping × 0 and no end-of-game share of the lead
  (terminal potential 0), for 2M steps with a fresh critic; an earlier two-stage fade through shaping × 0.5 was dropped so the policy is trained on winning only).

### Validation
- `test_combat_shaping_terms.py`: the scale halves or zeroes every shaping weight and leaves the outcome weights.
- Local end-to-end with tiny step counts: a source run, stage 1 (×0.5, critic reset) and stage 2 (×0, from stage 1's
  checkpoint) all trained and saved.
- Not run on Farmshare: it fine-tunes the v2b runs once they finish.

## [Eval-Canonical_Combat_Evaluation-072] - (2026-11-14)

### Scope
- New canonical combat evaluator `tools/evaluate_combat.py` (pure helpers in `tools/combat_eval_core.py`), paired
  comparison `tools/compare_combat_evals.py`, and Farmshare job `cluster/eval_combat_farmshare.sbatch`
  (docs/evaluation.md, "Canonical combat (Phase 2) evaluation").
- New map pools `levels/phase2_pool_1v1/eval_validation` and `eval_test` (120 maps each, seeds 30000+ and 40000+),
  pinned in `eval_manifest.json`. `tools/generate_phase2_maps.py` gains `--pool/--count/--start-seed`; with no
  arguments it regenerates train and validation exactly as before (verified byte-identical for map 10000).
- Canonical: `eval_validation`, 5 replicates, seed 42, `ppo_argmax` + `ppo_sampled` + `random_legal`. Episode seeds
  depend only on map and replicate, so evaluations pair map by map. `eval_test` needs `--confirm-test`.

### Validation
- `tools/tests/test_combat_eval.py` (10 tests): manifest matches the files and is reproducible, eval maps are
  disjoint from training, tribe order follows the engine, seeds pair across policies, canonical classification,
  per-map statistics, paired comparison and its refusal of unpaired evaluations.
- A small 2.15 composed checkpoint evaluated twice on 4 maps × 2 replicates gave identical episodes; the evaluator
  refuses `eval_test` without `--confirm-test`. About 0.4 s per game for a weak policy.
- No model evaluated canonically yet.

## [Phase2-Combat_Cap_All_v2_Rules_2_15_Composed-071] - (2026-11-14)

### Scope
- Composed network under the 2.15 rules: `action_types.py` rebuilds the catalog for the active
  `POLYVISION_RULES` (Cloak, Diplomacy) and adds the Diplomacy types (`INFILTRATE` with tiles; `OFFER_PEACE`,
  `ACCEPT_PEACE`, `BREAK_PEACE`, `BUILD_EMBASSY` per target tribe, no tile). The 2.15 combat type table has 94
  types for 93,454 ids.
- `--init-from` across a rules change and into the composed network: input layers that read the observation
  (ResNet stem, scalar layer, MLP first layers, normalisation statistics) are remapped block by block for the
  2.15 layout (6,424 → 6,695), with zero weight on the new inputs, so the warm network initially computes the
  same function; `spatial_resnet_local` → `spatial_resnet_composed` is allowed, and each composed action type
  starts as the mean of the source's per-id embeddings of that type; composed → composed transfers match types
  by name instead of position.
- New opt-in combat reward terms (default 0, so no existing run changes): `rider` (potential per Rider alive),
  `train_rider`, `train_infantry`, `rider_attack`, `embassy`, `turn_penalty` (docs/rewards.md).
- `cluster/combat_cap_all_v2.env`: Kevin's cap_all weights plus 2.15 rules, `spatial_resnet_composed`, 16 envs,
  seeded-random maps, optional `INIT_FROM`, and starting values for the new terms: +0.3 potential per Rider
  alive, +0.1 per Rider attack; embassy −5. Outcome over "who is ahead" and against timeouts (48.9% in cap_all,
  where the potential paid ~20 per game against 14.7 for the outcome): win 60 (was 30), timeout −10 (was 0),
  loss −15 (was −10, kept close to a timeout so the agent does not play safe), early-win bonus 60 (was 20), half of
  the final potential paid at game end (was all), −0.25 per turn.

### Validation
- `test_init_from.py`: a 2020 `spatial_resnet_local` combat agent warm-started into a 2.15 composed agent gives
  an identical state embedding on observations with zero Diplomacy inputs, and `TRAIN/RIDER` starts at the mean
  of its per-id rows. `test_combat_shaping_terms.py`: the new terms (off by default) and the v2 env file.
- End-to-end: a 2,048-step 2020 `spatial_resnet_local` combat checkpoint warm-started a 4,096-step 2.15 composed
  run sourced from `combat_cap_all_v2.env` (75 of 94 action types seeded, critic reset).
- The first v2 runs (Farmshare 1982593, 1982602-1982604) used one-off training rewards instead (Riders +1,
  Warriors and Swordsmen −0.5, +0.25 per Rider attack). Against cap_all's per-game reward breakdown (W&B
  `vis7ipn7`: outcome 14.7, all potential terms ~22, other events ~5 per game) these could swing ~24 per game
  between an all-Warrior and an all-Rider army, close to a win, and a Rider that died kept its reward, so they
  were replaced by the potential.
- No model trained or evaluated. Kevin's cap_all checkpoints were not uploaded to W&B; upload one before using
  `INIT_FROM`.

## [Train-Init_From_Checkpoint-070] - (2026-11-13)

### Scope
- New `ppo.py --init-from PATH`: warm-start a fresh run from an existing `.cleanrl_model` (its sidecar is
  required). Weights only; the optimizer, learning-rate schedule and step counter start fresh. Intended for
  starting combat (Phase 2) runs from a trained Phase 1 economy policy.
- Strict checks: same `network_arch`, `actor_mode`, `observation_dim`, `legal_action_feature_dim`,
  `legal_action_feature_version` and board size, and both or neither using `--norm-obs`.
- Action-indexed tensors (the per-id action embedding, a dense actor head, a composed action-type table) copy
  their first rows when the run's catalog extends the checkpoint's. The combat catalog is the Phase 1 catalog
  with ATTACK and RECOVER appended, so all 63,913 Phase 1 ids keep their meaning among combat's 78,675; this is
  verified by rebuilding both catalogs, and anything else is rejected.
- `--init-from-reset` (default `auto`): re-initialise the critic when the environment version differs
  (Phase 1 -> combat values are in different rewards). Accepts `none` or a comma list of key prefixes.
- `--init-from-fold-scalars` (default on): combat divides the six legacy scalars (flat indices 6292..6297) by
  (50, 1000, 6, 10, MAX_TURNS, 1) while Phase 1 keeps raw values. The scale is folded into the copied
  first-layer weights that read those inputs (or into the observation-normalisation statistics), so the
  copied network computes the same function of the game state.
- The report (copied, extended, reset, folded, kept fresh, unused) is printed and recorded under `init_from`
  in every saved checkpoint's sidecar, with the source path and SHA-256.
- No contract change: what a checkpoint sees and does is unchanged; only the starting weights differ.

### Validation
- `tools/tests/test_init_from.py` (12 tests): the combat catalog extends Phase 1 and not the reverse; the warm-started policy gives the same move probabilities as the checkpoint on Phase 1 actions for the same game state; scale
  constants match `register_env.py`; Phase 1 -> combat transfer for `spatial_resnet_local` (prefix rows,
  fresh combat rows, critic reset, exact copies elsewhere); folding preserves the scalar branch's output for
  the ResNet and the MLP; folding goes into the normaliser stats for `--norm-obs` checkpoints; mismatched
  architecture, catalog, normalisation and a missing sidecar are rejected.
- Combat smoke run warm-started from `farmshare_resnet_5m` (Phase 1, 5M steps): see the PR.

## [Phase2-Combat_Tech_Logging_After_Loss-069] - (2026-11-13)

### Scope
- Logging fix only (no reward, observation or action change): in a lost game the final observation carries no tech
  tree for our tribe, so `combat_end_raw_tech_*` logged every tech as 0. These metrics now use the last tech tree
  seen in the game (filled at reset, refreshed every step). Before the fix every `tech_*` rate was understated by
  exactly the loss rate (e.g. Hunting, which Bardur always starts with, read 1 − loss rate: 62% when the loss rate
  was 38%, 97% at 3%). `combat_tech_turn/*` was not affected.

### Validation
- The live capital-loss test now checks that Hunting is logged as researched; the 39 combat tests pass (live engine).

## [Phase2-Combat_Capital_Terms_and_Unit_Breakdown-068] - (2026-11-13)

### Scope
- Opt-in combat terms (default 0):
  - `capital_hold`: per unit of ours on an enemy capital at the start of our turn (the state after END_TURN, once
    the opponent has moved). A capture needs a unit there at turn start; in the first sweep 30–43% of timeouts
    ended with a unit next to the capital and enemy units were outnumbered 5:1, but the capital was not taken.
  - `capital_region_kill`: per enemy unit killed inside an enemy capital's territory.
  - `avoid_whaling`: penalty for researching Whaling (reachable only for tribes that start with Fishing).
- End-of-game unit counts by type, ours and theirs (`combat_end_raw_units_<TYPE>_{ours,theirs}`, 12 types).
- Trainer: `combat_outcome/{win,loss,timeout}_rate_last500`. The 100-game rolling rate swings about ±4 points
  from binomial sampling alone at a ~20% win rate (√(0.2·0.8/100)), which is what the "oscillation" in the first
  sweep amounted to (measured swing ±3.8–6.4 points around the trend).

### Validation
- Unit tests for the capital terms and unit-type counts; the live all-terms test covers the new terms.
  `tools/run_core_ci_checks.py` and all `tools/tests` (107) pass; trainer smoke run logs the new metrics; Phase 1
  hashes unchanged.

## [Phase2-Combat_Optional_Shaping_Terms-067] - (2026-11-13)

### Scope
- New `PythonEnv.combatStateJson()` returns the full true combat state in one call per step (per-tribe totals,
  every unit with type/position/HP/movement/range/cost, every city with level/population, and the territory and
  road grids). Combat only, never part of the observation. The potential's totals now come from it.
- Fourteen opt-in reward terms, all default 0 (reward unchanged unless set), set with
  `POLYVISION_COMBAT_REWARD_<NAME>`; computed in the new `pol_env/Tribes/py/combat_shaping.py`:

  | Term | Kind | What it pays |
  |---|---|---|
  | `capital_proximity` | Φ | per unit, proximity to the enemy capital's starting tile (1 on it, 0 across the board) |
  | `capital_proximity_late` | Φ | the same, scaled by turn / MAX_TURNS |
  | `zone_of_control` | Φ | per tile in or next to enemy territory that one of our units can reach (Chebyshev ≤ movement; terrain ignored) |
  | `regional_attack` | event | per attack where, in the target's city/village region (or a 5×5 window), we have more units or more unit value |
  | `role_positioning` | event | warriors near the nearest enemy unit and city, riders 3–4 tiles and catapults 3 tiles from the nearest enemy (−1 if closer) at end of turn; −2 for an archer attack from within the target's range; +1 for attacking riders/archers; +0.5 for moving onto a road |
  | `damage_trade` | event | per HP of (enemy HP lost − our HP lost) each step |
  | `hanging_population` | event | penalty per population gained this turn without a level-up |
  | `early_win` | outcome | extra win reward × max(0, 1 − turns / MAX_TURNS) |
  | `tech_order` | event | per star of tech cost saved by researching before a capture in the same turn, or wasted by researching after one (tech cost rises by tier per city) |
  | `pop_tech` | event | for population techs, population unlocked inside our borders minus the best other population tech on offer; non-population techs 0 |
  | `unused_tech` | event | penalty per tech researched this turn and not used before END_TURN (techs without a defined use, e.g. Climbing, are exempt) |
  | `tech_cost` | event | penalty per star spent on research |
  | `avoid_fishing` | event | penalty for researching Fishing (already masked on Drylands maps, i.e. the whole combat pool) |
  | `avoid_philosophy_meditation` | event | penalty for researching Philosophy or Meditation |

- Every game's last step reports `combat_end_raw_<total>_{ours,theirs}` and `combat_end_component_<name>` (that
  game's summed reward per component; they add up exactly to the game's reward). The trainer logs each as a
  100-game rolling mean (`combat_<group>/<name>_last100`) and an exponential moving average over games
  (`_ema`, alpha 2/101), plus `combat_reward_share/<name>`, the component's share of the game's total |reward|,
  and `combat_outcome/{win,loss,timeout}_rate` in both forms.
- Reward-only change; combat environment version unchanged.
- Every active component starts each game at 0, so `combat_reward_component/*` and `combat_reward_share/*`
  average over all games. (The first sweep, jobs 1980020–1980029, logged event components only in games where
  they fired, which overstates rare ones such as `avoid_philosophy_meditation`.)

### Validation
- `tools/tests/test_combat_shaping_terms.py` (11 unit tests of the terms); a live test plays full random games
  with every term on and checks the components sum to the episode reward.
- Random play, every term on: each new Φ/event term contributes 0.2–1.6 per game; the tech penalties are larger
  (about −12 per game) because random play researches constantly. Single-env speed 39 vs 41 steps/s before.
- `tools/run_core_ci_checks.py` and all `tools/tests` (105, with live JVM tests) pass; Phase 1 observation and
  reward hashes unchanged.

## [Phase2-Combat_Win_Reward_30-066] - (2026-11-12)

### Scope
- Default combat win reward 10 → **30** (`POLYVISION_COMBAT_REWARD_WIN`); loss stays −10, timeout 0. Winning is
  the objective, and at +10 a safe timeout lead (about +3, up to roughly +6 with the extended potential) was
  worth a third or more of a win while a failed attack risked −10. Against a safe +3 lead, an attack now pays
  off above about a 33% success rate (p·30 − (1−p)·10 > 3), down from about 65% at +10.
- Reward-only change; combat environment version unchanged. The W&B run config records the weights
  (`combat_reward_win`), so runs on either side of this entry can be told apart.

### Validation
- `tools/tests` (with live JVM tests) and `tools/run_core_ci_checks.py` pass.

## [Phase2-Combat_Extended_Potential-065] - (2026-11-12)

### Scope
- The combat potential Φ gains five terms, each ours minus theirs from the engine's true game state
  (weights via `POLYVISION_COMBAT_REWARD_<NAME>`):

  | Term | Default weight | Counts |
  |---|---:|---|
  | `unit` | 0.1 | units on the board |
  | `unit_value` | 0.05 | sum of unit star costs (warrior 2, archer/defender/rider 3, swordsman 5, knight/catapult 8, giant 10) |
  | `giant` | 0.5 | giants (super units), on top of their unit value |
  | `tile` | 0.05 | territory tiles owned through cities |
  | `road` | 0.05 | road tiles inside own territory |

- New Java method `PythonEnv.combatTotalsJson()` returns all per-tribe totals in one call; combat only, never
  part of the observation. `_combat_engine_totals` uses it.
- The trainer now records the combat reward weights and turn limit in the W&B run config
  (`combat_reward_*`, `combat_max_turns`); before, they were only in the job log.
- Reward-only change: what a checkpoint observes and does is unchanged, so the combat environment version stays
  `combat_v5_scaled_scalars_horizon_<T>`. Runs before this entry used the three-term potential.

### Validation
- 12 random-play games: the new terms contribute on average |0.55| (units), |0.87| (unit value), |0.25| (giants)
  and |1.13| (tiles) to the final Φ, against |1.75| (cities) and |1.18| (score). Roads stayed 0 (random play
  never built one). Φ at reset is within ±0.06 of 0. Engine unit count matched the observation's own units at
  all 1,334 steps.
- New tests: term arithmetic and overrides (`test_combat_reward_shaping.py`), engine totals at reset (live).
  `tools/run_core_ci_checks.py`, all `tools/tests` with live JVM tests, and a trainer smoke run pass. Phase 1
  observation and reward hashes unchanged.

## [Phase2-Combat_Timeout_Reward_Options-064] - (2026-11-12)

### Scope
- Two combat reward options, defaults unchanged (behaviour identical unless set):
  - `POLYVISION_COMBAT_REWARD_TIMEOUT` (default 0): outcome reward on a turn-limit timeout; must satisfy
    loss < timeout < win.
  - `POLYVISION_COMBAT_REWARD_TERMINAL_POTENTIAL` (default 1, range 0–1): share of the final potential paid out
    at game end. 0 treats Φ as 0 at game end, so the shaping nets about 0 over a game and only the outcome
    remains (textbook potential shaping, apart from discounting).
- Trainer logs the closest unit's distance to the enemy capital split by result
  (`combat/{win,loss,timeout}_min_dist_to_enemy_capital_last100`) and
  `combat/timeout_within_1_tile_of_enemy_capital_rate_last100`. The pooled mean hid that wins end on the capital.

### Validation
- `tools/tests/test_combat_reward_shaping.py` rejects out-of-range values; new live test class reruns all combat
  live tests with timeout −3 and terminal potential 0 and checks the timeout step pays −3 − Φ(before).
- `tools/run_core_ci_checks.py` and all `tools/tests` (with live JVM tests) pass; trainer smoke run logs the
  new metrics.

## [Phase2-Combat_Scaled_Legacy_Scalars-063] - (2026-11-12)

### Scope
- Combat divides the six legacy scalars of the observation (stars, Tribes score, cities, kills, tick, active
  tribe) by `(50, 1000, 6, 10, MAX_TURNS, 1)`. Raw score (about 500–3,000), stars and tick drove the value
  head's first tanh layer into saturation: 98% of its units were at ±1 on a freshly initialised network,
  and 100% in the trained combat checkpoints, so the critic output one constant for every state (explained
  variance exactly 0 in runs `s2ccxirq`, `lg0047jk`, `4jek7992`, `txiwiofg`). Value clipping and a lower
  learning rate did not help, because the inputs, not the weights (max |W| about 0.4), were the problem.
- Phase 1 keeps the raw values, so its observation contract is unchanged. Note: the Phase 1 ResNet
  checkpoint `farmshare_resnet_5m` shows the same saturation (its critic outputs 90.88 for every state);
  the Phase 1 MLP critic also takes the raw observation through tanh and is probably affected. Not fixed here.
- Combat environment version → `combat_v5_scaled_scalars_horizon_<T>`.

### Validation
- Fresh network on combat observations: largest input 2,875 → 5; first critic layer saturation 98% → 17%;
  value std across 300 states 0.003 → 0.126.
- Phase 1 observations and rewards hash identically before and after (151 random-play steps, 3 maps).
- New live test `test_legacy_scalars_are_scaled_in_combat`; `tools/run_core_ci_checks.py` and all
  `tools/tests` (with live JVM tests) pass.

## [Phase2-Combat_Capitals_Win_and_Engine_Potential-062] - (2026-11-12)

### Scope
- **Win condition:** combat resets the engine in CAPITALS mode (`TribesGymWrapper._engine_game_mode`). A tribe
  wins as soon as it holds every capital; in 1v1 that is taking the enemy capital while keeping its own, and
  losing its own capital is a loss. SCORE mode, used before, required taking every enemy city, so an enemy
  that had captured villages could not be beaten by taking its capital. Phase 1 stays in SCORE mode.
- **Potential uses engine totals:** Φ (cities, Tribes score, kills) now reads the engine's game state
  (`_combat_engine_totals`) instead of the policy observation. The observation is fog-limited: in random games
  the observed enemy city count was below the true count at 90–100% of steps (one game showed 1 of 4), and
  enemy kills differed at 223 of 538 steps. So discovering an enemy city cost −1.0 reward, penalizing scouting.
  Enemy score was already exact.
- **Episode-end diagnostics** in `info` on a game's last step: `combat_end_enemy_cities`,
  `combat_end_own_cities`, `combat_end_enemy_capitals_held`, `combat_end_min_unit_dist_to_enemy_capital`,
  `combat_first_contact_tick`. The trainer logs rolling 100-game means (`combat/end_*_last100`,
  `combat/enemy_contact_rate_last100`, `combat/first_contact_tick_last100`).
- **Trainer diagnostics** (all runs, logging only): `losses/value_mean`, `losses/value_std`,
  `losses/return_std`, `losses/epochs_completed` (target-KL early stopping), `charts/max_legal_action_count`
  and `charts/max_legal_action_fraction` per rollout. Motivated by run `s2ccxirq`, whose explained variance
  sat at exactly 0 (a constant critic) from ~10k steps on.
- Corrected the claim that the combat shaping leaves the optimal policy unchanged: it telescopes to
  Φ(final) − Φ(start), so the agent optimizes `outcome + Φ(final)`.
- Combat environment version → `combat_v4_capitals_engine_potential_horizon_<T>`, so `combat_v3` checkpoints
  are rejected. No combat checkpoint had been saved yet.

### Validation
- Live tests (`POLYVISION_RUN_JAVA_TESTS=1`, `tools/tests/test_combat_integration.py`): capturing the enemy
  capital while it keeps a second city wins; losing our capital loses; Φ counts an enemy city hidden by fog;
  turn-limit timeouts unchanged. The win/loss tests now capture capitals instead of forcing `setWinner`, which
  only ends a game in SCORE mode.
- `tools/tests/test_combat_reward_shaping.py` passes unchanged.

## [Phase2-Combat_Legal_Capacity-061] - (2026-11-12)

### Scope
- Both combat training jobs (`cluster/train_combat_cpu.sbatch`, `cluster/train_farmshare_combat.sbatch`) now pass
  `--max-legal-actions "$MAX_LEGAL_ACTIONS"`, default **512**. A 1M-step CPU combat run (job 1977872) crashed at
  ~110k steps with `legal_action_count=257 exceeded max_legal_actions=256`: combat boards with many units exceed
  the Phase 1 capacity.
- The trainer exports the value to the environment as `POLYVISION_MAX_LEGAL_ACTIONS` and records it in the
  checkpoint sidecar, so environment, trainer and checkpoint agree (`docs/troubleshooting.md`). The capacity only
  pads per-step legal-action tensors; no network weights depend on it.
- Phase 1 is unchanged: its jobs and the trainer default stay at 256.

### Validation
- Probe of legal-action counts in combat (11x11 1v1 vs SimpleAgent, 20 turns): 40 random-legal games peaked at
  118 (p99 81); 20 games that take every non-END_TURN action before ending a turn peaked at 153 (p99 95).
  Neither reached 256, so the 257 seen in training comes from states a learning agent reaches and random play
  does not. 512 is about twice the largest count observed; it is a margin, not a proven bound.
- `bash -n` on both scripts; `tools/run_core_ci_checks.py` passes.

## [Env-Rules_Polytopia_2_15_Diplomacy_Step2-060] - (2026-11-14)

### Scope
Every remaining item of `docs/rules-parity.md` except the 2.8 naval rework, all behind
`POLYVISION_RULES=polytopia_2_15`. Nothing changes under `tribes_2020`.
- Step 2 (Phase 1): Lumber Huts leave their tile as forest; the Market replaces the Customs House in its
  building slot (5★, Trade, needs an adjacent Sawmill/Windmill/Forge, +1★ per turn per level of each adjacent
  one, max 8★, counted in city production); the ruin Explorer reward needs a fogged tile in the 5×5 around the
  ruin; Shields is shown as Strategy.
- 2.14.0: tribe starting stars (Xin-xi 7, Oumaji 6, Hoodrick 7, Quetzali 7, Yădakk 7, Luxidoor 2, others 5;
  Bardur unchanged); Ai-Mo starts with Philosophy and a Mind Bender; techs can be researched backwards (a tech
  whose child is researched is researchable, at its tier cost).
- Diplomacy (2.1/2.2; Phase 2, Kevin's area): new tech `DIPLOMACY` (tier 3, after Strategy), units `CLOAK`
  (trainable) and `DAGGER` (spawned by infiltration), unit action `INFILTRATE`, tribe actions `OFFER_PEACE`,
  `ACCEPT_PEACE`, `BREAK_PEACE`, `BUILD_EMBASSY`; war/peace/offer/embassy state in `core.TribeRelations`;
  hidden Cloaks are removed from other tribes' observations; capital vision with Diplomacy; embassy income;
  infiltration denies a city's next income. The first embassy costs 4★ and each later one 2★ more (2.14.0).
  Details and sources in `docs/rules-parity.md` ("Diplomacy").
  `SimpleAgent` infiltrates and builds embassies but never makes peace.
- Bug fixed under 2.15 only: `SuperUnit.copy()` dropped the unit's last direction (used for pushes).
- New enum constants (`TECHNOLOGY.DIPLOMACY`, `UNIT.CLOAK`, `UNIT.DAGGER`, five `ACTION` values) are appended,
  report `isActive() == false` under 2020 rules, and are filtered out of the Python vocabulary
  (`RULES_ONLY_VOCAB`), so older ordinals, the catalog and every 2020 interface stay put.
- `PythonEnv.java` gains four one-line calls into the new `core.game.DiplomacyJson` (action fields, star cost,
  per-tribe relations, Cloak `hidden` flag); all no-ops under 2020 rules.

### Contract
- `polytopia_2_15` is now rules revision 2: environment versions end in `+rules_polytopia_2_15_r2`, so every
  checkpoint trained under revision 1 (`+rules_polytopia_2_15`, including Farmshare job 1981253) is rejected.
- Under 2.15 rules the observation has 6,695 dimensions (54 spatial channels × 121 + 161 scalars): Cloak and
  Dagger channels after the resource channel, and 29 Diplomacy scalars after the city block. The 2020 layout
  (6,424) is unchanged. `observation_layout()` takes the rules version; `spatial_resnet` reads its sizes from
  it instead of the fixed 52/132.
- Under 2.15 rules the catalog adds `CLOAK` to `TRAIN` and `DIPLOMACY` to `RESEARCH_TECH`; in combat mode also
  `INFILTRATE` (tile × tile) and four tribe families (one slot per tribe id 0-3). The catalog fingerprint
  changes accordingly. `LEGAL_ACTION_FEATURE_VERSION` and the 47-d features are unchanged: new types use the
  existing "other type" flag, like `ATTACK`. The composed network (PR #15) derives action types from catalog
  blocks and will need the five new families mapped before it runs under 2.15 rules.
- `phase1_opening_version` unchanged: the opening audit under 2.15 rules passes on all 5,000 train and 250
  validation maps.

### Validation
- `RulesParityTest.java`: 369 checks under both rule sets (Market, Lumber Hut terrain, ruin Explorer condition,
  backwards research, starting stars, peace/embassies/war, offer lapse, infiltration and Daggers, hidden Cloak
  visibility and reveal, Dagger and Cloak skills, no Diplomacy under 2020 rules).
- `test_rules_version.py`: 15 tests, adding the 2.15 observation layout, vocabulary filter, catalog families
  and a 2.15 combat wrapper. `test_parity_002` now allows the appended 2.15-only enum constants.
- `hash_env_trajectory.py` (3,000 steps): Phase 1 seeds 7 and 11 and combat seed 7 are byte-identical with
  `POLYVISION_RULES` unset.
- Random legal play under 2.15 rules: 30,000 combat steps (144 episodes; infiltration, embassies and peace
  offers occur) and 15,000 Phase 1 steps without errors; an 8,192-step `spatial_resnet` PPO run trains and
  saves a 6,695-dim checkpoint.
- No model trained or evaluated.

## [Env-Rules_Version_Switch_Polytopia_2_15-059] - (2026-11-13)

### Scope
- New gap analysis `docs/rules-parity.md`: the Tribes engine follows Polytopia as of 2020 (before 2.0.31); it
  lists every rule difference from the current game (2.15.0), the version it changed in, and whether it
  affects Phase 1, Phase 2 or neither.
- New rules switch `POLYVISION_RULES` (`core.RulesVersion` in Java; `resolve_rules_version` in
  `environment_contract.py`). The JVM inherits it from the wrapper. Values:
  - `tribes_2020` (default): the original rules, unchanged.
  - `polytopia_2_15`: Phase 1 economy rules: Lumber Hut 3★ (was 2★), Clear Forest +1★ (was +2★), Literacy
    33% off rounded up (Tribes charged 20% of the cost, a bug), ruin unit reward on land is a veteran
    Swordsman (was a Giant), Park gives +1★ per turn, Forge allowed on forest, and forest actions (clear,
    burn, grow) are refused on tiles that carry a building. Phase 2 basics: Knight 10 HP (was 15),
    Swordsman cannot fortify, mountain defence from Climbing (was Meditation), roads 3★ (was 2★), Burn Forest
    3★ with Construction (was 5★ with Chivalry), Destroy needs Chivalry (was Construction).
  - Lighthouses (2.8.0): the four map corners start fogged even inside the capital's starting view; revealing
    one gives the capital (or the oldest city) +1 population; finding all four makes Eye of God available,
    with no Navigation needed (replacing "clear all fog").
  - Meeting: a tribe meets another only when it sees that tribe's unit or territory on its own turn (its view
    clearing during its turn, or a start-of-turn check); being seen is not meeting, and a tribe never meets
    itself. The score table is unchanged. The tribe later in turn order (in 1v1, the second player) gets 2★
    extra (**unverified**, reported from play).
  - Explorers take 12 steps instead of 15 (**unverified**, fandom only) and steer by the game's version-115
    rule: tiles scored by fog revealed (lighthouses first), a 3-step breadth-first search, lowest score
    wins, ties at random, no straight backtracking. Random walk when no fog is within reach.
  - Push directions for forced spawns (Giant level-up, ruin unit): each unit remembers the direction of its
    last move, push or ranged shot. Friendly units are pushed that way, enemy units the opposite way, ranged
    units that way; unmoved units go towards the map centre (south from the exact centre). If blocked, it
    tries counterclockwise, then clockwise. A unit with nowhere to go is still destroyed (the "Houdini").
- `PythonEnv.java`: burn-forest and road star costs come from the rules accessors (2 lines).
- Wrapper: the `PARK` level-up's expected SPT delta feature is +1 under `polytopia_2_15`.

### Contract
- Under `tribes_2020` every version string is unchanged, so existing checkpoints stay valid.
- Under `polytopia_2_15`, `phase1_environment_version` becomes `v5_human_information_parity+rules_polytopia_2_15`
  and the combat version gets the same `+rules_polytopia_2_15` suffix, so checkpoints never cross rule sets.
- The wrapper asks the JVM which rules it plays (`core.RulesVersion.activeId()`) and fails closed on a
  mismatch; an unknown `POLYVISION_RULES` value fails in both Python and Java.
- `phase1_opening_version` is unchanged: `tools/audit_phase1_opening.py` under `polytopia_2_15` passes on all
  5,000 train and 250 validation maps (every map gets the expected two-unit opening).

### Validation
- `pol_env/Tribes/tests/java/core/RulesParityTest.java` (246 checks) tests every switched rule under both rule
  sets; the Literacy costs reproduce the fandom cost table. A deliberate mutation (Park +0★) is caught.
- `pol_env/Tribes/py/tests/test_rules_version.py` (in `run_core_ci_checks.py`): version strings, checkpoint
  rejection across rule sets, JVM consistency check, a short `polytopia_2_15` episode, and the Java test.
- Fixed-seed random-legal trajectories (`hash_env_trajectory.py` from PR #12, 3,000 steps, seeds 7 and 11) are
  byte-identical before and after this change with `POLYVISION_RULES` unset or `tribes_2020`; with
  `polytopia_2_15` the trajectory differs, as expected.
- No model trained or evaluated: Phase 1 references (24.5 SPT, 20.52) are `tribes_2020` results and must be
  re-run before any comparison under `polytopia_2_15`.

## [Phase1-Search_Teacher_Heuristic_and_MCTS-058] - (2026-11-12)

### Scope
- New Phase 1 state heuristic `players/heuristics/Phase1SptHeuristic.java`: a weighted sum of SPT, population
  progress, usable stars, village capture/proximity, techs, cities, vision, units, population unlocked by researched
  techs, and proximity to the fog frontier. Weights are passed in from Python.
- New within-turn MCTS `players/heuristics/Phase1TurnMCTS.java`: searches the current turn's action sequence,
  values leaves with the heuristic, max-backup, greedy leaf rollouts.
- `PythonEnv` gains search-only bridge methods (`heuristicFeatures`, `lookaheadScores`, `mctsChooseIndex`). They act
  on copies of the state; `stepByIndex`, observations, actions and rewards are unchanged, so no contract bump.
  `fullInformation=false` copies with the player's fog applied (`GameState.copy(player)`); `true` is a privileged oracle.
  `PLAY_WITH_FULL_OBS` is untouched.
- `tools/evaluate_search_policy.py`: runs lookahead or MCTS through the canonical episode runner (same scripted
  opening, legal set, `env.step(global_id)`, Turn-10 checks); outputs are always labelled diagnostics, and the test
  pool is not offered. `tools/tune_search_heuristic.py`: parallel coordinate-ascent weight tuning on training maps.

### Validation (diagnostics, not canonical)
- Weights tuned on 60 training maps only. On all 250 validation maps, paired against the v5 PPO reference (20.52):
  visible-information lookahead 21.84 (+1.33 [+0.69, +1.96], 136 W / 30 T / 84 L,
  `20261112_lookahead_visible_tuned_validation250_visible-search-diagnostic`); privileged lookahead 27.51
  (+6.99 [+6.40, +7.57], `20261112_lookahead_full_tuned_validation250_oracle-diagnostic`).
- Visible-information MCTS (200 iterations, depth 8) on the first 50 validation maps: 22.32 vs lookahead 20.70
  (+1.62 [+0.20, +3.08]) and PPO 19.26 on the same maps. About 21 s per map on a Mac.

## [Perf-Overlapped_Rollout-057] - (2026-11-13)

### Scope
- New opt-in trainer flag `--overlap-rollout` (default off): the N envs are split into two halves
  (A = first ceil(N/2), B = the rest), each its own SAME_STEP `AsyncVectorEnv`
  (`py_rl/cleanrl/cleanrl/overlapped_vector_env.py`). Per rollout step the policy forward for B runs while A
  steps, and A's next action is sampled and sent while B steps, so policy time and slow workers (episode-end
  resets, end turns) overlap with the other half's env work. A is not sent ahead on the last step of a
  rollout (the update changes the policy).
- Rollout buffers keep the same (step, env) layout and contents; the merged step result (observations,
  rewards, flags, Gymnasium infos including `final_info`, masks and dtypes) equals what one vector env over
  all N envs returns for the same actions, and reset seeds are unchanged (env i gets seed + i). The PPO
  update is unchanged. A prefetched half's policy inputs are checked against the trainer's tensors.
- Flag on is deterministic for a fixed seed but does not reproduce a flag-off run: actions are sampled in
  two batches per step, so the policy RNG is consumed in a different order. Needs N >= 2; odd N works.
- Profiling with the flag: `trainer/envs_step_wall` is the time blocked waiting for a half,
  `trainer/overlap_step_wall` the whole pipelined step, `trainer/policy_forward_action_selection` per half.
- New diagnostic `tools/profile_vector_step.py`: per vector step, each worker's busy time (step plus
  autoreset), the slowest worker, IPC overhead (vector wall - slowest worker) and what the slowest worker was
  doing (ordinary step, end turn, episode end).
- No environment, observation, action or checkpoint change; no contract version change.

### Validation
- Flag off: a 1,024-step run (spatial_resnet, 8 envs x 64 steps, seed 1, `--validation-states 100
  --force-revalidate-action-interface`) gives parameters identical to the base branch (torch.save files are
  byte-identical when saved under the same file name; the zip record name follows the file name).
- Flag on: two identical runs give identical parameters, for spatial_resnet `legal_features` (8 envs and
  3 envs), `legal_only` (3 envs) and mlp `dense_debug` (3 envs); `POLYVISION_PROFILE_SPS=1` works.
- New `tools/tests/test_overlapped_vector_env.py`: info merge equals one vector env for N = 2, 3, 5, 6 on a
  fake env with keys in only some envs, nested dicts, arrays, objects and SAME_STEP final_info; with a fixed
  action table the default loop and the stepper write identical buffers; prefetch check; real spawn
  `AsyncVectorEnv`s; opt-in live test (`POLYVISION_RUN_JAVA_TESTS=1`) compares 3 real envs over 200 steps
  with episode ends (observations, rewards, flags, non-timing infos, legal id/mask/feature tensors).
- Mac (shared M-series, noisy), 8 envs, spatial_resnet CPU, 8,192 steps, two runs each: rollout collection
  ~760 -> ~885 steps/s (+16%); whole run including startup, validation and the CPU PPO update 152-156 ->
  160-161 steps/s (+4%), because the update is ~80% of wall time on this machine. Policy forward per step
  3.9 ms (one batch of 8) vs 2 x 2.3 ms (two batches of 4); time blocked on envs 6.2 -> 3.1 ms per step.

## [Phase1-Lookahead_Teacher_Kickstarting-056] - (2026-11-13)

### Scope
- Opt-in kickstarting (Schmitt et al. 2018) of Phase 1 PPO from the fog-respecting lookahead teacher of entry 052.
  Training only: network, observation, action space, reward, transitions, checkpoint format and evaluation are
  unchanged, so no contract bump.
- Environment (`register_env.py`, Phase 1 only): `POLYVISION_TEACHER=lookahead_visible` makes every decision
  state's info carry `teacher_slot`, the legal slot the one-step lookahead with the tuned visible-information weights
  would choose (`-1` after a terminal/truncated step; the autoreset info carries the new episode's slot). The slot
  survives the compact IPC wrapper unchanged (valid slots keep their order). Unset (default) adds no info keys and
  makes no Java search call. Rejected in combat mode. `set_teacher_enabled(False)` switches the search off in a
  running worker.
- Shared logic in `pol_env/Tribes/py/search_teacher.py` (feature order, hand-set and tuned weights, slot selection);
  `tools/evaluate_search_policy.py` now imports it, so the evaluator and the env teacher are one code path. The tuned
  weights are copied bit for bit from the 21.84 SPT evaluation's `config.json` (`--weights tuned_visible`).
- Reproducibility fix for the search: `GameState.copy` gives each copy an unseeded `java.util.Random`, so actions with
  random outcomes (EXAMINE ruins, LEVEL_UP with EXPLORER) scored differently on every call and the PR #11 evaluator
  is not reproducible (a rerun of the first 20 validation maps gave 22 instead of 19 SPT on one map). New
  `PythonEnv.lookaheadScoresSeededPacked` reseeds the copy for action i with `seed * 1000003 + i` and returns the
  scores as one big-endian double byte[] (one Py4J transfer instead of one round trip per element; 2.8 -> 0.5 ms
  median per decision). The env teacher seeds each decision from `sha256(episode seed, decision index)`;
  `evaluate_search_policy.py --search-seeding per_decision` plays the identical seeded teacher. The default
  (`none`) keeps PR #11's unseeded behaviour. Existing `lookaheadScores` / `mctsChooseIndex` are unchanged.
- Trainer (`ppo.py`, code in `py_rl/cleanrl/cleanrl/teacher_kickstart.py`): `--teacher lookahead_visible` sets the
  env var for the training workers only (not the action-interface validator; a stray `POLYVISION_TEACHER` without the
  flag is dropped). Teacher slots are stored in the rollout buffer and the loss becomes
  `pg_loss - ent_coef * entropy + vf_coef * v_loss + coef(t) * mean(-log pi(teacher_slot | s))` over labelled rows,
  i.e. cross-entropy between the policy's masked distribution over legal slots and the teacher's choice.
  `coef(t) = --teacher-coef * max(0, 1 - progress / --teacher-decay-frac)` (defaults 1.0 and 0.5; decay 0 keeps it
  constant). With `--teacher-disable-after-decay` (default on) the workers stop searching once `coef` reaches 0.
  Logs `losses/teacher_ce`, `charts/teacher_coef`, `charts/teacher_agreement` (sampled action == teacher),
  `charts/teacher_argmax_agreement` (policy argmax == teacher, during the update) and `charts/teacher_label_coverage`.
  `get_action_and_value(..., return_distribution=True)` (MLP and ResNet agents; passes through `ObsNormalizedAgent`)
  returns the distribution as a sixth value; the default call is unchanged. The sidecar records
  `training_teacher` for information only.
- `tools/hash_env_trajectory.py --ignore-info-prefix teacher_` checks that the teacher adds only its own keys.

### Validation (diagnostics, not results)
- Teacher parity, first 20 validation maps (1,574 decisions): `--search-seeding per_decision` evaluator and an env
  policy that plays `info["teacher_slot"]` chose identical slots at every decision and identical SPT (mean 21.55);
  the seeded evaluator run twice is identical. Same SPT as the committed 250-map evaluation on 19/20 maps (the
  unseeded PR #11 evaluator, rerun, differs from its own committed result on the same one map).
- Trajectory hash (1,500 steps, seed 7): teacher off, before and after this change, identical
  (`b74639a2...`, features `4511000e...`); teacher on with `teacher_` keys ignored also identical, so the search does
  not perturb the game.
- `tools/tests/test_teacher_kickstart.py`: slot selection equals the PR #11 code on 3,000 random cases; tuned weights
  equal the committed config; feature order equals the Java heuristic; schedule, slot extraction, compact IPC;
  cross-entropy equals `F.cross_entropy` on the masked logits with gradients, for `mlp`, `spatial_resnet_local`,
  `spatial_resnet_composed`, each with and without `--norm-obs`; teacher flags survive the `EXTRA_PPO_ARGS` filter;
  opt-in live tests (`POLYVISION_RUN_JAVA_TESTS=1`): no search call and no teacher key with the teacher off, a valid
  slot and one search per decision with it on.
- Cost (this Mac, single env, random legal play via the hash tool): mean step 1.48-1.61 ms off vs 2.11-2.74 ms on
  (+0.5 to +1.3 ms, +35-85%); median 1.37-1.45 vs 1.85-2.06 ms. For a 4M-step run with the default decay (teacher
  active for 2M steps) that is about 1,000-2,600 extra env-seconds in total, spread over the env workers (a few
  minutes of wall time with 8-12 workers if cores are free; scale up for slower cluster CPUs).
- Smoke runs (diagnostic, 2,048 steps, 2 envs, `--norm-obs`, seed 3): `spatial_resnet_composed` and
  `spatial_resnet_local` with `--teacher lookahead_visible` train end to end; `charts/teacher_coef` goes
  1.0/0.75/0.5/0.25/0 and the workers' search switches off at iteration 5; label coverage 1.0 while active;
  teacher_ce ~2.3. With a constant coefficient (decay 0) argmax agreement with the teacher rises 0.30 -> ~0.5 in 8
  updates (sampled-action agreement ~0.2). Trainer SPS 130 vs 142 for the no-teacher control at this tiny scale.
  The sidecar records `training_teacher`; `tools/evaluate_phase1.py` loaded the composed checkpoint and played
  2 validation maps (1 repeat): ppo_argmax 9.5, ppo_sampled 7.5 SPT (untrained smoke model; not a result, not
  committed). No model was trained for comparison, so there is no `docs/experiments.md` entry.

## [Fix-Validator_RNG_Isolation-055] - (2026-11-12)

### Scope
- `ppo.py` snapshots the Python, NumPy and torch global RNG states before the action-interface
  validator and restores them afterwards. The validator samples from `np.random` only when it actually
  runs, not on a cache hit, so PPO minibatch shuffles (and other draws) used to depend on whether
  `.cache/action_validator/` held a matching entry. Fresh worktrees or a `--force-revalidate-action-interface`
  run therefore trained differently from a cached run with the same `--seed`.
- Validation itself is unchanged. Training with the same seed now matches a cache-hit run from before
  this fix; a run that previously re-validated will follow a different (now seed-only) random stream.

### Validation
- `tools/tests/test_validator_rng_isolation.py`: restoring the snapshot returns all three streams to
  their seeded state.
- 512-step mlp run (2 envs, seed 5) with forced revalidation and with a cache hit: identical checkpoints.

## [Net-Composed_Action_Representation-054] - (2026-11-12)

### Scope
- New experimental `--network-arch spatial_resnet_composed`. It is the ResNet agent with the per-action-ID
  embedding table (`nn.Embedding(n_actions, 64)`, 93% of `spatial_resnet`'s parameters) removed. Each legal
  slot is scored from parts instead:
  - an action-type embedding (64-d) over the catalog's (family, variant) blocks, e.g. `MOVE`,
    `CAPTURE/VILLAGE`, `TRAIN/WARRIOR`, `BUILD/SAWMILL`, `RESEARCH_TECH/ORGANIZATION`, `LEVEL_UP/WORKSHOP`
    (73 types in Phase 1, 75 with combat's `ATTACK`/`RECOVER`);
  - the ResNet grid features at the source and target tiles (2 x 64-d, as in `spatial_resnet_local`),
    zeroed for tile-less types (`END_TURN`, `RESEARCH_TECH`) so they do not read tile (0,0);
  - the 47 legal-action features through the existing 32-d encoder, plus the 64-d state vector.
  The scorer is unchanged in form (Linear 288 -> 64, Tanh, Linear 64 -> 1).
- The type comes from the global ID: `py_rl/cleanrl/cleanrl/action_types.py` rebuilds the environment's
  `GlobalActionCatalog` from `Types.java` (no Java), checks its size against the action space, and the agent
  maps IDs to types with `torch.bucketize` over the block start offsets (stored as a state_dict buffer).
- Parameters: 327,330 (Phase 1) and 327,458 (combat), versus 4,404,898 / 5,349,666 for `spatial_resnet` and
  4,413,090 / 5,357,858 for `spatial_resnet_local`. The count no longer grows with the action catalog.
- Wired into `agent_factory.py`, `local/playground.py --arch`, `cluster/run_experiment.sh`, the experiment
  skill and docs. Evaluators already read `network_arch` from the checkpoint sidecar.
- No environment, observation, action-space, reward, or feature change; no contract bump. Existing
  `spatial_resnet` / `spatial_resnet_local` / `mlp` code paths are unchanged. The sidecar records
  `network_arch`, and strict `load_state_dict` rejects loading a checkpoint under the other architecture.

### Validation
- `tools/tests/test_composed_action_arch.py`: the rebuilt catalog's fingerprint equals the environment's for
  Phase 1 and combat; every global ID maps to its catalog block; forward/backward shapes; masked slots get
  zero probability; tile-less types ignore tile (0,0); parameter counts; checkpoint round trip and cross-arch
  rejection; old architectures keep their state_dict layout.
- Old architectures checked against `origin/main`: identical parameter names, seeded initial weights and
  logits; all `spatial_resnet` / `spatial_resnet_local` checkpoints under `runs/` load strictly and round-trip
  bit-for-bit.
- Smoke only (diagnostic, not a result): 2,048-step CPU training (2 envs, train pool) ran end to end, saved
  a checkpoint whose sidecar records `network_arch: spatial_resnet_composed`, and `tools/evaluate_phase1.py`
  loaded it and played 2 validation maps (1 repeat, PPO policies only). No model was trained for comparison,
  so there is no `docs/experiments.md` entry; the architecture needs a full training run and canonical
  evaluation before any claim about quality.

## [Phase1-PPO_Experiment_Options-053] - (2026-11-12)

### Scope
- `cluster/run_experiment.sh` and `cluster/train_farmshare.sbatch` accept `EXTRA_PPO_ARGS` (as
  `train_combat_cpu.sbatch` already did): extra `ppo.py` flags, split on whitespace and appended last.
  `run_experiment.sh` records them as `extra_ppo_args` in `outputs/experiments/NAME.json`, allows only
  `[A-Za-z0-9 ._=+:,/-]`, and refuses flags it sets itself (`--model-path`, `--exp-name`, `--seed`,
  `--network-arch`, `--total-timesteps`, `--save-model`). Empty or unset changes nothing.
- New opt-in `--norm-returns` (training only): rewards are divided by a running std of per-env discounted
  returns and clipped to ±10 (the VecNormalize / `NormalizeReward` reward path), so value targets are in
  scaled units. With `--gamma-per-turn` the return accumulator discounts only after END_TURN, matching GAE.
  Logs `charts/return_norm_scale`. Inference is unaffected; recorded in the sidecar as
  `return_normalization` for information only. Code: `py_rl/cleanrl/cleanrl/return_normalization.py`.
- New opt-in `--norm-obs`: the policy is wrapped in `ObsNormalizedAgent`
  (`py_rl/cleanrl/cleanrl/obs_normalization.py`), which applies a per-dimension running mean/std
  (`(x - mean) / sqrt(var + 1e-8)`, clipped to ±10) before every policy call. The statistics are registered
  buffers, so they are saved in the checkpoint's state_dict (`obs_normalizer.*`; network weights move under
  `policy.*`). They are updated once per iteration, after the PPO update, so each rollout and its update see
  fixed statistics; the first rollout uses mean 0 / var 1.
- Checkpoint contract: normalised checkpoints carry `"observation_normalization": "running_mean_std_v1"` in
  the `.action_interface.json` sidecar. `make_agent(..., observation_normalization=...)` builds the wrapper;
  `tools/evaluate_phase1.py`, `evaluate_brain.py`, `tools/evaluate_superhuman.py` and
  `tools/export_replay_html.py` pass the sidecar value. A missing field means no normalisation, so every
  existing checkpoint loads exactly as before. A mismatch (normalised weights without the field, or the
  reverse) fails `load_state_dict` because the key sets differ; unknown values are rejected. Tools that load
  weights without reading the sidecar fail loudly on normalised checkpoints rather than mis-evaluating them.
- Defaults unchanged: without the flags the agent, sidecar and training loop are identical to before.
  No environment, observation, action, reward or network change, so no contract version bump.

### Validation
- New `tools/tests/test_ppo_experiment_options.py` (19 tests): flag defaults and parsing; running-moment
  merge; return scaling against a reference loop, with and without per-turn discounting; obs-normaliser maths,
  save/load round trip through checkpoint + sidecar for all three architectures, single normalisation inside
  nested policy calls, mismatch rejection; `EXTRA_PPO_ARGS` forwarding, recording, rejection, and empty-value
  no-op for both cluster scripts (stub `sbatch`/`python`).
- Smoke run (diagnostic, not a result): `spatial_resnet_local --norm-obs --norm-returns`, 2,048 steps, 2 envs,
  on a Mac CPU: trains, saves a checkpoint whose state_dict holds `obs_normalizer.*` (count 2,048 after 8
  updates; raw feature means up to ~1,400) and whose sidecar records both fields; `tools/evaluate_phase1.py`
  loads it through the sidecar and completes a 2-map, 1-repeat validation diagnostic (not committed).

## [Perf-Vectorized_Features_Compact_IPC-052] - (2026-11-12)

### Scope
- Legal-action feature building (`TribesGymWrapper._build_legal_action_features_padded`) is faster:
  - `_build_feature_step_context` computes the fog window counts (3x3 / 5x5), city-bounds mask and
    distance-to-village map with NumPy instead of per-tile Python loops.
  - The observation-independent feature columns (action-type flags, tech/resource/building/level-up
    vocabulary, star cost) are cached per global action id and reused only while every input field and its
    type are unchanged; each step builds rows as Python floats and casts the block to float32 once.
  - The previous implementation is kept as `_build_legal_action_features_padded_loops` /
    `_build_feature_step_context_loops`; `POLYVISION_FEATURE_EQUIV_CHECK=1` now also checks the fast builder
    against it byte for byte on every step.
- Training sends only the valid legal rows through the `AsyncVectorEnv` pipe. A `CompactLegalInfoWrapper`
  inside each worker replaces `legal_global_ids_padded`, `legal_action_valid_mask` and
  `legal_action_features_padded` (256 x 47 float32, ~49 KB per env per step) with
  `info["legal_compact"] = (ids[:n], features[:n], 256)` (~3.7 KB at the typical n = 18); the trainer
  rebuilds identical padded tensors. Infos whose padding is not all zero are sent padded as before.
  On by default; `POLYVISION_COMPACT_LEGAL_INFO=0` restores the padded transfer. The environment itself still
  returns the padded keys, so evaluators and single-env tools are unchanged.
- New `tools/hash_env_trajectory.py`: hashes a fixed-seed random-legal-play trajectory (observations,
  rewards, done flags, legal ids/masks, feature bytes and all non-timing info fields).
- No behaviour change: observations, rewards, legal actions, legal-action features and trainer tensors are
  byte-identical, so no contract version changes.

### Validation
- `tools/hash_env_trajectory.py` digests are identical before and after: Phase 1 seeds 7 and 11 (3,000 steps
  each) and combat mode seed 7 (1,500 steps).
- New `tools/tests/test_vectorized_legal_features.py`: the vectorised context matches the per-tile loops on
  300 random boards (1x1 to 14x14, malformed boards included) and feature tensors match the previous builder
  byte for byte over 800 random action sets; opt-in live test runs 400 env steps with
  `POLYVISION_FEATURE_EQUIV_CHECK=1`.
- New `tools/tests/test_compact_legal_info.py`: compact rows round-trip bit for bit; layouts that cannot be
  compacted stay padded; through a real `AsyncVectorEnv` (SAME_STEP autoreset included) the trainer's
  legal id, mask, feature and action-mask tensors equal the padded path's; mixed padded/compact batches;
  opt-in live test on 300 real env infos.
- Tiny PPO runs (1,024 steps, 2 envs, seed 3, `--force-revalidate-action-interface`) with
  `POLYVISION_COMPACT_LEGAL_INFO=0` and `=1` give identical checkpoints for `mlp` and `spatial_resnet_local`;
  for `mlp` the rollout buffers (obs, actions, log-probs, returns, values, legal ids/masks/features) and
  parameters were also hashed before each of the 4 updates and matched.
- Timing on a shared 2019 Intel MacBook (noisy): feature builder on 1,020 recorded real inputs
  (~17 valid rows) 1.06 -> 0.40 ms median per call, of which the step context 0.47 -> 0.09 ms; median
  single-env step over the 3,000-step trajectories 5.0-5.6 ms -> 3.9-4.3 ms. Synthetic 2-env
  `AsyncVectorEnv` step plus trainer extraction 0.97 -> 0.67-0.84 ms.

## [Perf-MPS_Learner_Device-051] - (2026-11-12)

### Scope
- New opt-in `--mps` trainer flag: when CUDA is not in use, the learner (policy forward and PPO update) runs on
  the Apple-silicon GPU. Default device selection is unchanged (CUDA if available and `--cuda`, else CPU).
- `local/playground.py` smoke/train now pass `--mps`; they fall back to CPU where MPS is unavailable.
- Rollout rewards are cast to float32 before moving to the device (MPS has no float64). The rewards buffer was
  already float32, so CPU/CUDA results are unchanged.
- Fixed the `--torch-deterministic` / `--torch-threads` help strings, which were attached to the wrong flags.

### Validation
- Mac M5 profile (`POLYVISION_PROFILE_SPS=1`, spatial_resnet, 8 envs x 128 steps, 20,480 steps, diagnostic):
  on CPU the PPO update was 68% of wall time (~5.2 s per iteration); on MPS it was ~0.7 s. Under equal machine
  load, throughput went from 80 to 225 SPS. Measured on the pre-049 environment; not a training-quality result.
- No contract or checkpoint change: no observation, action, reward, or network change.

## [Phase2-CPU_Combat_Run_and_PPO_Options-050] - (2026-11-12)

### Scope
- New `cluster/train_combat_cpu.sbatch`: a short (default 1M steps, 8 envs, 8 h limit) combat run on the CPU
  partition, which starts far sooner than the GPU queue. W&B curves on by default.
- PPO options, all opt-in (Phase 1 defaults unchanged):
  - `--gamma-per-turn`: discount only on END_TURN actions, so `--gamma` is a per-turn discount. With ~6+
    actions per turn, per-action gamma 0.99 shrank a 20-turn game's final reward far more than intended.
  - `--torch-threads N`: CPU threads for the learner while env workers stay single-threaded.
- The CPU combat job uses `--gamma-per-turn --no-clip-vloss --learning-rate 5e-4 --update-epochs 8
  --target-kl 0.03`: the smoke run's updates were ~10x smaller than typical (approx_kl ~0.002, clipfrac ~0),
  and the ±0.2 value clip is far too tight for shaped combat returns.
- GAE moved into `py_rl/cleanrl/cleanrl/gae.py` (`compute_gae`, `per_turn_discounts`), torch-free and tested.
- Trainer logs rolling 100-game combat metrics: `combat/{win,loss,timeout}_rate_last100`,
  `combat/episode_end_potential_last100`, `combat/games_completed`.

### Validation
- `tools/tests/test_gae.py`: default GAE matches the previous inline loop exactly; per-turn discounting
  counts turns, not actions.
- All flags used by the CPU job parse with the trainer's `Args` (tyro); defaults verified unchanged.
- Not yet run end-to-end with PyTorch (unavailable on the development Mac).
## [Perf-Cached_Board_Scans-049] - (2026-11-12)

### Scope
- `TribesGymWrapper._board_dimensions_from_obs` caches its result for the most recent observation object.
  It was recomputed on every tile lookup (about 2.7 million times per 1,500 steps).
- `_get_visible_uncaptured_village_positions` caches its board scan per observation object (it ran about six
  times per step on the same board) and reads the board column by column instead of per tile. Validation of
  the village set still runs on every call.
- No behaviour change: observations, rewards, legal actions and legal-action features are byte-identical.

### Validation
- 1,500-step random-legal trajectories hash identically before and after in Phase 1 and combat mode.
- Single-environment throughput on a 2019 Intel MacBook: Phase 1 99 -> 169 steps/s (+70%), combat 96 -> 157
  steps/s (+63%).
- New `tools/tests/test_board_scan_cache.py`: the fast scan matches the original per-tile algorithm on 300
  random and malformed boards; caches are per observation object and cannot be corrupted by callers.

## [Phase2-Combat_Potential_Reward_Shaping-048] - (2026-11-12)

### Scope
- Replaced the combat reward (previously only ±1 on win/loss, 0 on timeout) with an outcome reward plus
  potential-based shaping: `reward = outcome + Φ(s') − Φ(s)`, where Φ weights the city, Tribes-score and
  kill advantage over the opponent(s). See `docs/rewards.md`, "Phase 2 combat reward".
- Weights are configurable per run with `POLYVISION_COMBAT_REWARD_{WIN,LOSS,CITY,SCORE_PER_1000,KILL}`
  (defaults 10, −10, 1.0, 1.0, 0.25) and validated at startup.
- Step `info` now reports `combat_outcome_reward`, `combat_shaping_reward` and `combat_potential`.
- `cluster/train_farmshare_combat.sbatch` logs W&B curves by default (`TRACK=0` to disable; project
  `WANDB_PROJECT`, default `polyAI`), and PPO logs `combat/episode_end_potential` (final advantage of
  finished games) alongside the existing `combat/{win,loss,timeout}_rate` and episodic return.
- Combat environment version bumped to `combat_v3_potential_shaping_horizon_<T>`, so earlier combat
  checkpoints are rejected. (No earlier combat checkpoints exist; both earlier combat jobs failed at startup.)
- Phase 1 reward and environment version are unchanged.

### Validation
- New unit tests `tools/tests/test_combat_reward_shaping.py` (weights, validation, potential terms, symmetry,
  telescoping); live combat tests in `tools/tests/test_combat_integration.py` updated for the new reward.
- Random legal play, 80 episodes vs `SimpleAgent`, 20-turn horizon: every episode has a nonzero return
  (timeouts −0.24 ± 2.41, losses −14.90 ± 1.35); the previous reward was zero in ~89% of episodes.
- The Oct 30 SAME_STEP autoreset fix for the combat startup crash was reproduced locally: every lost game
  ends on a state with no legal actions, and no empty legal set occurred in 20,000 random non-terminal steps.

### Rationale
- With win/loss only, the agent almost never received a learning signal in a 20-turn game. Potential-based
  shaping gives dense credit for getting ahead without changing the optimal policy.

## [Phase1-V5_PARITY002_Seed3_16M_TerminalSPT_Reference_Run_and_Freeze-047] - (2026-08-27)

### Scope
- Completed, evaluated, and froze the **Phase 1 v5 PARITY002 Seed3 16M Terminal-SPT** training run as the active **CURRENT FROZEN REFERENCE BENCHMARK** for ongoing PolyVision Phase 1 development.
- **Canonical Checkpoint & Provenance:**
  - Checkpoint: `runs/Tribes-v0__Phase1-Scientific-Train-V5-PARITY002-Seed3-TerminalSPT__3__1787788415/model_checkpoint_16000000.cleanrl_model`
  - Checkpoint SHA-256: `924d4603fa5038b3ca11081cdfcb5c7a00063949dab44f50f05989e5c9dab061` (19,744,556 bytes)
  - Sidecar: `model_checkpoint_16000000.cleanrl_model.action_interface.json` (SHA-256: `06f25252f960717b60c72178819d755fcd85d3bcc83d8290bcce0f7626517dc0`, 715 bytes)
  - Separately saved final model: `Phase1-Scientific-Train-V5-PARITY002-Seed3-TerminalSPT.cleanrl_model` (SHA-256: `022f45f6a648238f46126ac6a6a573b91164188a4b1a73622220a46a679b4d9a`, 19,745,409 bytes)
  - Training commit: `977ad353ef4d8c95fea05eea905bd49e3c71db93` (clean working tree during training)
  - Environment contract: `v5_human_information_parity` (6,424-dimensional observation: 52 spatial planes × 121 cells = 6,292 spatial values + 132 scalar/structured values)
  - Opening version: `v2_guaranteed_two_unit`
  - Action space: 63,913 global IDs, 256 legal slots, 47-d action features (`v1_4_parity_spatial_and_cost`, fingerprint `c849a4abf7b0bee073ccc56b63ae65917ea30e77068ad648c472130693dfe6e4`)
  - Reward: Terminal-SPT ($w_{\text{base}}=1.0, w_{>10}=2.0, w_{>15}=3.0$) + step shaping
  - Training steps: 16,000,000 / 16,000,000 (Seed 3, final SPS 577, runtime 27,814 s / 7.73 h)
- **W&B Runs-Table Telemetry Archival & Diagnostics:**
  - Archived raw W&B runs-table export `outputs/training/phase1_v5_parity002_seed3_16m_terminal_spt_wandb.csv` (SHA-256: `df75e8ef8c9d09cce6d2fbbf366ea20835f8c6ebae06c64188b839818816c7cb`).
  - Generated structured provenance summary `outputs/training/phase1_v5_parity002_seed3_16m_terminal_spt_summary.json` recording run-level configuration and summary metrics from the runs-table export (throughput 577 SPS, 7.73 h runtime, final recorded value loss 45.760, policy entropy 1.317, explained variance 0.837, policy loss metric $\approx -3.73 \times 10^{-8}$, and rollout summary metrics).
- **Canonical Validation Evaluation:**
  - Evaluated on 250 held-out validation maps (3,000 episodes total, `outputs/evaluations/20260827_phase1_v5_parity002_seed3_16m_terminal_spt_validation_canonical`):
    - PPO argmax: Mean 20.52 Turn-10 SPT (95% CI [19.98, 21.04]), Median 21.00
    - PPO sampled: Mean 19.53 Turn-10 SPT (95% CI [19.19, 19.88]), Median 19.60
    - Visible greedy: Mean 7.93 Turn-10 SPT (95% CI [7.78, 8.09]), Median 8.00
    - Random legal: Mean 6.67 Turn-10 SPT (95% CI [6.58, 6.75]), Median 6.60
    - Paired comparisons: PPO argmax beat visible greedy on 250/250 maps (250 W / 0 T / 0 L, +12.58 SPT mean difference).
- **Canonical Fixed Held-Out Test Evaluation:**
  - Evaluated on 250 fixed held-out test maps (`outputs/evaluations/20260827_phase1_v5_parity002_seed3_16m_terminal_spt_pristine_test`):
    - PPO argmax: Mean 20.17 Turn-10 SPT (95% CI [19.67, 20.67]), Median 20.00
    - PPO sampled: Mean 19.36 Turn-10 SPT (95% CI [19.04, 19.69]), Median 19.40
    - Visible greedy: Mean 7.96 Turn-10 SPT (95% CI [7.82, 8.10]), Median 8.00
    - Random legal: Mean 6.70 Turn-10 SPT (95% CI [6.62, 6.79]), Median 6.60
    - Paired comparisons: PPO argmax beat visible greedy on 250/250 maps (250 W / 0 T / 0 L, +12.22 SPT mean difference).
- **v4 $\rightarrow$ v5 Paired Comparison & Behavioral Analysis:**
  - Created machine-readable comparison artifacts `outputs/comparisons/phase1_v4_terminal_spt_vs_v5_parity002.json` and `.csv`.
  - Validation argmax paired Δ: +0.732 SPT (95% CI [+0.152, +1.344], 118 W / 24 T / 108 L).
  - Held-out test argmax paired Δ: +0.396 SPT (95% CI [$-0.136$, $+0.944$], 120 W / 30 T / 100 L).
  - Generalization shift: Validation-to-test drop for argmax was $-0.344$ SPT ($20.516 \rightarrow 20.172$).
  - Secondary diagnostics: Rapid territorial expansion (mean 4.90 cities, 13.29 units, 61.91 fog tiles cleared on test, vs 4.23 cities, 6.67 units, 49.62 fog in v4); 100% Forestry adoption (250/250 maps).
- **Artifact Manifests & Documentation:**
  - Generated SHA-256 `manifest.json` for validation and test evaluation directories.
  - Created authoritative run card `docs/results/Phase1_V5_PARITY002_Seed3_16M_TerminalSPT_Reference_Run.md`.
  - Updated `docs/results/Phase1_V4_PARITY001_Seed3_16M_TerminalSPT_Reference_Run.md` status to `SUPERSEDED FROZEN REFERENCE BENCHMARK`.
  - Updated `README.md`, `docs/evaluation.md`, `docs/training.md`, `docs/reproducibility.md`, `docs/maps.md`, `docs/rewards.md`, `docs/human-benchmark.md`, and `tools/polytopia_map_converter/README.md` to reference the v5 6,424-d contract and current frozen reference benchmark.

### Rationale
- Freezing the Phase 1 v5 PARITY002 16M model establishes the new durable, reproducible reference benchmark (20.17 test argmax SPT) for subsequent Phase 1 optimization, confirming that full Human–AI Information Parity representation supports strong macroeconomic growth and competitive held-out generalization across identical fixed map pools.

## [Phase1-PARITY_002_3_No_Home_City_Parity_Fix-046] - (2026-08-27)

### Scope
- Fixed unit home-city encoding semantics to legitimately support `cityID == -1` (extra units belonging directly to the tribe, such as ruin-spawned SuperUnits) without raising `ObservationContractError`.
- **Key Fixes & Audit Reconciliations:**
  1. **Unit Home-City Semantic Contract Fix (`STATE-UNIT-003`):** Updated `TribesGymWrapper._dict_to_array()` so that visible owned units with `cityID == -1` leave all 9 `unit_home_city_slot_*` channels `0.0` at the unit position. Continued strict fail-closed enforcement for unmapped positive/non--1 city IDs.
  2. **Unit HP Parity Audit Correction (`STATE-UNIT-002`):** Corrected `docs/Human_Information_Parity_Audit.md` to classify unit HP as `PARITY` via deterministic derivation from the visible unit type plus static engine rules (`TribesConfig` max HP: 10, 15, 40) under Phase-1 no-combat invariants, replacing the outdated 10/10 invariant claim.
  3. **Regression Testing:** Added explicit unit and engine-level regression tests for legitimate no-home-city units, normal city-supported units, unmapped city IDs, and fog defense.

## [Phase1-PARITY_002_2_Final_Contract_Verification-045] - (2026-08-26)

### Scope
- Completed **`PARITY-002.2 — Final Contract Verification`**, finalizing and freezing `v5_human_information_parity` with 6,424 observation dimensions and 47 legal action feature dimensions.
- **Key Enhancements & Cleanups:**
  1. **Documented Building Order:** Corrected `SUPPORTED_BUILDINGS` lists across all docs (`docs/observations.md`, `CHANGELOG.md`) to authoritative order keys 0..18 (`PORT`, `MINE`, `FORGE`, `FARM`, `WINDMILL`, `CUSTOMS_HOUSE`, `LUMBER_HUT`, `SAWMILL`, `TEMPLE`, `WATER_TEMPLE`, `FOREST_TEMPLE`, `MOUNTAIN_TEMPLE`, `ALTAR_OF_PEACE`, `EMPERORS_TOMB`, `EYE_OF_GOD`, `GATE_OF_POWER`, `GRAND_BAZAR`, `PARK_OF_FORTUNE`, `TOWER_OF_WISDOM`).
  2. **Audit City Slot Descriptions:** Removed `/7`, `/8`, `/15` normalization claims from `docs/Human_Information_Parity_Audit.md` to accurately document unclipped raw floats.
  3. **Live Dynamic Research Tech Cost Scaling Integration Test:** Implemented live multi-city engine test establishing that Java `computeActionStarCost` scales dynamic research costs ($4 + \text{tier} \times N_{\text{cities}}$) across 1-city vs 2-city states on identical technologies (`ORGANIZATION`, `FORESTRY`) matching `TECHNOLOGY.getCost(numCities, techTree)` and policy action feature index 42. Verified static costs for SPAWN, BUILD, RESOURCE_GATHERING, and GROW_FOREST.
  4. **Fast Feature Vector Builder Hardening:** Populated features 42..46 (`star_cost`, `src_x/max_x`, `src_y/max_y`, `target_x/max_x`, `target_y/max_y`) in `_compute_legal_action_feature_vector_cached`.
  5. **Unit Turn Status Legality Signal Parity:** Tested controlled engine state comparisons verifying that `FRESH` status enables `MOVE` actions while `MOVED` status disables them.
  6. **Unit Home-City Fail Closed:** Enforced that visible owned units with unmapped `cityID` raise `ObservationContractError`.
  7. **Coordinate Normalization Documentation:** Documented abstract contract formulas `x_norm = x / (width - 1)` and `y_norm = y / (height - 1)` in `docs/actions.md`.
  8. **Import Hygiene:** Added `Sequence` to `from typing import ...` in `environment_contract.py`.

## [Phase1-PARITY_002_1_Audit_Reconciliation_and_Strict_Closure-044] - (2026-08-26)

### Scope
- Executed **`PARITY-002.1 — Audit Reconciliation & Strict Closure Review`**, completing strict audit reconciliation, interface hardening, and deficit closure for `v5_human_information_parity`.
- **Key Enhancements & Corrections:**
  1. **Unit Home-City Association Channels (`STATE-UNIT-003`):** Implemented 9 binary spatial channels (`unit_home_city_slot_0..8`, $9 \times 121 = 1,089$ floats) mapping visible owned units directly to the deterministic city slot index of their supporting city. Resolved multi-city ambiguity without exposing raw actor IDs.
  2. **Observation Layout Math & Dimension Update:** Updated `ObservationLayout` for the 11×11 corpus to **6,424 total floats** (52 spatial channels × 121 tiles = 6,292 + 132 scalar/city features).
  3. **Authoritative Java Enum Vocabulary Matching:** Replaced `MONUMENT` with `ALTAR_OF_PEACE` in building vocabularies across documentation, matching Java `Types.java:BUILDING` 1:1. Hardened unit tests to verify exact counts (`len == 19, 12, 24`), enum order, and key equality.
  4. **Dynamic Star Cost Integration Testing:** Added live engine tests asserting that Java `computeActionStarCost` calculates exact dynamic tech costs ($4 + \text{tier} \times N_{\text{cities}}$) and static unit/building/gathering costs.
  5. **Spatial Action Coordinate Normalization:** Formally tested normalized source `(src_x / 10.0, src_y / 10.0)` and destination `(target_x / 10.0, target_y / 10.0)` coordinates across all 9 spatial action families (`MOVE`, `CAPTURE`, `EXAMINE`, `SPAWN`, `RESOURCE_GATHERING`, `CLEAR_FOREST`, `GROW_FOREST`, `LEVEL_UP`, `BUILD`).
  6. **Unit Turn Status Legality Signal Parity:** Empirically verified that sequential step execution transitions units from `FRESH` to `MOVED`/`FINISHED` and that `MoveFactory` generates zero `MOVE` actions for moved units, providing complete legality signal parity.
  7. **Comprehensive Audit Reconciliations:** Fully reconciled `docs/Human_Information_Parity_Audit.md` across all sections, establishing that Phase-1 Human Information Parity is completely closed and deficit-free.

## [Phase1-PARITY_002_Human_Information_Parity-043] - (2026-08-26)

### Scope
- Implemented **`PARITY-002 — Phase-1 Human Information Parity`**, closing all confirmed Phase-1 information and representation disparities identified in the Human–AI Information Parity Audit.
- Defined the Phase-1 environment contract:
  - `PHASE1_ENVIRONMENT_VERSION = "v5_human_information_parity"`
  - Legal action feature version: `LEGAL_ACTION_FEATURE_VERSION = "v1_4_parity_spatial_and_cost"` (47 dimensions)
  - Legal action star cost scale constant: `ACTION_STAR_COST_SCALE = 50.0`
- **Disparities Resolved:**
  1. `STATE-MAP-001` (Building Placement & Types): Added 19 categorical binary spatial channels in `SUPPORTED_BUILDINGS` order (`PORT`, `MINE`, `FORGE`, `FARM`, `WINDMILL`, `CUSTOMS_HOUSE`, `LUMBER_HUT`, `SAWMILL`, `TEMPLE`, `WATER_TEMPLE`, `FOREST_TEMPLE`, `MOUNTAIN_TEMPLE`, `ALTAR_OF_PEACE`, `EMPERORS_TOMB`, `EYE_OF_GOD`, `GATE_OF_POWER`, `GRAND_BAZAR`, `PARK_OF_FORTUNE`, `TOWER_OF_WISDOM`).
  2. `STATE-MAP-002` (Road Grid): Added binary road plane from Java `Board.isRoad(x, y)` on POV state.
  3. `STATE-MAP-003` (Capital Identity): Added `city_is_capital` boolean to city slot feature index 9 (expanding slot feature dimension to 10 and city block to 90 values).
  4. `FEAT-MISS-001` (Action Star Cost): Exposed authoritative Java `star_cost` in action feature index 42 as `action_star_cost_norm` (`star_cost / 50.0`).
  5. `STATE-TECH-001` (Full 24-Tech Researched Vector): Added 24 binary researched flags in `TECHNOLOGY_ORDER` order.
  6. `STATE-ID-001` (Eliminate Raw Actor IDs): Completely removed raw continuous actor ID floats (`unitID`, `cityID`, `actorIDcounter`) from the observation vector; policy observation is 100% actor-ID invariant.
  7. `STATE-UNIT-001` (Categorical Unit Types): Replaced unit presence with 12 categorical binary spatial channels matching `SUPPORTED_UNIT_TYPES` (`WARRIOR`, `RIDER`, `DEFENDER`, `SWORDMAN`, `ARCHER`, `CATAPULT`, `KNIGHT`, `MIND_BENDER`, `BOAT`, `SHIP`, `BATTLESHIP`, `SUPERUNIT`).
  8. `FEAT-SPAT-001` (Action Spatial Coordinates): Exposed normalized source and destination coordinates in action feature indices 43..46 across all spatial action families.
- **Architectural & Safety Hardening:**
  - Applied defense-in-depth explicit Python fog mask (`fog_mask = (terrain == 7)`) across all 43 spatial channels.
  - Implemented strict deterministic city territory mapping asserting every visible territory tile corresponds to a deterministic city slot; unmatched territory raises `ObservationContractError`.
  - Added cross-language contract tests validating 1:1 match between Java `Types.java` enums/ordinals and Python contract vocabularies.
  - Enforced clean rejection of historical v3 (505 dims) and v4 (586 dims) checkpoints with `CheckpointCompatibilityError`.
  - Updated Human Benchmark presentation layer (`tools/human_policy_interface.py`, `HUMAN_INTERFACE_VERSION = "v5_human_information_parity"`) to decode the 5,335-dim observation and display 47-dim action feature annotations.
- **Validation & Test Coverage:**
  - Authored comprehensive test suite `pol_env/Tribes/py/tests/test_parity_002_human_information_parity.py` (10 tests covering all core invariants, cross-language vocabularies, actor ID invariance, fog defense-in-depth, strict territory mapping, star cost, and spatial action coordinates).
  - Validated full training map pool (5,000 maps tested with 0 contract failures).
  - Validated live human benchmark parity (`tools/validate_human_benchmark_parity.py`).
  - Ran full test suite across `pol_env/Tribes/py/tests` (42 tests) and `tools/tests` (52 tests) with 100% pass rate.

### Rationale
- Completes the milestone for full Human–AI Information Parity in the Phase-1 environment, ensuring that the PPO policy and human players have identical perceptual access to all map structures, road infrastructure, tech tree state, unit compositions, and action costs before initiating Phase-1 retraining.

## [Phase1-V4_PARITY001_Seed3_16M_TerminalSPT_Reference_Run_and_Freeze-042] - (2026-08-26)

### Scope
- Completed, evaluated, and froze the **Phase 1 v4 PARITY001 Seed3 16M Terminal-SPT** training run as the active **CURRENT FROZEN REFERENCE BENCHMARK** for ongoing PolyVision Phase 1 development.
- **Canonical Checkpoint & Provenance:**
  - Checkpoint: `runs/Tribes-v0__Phase1-Scientific-Train-V4-PARITY001-Seed3-TerminalSPT__3__1787705342/model_checkpoint_16000000.cleanrl_model`
  - Checkpoint SHA-256: `bda59c9eb4603734c3ed599922174890c5b5a1d4a4fad3fd998c289dd3f53574` (16,754,668 bytes)
  - Sidecar: `model_checkpoint_16000000.cleanrl_model.action_interface.json` (SHA-256: `b490bcaf686394d8ee0050a05b10a708ad2f1b8726eca11593036bc265f6d752`, 716 bytes)
  - Duplicate final model: `Phase1-Scientific-Train-V4-PARITY001-Seed3-TerminalSPT.cleanrl_model` (SHA-256: `26932969a0839773804104055d7dc31d29a9ffa1e7179e9db0ec9c5646440f6a`, 16,755,521 bytes)
  - Training commit: `88af310c2a73e23f1a8e0d80d07cbd0e2ecb2bad` (clean working tree during training)
  - Environment contract: `v4_exact_per_city_state` (586-dimensional observation)
  - Opening version: `v2_guaranteed_two_unit`
  - Action space: 63,913 global IDs, 256 legal slots, 42-d action features (`v1_3_move_focus_plus_semantic_econ`, fingerprint `c849a4abf7b0bee073ccc56b63ae65917ea30e77068ad648c472130693dfe6e4`)
  - Reward: Terminal-SPT ($w_{\text{base}}=1.0, w_{>10}=2.0, w_{>15}=3.0$) + step shaping
- **W&B Runs-Table Telemetry Archival & Diagnostics:**
  - Archived raw W&B runs-table export `outputs/training/phase1_v4_parity001_seed3_16m_terminal_spt_wandb.csv` (SHA-256: `7e2d29ed77f6efc18db51a2783e7911883ad3b0fb727fba3487322bea3861d7b`).
  - Generated structured provenance summary `outputs/training/phase1_v4_parity001_seed3_16m_terminal_spt_summary.json` recording run-level configuration and summary metrics from the runs-table export (throughput 363 SPS, 12.28 h runtime, final recorded value loss 71.002, policy entropy 0.935, explained variance 0.694, policy loss metric $\approx 5.96 \times 10^{-9}$, and rollout summary metrics).
- **Canonical Validation Evaluation:**
  - Evaluated on 250 held-out validation maps (3,000 episodes total, `outputs/evaluations/20260826_phase1_v4_parity001_seed3_16m_terminal_spt_validation_canonical`):
    - PPO argmax: Mean 19.78 Turn-10 SPT (95% CI [19.30, 20.26]), Median 20.00
    - PPO sampled: Mean 19.47 Turn-10 SPT (95% CI [19.16, 19.79]), Median 19.40
    - Visible greedy: Mean 7.93 Turn-10 SPT (95% CI [7.78, 8.09]), Median 8.00
    - Random legal: Mean 6.67 Turn-10 SPT (95% CI [6.58, 6.75]), Median 6.60
    - Paired comparisons: PPO argmax beat visible greedy on 250/250 maps (250 W / 0 T / 0 L, +11.85 SPT mean difference).
- **Canonical Fixed Held-Out Test Evaluation:**
  - Evaluated on 250 fixed held-out test maps (`outputs/evaluations/20260826_phase1_v4_parity001_seed3_16m_terminal_spt_pristine_test`):
    - PPO argmax: Mean 19.78 Turn-10 SPT (95% CI [19.30, 20.25]), Median 20.00
    - PPO sampled: Mean 19.26 Turn-10 SPT (95% CI [18.92, 19.58]), Median 19.40
    - Visible greedy: Mean 7.96 Turn-10 SPT (95% CI [7.82, 8.10]), Median 8.00
    - Random legal: Mean 6.70 Turn-10 SPT (95% CI [6.62, 6.79]), Median 6.60
    - Paired comparisons: PPO argmax beat visible greedy on 250/250 maps (250 W / 0 T / 0 L, +11.82 SPT mean difference).
- **v3 $\rightarrow$ v4 Paired Comparison & Behavioral Analysis:**
  - Created machine-readable comparison artifacts `outputs/comparisons/phase1_v3_terminal_spt_vs_v4_parity001.json` and `.csv`.
  - On the fixed held-out test pool, deterministic PPO argmax achieved +0.432 mean paired Δ SPT over the v3 reference (95% CI [+0.004, +0.840], median +1.000, 128 W / 37 T / 85 L).
  - Generalization flatness: Validation-to-test shift for argmax was $-0.008$ SPT in v4 (compared to $-0.528$ in v3).
  - Secondary diagnostics: Sawmill construction under deterministic argmax rose from 0.04 to 3.31 per map on test; Forestry adoption reached 100.0% (250/250 maps).
- **Artifact Manifests & Documentation:**
  - Generated SHA-256 `manifest.json` for validation and test evaluation directories.
  - Created authoritative run card `docs/results/Phase1_V4_PARITY001_Seed3_16M_TerminalSPT_Reference_Run.md`.
  - Updated `docs/results/Phase1_V3_Seed3_16M_TerminalSPT_Reference_Run.md` status to `SUPERSEDED FROZEN REFERENCE BENCHMARK` while preserving historical validity.
  - Updated `README.md`, `docs/evaluation.md`, `docs/training.md`, `docs/reproducibility.md`, `docs/maps.md`, and `docs/rewards.md` to reference the v4 586-d contract and current frozen reference benchmark.

### Rationale
- Freezing the Phase 1 v4 PARITY001 16M model establishes the new durable, reproducible reference benchmark (19.78 test argmax SPT) for subsequent Phase 1 optimization, confirming that exact per-city state representation supports strong economic development (including Sawmill infrastructure) and flat held-out generalization across identical fixed map pools.

## [Phase1-PARITY_001_Exact_Per_City_State-041] - (2026-08-25)

### Scope
- Implemented `PARITY-001 — Exact Per-City State`, resolving `STATE-CITY-001`, `STATE-CITY-002`, `STATE-CITY-003`, and `STATE-CITY-004` from the Human–AI Information Parity Audit.
- Expanded the 11×11 Phase-1 observation space from 505 to 586 dimensions ($505 + 9 \times 9 = 586$) by appending a fixed 9-slot exact per-city state block (`MAX_OWNED_CITIES = 9`, `CITY_SLOT_FEATURE_DIM = 9`).
- Exclusively extracted owned cities from the fog-respecting POV observation JSON (`obs_dict["city"]` where `tribeID == controlled_tribe_id`).
- Implemented deterministic spatial sorting by $(x, y)$ ascending (`key=lambda c: (c.x, c.y)`), completely eliminating raw engine actor IDs and chronology leakage from the representation.
- Preserved exact, unclipped numeric quantities for small integer city primitives:
  - `city_present`: `1.0` if city exists, `0.0` for empty slot
  - `city_x`, `city_y`: Normalized by board geometry $(W-1, H-1)$
  - `city_level`, `city_population`, `city_population_need`, `city_production`, `city_supported_unit_count`, `city_unit_capacity`: Exact float values
  - Empty slots: All 9 features zero-padded (`0.0`)
- Defined `ObservationContractError(RuntimeError)` and ensured wrapper initialization re-raises it alongside `MapGeometryError` to prevent silent fallback to `(1000,)` placeholder shapes on contract violations.
- Bumped environment version to `PHASE1_ENVIRONMENT_VERSION = "v4_exact_per_city_state"`.
- Enforced clean rejection of historical 505-dimensional checkpoints (`v3_corrected_turn_economy`) with `CheckpointCompatibilityError`.
- Updated Human Benchmark presentation interface (`tools/human_policy_interface.py`, `HUMAN_INTERFACE_VERSION = "v4_exact_city_terminal"`) to decode exact owned cities from the policy observation and display canonical unnormalized city records.
- Added comprehensive unit test suite in `pol_env/Tribes/py/tests/test_parity_001_city_state.py` covering roundtrip decoding, multi-city distinguishability, spatial sorting, actor-ID independence, zero padding, overflow error handling, POV ownership filtering, 586-dim observation contract, and checkpoint compatibility rejection.

### Rationale
- Closes the highest-priority Phase-1 information parity gap by giving the policy exact per-city visibility matching what human players observe on the board and status cards, without modifying rewards, curriculum, action spaces, or PPO hyperparameters.

## [Phase1-Human_AI_Information_Parity_Audit-040] - (2026-08-25)

### Scope
- Finalized and authored the authoritative Baseline Human–AI Information Parity Audit (`docs/Human_Information_Parity_Audit.md`, Version `1.0.0`) establishing normative specifications for future parity implementations.
- Audited the full information pipeline across game state (505-dim observation vector), legal-action generation and Phase-1 tactical filtering, legal-action features (42-dim vector across P0–P3 hierarchy), and public game knowledge.
- Sourced and cited commercial/official Polytopia human-interface evidence (`polytopia.io`, Official Manual, Community Wiki) across all human-visible claims.
- Corrected the authoritative city unit-capacity rule to $\text{Capacity} = \text{Level} + 1$ based on `City.canAddUnit()` (`unitsID.size() < (level + 1)`).
- Separated engine state availability from fog-respecting Java POV JSON serialization (`PythonEnv.java`) and whole-policy visibility (state + action identity + action features).
- Added a comprehensive Whole-Policy Cross-Layer Reconciliation matrix and policy provenance taxonomy (`H0`, `H1`, `H2`, `T`, `P`).
- Restructured classification taxonomy to enforce strict single primary classifications with modular secondary descriptive flags (`INDIRECT_LEGALITY_SIGNAL`, `CROSS_LAYER_PARTIAL`, etc.).
- Formulated the core Human-Interface Equivalence Invariant for no-privilege verification.
- Replaced implementation-prescriptive language with architecture-neutral parity requirements.
- Documented Phase-1 prioritzed retraining roadmap and open design decisions without modifying environment behavior, neural architecture, rewards, or frozen model weights.

## [Phase1-Defaults_TerminalSPT_and_LegalFeatures_Promotion-039] - (2026-08-25)

### Scope
- Promoted Terminal-SPT reward shaping to become a core default reward term in `TribesGymWrapper` (`TERMINAL_SPT_REWARD_ENABLED_DEFAULT = True`).
- Promoted `legal_features` to become the default PPO actor mode in `py_rl/cleanrl/cleanrl/ppo.py` (`actor_mode = "legal_features"` in `Args` and `Agent.__init__`).
- Preserved full backward compatibility for `legal_only` and `dense_debug` actor modes as explicit CLI/adapter arguments.
- Preserved full configurability and explicit environment variable override (`POLYVISION_TERMINAL_SPT_REWARD_ENABLED=0`) to disable Terminal-SPT for controlled ablations and backward comparisons.
- Enforced authoritative checkpoint metadata loading across all evaluators and diagnostic tools (older `legal_only` checkpoints load as `legal_only`; the frozen Terminal-SPT reference checkpoint loads as `legal_features`).
- Preserved frozen checkpoint weights, sidecars, and canonical evaluation artifacts without alteration.
- Added comprehensive regression tests in `tools/tests/test_phase1_defaults_and_compatibility.py`.

### Rationale
- Following the empirical validation of the Phase 1 v3 Seed3 16M Terminal-SPT reference experiment (+2.46 test argmax SPT, 99.2% Forestry adoption), Terminal-SPT shaping and 42-dimensional semantic action features define the standard Phase-1 optimization configuration going forward.
- Promoting these defaults establishes a single coherent default story across the codebase while preserving explicit overrides for controlled ablations.

## [Phase1-V3_Seed3_16M_TerminalSPT_Reference_Run_and_Freeze-038] - (2026-08-25)

### Scope
- Finalized and froze the completed PolyVision Phase 1 v3 Seed3 16M Terminal-SPT training run (`model_checkpoint_16000000.cleanrl_model`, SHA-256 `853bc4b1d60cf114a715da0ae7a253af357cfded78f5ef9cc7422182b976889a`) as the active CURRENT PHASE-1 REFERENCE BENCHMARK.
- Preserved historical validity of the previous reference run (`Phase1-Scientific-Train-V3-Seed3.cleanrl_model`) and its behavioral failure analysis.
- Created the authoritative run card `docs/results/Phase1_V3_Seed3_16M_TerminalSPT_Reference_Run.md`.
- Updated repository documentation (`README.md`, `docs/evaluation.md`, `docs/rewards.md`, `docs/training.md`, `docs/reproducibility.md`, and previous run card) with complete provenance, metric verifications, and single-seed context without modifying environment code, rewards, PPO, or model weights.

### Rationale
- The Terminal-SPT reward formulation was introduced to address the delayed economic credit assignment failure identified in the historical reference model (0.0% deterministic Forestry adoption).
- Canonical validation (250 maps, 3,000 episodes) and pristine-test evaluation (250 maps, 3,000 episodes) demonstrated substantial performance gains (+2.46 test argmax SPT improvement over the previous reference) and resolved the deterministic tech adoption bottleneck (99.2% Forestry adoption).
- Freezing this run establishes a new, durable, reproducible reference benchmark (19.34 test argmax SPT) for ongoing Phase 1 optimization.

### Key Results
- **Validation (250 maps, 3,000 episodes):**
  - PPO argmax: Mean 19.87 Turn-10 SPT (95% CI [19.46, 20.29]), Median 20.00
  - PPO sampled: Mean 19.53 Turn-10 SPT (95% CI [19.25, 19.82]), Median 19.60
  - Visible greedy: Mean 7.93 Turn-10 SPT (95% CI [7.78, 8.09]), Median 8.00
  - Random legal: Mean 6.67 Turn-10 SPT (95% CI [6.58, 6.75]), Median 6.60
  - Paired comparisons: PPO argmax vs visible greedy 250 W / 0 T / 0 L (+11.94 SPT); PPO sampled vs random legal 250 W / 0 T / 0 L (+12.86 SPT); PPO argmax vs random legal 250 W / 0 T / 0 L (+13.20 SPT).
- **Pristine Test (250 maps, 3,000 episodes):**
  - PPO argmax: Mean 19.34 Turn-10 SPT (95% CI [18.95, 19.75]), Median 19.00
  - PPO sampled: Mean 18.96 Turn-10 SPT (95% CI [18.64, 19.27]), Median 19.00
  - Visible greedy: Mean 7.96 Turn-10 SPT (95% CI [7.82, 8.10]), Median 8.00
  - Random legal: Mean 6.70 Turn-10 SPT (95% CI [6.62, 6.79]), Median 6.60
  - Paired comparisons: PPO argmax vs visible greedy 250 W / 0 T / 0 L (+11.39 SPT); PPO sampled vs random legal 250 W / 0 T / 0 L (+12.25 SPT); PPO argmax vs random legal 250 W / 0 T / 0 L (+12.64 SPT).
- **Generalization:**
  - Validation-to-test drop: $-0.53$ SPT for argmax, $-0.58$ SPT for sampled.

### Implemented
- Created `docs/results/Phase1_V3_Seed3_16M_TerminalSPT_Reference_Run.md` with complete provenance, training hyperparameters, exact Terminal-SPT reward weights ($w_{\text{base}}=1.0, w_{>10}=2.0, w_{>15}=3.0$), validation and test metrics, paired analysis, and secondary diagnostic distributions.
- Updated `docs/results/Phase1_V3_Seed3_16M_Reference_Run.md` with a superseded notice and cross-reference to the new reference run.
- Updated `docs/results/Phase1_V3_Seed3_16M_Behavioral_Failure_Analysis.md` with a notice confirming its scope applies to the historical non-terminal reference model.
- Updated `docs/evaluation.md` setting the Terminal-SPT run as active reference, preserving previous reference results in a dedicated historical section.
- Updated `docs/rewards.md` documenting the Terminal-SPT formulation, exact weights, distinguishing training reward from evaluation metrics, and providing single-seed context.
- Updated `docs/training.md` documenting the Terminal-SPT 16M training run specifications and launch command.
- Updated `docs/reproducibility.md` updating the active frozen reference provenance table.
- Updated `README.md` to feature the new active reference benchmark (19.34 test argmax SPT, 19.87 validation).

## [Phase1-V3_Seed3_16M_Behavioral_Failure_Analysis_and_Verification-037] - (2026-08-24)

### Scope
- Completed and documented the comprehensive behavioral failure analysis and empirical hypothesis audit for the frozen reference run `Phase1-Scientific-Train-V3-Seed3.cleanrl_model` (16,000,000 steps, Seed 3).
- Resolved the apparent metric discrepancy between 0% argmax Forestry adoption and 0.076 mean lumber huts built through environment semantics and instrumentation auditing.
- Performed descriptive split-episode and within-map paired replicate analyses across all 1,250 canonical validation sampled episodes.
- Executed a focused, hypothesis-driven diagnostic evaluation of the frozen 4,000,000-step checkpoint (`model_checkpoint_4000000.cleanrl_model`) on all 250 validation maps, refuting the catastrophic-forgetting hypothesis.
- Systematically audited and classified all failure hypotheses (Verified, Supported but not causal, Speculative, Contradicted) and refined architectural representations and causal framing.
- Created the authoritative analysis document `docs/results/Phase1_V3_Seed3_16M_Behavioral_Failure_Analysis.md` and updated repository documentation and provenance indices without modifying environment code, rewards, features, hyperparameters, models, maps, or split definitions, and without accessing the test pool.

### Rationale
- Before designing future algorithmic or reward interventions, behavioral failure diagnoses must be verified against ground-truth episode data, game-engine mechanics, and checkpoint states to prevent implementing fixes based on incorrect assumptions.
- Rigorous investigation revealed that deterministic PPO exhibited 0.0% explicit Forestry research at both 4M and 16M steps, demonstrating that Forestry was never an established argmax strategy; earlier telemetry observations reflected stochastic sampling over a sub-threshold logit tail (~15–25% probability mass) during exploratory rollouts with active policy entropy.
- Auditing the Java engine and Python wrapper proved that the 0.076 mean lumber huts in argmax occurred entirely on 2 maps where Ruin `EXAMINE` actions granted random research bonuses, unlocking Forestry directly in Java's `GameState` while Python's `RESEARCH_TECH` action tracker recorded `forestry_researched = 0`. This is an instrumentation scope nuance, not an environment contradiction.
- Within-map analysis confirms that stochastic rollouts adopting Forestry achieve higher SPT (+2.533 paired mean difference across 237 eligible maps), supporting the hypothesis that delayed economic tech is a key performance bottleneck while maintaining proper distinction between correlation and causation.

### Implemented
- Created and finalized `docs/results/Phase1_V3_Seed3_16M_Behavioral_Failure_Analysis.md` detailing:
  - Executive summary with verified empirical findings.
  - Stratified performance comparisons, trajectory audits, and counterfactual logit extractions.
  - Complete ruin-granted Forestry instrumentation discovery and step-by-step traces on `map_001171.csv` and `map_001676.csv`.
  - Sampled PPO Forestry split and within-map paired analysis across 237 eligible maps (184 W / 3 T / 50 L).
  - 4M diagnostic validation evaluation results (17.088 mean SPT, 0.0% Forestry, 0.048 lumber huts).
  - Systematic claim classification table and revised confidence in diagnosed bottlenecks.
  - Open research questions requiring future controlled empirical ablation.
- Updated `docs/results/Phase1_V3_Seed3_16M_Reference_Run.md` with a link and summary of the completed behavioral failure analysis.
- Updated `README.md` documentation index to include the behavioral failure analysis.
- Updated `docs/evaluation.md` documenting the focused 4M diagnostic validation-only evaluation and its explicit role in hypothesis testing (not checkpoint selection or test-pool access).
- Updated `docs/training.md` with a retrospective note on training telemetry vs deterministic argmax convergence.
- Updated `docs/rewards.md` with a research-status note regarding ongoing investigation of reward shaping and delayed economic credit assignment.
- Updated `docs/reproducibility.md` to record the 4M diagnostic validation evaluation artifact (`outputs/evaluations/20260824_phase1_v3_seed3_4m_validation_argmax`).

### Validation
- **Task 1 (Forestry / Lumber-Hut Consistency):**
  - Argmax explicit Forestry adoption: exactly 0 / 250 (0.0%).
  * Argmax maps with $\ge 1$ lumber hut: exactly 2 / 250 (0.80%): `map_001171.csv` (7 huts) and `map_001676.csv` (12 huts); total 19 huts (mean 0.0760).
  * Root cause traced to `ExamineCommand.java` granting `FORESTRY` via `EXAMINE` actions; Python `_update_economy_counters_from_action` only listens for `RESEARCH_TECH`, preserving original historical metric semantics.
- **Task 2 (Sampled PPO Forestry Outcomes):**
  * Evaluated on all 1,250 canonical validation episodes:
    - With Forestry researched ($N=583$): Mean SPT = 18.806 (median 19.000), mean cities = 4.774, mean units = 12.878, mean stars = 26.762, mean lumber huts = 10.364, mean Forestry turn = 6.276 (median 6.0, min 2, max 10).
    - Without Forestry researched ($N=667$): Mean SPT = 16.736 (median 17.000), mean cities = 5.147, mean units = 12.649, mean stars = 28.142, mean lumber huts = 0.067.
    - Raw aggregate difference: +2.070 SPT.
  * Within-map paired replicate analysis (237 eligible maps with both Forestry and non-Forestry replicates):
    - Mean paired difference: +2.533 SPT (median +2.500 SPT).
    - Win / Tie / Loss record: 184 Wins (77.6%) / 3 Ties (1.3%) / 50 Losses (21.1%).
    - Distribution: $>+4.0$: 74 (31.2%), $+2.0\text{ to }+4.0$: 50 (21.1%), $0.0\text{ to }+2.0$: 60 (25.3%), ties: 3 (1.3%), $-2.0\text{ to }0.0$: 34 (14.3%), $-4.0\text{ to }-2.0$: 13 (5.5%), $<-4.0$: 3 (1.3%).
    - Explicitly documented as descriptive / associational, not causal.
  * Large improvement maps audit: Top sampled-advantage maps (`map_004817.csv` +8.60, `map_005425.csv` +8.60, `map_002016.csv` +6.00) strongly coincide with stochastic Forestry adoption and lumber hut construction.
- **Task 3 (4M Checkpoint Validation Evaluation):**
  * Checkpoint `runs/Tribes-v0__Phase1-Scientific-Train-V3-Seed3__3__1787526811/model_checkpoint_4000000.cleanrl_model` evaluated on 250 validation maps (deterministic argmax, 1 rep/map, seed 42):
    - Mean SPT = 17.088 (95% CI [16.64, 17.54], median 17.000).
    - Explicit Forestry adoption = 0 / 250 (0.0%).
    - Mean lumber huts = 0.048 (12 huts on 1 ruin-granted map).
    - Mean final stars = 40.796, mean final units = 13.808, mean final cities = 5.184.
    - Directly compared to 16M argmax (17.180 mean SPT, 0/250 Forestry, 41.060 stars, 13.800 units, 5.160 cities), contradicting the catastrophic forgetting claim.
- **Task 4 (Systematic Claim Classification):**
  * Classified all claims: VERIFIED (0% argmax Forestry, ruin explanation, sampled superiority, 4M argmax 0% Forestry), SUPPORTED BUT NOT CAUSAL (Forestry economic headroom, reward discount barrier, fog/village competition, redundant warrior spawns, state-action interaction representation difficulty), SPECULATIVE (reward shaping as sole root cause, precise expected upsides), CONTRADICTED (catastrophic forgetting of Forestry).
- **Safety & Contract Integrity:**
  * Zero test-pool maps evaluated or inspected (strictly confined to development validation pool).
  * No model selection or checkpoint ranking performed from the 4M diagnostic run.
  * Zero code, model, map, reward, observation, or feature files modified.

## [Phase1-V3_Seed3_16M_Reference_Run_Freeze-036] - (2026-08-24)


### Scope
- Documented and froze the completed PolyVision Phase 1 v3 Seed3 16M reference run (`Phase1-Scientific-Train-V3-Seed3.cleanrl_model`), establishing the frozen reference benchmark for ongoing Phase 1 optimization.
- Recorded canonical validation (3,000 episodes on 250 held-out validation maps), canonical pristine test (3,000 episodes on 250 pristine test maps), and human benchmark agent evaluation (17 maps) along with limited human attempt data.
- Created the authoritative run card `docs/results/Phase1_V3_Seed3_16M_Reference_Run.md` and updated repository documentation and provenance indices without modifying code, models, maps, or evaluation outputs.

### Rationale
- Following environment corrections in v3 (`v3_corrected_turn_economy` with accumulating star balance and Drylands Fishing masking) and throughput optimizations, a 16M timestep scientific run (Seed 3) was completed.
- Scientific integrity requires freezing the reference checkpoint, sidecar, and evaluation protocol before running pristine test evaluation, and documenting provenance (commit SHA, model SHA, sidecar SHA, split hashes, evaluation directories) completely.
- Phase 1 optimization remains active; freezing this run establishes a durable, reproducible reference benchmark (16.88 test argmax SPT) against which subsequent algorithmic, architectural, and hyperparameter improvements will be measured.
- The human benchmark comparison (1 completed attempt out of 17 on `map_004393.csv`: human 27 vs PPO 20) is documented explicitly as an illustrative $n=1$ anecdotal comparison rather than a generalized human-versus-agent capability claim.

### Implemented
- Created `docs/results/Phase1_V3_Seed3_16M_Reference_Run.md` detailing run provenance, training commands, frozen split hashes, canonical validation/test distributions, paired comparisons, and scientific interpretations.
- Updated `README.md` to feature the Phase 1 v3 Seed3 16M frozen reference benchmark prominently, reflect ongoing Phase 1 optimization, link the new run card, and preserve historical documentation.
- Updated `docs/evaluation.md` to record canonical validation (`outputs/evaluations/20260824_phase1_v3_seed3_16m_validation_canonical`) and pristine test (`outputs/evaluations/20260824_phase1_v3_seed3_16m_pristine_test`) results, note pre-test model freezing, and preserve prior methodology.
- Updated `docs/training.md` with the authoritative 16M Seed3 training command and configuration.
- Updated `docs/human-benchmark.md` with the 1/17 completed first attempt on `map_004393.csv` (human 27 vs PPO 20, $+7$ delta) and explicit $n=1$ caveat.
- Updated `docs/reproducibility.md` with complete provenance records for the frozen reference benchmark.

### Validation
- Verified exact numeric matching across all evaluation artifacts:
  - Canonical validation: PPO argmax mean 17.18 (95% CI [16.72, 17.66]), sampled 17.70 (95% CI [17.37, 18.03]), visible greedy 7.93, random legal 6.67. Paired: argmax vs greedy 249 W / 0 T / 1 L (+9.25 SPT).
  - Pristine test: PPO argmax mean 16.88 (95% CI [16.46, 17.31]), sampled 17.55 (95% CI [17.20, 17.89]), visible greedy 7.96, random legal 6.70. Paired: argmax vs greedy 250 W / 0 T / 0 L (+8.93 SPT). Validation $\rightarrow$ test deltas: argmax $-0.30$, sampled $-0.15$, greedy $+0.03$, random $+0.03$.
  - Human benchmark evaluation: PPO argmax 17-map mean 16.71 (95% CI [14.94, 18.47]); `map_004393.csv` human 27 vs PPO argmax 20 (+7 SPT).
- Verified SHA-256 hashes for model (`A6803CB00E08522819FDEB74BEDE8816CF131C1F28244C12D44F3EEFB9D2C234`) and sidecar (`0CE2B01464A47506C19BF5C34B4E39F294C992AEA0607AB3755F15D5E10DB736`).
- Verified split hashes for train (5000: `a99b309...`), validation (250: `a56e74c...`), test (250: `8a8e0f7...`), and human benchmark (17: `adbe5a7...`).
- Confirmed zero code, model, map, reward, environment, or evaluation files were modified.

## [Phase1-Py4J_Bridge_Throughput_Optimization-035] - (2026-08-23)

### Scope
- Implemented and validated two semantics-preserving Java/Py4J bridge throughput optimizations for Phase 1 pre-training:
  1. Defaulted to the batched legal-action JSON bridge (`POLYVISION_BATCH_LEGAL_ACTION_FETCH="1"`) with legacy fallback (`"0"`).
  2. Eliminated 4 redundant Py4J round trips per step (`self._env.isDone()`, `self._env.getScores()`, `self._env.getTick()`, and `self._env.getActiveTribeID()`) in `TribesGymEnv.step()` by deriving them fail-closed from the already-deserialized `obs` JSON payload (`POLYVISION_DERIVE_OBS_METADATA="1"`).
- Added fail-closed runtime contract validation for observation metadata and optional runtime assertion checking (`POLYVISION_OBS_METADATA_EQUIV_CHECK`).
- Created a dedicated Py4J metadata equivalence test suite (`tools/tests/test_py4j_metadata_equivalence.py`) auditing single-tribe and multi-tribe states.
- Created an action-rich transition equivalence validator (`tools/validate_transition_equivalence.py`) verifying all 18 transition invariants side-by-side across training maps.
- Created a deterministic SPS microbenchmarking tool (`tools/benchmark_bridge_throughput.py`) evaluating baseline vs batch-only vs fully optimized environment transitions/second on training maps.

### Rationale
- In the baseline path, `TribesGymEnv.list_actions()` fetched Java action strings individually across the Py4J gateway, incurring per-element bridge serialization overhead. In batch mode, Java packages all legal actions into a single JSON array string, eliminating per-element bridge round trips and accelerating Python-side action parsing by ~43x.
- In `TribesGymEnv.step()`, four separate Py4J bridge calls (`isDone()`, `getScores()`, `getTick()`, `getActiveTribeID()`) were issued immediately following `observationJson()`, even though `observationJsonFromState()` already serializes `gameIsOver`, `tick`, `activeTribeID`, and `tribes[*].score` from the identical game state.
- Auditing demonstrated that deriving these values directly from `obs` produces bitwise-identical results across both single-tribe and multi-tribe states while saving 4 network round trips per environment step.

### Implemented
- Updated `pol_env/Tribes/py/gym_env.py`:
  - Defaulted `POLYVISION_BATCH_LEGAL_ACTION_FETCH` to `"1"` (legacy fallback retained via `"0"`).
  - Defaulted `POLYVISION_DERIVE_OBS_METADATA` to `"1"` (legacy fallback retained via `"0"`).
  - Added `POLYVISION_OBS_METADATA_EQUIV_CHECK` for fail-closed assertion checking against direct Java calls.
  - Implemented strict, fail-closed extraction for `done`, `tick`, `active_tribe_id`, and `scores` in `step()`.
  - Updated SPS profiling breakdowns to record `obs_metadata_derive_s` and zeroed bridge call durations.
- Created `tools/tests/test_py4j_metadata_equivalence.py`:
  - Audits `isDone()`, `getTick()`, `getActiveTribeID()`, and `getScores()` against observation fields across single-tribe and multi-tribe maps.
- Created `tools/validate_transition_equivalence.py`:
  - Runs Legacy vs Optimized environments side-by-side on identical training maps and action sequences.
  - Verifies 18 invariant properties after every decision (flattened obs, recursive raw obs, reward, term/trunc, wrapper turn, Java tick, stars, SPT, city count, unit count, raw legal payload, global IDs, valid mask, padded global IDs, 42-d features, catalog fingerprint, Fishing filtering, info dict, global-to-raw index mapping).
- Created `tools/benchmark_bridge_throughput.py`:
  - Benchmarks A (Legacy), B (Batch only), and C (Batch + Derived Metadata) on training maps with deterministic seeds and profiling breakdowns.

### Validation
- `python -m unittest tools/tests/test_py4j_metadata_equivalence.py`: PASS (1,012 states tested: 930 single-tribe, 82 multi-tribe; 0 mismatches across all 4 getters).
- `python tools/validate_transition_equivalence.py --maps 15 --transitions-per-map 60`: PASS (840 decision states validated across 15 maps; 100% match on all 18 invariants; actions exercised: BUILD=9, CAPTURE=10, CLEAR_FOREST=18, END_TURN=128, EXAMINE=4, LEVEL_UP=31, MOVE=389, RESEARCH_TECH=85, RESOURCE_GATHERING=96, SPAWN=55, Turn-10 truncations=8).
- `python tools/benchmark_bridge_throughput.py --warmup 50 --transitions 1000 --reps 3`:
  - Configuration A (Baseline): 123.40 ± 5.19 env transitions/sec
  - Configuration B (Batch only): 122.96 ± 1.36 env transitions/sec
  - Configuration C (Fully Optimized): 134.71 ± 6.92 env transitions/sec (+9.16% speedup vs baseline, legal action parsing reduced from 1.38s to 0.03s, metadata bridge calls reduced from 0.49s to 0.00s).
- `python -m unittest discover tools/tests`: 42/42 tests passed.
- `python -m unittest discover pol_env/Tribes/py/tests`: 20/20 tests passed.
- `python tools/validate_human_benchmark_parity.py --maps 5 --states-per-map 10`: PASS.
- `python tools/diagnose_phase1_turn_economy.py`: PASS (all 9 turn transitions verified).
- `python tools/validate_environment_contract.py --expected-width 11 --expected-height 11 --max-maps 20`: PASS (20/20 maps verified).
- `python pol_env/Tribes/py/validate_action_interface.py`: PASS (10,000 decision states verified).

## [Phase1-V3_Turn_Economy_Drylands_Fishing_Mask_Pre_Training_Freeze-034] - (2026-08-23)

### Scope
- Corrected the single-tribe turn-economy bug in the Java game engine (`PythonEnv.java`), restoring monotonic Java tick progression (`gs.incTick()`), accurate turn initialization (`gs.initTurn()`), and authentic Polytopia star accumulation (`prev_stars + city_production`) across all turns.
- Introduced an environment contract version string (`PHASE1_ENVIRONMENT_VERSION = "v3_corrected_turn_economy"`) and enforced fail-closed checkpoint compatibility rejection for historical v2 checkpoints.
- Added a Drylands-specific policy action mask that automatically filters `RESEARCH FISHING` on `DRYLANDS` maps while strictly preserving the global action catalog size (63,913), stable action IDs, catalog fingerprint (`c849a4ab...`), and legal availability on non-Drylands map profiles (`LAKES`, `CONTINENTS`, etc.).
- Reconstructed and validated the Turn 2 handoff economy: scripted opening on Turns 0 and 1 yields exactly 7 stars (up from 5 in v2), 4.0 SPT, 1 city, 2 units, at Java tick 2.
- Created permanent regression diagnostics (`tools/diagnose_phase1_turn_economy.py`) and comprehensive unit/integration test suites (`tools/tests/test_v3_turn_economy_and_fishing_mask.py`).
- Executed the full 5,517-map opening audit (`audit_phase1_opening.py`), human/model parity validation, action-space capacity audit (max observed 63/256 slots), observation star normalization audit, and frozen pool hash verification.
- Established a complete Pre-Training Freeze state without running training, validation, or test evaluations.

### Rationale
- In Phase 1 v2 / Seed2, single-tribe solo play did not advance the internal Java `tick` (it remained frozen at 0). Consequently, `GameState.initTurn()` repeatedly executed `tribe.setStars(INITIAL_STARS)` (resetting stars to 5 on every turn) instead of `tribe.addStars(cityProduction)`, preventing agents from accumulating star balances across turns.
- In `PythonEnv.stepByIndex()`, calling `gs.incTick()`, clearing transient score-mode win flags (`active.setWinner(INCOMPLETE)`), resetting game over state (`gs.setGameIsOver(false)`), and executing `gs.initTurn(active)` ensures authentic economy accumulation where stars accumulate naturally with city production while unit states refresh once per turn.
- On Drylands maps, water tiles do not exist, making Fishing research useless in Phase 1. Masking Fishing at the policy layer on Drylands prevents exploratory waste without mutating the underlying 63,913 discrete action space or affecting other map profiles.
- With the corrected economy, Turn 2 handoff bank evaluates to 13 stars earned (5 initial + 4 from T1 + 4 from T2) minus 6 stars spent (2 Animal 1 + 2 Animal 2 + 2 Warrior 2) = 7 stars.

### Implemented
- Updated `pol_env/Tribes/src/core/game/PythonEnv.java`:
  - In `stepByIndex()`, added `gs.incTick()`, `gs.setGameIsOver(false)`, `active.setWinner(Types.RESULT.INCOMPLETE)`, `gs.invalidateComputedActions()`, `gs.initTurn(active)`, and `gs.computePlayerActions(active)` for solo continuation.
- Updated `pol_env/Tribes/py/register_env.py`:
  - Defined `PHASE1_ENVIRONMENT_VERSION = "v3_corrected_turn_economy"`.
  - Added `_resolve_map_profile()` and Drylands Fishing mask in `_filter_allowed_raw_indices()`.
  - Updated Turn 2 handoff verification to assert `stars == 7`.
  - Included `phase1_environment_version` and `map_type` in reset and step `info` dictionaries.
- Updated `pol_env/Tribes/py/environment_contract.py`:
  - Added `PHASE1_ENVIRONMENT_VERSION` and included it in `CHECKPOINT_REQUIRED_FIELDS` and `environment_compatibility_metadata()`.
- Updated `pol_env/Tribes/py/gym_env.py`:
  - Defaulted `POLYVISION_SOLO_NO_OPPONENT_MODE` to `"1"`.
- Updated `py_rl/cleanrl/cleanrl/ppo.py`:
  - Included `phase1_environment_version` in `action_interface_meta` and checkpoint sidecar metadata.
- Updated `tools/evaluate_phase1.py`:
  - Fixed test pool canonical metadata labeling so full 250-map test runs are labeled `canonical`.
- Created `tools/diagnose_phase1_turn_economy.py` and `tools/tests/test_v3_turn_economy_and_fishing_mask.py`.

### Validation
- `python tools/diagnose_phase1_turn_economy.py`: PASS (all 9 turn transitions verified accumulating: Turn 2=7 stars -> Turn 3=11 stars -> Turn 4=16 stars [village captured] -> Turn 11=51 stars, Java tick advancing 2->11).
- `python tools/audit_phase1_opening.py --pool all`: PASS across all 5,517 maps (5000 train, 250 val, 250 test, 17 human; 100% expected two-unit opening rate).
- `python -m unittest tools/tests/test_v3_turn_economy_and_fishing_mask.py`: 7/7 tests passed.
- `python -m unittest discover tools/tests`: 40/40 tests passed.
- `python -m unittest discover pol_env/Tribes/py/tests`: 20/20 tests passed.
- `python tools/validate_human_benchmark_parity.py --maps 5 --states-per-map 10`: PASS (5 maps, 48 states, 135 excluded actions; AST audit passed).
- `python tools/split_phase1_map_pool.py`: Verified frozen split hashes intact across all 5,517 maps.
- `python tools/validate_environment_contract.py --expected-width 11 --expected-height 11 --max-maps 50`: 50/50 maps passed contract validation with 0 failures.

## [Phase1-Human_Benchmark_Visual_Usability-033] - (2026-08-23)

### Scope
- Improved the visual usability and legibility of the Phase 1 human benchmark terminal interface (`tools/human_policy_interface.py`) through an ANSI-colored tactical board, deterministic visible-unit numbering, source-grouped movement actions with directional arrows, compact single-line feature annotations, and unambiguous terrain/resource glyph disambiguation (`T` for forest, `F` reserved for fruit).
- Preserved strict informational parity and zero-privileged-access guarantees for the frozen Seed2 `legal_features` agent.
- Updated documentation and unit tests covering presentation logic, fallback behavior, directional derivations, and glyph disambiguation.

### Rationale
- The previous human benchmark interface used dense 3-character symbolic encodings (`F.a`, `CU.`, `..f`, `???`) that imposed high cognitive load on human players by requiring constant mental decoding of terrain, unit, and resource layers.
- Movement actions were presented as a flat list with verbose multi-line bullet annotations, obscuring which unit could move where and cluttering the terminal.
- By adopting a visual design hierarchy where terrain is encoded in standard ANSI background colors and salient occupants/resources/cities are prominent foreground glyphs (`1`, `2`..=units, `T`=forest, `C`=city, `V`=village, `A`=animal, `F`=fruit, `H`=fish, `W`=whale, `O`=ore, `P`=crops, `R`=ruin), the board can be parsed at a glance.
- Changing the forest glyph from `F` to `T` completely eliminates visual ambiguity with Fruit (`F`), while ANSI green backgrounds combined with brown/tan text cues make forests immediately recognizable as wooded terrain.
- Grouping movement actions by source unit with compass/arrow directions (`↑`, `↓`, `←`, `→`, `↖`, `↗`, `↙`, `↘` and ASCII `N`, `S`, `W`, `E`, `NW`, `NE`, `SW`, `SE`) and compact single-line annotations drastically improves readability while strictly maintaining exact slot ordering, global IDs, and model-visible feature facts.
- Automatic monochrome fallback ensures clean, unambiguous display (`T1`, `C2`, `Ta`, `Tf`, `T`, `F`, `M`, `~`, `?`) across environments without ANSI color support or redirected streams.

### Implemented
- Updated `tools/human_policy_interface.py`:
  - Added `supports_ansi_color()` and `supports_unicode()` detection helpers with environment overrides (`NO_COLOR`, `POLYVISION_FORCE_COLOR`, `POLYVISION_ASCII_ONLY`).
  - Implemented `extract_visible_units()` to deterministically assign stable spatial 1-indexed unit numbers (`1`, `2`, ...) from the PPO observation array.
  - Implemented `move_direction()` to derive 8-way directional arrows / compass directions from source and destination coordinates.
  - Updated `visible_map_lines()` with an ANSI-colored tactical map (terrain backgrounds with brown/tan forest styling, occupant/resource glyphs) and robust monochrome fallback (`T1`, `C2`, `Ta`, `Tf`, `T`, `F`, `M`, `~`, `?`), unambiguously reserving `T` for forest and `F` for fruit.
  - Restructured `_print_actions()` to group `MOVE` actions by source unit (`MOVES - UNIT N at (x, y)`), rendering compact directional movement lines with single-line feature annotations.
  - Streamlined `action_feature_annotations()` into concise, compact single-line annotations without qualitative bias or desirability ranking.
  - Set `HUMAN_INTERFACE_VERSION = "v3_colored_terminal"`.
- Updated `tools/tests/test_human_benchmark.py`:
  - Added test cases for deterministic unit numbering, 8-way direction derivations, source-unit movement grouping, ANSI color rendering with forest styling, monochrome fallback formatting without forest/fruit ambiguity, and compact annotation decoding.
- Updated `docs/human-benchmark.md`:
  - Documented tactical board design, unit numbering, directional arrows, `T`/`F` glyph disambiguation, monochrome fallback, and preserved parity invariants.

### Validation
- `python tools/validate_human_benchmark_parity.py --maps 5 --states-per-map 10`: PASS across 5 benchmark maps (48 sampled states, 84 filtered raw actions observed); AST privileged-API audit passed.
- `python -m unittest discover tools/tests`: 33/33 tests passed (0 failures, 0 errors).
- `python tools/play_human_t10_wrapper.py --level-pool-glob "levels/phase1_pool_bardur_real/train/*.csv" --seed 42 --page-size 30`: visually confirmed tactical board rendering, unit labeling (`[1] Warrior at (6, 4)` and `[2] Warrior at (6, 6)`), unambiguous `T` forest and `F` fruit display, source-grouped movement menus with compass directions, and clean monochrome/ANSI formatting.

## Changelog entry requirements

Every new change entry must include `Scope`, `Rationale`, `Implemented`, and `Validation` sections. The `Rationale` section must preserve:

- the problem, failure mode, or evidence that motivated the change;
- why the selected approach was preferred;
- important trade-offs, limits, and compatibility consequences.

Do not substitute a description of what changed for the reason it changed. If the original rationale or validation is unknown, record that explicitly rather than reconstructing it as fact.

## [Phase1-Human_Benchmark_UI_Parity-032] - (2026-08-23)

### Scope
- Improved the Phase 1 human benchmark terminal presentation layer (`tools/human_policy_interface.py`) to expose the authoritative 42-dimensional `legal_features` action tensor and model-visible economy/city observation scalars while maintaining strict informational parity with the frozen Phase 1 Seed2 PPO agent (`actor_mode=legal_features`).
- Strengthened automated parity validation in `tools/validate_human_benchmark_parity.py` to enforce shape, dimension, slot-association, and pure feature reconstruction invariants across live benchmark states.
- Updated human benchmark documentation and unit test suite without modifying historical benchmark attempt records or environment gameplay mechanics.

### Rationale
- The frozen Phase 1 Seed2 PPO checkpoint uses `actor_mode=legal_features`, which provides the actor with a 42-dimensional feature vector for every legal action slot and 15 economy/state scalars in the flattened observation. The previous human terminal UI only presented generic action names and omitted several model-visible economy features (such as mean/max upgrade progress, ready fractions, level-up availability flags, and per-action movement reveal/backtrack/village annotations and economy deltas), creating an informational asymmetry between the human benchmark player and the PPO model.
- Informational parity requires that the human receive exactly the information available to the actor: nothing less (to avoid artificially handicapping human decision quality) and nothing more (no raw Java state, Swing/ANSI renderers, full-visibility board state, or privileged oracle values).
- Translating the exact model-visible feature rows into concise, structured human-readable annotations (e.g. predicted reveal, adjacent fog counts, village direction, population/SPT deltas, upgrade progress, and level-up availability) achieves high legibility while remaining a deterministic pure function of policy inputs.

### Implemented
- Updated `tools/human_policy_interface.py`:
  - Added `action_feature_annotations()` to translate the 42-dimensional feature vector into concise, semantically relevant action annotations without heuristic ranking, logits, or value estimation.
  - Updated `policy_visible_actions()` to validate `legal_action_features_padded` dimensions, fail closed on tensor mismatches, and attach the exact feature row and annotations to each valid action slot.
  - Extended `visible_state()` to decode previously omitted model-visible economy scalars: mean and max city upgrade progress, upgrade-ready city fraction, any-level-up-available indicator, and turn countdown metrics.
  - Enhanced map presentation in `visible_map_lines()` with clear coordinate headers, box borders, and clean ASCII tile cells (`[Terrain Unit Resource]`).
  - Restructured `_print_actions()` to group actions deterministically into fixed category sections (`MOVEMENT`, `CAPTURE`, `ECONOMY / RESOURCES`, `BUILD`, `LEVEL UP`, `RESEARCH`, `TRAINING`, `OTHER`, `TURN`) while strictly preserving authoritative slot order within each section and unambiguous global ID mappings.
- Updated `tools/validate_human_benchmark_parity.py`:
  - Extended `FORBIDDEN_OFFICIAL_ATTRIBUTES` to cover all internal and privileged wrapper methods.
  - Added explicit assertions for feature tensor equality, shape matching `(256, 42)`, metadata consistency (`legal_action_feature_dim` and `LEGAL_ACTION_FEATURE_NAMES`), exact slot-to-feature-row association, absence of padded/invalid slots in the menu, and pure feature annotation reproducibility.
- Updated `tools/tests/test_human_benchmark.py` with unit tests for feature decoding, annotation generation, observation decoding, menu grouping, and fail-closed validation on malformed tensors.
- Updated `docs/human-benchmark.md` to reflect the `legal_features` presentation contract and strict parity boundary.

### Validation
- `python tools/validate_human_benchmark_parity.py --maps 5 --states-per-map 10`: PASS across 5 benchmark maps (48 sampled states, 84 filtered raw actions observed); AST privileged-API audit passed.
- `python -m unittest discover tools/tests`: 29/29 tests passed (0 failures, 0 errors).
- `python tools/human_benchmark.py --synthetic-smoke --output-root outputs/tmp_smoke_test`: verified full Turn-10 episode completion with clean sectioned formatting and annotations; temporary directory deleted with zero impact on official human benchmark records.

## [Phase1-Opening_Fix-031] - (2026-08-14)

### Scope
- Closed the historical mixed-opening investigation, shelved Seed-1 before pristine capability test, corrected the scripted opening, versioned the contract, reconciled the research record, and proved the corrected handoff across the full 5,517-map corpus.

### Rationale
- Phase 1 intended two warriors at Turn-2 handoff, but historical `v1_mixed_capital_regression` produced one unit on 2,479/5,517 maps. Training and validation were closely matched, so Seed-1 remains meaningful evidence for that historical task; it cannot be the final candidate for the materially different guaranteed-two-unit task. Correcting and retraining before capability test protects the pristine protocol.
- Root cause was deterministic action selection, not an exception: on 44.93% of maps the successful Turn-1 move returned the original warrior to capital, Java omitted spawn because the tile was occupied, and the script treated spawn as optional. The smallest correction excludes that destination only during Turn-1 opening selection and preserves the relative scorer for all remaining moves.

### Historical findings
- Train: 2,249 one-unit / 2,751 two-unit; validation: 109 / 141; test contract: 112 / 138; human benchmark: 9 / 8; total: 2,479 / 3,038. Both moves succeeded on 100%, spawn succeeded on 55.07%, and no swallowed exception occurred.
- The canonical Seed-1 validation remains preserved at `outputs/evaluations/20260814T110912Z_validation_canonical`: PPO argmax mean 14.576, internally valid for v1. The checkpoint is historical/shelved and received no pristine model test.

### Implemented
- Added `PHASE1_OPENING_VERSION=v2_guaranteed_two_unit` to environment info, checkpoint/evaluation metadata, human provenance, and compatibility validation. Historical sidecars missing the version and explicit v1 checkpoints fail against v2 by default.
- Removed own-capital destinations from the original warrior's Turn-1 scripted candidates, retained the existing scorer for remaining candidates, made spawn mandatory, removed swallowing around required moves, and made turn advancement fail closed.
- Added a final invariant for Turn 2, 5 stars, 4 SPT, one city, exactly two in-bounds Bardur units, stable original identity away from capital, and one newly spawned warrior on capital. Added the exact `map_003696.csv` regression.
- Rewrote the chronological Seed-1 reflection, marked the model shelved in the registry, reconciled environment/evaluation/human/map/action/reproducibility/setup/troubleshooting documentation, and preserved both historical and corrected audit artifacts.

### Validation
- Corrected audit: 5,517/5,517 two-unit handoffs—5,000/5,000 train, 250/250 validation, 250/250 test-contract, and 17/17 human benchmark. Turn-0 move, Turn-1 move, and spawn were each 100%; exceptions, unavailable spawns, original-on-capital handoffs, and other unit counts were all zero.
- `map_003696.csv` retained `(3,5)→(2,4)` on Turn 0, selected `(2,4)→(1,3)` on Turn 1, spawned a warrior on `(3,5)`, and handed off two units at 5 stars / 4 SPT / one city.
- No checkpoint was loaded on test maps and no post-opening policy action, capability score, or development feedback was produced. The human registry remained at zero completed first attempts.

## [Phase1-First_Eval-030] - (2026-08-14)

### Scope
- Registered the overnight seed-1 10M training run as the first model candidate to be properly evaluated under the new update.
- Advanced the canonical W&B evidence source to `wandb_export_2026-08-14T11_37_19.454+01_00.csv` and recorded its training configuration, completion, interface-validation settings, and final retained summary values in the historical model-run registry.
- Added the canonical Phase 1 batch validation suite for deterministic PPO, sampled PPO, random-legal, and policy-visible greedy evaluation on the frozen validation split.
- Made no model-quality claim from the export; the training and evaluation evidence produced during this session remains the priority.
- Audited the existing scripted opening across all 5,517 manifest maps without changing its action selection or running PPO, after the official human UI exposed a one-unit Turn-2 handoff.

### Rationale
- The new run needs a durable identity and configuration record before the first evaluation so its checkpoint, training contract, and later results are not confused with earlier 256-slot validation work.
- A W&B export preserves useful configuration and completion evidence, but its scalar values are one final retained snapshot rather than a representative multi-episode evaluation. They may be noisy or unrepresentative, so this session's explicitly recorded training/evaluation protocol and repeated outcomes must be treated as more important.
- The project had strong training validation and one-episode inspection but no single held-out batch protocol that paired learned and non-learning policies on exact maps/seeds, treated stochastic repeats at map level, or retained complete machine-readable provenance. A shared runner and fail-closed schedule make model-quality claims auditable without changing the scientific task.
- Historical training and validation could only be interpreted correctly after establishing whether the intended two-unit opening actually occurred. Repairing first would have erased evidence about the task the Seed-1 checkpoint learned, so opt-in observation of the unchanged wrapper was required before any correction.

### Implemented
- Mapped `Phase1-First_Eval-030 (10M, seed 1)` to W&B run `Tribes-v0__Phase1-Scientific-Train-Seed1__1__1786668037`.
- Logged 9,999,360 of 10,000,000 planned steps, the 256-slot/42-feature legal-action interface, 20×128 rollout layout, PPO hyperparameters, deterministic CUDA settings, checkpoint cadence, and 10,000-state forced action-interface validation.
- Recorded the final W&B summary in the snapshot table and added an explicit warning that it is neither a controlled comparison nor the result of the evaluation update.
- Added `tools/evaluate_phase1.py` and `tools/phase1_eval_core.py` with one episode runner, manifest/hash-verified schedules, deterministic and seeded-sampled PPO, seeded uniform random legal, a raw-Java-free visible greedy policy, Turn-10/action/fallback invariants, map-level bootstrap statistics, paired comparisons, and JSON/JSONL/CSV outputs.
- Exposed `Agent.get_action_distribution()` as the authoritative actor scoring path while preserving training sampling behavior, and changed the older visible-greedy evaluator's warrior selection to use the policy-visible `unit_type_warrior` feature.
- Protected the pristine test pool with an explicit confirmation flag and documented validation as inspectable development evidence rather than final test evidence.
- Added behavior-preserving opening trace hooks and `tools/audit_phase1_opening.py`. The audit records all eight scripted phases, raw selected actions, state transitions, capital occupancy, handoff state, skipped actions, and swallowed exceptions while leaving the normal recorder-free path unchanged.
- Added durable full-dataset and focused suspected-map artifacts under `outputs/opening_audit/`; no model was loaded, no policy action was taken, and no test capability result was produced.

### Validation
- Parsed the 2026-08-14 export as 29 runs and matched the new row by its exact W&B name.
- Cross-checked the recorded training fields directly against the exported configuration and summary columns; the later canonical evaluation result is recorded separately from those W&B snapshots.
- Added evaluator tests covering valid deterministic selection, reproducible valid PPO/random sampling, policy-visible warrior selection, the exact 250-map/3,000-episode paired schedule, map aggregation, reproducible bootstrap intervals, paired deltas, and policy-seed provenance.
- Completed an 18-episode validation-only smoke on three manifest-verified maps (1 argmax, 2 sampled, 1 greedy, and 2 random per map). Every episode completed the Turn-10 contract without invalid actions or fallbacks; the explicitly noncanonical smoke means were 15.67, 16.33, 8.33, and 5.33 T10 SPT respectively. No test map was evaluated.
- Recorded the completed canonical 3,000-episode validation run `20260814T110912Z_validation_canonical`: PPO argmax mean T10 SPT 14.576, PPO sampled 13.678, visible greedy 7.128, and random legal 5.897 across 250 validation maps. PPO argmax beat visible greedy on 250/250 paired maps.
- Added `docs/results/PolyVision_Phase1_Validation_Results.md` as the detailed result reflection and marked it explicitly as the first properly trained/evaluated Phase 1 model and first candidate—not the final Phase 1 model or a pristine-test result.
- Reproduced `map_003696.csv` exactly: Turn 2, 5 stars, 4 SPT, one city, and one warrior on the capital. Both moves succeeded; the second returned to the capital, so spawn was unavailable and skipped without exception.
- Audited all 5,517 maps: 3,038 two-unit and 2,479 one-unit handoffs. Training was 55.02%/44.98%; validation was 56.40%/43.60%. All moves, harvests, Workshops, and transitions succeeded; no swallowed exceptions occurred.
- Confirmed identical outcomes for three successful and three failed maps across seeds 42/43, and for `map_003696.csv` across seeds 1/42/123. The human registry remained at 0 completed first attempts.

## [Phase1-Human_Benchmark-029] - (2026-08-13)

### Scope
- Replaced the flat 5,517-map genuine Bardur corpus with a frozen split of 5,000 training, 250 validation, 250 test, and 17 human-benchmark maps using split seed `20260813`.
- Added an authoritative split manifest, deterministic establishment/verification tooling, training-only runtime defaults, explicit evaluation overrides, and current dataset-protocol documentation. Every map filename and byte was preserved.
- Added a permanent first-attempt human benchmark workflow for the 17-map Phase 1 `human_benchmark` pool, including random unplayed-map selection, explicit replays, attempt lifecycle records, an append-only event index, and derived first/latest/best summaries.
- Refactored human play around one shared policy-visible presentation module and added a live human/model parity validator. Official attempts use the existing `TribesGymWrapper` task unchanged; no PPO, reward, observation, filtering, opening, horizon, map assignment, or Java gameplay behavior changed.
- Updated current project, dataset, training, evaluation, environment, action, reproducibility, setup, and troubleshooting guidance for the combined dataset and benchmark contract.

### Rationale
- A large 5,000-map training corpus reduces practical memorization risk relative to the former small corpus, but training performance remains in-sample evidence. A distinct development validation set supports model/configuration selection, while a pristine test set supports defensible final generalization claims.
- Human-versus-agent evaluation may be inspected repeatedly and influence future development, so its maps must be permanently excluded from training and remain conceptually separate from the pristine scientific test set.
- The former flat runtime directory and legacy fallback globs made leakage between training, validation, final testing, and human comparison too easy. Identity-based membership, an authoritative manifest, training-only defaults, and fail-closed explicit overrides make these roles reproducible and harder to confuse.
- Established assignments remain frozen as the corpus grows. Newly harvested maps are staged outside the canonical pools because reshuffling old maps, relabeling training maps as held out, or promoting development-used validation maps to test would invalidate the evidence boundary.
- A persistent human baseline makes future human-versus-agent comparisons possible without coupling human evidence to one checkpoint. Human challenge maps are separate from the scientific test set because repeated human/model inspection is expected and may influence future development.
- The first completed attempt is preserved as the canonical score because replaying a map creates map-specific knowledge. Aborts and errors remain transparent but do not consume that first-completion opportunity; later replays are retained without overwriting history.
- Meaningful comparison requires full decision-problem parity, not merely similar game rules. The wrapper must remain the single source of truth for the map, scripted opening, Bardur control, solo mode, legal filters, stable global IDs, Java execution, reward/task settings, and Turn-10 horizon.
- The former ad hoc wrapper could display raw action dictionaries, `_last_obs`-derived state, and ANSI/Java renderers, and it hard-coded 1,024 legal slots. Those paths could disclose information outside the PPO-facing observation or silently drift from the current 256-slot contract. Official mode therefore fails closed and presents only the flattened policy observation plus legal-slot IDs.

### Implemented
- Added `tools/split_phase1_map_pool.py`, which deterministically ranks canonical `map_sha256` identities, applies the fixed counts, records exact CSV hashes and aggregate pool identities, and becomes verification-only after establishment. It rejects duplicates, malformed maps, manifest/filesystem drift, partial splits, and unexpected loose files, and rolls back failed initial moves.
- Created `pol_env/Tribes/levels/phase1_pool_bardur_real/split_manifest.json` and moved every map without renaming into `train/`, `validation/`, `test/`, and `human_benchmark/`.
- Changed the wrapper default and fallback map to the genuine training pool. Explicit empty override globs fail instead of falling back. Current audit/evaluation defaults, validators, and human tooling now select their intended pool explicitly.
- Established `data/polytopia_maps/incoming_csv/` as the documented staging location for future converted maps pending identity review and deliberate dataset-contract assignment.
- Added `tools/human_benchmark.py` as the ordinary one-command workflow. It validates split-manifest assignment and hashes, selects uniformly from maps lacking a human first completion, records starts/aborts/errors/completions, refuses to overwrite completed attempts, and requires a prior first completion before `--replay`.
- Added `tools/human_policy_interface.py`. It reconstructs a fog-respecting terminal view from the 505-value flattened observation, derives the menu exactly from `legal_global_ids_padded[legal_action_valid_mask]`, decodes stable IDs through catalog offsets/vocabularies, and executes selections only with `env.step(global_id)`.
- Replaced duplicated interactive logic in `tools/play_human_t10_wrapper.py` with the shared frontend. ANSI and Java renderers now require `--unsafe-debug-ui` and are explicitly non-benchmark paths; raw action detail display was removed.
- Added `tools/validate_human_benchmark_parity.py`, paired-environment state/action/execution/horizon checks, and registry/interface unit tests. The official presentation source audit rejects direct Java/raw-action/full-observation/renderer access.
- Established `outputs/human_benchmark/` for checkpoint-independent evidence: immutable completed attempt JSON, append-only `results.jsonl` lifecycle events, and a derived `summary.json` emphasizing first attempts. Synthetic smoke attempts require a non-canonical output root and are excluded from human statistics.
- Added `docs/human-benchmark.md` and updated the root README, map/reproducibility/training/evaluation/getting-started/environment/architecture/troubleshooting docs, Tribes integration README, and converter manuals. Historical changelog and benchmark evidence retain their original paths and meanings.

### Validation
- Pre-split audit found 5,517 CSV files and conversion rows with zero duplicate filenames, canonical identities, or CSV hashes; zero missing/extra files; and zero conversion-manifest hash mismatches.
- `python tools/split_phase1_map_pool.py --establish` completed and verified exact counts `5000/250/250/17`, total 5,517, zero duplicate/overlapping canonical or CSV identities, every manifest/file hash, static Phase 1 CSV structure, aggregate pool identities, and zero loose root CSVs. Independent `compute_level_pool_identity()` calls reproduced all four manifest hashes.
- Split utility tests passed 4/4. Map-converter regression tests passed 15/15, and `go -C tools/polytopia_state_converter test ./...` passed.
- Environment-contract tests passed 13 tests with 3 skips for the retired local 12x12 fixture. A live Java/Py4J reset passed on one map from each pool with 11x11 geometry, 505 observations, 63,913 actions, and the same catalog fingerprint.
- A 16-step PPO smoke with the pool override unset completed 16/16 steps after strict validation over 100 decision states; default resolution returned exactly 5,000 paths, all under `train`.
- `python -m unittest tools.tests.test_human_benchmark -v`: 4 passed, covering exact global-ID stepping, privileged-source rejection, aborted-attempt eligibility, immutable completion, replay separation, and synthetic-statistic exclusion.
- `python tools/validate_human_benchmark_parity.py --maps 3 --states-per-map 5 --seed 42`: passed on 3 real benchmark maps and 19 paired states, including one complete Turn-10 path; observations, contracts, menu IDs, raw-action resolution, rewards, stable-ID execution, and horizon signals matched. Three sampled Java-legal actions were confirmed excluded by the shared policy interface.
- A real CLI abort smoke recorded an aborted attempt without consuming the map. A real full synthetic smoke completed through Turn 10 in a non-canonical ignored output root and left human completion/statistics unchanged.
- `python tools/human_benchmark.py --summary` verified the initial canonical registry state as 0/17 completed and 17 remaining.
- `python -m unittest discover -s tools/tests -v`: 8 passed across the human benchmark and split utilities. Map-converter regression tests remained 15/15 passing; environment-contract tests remained 13 passing with the same 3 retired-12x12-fixture skips.
- The full 5,517-map static split/hash verifier passed after the workflow changes. Python compilation and `git diff --check` also passed; diff checking emitted only the repository's Windows LF-to-CRLF warnings.

## [Phase1-Repo_Cleanup_Fix-028.5] - (2026-08-12)

### Scope
- Restored `pol_env/Tribes/src/core/levelgen/LevelGenerator.java` and `GenerateLevelCli.java`, which were incorrectly removed by `Phase1-Repo_Cleanup-028` even though the Java source tree still depends on the generator.
- Re-established clean compilation of the complete Tribes Java engine, including both CSV-backed environment execution and the existing procedural new-game paths used by `Game`, `Play`, tournaments, elites, and the optional generation CLI.
- Corrected current setup/troubleshooting documentation so it no longer describes the temporary missing-generator build failure as an active repository limitation.
- Made no gameplay, generation-algorithm, map-pipeline, Python environment, PPO, reward, observation, or action-interface changes; the Java files were restored from commit `9039682`, immediately before the cleanup deletion, with only one trailing-whitespace line removed.

### Rationale
- `LevelGenerator.java` was not merely an obsolete synthetic-corpus utility. `core.game.GameState` imports and instantiates `LevelGenerator`, and the seed-based `Game.init(...)` overload remains reachable from standalone play, tournament, elite-search, and diagnostic viewer paths.
- Deleting the class caused a clean compilation of all Java sources to fail with three errors: the missing `core.levelgen` package import and two unresolved `LevelGenerator` symbols in `GameState.java`. Existing compiled classes masked this source-level regression and allowed the CSV-backed Python environment to continue running.
- `GenerateLevelCli.java` is not required by `GameState`, but it is a small supported front end for the same retained generator and remains listed in `pol_env/Tribes/sources.txt`. Restoring both files keeps that source manifest coherent and avoids leaving a partially deleted Java subsystem.
- Exact restoration was preferred over altering `GameState` or removing procedural `Game.init(...)` overloads because this update repairs an accidental cleanup regression without changing behavior or deciding the future architecture of procedural generation.

### Implemented
- Recovered `LevelGenerator.java` and `GenerateLevelCli.java` from parent commit `9039682`; `GenerateLevelCli.java` is byte-identical, while `LevelGenerator.java` differs only by removal of one trailing-whitespace line so the re-addition passes repository diff checks.
- Restored the `core.levelgen` package implementation expected by `GameState.java` and the paths already recorded in `pol_env/Tribes/sources.txt`.
- Removed the temporary warning from `docs/getting-started.md` that a clean build required sources absent from the cleanup commit.
- Replaced the corresponding active-failure paragraph in `docs/troubleshooting.md` with a recovery note explaining that cleanup commit `6814978` had the regression and this update restores the dependency.
- Retained the cleanup of the obsolete Python synthetic-pool scripts and web generator helpers; restoring the engine dependency does not make those retired operational workflows current documentation.

### Validation
- Compared both restored files against `9039682`: `GenerateLevelCli.java` has the identical Git blob, and a whitespace-ignoring diff for `LevelGenerator.java` reports no source differences.
- Compiled all 239 current Java source files into a new empty temporary output directory with `javac -cp pol_env/Tribes/lib/json.jar -sourcepath pol_env/Tribes/src`; compilation completed successfully with only the existing unchecked-operation notes.
- Confirmed the clean output contains `core/game/PythonEnv.class`, `core/levelgen/LevelGenerator.class`, and `core/levelgen/GenerateLevelCli.class`, proving the result did not rely on stale classes under `pol_env/Tribes/out/`.

## [Phase1-Repo_Cleanup-028] - (2026-08-12)

### Scope
- Consolidated the repository around the current genuine-map Phase 1 research path: validated 11x11 Bardur CSV maps, the Java/Py4J/Gymnasium environment, stable global action IDs, legality-aware PPO in `py_rl/cleanrl/cleanrl/ppo.py`, and current evaluation/diagnostic tooling.
- Replaced the accumulated root and `docs/` documentation with one concise project landing page and a topic-oriented current manual covering setup, architecture, environment behavior, actions, observations, rewards, training, evaluation, maps, reproducibility, and troubleshooting.
- Removed obsolete documentation, duplicated CleanRL code, abandoned semantic-action/evaluator experiments, legacy synthetic-map generation utilities, old manual test scripts, superseded GUI/video helpers, and committed runtime/debug output that no longer belongs in the source tree.
- Preserved the benchmark registry only as an explicitly historical research record under `docs/history/`; historical interface values remain evidence rather than current instructions.
- Made no changes to the active Gym wrapper, Py4J bridge, PPO trainer, reward values, observation construction, action filtering, checkpoint format, map conversion semantics, or Java gameplay behavior in this update. The non-documentation changes are deletions of obsolete or generated content.

### Rationale
- Current documentation mixed several incompatible generations of PolyVision: retired synthetic 12x12 pools, removed files and scripts, obsolete action/feature dimensions, old evaluator commands, and historical experiments were presented beside the genuine 11x11 system. A new developer could not determine one authoritative map pool, trainer, observation/action contract, reward, or evaluation path.
- Git history already preserves superseded operational documents and experiments. Rewriting useful topics and deleting the rest provides a clearer current contract than retaining stale files with warnings or duplicating the same guidance across root-level documents.
- The repository contained a second, partial CleanRL tree at `py_rl/clean_rl_nc/` in addition to the active `py_rl/cleanrl/` tree. Retaining the unused copy, its generic utilities/evaluators, and the separate semantic requirements file made the training entrypoint and dependency surface ambiguous.
- `evaluate_models.py`, `quick_eval.py`, the deleted semantic-action tests, and related experimental scripts were designed around abandoned baseline/action-quality/text-semantic comparisons and old state-local or semantic interfaces. Their outputs would not be valid evidence for the current stable-global-ID contract.
- The Java/Python procedural map-generation tools represented the retired synthetic-map workflow. The genuine Polytopia `.state -> canonical JSON -> validated CSV` pipeline is now authoritative, so current setup and map documentation no longer teaches local synthetic pool generation.
- Committed frame/run histories, JVM crash output, SPS profiling dumps, and a statistically weak eight-episode comparison were local diagnostics rather than durable source or benchmark evidence. The retained 500-episode historical comparison has substantially greater methodological value and is clearly contextualized.
- Cleanup has an important source-build trade-off: `core.game.GameState` still imports and instantiates the deleted `core.levelgen.LevelGenerator`. Existing compiled classes continue to run the CSV-backed environment, but a clean compile of every Java source now fails. This update records that mismatch rather than silently changing Java behavior or restoring a generator whose intended long-term status needs a separate code decision.
- The wrapper also still contains fallback constants for removed synthetic level files, and the historical oracle evaluator hard-codes the removed pool. Current commands therefore select `levels/phase1_pool_bardur_real/*.csv` explicitly. Correcting those runtime defaults is intentionally outside this documentation/cleanup update.

### Implemented

#### Current documentation system
- Rewrote `README.md` as a 1,176-word landing page describing the constrained Phase 1 task, implemented capabilities, architecture, quick start, representative PPO command, evidence boundaries, repository structure, current limitations, roadmap, and attribution without duplicating the detailed API/configuration manual.
- Added `docs/getting-started.md`, `architecture.md`, `environment.md`, `actions.md`, `observations.md`, `rewards.md`, `evaluation.md`, `maps.md`, and `reproducibility.md`.
- Replaced the former uppercase `docs/TRAINING.md` and `docs/TROUBLESHOOTING.md` with current lowercase `docs/training.md` and `docs/troubleshooting.md`, matching the new cross-linked structure.
- Documented the verified current contract: 256 genuine 11x11 Bardur maps, 505 observation values, 63,913 stable global action IDs, 256 legal-action slots, 42 action features at `v1_3_move_focus_plus_semantic_econ`, actor modes `legal_only`/`legal_features`/`dense_debug`, the scripted Bardur opening, Turn-10 truncation, Phase 1 action filters, excluded `ATTACK`, shaped reward, validator cache, checkpoint sidecars, and JVM lifecycle.
- Documented the genuine map ingestion path, canonical/source hashes, manifest placement, Java validation, held-out-map principles, checkpoint/pool identity requirements, current baseline visibility distinctions, conservative interpretation of training summaries, and the absence of trainer resume/optimizer-state support.
- Rewrote `pol_env/Tribes/README.md` as a small engine-specific compilation/attribution page pointing to canonical project docs, and corrected `tools/polytopia_map_converter/README.md` so the genuine output is described as the active corpus rather than a future pool beside synthetic maps.
- Moved `model_run_benchmark_log.md` to `docs/history/model-run-benchmark-log.md`, added a prominent historical/non-normative notice, repaired paths after the move, and removed its reference to the deleted eight-episode output while retaining the meaningful 500-episode milestone and cross-version compatibility cautions.

#### Obsolete documentation removal
- Deleted the root `MapGen.md` procedural-generation reference and `EFFICIENT_TRAINING_RUN.md` operating guide after incorporating relevant current material into the maps, training, and troubleshooting pages.
- Deleted `docs/ENVIRONMENT_API.md`, `HARDWARE_TRAINING_PROFILE.md`, `MVP_PHASE1_SPEC.md`, `PLAIN_ENGLISH_GUIDE.md`, and `TESTING.md`; their useful current concepts were rewritten into the new manual while stale dimensions, setup paths, roadmap claims, hardware-specific recommendations, and historical Phase 1 assumptions were discarded.
- Removed current-doc references to deleted synthetic pools and generators, `SampleLevel.csv`, old 128/1024-slot interfaces, the old 22-feature representation, `clean_rl_nc`, `requirements_semantic.txt`, `quick_eval.py`, and `evaluate_models.py`. Historical values remain only where explicitly contextualized in `CHANGELOG.md` or `docs/history/`.

#### Training and experiment cleanup
- Deleted the entire 29-file `py_rl/clean_rl_nc/` duplicate/partial CleanRL tree, including its standalone PPO, Atari LSTM, generic buffers/wrappers, benchmark/plot/reproduce/resume/tuner utilities, Docker helpers, Hugging Face helper, and algorithm-specific evaluation modules. `py_rl/cleanrl/cleanrl/ppo.py` remains the sole current PolyVision PPO entrypoint.
- Deleted `py_rl/requirements_semantic.txt`, which existed for the abandoned semantic-action experiment rather than the current 42-feature legality-aware actor.
- Deleted root `evaluate_models.py` and `quick_eval.py`, which compared obsolete baseline, action-quality, semantic, and text-semantic approaches and mixed short training summaries with evaluation claims.
- Deleted the obsolete root scripts `test_action_structure.py`, `test_compare_actions.py`, `test_env.py`, `test_episode.py`, `test_phase1_constraints.py`, `test_semantic_actions.py`, and `test_simple.py`. Current contract and converter tests remain under their maintained package/tool locations, and live pool validation remains in `tools/validate_environment_contract.py`.

#### Retired map/UI utility cleanup
- Deleted the synthetic map commands `pol_env/Tribes/py/generate_fixed_map.py` and `generate_phase1_map_pool.py`, the old Python `py/levelgen/` web tool and helpers, and Java `core/levelgen/GenerateLevelCli.java` and `LevelGenerator.java`.
- Deleted `pol_env/Tribes/py/simple_web_gui_old.py` and `create_video_from_frames.py`; the non-`_old` GUI/visualization code and active render paths remain in place.
- Deleted the stale generated `game_state.txt`, three timestamped `pol_env/Tribes/game_moves_*.json` histories, and the committed JVM fatal-error log `pol_env/Tribes/hs_err_pid67336.log`.

#### Generated evaluation/profile artifact cleanup
- Deleted two committed `outputs/human_wrapper_runs/human_run_*.json` recordings.
- Deleted the three files from `outputs/org_only_oracle_vs_ppo/run_20260509_101915/` (per-episode CSV, report, and summary) because the eight-episode smoke comparison was too small to retain as benchmark evidence. The 500-episode `run_20260509_104703` evidence remains.
- Deleted 24 committed `outputs/sps_profiles/sps_profile_*.json` diagnostic dumps. Profiling infrastructure remains active and writes new local reports to its configured output path as described in current documentation.

### Validation
- Inspected the complete staged change set across 107 paths and classified every deletion by documentation, duplicate training code, abandoned experiment, retired generator/UI utility, or generated runtime artifact; no active environment/trainer/map-conversion source was edited by this update.
- Ran `python tools/validate_environment_contract.py --expected-width 11 --expected-height 11` successfully across all 256 genuine maps: geometry was 11x11, observation shape `(505,)`, action space 63,913, catalog fingerprint `c849a4abf7b0bee073ccc56b63ae65917ea30e77068ad648c472130693dfe6e4`, reset legal-action counts ranged from 1 to 20, and contract failures were zero.
- Ran all 15 `tools/polytopia_map_converter` unit/integration tests successfully, including the available real-map fixture.
- Ran the 14 environment-contract tests: 11 fixture-independent tests passed and the three mixed/rectangular live tests skipped because their deleted synthetic 12x12 fixtures are intentionally absent.
- Ran a 128-step `legal_only` PPO smoke training with one environment and strict validation over 20 decision states. The validator passed, the live interface reported `flat-v1`, 63,913 action IDs, and 256 legal slots, and training completed 128/128 scheduled steps.
- Verified the actual `ppo.py` and `evaluate_brain.py` generated `--help` output and corrected commands to the accepted underscore actor values and current checkpoint/map arguments.
- Checked all relative Markdown links in the current README, `docs/`, Tribes README, and converter/harvester manuals; no broken current links remained. Searched deleted documentation filenames and required stale terms; current docs contained no stale matches, while old dimensions remain only in explicitly historical changelog/benchmark context.
- Ran `git diff --check` successfully after the documentation rewrite.
- Could not rerun the Go state-converter tests because `go` is not installed on the active `PATH`; this is an environment limitation, not a reported test pass.
- Attempted the documented full Java compilation. It failed with three errors because `GameState.java` still imports/constructs the deleted `core.levelgen.LevelGenerator`. The pre-existing compiled `out/core/game/PythonEnv.class` allowed all live CSV-backed environment validation and PPO smoke execution to pass, but a clean source build remains broken and is documented in getting-started/troubleshooting. No behavioral Java fix was made in this cleanup.


## [Phase1-Map_Gen-027] - (2026-08-12)

### Scope
- Completed the two-stage ingestion path from genuine compressed Polytopia saves to playable Tribes maps: `.state -> canonical schema-v1 JSON -> validated CSV`.
- Added the isolated Go `tools/polytopia_state_converter/` and Python `tools/polytopia_map_converter/` tools, retaining raw Polytopia IDs in the canonical boundary and performing PolyVision translation only in the second stage.
- Converted the 256 locally harvested game-version-122 saves into 256 unique 11x11 canonical maps and then into the committed `pol_env/Tribes/levels/phase1_pool_bardur_real/` CSV corpus.
- Made the environment, checkpoint readers, action-validator cache, and feature validators geometry-aware so a future fresh PPO run can use a uniform 11x11 pool safely without padding, cropping, transposing, or migrating 12x12 model weights.
- Removed the superseded synthetic level corpus: the 128-map `phase1_pool/`, the 256-map `phase1_pool_bardur_solo/`, and `phase1_12x12_2bardur.csv` (385 tracked map deletions total). The genuine 256-map pool is now the only content under `pol_env/Tribes/levels/`.
- Did not change PPO architecture, reward shaping, action semantics, the scripted Bardur opening, the Java procedural generator, `REVEAL_CLIP`, or gameplay simulation. The code-level default pool selector was also not switched in this update; callers must explicitly select `levels/phase1_pool_bardur_real/*.csv` because the legacy default/fallback files were removed.

### Rationale
- Polytopia `.state` files contain the complete generated initial map separately from the later game state. Building the corpus from `InitialTileData` and `InitialPlayerData` avoids fog-of-war omissions and prevents player actions/current-state mutations from contaminating the training maps.
- The save format is compressed binary and changes between game versions. Reusing the pinned open-source Go parser, with a narrow version-122 initial-section adaptation, is more auditable than independently reverse-engineering the whole save. Stopping after the initial header/tiles/players deliberately avoids inventing semantics for the changed current-state section that this pipeline does not need.
- Canonical JSON must remain stable and loss-aware across parser and simulator changes. A PolyVision-owned schema, raw/source hash, map-semantic hash, deterministic ordering, explicit coordinates, nullable resources/improvements, and preserved unknown numeric IDs provide a reproducible boundary without coupling downstream tools to upstream Go structs.
- Canonical JSON retains raw Polytopia IDs, which are different from PolyVision Java enum keys and cannot safely be loaded directly. A central, strict semantic translation layer is required to distinguish Bardur's owned capital from neutral villages, preserve ruins and resources, reject unknown IDs, and protect coordinate orientation.
- Version-122 maps contain four corner lighthouse improvements per map and can retain an ordinary resource beneath a ruin. Tribes CSV cannot encode lighthouses or two simultaneous suffix semantics. The converter therefore validates lighthouse ID 47 as a corner-only marker and retains its underlying terrain, while ruin `r` explicitly takes precedence over a hidden resource. The loss remains traceable in canonical JSON rather than being silently approximated.
- Genuine maps are 11x11 while the removed synthetic maps and existing checkpoints are 12x12. The wrapper previously fixed its observation space and global action catalog from the bootstrap map but did not revalidate later resets; a mixed pool could therefore return a 505-element observation under a declared 597-element space while retaining 12x12 action IDs and metadata. Fixed square geometry is now an explicit per-environment invariant.
- The observation dimension and global action catalog are geometry-dependent: 11x11 uses 505 observation values and 63,913 action IDs, whereas 12x12 uses 597 and 89,305. Existing 12x12 critic/state-encoder weights and action embeddings cannot be loaded safely into an 11x11 model, and `strict=False` does not make tensor shape mismatches compatible. Metadata must reject the mismatch before tensor deserialization; no weight migration is attempted.
- The former action-validator cache key included validation settings and source hashes but omitted geometry, action-catalog identity, and actual pool contents. That allowed a successful validation from one pool to be reused for another. Cache identity now binds validation to the resolved level set and every level's bytes.
- Feature validators encoded the old board through constants 438, 144, and 597. Deriving their layout from validated reset metadata preserves the same field order on 12x12 while supporting 11x11 without caller-supplied geometry.
- Once the real pool passed conversion and environment-contract validation, retaining multiple obsolete synthetic corpora created ambiguity over which maps were authoritative. They were removed at the user's direction; Git history remains the recovery path for those deleted files.

### Implemented

#### Compressed `.state` to canonical JSON
- Added a self-contained Go module in `tools/polytopia_state_converter/` with CLI, canonical schema, converter/orchestration code, tests, README, pinned module metadata, and vendored dependencies so normal builds do not follow a moving upstream branch.
- Pinned `github.com/samuelyuan/polytopiamapmodelgo` to commit `d09f4e08b66dadb8b9f1fa12fdad50a4150b6c5e` (`v0.0.0-20250928064600-d09f4e08b66d`) and LZ4 v4.1.22. The vendored compatibility adaptation consumes the version-122 header byte, handles the observed optional `0xff` player-name marker, and exposes an initial-only compressed reader that stops before current map/actions data.
- Made `InitialTileData`, `InitialPlayerData`, and initial/header metadata the only inputs accepted by canonicalization. Current `TileData`, `PlayerData`, units, actions, account identifiers, and profile names are excluded; tests deliberately make initial/current values differ to guard this contract.
- Added single-file and deterministic lexical batch conversion with direct `.state` input, in-memory decompression, `.state -> .json` basename preservation, pretty JSON by default, `--overwrite`, `--pretty`, and `--verbose` behavior. Batch workers isolate parser process exits, continue after per-file failures, report failures, and return non-zero when any input fails; existing outputs are skipped for resumability.
- Defined PolyVision canonical schema version 1 with source filename/SHA-256/byte length; actual game version, signed seed, map name and header settings; sorted initial players with raw tribe/start/currency/score/city/technology/skin values; and explicit row-major tiles containing coordinates, raw terrain/climate/altitude/owner/capital data, nullable raw resources, full parsed improvement data, roads/routes, tile skin, and flooding fields. Unknown raw numeric IDs remain representable.
- Added strict positive-version/dimension checks; non-empty initial-player checks; row, tile-count, duplicate, missing, out-of-bounds, and improvement-payload checks; deterministic serialization; and atomic temporary-file publication so malformed or partial JSON is never emitted.
- Added compressed-source SHA-256 over the exact input bytes and `map_sha256` over deterministic JSON containing dimensions, sorted initial players, and all retained initial tile semantics while excluding filenames, compressed bytes, seeds/map names, timestamps, current state, actions, and account data.
- Added six Go tests covering initial-vs-current selection, full player/resource/improvement preservation including unknown IDs, dimensions and row-major ordering, duplicate/missing/out-of-bounds coordinates, source hashing and real parser integration, map-hash equivalence/sensitivity, byte determinism, batch naming/order, skip/resume, and overwrite behavior.

#### Canonical JSON to validated Tribes CSV
- Added `tools/polytopia_map_converter/convert_maps.py`, package/test files, a dedicated README, and `java/core/game/CanonicalCsvValidator.java`; kept this stage conceptually and operationally separate from binary save parsing.
- Accepted only canonical `schema_version == 1` and added strict validation for positive square dimensions, complete unique coordinates, player/owner/tribe consistency, exactly one in-bounds Bardur starter and owned capital, supported raw IDs, valid improvement/resource combinations, no unrepresentable starting roads/routes/flooding/tile skins, and unique canonical map hashes.
- Centralized semantic mappings for raw terrain IDs 1-5, resources 1-6, city/village improvement 1, ruin 2, lighthouse 47, Nature player 1, and Bardur tribe 4. Bardur is translated explicitly to Java `Types.TRIBE.BARDUR` key 2, producing the sole starting token `c:2`; neutral city improvements become `v:`, ruins preserve underlying terrain with suffix `r`, and ordinary terrain/resources retain their supported CSV characters.
- Defined conversion precedence as owned starting capital, neutral village, ruin, ordinary resource, then terrain-only. Invalid overlaps fail instead of being silently approximated. Corner-only lighthouses retain their underlying terrain because CSV has no lighthouse token; a resource beneath a ruin remains traceable in JSON while `r` takes the only CSV suffix.
- Preserved geometry and orientation exactly as `row=y`, `column=x`; no resizing, padding, cropping, mirroring, rotation, or transposition is performed.
- Added deterministic single/batch CLI operation, analysis and observed-ID reporting, duplicate-map rejection, per-file failure isolation, resumable existing-output verification, explicit overwrite, independent CSV syntax/dimension/capital validation, temporary-file writes followed by validation and atomic rename, and deterministic CSV bytes.
- Added `data/polytopia_maps/conversion_manifest.csv` outside the training glob with source JSON/state filename/state SHA-256, canonical map hash, CSV filename/SHA-256, dimensions, game version, seed, tribe, capital coordinates, and validation status for end-to-end provenance.
- Added Java integration validation through the existing package-private `LevelLoader`: every generated map is loaded into a board, checked for dimensions and one Bardur capital, and compared coordinate-by-coordinate with canonical JSON for all CSV-representable terrain, resources, villages, ruins, and capital semantics.
- Added 15 Python tests covering every terrain/resource mapping, representative precedence, schema and unknown-ID rejection, capital count, strict lighthouse placement, unrepresentable features, x/y orientation, 11x11 dimensions, duplicate hashes, deterministic output, existing-output consistency, skip/overwrite, batch failure continuation, and a real canonical fixture.
- Generated `map_000001.csv` through `map_000256.csv` in `pol_env/Tribes/levels/phase1_pool_bardur_real/` and retained the raw/parsed datasets and manifest under the existing ignored `data/polytopia_maps/` layout.

#### Environment geometry and observation contract
- Added `pol_env/Tribes/py/environment_contract.py` with shared observation-layout calculation, square/fixed-geometry validation, checkpoint contract handling, and deterministic level-pool identity hashing.
- Updated `TribesGymWrapper` bootstrap and every reset to inspect CSV row widths before invoking the square-only Java loader, reject empty/malformed/rectangular maps, infer actual dimensions from the loaded Java observation, compare them with bootstrap/catalog dimensions, reject mixed-dimension pools deliberately, and verify the flattened observation shape still equals the declared Gym space.
- Changed reset metadata to report the validated loaded `map_width`, `map_height`, `observation_dim`, `action_space_n`, and `action_catalog_fingerprint` while retaining existing compatibility aliases. Also closed the `Types.java` vocabulary file through a context manager instead of leaving the read handle open.
- Kept the action catalog, observation shape, rewards, scripted opening, and model architecture derived from the uniform pool rather than padding genuine maps to the previous 12x12 geometry.

#### Checkpoint and evaluator compatibility
- Centralized environment/checkpoint metadata creation, sidecar reading, normalization, and mismatch reporting. Required fields are `map_width`, `map_height`, `observation_dim`, `action_space_n`, `action_catalog_fingerprint`, `actor_mode`, `legal_action_feature_version`, `legal_action_feature_dim`, `catalog_version`, `canonicalizer_version`, and `max_legal_actions`.
- Extended PPO periodic/final action-interface sidecars with observation dimension, canonical action-space size, and action-catalog fingerprint while preserving the existing global-action/hash aliases. PPO has no resume-input path in this revision, so no optimizer/progress resume behavior was added.
- Updated `evaluate_brain.py`, `tools/eval_org_only_oracle_vs_ppo.py`, and checkpoint-using paths in `legal_features_diagnostics.py` to require sufficient metadata and validate it against the live environment before `torch.load`/`load_state_dict`. Removed actor-mode inference/best-effort metadata fallbacks and stopped treating `strict=False` as compatibility handling. The manual opening replay in `evaluate_brain.py` now applies the same level preflight and fixed-geometry validation as normal reset.
- Older sidecars that lack required geometry/action-interface fields now fail with an explicit insufficient-metadata error; differing geometry, observation/action sizes, catalog, actor, legal-feature contract, canonicalizer, or legal-slot capacity produces a field-by-field incompatibility error. No 12x12-to-11x11 weight migration was implemented.

#### Action-validator cache identity
- Versioned the cache payload from `action_validator_cache_v1` to `action_validator_cache_v2` and moved cache lookup after environment creation/reset so the live contract and resolved pool can enter the key.
- Added map width/height, observation dimension, action-space size, action-catalog fingerprint, actor mode, maximum legal slots, configured and environment legal-feature dimensions, legal-feature version, validator settings, and tracked source hashes to the fingerprint.
- Added deterministic pool identity computed from the sorted resolved absolute level set represented as repository-relative path, byte length, and per-file SHA-256; the canonical JSON encoding of those records is itself SHA-256 hashed. Pool membership/path changes and same-name content changes therefore invalidate cached validation.

#### Dimension-independent validators and contract tooling
- Replaced semantic uses of fixed observation dimensions 438/144/597 in `validate_bardur_features.py` and `validate_capture_features.py` with the shared layout formulas `legacy=3*n_tiles+6`, `resources=n_tiles`, and `total=4*n_tiles+21`, derived from validated reset metadata. The validators now respect an explicitly supplied pool override while retaining their legacy pool string only as a fallback.
- Updated every resource/economy/technology observation index in the Bardur validator to use the derived scalar/resource boundaries and added clear failure handling when reset metadata cannot establish the layout.
- Added `tools/validate_environment_contract.py`, a reset-only pool smoke tool that checks every resolved map's actual and reported dimensions, observation shape/containment, catalog dimensions, constant action-space size/fingerprint, and legal-action generation.
- Added 14 environment-contract unit/integration tests for 11x11/12x12 formulas, uniform and mixed geometry, rectangular/malformed CSV rejection, checkpoint acceptance and geometry/action/catalog/actor/feature/missing-metadata rejection, cache geometry separation, stable pool identity, different same-geometry pools, and byte-sensitive invalidation.

#### Corpus cleanup and documentation
- Deleted all legacy map content under `pol_env/Tribes/levels/`: 128 tracked CSVs from `phase1_pool/`, 256 tracked CSVs from `phase1_pool_bardur_solo/`, and the tracked `phase1_12x12_2bardur.csv` fallback. Preserved all 256 extracted CSVs under `phase1_pool_bardur_real/`; deleted maps remain recoverable from Git history.
- Updated the root README with the one-geometry-per-environment invariant, 11x11 versus 12x12 observation/action dimensions, checkpoint specificity, pool/content-specific cache behavior, explicit incompatibility of old 12x12 checkpoints, and a copyable genuine-pool contract command.
- Added complete tool READMEs documenting dependency pins/adaptations, initial-state selection, schemas/hashes, mappings, CLI use, validation, atomic/resume behavior, Java integration, manifest provenance, and known format/geometry limitations.

### Validation
- Confirmed the local source and canonical datasets each contain 256 files. All 256 compressed saves parsed successfully as game version 122 and 11x11 with 121 initial tiles, and all 256 canonical `map_sha256` values were unique.
- The state-converter integration fixture verifies compressed-source hash/size and game-version-122 11x11/121-tile parsing when the harvested dataset is present. Six Go tests are present; they were exercised during implementation, but the final documentation pass could not rerun them because `go` was not available on the active PowerShell `PATH`.
- Analyzed 256 schema-v1, game-version-122, 11x11 canonical maps with 256 unique `map_sha256` values. Observed terrain IDs were Field 17,375, Mountain 4,356, and Forest 9,245; resources were Game 3,468, Metal 2,474, and Fruit 5,169; improvements were City/Village 2,102, Ruin 1,024, and Lighthouse 1,024.
- Ran all 15 canonical-to-CSV Python tests successfully, including the available real `map_000001` fixture. Converted and Python-validated all 256 maps with zero failures; the provenance manifest has 256 records.
- Java `LevelLoader` compiled against the existing engine, loaded all 256 generated CSVs, and semantically matched all 256 against canonical JSON with zero failures.
- Before legacy-pool cleanup, ran all 14 environment-contract tests successfully, including live 12x12->11x11 and 11x11->12x12 mixed-pool failures and rectangular CSV rejection. After deleting the synthetic fixtures, the suite still passed its 11 fixture-independent tests and skipped the three live tests whose removed 12x12 fixtures are intentionally no longer available.
- Ran reset-contract validation across all 256 genuine maps: every reset was 11x11, produced a `(505,)` observation contained by its Gym space, used action-space size 63,913 and catalog fingerprint `c849a4abf7b0bee073ccc56b63ae65917ea30e77068ad648c472130693dfe6e4`, generated legal actions, and reported zero contract failures. Legal actions after Phase-1 filtering ranged from 1 to 20 at reset.
- Before deleting the synthetic corpus, ran the same contract across all 256 Bardur-solo synthetic maps: every reset was 12x12 with `(597,)`, action-space size 89,305, fingerprint `6e0203396bd97a2def84d6802988f1322cd3c8ede908aaa594631e56667edaa0`, legal-action generation, and zero contract failures. Both directions of mixed-size reset failed deliberately rather than returning an observation under the wrong space.
- Verified cache separation with genuine-pool identity `10b94ae7055eba48ab07e5d15f5559741106274b28d0486ec9d25a39cb44c959` and synthetic-pool identity `f0666bf2e49b9276ca69586f55a3317c424e1b07296b80b3fcbd7eeebea65a51`; their complete validator fingerprints also differed. Unit tests confirmed stable identity for identical sorted contents and invalidation after changing one map's bytes.
- Ran the comprehensive Bardur feature validator on 11x11 successfully across all 12 categories, inspecting 17,976 valid legal actions with zero failures. Its 12x12 run passed all structural/semantic categories but did not encounter a `CAPTURE` in that deterministic sampling run; the focused capture validator independently passed on both geometries with 50 capture actions inspected per pool.
- Verified a local old 12x12 checkpoint is rejected by centralized metadata validation before model tensors are loaded. Its legacy sidecar lacks the new `observation_dim`, `action_space_n`, and `action_catalog_fingerprint` fields, so it correctly reports insufficient metadata instead of surfacing a PyTorch tensor-shape exception.
- Python syntax compilation and `git diff --check` passed for the compatibility sources. The genuine pool is not selected implicitly by unchanged wrapper defaults; explicit `POLYVISION_LEVEL_POOL_GLOB='levels/phase1_pool_bardur_real/*.csv'` remains required until a separate default-selection change is made.
- Completed the W&B-recorded genuine-map PPO validation run `Tribes-v0__ppo__1__1786565606` using the 11x11 pool contract and the 256-slot/42-feature `legal_features` interface. The run finished at global step 499,200 of 500,000 (99.8%) in 1,811 seconds with 20 environments x 128 rollout steps and a final recorded throughput of 291 SPS.
- The run's final W&B training-summary snapshot recorded T10 SPT 14, custom SPT return 14, four villages, average city level 2.25, 50 fog tiles cleared, 100% Organization research, 3.5 researched technologies, average second-city capture turn 6.5, 62.5% village capture, mean 16.899 valid actions, and explained variance 0.446. These are final retained training values rather than a standardized held-out evaluation; the run is therefore compatibility/throughput evidence, not a cross-version leaderboard claim.
- Registered the completed validation run in `model_run_benchmark_log.md` and advanced its canonical W&B source to `wandb_export_2026-08-12T22_17_35.485+01_00.csv` (28 runs). The earlier failed 128-slot attempt remains intentionally excluded from the Phase1-Map_Gen-027 benchmark identity.

## [Phase1-Map_Gen-026] - (2026-08-12)

### Scope
- This update is solely dedicated to making the raw Polytopia save extractor/harvester reliable. Its deliverable is a resumable corpus of intact, genuine `.state` files copied from games created by Polytopia itself; it does not yet make those saves consumable by PolyVision training.
- Plan the replacement of synthetic Java-generated Phase 1 training maps with a large offline corpus of maps generated by Polytopia itself and extracted from real `.state` save files.
- Retain fast CSV loading during training rather than generating a new map during every environment reset.
- Establish separate training, validation, and held-out test map sets so generalisation can be measured on genuine Polytopia maps that the agent has never encountered during training.
- Keep the Java generator available for development, regression testing, and deliberately synthetic maps, but stop treating it as the authoritative source of the Phase 1 training distribution.
- Implement the first bounded step of this direction as a Windows-only offline harvester for raw `.state` files. `.state` parsing, tile conversion, the replacement corpus itself, and all training/runtime changes remain outside this update.

### Rationale
- PolyVision currently relies on its own Java approximation of Polytopia's proprietary map-generation system. The generator exports maps as CSV files, and training repeatedly samples a predefined pool of 256 generated maps rather than generating a new map on every reset.
- Investigation of the Java generator found inaccuracies and implementation bugs, alongside parameters and generation rules inferred from community reverse-engineering rather than the actual game. Fixing known defects cannot establish that the resulting joint distribution of terrain, forests, mountains, villages, cities, resources, ruins, capitals, starting positions, and spatial relationships matches current Polytopia behavior.
- The existing approach therefore compounds the simulator-to-real-game gap through a multi-stage reconstruction: Polytopia generates a map, its undocumented rules are reverse engineered, those inferred rules are reimplemented in Java, and the reimplementation then produces the training data. Any discrepancy in that chain can create synthetic regularities that the RL agent may exploit but that do not transfer to the real game.
- A 256-map training pool is also small relative to millions of environment steps. Repeated exposure creates unnecessary potential for memorising particular layouts or overfitting to the pool instead of learning a policy that generalises across the real map distribution. Randomising selection order within the same pool does not increase its underlying diversity.
- A real save from the current version of Polytopia confirmed that a compressed `.state` file contains a separate representation of the entire initial game state, not only the area currently visible to the player. In the test save, all 121 tiles of an 11x11 map were recoverable even though only 25 tiles were initially visible.
- The recovered initial tile data contains the map information required by PolyVision, including terrain, forests, mountains, resources, villages, cities, ruins, ownership, capitals, coordinates, and other tile metadata. The format uses a small custom header followed by LZ4-compressed binary data, and existing open-source Polytopia tooling already understands enough of the format to make programmatic extraction feasible.
- Using the real generator's outputs removes map generation as a major source of simulator approximation. PolyVision would no longer need to assume that it has reproduced undocumented probabilities, placement constraints, correlations, starting-area guarantees, or generator quirks accurately.
- Offline extraction preserves the performance advantage of loading CSV maps during training while allowing the corpus to grow to thousands or potentially tens of thousands of genuine maps. Independent dataset splits then provide a defensible way to measure generalisation rather than performance on memorised training layouts.

### Proposed pipeline
```text
Polytopia starts a new game
        ↓
Polytopia generates the map
        ↓
.state save file is created
        ↓
Extract the InitialTileData
        ↓
Convert Polytopia tile IDs into PolyVision's map representation
        ↓
Export as a PolyVision CSV
        ↓
Add it to the training-map corpus
```

- The harvesting workflow should repeatedly create games with a controlled configuration, such as Bardur, Drylands, and a specified map size; safely copy each newly generated `.state` file into the raw corpus; and then start another game. Parsing and CSV export remain a separate future stage.
- Each source save and exported map should retain enough configuration and provenance metadata to reproduce, audit, deduplicate, and assign it deterministically to a dataset split.
- The intended corpus layout is conceptually:

```text
Training maps
Validation maps
Held-out test maps
```

### Update boundary and future work
- `[Phase1-Map_Gen-026]` ends at reliable acquisition and preservation of raw `.state` saves. The completed tool opens genuine Polytopia games through calibrated UI automation, detects and stabilizes the live save, copies it without modifying Polytopia's source file, verifies integrity and uniqueness, records provenance, and resumes interrupted harvesting. No part of this update interprets the compressed payload or changes which maps the RL environment loads.
- Future updates will implement the remaining stages independently and validate each boundary:
  1. identify and decode the custom `.state` header;
  2. decompress the LZ4 payload;
  3. parse the save structure and extract `InitialTileData` for the complete initial map;
  4. map official Polytopia terrain, feature, resource, village, city, ruin, ownership, capital, and coordinate identifiers into a canonical PolyVision representation;
  5. translate that canonical representation into the existing PolyVision CSV semantics with fidelity tests against known saves;
  6. build deduplicated training, validation, and held-out test corpora from harvested official maps;
  7. update the Phase 1 map-loading configuration to use those official-map CSV corpora and validate training compatibility and generalisation.
- The end goal is to completely replace the current synthetic Java map-generation output as the source of Phase 1 training maps with maps generated by official Polytopia. This removes the need for PolyVision to approximate proprietary generation probabilities and spatial rules in its training-data pipeline. The Java generator may remain as a development and synthetic-test utility, but it is not intended to remain authoritative once the official-map conversion and corpus pipeline is validated.
- Raw `.state` files remain the ground-truth source artifacts and must be retained after decoding and CSV conversion so conversions can be reproduced, audited, and regenerated as the parser evolves.

### Implemented
- Added the self-contained `tools/polytopia_harvester/` Windows utility:
  - `harvest.py` provides the `argparse` CLI, startup safety gate, countdown, foreground-window check, exact fixed-coordinate click cycle, bounded duplicate retries, graceful Ctrl+C/PyAutoGUI failsafe handling, progress reporting, and orchestration;
  - `calibration.py` interactively captures all eight required button coordinates from the current mouse position and records the current screen resolution;
  - `config.py` persists local coordinates, save/output directories, window-title expectation, and configurable UI/save timing; discovers UUID-independent `Singleplayer` directories; validates directory access; and fails on resolution mismatch;
  - `ui_controller.py` isolates PyAutoGUI, enables its upper-left-corner failsafe, and provides only calibrated named-button clicks;
  - `save_watcher.py` snapshots `.state` filename/size/modification/filesystem identity, detects both new files and same-name modifications, applies explicit timeouts, and requires a non-empty readable file to remain unchanged for the configured stability duration;
  - `manifest.py` implements sequential `map_000001.state` naming, resume discovery, SHA-256 indexing, exact-duplicate rejection, safe `copy2` to a temporary file, source/copy integrity verification, atomic final publication, and a per-success flushed/fsynced CSV manifest;
  - `progress.py` calculates historical and rolling-10-cycle averages, remaining duration, percentage, and local ETA without inventing an estimate before timing evidence exists.
- Added `tools/polytopia_harvester/README.md` covering installation, save discovery, calibration, usage, emergency stopping, resume behavior, integrity guarantees, operational constraints, and a five-stage manual end-to-end validation procedure.
- Added a minimal `pyautogui` requirements file and standard-library `unittest` coverage that never controls a real desktop.
- Increased the default and current local Start Game-to-OK delay from 1.5 to 4.0 seconds after manual observation showed that the OK dialog takes approximately 3.5 seconds to appear. The extra half-second margin prevents the fixed-coordinate OK click from being sent to the loading screen; this transition remains configurable for slower machines.
- After the first complete one-map harvest succeeded in 9.38 seconds, reduced the other fixed UI waits to improve harvesting throughput: the general inter-button delay changed from 0.5 to 0.25 seconds and the post-Exit-To-Menu wait changed from 1.0 to 0.5 seconds. The Start Game-to-OK delay remains 4.0 seconds because that dialog has a measured 3.5-second load time. These faster values require a small-batch validation before unattended use and remain configurable if the game begins missing transitions.
- Following the successful ten-map supervised batch, added a second aggressive timing reduction for another supervised test: Start Game-to-OK changed from 4.0 to the measured 3.5-second boundary, general inter-button waits changed from 0.25 to 0.125 seconds, and the post-Exit-To-Menu wait changed from 0.5 to 0.25 seconds. This removes the prior OK safety margin and therefore is not considered overnight-safe until a further batch confirms that load-time variance does not cause missed clicks; filesystem detection, stability checks, timeouts, and bounded failure behavior remain unchanged.
- The aggressive profile then clicked Pick before the Bardur selection transition was ready. Replaced the shared UI/game/menu delay fields with eight independently editable `click_delays` entries, each defined as the wait after its named click. Restored the delay after `bardur` from 0.125 to the previously successful 0.25 seconds while retaining the faster values elsewhere. This makes the timing model match the actual transition being protected and lets future tuning adjust one screen boundary without slowing the entire harvesting cycle.
- Final supervised timing tuning established the working profile on the calibrated machine: 0.005 seconds after New Game, Creative, Pick, OK, Settings, and Exit To Menu; 0.25 seconds after Bardur; and 3.5 seconds after Start Game. PyAutoGUI's independent 0.05-second per-call pause still applies, so the 0.005-second configured transitions retain a small real input interval. These values were promoted from the local calibration into the code defaults and README so later configuration creation does not revert to slower provisional timings.
- Changed both the startup historical estimate and live console average/ETA from a rolling 50-cycle window to the most recent 10 successful map cycles. The shorter window makes estimates adapt quickly to the finalized timing profile instead of remaining biased by early conservative calibration runs, while still smoothing normal per-map save-time variation.
- Added `.gitignore` rules for the local calibration file and the default `data/polytopia_maps/` raw corpus so genuine saves, manifests, and harvester logs are not accidentally committed.
- Kept the raw harvester independent of future decompression, `InitialTileData` parsing, and CSV conversion. No Java generator, RL environment, policy, rewards, observations, actions, training scripts, existing map CSV semantics, or gameplay simulation were changed.

### Validation
- The feasibility claim is based on the reported manual test of a current-version `.state` save: 121 initial tiles were recovered from an 11x11 game despite only 25 initially visible tiles.
- Parsed/byte-compiled every new harvester Python module successfully and verified the CLI help path without importing or controlling Polytopia.
- Added automated coverage for sequential naming, resume and target calculations, SHA-256 equality/duplicate rejection, manifest contents, ETA arithmetic, configuration round trips, missing-coordinate rejection, screen-resolution guarding, new-save detection, same-name modification detection, stability during simulated writes, and the exact click/snapshot/detect/copy/exit order.
- Ran all 13 dependency-free harvester unit tests successfully and completed a temporary-path `--dry-run` CLI smoke test without importing PyAutoGUI, moving the mouse, or writing harvested state/manifest data.
- Completed the manual one-map harvest successfully with the original conservative non-OK timings, producing `map_000001.state`, a valid manifest row, a clean return to the menu, and a measured cycle of approximately 9.38 seconds.
- Completed the manual resume/small-batch test after reducing the non-OK waits: the harvester detected the existing first map, resumed at index 2, and produced `map_000002.state` through `map_000010.state` in nine uninterrupted cycles of approximately 7.30-7.38 seconds each.
- Verified the resulting local dataset contains 10 non-empty sequential raw states and 10 manifest rows, all 10 SHA-256 values are unique, every manifest hash matches its stored raw file, and the manifest's mean recorded cycle time is approximately 7.419 seconds. This validates the basic calibrated cycle, save-change/stability path, copy integrity, manifest persistence, exact-duplicate check, progress reporting, and resume behavior on the current machine and UI layout.
- Completed further supervised tuning and resume runs through a target of 30 maps. The final four console cycles completed in approximately 5.12-5.16 seconds each; the corresponding manifest cycle measurements averaged approximately 5.002 seconds. A post-run integrity audit confirmed 30 non-empty sequential raw files, 30 manifest rows, 30 unique SHA-256 values, and zero missing-file or hash-mismatch issues. The overall manifest average across all conservative and tuned runs is approximately 6.036 seconds per map.
- Automated tests do not physically control Polytopia, but real calibrated UI harvesting was manually validated through 30 unique maps as recorded above. The emergency-stop behavior and a longer unattended batch should still be exercised before relying on an overnight harvest.
- Save decompression, `InitialTileData` parsing, tile-ID mapping, ownership/capital conversion, CSV fidelity, corpus scale, deduplication by map semantics, dataset split isolation, and end-to-end training compatibility remain future work and are not implied by raw-file harvesting tests.


## [Phase1-Data-025] - (2026-08-11)

### Scope
- Reduce legal-action tensor width defaults from 1024 to 256 across training and evaluation paths for tighter runtime/memory behavior while retaining sufficient capacity for the 133-action state observed in training.
- Harden legal-action filtering to explicitly remove unsupported city-wall level-up claims from the legal set.
- Align Java GUI initialization with loaded CSV maps to prevent accidental procedural-map fallback during single-tribe workflows.
- Align the live Bardur terrain/resource modifiers with the current `MapGen.md` specification without changing other tribes or the starting-area animal guarantee.
- Correct ruin exclusion so counted ruins occupy unique, non-adjacent map tiles.
- Rebuild the model-run benchmark log from the 2026-08-12 W&B export while preserving the canonical changelog-name-to-run-name mapping and making historical comparability limits explicit.

### Rationale
- The `1024` legal-slot default was inherited from the first sparse legal-action implementation as a deliberately generous safety bound. Carrying that full padded width through every environment observation, rollout buffer, legal-feature tensor, and policy evaluation wastes host/device memory and tensor work, so the initial Phase 1 change proposed `128`. A fixed-seed survey of all 256 Bardur-solo maps sampled 12,000 decision states and observed a maximum of `78`, and a 512-state checkpoint comparison found no greedy-action differences between 128- and 1024-slot padding. That sample did not cover the rarer state distribution reached during sustained policy training: tracked run `Tribes-v0__ppo__1__1786541745` (`ia432pug`) reached a real `legal_action_count=133` at step `1,832,960`, exceeded the 128-slot bound, and terminated through the intentional fail-fast guard. The result disproves `128` as a safe Phase 1 capacity and demonstrates that sampled padding equivalence cannot establish a capacity ceiling. The bound is therefore raised to `256`, which retains a fourfold reduction from 1024 and accommodates the observed state with 123 slots of headroom. This is a pragmatic bound, not proof that 256 is universal; the overflow guard remains in place, and future broader tasks must reassess it. Training, checkpoint metadata, environment tensors, evaluation, and operating documentation are changed together to avoid interface mismatches.
- The `ia432pug` run was scrapped as a completed benchmark because it terminated at 61.1% of its scheduled `2,997,760` steps rather than reaching the common endpoint. Its W&B history remains useful failure evidence, and its latest model-only checkpoint at 1,750,000 steps remains available for inspection, but the trainer did not save optimizer/progress state and has no true resume path. Treating the partial run or a warm-start continuation as the requested end-to-end benchmark would make its results non-comparable with an uninterrupted run.
- `CITY_WALL` is a combat-defense city bonus. Phase 1 intentionally excludes combat attacks and trains economy, exploration, village capture, and city growth through Turn 10, so selecting a wall consumes a city level-up choice and policy probability without advancing the scoped objective. Removing it from the legal set makes the task contract explicit and prevents the agent from learning or being evaluated on an unsupported choice. This is a Phase 1 policy restriction, not a claim that `CITY_WALL` is invalid in the full game; a later combat-capable phase must revisit the mask.
- `PythonEnv.openGui()` previously created its plumbing `viewerGame` from a procedural seed even after the runtime state had been initialized from a CSV level. That allowed the viewer's player/map topology to diverge from the `GameState` it displayed and could enter unsupported procedural-generation behavior for single-tribe maps. Reusing the loaded CSV gives rendering and debugging the same map source as training. The procedural path remains only as a compatibility fallback when the GUI is opened before `initFromLevel()` supplies a filename.
- `LevelGenerator` actively loads `pol_env/Tribes/terrainProbs.json` and applies its tribe multipliers through `getTribeProb(...)` in the terrain and resource quota paths. Bardur still carried legacy forest, fruit, crop, and animal values that contradicted `MapGen.md`; updating the live JSON makes the intended `0.8` forest and zero-crop profile effective while returning fruit and animals to normal multipliers. The separate Bardur `postGenerate(ANIMAL, FOREST, 2, capital)` branch remains unchanged because it is a local starting-area guarantee rather than a global resource multiplier.
- Ruin placement mistakenly passed `villageMap.get(ruin)` to `circle(...)`. That expression is placement state stored at the selected tile, not its map index, so the exclusion ring was applied near a low-numbered unrelated tile. The selected tile also needs explicit exclusion because `circle(center, 1)` returns only the surrounding ring. Marking the actual ruin tile and calling `circle(ruin, 1)` prevents both repeated selection of the same tile and adjacent ruins without altering the target counter or broader map-generation methodology.
- The trainer's `enable_step_diagnostics` flag currently gates several normal gameplay logging paths in addition to expensive debug telemetry. A long run launched with diagnostics disabled exposed only optimization, research, tactical-rate, and SPS charts; final SPT, unit count, stars, reward, non-end-turn rate, and related gameplay charts were absent. Training documentation must therefore treat diagnostics as required for comparable W&B runs until those metrics are decoupled in code, while retaining diagnostics-off mode for throughput-only profiling.
- Long training runs previously printed only average steps per second, requiring manual arithmetic to estimate completion. Deriving remaining time from the same cumulative SPS measurement adds negligible overhead and makes unattended-run planning easier. The calculation uses `num_iterations * batch_size`, the trainer's actual scheduled work, rather than the requested timestep value that may not be exactly divisible by a rollout batch.
- The previous `model_run_benchmark_log.md` preserved the essential model-name-to-run-folder mapping but did not contain the exported W&B configuration or result fields needed to understand what each historical run recorded. Folding the export into that document makes the available evidence auditable without discarding the established changelog identities. The runs span substantial changes to observations, legal-action capacity and features, action filtering, reward shaping, maps, telemetry, the Java bridge, and trainer behavior, so presenting their final W&B values as a leaderboard would be misleading. The revised document therefore separates final training-summary snapshots from dedicated multi-episode evaluation and states that defensible re-testing requires locating the producing commit, restoring its historical code and dependency environment, restoring the matching checkpoint metadata, and re-running the evaluation there.
- No replacement end-to-end training test will be run for `[Phase1-Data-025]`. While closing this update, a major impending project-direction change was identified that will materially alter the assumptions behind the present training setup. Spending another long run on the soon-to-be-superseded configuration would consume compute without producing a durable comparison. The exact new direction is intentionally not reconstructed here before it is specified; it will receive its own changelog rationale when scoped. This does not erase the targeted code/regression validation below or the failed 128-slot run, but it means this update is committed without a completed post-change training benchmark.

### Implemented
- Updated evaluation runtime defaults in `evaluate_brain.py`:
  - changed model metadata legal-action clamp behavior:
    - from `max_legal_actions = int(meta.get("max_legal_actions", 1024))`,
    - to `max_legal_actions = max(int(meta.get("max_legal_actions", 256)), 256)`.
  - effect:
    - default when metadata is absent is now `256` (previously `1024`),
    - metadata values below `256`, including the scrapped run's 128-slot sidecar, are raised to the current safe minimum before exporting `POLYVISION_MAX_LEGAL_ACTIONS`,
    - larger historical capacities such as `1024` remain respected rather than being narrowed during evaluation.
- Updated wrapper legal-action defaults and filter policy in `pol_env/Tribes/py/register_env.py`:
  - changed `MAX_LEGAL_ACTIONS_DEFAULT`:
    - from `1024`,
    - to `256`.
  - added explicit legal-action hard-mask in `_build_action_mask_and_mapping(...)`:
    - for actions with `type == "LEVEL_UP"`, resolve `levelup_choice`,
    - if `levelup_choice == "CITY_WALL"`, skip action from allowed legal set.
  - effect:
    - CITY_WALL level-up claims no longer enter padded legal-ID/mask/action-feature tensors.
- Updated Java bridge viewer initialization in `pol_env/Tribes/src/core/game/PythonEnv.java`:
  - added state field:
    - `private String loadedLevelFile = null;`
  - in `initFromLevel(...)`:
    - now stores `loadedLevelFile = filename` after map initialization.
  - in GUI setup path:
    - when `loadedLevelFile` is available, initializes `viewerGame` via `viewerGame.init(players, loadedLevelFile, 0L, gs.getGameMode())`.
    - retains previous generated-map fallback only when GUI starts before `initFromLevel(...)`.
  - effect:
    - GUI/viewer map source now matches the currently loaded CSV level by default,
    - reduces accidental procedural generation paths in single-tribe render/debug sessions.
- Updated PPO defaults in `py_rl/cleanrl/cleanrl/ppo.py`:
  - changed `Args.max_legal_actions`:
    - from `1024`,
    - to `256`.
  - changed `Agent(...)` constructor default `max_legal_actions`:
    - from `1024`,
    - to `256`.
  - effect:
    - trainer config and policy module defaults are consistent with wrapper/evaluation legal-slot sizing;
    - the initial 128-slot version was superseded after tracked run `ia432pug` encountered 133 legal actions and failed at step `1,832,960`.
- Updated the active Bardur values in `pol_env/Tribes/terrainProbs.json`:
  - `FOREST`: `1.0 -> 0.8`;
  - `MOUNTAIN`: remains `1.0`;
  - `FRUIT`: `1.5 -> 1.0`;
  - `CROPS`: `0.1 -> 0.0`;
  - `ANIMAL`: `2.0 -> 1.0`;
  - `ORE`: remains `1.0`;
  - no other tribe entries changed.
- Corrected ruin placement in `LevelGenerator.java`:
  - exclusion now uses the selected tile index through `circle(ruin, 1)` instead of the stored placement state;
  - the selected ruin tile itself is marked excluded because `circle(...)` does not include its center;
  - extracted the existing ruin-target formula into a package-private helper so regression coverage can compare actual unique tiles with the generator's intended target.
- Added `tests/java/core/levelgen/LevelGeneratorRegressionTest.java` as a dependency-free Java regression test for runtime Bardur modifiers, the independent starting-animal guarantee, deterministic ruin counts, uniqueness, and spacing.
- Corrected the README and efficient-training guide to require `--enable-step-diagnostics --step-diagnostics-log-every 3` for W&B comparison runs, list the charts currently gated by the flag, and label diagnostics-off commands as throughput-only.
- Expanded the per-iteration console SPS line with actual scheduled-step progress, percentage complete, duration ETA, and estimated local completion time.
- Rebuilt `model_run_benchmark_log.md` using `wandb_export_2026-08-12T14_08_14.427+01_00.csv`:
  - retained all 27 existing changelog/plain-English model labels and their exact W&B/run-folder identifiers;
  - added W&B state, creation date, logged-versus-planned steps, actor mode, legal-action interface, rollout configuration, and final reported SPS for every registered run;
  - added a separate table of final W&B training-summary snapshots for T10 SPT, custom SPT return, villages, city level, fog clearing, Organization research, technology count, and critic explained variance;
  - documented that these exported scalars are final retained W&B values rather than standardized run-wide evaluation means and must not be used alone to rank models;
  - separated the tracked 500-episode Organization-only-oracle comparison as stronger multi-episode evidence and recorded its protocol limitations;
  - added explicit comparability criteria and a required metadata/evaluation format for future benchmark entries;
  - added a prominent historical-compatibility warning explaining that old checkpoints may be impossible to compare or re-run correctly in the current environment and must instead be evaluated from a restored historical commit and environment.
- Updated `CHANGELOG.md` with this detailed `[Phase1-Data-025]` entry to keep source-control documentation synchronized with the current pending change set.

### Validation
- Passed `git diff --check` for the pending tracked changes.
- Parsed the changed Python modules successfully with Python's AST parser.
- Ran a read-only fixed-seed legal-capacity survey with the ceiling temporarily set to `1024`:
  - covered all 256 `phase1_pool_bardur_solo` maps;
  - sampled 12,000 decision states across 280 completed episodes;
  - observed legal-action counts: median `12`, p95 `37`, p99 `50`, p99.9 `63`, maximum `78`;
  - the maximum left 50 slots of apparent headroom below the initially proposed 128-slot capacity, but the later tracked run proved this sampled survey was not sufficient to establish a safe hard bound.
- Compared 128-slot and 1024-slot policy inputs on 512 states using the existing 6M legal-features checkpoint:
  - zero greedy global-action mismatches;
  - maximum valid-action logit absolute difference approximately `7.15e-7`;
  - maximum valid-action probability absolute difference approximately `5.96e-8`;
  - differences are within ordinary floating-point tolerance and show that unused padding did not materially change policy decisions in those sampled states; this comparison tested numerical equivalence, not whether every reachable legal set fits within 128 slots.
- Recorded the online tracked-run failure that invalidated the 128-slot proposal:
  - W&B run `ia432pug` / `Tribes-v0__ppo__1__1786541745` terminated at step `1,832,960` of `2,997,760` scheduled steps (61.1%);
  - Worker 18 exposed `legal_action_count=133`, triggering the expected `max_legal_actions=128` fail-fast exception;
  - gameplay metrics remained synced through approximately 1.833M steps and the latest saved model checkpoint remained at 1.75M steps;
  - the run was scrapped as the requested completed benchmark because it ended early and the checkpoint contains model weights only, without the optimizer and progress state required for a true continuation.
- Validated the replacement 256-slot configuration:
  - parsed `evaluate_brain.py`, `register_env.py`, and `ppo.py` successfully with Python's AST parser;
  - imported the live trainer, policy, and wrapper definitions and confirmed defaults of `256` for all three;
  - confirmed evaluator capacity resolution raises 128-slot metadata to `256` while continuing to respect historical 1024-slot metadata;
  - checked all current README and efficient-training commands use `--max-legal-actions 256`;
  - passed `git diff --check` apart from line-ending conversion notices.
- Compiled the complete Java source tree plus the new generator regression test successfully with `javac` and the existing `lib/json.jar` dependency.
- Ran `core.levelgen.LevelGeneratorRegressionTest` successfully:
  - verified all six Bardur multipliers through `LevelGenerator.getTribeProb(...)`;
  - verified the Bardur starting-area animal post-generation guarantee independently of the global animal multiplier;
  - verified the intended ruin count, unique tile count, and radius-1 spacing on fixed seeds `0` and `7` (which respectively exposed adjacent ruins and a duplicate-count shortfall before the fix).
- Parsed the updated PPO module successfully and verified duration formatting for zero, minute, hour, and multi-day ETA values.
- Reconciled the rebuilt benchmark document against both the previous registry and the W&B CSV export:
  - all 27 prior changelog-name-to-run-name mappings remain present and unchanged;
  - all 27 exported W&B rows map to registered runs;
  - no registered run is missing from the export and no export row is left unmapped;
  - both generated 27-row benchmark tables have consistent Markdown column counts;
  - `git diff --check -- model_run_benchmark_log.md` passed apart from the repository's existing LF-to-CRLF working-tree notice.
- Deferred at close-out:
  - no replacement long training run will be performed because the current training configuration is about to be superseded by a major separately scoped change;
  - targeted wrapper coverage for the `CITY_WALL` mask, a full 256-slot reset/rollout check, and the Java GUI smoke check remain unperformed and must not be inferred from the narrower validation above;
  - secondary diagnostic/evaluation tools that explicitly request the historical 1024-slot capacity remain unchanged pending the next training-design decision.

## [Phase1-Docs-024] - 2026-08-10

### Scope
- Replace the stale root `README.md` status document with a comprehensive guide to the currently implemented Phase 1 system.
- Make the distinction between implemented behavior, code-level defaults, recommended experiment configuration, optional diagnostics, and future roadmap work explicit.
- Bring setup, training, evaluation, profiling, and troubleshooting examples into alignment with the current 128-slot / 42-feature action interface.

### Implemented
- Rebuilt `README.md` as the primary current-capabilities and operating guide:
  - replaced the obsolete "Immediate Next Steps" and "strict enforcement in progress" status statements;
  - added a capability matrix covering the Java simulation, Py4J bridge, Gymnasium wrapper, Phase 1 task enforcement, map pools, solo play, stable global action IDs, legality-aware PPO actors, validation, evaluation, diagnostics, and profiling;
  - documented the implemented Bardur Turn 10 task, including:
    - 12x12 Drylands map-pool behavior,
    - the 128-map default Phase 1 pool,
    - the 256-map Bardur-solo pool,
    - deterministic round-robin and seeded-random selection,
    - the scripted Bardur opening,
    - wrapper-owned Turn 10 truncation,
    - optional Java-level solo/no-opponent mode,
    - automatic non-Bardur turn fast-forwarding when an opponent remains present;
  - documented the Phase 1 action policy and guardrails:
    - allowed economy/exploration/capture action families,
    - combat-attack exclusion,
    - out-of-bounds movement rejection,
    - CITY_WALL hard masking,
    - optional resource-upgrade filtering,
    - early village-acquisition and backtracking constraints;
  - added an end-to-end architecture description from PPO/evaluation clients through `TribesGymWrapper`, `TribesGymEnv`, Py4J, and the Java `PythonEnv` bridge;
  - documented both environment layers with current Python examples and explicit JVM cleanup guidance;
  - replaced the obsolete fixed-`Discrete(200)` / modulo-remapping description with the active deterministic global action catalog, dense masks, global-ID-to-Java-index mapping, and fail-fast canonicalization/collision behavior;
  - documented the current sparse legal-action tensors:
    - `legal_global_ids_padded`,
    - `legal_action_valid_mask`,
    - `legal_action_count`,
    - `legal_action_features_padded`,
    - 128-slot default capacity and overflow failure behavior;
  - documented all current legal-action feature categories and the 42-dimensional `v1_3_move_focus_plus_semantic_econ` schema;
  - documented the current observation vector, including the compatibility prefix, fog-masked resource channel, and appended normalized economy/city/research context;
  - documented dense SPT reward behavior, active exploration/village/capture/tactical shaping, intentionally zeroed historical hooks, and the optional terminal SPT bonus with its defaults;
  - documented the available episode, economy, research, tactical, legality, map, and profiling telemetry;
  - added current Windows PowerShell and Bash setup instructions for Java compilation, Python environment creation, and dependency installation;
  - added smoke-test commands, expected results, headless-rendering behavior, and a Windows `PYTHONUTF8=1` workaround for legacy console encoding failures;
  - documented PPO defaults and the three active actor modes:
    - `legal_only`,
    - `legal_features`,
    - `dense_debug`;
  - added current 128-slot short-run and full tracked/checkpointed training examples using the recommended Bardur-solo map pool;
  - documented strict validator caching, illegal/fallback failure thresholds, TensorBoard/W&B behavior, checkpoints, model files, action-interface metadata sidecars, videos, and SPS JSON outputs;
  - added behavioral-debug and SPS-profiling guidance that separates expensive diagnostics from long training runs;
  - documented current checkpoint inspection, Java rendering, human Turn 10 play, policy/oracle comparisons, per-map analysis, validators, and capture/village/coordinate audits;
  - added a consolidated environment-variable reference covering map selection, seeding, solo mode, legal-slot capacity, info modes, terminal reward, filtering, profiling, batching, assertions, reset logging, and equivalence checks;
  - added an explicit current-limitations section covering curriculum shaping, missing combat/self-play, scripted-opening constraints, JVM/vectorization cost, legal-slot capacity, partial map-generation parity, test coverage, headless rendering, stale historical documents, and unimplemented live-game/leaderboard work;
  - refreshed the project roadmap and labeled documentation by current, historical, hardware-specific, or partially stale status;
  - preserved and expanded upstream `polytopia_rl` and CleanRL lineage/attribution guidance.
- Verified the new README against the working repository:
  - confirmed every documented repository path exists;
  - checked PPO example flags and defaults against `python py_rl/cleanrl/cleanrl/ppo.py --help`;
  - confirmed the live trainer reports `max_legal_actions=128` and `legal_action_feature_dim=42`;
  - ran `git diff --check -- README.md` successfully;
  - confirmed Markdown code fences are balanced;
  - ran the documented `Tribes-v0` Gymnasium reset/step smoke test successfully with Windows UTF-8 console mode enabled.
- No engine, wrapper, trainer, evaluation, reward, or action-interface behavior was changed by this documentation update.

## [Phase1-Data-023] - 2026-05-14

### Scope
- Expand legal-action feature semantics from move-centric v1.1 to richer economy/research/city-upgrade aware v1.3 signals.
- Harden tech-state tracking across reset/invalid-action/fallback paths for Bardur-focused training episodes.
- Increase observation richness with fog-safe resource channels and normalized economy context features.
- Add focused validation tooling and troubleshooting records for feature correctness and runtime stability.

### Implemented
- Updated benchmark registry in `model_run_benchmark_log.md`:
  - added `Tribes-v0__ppo__1__1778695665 -> Phase1-Data-023 (6M)`.
- Expanded wrapper legal-action feature schema and economy diagnostics in `pol_env/Tribes/py/register_env.py`:
  - bumped `LEGAL_ACTION_FEATURE_VERSION` from `v1_1_move_focus` to `v1_3_move_focus_plus_semantic_econ`.
  - expanded `LEGAL_ACTION_FEATURE_NAMES` from `22` to `42` dimensions by appending semantic/economy slots:
    - research semantics:
      - `research_tech_id_norm`,
      - `research_is_organization`,
      - `research_is_forestry`.
    - resource semantics:
      - `resource_id_norm`,
      - `resource_is_animal`,
      - `resource_is_fruit`,
      - `resource_is_fish`,
      - `resource_is_crop`,
      - `resource_is_metal`.
    - build semantics:
      - `build_id_norm`,
      - `build_is_lumber_hut`,
      - `build_is_sawmill`.
    - level-up semantics:
      - `levelup_choice_id_norm`,
      - `levelup_is_workshop`.
    - economy/upgrade expectation semantics:
      - `expected_population_delta_norm`,
      - `expected_immediate_spt_delta_norm`,
      - `makes_level_up_available`,
      - `is_level_up_claim`,
      - `action_city_upgrade_progress_before_norm`,
      - `action_city_upgrade_ready_before`.
  - added `TRIBE_STARTING_TECH_BY_TYPE` lookup for fallback initialization of researched-tech state.
  - added reverse vocab mapping `_obs_idx_to_tech_name` for observation tech-flag decoding.
  - added wrapper state for selected-action prediction-vs-actual diagnostics:
    - `_last_selected_predicted_population_delta`,
    - `_last_selected_predicted_spt_delta`,
    - `_last_selected_city_id`.
  - added reset-time tech-state bootstrap:
    - `_initialize_episode_researched_tech_state(obs)` now seeds `_researched_techs_t10` from:
      - observed tech flags when available, else
      - tribe starting-tech defaults (Bardur starts with `HUNTING`).
  - reworked researched-tech reads to use effective tech sets:
    - added `_raw_obs_researched_techs(...)`,
    - added `_get_effective_researched_techs(...)`,
    - `_get_researched_tech_count(...)` and `_has_researched_tech(...)` now resolve through effective sets instead of raw index-only checks.
  - moved economy counter updates to post-Java-apply success path:
    - `_update_economy_counters_from_action(...)` now executes only after selected legal action is confirmed applied.
  - added selected-action economy prediction tracking in step info:
    - `selected_expected_population_delta`,
    - `selected_actual_population_delta`,
    - `selected_population_delta_abs_error`,
    - `selected_expected_immediate_spt_delta`,
    - `selected_actual_immediate_spt_delta`,
    - `selected_immediate_spt_delta_abs_error`,
    - `selected_expected_city_id`.
  - added tactical mistake counters for capture passivity:
    - `tm_end_turn_with_capture_available_num`,
    - `tm_end_turn_with_capture_available_den`.
  - appended new semantic/economy feature computation in both legal-feature builders:
    - `_compute_legal_action_feature_vector_reference(...)`,
    - `_compute_legal_action_feature_vector(...)`.
  - added helper layer for semantic decoding and economy expectation modeling:
    - `_parse_levelup_choice_from_action_repr(...)`,
    - `_normalize_vocab_index(...)`,
    - `_resolve_action_resource_type(...)`,
    - `_resolve_action_building_type(...)`,
    - `_resolve_action_tech_type(...)`,
    - `_resolve_action_levelup_choice(...)`,
    - `_resolve_action_city_id(...)`,
    - `_resolve_action_city_info(...)`,
    - `_city_upgrade_progress_from_city_info(...)`,
    - `_expected_population_delta_from_action(...)`,
    - `_expected_immediate_spt_delta_from_action(...)`,
    - `_summarize_action_economy_expectation(...)`.
  - expanded `_dict_to_array(...)` observation flattening:
    - preserves original 438-entry prefix for compatibility,
    - appends fog-safe visible-resource map block (`144` slots for 12x12 board),
    - appends normalized global economy/context features:
      - stars/SPT,
      - turn/turns-remaining (two variants),
      - org/forestry tech flags,
      - researched-tech count,
      - city-count/level/progress/ready-fraction features.
    - resulting expected observation length aligns to `597`.
- Updated diagnostics tool in `py_rl/cleanrl/cleanrl/legal_features_diagnostics.py`:
  - added dynamic legal-feature-dim inference:
    - `_infer_feature_dim(...)` checks `infos["legal_action_feature_dim"]` first, then env wrapper fallback.
  - `_extract_tensors(...)` now accepts inferred feature width instead of fixed `22`.
  - test harness agent construction now uses inferred `legal_action_feature_dim` for compatibility with widened feature vectors (`42`).
- Updated trainer plumbing in `py_rl/cleanrl/cleanrl/ppo.py`:
  - changed default `legal_action_feature_dim` to dynamic wrapper-derived value:
    - `int(getattr(TribesGymWrapper, "ACTION_FEATURE_DIM", 22))`.
  - updated `Agent(...)` constructor default to same dynamic feature-dim behavior.
  - added tactical capture-passivity aggregation counters:
    - `tm_end_turn_with_capture_available_num`,
    - `tm_end_turn_with_capture_available_den`.
  - added scalar logging:
    - `tactical_mistakes/end_turn_with_capture_available_rate`.
- Added troubleshooting record `docs/TROUBLESHOOTING.md`:
  - documented W&B chart incident where `global_step` axis was blank while `Step` axis worked,
  - recorded attempted mitigations and working resolution:
    - deleting problematic dashboard run and syncing as a new run ID,
  - included concrete command:
    - `wandb beta sync ".\run-pvh5hss7.wandb"`.
- Added feature-validation harness `py_rl/cleanrl/cleanrl/validate_bardur_features.py`:
  - validates expected obs/feature dimensions (`597` obs, `42` legal feature width),
  - verifies legacy first-22 legal features are preserved,
  - cross-checks slot alignment by recomputing feature vectors from decoded legal actions,
  - validates research/resource/build/level-up semantic feature bits,
  - validates city-upgrade expectation fields (`makes_level_up_available`, ready/progress),
  - validates fog-safe resource observation encoding,
  - validates tech-state lifecycle behavior across reset and invalid-action attempts,
  - validates selected predicted-vs-actual population/SPT delta diagnostics.
- Added focused capture validator `py_rl/cleanrl/cleanrl/validate_capture_features.py`:
  - validates CAPTURE slot semantics across up to `50` inspected capture actions,
  - enforces that appended semantic/economy feature tail remains zeroed on capture actions,
  - verifies capture-slot recomputed feature equality against reference builder,
  - executes chosen legal actions and confirms capture transitions through:
    - city-count increase,
    - captured-village counter increase,
    - or village-position transition evidence.
- Added JVM crash artifact `pol_env/Tribes/hs_err_pid67336.log`:
  - captured Java runtime out-of-memory startup failure:
    - `Native memory allocation (mmap) failed to map 532676608 bytes`,
    - error context: `G1 virtual space`,
  - records process/environment snapshot for postmortem analysis (JDK 21.0.8 hotspot, Windows 11 host, JVM flags/path context).
- Updated `CHANGELOG.md` with this detailed `[Phase1-Data-023]` entry to keep source-control documentation synchronized with the current pending change set.

## [Phase1-Data-022] - 2026-05-13

### Scope
- Improve end-to-end Phase-1 SPS instrumentation across Java bridge, Python wrapper, and PPO trainer timing/reporting.
- Add fast-path legal-action batching and optional equivalence checks to validate behavior parity with legacy per-action JSON flow.
- Add solo/no-opponent execution mode controls to stabilize single-tribe throughput experiments.
- Add generated profiling outputs, validator snapshots, and a new 12x12 Bardur phase-1 level pool for data-driven iteration.

### Implemented
- Updated Java bridge wrapper behavior and profiling toggles in `pol_env/Tribes/py/gym_env.py`:
  - added runtime env switches:
    - `POLYVISION_SOLO_NO_OPPONENT_MODE`,
    - `POLYVISION_PROFILE_SPS`,
    - `POLYVISION_BATCH_LEGAL_ACTION_FETCH`,
    - `POLYVISION_BATCH_LEGAL_FETCH_EQUIV_CHECK`,
    - `POLYVISION_BATCH_LEGAL_FETCH_EQUIV_CHECK_EVERY_N_STEPS`.
  - added per-step/per-legal-call profiling state:
    - `_list_actions_call_count`,
    - `_last_step_profile`,
    - `_last_list_actions_profile`.
  - instrumented `step(...)` with detailed timing buckets for Java apply, parsing, legal regeneration, reward assembly, and info construction.
  - split legal action fetch paths into:
    - `_list_actions_legacy(...)` (existing per-action JSON path),
    - `_list_actions_batch(...)` (new `listActionsJsonBatch()` array payload path).
  - added optional batch-vs-legacy equivalence assertion path to catch raw action mismatches during rollout.
- Expanded wrapper-level instrumentation and legality diagnostics in `pol_env/Tribes/py/register_env.py`:
  - expanded `info_mode` handling to include `"train"` in addition to `"fast"` and `"debug"`.
  - added profiling controls:
    - `POLYVISION_PROFILE_SPS`,
    - `POLYVISION_PROFILE_EVERY_N_STEPS`.
  - added feature/legal-equivalence validation controls:
    - `POLYVISION_FEATURE_EQUIV_CHECK`,
    - `POLYVISION_LEGAL_SUMMARY_EQUIV_CHECK`,
    - `POLYVISION_LEGAL_SUMMARY_EQUIV_CHECK_EVERY_N_STEPS`,
    - `POLYVISION_FILTER_EQUIV_CHECK`,
    - `POLYVISION_FILTER_EQUIV_CHECK_EVERY_N_STEPS`,
    - `POLYVISION_BATCH_LEGAL_FETCH_EQUIV_CHECK`,
    - `POLYVISION_BATCH_LEGAL_FETCH_EQUIV_CHECK_EVERY_N_STEPS`.
  - added and wired legal-summary/equivalence helpers:
    - `_build_step_legal_action_summary(...)`,
    - `_assert_legal_summary_equivalence(...)`.
  - added village-lookup optimization helpers used by tactical/legal scans:
    - `_build_village_lookup_mask(...)`,
    - `_owned_units_on_visible_uncaptured_village_without_capture_from_sets(...)`,
    - updated `_is_move_to_visible_uncaptured_village(...)` call paths to support precomputed lookup data.
  - added high-granularity `profile_env_reset_*` and `profile_env_step_*` metrics into `info` payload for trainer-side aggregation, including:
    - pre/post fast-forward timing,
    - Java apply sub-stage timing,
    - post-legal filtering/canonicalization/mask-build timing,
    - reward subcomponent timing,
    - info/diagnostic payload build timing,
    - legal-action count and raw-character volume counters.
- Updated Java game-state invalidation support in `pol_env/Tribes/src/core/game/GameState.java`:
  - added `invalidateComputedActions()` to force recomputation of cached legal-action sets after manual turn-state rewrites.
- Updated Java Python bridge API and solo-turn behavior in `pol_env/Tribes/src/core/game/PythonEnv.java`:
  - added solo mode state and accessors:
    - `soloNoOpponentMode`,
    - `setSoloNoOpponentMode(boolean enabled)`,
    - `getSoloNoOpponentMode()`.
  - refactored action serialization with `buildActionJsonObject(...)` to centralize per-action JSON formatting.
  - added `listActionsJsonBatch()` returning one JSON array payload for all legal actions.
  - updated `stepByIndex(...)` end-turn behavior for solo/single-tribe runs:
    - when solo mode is enabled and selected action is `END_TURN`, prevents unintended game-over termination,
    - invalidates cached actions and reinitializes turn/action state to continue training progression.
- Added trainer-side SPS profiling pipeline in `py_rl/cleanrl/cleanrl/ppo.py`:
  - added env-flag helpers:
    - `_env_flag_bool(...)`,
    - `_env_flag_int(...)`.
  - added profiling/stat primitives:
    - `_TimerStats`,
    - `_ScalarStats`,
    - `SPSProfiler` with timer/scalar key maps for environment/trainer stages.
  - added run-time profiler controls:
    - `POLYVISION_PROFILE_SPS`,
    - `POLYVISION_PROFILE_EVERY_N_STEPS`,
    - `POLYVISION_PROFILE_WRITE_JSON`,
    - `POLYVISION_PROFILE_OUTPUT_DIR` (default `outputs/sps_profiles`).
  - integrated profiler measurements across:
    - env reset/step,
    - tensor conversion and rollout extraction,
    - policy/value forward timing,
    - PPO update timing,
    - logging/checkpoint/final-save timing.
  - added scalar handling updates:
    - blocklisted `reward/terminal_spt_bonus` from default scalar passthrough in `log_scalar`,
    - added explicit `economy/episode_end_village_capture_pct_t10` logging path from episode-end infos.
  - added end-of-run profile summary and JSON emission (file names: `sps_profile_<run_name>.json`).
- Added runbook `EFFICIENT_TRAINING_RUN.md`:
  - documents three operating modes (full training, debug, SPS profiling),
  - provides concrete PowerShell command templates with environment flags,
  - records SPS bottleneck hierarchy and a checklist for high-throughput runs,
  - includes guidance on offline W&B sync workflow.
- Added validator cache artifacts under `.cache/action_validator`:
  - `20d1149fe7357ccaf8f0f877999fc2b8ea529d848237c5cfef22bde05e885041.json`:
    - `checked_states=100`, `passed=true`.
  - `2d9aead549c836fe65ff614ff08147cce3b1a5983fe95dccb3b75cd81b35dfc0.json`:
    - `checked_states=10000`, `passed=true`.
  - `da6b5e6cb44fbccf7df9c27d85a8afeddc974d00686cf2da7ede7b6fcf74d40a.json`:
    - `checked_states=100`, `passed=true`.
  - `e43fbbdee14a6623e837c98e1d44188b08d3cfe94e2b4b190a13e131362a51b2.json`:
    - `checked_states=10000`, `passed=true`.
  - each cache snapshot stores action-interface fingerprint payloads/hashes for replay-safe validation reuse against current wrapper/bridge states at capture time.
- Added Phase-1 level pool data in `pol_env/Tribes/levels/phase1_pool_bardur_solo`:
  - new files `phase1_12x12_pool_000.csv` through `phase1_12x12_pool_255.csv` (`256` total CSV maps),
  - each file provides a 12x12 tile-grid map layout encoded in the existing terrain/resource token format used by the Java/Python environment loaders.
- Updated benchmark registry in `model_run_benchmark_log.md`:
  - added `Tribes-v0__ppo__1__1778673883 -> Phase1-Data-022 (1M)`.
- Updated `CHANGELOG.md` with this detailed `[Phase1-Data-022]` entry to keep source-control documentation synchronized with the full pending change set.

## [Phase1-Data-021] - 2026-05-12

### Scope
- Refine Phase-1 wrapper control over resource-gather legality filtering and truncation timing.
- Add human-in-the-loop wrapper play tooling for legal-action inspection and manual stepping.
- Record new validator cache snapshots and human play session output artifacts.

### Implemented
- Updated wrapper configuration and step semantics in `pol_env/Tribes/py/register_env.py`:
  - added `RESOURCE_GATHER_UPGRADE_FILTER_ENABLED_DEFAULT = False`.
  - added runtime env switch:
    - `POLYVISION_RESOURCE_GATHER_UPGRADE_FILTER_ENABLED` parsed into `_resource_gather_upgrade_filter_enabled`.
  - made resource-gather legality gating conditional:
    - `RESOURCE_GATHERING` actions are filtered by `_is_resource_gather_legal_for_upgrade(...)` only when the new runtime toggle is enabled.
    - when toggle is disabled, resource-gather actions are no longer auto-pruned by upgrade-feasibility logic.
  - adjusted Python-side T10 truncation boundary:
    - changed internal truncation check from `turn_count >= MAX_TURNS` to `turn_count > MAX_TURNS`,
    - documented turn-index behavior after the scripted Bardur opening (reset starts at Turn 2),
    - effect: truncation now occurs after completing Bardur Turn 10.
  - exposed runtime filter flag in episode info:
    - added `resource_gather_upgrade_filter_enabled` to `info` payload.
- Added human wrapper runner utility `tools/play_human_t10_wrapper.py`:
  - provides interactive legal-action driving over `TribesGymWrapper` using global action IDs.
  - prints per-step state summary:
    - turn, SPT, stars, city count, unit count, map/seed when available.
  - supports paged legal-action browsing with compact action summaries and detail inspection.
  - supports action selection via:
    - list index,
    - global action ID (`g <gid>`),
    - random pick (`r` / `--auto-random`).
  - includes optional map/visual output:
    - ANSI map display in terminal (`--show-ansi-map`),
    - Java renderer window updates (`--render-java`).
  - includes optional run log persistence (`--save-json`) to `outputs/human_wrapper_runs`.
  - captures step history and final info snapshot in saved session payload.
- Added validator cache artifacts under `.cache/action_validator`:
  - `b30499c4eb7fb352fc36be312ec5342700f0416eed1b0a560d4339522eca71ef.json`,
  - `09b0d252751b4d5cf286ba890b1750afbd63e96fb4c94e34b42e83421801e884.json`.
  - both records:
    - indicate `passed: true`,
    - include full fingerprint payloads for `actor_mode=legal_features`, `states=10000`, `max_legal_actions=1024`, `legal_action_feature_dim=22`,
    - capture updated `register_env.py` hash states and Java action-tree hashes for validator cache reuse.
- Added human wrapper run outputs in `outputs/human_wrapper_runs`:
  - `human_run_20260509_200129.json`:
    - short/early session with `history_count=0` (no executed wrapper steps),
    - includes config/final-info scaffold for run traceability.
  - `human_run_20260509_201725.json`:
    - interactive session with `history_count=33` executed steps,
    - final snapshot includes:
      - `turn_count=10`,
      - `spt=10.0`,
      - `city_count=3`,
      - `stars=5`.
  - both files include run timestamps, config block, final info payload, and per-step history list (when actions were executed).
- Updated benchmark registry in `model_run_benchmark_log.md`:
  - added `Tribes-v0__ppo__1__1778358997 -> Phase1-Data-021 (2M)`.
- Updated `CHANGELOG.md` with this detailed `[Phase1-Data-021]` entry to keep source-control documentation synchronized with the update.

## [Phase1-Learning-020] - 2026-05-09

### Scope
- Add tactical-mistake telemetry and optional terminal SPT bonus shaping for Phase-1 learning runs.
- Expand PPO logging to track tactical error rates and terminal-SST decomposition signals.
- Add tooling to compare an Organization-only oracle against the latest PPO checkpoint and validate terminal SPT bonus behavior.
- Record generated benchmark/evaluation artifacts for reproducibility.

### Implemented
- Updated reward shaping and telemetry in `pol_env/Tribes/py/register_env.py`:
  - added terminal reward configuration defaults:
    - `TERMINAL_SPT_REWARD_ENABLED_DEFAULT = False`,
    - `TERMINAL_SPT_BASE_WEIGHT_DEFAULT = 1.0`,
    - `TERMINAL_SPT_OVER_10_WEIGHT_DEFAULT = 2.0`,
    - `TERMINAL_SPT_OVER_15_WEIGHT_DEFAULT = 3.0`.
  - added new tactical move shaping constants:
    - `MOVE_ONTO_VISIBLE_NEUTRAL_VILLAGE_REWARD = 5.0`,
    - `MOVE_MISS_VISIBLE_NEUTRAL_VILLAGE_PENALTY = 2.0`.
  - added terminal reward runtime state and env-var parsing:
    - `_terminal_spt_reward_enabled`,
    - `_terminal_spt_base_weight`,
    - `_terminal_spt_over_10_weight`,
    - `_terminal_spt_over_15_weight`,
    - `_terminal_spt_bonus_applied_this_episode`.
  - added generic env parsing helpers:
    - `_parse_float_env(...)`,
    - `_parse_bool_env(...)`.
  - introduced optional terminal SPT bonus at T10 truncation:
    - applies once per episode when `POLYVISION_TERMINAL_SPT_REWARD_ENABLED` is enabled,
    - computes components:
      - `terminal_spt_base_component = base_weight * final_spt`,
      - `terminal_spt_over_10_component = over10_weight * max(final_spt - 10, 0)`,
      - `terminal_spt_over_15_component = over15_weight * max(final_spt - 15, 0)`,
    - adds `terminal_spt_bonus` to final reward.
  - added tactical-window bookkeeping before action application:
    - tactical window condition: combat-disabled, turn <= `MAX_TURNS`, city_count < 4,
    - detects legal opportunities:
      - capture available,
      - level-up available,
      - resource gather that completes city upgrade available,
      - move onto visible neutral village available,
      - any useful move available (village-targeting, fog-revealing, or village-distance reducing).
  - added tactical mistake numerator/denominator counters emitted each step:
    - `tm_missed_move_onto_visible_village_num`,
    - `tm_move_onto_visible_village_available_den`,
    - `tm_ignored_capture_num`,
    - `tm_capture_available_den`,
    - `tm_end_turn_with_level_up_num`,
    - `tm_level_up_available_den`,
    - `tm_missed_city_upgrade_completion_num`,
    - `tm_completion_gather_available_den`,
    - `tm_move_off_neutral_village_before_capture_num`,
    - `tm_unit_on_neutral_village_capture_illegal_den`,
    - `tm_end_turn_with_useful_move_num`,
    - `tm_useful_move_available_den`.
  - added explicit tactical move reward/penalty branch:
    - reward when selected move enters visible neutral village during tactical window,
    - penalty when selected move misses an available move-onto-visible-village option.
  - added step info fields for terminal bonus decomposition:
    - `terminal_spt_reward_enabled`,
    - `terminal_spt_bonus`,
    - `terminal_final_spt`,
    - `terminal_spt_base_component`,
    - `terminal_spt_over_10_component`,
    - `terminal_spt_over_15_component`.
  - added debug reward field:
    - `reward_move_onto_visible_neutral_village_tactical`.
  - added helper methods for tactical opportunity detection:
    - `_resource_gather_action_completes_city_upgrade(...)`,
    - `_move_action_reveals_any_fog(...)`.
- Expanded PPO metric logging in `py_rl/cleanrl/cleanrl/ppo.py`:
  - added per-iteration accumulators for all tactical mistake numerator/denominator counters.
  - added always-on tactical counter ingestion each env step via `_extract_vector_field(...)`.
  - extended episode-end telemetry collection with terminal bonus fields:
    - collects `terminal_spt_bonus` from done/final info,
    - tracks derived `final_spt_over_10` and `final_spt_over_15`.
  - added scalar logs:
    - `reward/terminal_spt_bonus`,
    - `charts/final_spt_t10`,
    - `charts/final_spt_over_10`,
    - `charts/final_spt_over_15`.
  - added tactical-mistake rate logs at iteration end:
    - `tactical_mistakes/missed_move_onto_visible_village_rate`,
    - `tactical_mistakes/ignored_capture_rate`,
    - `tactical_mistakes/end_turn_with_level_up_available_rate`,
    - `tactical_mistakes/missed_city_upgrade_completion_rate`,
    - `tactical_mistakes/move_off_neutral_village_before_capture_rate`,
    - `tactical_mistakes/end_turn_with_useful_move_available_rate`.
- Added evaluation harness `tools/eval_org_only_oracle_vs_ppo.py`:
  - loads latest or explicit `.cleanrl_model` and action-interface metadata,
  - infers actor mode from sidecar/state-dict fallback,
  - evaluates paired episodes for:
    - `ppo_latest`,
    - `oracle_org_only` (rule policy prioritizing Organization research, captures, village-progress moves, and constrained economy actions),
  - emits per-episode rows with map/seed/turn and economy/research metrics,
  - writes comparison outputs:
    - `per_episode_results.csv`,
    - `summary.json`,
    - `report.md`,
  - prints PPO-vs-oracle comparison table in terminal.
- Added smoke test `tools/smoke_test_terminal_spt_reward.py`:
  - runs matched seeded episodes with terminal bonus disabled vs enabled,
  - validates:
    - non-terminal reward parity,
    - exactly one enabled bonus event on terminal step,
    - disabled run has zero terminal bonus,
    - observed bonus equals configured closed-form expectation,
    - terminal reward delta equals terminal bonus,
    - component sum (`base + over10 + over15`) matches observed bonus.
- Added validator cache artifact:
  - `.cache/action_validator/1a4fad466b164a5386eb6dbd670f3659312bd23b53832ab05209a94416fb18a9.json`
  - captures strict action-interface validation pass over `10000` states with updated file fingerprint payload.
- Added oracle-vs-ppo evaluation outputs under `outputs/org_only_oracle_vs_ppo`:
  - run `run_20260509_101915`:
    - `summary.json` + `report.md` + `per_episode_results.csv` (`17` lines: header + `16` rows for `8` paired episodes),
    - reported verdict: tie on mean final SPT (`9.000` vs `9.000`).
  - run `run_20260509_104703`:
    - `summary.json` + `report.md` + `per_episode_results.csv` (`1001` lines: header + `1000` rows for `500` paired episodes),
    - reported verdict: PPO beats oracle on mean final SPT (`10.518` vs `8.790`),
    - includes comparative city-count/research/harvest/fog metrics.
- Updated benchmark registry in `model_run_benchmark_log.md`:
  - added `Tribes-v0__ppo__1__1778260387 -> Phase1-Data-019 (600K)`,
  - added `Tribes-v0__ppo__1__1778266653 -> Phase1-Data-019 (5M)`,
  - added `Tribes-v0__ppo__1__1778324123 -> Phase1-Learning-020 (1.5M)`.
- Updated `CHANGELOG.md` with this detailed `[Phase1-Learning-020]` entry to keep source-control documentation synchronized with the update.

## [Phase1-Data-019] - 2026-05-09

### Scope
- Audit and harden coordinate-frame handling between Python wrappers and Java runtime observations.
- Add full-visibility observation plumbing for diagnostics and action-legality forensics.
- Expand Phase-1 telemetry and trainer logging around research/economy timing.
- Add focused audit/evaluation scripts plus validator cache artifacts for reproducible investigation.

### Implemented
- Updated observation bridge in `pol_env/Tribes/py/gym_env.py`:
  - added `get_observation(full_visibility: bool = False)`:
    - default path returns fog-of-war constrained `observationJson()`,
    - diagnostic path returns full-visibility `observationJsonFull()`.
- Refactored Java observation serialization in `pol_env/Tribes/src/core/game/PythonEnv.java`:
  - extracted shared serializer `observationJsonFromState(GameState state)`,
  - preserved existing fogged path via `observationJson()` using `gs.copy(activeTribeID)`,
  - added diagnostic full-state path `observationJsonFull()` using live `gs`,
  - clarified comments that full visibility is diagnostic-only and not training-safe.
- Extended and corrected wrapper diagnostics/telemetry in `pol_env/Tribes/py/register_env.py`:
  - set village-hold shaping terms to zero for diagnostics-only runs:
    - `HOLD_NEUTRAL_VILLAGE_END_TURN_REWARD = 0.0`,
    - `MOVE_OFF_NEUTRAL_VILLAGE_WHEN_CAPTURE_ILLEGAL_PENALTY = 0.0`.
  - added turn/economy counters (reset on episode init/reset):
    - `_turn_forestry_researched`, `_turn_organization_researched`,
    - `_researched_techs_t10`,
    - `_animals_harvested_t10`, `_fruit_harvested_t10`,
    - `_lumber_huts_built_t10`, `_sawmills_built_t10`,
    - `_forests_cleared_t10`.
  - added `_update_economy_counters_from_action(...)` and wired it into step action execution:
    - records research timing by action stream,
    - counts resource gathering/build/clear-forest events through T10.
  - added parsing helpers for action-repr fallback:
    - `_parse_tech_type_from_action_repr(...)`,
    - `_parse_building_type_from_action_repr(...)`.
  - expanded `info` payload on reset/step with new economy counters:
    - `animals_harvested_t10`,
    - `fruit_harvested_t10`,
    - `lumber_huts_built_t10`,
    - `sawmills_built_t10`,
    - `forests_cleared_t10`.
  - shifted research telemetry source from obs tech arrays to tracked executed actions:
    - `techs_researched = len(_researched_techs_t10)`,
    - `forestry_researched = "FORESTRY" in _researched_techs_t10`,
    - `organization_researched = "ORGANIZATION" in _researched_techs_t10`,
    - added `turn_forestry_researched`, `turn_organization_researched`.
  - added neutral-village hold diagnostics in debug info:
    - `reward_hold_neutral_village_end_turn`,
    - `reward_move_off_neutral_village_when_capture_illegal`,
    - `unit_on_neutral_village_capture_illegal`,
    - `unit_on_neutral_village_capture_illegal_count`,
    - `end_turn_while_unit_on_neutral_village`,
    - `moved_off_neutral_village_before_capture`.
  - normalized village-target coordinate logic to Java/runtime `(x,y)` only:
    - removed dual `(x,y)/(y,x)` matching from village move/capture checks,
    - removed swapped-distance fallback in `_min_manhattan_distance(...)`.
  - added explicit board-coordinate helper layer:
    - `_board_get_by_java_coord(...)`, `_board_get_int_by_java_coord(...)`,
    - `_board_get_by_py_coord(...)`,
    - `java_to_py_coord(...)`, `py_to_java_coord(...)`.
  - updated `_board_dimensions_from_obs(...)` semantics and docs:
    - treats board arrays as `board[x][y]`,
    - returns `(width_x, height_y)` in Java/runtime frame.
  - moved fog/reveal helpers to Java-coordinate indexing:
    - `_count_adjacent_fog_tiles(...)`,
    - `_estimate_newly_revealed_tiles_if_move(...)`,
    - `_tile_has_adjacent_fog(...)`.
  - hardened visible-uncaptured-village detection:
    - `_get_visible_uncaptured_village_positions(...)` now excludes city-actor occupied coords,
    - added `_validate_visible_uncaptured_villages(...)`,
    - added `_city_actor_at_java_coord(...)`,
    - added `_unit_has_any_legal_move_or_capture(...)`,
    - optional strict assertion gate via `POLYVISION_STRICT_COORD_ASSERT`.
  - added capture/hold helper methods:
    - `_legal_capture_unit_ids(...)`,
    - `_owned_units_on_visible_uncaptured_village_without_capture(...)`.
- Extended trainer diagnostics and validation caching in `py_rl/cleanrl/cleanrl/ppo.py`:
  - added args:
    - `step_diagnostics_log_every`,
    - `validation_cache_enabled`,
    - `force_revalidate_action_interface`.
  - added validator fingerprint/cache pipeline:
    - `_hash_file_sha256(...)`,
    - `_build_action_validator_fingerprint(...)`,
    - extended `_validate_action_interface(...)` to:
      - include actor/config dimensions in cache key,
      - hash `ppo.py`, `register_env.py`, `PythonEnv.java`, and all Java action files,
      - read successful cache hits from `.cache/action_validator/<fingerprint>.json`,
      - write pass records with coverage flags and fingerprint payload.
  - added runtime guard: `step_diagnostics_log_every > 0`.
  - added always-on episode-end research logging even when step diagnostics are disabled:
    - `research/episode_end_techs_researched_t10`,
    - `research/episode_end_forestry_researched_t10_rate`,
    - `research/episode_end_organization_researched_t10_rate`,
    - `research/avg_turn_forestry_researched`,
    - `research/avg_turn_organization_researched`.
  - throttled high-frequency diagnostic scalar logging by `step_diagnostics_log_every`.
  - expanded step-diagnostics episode-end aggregations with new economy metrics:
    - `economy/episode_end_animals_harvested_t10`,
    - `economy/episode_end_fruit_harvested_t10`,
    - `economy/episode_end_lumber_huts_built_t10`,
    - `economy/episode_end_sawmills_built_t10`,
    - `economy/episode_end_forests_cleared_t10`.
- Added targeted audit script `py_rl/cleanrl/cleanrl/audit_capture_legality_pipeline.py`:
  - replays wrapper filter stages to locate where `CAPTURE` disappears,
  - inspects Java runtime internals via reflection (`gs`, unit/tile fields),
  - prints six-part forensic case traces,
  - aggregates causal buckets/rates and emits verdict bucket (`A`-`E`).
- Added targeted audit script `py_rl/cleanrl/cleanrl/audit_distance_zero_no_capture.py`:
  - audits "distance-zero to visible village but no capture" cases,
  - tracks same-unit next-turn outcomes and capture availability transitions,
  - attributes rates to swapped-coordinate false positives, active-tribe timing, and freshness/tile conditions.
- Added targeted audit script `py_rl/cleanrl/cleanrl/audit_target_contains_visible_village.py`:
  - audits `target_contains_visible_uncaptured_village` feature truth cases,
  - logs direct/swapped/non-candidate target matches,
  - prints per-case mismatch diagnostics and summary cause histogram.
- Added targeted audit script `py_rl/cleanrl/cleanrl/audit_visible_village_targets.py`:
  - audits candidate village classification against enemy cities/units/capital occupancy,
  - tracks targetable-vs-capturable mismatch rates,
  - reports distance-zero no-capture and feature-target drift statistics.
- Added diagnostic evaluator `py_rl/cleanrl/cleanrl/evaluate_no_fog_runtime_village_greedy.py`:
  - implements a no-fog runtime-visible greedy selector with capture/move/economy priorities,
  - includes wait-event before/after traces for "hold on neutral village" scenarios,
  - emits extended T10 SPT/city/fog/research/hold behavior summary metrics.
- Added baseline evaluator `py_rl/cleanrl/cleanrl/evaluate_visible_greedy_movement.py`:
  - implements legal-slot feature-scored visible-info greedy policy,
  - reports T10 performance and selected-move feature statistics.
- Added privileged oracle evaluator `py_rl/cleanrl/cleanrl/privileged_nearest_village_oracle.py`:
  - parses hidden villages from level CSVs,
  - runs oracle move selection against hidden targets,
  - performs coordinate-transform evidence validation (`identity` vs `swapped`),
  - prints before/after metric comparisons and optional failed-episode traces.
- Added validator cache artifacts under `.cache/action_validator`:
  - `468820aab7df46cf8e7c7ce0fc42c3ed7ec3261a4f8c92b20b716914ee71c4d5.json`,
  - `e148dd1a241b0dba32dff8cbbb8f7fb967db9aeb68241c23b2f9f20c9b19de70.json`,
  - `e2b23c19e26c5172b849f12ef5a3c158c150136897c73ca32c8635e8d0bf0151.json`.
  - each cache record stores validator fingerprint payload, coverage flags, checked-state count, and pass status.
- Updated `CHANGELOG.md` with this detailed `[Phase1-Data-019]` entry to keep source-control documentation synchronized with the update.

## [Phase1-Data-018] - 2026-05-08

### Scope
- Add per-legal-action engineered feature tensors to the Tribes wrapper action interface.
- Extend PPO with a new legal-slot policy mode that consumes those action features.
- Add dedicated diagnostics tooling for feature-shape, wiring, influence, and action-quality checks.

### Implemented
- Updated legal-action interface metadata and feature extraction in `pol_env/Tribes/py/register_env.py`:
  - added legal-feature schema constants:
    - `LEGAL_ACTION_FEATURE_VERSION = "v1_1_move_focus"`,
    - `REVEAL_CLIP = 12.0`,
    - `ADJ_FOG_MAX = 8.0`,
    - `LEGAL_ACTION_FEATURE_NAMES` (22-feature ordered tuple),
    - `ACTION_FEATURE_DIM = len(LEGAL_ACTION_FEATURE_NAMES)`.
  - reset and step `info` payloads now include:
    - `legal_action_features_padded` (shape `[max_legal_actions, ACTION_FEATURE_DIM]`, `float32`),
    - `legal_action_feature_dim`,
    - `legal_action_feature_version`.
  - added padded feature builder:
    - `_build_legal_action_features_padded(...)`:
      - aligns slot-wise with `legal_global_ids_padded` and `legal_action_valid_mask`,
      - uses legal-ID to raw-action mapping,
      - leaves invalid/padded slots as zero vectors.
  - added per-action featurizer:
    - `_compute_legal_action_feature_vector(action, obs)`:
      - move features:
        - move indicator,
        - normalized newly revealed fog tiles,
        - normalized adjacent fog count at destination,
        - normalized adjacent fog delta (`dst - src`),
        - zero-reveal move flag,
        - target hits visible uncaptured village flag,
        - has-visible-uncaptured-village flag,
        - normalized distance delta to nearest visible uncaptured village,
        - immediate backtrack flag,
        - target-in-owned-city-bounds flag,
        - normalized distance-from-capital delta,
        - warrior-unit flag.
      - non-move/action-class flags:
        - `END_TURN`, `CAPTURE`, `SPAWN/TRAIN`, `RESEARCH_TECH`,
        - `RESOURCE_GATHERING`, `LEVEL_UP`, `BUILD`,
        - `CLEAR_FOREST`, `GROW_FOREST`, and `is_other`.
  - added helper methods used by featurization:
    - `_count_adjacent_fog_tiles(...)`,
    - `_estimate_newly_revealed_tiles_if_move(...)` (includes ranger/mountain sight-range handling),
    - `_get_capital_position(...)`,
    - `_is_inside_owned_city_bounds(...)`.
- Extended PPO actor pipeline with `legal_features` mode in `py_rl/cleanrl/cleanrl/ppo.py`:
  - CLI/config updates:
    - `--actor-mode` now supports `legal_only`, `legal_features`, `dense_debug`,
    - added `--legal-action-feature-dim` (default `22`) and positive-value validation.
  - `Agent` constructor now accepts `legal_action_feature_dim`.
  - in `legal_features` mode, agent now initializes:
    - `action_feature_encoder` MLP (`feature_dim -> 32 -> 32`),
    - `action_scorer` MLP over concatenated `[state_embed, action_id_embed, action_feature_embed]`.
  - `get_action_and_value(...)` now accepts `legal_action_features` and enforces:
    - rank-3 tensor requirement,
    - batch/slot dimension alignment with legal IDs,
    - last-dimension match with configured feature width.
  - added vector-info extraction utility:
    - `_extract_vector_legal_feature_tensors(...)`:
      - validates presence, shape, finiteness, and env-row availability,
      - returns device tensor `[num_envs, max_legal_actions, feature_dim]`.
  - rollout/training integration:
    - added `legal_action_features_buf` storage for legal-feature mode,
    - extracts feature tensors at reset and every step,
    - passes feature tensors through action sampling, old-logprob recompute checks, and PPO minibatch updates,
    - extends legal-action-mode invariant checks to cover `legal_features`.
  - action-interface metadata sidecar now includes:
    - `legal_action_feature_dim`,
    - `legal_action_feature_version` (read from env reset infos).
  - startup compatibility checks now validate:
    - model/env feature-dimension agreement for legal-feature mode.
- Added diagnostics utility `py_rl/cleanrl/cleanrl/legal_features_diagnostics.py`:
  - imports PPO legal-slot extractors and `Agent`, then runs four diagnostics:
    - `test_shape_alignment(...)`:
      - validates feature tensor shape/dtype and slot-level recomputation parity,
      - verifies invalid slots are zero,
      - prints slot dump rows with slot/global-id/action summary/features.
    - `test_actor_uses_features(...)`:
      - verifies logits change when legal features are zeroed or perturbed.
    - `test_selected_vs_average_move_features(...)`:
      - rollout-based selected-vs-average move-quality statistics (reveal/adjoining-fog/village-distance/backtrack metrics).
    - `test_feature_scale_distribution(...)`:
      - samples states and prints feature min/max/mean and legal/move count distribution summaries.
  - provides CLI flags for model path, seed, rollout steps, sampled states, and slot-dump verbosity.
- Updated benchmark registry in `model_run_benchmark_log.md`:
  - added `Tribes-v0__ppo__1__1778180156 -> Phase1-Data-018 (250K)`,
  - added `Tribes-v0__ppo__1__1778183254 -> Phase1-Data-018 (6M)`.
- Updated `CHANGELOG.md` with this detailed `[Phase1-Data-018]` entry to keep source-control documentation synchronized with the update.

## [Phase1-Learning-017] - 2026-05-07

### Scope
- Strengthen early-game village acquisition behavior with stricter move-progress constraints and targeted anti-stall penalties.
- Expand end-of-episode learning telemetry for economy/research timing milestones.
- Improve procedural capital spacing and regenerate a targeted subset of Phase1 map-pool CSVs to reflect updated generator behavior.

### Implemented
- Updated reward shaping, move filtering, and telemetry in `pol_env/Tribes/py/register_env.py`:
  - removed visible-village neglect penalty constants and their runtime application:
    - removed `VISIBLE_VILLAGE_NEGLECT_PENALTY`,
    - removed `VISIBLE_VILLAGE_NEGLECT_GRACE_TURNS`,
    - removed `reward_visible_village_neglect_penalty` info field.
  - added `USELESS_MOVE_FOG_MISS_PENALTY = 0.35` and new step-time penalty branch for low-value moves:
    - only considered when combat actions are disabled (`ATTACK` absent from allowed action types),
    - active while still below 2 cities and within the episode horizon,
    - applies when a chosen move reveals no new tiles despite at least one legal move for that unit being able to reveal adjacent fog.
  - added new turn trackers:
    - `_turn_first_uncaptured_village_visible`,
    - `_turn_second_city_captured`,
    - reset both on episode reset and populate as milestones occur.
  - added `_tech_name_to_obs_idx` vocabulary map initialization from `Types.java` technology ordering to support robust per-tech observation lookups.
  - expanded reward/decision telemetry:
    - `avg_city_level`,
    - `techs_researched`,
    - `forestry_researched`,
    - `organization_researched`,
    - `turn_first_uncaptured_village_visible` (or `-1` when unseen),
    - `turn_second_city_captured` (or `-1` when uncaptured),
    - debug reward fields:
      - `reward_useless_move_fog_miss_penalty`,
      - `visible_uncaptured_villages_before_move`,
      - `newly_revealed_tiles`,
      - `unit_had_any_legal_fog_revealing_move`.
  - strengthened sub-2-city move forcing logic when visible uncaptured villages exist:
    - after village-capture and direct village-entering move checks, wrapper now identifies the closest owned unit to visible villages and forces only moves that strictly reduce that unit’s Manhattan distance to visible village targets.
  - added move-targeting helpers:
    - `_is_move_reducing_distance_to_targets(...)`,
    - `_closest_owned_unit_to_targets(...)`.
  - added fog-opportunity helpers used by anti-stall shaping:
    - `_tile_has_adjacent_fog(...)`,
    - `_unit_had_any_legal_fog_revealing_move(...)`.
  - added city/research telemetry helpers:
    - `_get_avg_city_level(...)`,
    - `_get_researched_tech_count(...)`,
    - `_has_researched_tech(...)`.
- Expanded terminal rollout telemetry logging in `py_rl/cleanrl/cleanrl/ppo.py`:
  - added per-episode-end extraction and logging for new wrapper metrics:
    - `charts/episode_end_avg_city_level_t10`,
    - `research/episode_end_techs_researched_t10`,
    - research completion rates:
      - `research/episode_end_forestry_researched_t10_rate`,
      - `research/episode_end_organization_researched_t10_rate`,
    - timing means:
      - `charts/avg_turn_first_uncaptured_village_visible`,
      - `charts/avg_turn_second_city_captured`.
  - supports both vector info arrays and `final_info` fallback extraction paths for these metrics.
- Improved capital-spacing constraints in `pol_env/Tribes/src/core/levelgen/LevelGenerator.java`:
  - updated quadrant-capital picker to enforce minimum pairwise capital distance with graceful relaxation:
    - starts from `initialMinCapitalDistance = max(3, mapSize / 4)`,
    - filters both local-domain and fallback candidates by `isFarEnoughFromCapitals(...)`,
    - progressively relaxes distance threshold only when no candidates exist at current threshold.
  - added helper:
    - `isFarEnoughFromCapitals(int cell, ArrayList<Integer> capitals, int minDistance)`.
  - effect: better-separated starting capitals by default without dead-ending map generation when strict spacing is infeasible.
- Updated Phase1 pool generation tooling in `pol_env/Tribes/py/generate_phase1_map_pool.py`:
  - added CLI arg `--start-index` (default `0`) to support append/mix generation without overwriting lower-index pool files.
  - output filename index now uses `start_index + i` while seed progression remains based on loop index and seed-step.
- Regenerated targeted subset of phase1 pool CSV maps in `pol_env/Tribes/levels/phase1_pool` to reflect generator updates:
  - modified 78 map files:
    - `phase1_12x12_pool_006.csv`,
    - `phase1_12x12_pool_008.csv`,
    - `phase1_12x12_pool_014.csv`-`phase1_12x12_pool_015.csv`,
    - `phase1_12x12_pool_019.csv`,
    - `phase1_12x12_pool_022.csv`,
    - `phase1_12x12_pool_026.csv`-`phase1_12x12_pool_027.csv`,
    - `phase1_12x12_pool_039.csv`,
    - `phase1_12x12_pool_041.csv`,
    - `phase1_12x12_pool_045.csv`,
    - `phase1_12x12_pool_050.csv`,
    - `phase1_12x12_pool_055.csv`-`phase1_12x12_pool_056.csv`,
    - `phase1_12x12_pool_064.csv`-`phase1_12x12_pool_127.csv`.
  - these updates are full-content map rewrites (terrain/resources/city/village layouts) produced by the revised generation path.
- Updated benchmark registry in `model_run_benchmark_log.md`:
  - added run mapping `Tribes-v0__ppo__1__1778175810` -> `Phase1-Learning-017 (1M)`.
- Updated `CHANGELOG.md` with this detailed `[Phase1-Learning-017]` entry to keep source-control documentation synchronized with the update.

## [Phase1-Learning-016] - 2026-05-07

### Scope
- Learning-focused reward retuning to emphasize productive SPT gains while damping city-capture bonus magnitude.
- Add a narrow early-turn movement anti-backtrack constraint for a specific opening unit to stabilize early trajectory quality.
- Keep evaluator/trainer diagnostics aligned with the new reward decomposition and reduce dashboard noise in fast info mode.

### Implemented
- Updated reward shaping and early-turn movement constraints in `pol_env/Tribes/py/register_env.py`:
  - tuned city-capture shaping constants:
    - `CAPTURE_CITY_BONUS_MIN`: `4.0 -> 3.0`,
    - `CAPTURE_CITY_BONUS_MAX`: `8.0 -> 6.0`.
  - added SPT reward scaling constants:
    - `SPT_INCREASE_REWARD_MULTIPLIER = 5.0`,
    - `SPT_NONPOSITIVE_REWARD_MULTIPLIER = 1.0`.
  - reward computation now distinguishes:
    - raw `base_delta_spt`,
    - shaped `delta_spt_reward` (positive deltas amplified 5x, non-positive unchanged).
  - final reward now uses:
    - `reward = delta_spt_reward + reward_adjustment`
    - (instead of `base_delta_spt + reward_adjustment`).
  - added `info["delta_spt_reward"]` telemetry for explicit shaped-vs-raw SPT attribution.
  - added unit previous-tile tracking state:
    - wrapper field `_unit_previous_tiles`,
    - reset clearing in episode reset path,
    - move-source updates in selected action path and opening autoplayer path.
  - replaced ad-hoc move parse path with structured extractor:
    - added `_extract_move_components(...)` to recover `unit_id/src/dst` from structured fields first, with repr/obs fallback.
  - added targeted early-turn anti-backtrack filter:
    - `_apply_t1_t2_unit2_backtrack_mask(...)` runs during allowed-index filtering,
    - active only on turns 1-2,
    - blocks `MOVE` actions where unit `2` immediately returns to its previous tile,
    - preserves safety by reverting to original allowed set if filtering would produce zero legal actions.
  - integrated backtrack filter into action filtering pipeline immediately before mask/mapping construction.
- Updated reward-debug reconstruction in `evaluate_brain.py`:
  - `print_reward_breakdown(...)` now reads `delta_spt_reward` from info payload (fallback to `delta_spt`).
  - added explicit `delta_spt_reward` line in printed breakdown.
  - reconstructed total now uses `delta_spt_reward + shaping_sum` for parity with wrapper reward output.
- Updated trainer diagnostics behavior in `py_rl/cleanrl/cleanrl/ppo.py`:
  - set W&B init to `sync_tensorboard=False` (explicit manual metric logging path retained).
  - detects wrapper `info_mode` from reset infos and derives `debug_chart_mode`.
  - startup action-interface banner now prints detected `info_mode`.
  - core diagnostic series is now mode-aware:
    - always logs high-signal metrics: `unit_count`, `stars`, `reward`,
    - logs lower-signal internals (`turn`, `selected_global_id`, `selected_raw_java_index`) only in debug chart mode.
  - removed duplicate per-episode-end `custom_spt_return` logging branch to reduce redundant chart noise.
- Updated benchmark registry in `model_run_benchmark_log.md`:
  - added run mapping `Tribes-v0__ppo__1__1778158665` -> `Phase1-Learning-016 (4M)`.
- Updated `CHANGELOG.md` with this detailed `[Phase1-Learning-016]` entry to keep source-control documentation synchronized with the update.

## [Phase1-Data-015] - 2026-05-07

### Scope
- Complete the trainer/evaluator transition onto legal-slot action tensors backed by the global action-ID catalog.
- Remove remaining fallback behavior in the wrapper and enforce strict fail-fast semantics for illegal IDs and out-of-bounds move selections.
- Align run metadata, logging, and model-sidecar interface fields with the new actor-mode contract.

### Implemented
- Updated legal-slot interface and fail-fast behavior in `pol_env/Tribes/py/register_env.py`:
  - added `MAX_LEGAL_ACTIONS_DEFAULT = 1024` and runtime override via `POLYVISION_MAX_LEGAL_ACTIONS`.
  - added wrapper field `_max_legal_actions` with validated positive bound.
  - reset/step info now includes:
    - `max_legal_actions`,
    - `legal_global_ids_padded`,
    - `legal_action_valid_mask`,
    - `legal_action_count`.
  - removed fast-mode `legal_global_ids` emission path in favor of fixed-width padded legal-slot tensors.
  - added `_build_legal_slot_tensors(action_mask)`:
    - converts legal global IDs into fixed-width padded tensors,
    - emits matching boolean valid-mask,
    - raises if legal count exceeds `max_legal_actions`,
    - raises on duplicate legal IDs.
  - hardened action selection path:
    - illegal sampled global IDs now raise `RuntimeError` immediately (instead of fallback-to-`END_TURN`).
    - selected `MOVE` actions with out-of-bounds destination now raise `RuntimeError` immediately (instead of fallback-to-`END_TURN`).
  - retained action-interface diagnostics while tightening enforcement semantics around illegal sampling and legal-slot integrity.
- Updated PPO actor/training pipeline for legal-slot mode in `py_rl/cleanrl/cleanrl/ppo.py`:
  - added args:
    - `actor_mode` (`legal_only` default, `dense_debug` optional),
    - `max_legal_actions`,
    - `old_logprob_recompute_tol`.
  - extended `Agent`:
    - supports dual actor modes:
      - `dense_debug`: legacy dense logits head over full action space,
      - `legal_only`: state encoder + global action embedding scored only over legal-slot candidates.
    - `get_action_and_value(...)` now supports:
      - dense masked mode,
      - legal-slot mode with `legal_global_ids` + `legal_action_valid_mask` + optional `selected_slot`.
  - added padded legal-tensor extraction helpers:
    - vector path: `_extract_vector_legal_tensors(...)`,
    - single-env path: `_extract_action_mask_from_info_dict(...)` now reads padded legal tensors.
    - vector dense-mask fallback path now also supports reconstructing mask from `legal_global_ids_padded` + `legal_action_valid_mask`.
  - added startup guards:
    - validates `actor_mode`,
    - validates `max_legal_actions > 0`,
    - exports `POLYVISION_MAX_LEGAL_ACTIONS`,
    - checks actor/action-embedding dimensions against env action space.
  - added rollout buffers for legal-slot mode:
    - `selected_slots`,
    - `legal_global_ids_buf`,
    - `legal_action_valid_mask_buf`,
    - and dense `action_masks` buffer for `dense_debug`.
  - added strict invariants:
    - selected slot must map back to sampled global action ID during rollout,
    - env-reported `selected_global_id` must match sampled action,
    - pre-update recompute of old logprobs must match stored values within tolerance,
    - minibatch legal-slot mapping consistency checks during PPO updates.
  - expanded validator checks:
    - verifies padded legal ID/mask length consistency,
    - checks `legal_action_count == valid_mask.sum`,
    - checks duplicates absent in valid padded IDs.
  - added action-interface metadata fields:
    - now includes `actor_mode` and `max_legal_actions`.
  - added action-interface startup print and tensorboard metadata dump (`meta/action_interface`).
  - introduced `log_scalar(...)` helper:
    - writes to TensorBoard and, when tracking is enabled, mirrors metrics to W&B with `global_step`.
  - switched scalar logging calls to `log_scalar(...)` for charts/losses/SPS/end-of-episode metrics.
- Updated evaluator compatibility with legal-slot actor mode in `evaluate_brain.py`:
  - added model-sidecar action-interface metadata loading (`.action_interface.json`) via `load_action_interface_meta(...)`.
  - added actor-mode inference fallback from state dict (`infer_actor_mode_from_state_dict(...)`).
  - sets `POLYVISION_MAX_LEGAL_ACTIONS` from model metadata (default fallback retained).
  - constructs `Agent(..., actor_mode=..., max_legal_actions=...)` to match training-side architecture.
  - prints resolved actor mode and max legal actions at startup.
  - replaced direct use of `_build_action_mask_and_indices(...)` with `_build_action_mask_and_mapping(...)`.
  - in legal-only mode:
    - builds legal-slot tensors with `_build_legal_slot_tensors(...)`,
    - samples through `agent.get_action_and_value(...)` legal-slot interface,
    - derives per-legal-action probabilities from slot logits for debug output.
  - in dense-debug mode:
    - preserves dense masked sampling behavior.
  - action-to-raw mapping now resolves through canonical `legal_id_to_raw_index` instead of modulo position remapping.
- Updated benchmark registry in `model_run_benchmark_log.md`:
  - added run mapping `Tribes-v0__ppo__1__1778147403` -> `Phase1-Data-015 (1M)`.
- Updated `CHANGELOG.md` with this detailed `[Phase1-Data-015]` entry to keep source-control documentation fully in sync with the update.

## [Phase1-Data-014] - 2026-05-06

### Scope
- Convert the Phase 1 Python action interface from positional/variable indexing to a deterministic global action-ID contract.
- Add structured Java action metadata and strict pre-training/runtime validation so action-mask correctness is enforced end-to-end.
- Add explicit validator tooling and run-registry bookkeeping for the data-interface migration.

### Implemented
- Reworked action-space/canonicalization pipeline in `pol_env/Tribes/py/register_env.py`:
  - added `GlobalActionCatalog` class to build a deterministic flat global action-ID space for fixed board dimensions.
  - catalog now owns typed/global offsets and ID mapping for:
    - `END_TURN`,
    - `MOVE`,
    - `CAPTURE`,
    - `TRAIN`/`SPAWN`,
    - `RESOURCE_GATHERING`,
    - `CLEAR_FOREST`,
    - `GROW_FOREST`,
    - `BUILD`,
    - `RESEARCH_TECH`,
    - `LEVEL_UP`,
    - `EXAMINE`.
  - added action-catalog fingerprinting via deterministic JSON + SHA-256 hash to track offset-table integrity.
  - wrapper action space is now driven by catalog size (`Discrete(catalog.total_size)`) instead of fixed placeholder `Discrete(200)` when bootstrap succeeds.
  - added `CATALOG_VERSION = "flat-v1"` and `CANONICALIZER_VERSION = "flat-v1-structured"` telemetry/version guards.
  - expanded allowed action types to include `SPAWN`.
  - added Java enum vocabulary loading from `src/core/Types.java`:
    - `_load_action_vocab(...)`,
    - `_extract_enum_names_from_types_java(...)`,
    - and typed lookup tables for technologies/units/resources/buildings/city-level-up options.
  - replaced positional mask builder with deterministic global-ID mapping flow:
    - `_filter_allowed_raw_indices(...)` for legality/guardrail filtering,
    - `_build_action_mask_and_mapping(...)` for global-ID canonicalization + dense mask generation.
  - added canonicalization for structured action payloads:
    - `_canonicalize_action_to_global_id(...)` now maps per-action typed fields + coordinate payloads into global IDs.
  - added fail-fast canonicalization guards:
    - raises on any uncanonicalized allowed legal action,
    - raises on duplicate global-ID collisions.
  - switched sampling semantics from modulo remap to direct global-ID selection:
    - sampled global ID must exist in current legal ID mapping,
    - illegal sampled IDs increment counters and force `END_TURN` fallback.
  - added runtime counters/telemetry for safety monitoring:
    - `illegal_sample_count`, `fallback_end_turn_count`, `total_action_decisions`,
    - `illegal_sample_rate`, `fallback_end_turn_rate`,
    - `selected_global_id`, `selected_raw_java_index`,
    - canonicalization diagnostics and by-type legal-action counts.
  - added info-mode split with environment knob `POLYVISION_INFO_MODE`:
    - `fast` mode emits sparse `legal_global_ids` (instead of full dense mask),
    - `debug` mode retains richer payloads (including dense `action_mask` and detailed diagnostics).
  - added action validation mode knob `POLYVISION_ACTION_VALIDATION_MODE` and wrapper state for per-step canonicalization diagnostics.
  - added helper `_diag_for_info(...)` to trim/shape diagnostic payloads by info mode.
  - retained/extended debug-only move verification and game-state telemetry path under debug info mode.
  - added utility helpers:
    - `_action_int(...)`, `_action_str(...)`,
    - `_unit_position_by_id(...)`, `_city_position_by_id(...)`,
    - `_parse_target_xy_from_action_repr(...)`,
    - `_get_owned_unit_count(...)`, `_get_tribe_stars(...)`.
- Added structured legal-action schema export in `pol_env/Tribes/src/core/game/PythonEnv.java`:
  - `listActionsJson()` now adds `schema_version = 1` and enriches every action with typed fields through `addStructuredActionFields(...)`.
  - added typed field extraction per action class:
    - `Move`: `unit_id`, `src_x/src_y`, `dst_x/dst_y`,
    - `Capture`: `unit_id`, `capture_type`, `target_city_id`, source/target coordinates/tiles,
    - `Spawn`: `city_id` + city coordinates/tile + `unit_type`,
    - `ResourceGathering`: city fields + `resource_type` + target fields,
    - `Build`: city fields + `building_type` + target fields,
    - `ClearForest` / `GrowForest`: city fields + target fields,
    - `LevelUp`: city fields + `levelup_choice` + target fields,
    - `ResearchTech`: `tribe_id` + `tech_type`,
    - `Examine`: `unit_id` + source coordinates.
  - added shared helpers:
    - `addCityFields(...)`,
    - `putTargetFieldsFromCityAction(...)`,
    - `safeGetUnit(...)`, `safeGetCity(...)`.
  - this provides structured canonicalization inputs to Python without relying solely on `repr` parsing.
- Hardened PPO training against action-interface drift in `py_rl/cleanrl/cleanrl/ppo.py`:
  - added CLI/runtime args:
    - `validate_action_interface` (default `True`),
    - `validation_states` (default `10000`),
    - `validation_seed` (default `12345`),
    - `max_illegal_sample_rate` (default `0.0001`),
    - `max_fallback_end_turn_rate` (default `0.0001`).
  - extended vector mask extraction to support sparse fast-mode payload:
    - reconstructs dense masks from `legal_global_ids` + optional `_legal_global_ids` validity mask.
  - added `_extract_action_mask_from_info_dict(...)` for single-env validator compatibility with dense/sparse info formats.
  - added strict `_validate_action_interface(...)` pre-training validator:
    - fails on canonicalization gaps/collisions/mask inconsistencies,
    - verifies no modulo-mapping remnant gate in wrapper source,
    - checks sampled legal IDs are never reclassified illegal/fallbacked,
    - performs scenario coverage checks over legal action types (spawn/resource/capture/research/clear-forest).
  - validator is executed before vectorized training when `validate_action_interface=True`.
  - added startup action-interface contract checks:
    - `action_mask` width must match `env.action_space.n`,
    - actor output dimension must match `env.action_space.n`,
    - reported wrapper `global_action_space_n` must match trainer action space.
  - added runtime fail-fast guards during rollout:
    - abort on any non-zero `duplicate_global_id_collisions`,
    - abort on any non-zero `uncanonicalized_legal_actions`,
    - abort if illegal/fallback rates exceed configured thresholds.
  - added action-interface metadata capture (`catalog/canonicalizer/map dims/hash/action-space`) and sidecar persistence to:
    - checkpoint files (`.action_interface.json`),
    - final saved model (`.action_interface.json`).
  - added additional diagnostic scalar logging for core action telemetry (`turn`, `unit_count`, `stars`, `reward`, selected IDs).
- Added standalone strict validator tool `pol_env/Tribes/py/validate_action_interface.py`:
  - CLI utility to run deterministic action-interface validation outside training loop.
  - validates:
    - zero collisions,
    - zero uncanonicalized legal actions,
    - `mask_ones == unique_legal_global_ids`,
    - legal sampled IDs remain legal and do not trigger fallback.
  - includes situation-coverage tracking for spawn/resource/capture/research/clear-forest legal opportunities.
  - supports configurable `--states` and `--seed`.
- Updated benchmark registry in `model_run_benchmark_log.md`:
  - added run mapping `Tribes-v0__ppo__1__1778104307` -> `Phase1-Data-014 (3M)`.

## [Phase1-Learning-013] - 2026-05-06

### Scope
- Learning-phase reward-shaping iteration focused on stronger village discovery/capture incentives and removal of delayed/terminal penalty pressure.
- Keep run-tracking metadata aligned with the latest training checkpoint.

### Implemented
- Updated village/city reward shaping in `pol_env/Tribes/py/register_env.py`:
  - removed constants:
    - `SECOND_VILLAGE_BY_T10_PENALTY`,
    - `SECOND_VILLAGE_DELAY_PENALTY`,
    - `SECOND_VILLAGE_DELAY_START_TURN`,
    - fixed `CAPTURE_CITY_BONUS = 2.0`.
  - added new positive-shaping constants:
    - `REVEAL_UNCAPTURED_VILLAGE_REWARD = 1.0`,
    - `MOVE_CLOSER_TO_VISIBLE_VILLAGE_REWARD = 0.5`,
    - `MOVE_ONTO_VILLAGE_REWARD = 1.0`,
    - `CAPTURE_CITY_BONUS_MIN = 4.0`,
    - `CAPTURE_CITY_BONUS_MAX = 8.0`.
  - changed city-capture bonus computation:
    - now scales with new cities captured in-step (`+4` per city) with hard cap at `+8` total per step.
  - added newly-revealed-village reward logic:
    - computes visible uncaptured villages before and after selected action,
    - adds reward proportional to newly revealed village count.
  - added move-progress reward toward visible villages:
    - computes moved unit position pre/post selected move,
    - uses new Manhattan-distance helper to award when distance to nearest visible uncaptured village decreases.
  - added explicit reward for stepping onto a visible uncaptured village tile.
  - removed second-village delay penalty application on `END_TURN`.
  - removed terminal Turn-10 no-expansion penalty branch (`SECOND_VILLAGE_BY_T10_PENALTY` on truncation).
  - extended emitted info telemetry:
    - `reward_reveal_uncaptured_village`,
    - `reward_move_closer_to_visible_village`,
    - `reward_move_onto_village`,
    - `newly_revealed_uncaptured_villages`.
  - kept compatibility info key `reward_second_village_delay_penalty`, now always set to `0.0`.
  - added helper `_min_manhattan_distance(origin, targets)` with XY/YX fallback minimization for coordinate-order robustness.
- Updated benchmark registry in `model_run_benchmark_log.md`:
  - added run mapping `Tribes-v0__ppo__1__1778088607` -> `Phase1-Learning-013 (4.5M)`.

## [Phase1-Generation-012] - 2026-05-06

### Scope
- Extend Phase 1 procedural generation from a single drylands-style path into explicit map-type-driven generation profiles.
- Harden movement legality and diagnostics around board bounds across Java gameplay, Python wrapper filtering, and evaluator tooling.
- Regenerate and expand the fixed Phase 1 map pool for broader deterministic curriculum coverage.

### Implemented
- Added map-type profile configuration in `pol_env/Tribes/src/core/TribesConfig.java`:
  - introduced `MAP_TYPE` enum with per-profile `initialLand`, `smoothing`, and `relief` presets:
    - `DRYLANDS`, `LAKES`, `CONTINENTS`, `PANGEA`, `ARCHIPELAGO`, `WATERWORLD`.
  - added `DEFAULT_MAP_TYPE = MAP_TYPE.CONTINENTS`.
- Extended game initialization APIs to carry map-type selection:
  - `pol_env/Tribes/src/core/game/Game.java`:
    - added overloaded `init(...)` accepting `TribesConfig.MAP_TYPE`.
    - existing `init(...)` now delegates to overload with `DEFAULT_MAP_TYPE`.
  - `pol_env/Tribes/src/core/game/GameState.java`:
    - added overloaded `init(...)` accepting `TribesConfig.MAP_TYPE`.
    - level generator initialization now uses map-type-specific smoothing/relief/initial-land values.
- Extended level-generation CLI argument model in `pol_env/Tribes/src/core/levelgen/GenerateLevelCli.java`:
  - usage now supports optional `[mapType]` after optional `[initialLand]`.
  - added map-type parsing/validation helpers (`isMapType`, `parseMapType`).
  - generator init now consumes selected map type profile values.
- Refactored procedural generation pipeline in `pol_env/Tribes/src/core/levelgen/LevelGenerator.java`:
  - added map-type state and support in `init(...)` overload (`TribesConfig.MAP_TYPE`).
  - replaced single land-pass logic with profile-aware base-land generation:
    - generic smoothed generation,
    - dedicated Pangea clustered-center growth,
    - dedicated Continents multi-cluster growth.
  - reworked capital-placement strategy selection:
    - quadrant-style placement for Drylands/Lakes/Archipelago/Waterworld,
    - village-conversion placement for Continents/Pangea with Pangea coastal bias,
    - distance-based and quadrant fallbacks.
  - added/expanded phased village generation:
    - suburb phase (Lakes/Archipelago),
    - pre-terrain village density phase (Lakes/Archipelago/Waterworld),
    - post-terrain village saturation pass,
    - tiny-island village pass for Continents/Pangea by map-size target.
  - replaced per-cell random terrain/resource assignment with quota allocation:
    - tribe-normalized terrain quotas for mountain/forest/plain residual.
    - per-tribe, per-band resource quotas for fruit/crops/animals/ore/fish/whales.
    - deterministic weighted count allocator with fractional remainder handling.
  - preserved capital write ordering by sorted index so level loading remains stable with tribe order.
- Added board-bounds helper in `pol_env/Tribes/src/core/game/Board.java`:
  - new `isInBounds(int x, int y)` utility.
- Hardened move generation and execution to prevent off-board destinations:
  - `pol_env/Tribes/src/core/actions/unitactions/factory/MoveFactory.java`:
    - skips out-of-bounds path nodes.
  - `pol_env/Tribes/src/core/actions/unitactions/Move.java`:
    - feasibility now fails when destination is null or out of bounds.
  - `pol_env/Tribes/src/core/actions/unitactions/command/MoveCommand.java`:
    - early-return false for null/out-of-bounds destination before execution.
- Added debug rendering overlays and dynamic board-size sync in `pol_env/Tribes/src/gui/GameView.java`:
  - new debug overlays for map border, per-tile coordinate labels, and corner legend.
  - `update(...)` now refreshes `gridSize` from live board size to keep renderer bounds aligned.
- Updated Python map-generation scripts to expose map-type selection:
  - `pol_env/Tribes/py/generate_phase1_map_pool.py`:
    - removed duplicate `argparse` import.
    - added `--map-type` (default `DRYLANDS`) and forwards it to Java CLI.
  - `pol_env/Tribes/py/generate_fixed_map.py`:
    - removed duplicate `argparse` import.
    - added `--map-type` (default `DRYLANDS`) and forwards it to Java CLI.
- Added bounds and fog-coverage diagnostics in `pol_env/Tribes/py/register_env.py`:
  - tracks `initial_visible_tiles` and cumulative `fog_tiles_cleared_total`.
  - filters `MOVE` actions whose parsed destination is outside board bounds.
  - when sampled move destination is out-of-bounds, falls back to `END_TURN`.
  - adds step-time move verification info:
    - requested vs actual move position,
    - destination match flag,
    - actual in-bounds flag.
  - asserts unit positions are in bounds after selected action and after forced non-Bardur turn advancement.
  - extends info payload with:
    - `fog_tiles_cleared_step`, `fog_tiles_cleared_total`,
    - `visible_tiles`, `initial_visible_tiles`,
    - move verification fields (`move_verify_*`).
  - upgraded move `repr` parsing to prefer explicit `by unit ... to x:y` pattern before numeric fallback.
- Expanded evaluator-side move/bounds diagnostics in `evaluate_brain.py`:
  - upgraded move parsing with explicit `by unit ... to x:y` regex-first path.
  - simplified relative-delta inference to direct coordinate subtraction.
  - added board-dimension helper and map-bounds banner output.
  - enriched action labels with `from -> to`, relative deltas, and `in_bounds`.
  - added pre-selection legal-action sanity check logging for off-board move options.
  - added post-step `MOVE_VERIFY` log comparing requested destination with actual unit position and board bounds.
  - updated policy move-grid off-board handling to use width/height instead of single map-size assumption.
- Extended PPO terminal metrics logging in `py_rl/cleanrl/cleanrl/ppo.py`:
  - added generic per-metric extraction helper for vectorized `infos`.
  - now logs end-of-episode:
    - `charts/episode_end_village_count_t10` from `city_count`,
    - `charts/episode_end_fog_tiles_cleared_t10` from `fog_tiles_cleared_total`,
    - alongside existing end-episode `spt` metrics.
- Updated benchmark registry in `model_run_benchmark_log.md`:
  - added run mapping `Tribes-v0__ppo__1__1778077298` -> `Phase1-Generation-012 (4M)`.
- Added constraint check coverage in `test_phase1_constraints.py`:
  - added move-destination parser helper.
  - added assertion pass ensuring every allowed `MOVE` action destination is within current board bounds before selecting `END_TURN`.
- Regenerated and expanded phase1 pool maps in `pol_env/Tribes/levels/phase1_pool`:
  - regenerated existing pool files:
    - `phase1_12x12_pool_000.csv` through `phase1_12x12_pool_031.csv`.
  - added new pool files:
    - `phase1_12x12_pool_032.csv` through `phase1_12x12_pool_127.csv`.
  - effective pool size is now 128 maps (`000`-`127`).
- Added new map-generation parity reference document `MapGen.md`:
  - captures cleaned Polytopia-generation reference notes,
  - documents current Tribes parity status by subsystem,
  - includes map-type, village, resource, and modifier reference tables.

## [Phase1-Generalizing-011] - 2026-05-05 - 2026-05-06

### Scope
- Shift Phase 1 from fixed deterministic-map training toward controlled map variation to reduce overfitting and break local optima.
- Keep training reproducible at the run level while ensuring each episode is not the exact same map state.

### Implemented
- Updated `pol_env/Tribes/py/register_env.py` reset seeding to use a deterministic per-run seed stream instead of `seed or 42`:
  - explicit reset seed re-initializes deterministic streams,
  - subsequent resets (without explicit seed) draw deterministic per-episode seeds from the run stream.
- Added deterministic map-pool selection support in `pol_env/Tribes/py/register_env.py`:
  - new env knob `POLYVISION_LEVEL_POOL_GLOB` (glob for candidate CSV maps),
  - default fallback glob `levels/phase1_pool/*.csv`,
  - level selection mode via `POLYVISION_LEVEL_SELECTION_MODE`:
    - `round_robin` (default),
    - `seeded_random` (deterministic RNG stream).
- Added base-seed override knob `POLYVISION_BASE_SEED` for deterministic runs when Gym does not provide reset seeds.
- Added per-episode map/seed telemetry in reset and step info:
  - `map_path`, `map_id`, `map_pool_index`, `map_pool_size`, `episode_seed`, `level_selection_mode`.
- Added map-pool generator script `pol_env/Tribes/py/generate_phase1_map_pool.py`:
  - generates a deterministic pool of 12x12 CSV maps from a base seed and stride,
  - intended output directory: `levels/phase1_pool`.
  - generated and added pool files:
    - `levels/phase1_pool/phase1_12x12_pool_000.csv` through `levels/phase1_pool/phase1_12x12_pool_031.csv`.
- Fixed Tribes Java level-generation parity bug in `pol_env/Tribes/src/core/levelgen/LevelGenerator.java`:
  - corrected capital-owner comparisons in starting-resource post-generation:
    - `owner == IMPERIUS.getKey()`
    - `owner == BARDUR.getKey()`
  - this restores intended guaranteed starting resources around capitals (including Bardur animals for Hunting parity).
- Fixed player-order consistency for generated maps in `pol_env/Tribes/src/core/levelgen/LevelGenerator.java`:
  - capital cells are now sorted before writing city tokens, so row-major level loading reconstructs players in the provided tribe order.
  - this prevents random generated maps from assigning non-Bardur tribe to player index 0, which previously broke Bardur-specific opening assumptions.
- Updated map-generator Python scripts to ensure parity fixes are compiled into map generation:
  - `pol_env/Tribes/py/generate_phase1_map_pool.py`
  - `pol_env/Tribes/py/generate_fixed_map.py`
  - both now compile `LevelGenerator.java` alongside `GenerateLevelCli.java`.
- Switched Phase1 generation to drylands-style all-land starts for lower-noise training:
  - updated `pol_env/Tribes/src/core/levelgen/GenerateLevelCli.java` to use `initialLand=1.0` by default.
  - `GenerateLevelCli` now accepts optional explicit `[initialLand]` argument.
  - updated generator scripts to pass `--initial-land` explicitly (default `1.0`) when producing map pools/fixed maps.
  - rationale: simplify training distribution and avoid island/water start variance that introduces unnecessary early-game noise relative to the intended opening curriculum.
- Updated evaluator map selection parity with trainer in `evaluate_brain.py`:
  - `--show-opening` no longer hard-resets `env.level_file`; it now uses wrapper seed/map pool selection logic.
  - added optional evaluator flags:
    - `--level-pool-glob`
    - `--level-selection-mode`
    - `--base-seed`
  - this makes debug rollouts follow the same map distribution as training by default when pool settings are shared.
  - `--show-opening` replay now also prints selected map basename, pool index, and episode seed for run-trace clarity.
- Added multiprocessing-serialization hardening in `pol_env/Tribes/py/register_env.py`:
  - reset/step info payloads are now sanitized to pickle-safe primitives/containers.
  - added defensive fallback that strips or stringifies any residual non-picklable objects.
  - purpose: prevent AsyncVectorEnv worker crashes from `TypeError: cannot pickle '_thread.RLock' object` when unexpected runtime objects leak into info channels.
- Training performance optimizations with no policy-logic changes:
  - `pol_env/Tribes/py/register_env.py`:
    - opening move-score grid printouts are now gated behind `POLYVISION_OPENING_GRID_DEBUG` (default off).
  - `py_rl/cleanrl/cleanrl/ppo.py`:
    - added `enable_step_diagnostics` (default `False`) to disable expensive per-step diagnostic extraction/logging in the hot loop unless explicitly requested.
    - core PPO rollout/update behavior is unchanged; this only trims instrumentation overhead.
- Updated parallel environment count target for training to `num_envs=20` (recommended/default run configuration):
  - reason: a direct throughput sweep (`50,000` timesteps each) over `num_envs=8..20` showed best sustained SPS at `20` in this setup.
  - stability follow-up at `num_envs=24` (short repeated runs) was faster in some outlier runs but materially noisier overall, so `20` was selected as the safer high-throughput baseline for long runs.
- Short benchmark results (local single-process surrogate, same map pool/settings before vs after):
  - opening-grid print gating:
    - before: `1500 steps in 6.450s` (`232.6 SPS`)
    - after: `1500 steps in 6.156s` (`243.6 SPS`)
    - delta: `+4.7%` SPS
  - step-diagnostics overhead (diagnostics on vs off):
    - diagnostics on: `260.3 SPS`
    - diagnostics off: `274.1 SPS`
    - delta: `+5.3%` SPS
- Updated benchmark registry in `model_run_benchmark_log.md`:
  - added `Tribes-v0__ppo__1__1778008176` -> `Phase1-Learning-010 (2.75M)`.
  - added `Tribes-v0__ppo__1__1778027687` -> `Phase1-Generalizing-011 (33M)`.

## [Phase1-Learning-010] - 2026-05-05

### Scope
- Add a hard early-expansion guardrail so village capture pathing is mandatory when available.

### Implemented
- Updated action masking in `pol_env/Tribes/py/register_env.py` with a strict village-priority override:
  - in `_build_action_mask_and_indices(...)`, after normal whitelist and resource-feasibility filtering, the wrapper now checks for village-entering `MOVE` actions.
  - condition:
    - `city_count < 2`
    - at least one legal `MOVE` action steps onto a visible uncaptured village tile.
  - behavior:
    - when condition is met, allowed action indices are replaced with only those village-entering move indices.
    - this guarantees the policy must choose a village-entering move when one is available.
    - updated behavior: when `city_count < 2` and a legal village `CAPTURE` exists, that unit is frozen (its `MOVE`/`CAPTURE` actions are masked out), and village capture is deferred/auto-executed immediately before `END_TURN`.
    - this allows non-unit decisions (for example `RESEARCH_TECH`) to happen first in the same turn while still guaranteeing village capture before turn handoff.
  - queue lifecycle details:
    - added wrapper state `_queued_village_capture_unit_ids` initialized in constructor and reset on episode reset.
    - queued set is cleared automatically once `city_count >= 2`.
- Added helper parsing/validation for village-entering move detection in `pol_env/Tribes/py/register_env.py`:
  - `_parse_move_unit_and_dest_from_action_repr(...)`
  - `_is_move_to_visible_uncaptured_village(...)`
  - validation includes:
    - unit ownership check (`tribeId == 0`),
    - destination tile check against visible uncaptured village coordinates.
- Added `_is_capture_of_village(...)` in `pol_env/Tribes/py/register_env.py` to detect and force Bardur-owned village capture actions while still below 2 cities.
  - includes coordinate-order fallback when matching unit tile to visible village tile, so forced capture remains reliable across Java/Python axis-order quirks.
- Added `_parse_unit_id_from_action_repr(...)` in `pol_env/Tribes/py/register_env.py` for robust unit-freeze and deferred-capture routing.
- Added deferred-capture telemetry in `pol_env/Tribes/py/register_env.py`:
  - `deferred_village_captures_before_end_turn`
  - `queued_village_capture_unit_ids`
- Hardened village detection consistency in `pol_env/Tribes/py/register_env.py`:
  - added `_get_visible_uncaptured_village_positions(...)` and reused it in:
    - `_is_move_to_visible_uncaptured_village(...)`
    - `_has_visible_uncaptured_village(...)`
    - `_has_unit_on_visible_uncaptured_village(...)`
  - ensures the forced village mask and reward-shaping checks share the same village source of truth.
- Fixed debug output ambiguity in `evaluate_brain.py`:
  - action-relative `dX/dY` now normalizes coordinate-order variants before printing.
  - move-grid orientation now uses direct `(rel_x, rel_y)` world mapping for consistent visualization.
  - executed action label is now resolved before stepping the env, so it no longer incorrectly prints `[rel dX=+0, dY=+0]` after moves.
- Updated benchmark registry in `model_run_benchmark_log.md`:
  - added run mapping `Tribes-v0__ppo__1__1778000233` -> `Phase1-Learning-010 (1M)`.

## [Phase1-Learning-009] - 2026-05-05

### Scope
- Learning-only planning and analysis phase focused on improving post-opening policy decisions.
- Objective is to improve model performance by reviewing the latest model runs slowly and deriving candidate soft and hard rules for the next training iteration.

### Planned Review Method
- Replay latest model runs step-by-step to inspect decision quality and opportunity cost at each turn.
- Record repeated policy mistakes, weak priorities, and missed high-value actions under true fog-of-war conditions.
- Separate candidate interventions into:
  - soft shaping rules (reward/punishment nudges),
  - hard constraints/guardrails (strict behavior limits or action gating).

### Planned Output
- Produce a shortlist of actionable behavior-shaping rules tied directly to observed run evidence.
- Prioritize rules that are low-risk, testable, and likely to improve early economy tempo, village capture consistency, and overall growth reliability.
- Carry selected rules into the next model update after this review pass.

### Implemented
- Added anti-sunken-cost action gating for early economy investments in `pol_env/Tribes/py/register_env.py`:
  - updated `_build_action_mask_and_indices(...)` to apply legality checks for `RESOURCE_GATHERING` actions before adding them to the allowed mask.
  - introduced `_is_resource_gather_legal_for_upgrade(...)` to block gather actions that cannot realistically complete the current city upgrade with available stars and legal follow-up gathers.
  - this prevents partial/incomplete investment patterns (sunken-cost starts) where stars are spent but no near-term city level-up can be achieved.
- Implemented resource-investment feasibility helpers in `pol_env/Tribes/py/register_env.py`:
  - `_get_bardur_stars(obs)` to read current Bardur stars from observation payload.
  - `_parse_city_id_from_action_repr(...)` and `_parse_resource_type_from_action_repr(...)` to recover city/resource metadata from legal-action `repr` strings.
  - `_resource_cost_and_population_bonus(...)` to map resource gathers to star cost and population gain assumptions.
  - feasibility solver uses a bounded 0/1 knapsack-style DP to compute minimum star cost needed to reach missing population for upgrade.
- Added fog-of-war-clearance reward shaping in `pol_env/Tribes/py/register_env.py`:
  - new reward constants:
    - `FOG_CLEAR_REWARD_PER_TILE = 0.08`
    - `FOG_CLEAR_REWARD_MAX_TILES = 5`
  - for `MOVE` actions, reward now includes a fog-clearance component based on visible-tile delta between pre-step and immediate post-selected-action observations.
  - fog-clearance contribution is capped per step using max cleared tiles constant.
  - added `_count_visible_tiles(obs)` helper using board terrain visibility (`terrain != 7` treated as visible).
  - added telemetry field `reward_fog_clearance` and included this component in `reward_adjustment`.
- Updated introspection output in `evaluate_brain.py` to include new reward component:
  - `print_reward_breakdown(...)` now reads and prints `reward_fog_clearance`.
  - shaping reconstruction now includes fog-clearance reward in `shaping_sum` and reconstructed-total reporting.
- Updated benchmark registry in `model_run_benchmark_log.md`:
  - added run mapping `Tribes-v0__ppo__1__1777995722` -> `Phase1-Learning-009 (1M)`.

## [Phase1-Learning-008] - 2026-05-05

### Scope
- Learning-only planning and analysis phase focused on post-fog-of-war behavior shaping.
- Objective is to improve model performance by reviewing the latest model runs in detail and identifying candidate soft and hard rules for the next training iteration.

### Planned Review Method
- Replay the latest model runs slowly to inspect decision quality turn-by-turn.
- Incorporate the confirmed finding from the previous model review that the hardcoded opening sequence is already performing perfectly and does not require change in this phase.
- Record repeated policy mistakes, weak priorities, and missed high-value opportunities under true fog-of-war conditions.
- Separate candidate interventions into:
  - soft shaping rules (reward/punishment nudges),
  - hard constraints/guardrails (strict behavior limits or action gating).

### Planned Output
- Produce a shortlist of actionable behavior-shaping rules with clear rationale tied to observed run behavior.
- Prioritize rules that are low-risk, easy to validate, and likely to improve early economy tempo, village capture consistency, and overall growth reliability.
- Carry selected rules into the next model update after this review pass.

### Implemented
- Added richer reward-attribution diagnostics in `evaluate_brain.py`:
  - added `print_reward_breakdown(info, total_reward, truncated=False)` to print per-step reward components:
    - `delta_spt` base reward,
    - `reward_capture_city_bonus`,
    - `reward_second_village_delay_penalty`,
    - `reward_visible_village_neglect_penalty`,
    - `reward_village_breadcrumb`,
    - conditional Turn-10 failure penalty reconstruction (`-3.0`) on truncation.
  - prints shaping sum, `reward_adjustment` from `info`, reconstructed total, and environment-returned total for consistency checks.
  - now calls reward-breakdown logging after each executed step in policy introspection output.
- Refined opening replay logging behavior in `evaluate_brain.py`:
  - in `--show-opening` traced stepping, filters out Tribe 1 opening actions from print/manual-step/render pacing.
  - keeps focus on Bardur-controlled opening actions during slow replay inspection.
  - during replay rendering, now checks step-result `activeTribeID` and only renders when Bardur is active to avoid Tribe 1 visual flicker.
- Updated turn-accounting and reward baseline behavior in `pol_env/Tribes/py/register_env.py`:
  - `step(...)` now captures `start_obs` from `_last_obs` and computes reward baseline from Bardur SPT delta (`base_delta_spt`) instead of relying on Java-returned scalar reward.
  - added forced non-Bardur turn advancement before and after selected action execution via `_force_non_bardur_turns_to_end(...)`.
  - reward is now computed as:
    - `base_delta_spt + reward_adjustment`.
- Added Bardur-perspective helpers in `pol_env/Tribes/py/register_env.py`:
  - `_get_active_tribe_id(obs)` to robustly read `activeTribeID`.
  - `_compute_bardur_spt(obs)` to sum production only from Bardur-owned cities (`tribeID == 0`).
  - `_force_non_bardur_turns_to_end(obs, max_loops=16)` to auto-advance non-Bardur turns using legal `END_TURN` actions.
- Expanded wrapper telemetry in `pol_env/Tribes/py/register_env.py`:
  - added `forced_pre_end_turns`, `forced_post_end_turns`,
  - added Bardur-centric `delta_spt` and `spt`,
  - added current `activeTribeID`,
  - updated `java_done` to reflect combined done state after forced post-action turn advancement.
- Updated benchmark registry in `model_run_benchmark_log.md`:
  - added run mapping `Tribes-v0__ppo__1__1777990600` -> `Phase1-Learning-008 (1M)`.

## [Phase1-Learning-007] - 2026-05-05

### Scope
- Learning-only correction phase dedicated to restoring true fog-of-war training conditions.
- Focus on aligning the environment, observations, and debugging workflow with partial observability so this model trains on the intended information limits.

### Root Cause Correction
- Prior models were effectively trained with fog of war disabled because agent-side full observation was enabled.
- This created an unintended reward/punishment landscape and made prior learning behavior less representative of real partial-observable play.
- This phase corrects that configuration gap before further reward/heuristic iteration.

### Scope Guardrail
- Rule/heuristic retuning items are intentionally deferred to the next model iteration and are not treated as the objective of this phase entry.

### Implemented
- Enabled fog-of-war-constrained agent observation in `pol_env/Tribes/src/core/Constants.java`:
  - set `PLAY_WITH_FULL_OBS = false` for agent-facing gameplay state.
  - retained `GUI_FORCE_FULL_OBS = true` so display behavior remains independently configurable from agent observation mode.
- Updated Python bridge observation generation in `pol_env/Tribes/src/core/game/PythonEnv.java`:
  - `observationJson()` now builds from the active tribe POV copy (`gs.copy(activeTribeID)`) instead of omniscient state.
  - board tile payloads (`terrain`, `resource`, `unit`, `city`, `building`, `network`) now come from the POV-constrained game state.
  - tribe payloads now come from `pov.getTribes()` so hidden enemy data is no longer serialized into Python observations.
  - top-level metadata (`tick`, `gameIsOver`, `activeTribeID`, `gameMode`) is emitted from the same POV copy for consistency.
- Updated rendering path in `pol_env/Tribes/src/core/game/PythonEnv.java`:
  - `renderGui()` now calls `gui.update(gs.copy(gs.getActiveTribeID()), null)` so visual debugging reflects the same fog-constrained state the policy receives.
- Extended debugging and inspection tooling for validating fog-constrained behavior:
  - `evaluate_brain.py`:
    - added robust `MOVE` action `repr` parsing (`parse_move_action_repr`) using regex extraction of unit/destination coordinates.
    - added live unit position lookup from `_last_obs` (`get_unit_pos_from_env_obs`) with id-key and key-scan fallback paths.
    - added `format_action_for_debug(...)` so printed chosen/legal `MOVE` actions show relative deltas (`dX`, `dY`) from current unit tile.
    - added `print_policy_move_grid(...)` to render a relative move-probability grid (`POLICY_MOVE_GRID`) centered on the acting unit.
    - added `--show-opening` CLI flag to replay the hardcoded opening action-by-action before policy control starts.
    - when `--show-opening` is enabled, wraps `tribes_env.step` with tracing to print each opening action and optional manual stepping.
    - preserves render/manual-step integration during opening replay and restores the original `step` function afterward.
    - rebuilds action mask/info after opening replay so downstream introspection uses valid post-opening state.
  - `pol_env/Tribes/py/register_env.py`:
    - expanded `score_move(...)` signature to accept `current_override` and explicit `map_size`.
    - applies recovered current coordinates when missing in action `repr`.
    - adds edge-distance fallback pressure when current coordinates are unknown.
    - resolves `map_size` from local observation once and passes through scoring calls.
    - logs per-candidate move metadata (`unit_id`, origin, destination, deltas, score validity) in `scored_moves`.
    - adds `OPENING_MOVE_GRID` score visualization around the selected unit with board-boundary checks and orientation mapping to match Java view.
    - emits explicit fallback message when unit-origin resolution is unavailable.
- Updated benchmark and run-tracking metadata:
  - `model_run_benchmark_log.md`:
    - added run mapping `Tribes-v0__ppo__1__1777986222` -> `Phase1-Learning-007 (1M)`.
- Added Java source manifest file:
  - `pol_env/Tribes/sources.txt`:
    - introduced a repository-local source-file manifest listing Java source paths under `pol_env/Tribes/src`.
    - intended to support repeatable compile/build invocation workflows that rely on explicit source lists.
- Updated changelog run label precision in historical entry:
  - corrected `Phase1-Learning-006 (43M)` to `Phase1-Learning-006 (43.25M)`.

## [Phase1-Learning-006] - 2026-05-04 - 2026-05-05

### Scope
- Learning-only reward-system simplification pass to reduce variance and tighten capture incentives in `pol_env/Tribes/py/register_env.py`.
- Focused on flatter, safer shaping terms and clearer per-turn village-pressure signals.

### Scope Correction
- Realization recorded: recent training runs were not on a drylands-only map configuration.
- Drylands-only terrain is no longer a project requirement.
- Effective Phase 1 map scope is now:
  - fixed `12x12` map
  - generated/managed using the Tribes framework tooling and level pipeline
  - current default wrapper target remains `levels/phase1_12x12_2bardur.csv`
- Prior drylands references remain in older entries as historical planning context.

### Implemented
- Flattened reward/penalty mechanics by removing exponential (`math.exp`) scaling from active shaping logic.
- Updated city-capture reward:
  - replaced decayed capture bonus with flat `+2.0` per city-count increase (`CAPTURE_CITY_BONUS`).
- Updated delayed second-village penalty:
  - now flat `-0.2` per turn (`SECOND_VILLAGE_DELAY_PENALTY`) starting at Turn 4 while still on one city.
- Updated visible-village neglect penalty:
  - now flat `-0.5` per turn (`VISIBLE_VILLAGE_NEGLECT_PENALTY`) after a 2-turn grace window (`VISIBLE_VILLAGE_NEGLECT_GRACE_TURNS`) when a visible uncaptured village exists and city count is still one.
- Added village "breadcrumb" reward:
  - grants `+0.5` per turn (`VILLAGE_BREADCRUMB_REWARD`) when an owned unit is standing on a visible uncaptured village tile.
  - implemented via `_has_unit_on_visible_uncaptured_village(...)`.
- Removed exploration-based shaping reward path from active logic:
  - deleted exploration reward constants/state and `_compute_exploration_reward(...)` usage.
- Verified capture action mask coverage:
  - `ALLOWED_ACTION_TYPES` explicitly includes both `CAPTURE` and `EXAMINE`.
- Updated reward telemetry keys:
  - replaced decayed capture/exploration telemetry with flat-mechanic fields:
    - `reward_capture_city_bonus`
    - `reward_second_village_delay_penalty`
    - `reward_visible_village_neglect_penalty`
    - `reward_village_breadcrumb`
    - `unit_on_visible_uncaptured_village`
- Added standalone policy-inspection script at repository root:
  - `evaluate_brain.py`
  - loads a `.cleanrl_model` checkpoint and runs a single episode with per-step policy introspection
  - prints turn/SPT, critic value estimate, and legal-action probability distribution before each action
  - supports live Java rendering (`--render-java`) and manual step-through controls (`--manual-step`) for one-action-at-a-time inspection
- Initialized and populated benchmark registry file:
  - `model_run_benchmark_log.md`
  - added run-folder-to-plain-label mapping for the 7 tracked models, including:
    - `Phase1-Learning-006 (1M)`
    - `Phase1-Learning-006 (43.25M)`

## [Phase1-Learning-005] - 2026-05-04

### Scope
- Learning-only iteration focused on expanding the hard-coded opening routine to improve early-game efficiency before policy control takes over.
- No gameplay-rule expansion; this phase is limited to deterministic opening optimization, opening validation, and related telemetry.

### Planned Focus Areas
- Expand the deterministic Bardur opening beyond the current baseline sequence to better position early exploration and village capture tempo.
- Prioritize opening actions that increase early economy and map-control readiness before Turn 2 actions.
- Add stricter fail-fast validation for each required opening action so invalid opening states surface immediately during reset.
- Add opening diagnostics to track which scripted opening steps succeeded, which failed, and at what action index.
- Keep the opening logic modular so alternative opening variants can be tested and benchmarked in future learning iterations.

### Implemented
- Updated `pol_env/Tribes/py/register_env.py` `_apply_bardur_opening(...)` to run a scripted opening through the start of Turn 2 before RL takes over.
- Added robust move parsing for Java `repr` strings using regex (`re.findall`) to extract unit/current/destination coordinates from `MOVE` actions.
- Added nested move-scoring helper `score_move(...)` with weighted incentives for:
  - diagonal movement,
  - center-directed movement (distance-to-center reduction),
  - unit dispersion (distance from a second unit when available).
- Implemented explicit Turn 0 / Turn 1 state-machine sequence:
  - Turn 0: `ANIMAL` harvest x2 -> `LEVEL_UP WORKSHOP` -> best-scored `MOVE` -> `END_TURN`
  - Turn 1: ensure Bardur active -> best-scored warrior `MOVE` -> `WARRIOR` spawn/train action -> `END_TURN`
  - End: fast-forward to Bardur active again and return obs at start of Turn 2.
- Added defensive helper logic to improve reset stability:
  - `ensure_bardur_turn(...)` to safely skip non-Bardur turns via `END_TURN`,
  - try/except fallbacks around scored move execution so blocked/malformed actions are skipped instead of crashing.
- Added explicit opener horizon bookkeeping:
  - sets wrapper `_turn_count = 2` after scripted opening completes so RL starts from Turn 2.
- Removed Turn-0 no-move penalty from active reward shaping in `pol_env/Tribes/py/register_env.py`:
  - deleted `T0_NO_MOVE_PENALTY` usage and telemetry field emission
  - rationale: Turn 0 through Turn 2 are now scripted, so this penalty no longer reflects policy behavior.

## [Phase1-Learning-004] - 2026-05-04

### Scope
- Learning-only iteration (v2) for Phase 1 reward design and exploration pressure.
- No gameplay-rule expansion; changes stay focused on reward shaping, diagnostics, and policy learning behavior.

### Planned Reward Updates
- Add early-turn exploration incentive:
  - small positive reward for newly revealed tiles, with strict per-turn cap
  - reward applies only through Turn 10 horizon and is intended to bootstrap movement/exploration decisions
- Add time-decayed village-capture bonus:
  - village capture reward is strongest early and decays each turn toward Turn 10
  - keeps capture objective strong while prioritizing earlier tempo gains
- Add time-escalating penalty for delayed second village:
  - no penalty before Turn 3
  - penalty starts at Turn 3 and scales up each turn through Turn 10 if second village has not been secured

### Planned Conditional Constraints
- Add visible-village neglect penalty:
  - when at least one capturable/visible village exists and city count is still below 2,
    apply a delayed penalty if village remains uncaptured for multiple turns
  - include counter reset behavior when village ownership changes or visibility is lost
- Add opening-tempo guardrail:
  - apply a strong penalty if the initial unit does not move on Turn 0 when a legal move exists
  - treat blocked/no-legal-move cases as exempt to avoid false penalties

### Planned Telemetry
- Add diagnostic info fields to support reward attribution and tuning:
  - explored tile delta (per step and cumulative)
  - first/second village capture turn
  - turns since first visible uncaptured village
  - initial-unit moved on T0 (boolean)
  - per-component reward breakdown (exploration, capture decay bonus, delay penalty, neglect penalty, opening penalty)

### Implemented
- Updated `pol_env/Tribes/py/register_env.py` with Phase 1 learning-v2 reward shaping:
  - exploration reward for newly visited own-unit tiles:
    - `EXPLORATION_REWARD_PER_NEW_TILE = 0.02`
    - per-turn cap `EXPLORATION_REWARD_CAP_PER_TURN = 0.20`
  - time-decayed village capture bonus:
    - `CAPTURE_REWARD_BASE = 1.5`
    - exponential decay `exp(-0.35 * turn_count)`
    - applied when city count increases
  - time-escalating second-village delay penalty:
    - starts at Turn 3 when still on baseline city count
    - scales by `SECOND_VILLAGE_DELAY_BASE * exp(0.35 * (turn_count - 3))`
  - visible-village neglect penalty:
    - tracks consecutive end-turns with visible uncaptured village while still below second village
    - grace window `VISIBLE_VILLAGE_NEGLECT_GRACE_TURNS = 3`
    - penalty escalates exponentially after grace window
  - Turn-0 opening guardrail:
    - applies `T0_NO_MOVE_PENALTY = -3.0` if no `MOVE` is taken before first end-turn and a legal move existed
  - preserved prior hard-failure horizon penalty:
    - `SECOND_VILLAGE_BY_T10_PENALTY = -3.0` if episode reaches Turn 10 with only baseline city count
- Added wrapper helper/state for shaping logic:
  - `_get_owned_unit_tiles(...)`
  - `_compute_exploration_reward(...)`
  - `_has_visible_uncaptured_village(...)`
  - `_has_legal_move_action(...)`
  - per-episode shaping state reset on `reset(...)`
- Updated observation parsing in wrapper to match live schema:
  - city count and scalar features now read from `obs["tribes"]["0"]`
  - uses `star` key (not `stars`) from tribe payload
- Added reward-attribution telemetry keys in `info`:
  - `reward_exploration`
  - `reward_capture_decay_bonus`
  - `reward_second_village_delay_penalty`
  - `reward_visible_village_neglect_penalty`
  - `reward_t0_no_move_penalty`
  - plus shaping state telemetry:
    - `visible_uncaptured_village`
    - `visible_village_streak_turns`
    - `moved_on_t0`

## [Phase1-Learning-003] - 2026-05-04

### Scope
- This update series is reserved exclusively for training/learning improvements to help the bot learn faster and more reliably.
- No gameplay-rule expansion is planned in this section; changes should focus on optimization, exploration, reward-learning behavior, and policy stability.

### Planned Focus Areas
- PPO learning-curve tuning (entropy behavior, policy/value balance, and stability controls).
- Action-selection learning quality under masked discrete actions.
- Reward-shaping and telemetry-guided learning diagnostics to reduce SPT plateaus.
- Hyperparameter iteration for better economy-growth behavior within the fixed Turn-10 horizon.

### Implemented
- Updated reward progression signal in `pol_env/Tribes/py/gym_env.py`:
  - changed per-step reward from absolute `SPT` to `delta_spt` (`current_spt - previous_spt`)
  - keeps `info["spt"]` and `info["delta_spt"]` telemetry intact
- Added village-expansion milestone rewards in `pol_env/Tribes/py/register_env.py`:
  - `FIRST_EXPANSION_BONUS = +1.0` when city count reaches `starting_city_count + 1`
  - `SECOND_EXPANSION_BONUS = +2.0` when city count reaches `starting_city_count + 2`
  - milestone bonuses are one-time per episode and tracked with:
    - `_first_expansion_rewarded`
    - `_second_expansion_rewarded`
- Added Turn-10 hard-failure penalty in `pol_env/Tribes/py/register_env.py`:
  - `SECOND_VILLAGE_BY_T10_PENALTY = -3.0`
  - applied when wrapper horizon truncates at Turn 10 and city count is still at baseline (`current_city_count <= starting_city_count`)
- Added reward diagnostics in wrapper `info` for monitoring and debugging:
  - `info["city_count"]`
  - `info["starting_city_count"]`
  - `info["reward_adjustment"]`
- Added helper method in wrapper:
  - `_get_city_count(obs)` derives city count from `obs["tribe"]["citiesID"]`
- Added wrapper episode-state initialization for milestone logic:
  - sets `_starting_city_count`, `_last_city_count`, and milestone flags after deterministic Bardur opening on reset

## [Phase1-Stability-002] - 2026-05-04

### Added
- Added masked-action support to PPO policy sampling in `py_rl/cleanrl/cleanrl/ppo.py`:
  - `Agent.get_action_and_value(..., action_mask=...)` now accepts a mask tensor
  - invalid action logits are set to `-1e8` before `Categorical(...)`
  - prevents policy entropy/gradient pollution from illegal actions
- Added vector-info action-mask extraction utility in PPO:
  - reads `infos["action_mask"]` and optional `infos["_action_mask"]`
  - falls back to all-valid mask when absent
- Added Phase 1 diagnostic telemetry in PPO for dashboard debugging:
  - `charts/mean_valid_actions`
  - `charts/non_endturn_rate`
  - `charts/mean_delta_spt`
  - `charts/episode_end_spt`
- Added Java level generation helper tooling for fixed-map workflows:
  - `pol_env/Tribes/src/core/levelgen/GenerateLevelCli.java`
  - `pol_env/Tribes/py/generate_fixed_map.py`
  - enables seed-based map generation and freezing to CSV for reproducible training

### Changed
- Updated PPO rollout loop to feed action masks into action sampling:
  - initializes mask from `envs.reset(...)->infos`
  - refreshes mask every step from `envs.step(...)->infos`
- Added deterministic Bardur Turn-0 heuristic opening in `pol_env/Tribes/py/register_env.py`:
  - on reset, executes:
    - `RESOURCE_GATHERING` (ANIMAL) x2
    - `LEVEL_UP` with `WORKSHOP`
  - agent starts from post-opening state (economy head start)
  - reset now fails fast with explicit errors if expected opening actions are unavailable
- Consolidated training map set to a single fixed CSV:
  - retained only `pol_env/Tribes/levels/phase1_12x12_2bardur.csv`
  - removed all other map CSVs under `pol_env/Tribes/levels/`
- Updated Phase 1 wrapper default map:
  - `PHASE1_LEVEL_FILE` now points to `levels/phase1_12x12_2bardur.csv`
- Updated economic action whitelist in `pol_env/Tribes/py/register_env.py`:
  - added `CAPTURE` so village settlement/city capture can be chosen by policy

### Current Training Observation
- Current long-run behavior still plateaus near `SPT = 4` by Turn 10:
  - `charts/episode_end_spt` flat around 4
  - `charts/mean_delta_spt` flat around 0
  - `charts/non_endturn_rate` decreases over training despite legal action count rising
- Interpretation:
  - the policy is not yet converting exploration/movement into economy growth within the 10-turn horizon
  - additional iteration on map layout, horizon pressure, and policy exploration is still needed

## [Phase1-MVP-001] - 2026-05-04

### Added
- Added strict Phase 1 level file:
  - `pol_env/Tribes/levels/phase1_bardur_drylands.csv`
  - Bardur capital (`c:2`) plus a distant dummy enemy capital (`c:1`) to keep Java game state alive
  - drylands-style terrain only (no shallow/deep water tiles)
- Added quick verification script:
  - `test_phase1_constraints.py`
  - validates turn-10 truncation and whitelist-constrained action execution
- Added custom PPO telemetry in `py_rl/cleanrl/cleanrl/ppo.py`:
  - logs `charts/custom_spt_return` from `infos["spt"]` whenever an env episode ends (`truncations` or `terminations`)
  - fallback extraction from `infos["final_info"][env_idx]["spt"]` when direct vector key is unavailable
- Added explicit model checkpoint options to PPO CLI:
  - `--save-model`
  - `--model-path`
  - saves `agent.state_dict()` at end of training
- Added periodic checkpointing controls to PPO CLI:
  - `--save-frequency` (default: `500000`)
  - when `--save-model` is enabled, checkpoint files are written during training as:
    - `runs/<run_name>/model_checkpoint_<global_step>.cleanrl_model`
  - final model save remains:
    - `runs/<run_name>/ppo.cleanrl_model` (or custom `--model-path`)

### Changed
- Updated `pol_env/Tribes/py/register_env.py` to enforce strict Phase 1 wrapper constraints:
  - default level file now `levels/phase1_bardur_drylands.csv`
  - added whitelist filter for legal action types:
    - `END_TURN`, `MOVE`, `EXAMINE`, `RESOURCE_GATHERING`, `CLEAR_FOREST`,
      `GROW_FOREST`, `LEVEL_UP`, `RESEARCH_TECH`, `BUILD`
  - action remapping now uses whitelist-index -> raw Java action index mapping
  - added per-step action mask (`info["action_mask"]`) and action debug metadata
  - added wrapper turn counter based on executed `END_TURN` actions
  - `step()` now returns `truncated=True` when turn counter reaches 10 (unless already terminated)
  - added Phase 1 terminal override in `step()`:
    - Java `done` is ignored (`terminated=False` always in wrapper output)
    - horizon control is Python-only via `truncated=(turn_count >= 10)`
    - debug metadata includes `info["java_done"]` and `info["terminated_overridden"]`
- Updated `pol_env/Tribes/py/gym_env.py` reward logic:
  - removed prior score/relative/terminal shaping
  - reward is now dense absolute Stars-Per-Turn (SPT), computed from observation city production
  - added `info["spt"]` and `info["delta_spt"]`
- Updated strict Phase 1 level to prevent immediate Java single-player game-over:
  - `phase1_bardur_drylands.csv` now includes a distant dummy enemy capital (`c:1`)
  - keeps Java state alive while Python controls episode horizon
- Updated `pol_env/Tribes/py/register_env.py` fail-fast behavior:
  - removed synthetic `NO_OP` fallback path
  - wrapper now raises `RuntimeError` when Java returns zero legal actions

### Validation
- Ran smoke test:
  - `python py_rl/cleanrl/cleanrl/ppo.py --env-id Tribes-v0 --num-envs 4 --total-timesteps 4096 --no-track --save-model`
  - output included `model_saved=runs\Tribes-v0__ppo__1__1777901078\ppo.cleanrl_model`
- Verified TensorBoard event tags in smoke run:
  - `charts/custom_spt_return` present with 149 scalar points
  - confirms custom SPT telemetry is being emitted even when default episodic stats are absent

### Documentation
- Updated `docs/TRAINING.md` with:
  - checkpointing usage for long runs
  - tracked 5,000,000-step launch command with online W&B sync

## [Preflight-002] - 2026-05-04

### Added (Async + Benchmark)
- Added dependency lock file at repository root:
  - `requirements-lock.txt` (captured via `python -m pip freeze`)
  - records exact package versions used in the validated local run environment
- Updated `docs/TRAINING.md` with:
  - preflight sanity command for async PPO smoke run
  - recommended `requirements-lock.txt` workflow for reproducibility

### Validation
- Completed short end-to-end async PPO sanity run:
  - command: `python py_rl/cleanrl/cleanrl/ppo.py --total-timesteps 6144 --num-steps 64 --no-track --no-capture-video --startup-jitter-min-s 0.1 --startup-jitter-max-s 2.0`
  - result: exit code `0`
  - observed SPS progression: `766 -> 1192`
- Completed JVM orphan-process cleanup check around training run:
  - captured Java PIDs before and after run
  - result: `JAVA_NEW=` (no new lingering Java process IDs after `envs.close()`)
- Confirmed warnings cleanup from Tyro typing updates:
  - no `wandb_entity` / `target_kl` None-type parser warnings in sanity run after `Optional[...]` fix

### Added
- Added `py_rl/cleanrl/cleanrl/benchmark_async_vector_envs.py`:
  - runs a quick throughput matrix for `num_envs` in `[12, 16, 20]`
  - executes `ppo.py` with Async settings and startup jitter
  - parses `SPS` output and reports `tail_avg_sps`, `all_avg_sps`, and `peak_sps`
  - auto-sets `POLYVISION_VERBOSE_RESETS=0` for cleaner benchmark logs

### Changed
- Updated `py_rl/cleanrl/cleanrl/ppo.py` to use true parallel stepping:
  - replaced `gym.vector.SyncVectorEnv(...)` with `gym.vector.AsyncVectorEnv(...)`
  - configured multiprocessing context as `context="spawn"` for Windows-safe worker startup
- Added randomized startup jitter in `ppo.py` env factory to reduce JVM launch storms:
  - each worker sleeps a random delay before creating the env
  - default jitter range: `0.1s` to `2.0s`
  - exposed as CLI args:
    - `--startup-jitter-min-s`
    - `--startup-jitter-max-s`
- Updated `pol_env/Tribes/py/register_env.py` reset logging behavior:
  - `Reset: Available actions = ...` now prints only when `POLYVISION_VERBOSE_RESETS=1`
  - default behavior is quiet (`POLYVISION_VERBOSE_RESETS=0`)
- Fixed Windows JVM classpath joining in `pol_env/Tribes/py/gym_env.py`:
  - replaced hardcoded `":"` separator with `os.pathsep`
  - resolves `JavaPackage object is not callable` startup failure when loading `core.game.PythonEnv` on Windows
- Updated `py_rl/cleanrl/cleanrl/ppo.py` defaults and typing:
  - changed `Args.num_envs` default from `4` to `12` for Phase 1 local throughput
  - changed `Args.wandb_entity` to `Optional[str]`
  - changed `Args.target_kl` to `Optional[float]`
  - removes Tyro warnings caused by `None` defaults on non-optional typed fields

### Benchmark
- Executed async throughput benchmark (`py_rl/cleanrl/cleanrl/benchmark_async_vector_envs.py`) on 2026-05-04 with:
  - `AsyncVectorEnv(context="spawn")`
  - startup jitter `0.1s` to `2.0s`
  - `num_envs` in `[12, 16, 20]`
- Results:
  - `num_envs=12`: `tail_avg_sps=1561`, `all_avg_sps=1377`, `peak_sps=1596`
  - `num_envs=16`: `tail_avg_sps=1172`, `all_avg_sps=1097`, `peak_sps=1194`
  - `num_envs=20`: `tail_avg_sps=1058`, `all_avg_sps=937`, `peak_sps=1117`
- Justification for defaulting to `num_envs=12`:
  - best sustained throughput (`tail_avg_sps`) and best peak SPS in benchmark
  - higher env counts degraded throughput due JVM/process overhead in this architecture

## [Preflight-001] - 2026-05-03

### Added
- Created `docs/PLAIN_ENGLISH_GUIDE.md`, a non-technical overview covering:
  - how the codebase works in plain English
  - project goals and phased direction
  - practical steps for designing and training a custom model
- Created `docs/ENVIRONMENT_API.md` with documented contracts for:
  - `TribesGymEnv` reset/step/render/list_actions/close behavior
  - `TribesGymWrapper` observation flattening, action handling, and Gymnasium tuple shape
  - current reward composition and runtime notes
- Created `docs/MVP_PHASE1_SPEC.md` defining Phase 1 constraints and acceptance criteria.
- Created `docs/TESTING.md` with ordered smoke-test workflow and troubleshooting.
- Created `docs/TRAINING.md` with baseline/custom training commands and evaluation entrypoints.
- Added upstream attribution sections to:
  - `README.md`
  - `pol_env/Tribes/README.md`

### Changed
- Reworked root `README.md` into the canonical project entrypoint with:
  - docs navigation map
  - quickstart (compile, venv, install, smoke run)
  - explicit headless runtime expectation note
  - current scope statement for Phase 1 status
- Consolidated high-level project vision into `README.md` as canonical source, including:
  - project vision statement
  - Phase 1 MVP framing
  - architecture/tech stack summary
  - multi-phase roadmap
  - immediate next steps
- Updated `pol_env/Tribes/README.md` to explicitly defer canonical project docs to root `README.md` + `docs/`.
- Expanded root `.gitignore` to cover local runtime artifacts:
  - `pol_env/Tribes/img_step_*.png`
  - `pol_env/Tribes/game_recording_*.mp4`
  - `pol_env/Tribes/py/polytopia_simulator.log`
  - `pol_env/Tribes/game_moves_*.json`
  - `.DS_Store`
  - `*.py[cod]`

### Fixed
- Removed unused `torch` import from `pol_env/Tribes/py/register_env.py`, resolving fresh-setup failure in `test_simple.py` (`ModuleNotFoundError: No module named 'torch'`).

### Removed
- Removed generated/accidental artifacts from tracked workspace files:
  - `pol_env/.DS_Store`
  - `pol_env/Tribes/game_recording_20250914_041435.mp4`
  - `pol_env/Tribes/img_step_0.png`
  - `pol_env/Tribes/img_step_1.png`
  - `pol_env/Tribes/img_step_2.png`
  - `pol_env/Tribes/img_step_3.png`
  - `pol_env/Tribes/img_step_4.png`
  - `pol_env/Tribes/py/polytopia_simulator.log`
  - `py_rl/cleanrl/=0.10.9.7`
- Removed `polyvision_plan.md` after consolidating high-level vision/roadmap ownership into `README.md`.

### Validation
- Verified runner execution:
  - `python pol_env/Tribes/py/run_gym.py` -> exit code `0`
  - `cd pol_env/Tribes/py && python run_gym.py` -> exit code `0`
- Verified smoke test after fixes:
  - `python test_simple.py` -> successful run
- Verified expected headless behavior:
  - Java GUI warning (`HeadlessException` / missing `DISPLAY`) may appear while simulation continues.
