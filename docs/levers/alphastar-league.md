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
- CHANGELOG 225 (both opt-in, default off): `POLYVISION_COMBAT_LEAGUE_MIX_MAX_SELF=N` caps the own snapshots in the
  PFSP pool to the newest N, those of age 2N, 4N, 8N, ... (snapshots back from the newest) and the oldest (the
  ancestor when set); verification and the curriculum still see all of them (`combat_selfplay.cap_own_history`).
  `POLYVISION_COMBAT_LEAGUE_PFSP_STATE=<folder>` (relative: inside the run folder) saves the PFSP win-rate table
  there, one `pfsp_shard<offset>.json` per shard, every `POLYVISION_COMBAT_LEAGUE_PFSP_STATE_EVERY` (50) results,
  and reloads it on start averaged over the files with games halved, so a `--resume` keeps it
  (`PfspStatePersistence`; `launch_league.py --pfsp-persist` sets `pfsp_state` for every role).
- CHANGELOG 228 (all opt-in, default off; `launch_league.py --elo-v2 [--elo-window-steps K]` sets the first three for
  every role): training Elo (`combat_metrics.EloTracker`, anchors from `POLYVISION_ELO_ANCHORS`).
  `POLYVISION_ELO_SNAPSHOT_ANCHORS=1`: when a role publishes a pool snapshot it writes `pool/<stem>.elo.json` with its
  `elo/estimate` (only with at least `POLYVISION_ELO_SNAPSHOT_MIN_GAMES`, default 20, games in the window), and games
  against a rated snapshot (opponent label `pool/<stem>`) count as games against an anchor at that frozen rating; the
  sidecars are rescanned every `POLYVISION_ELO_SNAPSHOT_RELOAD` (10) rollouts. For main, `self/model_checkpoint_<N>`
  counts as `pool/main_<N>` when that is rated. `self/latest`, `main/latest` and unrated snapshots never count; the
  fixed anchors keep the scale and one virtual draw each, while all snapshots share one virtual draw (so many lightly
  played snapshots do not pull the estimate). An exploiter's weight reset empties its Elo windows. Pool folder: `POLYVISION_ELO_SNAPSHOT_DIR`, else the
  role's `<league root>/pool`. `POLYVISION_ELO_WINDOW_STEPS=K`: games more than K steps behind the newest leave every
  window (the 300-game caps stay). `POLYVISION_ELO_DETAIL=1`: `elo/ci95_low` / `_high` (Fisher information of the
  MLE), `elo/{win,timeout,loss}_rate_<anchor>`, `elo_split/<sizeN | seatN | oumaji | non_oumaji>` (20 games) and
  `elo_split_games/*`. With snapshot anchors also `elo/estimate_fixed_only`, `elo/games_snapshots`,
  `elo/snapshots_rated`. `tools/league_backfill_elo.py` rates snapshots published before from a role's logged
  `elo/estimate` (TensorBoard events or a CSV / JSONL; `--dry-run`).
  `POLYVISION_ELO_RATE_HOURS=H` (CHANGELOG 229): `elo/per_hour` (least-squares slope of `elo/estimate` against
  `time/wall_hours` over the last H wall hours), `elo/per_hour_since_start` and `elo/change_since_start`; the samples
  survive `--resume` (`elo_rate.json`). `--elo-v2` sets H = 2.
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
