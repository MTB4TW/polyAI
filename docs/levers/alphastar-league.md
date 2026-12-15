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
