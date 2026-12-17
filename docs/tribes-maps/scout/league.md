# League machinery on the econ line (worktree `.worktrees/tribes12`, read-only)

Paths are relative to `/Users/kevinlai/repos/polyAI/.worktrees/tribes12`. Everything under VERIFIED I read in the source. INFERRED means I reasoned it out but did not run it. I ran no training and no evaluation.

## How it fits together (VERIFIED)

- **Two league modes** in `CombatLeague` (`pol_env/Tribes/py/combat_selfplay.py:551`):
  - **Plain PFSP.** Each game draws simple / scripted / snapshot (`choose`, `:828-851`). The pool is `candidates()`: the newest `MAX_SNAPSHOTS` (default 8, `:561`), or every GLOB snapshot plus the newest `MAX_SELF` own checkpoints (`:564`, `:628-638`).
  - **AlphaStar mix.** `POLYVISION_COMBAT_LEAGUE_MIX=SELF,PFSP,VERIFY` (`:582`, `:712-722`) splits games into a PFSP branch over all history (`:724`), a verification branch with `remove_monotonic_suffix` (`:748`), and self-play against `latest.cleanrl_model` with a curriculum fallback (`:755-773`).
- **Polybots env side.** It builds the league with `league_environ()` and `load_snapshot` (`polybots_env.py:1623-1626`). The champion becomes a PFSP member (`add_fixed_bot`, `:1644-1649`). `reset` calls `league.choose` (`:1680-1690`), and `_end_info` records results and emits `combat_league_opponent`, `combat_league_learner_won` and `combat_league_branch` (`:1930-1948`).
- **Batched path.** Each slot gets its own `CombatLeague` (`batched/slot_machine.py:443-447`, `:487-494`). The loader is `SnapshotPool.loader` (`batched/opponents/snapshot_pool.py:85`), so all slots of a shard share one torch model per checkpoint.
- **Lever launcher.** `tools/batched/launch_lever_run.py:83-143` starts from `bench_combined.coach_env` (`bench_combined.py:103-119`) and overlays it on `record_traces.COACH_ENV` (`record_traces.py:82-114`). Settings:
  - From `COACH_ENV`: `LEAGUE=1`, `SCRIPTED=champion_polybots`, `SCRIPTED_PROB=0.5`, `SWAP_PROB=0.5`, `LEARNER_TRIBES=10`, `MAP=1`, `OPPONENT=rush`.
  - From `coach_env`: `SIMPLE_PROB=0.35`, `MAX_SELF=16`, and GLOB set to `ALLFEAT_1M`.
  - From the launcher: GLOB overridden to base and init (`:91`).
  - Arm 3 sets `MIX=0.35,0.50,0.15` and `--league-latest-every 12288//rows` (`:121-123`), and `ANCESTOR=init` (`:132`).
- **econ11 used arm 3.** It is `kevin_lev_econ11_3` (`docs/experiments.md:121`), so it trained with the mix.

## (a) Frozen copy of the current main, refreshed every N steps

**What exists (VERIFIED):**
- With the mix, `ppo_ragged` writes `<run_dir>/latest.cleanrl_model` every `--league-latest-every` rollouts (`ppo_ragged.py:1468-1477`).
  - The write is atomic, sidecar first (`write_latest_weights`, `:186-199`).
  - It is deleted at the end of the run (`:1709-1710`).
- The league reloads `latest` when its mtime or size changes, and keeps the old one if a load fails (`combat_selfplay.py:775-801`).
- `SnapshotPool._shared_latest` keeps one shared copy per signature (`snapshot_pool.py:60-73`).
- Own historical snapshots are the periodic `model_checkpoint_{step}` saves (`ppo_ragged.py:1656-1666`) into `run_dir`.
  - `SELF_DIR` defaults to `run_dir` only when the mix is on (`:169-170`).
  - Without the mix, `ppo_ragged` never sets `SELF_DIR`; only `ppo.py:1836-1839` does. So `MAX_SELF=16` has no effect in non-mix ragged runs.

## (b) New snapshots join the pool mid-run

**What exists (VERIFIED):**
- `choose()` calls `refresh()` every `REFRESH_EVERY` games (default 20, `:566`, `:834-836`), and `refresh()` re-globs `candidates()` (`:640-643`).
- With the mix, `mix_candidates()` re-globs own history (uncapped, ordered by step, `:656-670`) and every GLOB pattern (`:672-682`).
- So any file whose `.action_interface.json` sidecar exists and that matches GLOB or `SELF_DIR` joins within about 20 games per slot. This includes another process's run dir.
- Snapshots that fail to load are rejected permanently (`:819-826`).

**Caveats:**
- VERIFIED: `SnapshotPool.base` is never evicted (`snapshot_pool.py:52-58`). The league's LRU `cache_size` (`:596`, `:803-817`) evicts only the per-slot copies.
- INFERRED: memory in each shard grows with every distinct checkpoint played. An uncapped own history (a save every 25k steps over 5M steps is about 200 checkpoints) is a long-run risk.

## (c) PFSP / win-rate-weighted sampling

**What exists (VERIFIED):**
- `pfsp_probs` supports `squared` (1-x)^p, `variance` x(1-x) and `linear` (`:136-149`). The win rate is smoothed as (w+1)/(g+2) (`:690-693`), and the non-mix path uses `weights()` (`:853-860`).
- With the mix, a timeout scores 0.5 (`polybots_env.py:1935`; `record`, `:909-934`).

**Gap (VERIFIED):** the win-rate tables are not global.
- Under the mix, `share_league_stats` merges them per shard (`slot_machine.py:700-716`), so with 4 shards there are 4 tables.
- Without the mix, every slot has its own table. With 512 slots per shard, each slot sees few games, so PFSP is close to uniform (INFERRED).
- The trainer-side `LeagueStatsTracker` (`combat_selfplay.py:940`) only logs. It never feeds back into sampling.

## (d) Per-pairing (tribe x tribe) stats

**What exists (VERIFIED):**
- Each game's info carries `polybots_learner_tribe`, `polybots_opponent_tribe`, `polybots_map` and `polybots_learner_seat` (`polybots_env.py:1712-1713`).
- `LeagueStatsTracker.add` keeps only the opponent tribe (`:966-967`), and `scalars` emits `league/tribe_*/<opp>` (`:1025-1029`).
- `TRIBE_LABELS` names only 4 tribes (`:937`).
- There is no learner x opponent matrix, and no PFSP conditioned on tribe.

**Constraints for "any tribe / size / seats" (VERIFIED):**
- The champion is forced to play Bardur (`polybots_env.py:1707-1708`).
- A game has exactly 2 seats (`tribes=[mine, theirs]`, `:1709`).
- The board size is fixed per process and must equal the Tribes catalog width (`:1610-1613`).

## (e) Multiple learners at once

**What exists:**
- VERIFIED: no code coordinates two learners. Each `ppo_ragged` process is an independent run. The only coupling is through the filesystem: GLOB, `SELF_DIR`, `latest`.
- VERIFIED: the launcher picks CUDA, else MPS, else CPU (`launch_lever_run.py:16`). It sets MPS watermarks because a 4 GB AMD GPU faults when MPS oversubscribes its VRAM (`:134-135`; `docs/kevin-econ-runs.md:50`).
- VERIFIED: this Mac has 32 GB of RAM (`hw.memsize`) and is a MacBookPro16,1.
- VERIFIED: a CPU learner is available via `bench_combined.recipe(cpu=True)` (`:137-148`).
- From the brief, not checked: the limit of at most 2 MPS learners. Running 3 learners therefore means 2 on MPS and 1 on CPU, or a smaller `--shape` (INFERRED).

## (f) Win/loss-only reward for an exploiter

**What exists (VERIFIED):**
- `POLYVISION_COMBAT_REWARD_SHAPING_SCALE=0` multiplies every non-outcome weight by 0, which includes all econ and focus terms (`register_env.py:5725`, `:5754-5761`).
- It keeps `win, loss, timeout, early_win, terminal_potential, turn_penalty`. Set `TURN_PENALTY=0`, `EARLY_WIN=0` and `TERMINAL_POTENTIAL=0` for a pure outcome reward.
- The validation still requires loss < timeout < win (`:5744-5747`).
- The alternative `--shaping-scale-schedule` keeps `turn_penalty` even at scale 0 (`polybots_env.py:956-961`; `ppo_ragged.py:1006-1012`, `:1490`).
- The anchor-KL teacher (`--teacher`, `launch_lever_run.py:113-118`) should be off for exploiters.

## (g) Per-game fingerprints already computed

**In every game's end info (VERIFIED):**
- `econ_end_stats` (`polybots_env.py:854-882`): cities, roads, giants, city level mean/max/sum, cities at level 5 or higher, ruins examined, cities connected to the capital.
- `_end_info` (`:1900-1927`): own and enemy cities, enemy capitals held, minimum unit distance to the enemy capital, `combat_first_contact_tick`, units ours/theirs, kills ours/theirs, score.
- Unit counts by type, but only for `RIDER`, `WARRIOR` and `SWORDMAN` (`:1918-1919`).
- `combat_end_component_*`: the per-game reward totals for each term (`:1921-1922`).
- Outcome and tribes.

**Missing (VERIFIED):**
- Tech order: the Tribes path has `combat_end_raw_techs_researched_this_game` (`register_env.py:5991`), but the polybots end info has nothing like it.
- First attack turn.
- The full unit mix.
- Turn summaries exist only in the real-game bot (`tools/real_game_bot.py:385`), not in training.

**Running Elo (VERIFIED):** `EloTracker` takes anchors keyed by the league label (`combat_metrics.py:177-221`). It is wired in at `ppo_ragged.py:1449-1452` and `:1614-1617`, and the launcher defaults to `champion_polybots=1000` (`launch_lever_run.py:157`).

## Proposed minimal design: main + main exploiter + league exploiter

There are 3 `ppo_ragged` processes sharing `runs/league/<name>/`. All are warm-started from econ11 (`/Users/kevinlai/repos/polyAI-wt-f3/runs/play/lev_econ11_5002k/model_checkpoint_5002649.cleanrl_model`, the `.cleanrl_model` file plus its sidecar).

**1. Shared pool layout** (filesystem only, no server):
- `pool/main_<step>.cleanrl_model` plus sidecar.
- `pool/mexp_c<k>.cleanrl_model`, `pool/lexp_c<k>.cleanrl_model`.
- `main/latest.cleanrl_model`.
- `fingerprints/main.jsonl`.
- Writes go sidecar first, then `os.replace`, reusing the `write_latest_weights` pattern (`ppo_ragged.py:186`).
- New file `py_rl/cleanrl/cleanrl/league_roles.py`:
  - `publish(run_dir, state_dict, meta, pool_dir, name)`
  - `RoleConfig.from_env()`, reading `POLYVISION_LEAGUE_ROLE` = `main | main_exploiter | league_exploiter` and `POLYVISION_LEAGUE_ROOT`.

**2. Matchmaking roles** (`combat_selfplay.py`; extend `_choose_alphastar` at `:712` with a role switch):
- **main:**
  - Keep the 0.35/0.50/0.15 mix.
  - GLOB = `pool/*.cleanrl_model`, so exploiter snapshots join PFSP through the existing re-glob.
  - Point the verification branch at `pool/mexp_*` as well. AlphaStar's main verifies against exploiters first; the comment at `:43-44` notes this is not done here yet, "stage A2". The change is a new `_exploiter_verification_branch`.
  - Main publishes a frozen copy every N steps by calling `publish` next to the periodic save (`ppo_ragged.py:1656`).
- **main exploiter** (AlphaStar `MainExploiter.get_match`): new `_main_exploiter_branch`.
  - Play the main's `latest` via `_load_latest`, generalised to take a path from the new `POLYVISION_COMBAT_LEAGUE_TARGET`.
  - If the smoothed win rate against it is 0.1 or lower, use `variance`-PFSP over `pool/main_*` (reuse `_pick_history`, `:737`).
- **league exploiter:** `squared`-PFSP over all of `pool/*` plus the champion. This is the existing `_pfsp_branch` with mix `0,1,0`, so it needs no new code.

**3. Global PFSP table** (fixes (c) for exploiters):
- Add an env option `POLYVISION_COMBAT_LEAGUE_SHARE=process` so that `share_league_stats` (`slot_machine.py:700`) also covers the non-mix path.
- INFERRED: cross-shard sharing is optional, since a shard sees thousands of games.

**4. Cycle, reset and LR decay** (exploiters; new `league_roles.ExploiterCycle`):
- Feed it `batch.final_infos` at `ppo_ragged.py:1607`.
- Publish to the pool when the rolling win rate against the target set reaches 0.7 or higher, or after `cycle_steps` (AlphaStar's rule).
- After publishing, reset:
  - load the econ11 weights into `agent`;
  - clear the Adam state (`optimizer` at `:874`);
  - set `cycle += 1`.
  - The league exploiter resets only with probability 0.25 (AlphaStar).
- LR schedule: replace `lr_now` at `:1530-1534` with `ExploiterCycle.lr(global_step) = lr0 * decay**cycle * (1 - step_in_cycle/cycle_steps)`. `learner_job` already applies `lr_now` (`:1304-1305`).
- Resume: store `cycle` and `step_in_cycle` in `resume_extras` (`:1177`).

**5. Reward:**
- Exploiters: `SHAPING_SCALE=0`, `TURN_PENALTY=0`, `EARLY_WIN=0`, `TERMINAL_POTENTIAL=0`, no teacher; see (f).
- League exploiter also gets a terminal novelty bonus, added trainer-side in a new `league_roles.novelty_bonus(info, archive)`:
  - Apply it on the `done` row of each finished game, before GAE, at `ppo_ragged.py:1597` (`rew` column). This needs no change in the env processes.
  - Bonus: `beta * min(kNN distance of fp to main's archive, cap)`, paid only if the score is 0.5 or higher. INFERRED: the gate stops the exploiter being rewarded for losing in novel ways.
- Fingerprint `fp` (new `league_roles.fingerprint(info)`): standardised vector of `econ_end_stats` + units ours by type + `combat_first_contact_tick` + kills + end turn + cities.
- Main appends its own game fingerprints to `fingerprints/main.jsonl`. The league exploiter reloads it every K rollouts into a bounded archive.

**6. Fingerprint gaps to fill** (`polybots_env.py`; info-only, not observation, so no contract bump):
- Unit counts for every unit type (generalise `:1918`).
- `first_attack_turn` and a per-tech first-research turn (or top-k tech order), tracked in `CombatReward.game_counts` (`:901`). That counter dict already flows into `econ_end_stats`.
- Needs a CHANGELOG entry (rule 5), because the info and the trainer reward change.

**7. Per-pairing stats:**
- `LeagueStatsTracker.add` (`combat_selfplay.py:956`) should key on `(polybots_learner_tribe, polybots_opponent_tribe)` (info at `polybots_env.py:1712`) and emit `league/pair_win_rate/<l>_v_<o>`.
- Extend `TRIBE_LABELS` (`:937`) to all 16 tribe ids.

**8. Launcher:**
- New `tools/batched/launch_league.py`, wrapping `launch_lever_run.build` (`:83`) once per role.
- It sets `POLYVISION_LEAGUE_ROLE`, GLOB, `TARGET`, the reward env and `--exp-name`.
- Main and main exploiter go on MPS. The league exploiter goes on CPU (`recipe(cpu=True)`) with a smaller `--shape`.
- Seat swap 0.5 is already in `COACH_ENV`. Tribes and maps come from `POLYVISION_POLYBOTS_LEARNER_TRIBES`, `OPPONENT_TRIBES` and `MAP` (validated to 2..17 at `polybots_env.py:1512-1514`).
- Out of scope for this design: a different size needs its own process, network and catalog (`:1610`), and a game has only 2 seats (`:1709`).

**9. Cap memory:** add LRU eviction to `SnapshotPool.base`, keyed on the league caches (see (b)).
