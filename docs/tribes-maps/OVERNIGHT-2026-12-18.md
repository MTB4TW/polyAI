# Overnight Dec 17-18: what got built for the 12-tribe / any-map architecture

*Branch `exp/kevin-econ-12tribes`, worktree `.worktrees/tribes12`. Nothing is pushed. Every number in this file is a
**diagnostic** from unit tests or tiny CPU smoke runs (dev seeds 1-100 / 5001-5200, training seeds ≥ 1000001). None
is canonical and none is a strength measurement. No model was trained or evaluated at scale overnight.*

You asked me to build everything left unfinished in `REPORT.md` §A3. Nine builder agents each took one area on their
own branch. A merger joined them (CHANGELOG 197-220), and two review agents then checked the merged code. The audit
table in `REPORT.md` §A3 and the plan in §A5 are updated to match this file.

## The ground rules every item follows

- **Opt-in, off by default.** Every new behaviour is behind an environment variable, a trainer flag or a network-arch
  suffix. With all of them off, the code behaves bit for bit as at 6272e6de, the commit before tonight. This is
  tested per item (for example golden league sampler draws, the 11×11 kernel digests, the evaluator's defaults and
  the plain network's weights all match that commit). The flags-and-contracts review (CHANGELOG 222, see below)
  also compared initial weights, a two-epoch PPO update and real engine rollouts at 11×11, 16×16 and 3 seats against
  that commit.
- **Old checkpoints are refused, not misread.** Anything that changes what a checkpoint sees or does adds its own
  version suffix (`+<name>_v1`). Code that does not know the suffix rejects the checkpoint.
- **No Midjiwan rules data** was read. Unknown ids stay raw ids. Where a question needed the rules (BOOST, part of one
  monument's condition), it is left open, not guessed.
- **Phase 1 unchanged**, and the live bot was not touched.

## What was built, item by item

### Evaluation

**12-tribe evaluator, any board size, N seats** (CHANGELOG 197, `tools/evaluate_polybots.py`)
- *What:* `--learner-tribe aimo`, several tribes, or `all` (the full 12-tribe sweep in one folder, with a per-tribe
  breakdown). `--size 8` or `11`-`30` for any-size checkpoints. `--n-seats 2`-`4`, reporting placements. The
  network's interface (tribe inputs, any-size, full game, N players) is now read from the checkpoint's sidecar, and a
  hand-set flag that disagrees is refused before the engine starts.
- *Why:* we had no way to measure the thing the tribe work is for: does a model win as tribes other than Oumaji?
- *Turn on:* the command-line options above. Defaults give exactly the old evaluator's output.
- *Evidence:* `test_evaluate_polybots_tribes_sizes.py`, including a test that the defaults match the 6272e6de
  module. A 4-game smoke of the 400k checkpoint vs the champion went 0/4; that is far too few games to mean anything.

### Full game

**Real-position coverage of the water and special-tribe moves, and the monument names** (CHANGELOG 198)
- *What:* tests that steer real engine games until the engine offers DISEMBARK and FREEZE_AREA, then check that each
  move is translated onto the right tile and does the right thing when played. An audit of every branch of the
  full-game translator at sizes 11, 14, 16 and 30. One bug fix: a turn without the `opponent` column used to crash
  the full-game translator. The temple and monument names were checked against engine behaviour alone (for example,
  Build 26 is only offered with 100+ stars, so it is the Emperor's Tomb); the existing mapping agrees with every check.
- *Not done:* BOOST. In about 200k steered decisions the engine never offered it, and finding which unit enables it
  would need the rules data. It is tested only on synthetic rows. The peace part of monument 23's condition is also
  untested.
- *Turn on:* nothing new; it covers `POLYVISION_FULL_GAME=1`.
- *Evidence:* `test_full_game_coverage.py`, 12 tests (6 need the engine).

### Speed at other board sizes

**Vectorised observation kernels at any size** (CHANGELOG 199)
- *What:* the fast batched kernels used to assume 11×11, so 14×14 and 16×16 shards took the slow per-slot path. They
  now read the board side from the tile count.
- *Why:* about 1.8× faster env steps at 14×14 (diagnostic: 84 → 155 steps/s, 32 slots), which makes mixed-size
  training affordable.
- *Turn on:* `POLYVISION_BATCHED_ANY_SIZE_VEC=1`.
- *Evidence:* the 11×11 kernel outputs hash to the same digest as before; in lockstep, the fast and slow paths give
  bit-identical observations, rewards and infos at 11, 14 and 16 (`test_batched_any_size_vec.py`).

### League

**Pairing table saved, merged and handed back to main** (CHANGELOG 200)
- *What:* the table of which tribe matchups each role wins is now saved beside every checkpoint, merged over shards
  and reloaded on restart. Each exploiter writes its games against main beside its pool snapshot, and main's shards
  count those as half-weight pseudo-games, so main plays more of the matchups an exploiter has found it loses.
- *Turn on:* launcher `--pairing-persist` (or `POLYVISION_LEAGUE_PAIRING_SHARED` / `_HANDBACK`).
- *Limits:* hand-back files never expire; games against an old main snapshot count as games against main.

**Pairing grouped by starting tech** (CHANGELOG 201)
- *What:* tribes with related starting techs are pooled, so the sampler reaches a useful number of games per cell
  sooner (9 groups over 16 tribes, 6 over the 12 standard ones). Built from our own tech table, not rules data.
- *Turn on:* `--pairing-groups branch` (or `start_tech`).

**Exploiter reset also resets the critic** (CHANGELOG 202)
- *What:* when an exploiter resets to main's weights, its value heads and privileged critic now go back to its own
  starting weights instead of keeping main's value head, which is fitted to main's shaped reward.
- *Turn on:* `--reset-critic`.

**New-parameter learning-rate window restarts every exploiter cycle** (CHANGELOG 203)
- *Turn on:* `--new-param-lr-per-cycle cycle` (or `reset`). Use a multiplier of 1× or less (3× blew up before).

**Population diversity metric** (CHANGELOG 204)
- *What:* how different the league members' play is, from their game fingerprints (a DvD-style log-determinant),
  logged as `league/diversity/*`; `tools/batched/league_diversity.py` gives the same offline.
- *Turn on:* `--diversity-every N`. Set `POLYVISION_LEAGUE_DIVERSITY_BANDWIDTH` to about 0.2: at the default 1.0
  every member looks alike.

*Evidence for the league items:* `test_league_extensions.py` (23 tests, including golden draws recorded on
6272e6de). In a tiny CPU smoke, a league exploiter with every option on published 3 times and logged a critic reset
each time, and a `--resume` reloaded 24 games from the saved table.

### Bigger maps

**Episode caps scale with board size, seats and game length** (CHANGELOG 205)
- *What:* the 1,000-decision and 3,000-engine-action caps were the biggest blocker for 20×20 and larger. They now
  grow with area (and engine actions with seat count too). Example: 20×20 with 2 seats gives 3,306 / 9,917.
- *Turn on:* `POLYVISION_SCALE_EPISODE_CAPS=1` (suffix `+episode_caps_v1`).

**Shaped reward scaled by map area** (CHANGELOG 206)
- *What:* count-based shaping (cities, territory, roads, ...) grows with the board while the win reward does not, so
  on big boards shaping drowned out winning. The shaping weights are now multiplied by 121 / area. Unchanged at 11×11.
- *Turn on:* `POLYVISION_AREA_SHAPING=1`. Training reward only.

**The 9-city cap removed outside the full game** (CHANGELOG 207)
- *What:* cities 10 and up used to lose all their actions (no training, no level-ups). Now they keep them, and the
  city count scalar no longer stops at 9.
- *Not done:* the full game's two overflow planes are not added outside it (that is a new observation block; use
  `POLYVISION_FULL_GAME=1` if you need them).
- *Turn on:* `POLYVISION_UNCAPPED_CITIES=1` (suffix `+uncapped_cities_v1`). Batched slots fall back to the slow path
  with it, because the fast kernels were only certified with the cap.

**Game length separate from the 20-turn horizon** (CHANGELOG 208)
- *What:* longer games on bigger maps without changing what the network sees for turns 1-20. `side` gives 16×16 → 29
  turns, 20×20 → 36.
- *Turn on:* `POLYVISION_GAME_TURNS=side` (or a number or a per-size table; suffix `+game_turns_v1`). The value is
  not stored in the checkpoint, so evaluation needs it set by hand.

**Relative features: distance to our capital and to the nearest seen enemy city** (CHANGELOG 209)
- *What:* 7 new columns per legal action, scaled to [0, 1] at every board size, using only what we can see.
- *Turn on:* `POLYVISION_RELATIVE_FEATURES=1` (suffix `+relative_features_v1`). econ11 still warm-starts with
  unchanged outputs (to 1e-5).

*Evidence for the map items:* `test_map_scaling.py`, including one seeded 11×11 game played with every map flag off
and with all five on, which gives identical observations, legal actions and rewards (CHANGELOG 210).

### Network and observation

**Per-channel observation normalisation for any-size boards** (CHANGELOG 211)
- *What:* `--norm-obs` used to be refused under any-size. It now normalises each plane over real tiles only, and
  leaves the mask and size scalars untouched, so one set of statistics works at every board size.
- *Limit:* an unnormalised checkpoint such as econ11 cannot warm-start a normalised run.
- *Turn on:* `--norm-obs` with `POLYVISION_ANY_SIZE=1`.

**Factorised scorer: pick the source tile, then the action** (CHANGELOG 212)
- *What:* training memory no longer grows with the number of legal actions (diagnostic: +0.3 MB instead of +13.6 MB
  going from 512 to 4,096 legal actions).
- *Limits:* with a teacher/anchor loss it uses the exact, memory-hungry path (a review fix, see below), and warm-
  starting it from econ11 does not keep econ11's behaviour.
- *Turn on:* `--network-arch spatial_resnet_any+factored_scorer`.

**Size curriculum** (CHANGELOG 213)
- *What:* shards change board size between rollouts, so any size mix works with any shard count, and `weak` leans
  toward the sizes the learner is losing on. True per-game sizes are impossible without an engine change: one engine
  batch holds one board size.
- *Turn on:* `POLYVISION_SIZE_CURRICULUM=rotate|weak` (launcher `--size-curriculum`).
- *Cost:* a resized shard's unfinished games end without a result.

**Coordinate planes** (CHANGELOG 214)
- *What:* x, y and distance-to-edge planes computed inside the network. They add no new information, only easier
  access to position. Whether they help is unmeasured.
- *Turn on:* `--network-arch spatial_resnet_any+coord_planes_v1`.

**Strategy-target z** (CHANGELOG 215)
- *What:* AlphaStar-style conditioning. Each game is given a target strategy (first 3 techs, plus roads, giants and
  cities at turn N) taken from our own good games, and the network is told it, with an optional bonus for matching
  it. The input layer starts at zero, so a warm start is unchanged.
- *Turn on:* `--network-arch ...+stratz_v1` with `POLYVISION_STRATZ=1`, or launcher `--stratz-coef C`.
- *Limits:* never trained; the privileged critic does not see z.

### N players

**Placement loss for the per-seat heads** (CHANGELOG 216) and **the heads trained under the privileged critic**
(CHANGELOG 217)
- *What:* the seat heads learn each seat's final place directly (a new `+seat_rank` ranking head), and now train
  even when the privileged critic is the baseline.
- *Turn on:* `--seat-placement-coef C` with `+nseat_value` and/or `+seat_rank`.

**Tribe guess on every opponent slot** (CHANGELOG 218)
- *Turn on:* `--opponent-tribe-aux-all-slots`.

**Every opponent on the training side** (CHANGELOG 219)
- *What:* with 3-4 seats, the reward and the privileged critic used to see only the next seat. They now see all
  opponents.
- *Limit:* the engine still gives a live view of the next seat only. The other seats' views are their last own view,
  patched with what we have explored. A live view needs a small engine change, which is written up in
  `docs/tribes-maps/engine-seat-views.md` but not built.
- *Turn on:* `POLYVISION_ALL_OPPONENT_VIEWS=1` (critic suffix `+all_opp_views_v1`).

*Evidence:* `test_nplayers_seat_heads.py` and the N-player test classes. A tiny 3-4 seat CPU smoke ran with
everything on: losses finite, 59-80% of rows labelled.

### Merge and review

- **Merge** (CHANGELOG 220): every network suffix combines with every other, all suffixes are distinct, and the
  merged flags compose (`test_merged_flags_compose.py`, 6 tests).
- **ML review** (CHANGELOG 221), three fixes:
  - the factorised scorer gave biased gradients to the anchor KL and kickstart losses;
  - the strategy-z bank mixed turn-N and end-of-game targets;
  - the size curriculum logged a period that was never played.
- **Flags and contracts review** (CHANGELOG 222, committed in 670e44f6 after its agent stopped before committing). It makes `--resume` and `--init-from` refuse a map flag
  turned on over a checkpoint without that flag's suffix, makes a `+game_turns_v1` checkpoint require
  `POLYVISION_GAME_TURNS`, and adds `test_tribes12_flags_off_contracts.py`, which checks bit-identity against 6272e6de.

## The 12-tribe sweep of the Dec 17 run (diagnostic)

The training run (league main role, `spatial_resnet_any+tribe_guess` warm-started from econ11, all 12 standard tribes,
11×11) was resumed at 400k with `--fault-recovery` and finished at **1,501,151 steps at 01:43 PST** with no fault events
(retry, drop, restore and inference retry all 0). Its final checkpoint was swept with the new evaluator: every
standard tribe, `champion_polybots`, dev seeds 5001-5200 × 2 seats, 400 games per tribe, argmax. These are the same
games as the econ11 and econ12 sweeps. Folders: `outputs/evaluations/tribesweep_t12m1500k_<tribe>_vs_champion_5001x200`.
**Diagnostic, not canonical.**

| Tribe | econ11 | econ12 | tribes12 1.5M | timeout (1.5M) |
|---|---:|---:|---:|---:|
| aimo | 0.020 | 0.003 | 0.015 | 0.080 |
| bardur | 0.022 | 0.000 | 0.050 | 0.133 |
| hoodrick | 0.028 | 0.028 | 0.030 | 0.215 |
| imperius | 0.033 | 0.015 | 0.045 | 0.182 |
| kickoo | 0.010 | 0.005 | 0.020 | 0.130 |
| luxidoor | 0.028 | 0.015 | 0.025 | 0.230 |
| **oumaji** | **0.510** | 0.395 | **0.270** | 0.220 |
| quetzali | 0.018 | 0.013 | 0.035 | 0.205 |
| vengir | 0.028 | 0.010 | 0.050 | 0.215 |
| xinxi | 0.013 | 0.005 | 0.010 | 0.095 |
| yadakk | 0.005 | 0.005 | 0.025 | 0.122 |
| zebasi | 0.040 | 0.013 | 0.045 | 0.247 |
| pooled, 11 non-Oumaji | 0.022 | 0.010 | 0.032 | |
| pooled, all 12 | 0.063 | 0.042 | 0.052 | |

Paired by game (same seed and seat), 95% interval:
- against econ11: non-Oumaji **+1.0 ± 0.65 points** (n = 4,400); Oumaji **−24.0 ± 5.9 points** (n = 400);
- against econ12: non-Oumaji +2.2 ± 0.6 points; Oumaji −12.5 ± 5.8 points.

**What it means.** The tribe inputs and 12-tribe training buy a small, real gain for the 11 other tribes, which are
still near zero (3%). They cost half of econ11's Oumaji win rate against the champion. Timeouts rose overall (830 of 4,800 games,
17.3%, against econ11's 625, 13.0%), though not for every tribe (Oumaji 22.0% against 23.5%). Per tribe, each
cell is 400 games, so differences of 1-2 points between single tribes are noise. Recorded in
`docs/experiments.md` and `outputs/experiments/league_tribes12_main_v1_1500k_mac.json`.

Likely causes, none tested: Oumaji is now 1/12 of the learner's games instead of all of them; the league opponents are
not the champion; and the run did not use any of the new options (reset critic, pairing groups, size curriculum and
so on).

## Still not built, and why

| Item | Why not | What it would take |
|---|---|---|
| Live views of every opponent in 3-4 seat games | polybots-engine 0.2.0 has no call for an arbitrary seat's view, and the installed engine was not modified | Build and test `Batch.seat_views` from the Rust patch in `engine-seat-views.md`; the Python side already uses it when present |
| Different board sizes inside one shard | One engine batch holds one board side | A padded engine batch, or several batches per shard with the slot machine and kernels taught to span them |
| BOOST coverage; the peace part of monument 23's condition | The engine never offered BOOST; the answer is in the rules data or the engine source, which I did not read | Someone allowed to read the engine source, or a game where BOOST appears |
| Overflow planes outside the full game | A new observation block (layout, stem, critic, kernels) for a case the full game already covers | Use `POLYVISION_FULL_GAME=1` |
| Normalised observations that keep econ11's warm start | The stem conv cannot absorb the statistics exactly at board edges | A new approach, or train normalised runs from scratch |
| Fast kernels for `unit_safety` and the legacy `ObsSliceKernel` | Not on the batched pipeline's path | Port them if a pipeline starts using them |
| Training and evaluation with any of the above | Out of scope overnight; this Mac's GPU silently drops work (`REPORT.md` §A4) | Train on CPU or a cloud GPU, then run the 12-tribe sweep (`--learner-tribe all`, dev seeds) |
| Special-tribe training | Nothing trained overnight | Add the special tribes to a run's tribe lists once the standard 12 work |

## Test evidence (last run, Dec 18, CPU, `nice -n 15`)

The working tree for this run held the committed code at d3b19a3c **plus** the flags-and-contracts reviewer's
uncommitted changes (`polybots_env.py`, `ppo.py`, `ppo_ragged.py` and its new test file).

- **Core CI gate** (`tools/run_core_ci_checks.py --skip-java-build`, the Phase 1 environment, parity and
  rules-version tests): 60 tests, **OK** (3 skipped).
- **Full suites** (`pytest tools/tests pol_env/Tribes/py/tests`, with `ECON11_CHECKPOINT=/nonexistent`, so tests that
  need the econ11 fixture skip): **1,402 passed, 54 failed, 287 skipped** (plus 3,071 subtests passed), 10 minutes.
  The 54 failures are 41 distinct test ids:
  - 38 are on the base commit's known-failure list (`docs/tribes-maps/baseline_failures_5e9f8189.txt`), and 8
    entries of that list (outside `py_rl/cleanrl/tests`, which was not run) now pass.
  - 3 are not on the list, and all 3 pass when run alone (22 passed in a rerun of their two files), so they depend on
    test order:
    - `test_rules_version.py::RulesVersionWrapperTests::test_default_wrapper_reports_original_version` and
      `::test_modern_wrapper_plays_modern_rules`: a module collected earlier still leaks a `POLYVISION_*` variable
      (the merge fixed two such leaks; at least one remains). These two pass in the core CI gate.
    - `test_tribes12_flags_off_contracts.py::DefaultNetworksUnchangedTest::test_initial_weights_as_before_the_merge`
      (the reviewer's uncommitted test): the `mlp` weight digest differs only in the combined run, which points to the
      same kind of leaked variable. The test should clear `POLYVISION_*` before building the networks.

**Morning rerun (Dec 18, after 670e44f6, same command, with a 12-process evaluation sharing the CPU):** 1,402 passed,
54 failed, 287 skipped. 41 distinct failing ids; 38 on the baseline list. The reviewer's digest test now passes
(it builds the networks in a fresh interpreter). The other 3 were `test_rules_version` ×2, caused by
`POLYVISION_COMBAT_MODE`/`PHASE` leaked from earlier modules (the test now drops every `POLYVISION_*` it does not set
and passes with those variables exported), and `test_polybots_extra_actions.py::test_speed`, a wall-clock test that the
concurrent evaluation slowed.

## Branch and commit state

- Branch `exp/kevin-econ-12tribes` in `.worktrees/tribes12`. **Nothing is pushed.**
- Merged into it, as `--no-ff` merges (all ancestors of HEAD): `tribes12/evaluator` 7af3a123, `fullgame` 9a60406e,
  `veckernel` ba4e6f5f, `league` 5bf09879, `mapsenv` f25adba7, `netobs` 32b6256b, `sizecurr` 7a568246,
  `stratz` eb50bebe, `nplayers` d30105b3.
- Commits since the base 6272e6de, in order: the nine merges (e9120c12 … 3315c6e6); the merge follow-up 17cfe99d
  (CHANGELOG 197-220, compose test, merge fixes); the ML review f43d8130, e3f4fdaa, c5ffe10d, d3b19a3c; and the commit
  that adds this file and the `REPORT.md` update.
- The flags-and-contracts review and the two changelog fragments are committed (670e44f6, CHANGELOG 221-222).
- Untouched: the live bot (`polyAI-wt-f3`), `.worktrees/tribes12-run`, and the Dec 17 training run's checkpoints.
