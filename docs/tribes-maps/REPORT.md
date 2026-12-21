# Tribes + Maps: the new architecture, what was built overnight, and what it means

*Morning report for Kevin, Dec 17 2026. Branch `exp/kevin-econ-12tribes` (worktree `.worktrees/tribes12`, on top of Devin's `exp/devin-econ-roads` @ 5e9f8189; `git log 5e9f8189..HEAD`). Nothing is pushed. Every win rate in this report is **diagnostic**, not canonical.*

## How to read this

- **§A** (this front part) answers your four direct questions, gives the overnight results and a full audit of everything we discussed (built / partly built / not built), then lists what I'd do next. Read this first.
- **Parts 1-4** are the deep dive, one per area, each written as: intuition → worked example → the ML backbone (layers, equations, shapes, the papers it borrows from) → where it lives in the code and how to switch it on → honest limits.
  - Part 1a: tribe inputs, the tribe-guess head and the shared opponent network
  - Part 1b: the league (main / main exploiter / league exploiter), PFSP, novelty, learning rates
  - Part 2: any map size (size-free trunk, U shrink/grow, pooling, size-free actions, no 512 cap)
  - Part 3: the full game (missing actions, water, special tribes, server commands, hidden limits)
  - Part 4: any number of players
- **Part 5** is the evidence: the econ11 vs econ12 sweep in full, every test file, and the smoke runs.

Each part was written by one agent from the code and the build reports, then checked claim by claim by a second agent that re-read the code (paths and line numbers are relative to the worktree). I then read and edited the whole report.

---

## A1. The one-paragraph summary

1. **Measure first: econ11 stays.** Against kevinz917's champion (as Bardur), econ11 wins 51% as Oumaji but only 0.5-4% as each of the other 11 tribes. Devin's econ12 is worse: 45.8% at 3.5M and 39.5% at 5M as Oumaji, and also about 1-2% elsewhere. econ11 stays on the live bot and is the warm start for everything new. The big finding is that **our Oumaji-only models do not transfer to other tribes at all**. That is the empirical case for the tribe work.
2. **One new network, `spatial_resnet_any`, carries everything.** It is a masked residual trunk with a board-wide summary fed back to every tile (KataGo-style global pooling) and one zero-initialised shrink/grow (U) level. Opponents go through a shared DeepSets encoder, a tribe-guess head predicts the opponent's tribe, and an optional per-seat value head handles multiplayer. Actions are scored by a pointer-style scorer that reads `(type_id, src_tile, tgt_tile)` integers instead of a size-baked id table.
3. **It starts exactly where econ11 is.** Every new weight that feeds an existing path starts at zero. On real positions the warm-started net's log-probs match econ11 to 1.9e-6 and its value to 2.7e-7 (build report r05). The tests (tolerance 1e-5) also pass with the 11×11 board padded to 16×16 and on special-tribe, mixed-size batches (value 4.2e-7, logits 1.9e-6 there, on rows whose legal set is unchanged).
4. **Four opt-in switches, each with a contract bump, all default off:** `POLYVISION_TRIBE_INPUTS` (`+tribe_inputs_v3`), `POLYVISION_ANY_SIZE` (`+any_size_v1`), `POLYVISION_FULL_GAME` (`+full_game_v1`) and `POLYVISION_N_PLAYERS` (`+n_players_v1`). The league roles are a launcher (`tools/batched/launch_league.py`). With every switch off, behaviour is unchanged: the same failing-test ids as the base commit, and nothing else.
5. **Tests:** 8 new test files, 129 passed and 5 skipped (3 need Java, 2 are deliberate duplicate skips in `test_full_game.py`), plus one test added this morning (`test_aux_reads_the_any_size_layout`, commit 6c708130). The full suites show exactly the base commit's pre-existing failures.
6. **A real training run found a real bug.** The 12-tribe main-role run (econ11 → `spatial_resnet_any+tribe_guess`, 11×11) trained stably for 364k steps:
   - KL stayed around 0.03 and explained variance went 0.92 → 0.94;
   - the tribe guess learned (pre-contact accuracy 34% → 48%, post-contact 25% → 63%).

   Then it crashed on "legal action type id outside the network's 101 types", in the new network's scorer, during the old-logprob recompute in `ppo_update.py` (a trainer path that econ11 runs also use). It is not fixed yet. I added a diagnostic dump and resumed the run from step 300k to catch it in the act (§A4).
7. **Not everything we discussed was built.** §A3 is the honest audit. *(Dec 18: the second overnight built almost all of the gaps listed here, opt-in and untrained; see §A3, §A5 and `OVERNIGHT-2026-12-18.md`. Still open: live views of every opponent need an engine change; the full game's overflow planes outside the full game; per-game sizes inside one shard.)* The main gaps on Dec 17 were:
   - the 9-city cap removed for everyone (full game only, for now);
   - a size curriculum;
   - shaped-reward scaling by map size;
   - pairing-table hand-back to main and grouping by starting tech;
   - strategy-z conditioning;
   - placement cross-entropy for the seat head;
   - fast (vectorised) kernels for sizes other than 11×11;
   - the engine only exposing the next seat's view to the reward and the privileged critic.

---

## A2. Your four questions

### Q1. "Will the action catalog have size-free ids? Is board size an input too?"

**Yes to both, with one nuance on "ids".**

The *global* action id can never be size-free. A pair action such as MOVE (from tile A to tile B) needs n_tiles² ids, so the catalog grows with the fourth power of the side: about 93k ids at 11×11 and about 978k at 20×20. Any network that embeds or decodes those ids is tied to one size. So **the network no longer reads the id at all**. Under `POLYVISION_ANY_SIZE=1`, the environment appends three integers to every legal action:

```
type_id  which kind of action (same 94/101 type names, in the same order, at every board size)
src      the source tile, x·H + y on the true board (−1 if the action has no tile)
tgt      the target tile, the same way (−1 if none)
```

The scorer computes `logit = MLP([h ; E_type[type_id] ; f(features) ; grid[src] ; grid[tgt]])`, where `grid` is the trunk's per-tile output. That is a pointer-network-style scorer: the same weights score "attack from here to there" on 11×11 or 30×30. The global id survives only on the environment side, to send the chosen move back to the engine. The catalog's *type table* is no longer baked into the checkpoint as buffers. Part 2 §2.8 has a worked example of one attack on a 20×20 and a 14×14 board landing on the same padded grid cell.

**Board size is an input in three ways:**
- explicit scalars W/30, H/30 and area/900, plus seat count/4, a map-preset one-hot, unclipped turn scalars and area-normalised city/score/kill counts (15 scalars in all);
- a **mask plane** (1 on the board, 0 on padding), fed to the first conv and used to mask every conv output and every pool (the trunk has no norm layers, and `--norm-obs` is refused under any-size);
- size-scaled pooling terms (KataGo-style `(√area − 11)/10`; KataGo centres at 14, and we centre at 11 so the term is zero on econ11's board).

Part 2 §2.5.

### Q2. "What will you do instead of the 512 legal-action cap?"

Five pieces (Part 2 §2.9):

1. **Ragged (CSR) storage in the rollout buffer.** A position with 3,000 legal actions costs 3,000 entries, not a 16,384-wide padded row.
2. **Per-minibatch padded width.** Each minibatch is padded only to its own longest row, rounded up to a multiple of 32.
3. **Environment arrays stay 512 wide.** Only a position with more than 512 legal actions is widened, so the fast kernels and memory are unchanged for every position at or below 512 (how often big boards exceed 512 has not been measured; the vec kernels run at 11×11 only anyway).
4. **Chunked scoring in 512-slot chunks.** It is exactly equal to unchunked scoring (tested), and a forward+backward pass with 3,000 legal actions runs.
5. **A safety ceiling of 16,384** (`POLYVISION_LEGAL_CEILING`) that **fails loudly** with the count and the first ids, instead of silently truncating.

Honest limit: chunking bounds inference memory, but under autograd training memory still grows with the number of legal actions. A factorised "pick the unit, then its target" scorer would fix that, and it is not built.

### Q3. "Double check that you have integrated everything we've talked about"

I went through every item in the discussion you pasted. The full table is §A3. The short version: the **network**, the **switches**, the **league roles**, the **action gaps**, the **warm start** and the **LR machinery** are built. About a dozen smaller items are partly built or not built, and they are named there, not hidden.

### Q4. "What does it mean for opponents to go through one shared small network?"

Each opponent is written as a fixed 40-number vector:
- tribe one-hot (zero until met), met, score;
- cities of theirs we've seen, at-peace flag;
- seat offset from us (next / after that / after that);
- alive;
- 16 climate flags: the climates of the explored tiles of their territory in the N-player observation. In today's 1v1 observation, slot 0 is derived from the tribe block, so these are the global climate-seen flags (our own climate included), and the cities-seen and at-peace fields are zero.

**One** small MLP φ (40→32→32, 2,368 weights), *with the same weights for every opponent*, turns each vector into a 32-number summary. The summaries are then pooled, with absent seats masked out, by **mean** ("what is the typical opponent like") and **max** ("is *anyone* strong / Polaris / at war with us"). A zero-initialised projection ρ (64→64) adds the result into the scalar branch.

This is **DeepSets** (Zaheer et al. 2017; max pooling as in PointNet). The practical meaning:
- **Order doesn't matter.** Swapping which opponent is stored in slot 0 vs slot 2 changes nothing. Seat order still reaches the network through the seat-offset field inside each vector, which matters in Polytopia.
- **Count doesn't matter.** The same weights handle 1, 2 or 3 opponents. No "3-opponent block" sits untrained while we play 1v1.
- **Learning transfers across seats.** What the network learns about "an Imperius opponent with 4 cities" in slot 0 applies in any slot.
- **Small and cheap.** 6,528 weights in total, about 1.5% of econ11's 425k. With at most 3 opponents, a Set Transformer (attention between opponents) wasn't worth it.

The same per-opponent summaries feed the tribe-guess head, so the guesses are permutation-*equivariant*: swap two opponents and their guesses swap. Part 1a §1a.3 has a worked 2-vs-3-opponent example with numbers.

---

## A3. The integration audit: everything we discussed

**Legend:** ✅ built and tested · 🟡 partly built (what's missing is named) · ❌ not built (deferred).

**Update, Dec 18 2026 (second overnight).** Nine builder branches and two review passes closed most of the gaps below.
Every new item is opt-in and off by default; with every flag off, behaviour and checkpoints are bit-identical to
6272e6de (tested). The CHANGELOG numbers are 197-220 in `CHANGELOG.md`; the two review passes are CHANGELOG 221 (ML) and 222 (flags and contracts). Rows changed by
this update say **(Dec 18)**. The plain-language summary is `docs/tribes-maps/OVERNIGHT-2026-12-18.md`. Nothing new
has been trained or evaluated at scale: every number in the update is a diagnostic from tests or tiny CPU smokes.

### Tribes and the league

| Item | Status | Notes |
|---|---|---|
| One shared main network (not 64 specialists) | ✅ | One `spatial_resnet_any` for all 12 tribes, tribe identity as input. Part 1a |
| Our tribe as input; opponent's tribe once seen; terrain clues | ✅ | 50 scalars (`+tribe_inputs_v3`): own one-hot, opponent one-hot after first contact, met, score, 16 climate-seen flags. The "terrain likelihood" is learned by the guess head from the flags, not hand-computed. Flags beat board shares 84% vs 29% in an offline probe. Part 1a §1a.1 |
| Opponent tribe-guess head + aux loss | ✅ | Per-slot head, labels from the privileged view, balanced pre/post contact. Learned in the real run (pre-contact 34%→48%). Fixed under `ANY_SIZE` (CHANGELOG 192). **(Dec 18)** Every opponent slot can now be trained, not only slot 0: `--opponent-tribe-aux-all-slots` (CHANGELOG 218) |
| Special tribes (Aquarion, Elyrion, Polaris, Cymanti) | 🟡 | No separate network: a 16-wide one-hot times the first layer *is* a learned per-tribe embedding. Their units, techs, terrain and abilities come in via `FULL_GAME`. **(Dec 18)** DISEMBARK and FREEZE_AREA now have real-position coverage (CHANGELOG 198). Still missing: any training on special tribes, and BOOST, which the engine never offered in about 200k steered decisions (which unit enables it can't be found without rule data, which I did not read) |
| League engine: main / main exploiter / league exploiter | ✅ | `league_roles.py`, `ExploiterCycle`, launcher `--roles`. AlphaStar-style matchmaking: PFSP 0.5 / verify 0.15 / self 0.35 for main. Part 1b |
| Shared main exploiter starts **from main** (the old one won 0 of 5,612) | ✅ | Resets to `main/latest` every cycle and trains against a frozen copy of the current main |
| Snapshots exported into the pool mid-run | ✅ | Main publishes every 250k steps (seen in the real run: `main_250245`); exploiters publish when they reach the 0.7 rolling win rate (after 200 games) or after 1M steps in the cycle, whichever comes first |
| Exploiter reward = win/loss only, no shaping | ✅ | `OUTCOME_ONLY_REWARD_ENV` for exploiter roles |
| Novelty only in games not lost | ✅ | kNN distance over game fingerprints, paid only when score ≥ gate: 1.0 for the main exploiter (wins only), 0.5 for the league exploiter (wins and timeouts). β = 0.1, at most 0.3 vs +60 for a win |
| Several exploiters / restarts / past copies / moderate entropy | ✅ | Each cycle adds a new exploiter to the pool. The league exploiter resets with p = 0.25. Main plays past `main_*` copies. ent-coef 0.01 |
| Fingerprint **measurement** / population diversity | ✅ **(Dec 18)** | DvD-style log-det of an RBF kernel over each member's mean fingerprint, plus mean distances, logged as `league/diversity/*` (`POLYVISION_LEAGUE_DIVERSITY_EVERY`, launcher `--diversity-every`; offline `tools/batched/league_diversity.py`). CHANGELOG 204. At the default bandwidth 1.0 the kernel is nearly all ones; use 0.1-0.3 |
| 12×12 pairing table | ✅ | `PairingTable` is a 16×16 grid over all tribe ids. `PairingSampler` samples only the configured tribe lists, with weak-cell weights (main) or 20-60% band weights (exploiters), ε-uniform mixing and a floor for unvisited cells; it also picks the seat count |
| Pairing grouped by starting tech (~8×8) | ✅ **(Dec 18)** | `POLYVISION_LEAGUE_PAIRING_GROUPS=branch\|start_tech` (launcher `--pairing-groups`). Groups come from our own tech tables, not rules data: `branch` gives 9 groups over 16 tribes (6 over the 12 standard ones). The sampler draws a group cell, then a tribe inside each group; the table stays per tribe. CHANGELOG 201 |
| Hand the pairing table back to main with each snapshot | ✅ **(Dec 18)** | Tables are saved (`pairing_table_v1`), merged over shards and reloaded on restart (`POLYVISION_LEAGUE_PAIRING_SHARED`); each exploiter writes its per-cycle table vs main beside its pool snapshot, and main's shards add the newest 4 at weight 0.5 as pseudo-games (`POLYVISION_LEAGUE_PAIRING_HANDBACK`). Launcher `--pairing-persist`. CHANGELOG 200. Limits: hand-back files never expire; games vs an old main snapshot count as vs main |
| Strategy-target z conditioning | ✅ **(Dec 18)**, untrained | `spatial_resnet_any+stratz_v1` with `POLYVISION_STRATZ=1`: z = first 3 techs plus roads/giants/cities at turn N, sampled per game from a bank of our own non-lost games (25% free z), zero-initialised input layer, optional pseudo-reward. Launcher `--stratz-coef`. CHANGELOG 215, plus a review fix (the bank no longer mixes turn-N and end-of-game targets, CHANGELOG 221). No training run or evaluation yet; the privileged critic does not see z |
| LR main: warmup → constant, manual halvings, KL guard, anneal off | ✅ | `--lr-warmup-updates`, `--no-anneal-lr`, `--lr-scale` for halvings on resume, `--target-kl 0.02` |
| LR exploiters: warmup + decay per cycle | ✅ | `cycle_lr` in `league_roles`: warmup, then linear decay to `--exploiter-lr-floor` (0.1×) inside each cycle, restarting every cycle |
| Higher-LR group for new parameters | ✅ (use ≤1×) | `param_groups.py`, `--new-param-lr-mult/--new-param-lr-updates`. **Smoke: 3× gave KL 1.1 on update 1**, so use 1×. **(Dec 18)** The window can restart per exploiter cycle: `POLYVISION_LEAGUE_NEW_PARAM_LR_PER_CYCLE=cycle\|reset` (launcher `--new-param-lr-per-cycle`), CHANGELOG 203 |
| Exploiter reset also resets the critic | ✅ **(Dec 18)** | `POLYVISION_LEAGUE_RESET_CRITIC=1` (launcher `--reset-critic`): value heads come from the exploiter's own start weights, the privileged critic is reloaded from a start file saved at first launch (so `--resume` resets to the same weights), Adam is cleared. CHANGELOG 202 (and 220 for `+seat_rank`) |

### Maps

| Item | Status | Notes |
|---|---|---|
| Board size read per batch | ✅ | P read from the observation width. Masks per row |
| Action-type table not baked into the checkpoint; env supplies type + coordinates | ✅ | Integer legal columns `(type_id, src, tgt)`. Q1 above |
| Integer coordinates | ✅ | via src/tgt |
| Relative features (e.g. distance to capital) | ✅ **(Dec 18)** | `POLYVISION_RELATIVE_FEATURES=1` (`+relative_features_v1`): 7 legal-row columns (flags, Chebyshev distance of source/target to our capital and to the nearest seen enemy city, divided by side − 1). Fog-limited; warm start from econ11 unchanged to 1e-5. CHANGELOG 209 |
| Edge planes + mask plane | ✅ **(Dec 18)** | Mask plane, plus optional coordinate planes in the network (`spatial_resnet_any+coord_planes_v1`: x, y, distance to edge, zero-initialised conv). They add no information, only direct access to position; whether they help is unmeasured. CHANGELOG 214 |
| Per-channel obs normalisation | ✅ **(Dec 18)**, with a limit | `--norm-obs` under any-size now means `per_channel_masked_v1`: statistics per plane channel over real tiles only, size scalars and the mask pass through raw. CHANGELOG 211. Limit: an unnormalised checkpoint such as econ11 cannot warm-start a normalised run (making the stem absorb each statistics update is not exact at board edges, so it was not built) |
| Masked mean + max pooling | ✅ | Plus KataGo's size-scaled mean. Invariant to padding at 11/14/16/30 (exact in float64) |
| Board-wide summary fed back to every tile | ✅ | Global pooling bias in every residual block (KataGo) |
| One shrink-and-grow (U) | ✅ | Stride-2 conv 64→128; two 128-channel masked residual blocks at half size; nearest-neighbour upsample + zero-init 3×3 conv; crop; add |
| Board size and player count as scalars | ✅ | 15 any-size scalars |
| Group games by size | 🟡 | Still one size per shard: one `engine_fast.Batch` holds one board side, so per-game sizes need an engine change (a padded Batch) or several Batches per shard. **(Dec 18)** Shards can now change size between rollouts (`resize_shards`, no JVM restart), so any weighted mix works with any shard count (CHANGELOG 213) |
| Scale shaped rewards by map size | ✅ **(Dec 18)** | `POLYVISION_AREA_SHAPING=1` (or an exponent): count-based potential weights × (121/area)^α; outcome and per-step events unchanged; exactly 1.0 at 11×11. Training reward only, no contract. CHANGELOG 206 |
| Size curriculum toward weak sizes | ✅ **(Dec 18)**, per shard-period | `POLYVISION_SIZE_CURRICULUM=rotate\|weak` (launcher `--size-curriculum`): a deficit scheduler resizes shards between rollouts; `weak` leans toward sizes with low recent score, within [0.5, 2]×. CHANGELOG 213 plus a logging fix (CHANGELOG 221). Costs: a resized shard's unfinished games end without a result; `--resume` restores the curriculum from `<run dir>/size_curriculum.json` (CHANGELOG 226; it restarted from the configured mix before) |
| 9-city cap removed | 🟡 | Under `FULL_GAME`, cities 10+ are drawn on overflow planes and their actions stay legal. **(Dec 18)** Outside the full game, `POLYVISION_UNCAPPED_CITIES=1` (`+uncapped_cities_v1`) keeps every city's actions and counts all cities in the per-area scalar (CHANGELOG 207); with it, batched slots take the legacy path (CHANGELOG 220). Not done outside the full game: the two overflow planes (a new observation block; use `FULL_GAME` for that) |
| Privileged critic and ppo_ragged size-free | ✅ | |
| Fast (vectorised) kernels at sizes other than 11×11 | ✅ **(Dec 18)** | `POLYVISION_BATCHED_ANY_SIZE_VEC=1`: the batched kernels take the side from the tile count. Bit-identical to the legacy path in lockstep at 11, 14, 16; about 1.8× the legacy speed at 14×14 (diagnostic, 32 slots). CHANGELOG 199. Still 11-only: `unit_safety` and the legacy `ObsSliceKernel` (not pipeline components) |
| Contract bump | ✅ | `+any_size_v1` and one suffix per switch; all suffixes distinct (test in CHANGELOG 220) |
| Episode caps scale with size | ✅ **(Dec 18)** | `POLYVISION_SCALE_EPISODE_CAPS=1` (`+episode_caps_v1`): decisions × area/121 × turns/horizon, engine actions also × seats/2, never below the configured values (20×20 2 seats: 3,306 / 9,917), engine actions above 10,000 are refused by the engine (`POLYVISION_ENGINE_ACTION_LIMIT_CLAMP=1` caps them at 10,000; CHANGELOG 224). CHANGELOG 205 |

### Full game, server commands, N players

| Item | Status | Notes |
|---|---|---|
| Fishing mask bug | ✅ | Fixed under `FULL_GAME` |
| Clear / grow forest | ✅ | Translator branches added |
| Water: naval units, Upgrade, Disembark, starfish, bridges, techs 25/26/44 | ✅ **(Dec 18)**, BOOST excepted | DISEMBARK and FREEZE_AREA are now covered on real engine positions, and `full_game_move` has a branch audit at sizes 11/14/16/30; one KeyError fix when a turn lacks the `opponent` column (CHANGELOG 198). BOOST: never offered by the engine, so only synthetic rows are tested |
| Peace / embassy / Diplomacy tech; Resign excluded | ✅ | Plus DECLINE_PEACE. Infiltrate stays dead: the engine has no Infiltrate move |
| Temple 18/19, monuments 23-26 naming | ✅ **(Dec 18)**, one condition open | Checked from engine behaviour alone (where and when each Build id is offered): 17-20 match the four temples, 24/25/26 match Tower of Wisdom / Grand Bazar / Emperor's Tomb, 23 needs Meditation (Altar of Peace). The current mapping agrees, nothing changed. Open: the peace part of 23's condition. CHANGELOG 198 |
| Server commands Stay / 32 / 33 / 37 | ✅ (separate branch) | `fix/kevin-binfmt-pending` (0a883ca4). **Not on the live bot yet**; not part of this update |
| Limits: 512 legal | ✅ | Q2 above. **(Dec 18)** The factorised scorer exists now: `spatial_resnet_any+factored_scorer` (source, then action) keeps update memory bounded by the largest source group instead of K (diagnostic: +0.3 MB vs +13.6 MB from K = 512 to 4096). CHANGELOG 212, plus a review fix: with a teacher/anchor loss it takes the exact path (memory grows with K again there). Warm-starting it does not preserve econ11's function |
| Limits: 200 decisions/turn | ✅ | Scales with area under any-size |
| Limits: "nothing expressible" | ✅ | The guard is kept |
| Limits: 20-turn horizon | ✅ **(Dec 18)** | `POLYVISION_GAME_TURNS=N\|side\|table` (`+game_turns_v1`) sets the game length separately from the horizon (side: 16×16 → 29 turns). CHANGELOG 208. The value is not in the version string, so evaluating needs the flag set by hand (CHANGELOG 222: a checkpoint with this suffix refuses to load without the flag) |
| N players: 2-4 seats | ✅ | engine_fast's maximum is 4 |
| Per-opponent inputs | ✅ | 3 slots × 40 + the DeepSets encoder (Q4) |
| Placement reward | ✅ | Linear in the place between the win and loss weights; ties share the mean place |
| Per-seat value head | ✅ **(Dec 18)** | Placement cross-entropy: `--seat-placement-coef C` with `+nseat_value` and/or the new `+seat_rank` ranking head (CHANGELOG 216). The heads now train under `--privileged-critic` too, as auxiliary heads (CHANGELOG 217); the baseline there remains the privileged critic |
| Reward / privileged critic see all opponents | 🟡 **(Dec 18)** | `POLYVISION_ALL_OPPONENT_VIEWS=1` (critic suffix `+all_opp_views_v1`, CHANGELOG 219): the reward's enemy side and the privileged critic cover every opponent. But engine 0.2.0 still returns only the next seat's live view, so the other seats' views are stale (their last own view) patched with what we have explored. A live view needs `Batch.seat_views` in the engine: the Rust patch is written in `docs/tribes-maps/engine-seat-views.md`, not built or tested (no Rust build here) |
| Evaluator: other sizes / N players | ✅ **(Dec 18)** | `tools/evaluate_polybots.py`: `--learner-tribe T... \| all` (12-tribe sweep), `ANY_SIZE` from the sidecar, `--size 8\|11-30`, `--n-seats 2-4` with placements. CHANGELOG 197. Only this evaluator reads `ANY_SIZE` from the sidecar; league snapshot loading is unchanged |
| 14×14 human games | — | Not used. They need your permission (and Kenzim's, for theirs) |

---

## A4. The overnight training run (diagnostic)

**What:** main role only, `spatial_resnet_any+tribe_guess`, 11×11, tribe inputs on.
- Learner and opponents drawn from all 12 standard tribes.
- Warm start from econ11 (`--critic-actor-pbx`); econ reward recipe 5.
- LR warmup 20 updates, then constant; new-parameter group at 1× for 50 updates; tribe-aux coefficient 0.1.
- MPS, 256 slots in 2 shards of 128, about 130 steps/s.

**What happened (TensorBoard, first 20% vs last 20% of 160 updates, 0 → 364k steps):**

| Signal | Start → end | Reading |
|---|---|---|
| approx_kl | 0.026 → 0.031 | Stable. The zero-init warm start plus 1× new-param LR did not blow up (compare 1.1 at 3×) |
| explained variance | 0.92 → 0.94 | Critic healthy |
| tribe-guess accuracy, pre-contact | 34% → 48% | Learning from the climate flags (chance is about 8% over 12 tribes) |
| tribe-guess accuracy, post-contact | 25% → 63% | Should approach 100%, because the answer is in the inputs; still climbing |
| training win rate (all opponents) | 41% → 13% | **Not a strength measure.** The opponent mix shifts from easy (simple bot, early pool) toward self-play against itself and PFSP-hard opponents. The learner now plays 11 tribes it has never played. Timeouts rose from 15% to 33% |
| win rate vs frozen econ11 | 40% → 23% | Same caveat: as the learner, it is mostly playing non-Oumaji tribes, which econ11 never learned |

**Then it crashed: a GPU/driver fault on this Mac, not a bug in the new network.** Update (09:30 PST)
after six resumes:

- **The symptoms.**
  - Out-of-range action types: once 409,212 slots at once, with type ids near −1.1e12 while the global ids were ordinary.
  - Old-logprob mismatches from 0.1 to 10.6.
  - A Metal assertion inside the resize op.
  - The crashes came at 334k-450k steps, in async and in single-threaded runs alike.
- **The decisive test.** I dumped the exact chunk the live recompute got wrong and replayed it offline with the same
  weights and inputs. It is correct on CPU **and on MPS** (errors of 3-5e-6). In the live process the same forward
  was wrong on 173 of 285 rows. So the inputs and weights were fine, and the GPU computed garbage transiently.
- **The cause.** This is the fault already diagnosed on Dec 15
  (`scratchpad/levers/mps_diagnosis.md`), which hit econ11's composed network in the levers runs (`n1_crashed`,
  `keep_v7`, econ8) and winterD.
  - This Mac's discrete GPU (AMD Radeon Pro 5500M, 4 GB) silently drops Metal work, and PyTorch MPS never checks
    the command-buffer status. Stale buffers then read as indices or activations.
  - The memory cap (`PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0`) is already set by the launcher, and today's kernel log
    shows no allocation failures.
  - But the GPU power-cycles about every 21 s while training (220 power-up events in 2h50m).
- **What changed in code along the way.** Two changes, both bit-identical, kept as harmless hardening:
  - the U level's upsample no longer uses the MPS resize op (CHANGELOG 193);
  - id→type is a CPU-built gather table instead of MPS `bucketize` (CHANGELOG 194).

  A failed old-logprob check now dumps the failing chunk and weights when `POLYVISION_DEBUG_DUMP_DIR` is set.
- **What it means.** Long training of any network on this Mac's GPU is unreliable. The old-logprob check is the canary,
  and it stops an update before it is applied. Options:
  - train on the CPU;
  - turn off automatic graphics switching, which keeps the discrete GPU powered (a system setting Kevin would change);
  - train on a cloud GPU;
  - keep resuming from frequent checkpoints. Built since (CHANGELOG 195, opt-in): the trainer's `--fault-recovery`
    (CPU-verified recompute, last-good rollback, rollout retries, finite-only checkpoints) and
    `tools/batched/resume_loop.py`, which restarts a crashed role from its newest finite checkpoint. Not yet run
    on this Mac's GPU.

The 100k/200k/300k checkpoints are in `runs/PolybotsCombat-v0__league_tribes12_main_v1_main_3__1000001__1797518084/` (local only, not uploaded).

---

## A5. What I'd do next, in order

*Updated Dec 18 2026. Struck-through items were built on the second overnight (details in §A3 and
`docs/tribes-maps/OVERNIGHT-2026-12-18.md`). All of it is code and tests only: nothing new has been trained or
evaluated at scale.*

1. **Pick where to train.** This Mac's GPU silently drops work (§A4), so use the CPU, turn off automatic graphics switching, or use a cloud GPU. Then continue the run from its 400k checkpoint. `--fault-recovery` and `tools/batched/resume_loop.py` (CHANGELOG 195/196) exist but have not yet run on this GPU. **Still open; this is the blocker for everything below.**
2. ~~**Port the 12-tribe evaluator** from `exp/kevin-allfeat-f3` and teach it `ANY_SIZE` from the sidecar~~ (built, CHANGELOG 197). ~~**Run the 12 × 400-game sweep**~~ (done Dec 18 on the 1.5M checkpoint, diagnostic; `OVERNIGHT-2026-12-18.md`): non-Oumaji 3.2% against econ11's 2.2% (paired +1.0 ± 0.65 pt), but Oumaji 27% against 51% (−24 ± 6 pt). Tribe inputs help a little and cost a lot of Oumaji strength.
3. ~~**Cheap gaps:** scale the episode caps; remove the 9-city cap outside the full game; hand the pairing table back with snapshots; reset the critic on exploiter reset~~ (built, CHANGELOG 205, 207, 200, 202). The overflow planes outside the full game were not added (use `FULL_GAME`).
4. **Then a real league:** main + main exploiter + league exploiter, 11×11 first, for a few million steps, with the new league options on (`--pairing-persist --pairing-groups branch --reset-critic --diversity-every N`, diversity bandwidth about 0.2). Non-11 sizes no longer need the slow path (`POLYVISION_BATCHED_ANY_SIZE_VEC=1`, CHANGELOG 199) and can be mixed with `--size-curriculum` plus `POLYVISION_SCALE_EPISODE_CAPS`, `POLYVISION_AREA_SHAPING` and `POLYVISION_GAME_TURNS=side`, but add them only after (2) shows the tribe work pays off.
5. ~~**Deferred research items:** strategy-z conditioning, placement cross-entropy for the seat head, a factorised unit→target scorer, a population-diversity metric~~ (built, CHANGELOG 215, 216/217, 212, 204). **Each is untested in a real training run.** The first ones worth an A/B, once (4) runs: `+seat_rank` with `--seat-placement-coef` for N-seat games, and strategy z on main.
6. **Still not built, and what each needs:**
   - live views of every opponent: build and test the engine's `Batch.seat_views` (Rust patch in `docs/tribes-maps/engine-seat-views.md`); until then `POLYVISION_ALL_OPPONENT_VIEWS` uses stale, patched views;
   - games of several sizes inside one shard: an engine `Batch` that holds several board sides (or several Batches per shard);
   - BOOST coverage and the peace part of monument 23's condition: only answerable from the engine source or rules data, which I did not read;
   - per-channel normalisation that keeps econ11's warm-start function (not exact at board edges);
   - training on special tribes at all.
7. **Live bot:** merge `fix/kevin-binfmt-pending` and restart the bot (econ11 unchanged).

## A6. Branches and state

| Branch | Where | What | Pushed? |
|---|---|---|---|
| `exp/kevin-econ-12tribes` | `.worktrees/tribes12` | Everything in this report, including the merged league roles and the 12-tribe sweep folders | No |
| `exp/kevin-league-roles` | merged into the above | League roles (CHANGELOG 190/191) | No |
| `fix/kevin-binfmt-pending` | `.worktrees/cmdfix` | Live-bot parser for pending engine actions | No |
| `tribes12/{evaluator,fullgame,veckernel,league,mapsenv,netobs,sizecurr,stratz,nplayers}` | merged into `exp/kevin-econ-12tribes` (Dec 18) | The second overnight's builders (CHANGELOG 197-220) plus two review passes; see `OVERNIGHT-2026-12-18.md` | No |

The live bot was not touched: still econ11 on `polyAI-wt-f3`, watched by the cron.


---

## Part 1a: Tribe inputs, the tribe-guess head and the shared opponent network

This part covers what the network knows about tribes and how that knowledge gets into it. There are four pieces:

1. **Tribe inputs.** 50 numbers about our tribe and the opponent's.
2. **Tribe-guess head.** A small classifier that guesses the opponent's tribe before we meet it. Its guess is fed back into the policy.
3. **Opponent set encoder.** One small network shared by every opponent, so the same weights work for 1, 2 or 3 opponents.
4. **Warm start and anchor adapter.** These let econ11, which never saw any of this, start the new network with its play exactly unchanged, and still serve as the new network's KL anchor.

Every piece is opt-in. Every new weight that feeds an existing path starts at zero.

All paths below are relative to the worktree `/Users/kevinlai/repos/polyAI/.worktrees/tribes12`.

---

### 1a.1 Tribe inputs (`POLYVISION_TRIBE_INPUTS=1`, contract `+tribe_inputs_v3`)

**Intuition.** Before this change the policy could not see which tribe it was playing or which tribe it faced. It saw its starting tech and units, plus any enemy units that had come into view. CHANGELOG 182 reports that a run trained as Oumaji got better as Oumaji and worse as Bardur, which suggests it was mixing the tribes up. So we now tell it three things:
- who we are (always shown);
- who the opponent is, but only after first contact, as in the real game;
- what the land we have explored says about the opponent's tribe.

In polybots-engine every tile has a *climate*: the tribe whose homeland it is. The climate shows on every explored tile, so the opponent's land can give its tribe away before we ever meet. CHANGELOG 182 says this happens on 67% of pre-contact steps under random play.

**What the 50 scalars are.** They are appended after the existing scalars. If the full-game, N-player or any-size options are on, their scalars come after the tribe block (layout order in `pol_env/Tribes/py/environment_contract.py:1269-1281`). The block layout is defined in `pol_env/Tribes/py/environment_contract.py:268-313`:

| Offset in block | Width | Name | Value |
|---|---|---|---|
| 0 | 16 | `own_tribe_*` | One-hot of our game tribe id (2..17). Always set. |
| 16 | 16 | `opponent_tribe_*` | One-hot of the opponent's tribe. **All zero until first contact.** |
| 32 | 1 | `opponent_met` | 1 once we have met the opponent. |
| 33 | 1 | `opponent_score` | Score / 1000. Zero until contact. |
| 34 | 16 | `climate_seen_*` | 1 if we have explored at least one tile of that tribe's climate. |

The 16 one-hot positions follow `GAME_TRIBE_IDS = 2..17` (`environment_contract.py:287-290`): 0 Ai-Mo, **1 Aquarion**, 2 Bardur, **3 Elyrion**, 4 Hoodrick, 5 Imperius, 6 Kickoo, 7 Luxidoor, 8 Oumaji, 9 Quetzali, 10 Vengir, 11 Xin-xi, 12 Yadakk, 13 Zebasi, **14 Polaris**, **15 Cymanti**. The special tribes are in bold.

"First contact" follows the real game's rule (polybots-engine `viewer.rs` `known_players`): we first see one of the opponent's units or tiles on our own turn, or we receive a diplomatic message or embassy. On the Tribes Java engine it is `Tribe.tribesMet`. The privileged critic's view sets `revealOpponentTribe` (`REVEAL_OPPONENT_FIELD`), so the critic sees the opponent's tribe from turn 1. That revealed one-hot is also the training label for the guess head (1a.2).

The encoder code:
- `pol_env/Tribes/py/register_env.py:6822-6826` appends the block.
- `_tribe_input_scalars` (`register_env.py:6836`) builds the one-hots, the met flag and the score.
- `_climate_seen_scalars` (`register_env.py:6861`) turns the 16 counts into flags.
- The counts come from `tools/arena_bot.py:581-584`, which counts explored tiles per climate.
- The vectorised batched path computes the same 50 numbers in `pol_env/Tribes/py/batched/kernels/tribe.py:46` (`tribe_block`). `pol_env/Tribes/py/tests/test_batched_tribe_inputs.py` checks it is exactly equal (`assert_array_equal`) to the legacy env's block on real games.

**"Terrain-based tribe likelihood": what it actually is.** It is not a likelihood plane. It is the 16 `climate_seen` **flags**, and the head has to learn the likelihood itself. CHANGELOG 182 measured two design choices (diagnostic):
- **Flags, not board shares.** A few foreign tiles out of 121 give a share of about 0.02, which the network barely notices at PPO learning rates. An offline probe (pre-contact steps from 160 random-play games, a small MLP) reached **84%** held-out accuracy with flags, **29%** with shares, and 29% with our own tribe alone.
- **Flags, not 16 spatial planes.** The guess needs to know *which* tribes' land we have seen, not *where* it is. Planes would add 1,936 mostly-zero inputs and widen the first conv.

The DESIGN spec also asked for "per-opponent climate shares". What was built is per-opponent climate **flags** (see 1a.3). Spatial climate exists only in the full game (`POLYVISION_FULL_GAME=1`): 16 `fg_climate_*` one-hot planes over explored tiles (`pol_env/Tribes/py/full_game.py:118-120`). They are a separate input and start at zero weight.

**Sizes and contract.** For econ11's interface (`spatial_resnet_composed`; polybots, 2.15 rules, unit status, polybots extras), the observation is 182 planes × 121 tiles + 401 scalars = **22,423** values. With tribe inputs it grows to **22,473**. The block sits at flat indices [22423, 22473), which are scalar indices 401..450. I checked this with `init_from.observation_layout_for` on econ11's sidecar.

The environment version gains `+tribe_inputs_v3`, so the loader refuses a checkpoint whose version does not match instead of misreading it. v1 and v2 were smoke-test layouts (v1 had no contact rule, v2 had no climate) and are refused too. The flag is combat-only: `resolve_tribe_inputs` (`environment_contract.py:571-583`) raises an error outside `POLYVISION_COMBAT_MODE=1` / `POLYVISION_PHASE=2`, which keeps Phase 1 untouched.

**Worked example.** We play Oumaji against Imperius. It is turn 2 and we have not met them, but a scout has explored two Imperius-climate tiles. The block reads:
- `own[8]=1`;
- `opponent[*]=0`, `met=0`, `score=0`;
- `climate_seen[8]=1` (our own land), `climate_seen[5]=1` (Imperius land), every other flag 0.

The guess head (next section) reads `climate_seen[5]` directly, so it can put most of its probability on Imperius before contact.

---

### 1a.2 The opponent-tribe guess head and its auxiliary loss (`--opponent-tribe-aux-coef C`, arch suffix `+tribe_guess`)

**Intuition.** After contact, knowing the opponent's tribe is easy because it is an input. The hard and useful case is *before* contact, when the only evidence is indirect: climate flags and any enemy units seen. So we add a small classifier that predicts the opponent's tribe. It is trained with the true tribe as the label. Only the training code sees that label; the policy never sees it at play time. The classifier's probability vector is fed back into the policy, so from turn 1 the policy can act on a belief such as "70% Imperius".

This is a belief-state auxiliary task, in the spirit of UNREAL's auxiliary heads (Jaderberg et al. 2017) and of opponent modelling in deep RL (He et al. 2016, DRON). The label comes from privileged information, as in asymmetric actor-critic (Pinto et al. 2018) and "learning using privileged information" (Vapnik & Vashist 2009).

**ML backbone (spatial_resnet_any version).**
- Notation: `spatial_emb ∈ R^128` is the pooled board embedding (`DEFAULT_WIDTHS["spatial"] = 128`), `e_s ∈ R^64` is the scalar-branch output, `t ∈ R^50` is the raw tribe block, and `φ_k ∈ R^32` is the per-opponent embedding from 1a.3.
- For each opponent slot k = 0, 1, 2, the same head computes

  `g_k = W_2 · ReLU(W_1 · [spatial_emb (128) ; e_s (64) ; t (50) ; φ_k (32)] + b_1) + b_2`

  - `W_1`: 274 → 64
  - `W_2`: 64 → 16, **zero-initialised**

  Code: `py_rl/cleanrl/cleanrl/spatial_any.py:365-369` (construction) and `:410-426` (`scalar_embedding`, the forward). Parameters: 274·64+64 + 64·16+16 = **18,640**.
- The raw tribe block `t` goes straight into the head (the "direct path"). On a warm start the trunk reads the 50 new inputs through *zero* weights, so without this path the head could not see the climate flags at first (CHANGELOG 182).
- **Feedback.** Slot 0's softmax is detached (stop-gradient) and added to the pre-activation of the scalar branch's first layer through `W_g ∈ R^{64×16}`. `W_g` has no bias and is **zero-initialised** (`spatial_any.py:369`, `:425-426`):

  `e_s = ReLU(W_s2 · ReLU(W_s1·s + b_s1 + proj(pool(φ)) + W_g·sg(softmax(g_0))) + b_s2)`

  Here `sg` is stop-gradient. The aux loss therefore never shapes `W_g`: `W_g` learns only from the PPO loss, so the policy uses the guess only as far as acting on it pays off. The head's inputs (`spatial_emb`, and `e_s` computed without the feedback term) are *not* detached, so the aux loss also trains the trunk and the scalar branch. CHANGELOG 182's tests check that the cross-entropy reaches the head and the trunk but not the detached input.
- **Loss** (`py_rl/cleanrl/cleanrl/tribe_guess.py:45-72`). Over the labelled steps of a minibatch, split by the `opponent_met` bit:

  `L_tribe = ½ ( mean_{pre-contact} CE(g_0, y) + mean_{post-contact} CE(g_0, y) )`

  If one group is empty in the minibatch, only the other is used. The loss is added as `loss + C · L_tribe` to the usual PPO loss (policy, entropy and value terms), and it is skipped during the critic warm-up (`py_rl/cleanrl/cleanrl/ppo_update.py:501-509, 725-729, 809-810`). The balancing matters: after contact the answer is already in the inputs, and those steps are most of the batch, so a plain mean would barely train the pre-contact guess.

  *Mini-calculation.* A minibatch has 512 labelled steps: 40 pre-contact with mean CE 1.2, and 472 post-contact with mean CE 0.1.
  - Plain mean: (40·1.2 + 472·0.1)/512 = **0.186**.
  - Balanced: (1.2 + 0.1)/2 = **0.65**.
  - Under the plain mean the pre-contact steps get about 8% of the per-step weight (40/512). Under the balanced loss they get half.
  - With C = 0.5 the aux term adds 0.325 to the loss.

  The label `y` is the argmax of the opponent one-hot in the privileged observation (`tribe_guess.py:34-37`).
- **Logged:** `tribe_guess/cross_entropy`, `acc_precontact`, `acc_postcontact`, `steps_*` and `acc_precontact_turn_NN`, all from each update's first epoch (`tribe_guess.py:74-87`, `ppo_update.py:728-729, 860-861`).

**Flags.** `--opponent-tribe-aux-coef C` (`py_rl/cleanrl/cleanrl/ppo.py:114`) is checked in `ppo._configure_privileged_obs_and_tribe_guess` (`ppo.py:1790-1812`). It needs:
- combat mode;
- `POLYVISION_TRIBE_INPUTS=1`;
- `--privileged-critic`, because the label lives in the privileged observation.

It appends `+tribe_guess` to `network_arch`. The ragged trainer runs the same check (`py_rl/cleanrl/cleanrl/ppo_ragged.py:168-171`). The older composed network (`SpatialResNetAgent`, used by `spatial_resnet_composed`) has the same head without the φ columns (`py_rl/cleanrl/cleanrl/spatial_agent.py:157-178, 232-244`). Its `scalar_embedding` is also used by the exact-forward league snapshot and by the arena `SizedPolicy`, so the guess is kept on those paths too (CHANGELOG 182 stage review fix, `tools/tests/test_tribe_guess_forwards.py`).

**Evidence (all diagnostic, none canonical).**
- From CHANGELOG 182: a smoke run on origin/main, warm-started from `d332k_sp`, 131,072 steps, learner Bardur/Oumaji against 4 opponent tribes (so chance is 25%).
  - Pre-contact accuracy in the last quarter of updates: **52.9%** (over 3,074 steps), up from 32.0% in the first quarter.
  - By turn: 41% on turn 0, rising to 67% on turn 4.
  - Post-contact accuracy: 85.0%. Cross-entropy fell from 2.17 to 0.71.
- Earlier smokes without climate, or with climate as board shares, stayed near chance (23.9-28.5%).
- On the econ line the aux loss is covered only by unit tests (`tools/tests/test_tribe_aux_update.py`). Build report r02 states that no real ragged training run with `--opponent-tribe-aux-coef` has been made.

---

### 1a.3 "What does it mean for opponents to go through one shared small network?" The DeepSets `OpponentSetEncoder`

**Intuition.** With 2-4 players there are 1-3 opponents. We want the *same* weights to describe "an opponent", whoever it is and whatever seat it sits in. So each opponent is written as a fixed-length vector `o_k`. One small MLP φ, with a single set of weights, turns each `o_k` into a 32-number summary. The summaries are then pooled into one fixed-size vector in two ways:
- **mean**: what the typical opponent looks like;
- **max**: the most extreme value of each feature over the opponents, for example "is anyone strong, or Polaris, or at war with us?".

Pooling ignores order and count, so the network is the same object for 1, 2 or 3 opponents, and nothing learned about Imperius in slot 0 has to be relearned for slot 2. The alternative, one input block per seat, would need separate weights per seat and a padded layout. It would also learn nothing for the 3-opponent block from 1v1 games.

**What is in `o_k`** (`OPPONENT_SLOT_DIM = 40`, `environment_contract.py:318-328`):

| Offset | Width | Field |
|---|---|---|
| 0 | 16 | tribe one-hot (zero until met) |
| 16 | 1 | met |
| 17 | 1 | score / 1000 (zero until met) |
| 18 | 1 | cities of theirs we have seen / 10 |
| 19 | 1 | at peace |
| 20 | 3 | seat offset from us, one-hot (next seat, the one after, the one after that) |
| 23 | 1 | alive |
| 24 | 16 | climate evidence: flags for the climates of the explored tiles of *that seat's* territory |

A slot is **present** when its seat one-hot is set (`opponent_present`, `spatial_any.py:237-240`).

Where `o_k` comes from:
- **With `POLYVISION_N_PLAYERS=1`**, the env computes all three slots (`pol_env/Tribes/py/n_players.py:182-239`, `observation_block`), and the network reads them from the observation (`spatial_any.py:398-407`, `opponent_slots`).
- **In today's 1v1 observation**, slot 0 is *derived* from the tribe block (`opponent_slots_from_tribe_block`, `spatial_any.py:218-234`). It copies the tribe one-hot, met, score and `climate_seen`, and sets seat=next and alive=1. Slots 1 and 2 are absent, and the cities and relation fields stay zero. In this derived form the "climate evidence" is the global `climate_seen`, which includes our own climate, not just the opponent's territory.

**ML backbone: DeepSets** (Zaheer et al., NeurIPS 2017): any permutation-invariant function of a set can be written ρ(pool_k φ(x_k)). The max pooling follows PointNet (Qi et al. 2017). Code: `spatial_any.py:243-256`, with the zero-initialised `proj` at `:249`.

```
o       [B, 3, 40]   present [B, 3] (bool)
φ:      Linear(40→32) → ReLU → Linear(32→32) → ReLU        applied to every slot with the SAME weights
φ_k     [B, 3, 32]
mean  = Σ_k present_k·φ_k / max(1, Σ_k present_k)           [B, 32]
max   = max_{k present} φ_k   (0 if no slot is present)     [B, 32]
ρ:      proj = Linear(64→64), ZERO-initialised              [B, 64]
added to the scalar branch's first-layer pre-activation: pre = W_s1·s + b_s1 + proj([mean ; max])
```

The per-slot `φ_k` is also passed to the guess head (1a.2). The head is shared across slots too, so the guesses are *permutation-equivariant*: swapping two opponents swaps their guesses (tested).

**Parameter count** (checked by building the module): φ = 40·32+32 + 32·32+32 = **2,368**, proj = 64·64+64 = **4,160**, total **6,528**. That is about 1.5% of econ11's 425,068 parameters (counted from the checkpoint).

**Two properties, and what they do and do not mean.**
- **Permutation invariance.** The output does not depend on the order in which the slots are *stored*. The network still knows *which seat* each opponent sits in, because the seat-offset one-hot is part of `o_k`. Turn order matters in Polytopia, so this is intended. Here invariance means "no per-position weights", not "blind to seats".
- **Variable count.** Absent slots are masked out of both the mean and the max, so junk stored in an absent slot changes nothing. The test fills the absent slots' non-seat fields with random values and gets the same output to within 1e-6.

**Worked example: 2 vs 3 opponents.** This uses a toy 3-dimensional φ for readability; the real one is 32 wide.
- Two opponents: φ(o_1) = [0.8, 0.0, 0.3] (met, high score, Imperius) and φ(o_2) = [0.2, 0.6, 0.3] (unmet, Polaris climate seen).
  - mean = [0.5, 0.3, 0.3] and max = [0.8, 0.6, 0.3], so ρ's input is [0.5, 0.3, 0.3, 0.8, 0.6, 0.3].
  - Swapping the two slots gives the same numbers.
- A third opponent appears with φ(o_3) = [0.0, 0.9, 0.0].
  - mean = [0.333, 0.5, 0.2] and max = [0.8, 0.9, 0.3]. The weights and the output width are unchanged.
  - The max picked up "someone has a lot of feature 2", while the mean diluted feature 1.
  - The *number* of opponents reaches the network through the `n_seats/4` any-size scalar (read by `+nseat_value`), not through the pool, because the mean normalises the count away.

On the real module with zero `proj`, the output is exactly 0. Tests:
- `tools/tests/test_spatial_any.py:130`: permutation invariance with 1, 2 and 3 opponents, plus junk in absent slots, atol 1e-6.
- `tools/tests/test_spatial_any.py:152`: the agent's `scalar_embedding` with 1, 2 and 3 opponents, per-slot guesses of shape [B, 3, 16], and swap-equivariance of the guesses.
- CHANGELOG 186 also tests 1, 2 and 3 opponents on real N-player observations.

**Why not a Set Transformer.** Set Transformers (Lee et al. 2019) win when the elements interact. With at most 3 opponents, the research scout judged mean+max DeepSets sufficient and much cheaper (`docs/tribes-maps/scout/research.md` §2 and §7).

---

### 1a.4 Warm-starting econ11 with zero-init so its outputs are unchanged

**Intuition.** econ11 is our strongest checkpoint, and we do not want to throw away 5M steps of learning just to add inputs. So the new network is built so that, when its weights are loaded from econ11, it computes *the same function*. Every new input column, and every new layer that feeds an existing path, starts at zero. The new parts contribute exactly nothing until training moves them.

This is the function-preserving growth idea from Net2Net (Chen et al. 2016). It uses the same zero-residual trick as ReZero (Bachlechner et al. 2020), Fixup (Zhang et al. 2019) and KataGo's zero-initialised pooling-bias layers.

**What is zeroed, concretely.**

| New thing | How it starts | Where |
|---|---|---|
| 50 tribe columns of `scalar_backbone.0` (64×401 → 64×451) | zero (layout remap, block `tribe_scalar`) | `py_rl/cleanrl/cleanrl/init_from.py:73-77` (block list), `:283` (`_remap_input_layer`) |
| `opponent_encoder.proj` | zero | `spatial_any.py:249` |
| `tribe_guess_head.2` (64→16) | zero, so the logits are 0 and the softmax is uniform | `spatial_any.py:368` |
| `tribe_guess_input` (16→64) | zero, so the uniform guess adds 0 | `spatial_any.py:369` |
| a stage-1 `tribe_guess_head.0` grown by 32 φ columns | old columns copied, φ columns zero | `init_from.py:352-370` (`_grow_any_columns`) |

When the source is econ11 (which has no head), the φ MLP and `tribe_guess_head.0` start fresh with `layer_init`. That is harmless, because their only outputs go through zero layers.

There is also a guard. For `spatial_resnet_any`, an input layer that exists in the source must be copied, remapped or grown with zero columns. Leaving it at a fresh init is an error (`init_from.py:532-540`).

**Why training can still start.** For a zero layer `y = W x`, the gradient is `∂L/∂W = (∂L/∂y) xᵀ ≠ 0`, so W moves on the very first step. Layers behind W get zero gradient through that path until W ≠ 0. This is the ReZero dynamic.

Optionally, `ppo_batched --scheduler ragged --new-param-lr-mult M --new-param-lr-updates N` puts the parameters the warm start left fresh into a second Adam group. That group runs at M× the learning rate for the first N updates, then at the base rate (`py_rl/cleanrl/cleanrl/param_groups.py:19-41`; names from `spatial_any.new_parameter_names`, `spatial_any.py:587`; flags at `ppo_batched.py:139-140, 291-300`). M defaults to 3. The boost is recorded only when N > 0, so it is off by default. The zero layers listed above that are absent from econ11 (`proj`, `tribe_guess_head.2`, `tribe_guess_input`) count as fresh and get the boost. Zero-*grown* or remapped columns, such as the tribe columns of `scalar_backbone.0`, are not on the fresh list and stay at the base rate.

**Measured equality.** These numbers come from build report r05 (stage-2 review), not re-run by me. econ11 was warm-started into `spatial_resnet_any+nseat_value+tribe_guess` with tribe inputs on and run on real positions (dev seeds 5001-5006), comparing the full `get_action_and_value` with the same chosen slots:
- selected id and slot equal;
- **logprob and entropy: max difference 1.9e-6**;
- **value: max difference 2.7e-7**.

That is float32 rounding. The regression tests assert 1e-5 (`tools/tests/test_spatial_any.py`; `tools/tests/test_econ11_tribe_warm_start.py`, which warm-starts into `spatial_resnet_composed+tribe_guess`). The econ11 test also checks that zeroing or scrambling the tribe block changes nothing at the start (`test_econ11_tribe_warm_start.py:161`).

---

### 1a.5 The anchor adapter (`TribeStrippedAnchor`)

**Intuition.** Runs from econ11 use `--teacher checkpoint:econ11` as a frozen KL anchor: an AlphaStar-style KL to a reference policy, with a coefficient that decays to 0. But the run's observation now has 50 more numbers than econ11 was built for. The adapter cuts those 50 columns out before every anchor forward, so econ11 sees exactly the observation it was trained on.

**Mechanics** (`py_rl/cleanrl/cleanrl/anchor_kl.py`):
- `tribe_strip` (`:64`) returns `(start, end)` of the run's tribe block when the run has tribe inputs (`+tribe_inputs_v3`) and the anchor does not. Otherwise it returns None and the adapter is off.
- `check_interface` (`:81`) compares the versions with that suffix removed, and compares `observation_dim` minus 50. Any other difference is still refused.
- `load_anchor` (`:103`) builds the anchor with `POLYVISION_TRIBE_INPUTS=0` for the construction only, then wraps it.
- `TribeStrippedAnchor` (`:148-165`): its `_obs` (`:156-158`) is `cat([obs[..., :a], obs[..., b:]])`.

The loss itself is unchanged: `coef(t) · mean_s KL(anchor(·|s) ‖ π(·|s))` over the legal slots (`anchor_kl`, `:191`).

The test (`test_econ11_tribe_warm_start.py:199`) checks that the interface check passes, that the anchor runs at econ11's size on the run's rows, and that its KL to the warm start is 0. League snapshots without tribe inputs get the same treatment (`pol_env/Tribes/py/combat_selfplay.py:696`, `without_tribe_inputs`).

---

### 1a.6 Special tribes (Aquarion, Elyrion, Polaris, Cymanti): what the "network for special tribes" ended up being

There is **no separate network, sub-network or learned `nn.Embedding` for special tribes.** A grep for tribe embeddings in the network code finds none. Special tribes go through the same network as every other tribe.
- **Identity** comes from the 16-wide one-hots (own, opponent, and the per-slot `o_k`), at positions 1, 3, 14 and 15. A one-hot multiplied by the first-layer weight matrix *is* an embedding lookup: column i of `W_s1` is a learned 64-dimensional "tribe i" vector. So in effect every tribe, special ones included, has a learned embedding. On the warm start it starts at zero for every tribe.
- **Their units, techs, terrain and abilities** come in through the full game (`POLYVISION_FULL_GAME=1`, CHANGELOG 185) as zero-weighted inputs and as new action-type rows keyed by raw game id:
  - unit planes for the kinds the old encoding missed: naval units, special-tribe units and giants;
  - ice, wetland and mangrove terrain planes;
  - the 16 climate planes;
  - action families such as `GAME_TRAIN/U<id>`, `GAME_RESEARCH/T<id>`, FREEZE_AREA, BREAK_ICE, EXPLODE, BOOST, DECOMPOSE and SWARM.
- The legacy 12-tribe `type` field in `tools/arena_bot.py:533-537` still falls back to Bardur for ids 3, 5, 16 and 17 (they are missing from `TRIBE_TO_OURS`). The true identity reaches the network only through `game_tribe` and the one-hots (`arena_bot.py:539-541`). The Tribes Java engine has only the 12 regular tribes (`TRIBES_ENGINE_TO_GAME_TRIBE`), so special tribes exist only on polybots-engine.
- **Equality on special tribes.** `Econ11SpecialTribesMixedBatchTest` (`tools/tests/test_full_game.py:712`) warm-starts econ11 on Aquarion/Polaris vs Elyrion/Cymanti on a lakes map. The full-game planes are set, and 11×11 rows are batched with 14×14 rows. Build report r09 gives a max value difference of 4.2e-7 and a max logit difference of 1.9e-6 there (tolerance 1e-5).

---

### 1a.7 Data flow at a glance

```
obs [B, 22473]  (econ11 interface + tribe inputs, 11x11, 1v1)
 ├─ planes [B,182,11,11] ─► AnySpatialTrunk ─► spatial_emb [B,128]
 └─ scalars [B,451]
      ├─ tribe block t = scalars[:,401:451] ───────────────────────────┐
      ├─ o [B,3,40] (from the N-player block, else derived from t) ─► φ ─► φ_k [B,3,32]
      │                                    │ masked mean+max [B,64] ─► proj(0-init) ─┐
      └─ W_s1·s + b (tribe columns 0-init) ─┴────────────── + ◄──────────────────────┘
                                                     │ + W_g(0-init)·sg(softmax(g_0))
                                           ReLU ─ W_s2 ─ ReLU ─► e_s [B,64]
  guess head (shared over k): [spatial_emb ; e_s(no feedback) ; t ; φ_k] [B,3,274] ─► 64 ─► g [B,3,16]
  aux loss: balanced CE(g_0, privileged tribe label) × C
```

---

### 1a.8 Honest limits and what is deferred

- **Only slot 0's guess is trained.** Logits for slots 1 and 2 are computed and stored (`last_tribe_guess_slot_logits`), but `ppo_update` passes only `last_tribe_guess_logits` (slot 0) to `TribeGuessAux`. Its label is the tribe block's single opponent, which is the next seat. In 3-4-seat games the other opponents' guesses get no supervised signal.
- **Under `POLYVISION_ANY_SIZE=1` the aux loss reads the wrong columns.** I found this while checking the code, and it is not fixed. `TribeGuessAux` (`tribe_guess.py:29-40`, built at `ppo_update.py:509`) builds `observation_layout(11, 11)` without `any_size`. Any-size observations pad the planes to P and add a mask plane, so the tribe block and the turn scalar move. With the env defaults (the tribes_2020 layout plus tribe inputs, checked with `observation_layout`), the tribe block starts at index 6,424 unpadded, but at 6,545 with any-size at P=11 and at 13,700 at P=16. So on an any-size run the label, the met bit and the turn would be read from unrelated values, and `ppo_ragged` does not refuse the combination. The fix is to build the offsets from the run's layout (`init_from.observation_layout_for(meta)`, or the agent's `tribe_slice`). The existing tests cover the aux loss only on the 11×11 layout.
- **Arch-suffix order.** `_configure_privileged_obs_and_tribe_guess` appends `+tribe_guess` unless the arch already *ends* with it. So pass `spatial_resnet_any+nseat_value+tribe_guess`, with `+tribe_guess` last, as the tests do. `spatial_resnet_any+tribe_guess+nseat_value` would get a second `+tribe_guess`. `split_network_arch` removes only one copy, so `agent_factory` rejects the other as an unknown suffix (checked).
- **The 1v1 tribe block.** The 50-scalar block has a single "opponent", the next seat, and its met flag means "any seat met" (CHANGELOG 186 known gaps). Per-opponent detail exists only in the N-player slot vectors.
- **Climate stays a flag.** It saturates at "seen once" and carries no spatial pattern. Spatial climate planes exist only in the full game.
- **The privileged critic sees one opponent** in N-player games (`other_views` returns only the next seat; CHANGELOG 186 known gaps).
- **No trained evidence on the econ line yet.** Every accuracy number above comes from an earlier origin/main smoke run (diagnostic). The equality numbers are function checks, not strength results. No canonical evaluation exists for any tribe-input or `spatial_resnet_any` checkpoint.

---

## Part 1b: The league engine (main, main exploiter, league exploiter), LR schedules and novelty

All paths below are relative to the worktree `/Users/kevinlai/repos/polyAI/.worktrees/tribes12`. Every code claim was checked against the source. Numbers taken from build reports are marked "(build report rNN)". Every win rate or smoke result here is a **diagnostic, not canonical**. No league run of real length has happened yet.

### 1. Intuition

A single self-play learner tends to chase its own tail. It learns to beat its last few selves, forgets how to beat older strategies, and keeps blind spots that no opponent in its pool happens to probe. AlphaStar's answer (Vinyals et al., *Nature* 2019) is a **league** with three jobs:

| Role | Job in one sentence | What it optimises | What it plays |
|---|---|---|---|
| **Main** | The agent we actually want: robust against everything. | The shaped combat reward (econ/focus presets). Never reset. | 35% its own current weights; 50% PFSP over the whole pool (its frozen copies, every exploiter snapshot, the init checkpoint, plus the champion and simple bot as fixed members in the launcher config); 15% verification, which checks the exploiters first and then its own past. |
| **Main exploiter** | Finds the holes in the *current* main. | Win/loss only. | `main/latest`, falling back to past mains when it can't win. |
| **League exploiter** | Finds strategies that beat the *whole league*, not just main. | Win/loss, plus a small novelty bonus paid only in games it doesn't lose. | Squared PFSP over the whole pool, plus the champion and the simple bot. |

The exploiters do not need to be good players in general. Each one is a probe. When it gets good at beating its target (score at least 0.7), or after 1M steps, it is frozen into the pool, and main then has to learn to beat that probe too. After that the main exploiter is reset, so the next probe starts fresh and can find a *different* hole.

In this repo the three roles are three separate `ppo_ragged` processes. They share one folder, and the filesystem is the only thing coupling them:

```mermaid
flowchart LR
  subgraph root["runs/league/NAME/"]
    P["pool/main_STEP<br/>pool/mexp_cK<br/>pool/lexp_cK"]
    L["main/latest.cleanrl_model"]
    F["fingerprints/*.jsonl"]
  end
  M["main (MPS)<br/>SELF/PFSP/VERIFY 0.35/0.50/0.15"] -- "every 3 rollouts" --> L
  M -- "every 250k steps (frozen copy)" --> P
  M -- "every finished game" --> F
  ME["main exploiter (MPS)<br/>win/loss only"] -- "plays" --> L
  ME -- "score ≥0.7 or 1M steps:<br/>publish mexp_cK, reset to main/latest" --> P
  LE["league exploiter (CPU)<br/>win/loss + novelty"] -- "squared PFSP over" --> P
  LE -- "publish lexp_cK, reset w.p. 0.25" --> P
  F -- "kNN archive" --> LE
  F -- "kNN archive" --> ME
  P -- "re-globbed every 20 games<br/>(PFSP, verify_exploiter)" --> M
```

Every checkpoint is published atomically by `publish` (`py_rl/cleanrl/cleanrl/league_roles.py:196`). The `.action_interface.json` sidecar is written first. Then each file is written to a temporary name and moved into place with `os.replace` (`:193`, `:212`, `:215`). A league that globs the pool only accepts files that already have a sidecar, so it never loads half a checkpoint.

### 2. The three roles: matchmaking and the cycle

#### 2.1 Main

- **Matchmaking.** This is the existing AlphaStar main-agent mix, in `_choose_alphastar` (`pol_env/Tribes/py/combat_selfplay.py:957`). Each game draws u ~ U(0,1) (`:960`):
  - u < 0.50: PFSP over the pool (`_pfsp_branch`, `:969`);
  - u < 0.65: verification (`_verification_branch`, `:993`);
  - otherwise, or if verification finds nothing: self-play against `latest`.
- **What the role adds.** The verification branch now checks the main exploiters first (`_exploiter_verification_branch`, `combat_selfplay.py:1014`). This is AlphaStar's "exploitation check". If main's lowest smoothed win rate against any `pool/mexp_*` is below `EXPLOITER_VERIFY_THRESHOLD = 0.3` (`:185`), main plays one of them, chosen by squared PFSP. Only otherwise does it fall through to its own history, using AlphaStar's `remove_monotonic_suffix` and the `VERIFY_THRESHOLD = 0.7` threshold (`:115`).
- **Publishing.** There are two cadences:
  - `main/latest.cleanrl_model` holds the weights the next rollout acts with. It is written every `--league-latest-every` rollouts (condition at `ppo_ragged.py:1738`, write to `main/` at `:1746`). In the launcher that is `--league-latest-every 3`, computed as `max(1, 12288 // rows)` with rows = 4096 (`tools/batched/launch_lever_run.py:115`). This file is the main exploiter's moving target. The shards reload it whenever its mtime or size changes (`_load_latest`, `combat_selfplay.py:1065`).
  - `pool/main_<step>.cleanrl_model` is a **frozen** copy of the acting weights, written every `POLYVISION_LEAGUE_PUBLISH_EVERY` steps (default 250,000; `role_step`, `ppo_ragged.py:1687`). These copies are the history behind the main exploiter's fallback and everyone's PFSP.
- **Snapshots join mid-run.** Main's `POLYVISION_COMBAT_LEAGUE_GLOB` is `pool/*.cleanrl_model:<init>`. The league re-globs every `POLYVISION_COMBAT_LEAGUE_REFRESH_EVERY` games (default 20; `combat_selfplay.py:784`). So a new `mexp_c3` becomes a PFSP and verification opponent within about 20 games per league table, with no restart.
- **Requirements, checked up front.** `league_role_setup` (`ppo_ragged.py:282`) refuses to start any role without `POLYVISION_COMBAT_LEAGUE=1`. It refuses to start main without the mix and `--league-latest-every` (`:303–304`).

#### 2.2 Main exploiter

- **Matchmaking** (`_choose_role`, `combat_selfplay.py:1026`):
  - Normally it plays `POLYVISION_COMBAT_LEAGUE_TARGET` = `main/latest` (branch `target`).
  - It falls back once it has at least `MIN_LATEST_GAMES = 20` results against the target (`:114`) and its smoothed score there is ≤ `TARGET_FALLBACK_THRESHOLD = 0.1` (`:184`). The score is (Σs+1)/(n+2) over a `LATEST_WINDOW = 50`-game window (`:109`). In fallback it plays **variance-PFSP** over `pool/main_*` (branch `target_history`).
  - The fallback is non-absorbing. Each fallback game pops the oldest target result, so the target keeps getting measured. This deliberately departs from the literal pseudocode, whose window would freeze.
- **The cycle** (`ExploiterCycle`, `league_roles.py:276`):
  - **Score window.** A rolling window of 500 game scores: win 1, timeout 0.5, loss 0 (`game_score`, `:260`). For the main exploiter only games in the `target` branch count (`TARGET_BRANCHES`, `:273`). So the publish rule measures "beats current main", not "beats old mains".
  - **When to publish** (`should_publish`, `:315`):
    - after at least 200 games, if the window mean is ≥ 0.7, with reason `win_rate`;
    - otherwise after `cycle_steps` = 1,000,000 steps, with reason `cycle_steps`.
  - **On publish** (`role_step`, `ppo_ragged.py:1687`), in order:
    1. Finish any async update still in flight.
    2. Write `pool/mexp_c<k>`.
    3. `after_publish` (`league_roles.py:326`) returns `reset=True`. For this role that is always, since `reset_prob` defaults to 1.0.
    4. Reload weights from `main/latest`. If that file or its sidecar is missing or unreadable, use the saved start state instead (`role_reset_weights`, `ppo_ragged.py:1296`).
    5. Clear Adam's moments (`reset_optimizer_state`, `league_roles.py:541`) and copy the weights into the acting network immediately.

**"Initialised from main" versus "frozen main refreshed every N steps".** These are two different objects:
- The main exploiter's **weights** start at `--init` in cycle 0, the same econ11 warm start as main. At every later reset they start at main's then-current weights (`main/latest`). So each cycle begins as an exact copy of the opponent it is about to attack.
- Its **opponent** is `main/latest`, which keeps moving because main rewrites it every 3 rollouts. The frozen `pool/main_<step>` copies, made every 250k steps, are only the fallback curriculum.

There is one main-exploiter process. "Several exploiters" therefore means a sequence: `mexp_c0`, `mexp_c1`, … accumulate in the pool, and main has to keep beating all of them.

#### 2.3 League exploiter

- **Matchmaking:** `_pfsp_branch` with squared weighting over the whole pool (`combat_selfplay.py:1029`). The pool holds:
  - main's frozen copies, every exploiter cycle, and the init checkpoint;
  - the fixed bots. The champion is added as a PFSP member when `SCRIPTED_PROB > 0` (`polybots_env.py:1822–1829`; the launcher's coach env sets 0.5). The simple bot is a member when `SIMPLE_PROB > 0` (`combat_selfplay.py:842–843`; 0.35 in the launcher).
- **Cycle:** the same as the main exploiter, with three differences:
  - Every league game counts toward its score.
  - After a publish it resets with probability `POLYVISION_LEAGUE_RESET_PROB` = 0.25, the default for this role (`league_roles.py:119`).
  - A reset goes back to its own saved start state, `league_reset_state.pt` in its run folder (`ppo_ragged.py:1286`), so a `--resume` resets to the same weights. It does not reset to main.

  The other 75% of the time it keeps its weights and simply starts a new cycle. That lets it keep refining one family of strategies across cycles.

### 3. PFSP (prioritised fictitious self-play): the weighting functions

`pfsp_probs` (`combat_selfplay.py:148`) turns win rates into sampling probabilities. The input is each opponent's smoothed win rate x = (wins+1)/(games+2), which is 0.5 before any game (`win_rate`, `:935`):

| Weighting | f(x) | Used by | Effect |
|---|---|---|---|
| `squared` (AlphaStar "hard") | (1−x)^p, p = `POLYVISION_COMBAT_LEAGUE_PFSP_POWER` = 2 | main's PFSP and verify branches; league exploiter | Spends games on opponents we lose to. |
| `variance` | x(1−x) | main exploiter's fallback over past mains; main's self-play curriculum | Spends games on opponents we beat about half the time, where the outcome carries the most information. |
| `linear` | 1−x | available; no role uses it | |

If every weight is about 0, sampling is uniform.

**Worked example.** I ran `pfsp_probs` on win rates x = [0.1, 0.3, 0.5, 0.7, 0.9] against five snapshots:

| x | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|
| squared | **0.491** | 0.297 | 0.152 | 0.055 | 0.006 |
| variance | 0.106 | 0.247 | **0.294** | 0.247 | 0.106 |

Squared puts half the games on the snapshot we nearly always lose to. Variance peaks at the coin-flip opponent.

This is why the main exploiter's fallback uses variance. When it can't beat current main (≤ 10%), it needs opponents near 50%, where a win/loss reward gives a usable gradient. Sending it to the hardest opponent would just give it zero wins again.

**Where the tables live.** Win-rate tables are shared within a shard process: all slot leagues of a shard use one table (`share_stats`, `combat_selfplay.py:854`). This requires `POLYVISION_COMBAT_LEAGUE_SHARE=process`, which `league_environ` always sets for roles. The tables are **not** shared across shards, so with 4 shards there are 4 independent PFSP tables (build report r01).

### 4. The pairing table and sampler (which tribes play)

**Intuition.** With 16 tribes, a learner that keeps getting drawn as Bardur versus Imperius never learns the matchups it is bad at. The sampler applies PFSP to **matchups** instead of to opponents.

**Data structure.** `PairingTable` (`combat_selfplay.py:212`) holds two float64 arrays, `games[16,16]` and `score[16,16]`. They are indexed by (learner tribe, opponent tribe), and tribe ids 2..17 map to rows 0..15 (`TRIBE_IDS`, `:202`). It also keeps marginal counters per board size and per seat count. A cell's rate is smoothed: (score+1)/(games+2).

- In N-player games the score is the learner's **placement**, scaled from 1 (first) down to 0 (last): `pair_score = (n_seats − place) / (n_seats − 1)`. It is recorded against every opponent tribe in the game (`polybots_env.py:2343–2344`).
- The table is 16×16 in code. The r12 smoke used the 12 standard tribes (ids 2, 4, 6–15), so only a 12×12 block was ever visited (build report r12).

**Sampler** (`PairingSampler`, `combat_selfplay.py:260`; `weight`/`probs` at `:289–300`). Each candidate cell gets a weight:

```
w(cell) = 1                                  if games(cell) < min_games (5)   # floor for unvisited cells
        = (1 − rate)^2                       mode "weak" (main)
        = 1 if 0.2 ≤ rate ≤ 0.6 else 0.2     mode "band" (exploiters)
p = (1 − ε) · w / Σw + ε / n,   ε = 0.1
```

- Main uses `weak`, so it plays its worst matchups.
- Exploiters use `band`, so they play the matchups where they are at 20–60%. That is where an outcome-only learner improves fastest.
- In N-player games, each extra opponent's tribe comes from that seat's own tribe list (`seat_lists`). It is weighted with the same table row given our tribe (`sample`, `:315`).
- The board size is not sampled per game. One engine batch holds one size, so each shard owns one size, and the sampler is conditioned on it (`_pairing_pick`, `polybots_env.py:2009`).

**Worked example (I ran this).** Learner Bardur (4) has 20 games each against tribe 10 (score 0 every time), tribe 12 (score 1 every time) and tribe 13 (all timeouts, 0.5). It has never met tribe 14. The smoothed rates are [0.045, 0.955, 0.5, 0.5 (prior)].

| Opponent | 10 (we lose) | 12 (we win) | 13 (even) | 14 (unvisited) |
|---|---|---|---|---|
| `weak` (main) | **0.404** | 0.026 | 0.129 | **0.441** |
| `band` (exploiter) | 0.100 | 0.100 | **0.400** | **0.400** |

**What is not implemented.** Two natural extensions do not exist in the code: grouping by starting tech, and handing the table back with snapshots so main plays where the exploiter won. Neither is in DESIGN.md §5 either. I grepped the Python sources for `PairingTable` and `pairing.table`. The only users are `combat_selfplay.py`, `polybots_env.py` and tests, plus an unrelated tool.
- Each cell is an independent tribe pair. Nothing pools statistics across tribes that share a starting tech, which would help the 5-game floor converge on 256 cells.
- The table is in memory and per process. It is not written to a snapshot sidecar, not kept in the resume bundle, and not read by another role. It is only logged, as `league/pair_win_rate/<l>_v_<o>` (`pair_scalars`, `combat_selfplay.py:1317`).
- So main learns "where the exploiter won" only at the level of **opponents**, because the `mexp_cK` snapshot enters main's verify and PFSP pool. It does not learn it at the level of **matchups**.
- Treat both items as proposed next steps.

**Default-launcher caveat.** The coach environment sets `POLYVISION_POLYBOTS_LEARNER_TRIBES=10`, which I confirmed in the dry run. The polybots default opponent list is [7, 13, 10] (documented at `polybots_env.py:33`). With launcher defaults the table is therefore 1×3. Pass `--learner-tribes` and `--opponent-tribes` (e.g. `2,4,6,7,8,9,10,11,12,13,14,15`) to get the 12×12 table.

### 5. Exploiter reward: win/loss only, and why

**What gets zeroed.** For both exploiters the launcher applies `OUTCOME_ONLY_REWARD_ENV` (`league_roles.py:180`): `SHAPING_SCALE=0`, `TURN_PENALTY=0`, `EARLY_WIN=0`, `TERMINAL_POTENTIAL=0`. It also removes the anchor-boost variables and the league mix, and it refuses to build an exploiter command that carries `--teacher` (`tools/batched/launch_league.py:79–90`).

**What is left.** Only the outcome terms. In the coach environment these are win +60, timeout −10, loss −15. I read them from the launcher's built role environment; the dry-run printout filters them out. The per-term shaping weights are still present, but `SHAPING_SCALE=0` multiplies them away (`register_env.py:5794`, `:5825`).

**Refusals.** `league_role_setup` (`ppo_ragged.py:282`, exploiter checks at `:306–318`) refuses to start an exploiter if:
- any of the four reward settings is non-zero, unless `POLYVISION_LEAGUE_ALLOW_SHAPING=1`;
- a teacher is set;
- decoupled acting is on (`--rollout-queue` > 1, or an actor refresh by updates or seconds), because a reset has to reach the acting copy immediately.

**Why.** Shaping encodes *our* idea of good play, such as more cities or roads. An exploiter's job is to find whatever actually beats the target, including play that a shaped reward would discourage.

**Why exploiters start from main (the 0 of 5,612 lesson).** The previous exploiter attempt is recorded at `docs/experiments.md:431` (Devin, 2026-11-23, diagnostic):
- **Setup:** it started from the riders-8M checkpoint and trained against kevinz917's frozen champion, which was 75% of its opponents, using the league's *shaped* combat reward.
- **Training:** **5,612 games against the champion, 0 won.**
- **Evaluation:** the starting point was already 0/96/4 against the champion, and every saved checkpoint stayed at 0 wins. Meanwhile its record against `rush` fell from 100/0/0 to 82/6/12.

The win term never fired, so the policy gradient never pointed at "beat the champion". It only pushed the shaped terms, and the agent drifted.

The fix is structural:
- A main exploiter that starts as a copy of main and plays main is in a near-mirror match. Its initial score should be around 0.5, which is where x(1−x), and with it the variance of the outcome reward, is largest.
- If main pulls ahead (score ≤ 0.1), variance-PFSP over older mains keeps the exploiter's score in the informative range instead of at zero.
- AlphaStar instead resets exploiters to the supervised agent. The research scout followed AlphaStar and recommended resetting to econ11 (`docs/tribes-maps/scout/research.md` §7, line 158). The design spec deliberately chose "starts from and resets to the latest main" instead (`docs/tribes-maps/DESIGN.md` §5).

### 6. Novelty bonus: kNN over game fingerprints, paid only when not losing

**Fingerprint.** `fingerprint(info)` (`league_roles.py:388`) maps a finished game's end info to a **D = 93** vector. I checked the length of `fingerprint_names()`, `:373`.

| Block | Dim | Content |
|---|---|---|
| Econ end stats | 8 | cities, roads, giants, mean/max city level, cities at level ≥5, ruins examined, cities connected |
| Units trained by type | 14 + 1 | WARRIOR … DAGGER, plus "other" |
| Units alive at end by type | 14 | |
| Tech first-research turn | 25 | turn number, or 40 if never researched |
| Tech rank among the first 6 researched | 25 | 6 for the first tech, … 1 for the sixth, 0 if not in the first 6 |
| Timing / outcome | 6 | first attack turn, first contact turn, end turn, own cities, kills, units |

The env emits these fields as info only (`_fingerprint_action`, `polybots_env.py:2037`; `_fingerprint_info`, `:2051`), so the observation and the contract are unchanged. Main appends every finished game to `fingerprints/main.jsonl` (`ppo_ragged.py:1291`). Each exploiter appends to `<prefix>_c<k>.jsonl` (`:1293`).

**Archive.** `NoveltyArchive` (`league_roles.py:412`) holds the newest 5,000 fingerprints from **every** `fingerprints/*.jsonl` except the exploiter's own running cycle (`archive_paths`, `:503`). That covers main, all past cycles of both exploiters, and the other exploiter's current cycle. It is reloaded every 10 rollouts (`ppo_ragged.py:1771–1773`).

**Exact formula** (`knn_distance`, `:445`; `novelty_bonus`, `:457`). For a game fingerprint f and archive A = {a_1..a_N}:

```
μ_j = mean_i a_ij,     σ_j = max(std_i a_ij, 1)          (per feature; floor 1 so count features don't explode)
z(v) = (v − μ) / σ
d_i  = ‖z(f) − z(a_i)‖₂ / √D                              (D = 93: an RMS per-feature distance)
nov(f) = mean of the k smallest d_i,  k = 10              (0 if the archive is empty)
bonus = β · min(nov(f), cap) · 𝟙[score ≥ gate]
        β = 0.1, cap = 3.0, gate = 1.0 (main exploiter: wins only) / 0.5 (league exploiter: wins and timeouts)
```

**Where the bonus goes.** `apply_novelty_bonus` (`league_roles.py:509`, called at `ppo_ragged.py:1776`) adds the bonus to the reward of the game's **last learner row** (`done_next`), **before GAE**. GAE then propagates it backward like the terminal reward. If a slot's count of finished games disagrees with its count of `done_next` rows, that slot is skipped rather than risk paying the wrong row.

**Why the gate.** Novelty search and quality-diversity methods (Lehman & Stanley 2011; MAP-Elites, Mouret & Clune 2015) have a known failure mode: an agent rewarded for being different finds endless novel ways to lose. Gating on the outcome makes novelty a tiebreaker *among wins*.

**Worked example.**
- The league exploiter wins at turn 14 with a 6-rider rush and an Organization → Riding → Roads opening, unlike anything in the archive.
- Suppose its 10 nearest archive games are each about 1.2 standardised RMS units away. For reference, on a synthetic archive of 200 standard-normal 93-d vectors, a fresh standard-normal query gave nov ≈ 1.18.
- The bonus is then 0.1 · min(1.2, 3) = **0.12**, added on the final row.
- If the same game is lost, the bonus is 0.
- If it is a timeout, the bonus is 0.12 for the league exploiter and 0 for the main exploiter.

**Scale caveat.** Next to the coach environment's win reward of +60, the maximum bonus β·cap = 0.3 is 0.5% of a win. At the defaults novelty is effectively a tiebreaker, so `--novelty-beta` probably needs to be tuned upward before it shapes behaviour. Also, in cycle 0 the league exploiter's archive holds only main's fingerprints, so the bonus is 0 until main has written some (build report r01).

### 7. Where diversity comes from (and how it is measured)

| Mechanism | Where | On by |
|---|---|---|
| **Restarts:** main exploiter resets to main/latest every cycle; league exploiter resets to its start w.p. 0.25 | `ExploiterCycle.after_publish` (`league_roles.py:326`), `role_step` (`ppo_ragged.py:1687`) | role env var |
| **Past selves:** frozen `main_<step>` every 250k steps; main's PFSP and verification over the pool | `combat_selfplay.py:969`, `:993` | `POLYVISION_LEAGUE_PUBLISH_EVERY` |
| **Several exploiters over time:** each cycle adds `mexp_cK` / `lexp_cK` to the pool; main must beat each (verify_exploiter while the min rate is < 0.3) | `combat_selfplay.py:1014` | `POLYVISION_COMBAT_LEAGUE_EXPLOITER_GLOB` (set by `league_environ`) |
| **Behaviour novelty** (league and main exploiter) | `league_roles.py:412–465` | `POLYVISION_LEAGUE_NOVELTY_BETA` (launcher `--novelty-beta 0.1`) |
| **Matchup diversity:** pairing sampler with ε = 0.1 uniform mixing and a weight floor of 1 for unvisited cells | `combat_selfplay.py:260` | `POLYVISION_LEAGUE_PAIRING=1` |
| **Seat swap:** learner moves second half the time | coach env `POLYVISION_COMBAT_LEAGUE_SWAP_PROB=0.5` | launcher default |
| **Policy entropy bonus** | `--ent-coef 0.01` (coach recipe) | always |

**Measurement.** What exists today:
- the fingerprint logs themselves;
- the TensorBoard scalars `league_role/archive_size`, `novelty_games_paid`, `novelty_bonus_sum`, `cycle`, `cycle_win_rate`, `cycle_games`, `published` and `reset` (`ppo_ragged.py:1703–1732`);
- the per-matchup win rates.

There is no population-level diversity *metric* yet. Candidates include a DvD-style log-determinant of a kernel over snapshot fingerprints (Parker-Holder et al. 2020) and PSRO-style response diversity (Liu et al. 2021). Either would have to be computed offline from `fingerprints/*.jsonl`.

### 8. Learning-rate schedules

**Main: warmup, then constant** (`lr_at`, `league_roles.py:230`; used at `ppo_ragged.py:1824`):

```
lr(u) = lr0 · min(1, max(1,u)/W) · scale        (with --no-anneal-lr; W = --lr-warmup-updates)
```

- **Why constant.** Self-play is non-stationary, so annealing to 0 freezes the learner while the league keeps moving. AlphaStar, OpenAI Five and KataGo ran near-constant rates with occasional manual drops, and the plasticity-loss literature points the same way (Dohare et al., *Nature* 2024; Nikishin et al. 2022). Source: research scout §5.
- **Launcher settings for main:** `--learning-rate 2.5e-4 --lr-warmup-updates 20 --no-anneal-lr` (from the dry run). Worked values: update 1 runs at 0.05·lr0 = 1.25e-5, update 10 at 0.5·lr0, and update 20 onward at 2.5e-4.
- **Manual halvings.** Resume with `--lr-scale 0.5`. The LR flags are objective options, so a resumed run reports the change (`resume.py:77–79`).
- **With annealing on.** `--lr-floor F` keeps the rate at or above F·lr0. With warmup 0, floor 0 and scale 1, `lr_at` reduces exactly to the old `(1 − step/total)·lr0` (docstring, and it is tested).

**KL guard.** The coach recipe passes `--target-kl 0.02` with `--update-epochs 8` and `--num-minibatches 8`. In `ppo_update.py:833`, after **each full epoch**, the update stops early if the last minibatch's `approx_kl = mean((r − 1) − log r)` exceeds 0.02. That is Schulman's k3 estimator (`:762`). The guard can therefore cut epochs 2–8, but it cannot stop the **first** epoch's 8 minibatch steps.

**Exploiters: warmup, then decay, restarted every cycle** (`cycle_lr`, `league_roles.py:245`; `ExploiterCycle.lr`, `:338`; called at `ppo_ragged.py:1819`):

```
peak  = lr0 · D^cycle                        (D = --lr-cycle-decay, default 1)
lo    = floor · lr0                          (floor = --lr-floor; launcher --exploiter-lr-floor 0.1)
frac  = step_in_cycle / cycle_steps
lr    = (lo + (peak − lo)(1 − frac)) · min(1, max(1,u_c)/W) · scale     (u_c = updates since the cycle began)
```

With lr0 = 2.5e-4, W = 20, floor 0.1 and a 1M-step cycle, the function gives:

| Point in cycle | (step, update) | lr / lr0 |
|---|---|---|
| start | (0, 1) | 0.05 |
| warming | (40k, 10) | 0.482 |
| post-warmup | (100k, 25) | 0.91 |
| mid | (500k, ~120) | 0.55 |
| end | (1M, ~240) | 0.10 |

The update counts in the table are approximate. They assume about 4,096 rows per update, which is the main/main-exploiter shape `4,512,4096`.

The restart matters because after a reset Adam's state is empty and the weights are new (main's latest). A fresh warmup protects that first update. Warmup exists in large-batch training for the same reason (Goyal et al. 2017).

**New-parameter group** (`py_rl/cleanrl/cleanrl/param_groups.py`; CHANGELOG 183):
- When `spatial_resnet_any` is warm-started from econ11, some parameters are absent from the checkpoint and stay fresh or zero-initialised: the global-pooling biases, the U-level, the opponent set encoder and the new heads. `new_parameter_names` (`spatial_any.py:587`) lists exactly the parameters that `--init-from` reported as `kept_fresh`.
- `build_optimizer` (`param_groups.py:19`) puts them in a second Adam group at mult × lr. `set_learning_rate` (`:34`) applies the multiplier for the first N updates and 1× afterwards. The update index is 0-based; an off-by-one was fixed in 2f38c4a6.
- Every schedule above goes through `set_learning_rate`, so the multiplier stacks on top of the warmup and cycle rates.
- The idea is discriminative or layer-wise learning rates (cf. Howard & Ruder 2018), applied to function-preserving growth (Net2Net, Chen et al. 2016; zero-init residual branches, Goyal et al. 2017 / Fixup / ReZero). Zero-init leaves the network's output unchanged at step 0, so a faster rate only affects parts that currently contribute nothing.
- **Flags:** `--new-param-lr-updates N` turns the group on; it is used only together with `--init-from` (`ppo_ragged.py:1040`). `ppo_ragged` itself defaults the multiplier to 1.0 (`:1039`). The `ppo_batched` front end makes `--new-param-lr-mult` default to 3 whenever either flag is given (`ppo_batched.py:295`), matching DESIGN.md.

**Smoke finding (build report r04, diagnostic).** First-update approx_kl was:

| Configuration | First-update approx_kl |
|---|---|
| composed | 0.035 |
| `spatial_resnet_any` at 1× | 0.23 |
| `spatial_resnet_any` at 3× | **1.1** |

The report's explanation: in the first step, Adam's normalised update moves every zero-initialised weight by about lr whatever its gradient scale, and the `u_up` block alone has about 73k such weights. Because the KL guard only checks after a full epoch, it cannot catch this.

**My recommendation: use `--new-param-lr-mult` ≤ 1, or omit the flag, until a real run shows the first-update KL is tame.** Even 1× gives about 11× the target-kl on update 1. If the group is used, combine it with `--lr-warmup-updates` (20 in the launcher), which already scales update 1 down to 0.05×.

Also, the new-parameter window counts global updates and does not restart with exploiter cycles (CHANGELOG 191).

### 9. The launcher: `tools/batched/launch_league.py`

The launcher builds each role from `launch_lever_run.build`. It then adds the role overlay (`role_command`, `:60`) and the new-model overlay (`new_model_overlay`, `:124`), and starts the three processes in the background. Each role logs to `<root>/logs/<role>.log`, and the pids go to `<root>/pids.json` (`:254–263`).

**Devices.** The main and main-exploiter roles run on MPS. The league exploiter runs on CPU with the smaller `--exploiter-shape 2,256,2048`. `MAX_MPS_LEARNERS = 2` because this Mac has a 4 GB AMD GPU (module docstring; `:42–44`, `:186`).

**Training seeds** start at `SEED_BASE = 1,000,001` (`:43`), one per role: main 1000001, main exploiter 1000002, league exploiter 1000003.

**Flags:**

| Flag | Default | Effect |
|---|---|---|
| `--name`, `--init`, `--steps` | required | league folder, warm start of every role, steps per role |
| `--roles` | all three | subset to launch |
| `--publish-every` / `--cycle-steps` | 250,000 / 1,000,000 | main's frozen-copy cadence / exploiter cycle length |
| `--novelty-beta` | 0.1 | β for both exploiters |
| `--lr-warmup-updates` | 20 | all roles (exploiters: per cycle) |
| `--exploiter-lr-floor` | 0.1 | exploiters' `--lr-floor` |
| `--snapshot-pool-max` | 24 | LRU cap on shared snapshot models per shard |
| `--econ`, `--focus`, `--main-teacher`, `--critic-actor-pbx` | econ 4 | main's reward presets / anchor-KL teacher. Pass `--critic-actor-pbx` when warm-starting from econ11; the first real run exited at startup without it (build report r12). |
| `--learner-tribes`, `--opponent-tribes` | unset (coach env: 10 / polybots default 7,13,10) | the pairing table's rows and columns |
| `--shape` / `--exploiter-shape` | `4,512,4096` / `2,256,2048` | shards, slots, rows |
| `--arch`, `--sizes`, `--full-game`, `--seats`, `--tribe-inputs`, `--runs-dir`, `--cpu` | off | new model (CHANGELOG 191). `--sizes` needs an any arch and forces a pool-only GLOB, no ancestor, `--snapshot-batch batch1`, and shards ≥ number of sizes. `--seats` needs `--sizes`. |
| `--dry-run` | | print each role's ARGV and league environment, then exit |
| `-- …` | | extra trainer flags for every role (e.g. `--new-param-lr-updates`) |

**Dry-run output (verified).** I ran a dry run with stub paths. The coach mix also needs `KEVINZ_CHAMPION_WEIGHTS` set. The results:
- main gets `POLYVISION_COMBAT_LEAGUE_MIX=0.35,0.50,0.15`, `EXPLOITER_GLOB=pool/mexp_*`, `SCRIPTED_PROB=0.5`, `SIMPLE_PROB=0.35`, and `--league-latest-every 3 --no-anneal-lr`;
- the main exploiter gets `TARGET=main/latest`, `TARGET_HISTORY_GLOB=pool/main_*`, `SIMPLE_PROB=0`, the four reward settings at 0, and `--lr-floor 0.1`;
- the league exploiter gets the same outcome-only rewards, `SIMPLE_PROB=0.35`, and `--no-cuda`;
- all three get `POLYVISION_LEAGUE_PAIRING=1`, `POLYVISION_LEAGUE_FINGERPRINT=1`, `POLYVISION_COMBAT_LEAGUE_SHARE=process`, `--target-kl 0.02`, `--learning-rate 2.5e-4`, `--ent-coef 0.01`, `--update-epochs 8` and `--async-update`.

**Code-level switch.** The role is selected by `POLYVISION_LEAGUE_ROLE=main|main_exploiter|league_exploiter` plus `POLYVISION_LEAGUE_ROOT`. With the role unset, `RoleConfig.from_env` returns None and nothing in this section runs (`league_roles.py:106`).

The contract tag `+league_roles_v1` is recorded in the sidecar (`training_league_role.suffix`, `ppo_ragged.py:1192`) but deliberately not enforced. Roles change rewards and info, never what a checkpoint sees, and enforcing the tag would refuse econ11 as a warm start.

### 10. Honest limits and what is deferred

- **No real league run yet.** The evidence so far:
  - an r01 CPU smoke with 4-turn games and about 1.6k steps per role. Every role published, the exploiters reset, and novelty was paid from cycle 1;
  - an r12 smoke of the main role on `spatial_resnet_any`: about 50 steps/s over 31 updates (about 8.1k steps), finite losses, and 3 pool copies published.

  All of this is diagnostic only. Nobody has yet seen an exploiter reach 0.7 against main.
- **Strategy-z conditioning is deferred.** AlphaStar's z conditions the policy on a target build order or statistic and pays a matching pseudo-reward. Our analogue would be an opening tech sequence plus roads, giants and cities by turn N (research scout §4). Nothing for it is implemented. Diversity currently comes only from the mechanisms in §7.
- **Pairing gaps:**
  - no grouping by starting tech;
  - the table is not shared across shards or roles, not persisted, and not handed to main along with exploiter snapshots;
  - board size is fixed per shard, not sampled.
- **PFSP tables are per shard process**, not global.
- **An exploiter reset does not reset the privileged critic.** It resets the actor weights and the Adam state. `optimizer.state.clear()` clears every group, including the critic's moments, but leaves the critic's weights in place (build report r01).
- **Novelty is small at default scale.** The bonus is at most 0.3 against a +60 win. In cycle 0 the archive is empty until main has written fingerprints.
- **New-parameter learning rate:** the 3× setting gave approx_kl 1.1 on the first update (r04), so keep the multiplier ≤ 1. Its window also does not restart per exploiter cycle.
- **Memory:** the pool glob is uncapped and grows with every publish. `--snapshot-pool-max 24` (an LRU in `snapshot_pool.py`, whose own default is 0 = unlimited, build report r01) bounds the shared models held per shard.
- **One process per exploiter role.** AlphaStar's final league had, per race, 1 main agent, 1 main exploiter and 2 league exploiters: 12 agents across 3 races. We run one of each exploiter, sequentially across cycles, on one Mac.

---

## Part 2: Any map size (size-free trunk, U shrink/grow, pooling, actions)

**Short version.** With `--network-arch spatial_resnet_any` and `POLYVISION_ANY_SIZE=1`, one set of weights plays any square board the engine supports: side 8, or 11 to 30. Every game is padded to the run's largest board, P. A mask plane marks the real tiles. The input and every convolution output are multiplied by that mask, so values on the padding never change the result. Global information reaches every tile through KataGo-style global-pooling biases. One extra shrink-and-grow level (U) widens the receptive field. Actions are scored from three integer columns the environment appends to each legal row (type, source tile, target tile), never from a global id, because the global id depends on board size. Every new parameter starts at zero. So the network warm-started from econ11 gives econ11's logits and value within 1e-5 on 11x11 (build report r04; tests in `tools/tests/test_spatial_any.py`). **No training run and no win-rate evaluation exist yet for sizes other than 11.** Everything in this part is an interface plus a set of invariance tests. None of it is a measured strength.

### 2.0 What was built, what was not

| Item from the ask | Status | Where |
|---|---|---|
| Size-free trunk: masked residual blocks, masked stem input | Built | `py_rl/cleanrl/cleanrl/spatial_any.py:152-213` |
| Global pooling bias in every block (KataGo) | Built | `spatial_any.py:140-149` |
| One shrink/grow level (U), zero-initialised | Built | `spatial_any.py:183-187, 192-197` |
| Masked mean, size-scaled mean and masked max pooling | Built | `spatial_any.py:105-128` |
| Mask plane | Built: one plane, the last one | `pol_env/Tribes/py/any_size.py:327-345` |
| Board size and seat count as scalars | Built (15 scalars) | `pol_env/Tribes/py/environment_contract.py:337-352`, `any_size.py:305-324` |
| Size-free action ids (integer legal columns) | Built | `any_size.py:210-236`, `spatial_any.py:498-545` |
| No 512 legal-action cap | Built: ragged store, per-batch width, chunked scorer, ceiling 16384 | `ppo_ragged.py:188-207`, `polybots_env.py:1221-1250` |
| Privileged critic and ppo_ragged size-free | Built | `privileged_critic.py:40-45, 276-285, 345-359`; `ppo_ragged.py:135-146, 586-595, 1054-1056` |
| Board-wide summary sent back to every tile | Built, as the GPB | `spatial_any.py:140-166` |
| Separate edge planes, coordinate planes | **Not built.** Edges come from the mask plane (a stem input) and the masked zero padding | — |
| Per-channel observation normalisation | **Not built.** `--norm-obs` is refused under any-size | `ppo_ragged.py:140-144` |
| Size curriculum | **Not built.** A fixed weighted size mix, one size per shard | `any_size.py:51-107` |
| Shaped reward scaled by map size | **Not built.** Only the per-turn decision cap and three observation scalars scale with area | `any_size.py:110-113, 305-324` |
| Removing the 9-city cap | **Not built.** `MAX_OWNED_CITIES = 9` is unchanged | `environment_contract.py:88`, `tools/arena_bot.py:635-650` |

### 2.1 The trunk: masked convolutions that ignore padding

**Intuition.** One batch can hold an 11x11 game and a 20x20 game at the same time, so both are stored as P x P (here P = 20). The 11x11 game sits in the top-left corner and every other tile is zero. The network has to compute exactly what it would compute with no padding at all. A 3x3 convolution with `padding=1` already treats everything past the board edge as zero. If the input and every convolution output are multiplied by the mask M (1 on the board, 0 on padding), the padding tiles stay exactly zero all the way through. An edge tile then sees zeros past the edge, exactly as it would on an unpadded board. Pooling divides by the true board area and takes maxima over board tiles only.

**ML backbone.** For a block with input f and mask M of shape [B,1,P,P]:

```
stem:     f0 = ReLU(Conv3x3_{183->64}(x ⊙ M)) ⊙ M                     spatial_any.py:206
block:    a  = ReLU(Conv1(f)) ⊙ M
          a  = ReLU(a + GPB(a)) ⊙ M          (GPB = 0 at init, and ReLU(a) = a because a >= 0)
          f' = ReLU(Conv2(a) + f) ⊙ M                                   spatial_any.py:161-166
```

This is the masking approach KataGo uses to train one network on boards from 9x9 to 19x19 (Wu 2019, "Accelerating Self-Play Learning in Go"). Before the review, the input planes were not masked. Junk stored on the padding could leak into edge tiles through the stem's 3x3 window. One example is what `--norm-obs` turns padded zeros into, namely -mean/std. The stage-2 review fixed this with `stem(x * mask)` (build report r05).

**Code and flags.**
- `AnySpatialTrunk` is at `spatial_any.py:169-213`.
- Under any-size, the mask is the last observation plane (`spatial_any.py:459-461`). Otherwise it comes from `board_mask(...)` (`:110-117`).
- The parameter names keep econ11's names (`spatial_backbone.stem / res{i} / head`), so `init_from` copies those weights directly.

### 2.2 Global pooling bias (GPB): a board-wide summary sent back to every tile

**Intuition.** A convolution sees only its neighbourhood. In Polytopia, some facts matter to every tile: an enemy giant 15 tiles away, or "the opponent has 6 cities". Inside every block, the GPB summarises the whole board into a few numbers and adds a learned per-channel bias to every tile. A tile's features can then depend on what exists anywhere on the board. This is the answer to Kevin's request for a "board-wide summary fed back to every tile". It sits in every block, not only once at the end.

**ML backbone (KataGo global pooling, Wu 2019).** Take the block's intermediate activation a ∈ R^{B×C×P×P} and its first c = 32 channels (`GPB_POOLED_CHANNELS`, `spatial_any.py:54`):

```
mean_c    = Σ_tiles (a_c ⊙ M) / Σ M                                    (masked mean)
smean_c   = mean_c · s,     s = (sqrt(area) − 11) / 10                (size-scaled mean; KataGo uses 14, the 19x19 reference; we use 11)
max_c     = max of a_c over tiles with M = 1                          (masked max)
g = [mean | smean | max] ∈ R^{B×96}
bias = W g + b,  W ∈ R^{C×96}, initialised to 0  ->  added to every tile, between conv1 and conv2
```

KataGo applies BN and ReLU to the pooled channels and biases only the remaining channels. Our version is simpler: the bias goes to all C channels.

**Worked example.** Take one channel that is 1 on the tile holding an enemy giant and 0 everywhere else. The size scale s is 0 at side 11, 0.3 at 14, 0.9 at 20 and 1.9 at 30 (I printed `size_scale` for areas 121, 196, 400 and 900).

| board | mean | scaled mean | max |
|---|---|---|---|
| 11x11 | 1/121 = 0.0083 | 0 | 1 |
| 20x20 | 1/400 = 0.0025 | 0.9 × 0.0025 = 0.00225 | 1 |

- The max says "a giant exists".
- The mean says how dense giants are.
- The scaled mean lets a linear layer tell "sparse because the board is big" apart from "sparse because there are few". It can then recover count-like quantities that a plain mean would dilute on big boards.

**Cost.** Each block's GPB is a Linear(96 → C) layer.
- Full-size blocks (C = 64): 96×64 + 64 = 6,208 parameters each, three blocks.
- U blocks (C = 128): 12,416 parameters each, two blocks.
- Total: 43,456 GPB parameters. I counted this on the built module and it matches the sum above.
- Compute is negligible next to the convolutions. DESIGN.md §1 estimates about 1% extra.

**Code.** `GlobalPoolBias` is at `spatial_any.py:140-149` and `masked_pool3` at `:120-128`. The masked max fills the padding with −inf and maps a non-finite result (no board tile at all) back to 0 (`:126-127`).

### 2.3 One U level: shrink and grow (zero-initialised)

**Intuition.** After the stem and three residual blocks (7 convolutions), a tile sees 7 tiles in each direction. From the centre that covers an 11x11 board, but not a 20x20 or 30x30 one. Halving the resolution, computing there and copying back up adds reach at about a quarter of the cost per convolution, because the half-size grid has a quarter of the tiles. DESIGN.md §1 estimates "about 8 more tiles of exact positional reach in each direction".

Here is my own rough estimate of the receptive radius, not checked by a test: 7 + 1 (stride-2 conv) + 4×2 (half-size convolutions) + about 1 (upsampling) + 1 (up conv) ≈ 18 tiles. That nearly covers a 20x20 board (corner to corner is 19 in Chebyshev distance) but not a 30x30 one. The GPB covers the rest, though without position information.

**ML backbone (one level of a U-Net, Ronneberger et al. 2015).**

```
M_d  = MaxPool2x2(M, ceil_mode=True)               (a half-size tile is on the board if any of its 4 children is)
d    = ReLU(Conv3x3_stride2_{64->128}(F)) ⊙ M_d
d    = MaskedResBlock_128(MaskedResBlock_128(d))   (each with its own GPB)
up   = NearestUpsample×2(d)[:, :, :P, :P] ⊙ M      (crop back to an odd P)
U(F) = Conv3x3_{128->64}(up) ⊙ M,  conv weights and bias initialised to 0
grid = F + U(F)                                    (= F at initialisation)
```

- **Nearest upsampling followed by a 3x3 conv**, instead of a transposed conv, avoids checkerboard artifacts (Odena, Dumoulin and Olah 2016, Distill).
- **Zero-initialising the final conv** makes U an exact identity at the start. This is the function-preserving growth idea of Net2Net (Chen et al. 2016). It is also the "residual branch starts at zero" trick of ReZero (Bachlechner et al. 2020) and Fixup (Zhang et al. 2019), and the zero-gamma init used by KataGo and by Goyal et al. 2017.
- The scout wrote the literature list in `docs/tribes-maps/scout/research.md` from memory, without a web search, and labelled it INFERRED.

**Shapes (B = batch; printed from the built module).**

| P | full grid F | half-size d | M_d |
|---|---|---|---|
| 11 | [B, 64, 11, 11] | [B, 128, 6, 6] | 6x6 |
| 14 | [B, 64, 14, 14] | [B, 128, 7, 7] | 7x7 |
| 20 | [B, 64, 20, 20] | [B, 128, 10, 10] | 10x10 |
| 30 | [B, 64, 30, 30] | [B, 128, 15, 15] | 15x15 |

- For a 14x14 game inside a P = 20 run, d is 10x10 and M_d is 1 only on its top-left 7x7.
- On an unpadded 11x11 board, the stride-2 window at half-size column 5 covers input columns 9, 10 and 11. Column 11 is conv zero padding when unpadded and masked zero when padded, so the two cases agree exactly.

**Cost.**
- **Parameters.** U holds 762,816 of the trunk's 1,133,184 parameters (stem with 183 input channels; counted on the built module). `u_up` alone has 73,728 zero-initialised weights.
- **Compute (my multiply-add count of the convolutions).** The full-size stem and blocks cost 39.5 M MACs at 11x11, and U adds 32.8 M. The trunk therefore costs 1.83x the U-less trunk at 11, and 1.73x at 20 and 30.
- **Throughput (diagnostic smokes, not benchmarks).** Build report r04 measured about 30 steps/s for `spatial_resnet_any` against about 63 for `spatial_resnet_composed`. Report r12 measured about 50 steps/s for the league main role on `spatial_resnet_any`, in a different setup.

**Code.** Layers at `spatial_any.py:183-187`, `_u` at `:192-197`, and `grid = F + U(F)` at `:209-211`. `u_net=True` is the default (`SpatialAnyAgent(..., u_net=True)`, `:291`). No CLI flag turns it off.

### 2.4 The final pool and the state embedding

```
emb = ReLU(Linear_{192->128}([masked mean | masked mean · s | masked max] of grid))      spatial_any.py:188-190, 212
```

- econ11's head read the plain mean of 64 channels, through a Linear with 64 input columns. Here that Linear has 192 inputs.
- The scaled-mean and max thirds start at zero (`spatial_any.py:190`). `init_from` copies econ11's weights into the mean third.
- The 128-dimensional embedding is concatenated with the 64-dimensional scalar embedding into `combined` [B, 192].
- `combined` feeds `state_fusion` (Linear 192 → 64, tanh) and the critic (`spatial_any.py:371-374`).

### 2.5 Board size and seat count as inputs (Kevin's question: "is board size an input too?")

**Yes, in three ways.**

1. **Explicit scalars.** `ANY_SIZE_SCALARS` holds 15 values, appended after every other scalar. They are defined at `environment_contract.py:345-351` and filled in at `any_size.py:305-324`:
   - W/30, H/30, area/900 and n_seats/4;
   - a one-hot of the map preset (6 values);
   - turn/30 and log1p(turn)/log(61), floored at 0 and not clipped above;
   - cities, score and kills divided by (6, 1000, 10) × area/121. These are size-normalised copies of scalars that saturate on big boards. The old scalars are kept.
2. **The mask plane.** It is a stem input (the last of the 183 planes) as well as the multiplier. When warm-starting from a checkpoint without it, `init_from`'s index map (`observation_index_map`, `init_from.py:117`; used at `:405-425`) leaves the mask plane's stem weights at zero. The network can then learn to use it as an edge signal.
3. **The size-scaled pooling terms** (s in §2.2 and §2.4).

The network also reads the true (W, H) back from the W/30 and H/30 scalars, to place tiles inside the padded grid (`board_hw_from`, `spatial_any.py:451-456`). This is why `--norm-obs` must stay off: a running normaliser would rescale both the mask plane and these scalars (`ppo_ragged.py:140-144`; review finding in build report r07).

**No coordinate planes, edge planes or new relative features were added.** The positional signals are the conv zero padding at the true board edge, the mask plane, and the per-action features that already existed:
- Columns 43:47 of each legal row hold the source and target coordinates divided by (side − 1) (`any_size.py:42`).
- The vec kernel takes its coordinate scale from `Spec(side).coord_scale` = side − 1 and its distance scale from `side`. Both give 10.0 and 11.0 at side 11 (`pol_env/Tribes/py/batched/spec.py:80`, `batched/kernels/legal_features.py:345-346`). The kernel refuses any side other than 11 (`:341-343`).

Per-channel observation normalisation (rather than per-index), which would be size-free, is an open idea, not code.

### 2.6 Observation shapes for an 11x11 and a 20x20 game

Settings: `polytopia_2_15` rules, unit status, polybots extra, plus tribe inputs where marked. I printed every number from `EC.observation_layout(P, P, ..., any_size=...)`. The full game and N players add more planes and scalars.

| | econ11 (no any-size) | any-size, P = 11 | any-size, P = 20 |
|---|---|---|---|
| planes | 182 × 11 × 11 | 183 × 11 × 11 (182 + mask) | 183 × 20 × 20 |
| scalars | 401 (451 with tribe inputs) | 466 = 451 + 15 (416 without tribe inputs) | 466 (416) |
| flat observation | 22,423 (econ11's sidecar, no tribe inputs); 22,473 with | 22,609 (22,559) | 73,666 (73,616) |
| per legal row | 161 features | 161 + 3 integer columns = 164 | 164 |

- The layout is x-major: cell = x·P + y.
- The network gets P from the observation width by solving 183·P² + scalar_dim = width (`pad_of`, `spatial_any.py:428-440`). It raises an error if no integer P fits.
- One network therefore serves any P without being rebuilt.

**One forward pass at B rows and K legal slots, 20x20:**

```
x [B, 73666] -> planes [B,183,20,20], scalars [B,466]
trunk: stem [B,64,20,20] -> res1..3 [B,64,20,20] -> U: [B,128,10,10] -> back to [B,64,20,20] = grid
pool [B,192] -> Linear -> emb [B,128];  scalar MLP (+ opponent set encoder) -> [B,64];  combined [B,192]
h = tanh(Linear(combined)) [B,64];  value [B,1]
scorer per slot: [h 64 | type_emb 64 | feat_enc(161 -> 32) 32 | grid[src] 64 | grid[tgt] 64] = 288 -> 64 -> 1
logits [B,K]  (in chunks of 512 slots)
```

- For an 11x11 game in an 11-only run, replace 20 with 11 and 10 with 6.
- For an 11x11 game inside a P = 20 run, the shapes are the 20x20 ones. The mask covers the top-left 11x11 and M_d the top-left 6x6.

### 2.7 Measured invariance (diagnostic checks, not results)

- **Stage tests (r04).** The same 11x11 position padded to 11, 14, 16 and 30 gives identical embedding, value and logits. Every zero-initialised parameter is randomised first, so the new paths really are exercised. Equality is exact in float64; float32 differs by about 1e-6 relative because of summation order. Test: `tools/tests/test_spatial_any.py:87` (`test_masked_pool_invariance_across_padding`).
- **Junk on padding (r05).** A second test fills the padding with random values and asserts exactly equal embeddings, and also that removing the mask does change the output (`test_spatial_any.py:111`).
- **econ11 warm start (r04).** Logits and value match within 1e-5 on real positions (dev seeds 5001-5006), both unpadded and padded to 16x16. Review r07 rechecked this at P = 30.
- **The draft author's own check (session note, not a test).** The trunk was built in float64 with every parameter randomised and 7.0 written to every padded tile. For the 11x11 position padded to P = 14, 16 and 30:
  - embedding difference at most 9.7e-13;
  - on-board grid difference at most 2.5e-12;
  - padded grid exactly 0.
- **Tests rerun during fact-checking.** `pytest tools/tests/test_spatial_any.py -k "invariance or chunked or 3000 or ceiling"` gave 5 passed.
- **Real environments.** `tools/tests/test_any_size.py` checks real environments at 11, 14, 16, 20 and 30, including that the integer columns agree with the global-id decode. It also runs a random-policy rollout through `ShardedRaggedScheduler` on an 11 + 14 mix (r06).

### 2.8 Actions without a size-baked table (Kevin's question: "will the action catalog have size-free ids?")

**Intuition.** The global action id cannot be size-free.
- Pair actions (MOVE, ATTACK, CAPTURE, ...) each take a block of n_tiles² ids, so the catalog grows with the fourth power of the side.
- I built the catalogs to check: 93,454 ids at 11x11 and 978,442 at 20x20 without extra families. With econ11's 7 extra families it is 108,821 at 11x11 (matching econ11's sidecar) and 1,140,842 at 20x20.
- Any network that embeds or decodes global ids is therefore tied to one size.

So the network never reads the id. Instead, the environment appends three integers to each legal row:

```
type_id = index of the action-type row (same names in the same order at every size: 94 base types, 101 with econ11's extras)
src     = x·H + y of the source tile on the TRUE board, or −1 for tile-less types
tgt     = the target tile the same way, or −1
```

- `legal_int_columns` (`any_size.py:210-236`) computes these from the same feature columns 43:47 that econ11's scorer read. At 11x11 they therefore equal `spatial_any.derive_legal_columns`, and the warm start stays exact.
- The global id survives only as an environment-side index (`SizeSpec.decode/encode`, `any_size.py:144-198`), used to send the chosen action back to the engine.

**Worked example.** Our warrior on (3,7) attacks an enemy on (4,8).

| game | type_id | src | tgt | padded index of src in a P = 20 grid |
|---|---|---|---|---|
| 20x20 | ATTACK row | 3·20+7 = 67 | 4·20+8 = 88 | 67 |
| 14x14 | the same ATTACK row | 3·14+7 = 49 | 4·14+8 = 64 | (49 // 14)·20 + 49 % 14 = 67 |

1. The remap is `_padded_tiles` (`spatial_any.py:512-518`), with H taken from the size scalars.
2. The scorer gathers `grid[:, 67]` for the source and `grid[:, 88]` for the target.
3. It embeds `type_id`, encodes the 161 float features, and scores the concatenation.

The same weights score "attack from here to there" at any size. Conceptually this is a pointer-style scorer, as in pointer networks (Vinyals et al. 2015) and AlphaStar's pointer-style unit selection. A `type_id` out of range raises an error (`spatial_any.py:527-529`).

**Code.**
- `legal_columns` is at `spatial_any.py:498-504`, `_gather` at `:506-510` and `_distribution` at `:520-545`.
- The integer columns are switched on by `POLYVISION_ANY_SIZE=1` (`legal_int_columns_default`, `:74-77`).
- They add the feature-version suffix `+legal_int_columns_v1` (`any_size.py:517`).

**Limit.** For three older families (BUILD_ROAD, BURN_FOREST, DISBAND), src and tgt come from the wrapper's feature coordinates, which differ from the tile in their global id. Review r09 counted 929, 10 and 778 such rows in its probe. This is kept on purpose: changing it would break the function-preserving warm start (recorded in the CHANGELOG, per r09).

### 2.9 Replacing the 512 legal-action cap (Kevin's question: "what will you do instead?")

Big boards with many units can exceed 512 legal actions. Five pieces replace the cap.

1. **A ragged (CSR) rollout store.** Legal actions are stored as one flat array plus per-row offsets. A row with 3,000 actions costs 3,000 entries, not a 16,384-wide padded row. `csr_legal_host` (`ppo_ragged.py:475-499`) builds each minibatch's start and count arrays.
2. **A padded width per minibatch.** `--trim-legal-padding` is forced on for this architecture (`ppo_ragged.py:205`). Each minibatch is padded to its own longest row, rounded up to `--trim-legal-padding-multiple` (default 32, `ppo.py:161`).
3. **The environment stays 512 wide and widens only the rare big position.**
   - Arrays are built at `ENV_LEGAL_BASE_WIDTH = 512` (`spatial_any.py:61`), the vec kernels' width.
   - A position with more legal actions is widened up to the ceiling (`legal_slot_tensors`, `polybots_env.py:1230-1252`).
   - The batched wiring packs such a slot at its own width (`padded_slot_arrays`, `batched/wiring.py:223-229`).
   - Building 16,384-wide arrays everywhere would break the vec kernels and cost about 10 MB per step (r04).
4. **A safety ceiling that fails loudly.**
   - `--max-legal-actions` becomes a ceiling, defaulting to `ANY_LEGAL_CEILING_DEFAULT = 16384` (`spatial_any.py:60`).
   - The trainer exports it as `POLYVISION_LEGAL_CEILING` (`ppo_ragged.py:188-207`).
   - Above the ceiling, the environment raises with the count and the first ids (`polybots_env.py:1240-1242`), and the store raises with the batch row and store row (`ppo_ragged.py:495-498`).
   - A bug cannot hide as silent truncation.
5. **Chunked scoring.**
   - Slots are scored in chunks of `SCORER_CHUNK = 512` (`spatial_any.py:53, 534-544`).
   - Each slot's logit depends only on h, its own row and the grid, so chunked logits equal unchunked logits exactly (`test_chunked_scoring_equals_unchunked`, `test_spatial_any.py:183`).
   - A forward and backward pass with K = 3,000 legal actions runs (`test_spatial_any.py:198`).

**Honest limit on chunking.** Chunking bounds the peak size of the scorer's temporaries at inference. Under autograd, each chunk's activations are still kept for the backward pass, so training memory still grows with K. A factorised "pick the unit, then its target" scorer, suggested in research.md, is not built.

### 2.10 Environment, engine sizes, shards and the contract

**Sizes and the size mix.**
- `ENGINE_SIZES = (8, 11..30)` (`any_size.py:40`). `parse_sizes` refuses anything else (`:51-68`).
- The mix is set with `POLYVISION_POLYBOTS_SIZES="11,14:2,16"` (size[:weight]). P is the largest size in the mix (`:71-81`).

**One size per engine Batch.** engine_fast holds one board size per Batch, so each shard plays a single size.
- `assign_shard_sizes` (`:88-107`) gives every size at least one shard and splits the rest by largest remainder. For example, `11,14:2,16` over 8 shards gives `[11, 11, 14, 14, 14, 14, 16, 16]` (printed).
- The scheduler wires this in at `batched/scheduler.py:536-544, 833-836`.
- `ppo_ragged` refuses a single in-process shard with more than one size (`ppo_ragged.py:589-592`).
- The league launcher's `--sizes` sets all of this (`tools/batched/launch_league.py:135-146, 236`).

**No JVM level per size.** `sized_catalog` and `sized_wrapper` rebuild `GlobalActionCatalog(W, H)` with the same vocabulary from the one JVM-started wrapper (`any_size.py:127-141, 257-288`).

**Decisions per turn** scale with area: max(200, round(200·area/121)). That gives 200 at 11, 661 at 20 and 1,488 at 30 (`:110-113`; printed).

**Contract.**
- The environment version gains `+any_size_v1` (`environment_contract.py:338`, `any_size.py:357-364`).
- When both the checkpoint and the environment carry that suffix, the geometry keys and `max_legal_actions` are exempt from the compatibility check (`environment_contract.py:354-355, 1489-1494`).
- The sidecar records `supported_sizes` and `any_size_padded_size` (`ppo_ragged.py:1055-1056`).
- `POLYVISION_ANY_SIZE=1` is combat-only: `resolve_any_size` raises otherwise (`environment_contract.py:358-369`).
- It is wired into `ppo_batched.py --scheduler ragged` only. `ppo.py` refuses it (`ppo.py:1825-1827`).

**Privileged critic.** Under this architecture the critic uses the same `AnySpatialTrunk` (version suffix `+any_trunk_v1`) and reads the mask plane from the raw observation (`privileged_critic.py:40-45, 276-285, 307-309, 345-359`). `_grow_any_trunk` (`:152`) grows a saved ResNet critic into this trunk.

### 2.11 Limits and deferred work

- **The vec kernels are 11x11 only.** Every other size takes the slower legacy per-slot path, logged as `[ANY] kernel pipeline: ... take the legacy path` (`batched/slot_machine.py:776-779`; refusal at `batched/kernels/legal_features.py:341-343`). A 14/16/20 mix should therefore train slower per step than 11, but no benchmark of the non-11 path exists.
- **U nearly doubles trunk compute** (§2.3): about 30 vs 63 steps/s in r04's smoke (diagnostic).
- **First-update instability (r04).**
  - r04's smoke measured approx_kl on the first update at 0.035 for composed, 0.23 for `spatial_resnet_any` at 1x learning rate, and 1.1 at the 3x new-parameter rate.
  - Adam moves every zero-initialised weight by about the learning rate per step, and `u_up` alone has about 73k of them.
  - The new-parameter group (`param_groups.py`) gets `--new-param-lr-mult` (default 3, `ppo_batched.py:295`) only while `--new-param-lr-updates N > 0`, which defaults to 0 (off).
  - r04 recommends a warmup or a multiplier below 1.
- **Episode caps do not scale with board size (r07).** The total decision cap (1000) and the engine action limit (3000) stay fixed, so 30x30 games may be cut short. Only the per-turn cap scales.
- **Not built (see the table in §2.0):**
  - a size curriculum (only a fixed weighted mix per shard; changing it means relaunching);
  - shaped-reward scaling by map size;
  - edge and coordinate planes;
  - per-channel observation normalisation;
  - removing the 9-city cap. On big boards where we own more than 9 cities, translate's `_cap_owned_cities` keeps the capital and the highest-level cities and hides the rest (`tools/arena_bot.py:635-650`). The batched kernels fall back for such rows (`batched/kernels/base_obs.py:268`).
- **Other gaps (CHANGELOG 184, known gaps):**
  - `checkpoint_interface` does not carry `POLYVISION_ANY_SIZE`, so the flag must be set by hand when evaluating an any-size checkpoint;
  - league snapshots of non-any checkpoints, and `snapshot_exact`, are not supported under any-size;
  - an econ11 anchor is refused by the interface keys.
- **No evidence of strength yet.** No training run on any size other than 11 has been done, and no win rate exists for any size other than 11. Generalisation to a size outside the training mix is untested. The architecture allows it, because P is read from the observation width, but nothing yet shows it plays well.

---

## Part 3: Full game actions, water, special tribe rules, server commands and hidden limits

Part 3 covers the switch `POLYVISION_FULL_GAME=1`. It adds the environment-version suffix `+full_game_v1` (`FULL_GAME_VERSION_SUFFIX`, `pol_env/Tribes/py/environment_contract.py:392`) and is CHANGELOG 185. It was built in commit `0186dc6c`, with review fixes in `32a00292`. It answers one question: **what could the econ-line bot not see or not do in a real Polytopia game, and how do we close that gap without breaking the econ11 checkpoint we warm-start from?** The part ends with two related topics: the live bot's server-command parser (on a separate branch) and the "hidden limits" that bounded the old setup.

All paths below are relative to `/Users/kevinlai/repos/polyAI/.worktrees/tribes12`, except the binfmt branch, which lives in `/Users/kevinlai/repos/polyAI/.worktrees/cmdfix`. Game ids are written as raw integers on purpose. The code never reads Midjiwan's rule data, and neither does this report.

---

### 3.1 Intuition: the bot played a smaller game than the engine

The engine (polybots-engine / `engine_fast`) already supports the whole game: 16 tribes, naval units, special-tribe units and abilities, diplomacy, and 29 move kinds (scout `docs/tribes-maps/scout/engine.md` §4). Our bot sees that game through an adapter, `tools/arena_bot.translate`. The adapter turns each engine view into the observation dict of the old Java "Tribes" engine. It also turns each engine move into a Tribes-style action dict, which is then mapped to a global action id. Anything the adapter had no table entry for was either **drawn as something else** or **silently dropped**:

- A naval unit, a scout or any special-tribe unit was drawn as a **warrior**. Ice and wetland became field, and mangrove became forest (scout `encoder.md` §1).
- Spores, starfish and aquacrop resources (raw 7, 8, 9) vanished.
- 11 engine move kinds were never offered to the policy. They include Upgrade (boats), Disembark, every special-tribe ability, peace offers and answers, and embassies.

The scout audit (`docs/tribes-maps/scout/engine.md`, "Adapter coverage", probe on 4 games that include tribes 3/5/16/17) counted the dropped moves:

| engine kind | dropped / legal (scout probe) |
|---|---|
| Upgrade | 1954 / 1954 |
| Decompose | 1320 / 1320 |
| PeaceTreaty | 804 / 804 |
| ClearTileEffect | 502 / 502 |
| EstablishEmbassy | 334 / 334 |
| PeaceRequestResponse | 212 / 212 |
| Swarm / BreakIce / Explode / Disembark / FreezeArea | 125/125, 96/96, 77/77, 13/13, 2/2 |
| Build | 14417 / 26715 (54%) |
| Train | 2895 / 4372 (66%) |
| Research | 167 / 1225 |
| Resign | 1200 / 1200 (on purpose) |

So on special tribes, most of the real game was simply unavailable to the policy. Two bugs made this worse, even for the standard tribes:

1. **Fishing was never offered on any polybots map.** The wrapper's "Drylands-only Fishing research mask" works out the map type from the old Tribes level path. The polybots pool path matches no profile, so every polybots map counted as Drylands. Fishing research was therefore masked on lakes, archipelago and water world too (scout `encoder.md` §3). No water opening was possible.
2. **Clear forest and grow forest were dead.** The catalog had CLEAR_FOREST and GROW_FOREST blocks, but `translate_moves` had no branch for them. Engine Build options 10 and 14 fell through to `skip` (scout `engine.md` lists only road 3, burn forest 11, harvests 7/9/15 and buildings as handled Build options).

The design principle of the fix is **carry raw ids, don't invent names**. We do not know (and must not look up) what unit 20 or tech 31 is called. So each new thing is keyed by the engine's own integer id: `GAME_TRAIN/U20`, `GAME_RESEARCH/T31`, `GAME_BUILD/B48`. The network learns what each id means from experience, the same way it learns any embedding.

---

### 3.2 Preconditions: what the full game forces on

`resolve_full_game` (`pol_env/Tribes/py/environment_contract.py:480-498`) and `enable_full_game` (`pol_env/Tribes/py/full_game.py:28-47`) refuse to start unless all of the following hold:

| requirement | why | where checked |
|---|---|---|
| combat (`POLYVISION_COMBAT_MODE=1` or `POLYVISION_PHASE=2`) | Phase 1 must stay unchanged (repo rule 7) | `environment_contract.py:489-492` |
| `POLYVISION_ENGINE=polybots` | the Tribes Java engine is not touched | `:493-494` |
| `POLYVISION_ANY_SIZE=1` | new actions reach the network only through the integer legal columns (type_id, src, tgt) that the any-size env appends (Part 2) | `:495-497` |
| `POLYVISION_RULES=polytopia_2_15` | the 2.15 per-seat Diplomacy families (OFFER/ACCEPT/BREAK_PEACE, BUILD_EMBASSY) | `full_game.py:32-33` |
| the 7 econ extra families (BUILD_ROAD, DISBAND, BURN_FOREST, DESTROY, MAKE_VETERAN, HEAL_OTHERS, CONVERT) | every engine kind except Resign/EndMatch must have a family | `full_game.py:34-37`; list at `environment_contract.py:432` |
| `POLYVISION_POLYBOTS_MONUMENTS=1` | the full game always draws and offers monuments (`tools/arena_bot.py:400-401`). The review (`32a00292`) made this a hard requirement instead of turning it on behind the version string's back | `full_game.py:41-43` |
| DIPLOMACY research | also always offered. The version gets `+diplomacy_tech_v1` automatically | `pol_env/Tribes/py/polybots_env.py:218-221` |

The checkpoint interface records `POLYVISION_FULL_GAME=1` only for full-game versions (`polybots_env.py:279-280`). CHANGELOG 185 calls the flag "growable": an econ11 checkpoint can warm-start into it through `--init-from`.

---

### 3.3 What was added to the observation

The new inputs come to **118 planes plus 47 scalars**. I checked both numbers by importing `environment_contract`: `FULL_GAME_PLANE_DIM=118` and `FULL_GAME_SCALAR_DIM=47`. The planes are defined at `environment_contract.py:454-470` and computed by `full_game.observation_block` (`full_game.py:91-165`). Every plane is drawn on **explored tiles only**, so the block leaks nothing through the fog.

| block | planes | encoding |
|---|---|---|
| unit kinds without a unit channel | 47 raw ids (1, 13, 15, 17-36, 39-62) plus 1 "other" | +1 own unit, −1 another seat's unit |
| terrain ice / wetland / mangrove | 3 (raw 6, 7, 8) | 0/1 |
| climate (whose land a tile is) | 16 (game tribe ids 2-17) | one-hot |
| resources 7, 8, 9 (spores, starfish, aquacrop per the adapter comment) | 3 | 0/1 |
| unmapped standing improvements | 16 raw ids plus 1 "other" | 0/1 |
| tile-effect bits | 8 | bit b of the `effects` field |
| unit-effect bits | 8 | bit b of `unit_effects` (unit tiles only) |
| embarked flag plus passenger kind | 1 + 11 mapped passenger ids + 1 "other" | ±1 |
| city overflow | 2 (territory and home tiles of own cities beyond 9) | 0/1 |

The 47 scalars (`environment_contract.py:471-477`; filled at `full_game.py:150-164`) are:

- overflow cities / 10;
- own cities / 20;
- 39 "researched" bits, one per tech id in `GAME_RESEARCH_IDS`;
- for each seat offset k = 1..3, a `met` bit and an `at_peace` bit.

**Placement.** `insert_block` (`full_game.py:191-208`) puts the planes after the wrapper's own planes and the scalars at the end of the wrapper's scalars. The layout docstring (`environment_contract.py:1150-1151`) describes this as "after the tribe inputs (before the any-size scalars)", with the planes before the any-size mask plane. Old indices therefore keep their meaning, which matters for warm start (§3.5). `remove_block` (`full_game.py:211`) is the exact inverse, and `test_insert_remove_round_trip` (`tools/tests/test_full_game.py:213`) checks the round trip.

**Example (illustrative).** Take a 3-player game on a 14×14 lakes map, with us at seat 2.

- An enemy unit with raw kind 20 (one of the special-tribe ids) sits on explored tile (5,7). It now sets `fg_unit_20[5,7] = −1`. Before, it was drawn as a warrior.
- The land it stands on sets `fg_climate_<its tribe id>[5,7] = 1`, and an ice tile lights `fg_terrain_6`.
- Suppose our rider (mapped kind 3) is embarked in boat kind 43. Kind 43 is not a mapped unit, so the tile gets `fg_unit_43 = +1`. It also gets `fg_embarked = +1` and `fg_passenger_3 = +1`.
- Before padding, the full-game block is 118 × 14 × 14 = **23,128 floats** plus 47 scalars. The any-size encoder pads to the run's P × P.

**City overflow.** The old adapter had 9 city slots (`MAX_OWNED_CITIES = 9`, `environment_contract.py:88`). `_cap_owned_cities` (`tools/arena_bot.py:635-660`) keeps the capital and then the highest-level cities. The adapter used to **also drop every legal action of the hidden cities**. That filter is at `arena_bot.py:621-625` and now runs only when `not full_game`. Under the full game, the hidden cities are still left out of the slot vectors. Their territory and home units go on the two overflow planes (`arena_bot.py:586-600`), and **their actions stay legal**. The test is `CityOverflowTest.test_more_than_nine_cities` (`tools/tests/test_full_game.py:463-503`). With 12 placed cities, every placed city's SPAWN action stays legal, and the encoder's legal set contains the hidden cities' TRAIN ids. The review also checked that BUILD, LEVEL_UP, RESOURCE_GATHERING and SPAWN of overflow cities all canonicalise (CHANGELOG 185, "Checked, no change needed").

**Special tribes.** `TRIBE_TO_OURS` (`arena_bot.py:185`) still holds only the 12 base tribes. In the polybots adapter, `tribe_type` (`arena_bot.py:532-536`) still falls back to Bardur for tribes 3/5/16/17 in the legacy tribe-type field, and records a `tribe_N` note. The true game tribe id (2-17) reaches the network another way: through the tribe inputs (`game_tribe`, `arena_bot.py:538-540`; CHANGELOG 182) and through the new climate planes.

---

### 3.4 What was added to the action space

#### 3.4.1 New catalog families

`FULL_GAME_FAMILIES` (`environment_contract.py:412-426`) is appended **after every existing block** in `GlobalActionCatalog` (`pol_env/Tribes/py/register_env.py:162-172`). Every old global id and action-type row keeps its index. `id_full_game` (`register_env.py:206-229`) computes:

```
tile family:  id = offset[F] + variant_index * n_tiles + tile        (tile = x*H + y)
none family:  id = offset[F] + variant_index
tribe family: id = offset[F] + seat_offset                           (0 <= seat_offset < DIPLOMACY_MAX_TRIBES = 4)
```

Block sizes, from `full_game_block_size` (`environment_contract.py:444-449`; the 11×11 total of 13,595 was checked by running it):

| family | kind | variants (raw ids) | ids at 11×11 (n=121) | at 14×14 | at 30×30 |
|---|---|---|---|---|---|
| GAME_TRAIN | tile | 54 unit ids (1-63) without a TRAIN/<name> | 6,534 | 10,584 | 48,600 |
| GAME_BUILD | tile | 35 build ids without a family (4, 16, 30-49, 51-63) | 4,235 | 6,860 | 31,500 |
| GAME_RESEARCH | none | 39 tech ids (11, 25-37, 39-63) | 39 | 39 | 39 |
| UPGRADE | tile | 39-46 (engine offers 41, 42, 44) | 968 | 1,568 | 7,200 |
| CLEAR_TILE_EFFECT | tile | options 0-7 (engine offers 1, 4) | 968 | 1,568 | 7,200 |
| DISEMBARK, FREEZE_AREA, BREAK_ICE, EXPLODE, BOOST, DECOMPOSE, SWARM | tile | none | 121 each | 196 each | 900 each |
| DECLINE_PEACE | tribe | none | 4 | 4 | 4 |
| **total added** | | | **13,595** | **21,995** | **100,843** |

For scale, econ11's whole 11×11 catalog had 108,821 ids (scout `encoder.md` §2). These blocks are sparse by design: the network never reads the global id (§3.5).

**Worked id example (14×14, illustrative).** A city at (3,5) trains raw unit 20.

- 20 is not in `FULL_GAME_TRAINABLE_UNIT_IDS = (2,3,4,5,8,9,10,11,38)`, so `full_game_move` returns a `GAME_TRAIN` dict with `game_id=20` and target (3,5) (`arena_bot.py:864-865`).
- Its variant index in `GAME_TRAIN_IDS = (1,6,7,12,13,...,19,20,...)` is 11 (checked by running it).
- The tile is 3·14 + 5 = 47.
- So `id = offset[GAME_TRAIN] + 11·196 + 47 = offset + 2203`.
- The type-table row name is `GAME_TRAIN/U20`. The name comes from `full_game_variant_label` (`environment_contract.py:436-441`), and the table is built at `py_rl/cleanrl/cleanrl/action_types.py:102-115`.

#### 3.4.2 The translator: `full_game_move`

`full_game_move` (`tools/arena_bot.py:814-885`) is called from the `elif` chain in `translate_moves` (`arena_bot.py:733-737`), after the ordinary branches for the existing kinds. It returns one of three things:

- an action dict;
- `None`, meaning the move belongs to an existing family and an ordinary branch handles it;
- `_NO_FAMILY` (`:811`). This covers a raw id outside what the families carry, a missing tile, or a seat offset outside 1..3. The move is then counted as unmapped through `skip(kind)`, never silently mis-mapped.

| real-game concept | engine move | becomes | code (`tools/arena_bot.py`) |
|---|---|---|---|
| clear forest / grow forest | Build option 10 / 14 | existing CLEAR_FOREST / GROW_FOREST (with the ruling city) | `:871-882` |
| naval upgrades (boat → 41/42/44) | Upgrade, option = target unit id | `UPGRADE/U<id>` on the unit's tile | `:858-859` |
| leaving a boat | Disembark | `DISEMBARK` (tile family; the engine gives only the source tile) | `:860-861` via `FULL_GAME_KIND_FAMILIES` |
| special abilities | FreezeArea, BreakIce, Explode, Boost, Decompose, Swarm | one tile family each | `:860-861` |
| clearing flood / algae | ClearTileEffect, option 1 / 4 | `CLEAR_TILE_EFFECT/E<opt>` | `:862-863` |
| special-tribe units, scout, naval trains | Train, option not trainable | `GAME_TRAIN/U<id>` | `:864-865` |
| techs 25, 26, 44 and special-tribe techs | Research, option not in `TECH_TO_OURS` | `GAME_RESEARCH/T<id>` | `:866-870` |
| bridge (48), lighthouse (47) and other unmapped builds | Build, option not mapped | `GAME_BUILD/B<id>` | `:883-884` |
| offer peace | PeaceTreaty | `OFFER_PEACE/T<k>` | `:852-853` |
| accept / decline peace | PeaceRequestResponse, option 1 / else | `ACCEPT_PEACE/T<k>` / new `DECLINE_PEACE/T<k>` | `:854-855` |
| embassy | EstablishEmbassy | `BUILD_EMBASSY/T<k>` with its star cost | `:856-857` |
| break peace | BreakPeace | `BREAK_PEACE/T<k>`, aimed at the move's real `opponent` seat. The old adapter hard-coded "toward tribe 1" (scout `engine.md`) | `:850-851` |
| resign / end match | Resign, EndMatch | **excluded** (`NEVER`, `:193`) | |

Notes on this table:

- Build 10/14 needed an **engine-side check, not rule data**. `EngineCheckTest.test_build_10_and_14_clear_and_grow_forest` (`tools/tests/test_full_game.py:248-274`) plays those builds and reads the terrain before and after. It asserts that Build 10 always gives (forest 5 → field 3) and Build 14 always gives (3 → 5).
- The names "lighthouse 47 / bridge 48" come from a comment at `arena_bot.py:58`. The resource names spores/starfish/aquacrop come from the comment at `arena_bot.py:158-159`. The code carries only the integers.
- The canonicaliser branch that maps these dicts to ids is `register_env.py:4377-4383`.

**Seat offset (diplomacy).** The per-seat actions target `k = (seat − me) mod n_seats` (`full_game.seat_offset`, `full_game.py:184-188`), so k = 1 is always "the next seat in turn order". Example: with 3 seats, we are seat 2 and the engine offers PeaceTreaty toward seat 1. Then k = (1 − 2) mod 3 = 2, and the action is `OFFER_PEACE/T2`. `seat_action` accepts only 1 ≤ k < `DIPLOMACY_MAX_TRIBES` = 4. Unlike raw seat numbers, this index means the same thing in every game.

**Infiltrate.** The 2.15 catalog still has an INFILTRATE block from the Tribes engine (`DIPLOMACY_ACTION_TYPES`, `environment_contract.py:183`). The engine's 29 `KINDS` contain no Infiltrate move (scout `engine.md` §4), so that block stays dead on polybots. The full game does not invent one.

**Fishing mask fix.** The mask is skipped under the flag in both encoders: the slow path at `register_env.py:3718-3721` and the fast path at `pol_env/Tribes/py/polybots_fast_encoder.py:243-244`. `FishingTest.test_fishing_offered_on_lakes` (`test_full_game.py:505-541`) runs a lakes map (map 2, tribes 4 vs 7, Bardur vs Imperius). It checks that Fishing research is legal there under the full game, and that econ11's own encoder with the flag off still masks it. One interaction to watch: econ11's sidecar has an `avoid_fishing` reward weight of 5.0 (scout `encoder.md` §3), learned while Fishing was impossible.

#### 3.4.3 Coverage evidence

`TranslatorCoverageTest.test_coverage_and_canonicaliser_round_trip` (`test_full_game.py:347-421`) runs dev seeds 1-60. Each game has special tribes on a water map (lakes, archipelago or water world), sizes 11/14/16 and 2-4 seats, and plays up to 500 random steps that favour rare moves. It asserts four things:

- the dropped kinds are a subset of {Resign, EndMatch};
- every translated action canonicalises, with no two moves colliding on one id;
- for each tile family, the tile decoded from the global id equals the action's target tile. A separate test, `test_full_game_rows_carry_their_tile` (`:685`), checks that the integer columns carry the tile;
- the kinds Upgrade, PeaceTreaty, PeaceRequestResponse, EstablishEmbassy, BreakPeace, ClearTileEffect, BreakIce, Decompose, Swarm and Explode, and the families GAME_TRAIN, GAME_BUILD, GAME_RESEARCH, UPGRADE, OFFER/ACCEPT/DECLINE_PEACE, BUILD_EMBASSY, BREAK_PEACE, CLEAR_TILE_EFFECT, DECOMPOSE and CLEAR_FOREST, were all seen at least once.

The review compared the fast encoder with the slow one on 2,400 special-tribe water-map positions (dev seeds 61-100, sizes 11/14/16, 2-4 seats) and found them identical. Per build report r09, every new family occurred there **except DISEMBARK and FREEZE_AREA**. The CHANGELOG 185 review note says "every new family present", which conflicts with r09. I trust the more specific r09. The scout found **Boost never legal** in random play (`engine.md` §4). So DISEMBARK, FREEZE_AREA and BOOST have translator code but no asserted coverage on real positions.

---

### 3.5 The ML backbone: how a new raw-id action gets a logit

The full game changes no layer. It adds rows and columns to layers that already exist in `spatial_resnet_any` (Part 1), which is why it needs `POLYVISION_ANY_SIZE=1`.

**State side.** The 118 planes become new input channels of the masked ResNet stem, and the 47 scalars become new columns of the scalar MLP input. These are **AlphaGo/AlphaZero-style binary feature planes** (Silver et al. 2016, 2017): categorical ids become one-hot planes, and bitfields become one plane per bit. For units, a ±1 ownership sign lets both sides share one plane per kind.

**Action side (composed pointer-style scorer).** Each legal slot j carries (type_id_j, src_j, tgt_j) in three integer columns, plus its float features f_j (161 per the module docstring). Let h ∈ R^H be the trunk output and G ∈ R^{C×P×P} the grid, flattened to tiles. The scorer is defined at `py_rl/cleanrl/cleanrl/spatial_any.py:389-395` and applied at `:535-546`:

```
x_j = [ h ; E_type[type_id_j] ; φ(f_j) ; G[src_j] ; G[tgt_j] ]          ∈ R^{H + H + 32 + 2C}
logit_j = w2ᵀ tanh(W1 x_j + b1) + b2                                     (W1: A×(2H+32+2C), w2 init std 0.01)
π(j | s) = softmax_j( logit_j, set to −1e8 where slot j is invalid )
```

Here φ is `Linear(feature_dim,32)–tanh–Linear(32,32)–tanh`. A tile of −1 (no tile) gathers a zero vector (`_gather`, `spatial_any.py:507-510`). Slots are scored in chunks of `SCORER_CHUNK = 512` (`spatial_any.py:53`), so peak memory stays bounded whatever the legal count. A freshly built `E_type` is initialised N(0, 0.02) (`:390-391`). Under warm start, the new rows are zeroed instead (see below).

The scorer combines three standard ideas:

- **Action embeddings** for very large discrete spaces (Dulac-Arnold et al. 2015, "Deep RL in Large Discrete Action Spaces").
- **Pointer-style selection over a variable set of candidates** (Vinyals et al. 2015, Pointer Networks; AlphaStar's selection heads, Vinyals et al. 2019).
- **Invalid-action masking** (Huang & Ontañón 2020, "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms").

The policy only ever chooses among engine-legal moves. The network reads (type, src, tgt) and never the global id, so the 13,595 to 100,843 new catalog ids cost nothing at inference. `GAME_TRAIN/U20` is just one more row of E_type.

**Warm start: Net2Net-style growth.** `init_from` copies econ11's weights and sets everything new to exactly zero:

- new stem channels and scalar columns;
- **every action-type row new to the source**. In `py_rl/cleanrl/cleanrl/init_from.py:502-510`, `tval.zero_()` runs under `target_any`, then the rows whose names match are copied.

This is the function-preserving growth idea of Net2Net (Chen, Goodfellow & Shlens 2016), and of zero-initialised residual branches (Fixup, Zhang et al. 2019; ReZero, Bachlechner et al. 2020). The grown network computes the old function until gradients move the new weights.

It is worth being exact about what is preserved. A zero input weight makes the new planes invisible, and a zero type row starts each new type with E_type = 0. But **a new action is still a new softmax candidate**. Its logit is `MLP([h; 0; φ(f); G[src]; G[tgt]])`, which is generally not −∞. So the guarantee is:

> value and logits equal econ11's (within 1e-5) **on positions where no new action is legal**.

The tests check exactly that. `Econ11FullGameWarmStartTest.test_value_and_logits_equal_econ11` (`test_full_game.py:659`) filters to rows where `_same_legal` holds. The special-tribe test `Econ11SpecialTribesMixedBatchTest.test_mixed_batch_value_and_logits_equal_econ11` (`:771`) scores those rows in one batch together with 14×14 rows that do have new actions. In that mixed batch, the review's probe measured differences of 4.2e-7 in value and 1.9e-6 in logits (from build report r09). Where new actions are legal, they take some probability mass from the start, and the `actions.*` legal-set summary inputs (`n_legal_log`, `only_end_turn`, per-family counts) differ, as expected (CHANGELOG 185). A small zero-initialised type bias that starts new families at a low logit would be one way to tighten this. It is not implemented.

The losses are unchanged: standard clipped PPO (Schulman et al. 2017) with value and entropy terms, in the ragged trainer. The full game adds no auxiliary loss.

---

### 3.6 Monument and temple naming risk (raw id → name tables)

Two existing tables map raw ids to *our* building names. A wrong pairing would put a building on the wrong plane, or make a Build action mean a different building from the one the policy learned. Nothing would crash. The meaning would just swap silently.

- **Temples 18/19.** `IMPROVEMENT_TO_BUILDING` (`tools/arena_bot.py:84-86`) maps 17 TEMPLE, **18 FOREST_TEMPLE, 19 WATER_TEMPLE** and 20 MOUNTAIN_TEMPLE. These ids are pinned in `PINNED_IMPROVEMENTS` (`tools/tests/test_arena_bot.py:451-453`). They are checked against a third-party copy of the rule data (`SIM_RULES`, `:462`, test at `:492-500`), whose path is under Devin's home directory. I checked only that the file exists, and it does not on this machine, so that test is skipped here. An 18↔19 swap would show up only in in-game behaviour.
- **Monuments 23-26.** `MONUMENT_TO_BUILDING` (`arena_bot.py:96-97`, rationale in the comment at `:87-95`) pins 27 GATE_OF_POWER, 28 PARK_OF_FORTUNE and 29 EYE_OF_GOD **from engine behaviour**: which progression task first unlocks each one, in champion games on dev seeds 1-100. `test_arena_bot.py:845-846` checks these three. The order of 23-26 (ALTAR_OF_PEACE, TOWER_OF_WISDOM, GRAND_BAZAR, EMPERORS_TOMB) is **inferred** from another engine's unlock conditions. The comment says 23 was seen 3 times in 200 seat-games and 24-26 never, within 20 turns.

The full game always turns monuments on, so this risk now applies to every full-game run. The comment notes that a fresh fine-tune would learn any fixed one-to-one order. The risk is mainly to warm-start semantics and to human-readable logs.

---

### 3.7 Server commands: the live bot's parser (separate branch)

This section is about the **live bot**, not the training environment. The work is on branch `fix/kevin-binfmt-pending`, commit `0a883ca4`, based on `exp/kevin-allfeat-f3`, in worktree `.worktrees/cmdfix`. Its CHANGELOG entry on that branch is `LiveBot-Binfmt_Pending_Queue-189`. Per build report r00, it is **not merged** into tribes12 and not pushed.

**Audit (scout `docs/tribes-maps/scout/commands.md`).** The scout read only our bot's own saved states: 82 games, 12,780 `.bin` files, plus 18 files in `unreadable/`.

- **Kinds 32, 33 and 37 never occur**, and neither does any unnamed kind. Their layouts in the parser had been ported from polytopia-sim and never checked. One guess, at low confidence: 32 has the diplomacy shape (wc + u8), and 33/37 have the unit/tile shape.
- **Stay (21)** occurs 8 times, all in one game, all issued by the computer seat. In 6 of the 8 it is the first command of that seat's turn, on a city tile where the same seat later trains. It is an AI-only "hold". Neither our bot nor any human sent it.
- **The real parse gap was not a command kind.** 661 of 12,780 states (5.2%, in 75 of 82 games) failed with "N pending actions after the command stack". These are server snapshots taken mid-command. They carry a queue of **pending engine actions**, which use a different id enum from commands.

**Fix (`tools/human_games/binfmt.py` in cmdfix):**

- The pending queue is parsed with a fixed size table, `PENDING_ACTION_SIZES = {25:8, 26:20, 27:16, 28:16, 40:8, 44:4, 45:2, 48:4, 54:8, 62:2, 85:0}` (`binfmt.py:56`).
- **Action 30 is variable-length**: `wc, u32, wc, u32 n, n×wc`, which is **24 + 8n bytes**. It looks like a unit walk with its path. Paths are capped by `_MAX_PENDING_PATH = 4096` (`:57-60`).
- Parsed entries become `PendingAction` records (`:387`, read by `_read_pending` at `:397`).
- An unknown pending id raises "payload size unknown, not guessed" (`:411`).
- Kinds 32/33/37 are listed in `UNOBSERVED_COMMAND_KINDS` (`:50`) and **refused** with `UnobservedCommandError` (`:71`, raised at `:347-348`) instead of being parsed with a guessed layout. `STAY = 21` is documented (`:47`).

Results from build report r00:

- all 12,780 states parse exactly, including 661 of 661 pending-queue states (before: 0 of 661);
- 18 of 18 unreadable files parse exactly (before: 13);
- `tools/tests/test_binfmt_pending.py` adds 22 tests on synthetic fixtures, and no real state bytes are committed.

The live bot's `timed_out_command` gives up whenever `read_blob` raises. With the fix it should work on these states, but only once the branch is merged and the bot restarted. Neither has been done.

Not done (per r00):

- the Resign field rename (`n` → resigned_player, `unit` → kicker);
- kicker = 0 in the bot's kick command (the server writes 0, while our bot writes its own seat).

---

### 3.8 Hidden limits, and what each became

| limit | where it was | what it did | what it is now |
|---|---|---|---|
| **9 owned cities** | `MAX_OWNED_CITIES = 9` (`environment_contract.py:88`); `_cap_owned_cities` (`arena_bot.py:635`) | cities 10+ were hidden **and their actions dropped** | Full game: still left out of the slot vectors, but drawn on 2 overflow planes plus 2 scalars, and **their actions stay legal** (`arena_bot.py:586-625`). Without the flag: unchanged. |
| **512 legal actions** | `MAX_LEGAL = 512` (`pol_env/Tribes/py/batched/spec.py:28`); `legal_slot_tensors` raised above `max_legal_actions` | a position with more than 512 legal moves raised an error. CHANGELOG 181 fixed this for evaluation only, after crashes at 514 (econ11 ladder) and 516 (econ12 2M S0); training still raised | Under `spatial_resnet_any`, `--max-legal-actions` becomes a safety ceiling: **16384** by default, set by `ppo_ragged.any_legal_ceiling` (`py_rl/cleanrl/cleanrl/ppo_ragged.py:188-206`; `ANY_LEGAL_CEILING_DEFAULT`, `spatial_any.py:60`). The env arrays stay at most 512 wide, a wider position is widened up to the ceiling, and a position above the ceiling raises an error that names the first ids (`polybots_env.py:1230-1248`, raise at `:1240-1242`). The scorer works in chunks of 512. |
| **200 decisions per turn** | `MAX_DECISIONS_PER_TURN = 200` (`arena_bot.py:196`), used unscaled in training | on big boards a legitimate long turn would be cut short | Under any-size: `max(200, round(200·W·H/121))` (`pol_env/Tribes/py/any_size.py:110-113`, applied at `polybots_env.py:1647-1649`). That gives 14×14 → 324, 16×16 → 423, 20×20 → 661, 30×30 → 1488. The arena bot's `turn_cap` (`arena_bot.py:1273-1274`) truncates with `int(...)` where training rounds, giving 14×14 → 323 and 30×30 → 1487, so the two can differ by 1. |
| **"nothing expressible"** | `polybots_env.py:1975-1981` | if the encoder offers the policy no valid action, the env ends the learner's turn itself (`auto_end_turn` counter; the per-turn cap does the same at `:1969-1972`) | The guard is unchanged. Under the full game far fewer engine moves are untranslatable, so the policy now *chooses* among upgrades, abilities, diplomacy and so on, instead of those moves silently not existing. The only drops left are Resign/EndMatch and `_NO_FAMILY` moves (raw ids outside what the families carry, or a missing tile or seat), which are counted in `unmapped`. |
| **20-turn horizon** | `POLYVISION_MAX_TURNS` default 20 (`register_env.py:497`), baked into the version `combat_v5_scaled_scalars_horizon_{N}` (`:501`); `PolybotsConfig.max_turns` (`polybots_env.py:1616`, checked at `:2178-2179`) | games are truncated after 20 learner turns; the old economy turn scalars saturate at turn 20 (scout `encoder.md`) | **Still 20 by default and still in the version string**, so any other horizon breaks checkpoint compatibility. Any-size added unclipped turn scalars, `turn/30` and `log1p(turn)/log(61)` (`any_size.py:319-320`), so the network *can represent* longer games. Raising the horizon is now a config and version decision, not a representation problem. |
| **episode caps: 1000 learner decisions, 3000 engine actions** | `POLYVISION_POLYBOTS_MAX_DECISIONS=1000`, `POLYVISION_POLYBOTS_ACTION_LIMIT=3000` (`polybots_env.py:48-49`, `1617-1618`, `1644-1645`) | the game is truncated when either cap is hit | **Unchanged, and not scaled by board size or seat count.** This is an open issue. At 30×30 the per-turn cap is 1488, so one long learner turn can exceed the whole 1000-decision episode budget. The action limit counts engine decisions across seats, so a 4-player game uses it up much faster than a 1v1. These caps should scale with area × seats before large-map full-game training. |

---

### 3.9 Honest limits and deferred work

- **Nothing has been trained or evaluated with `POLYVISION_FULL_GAME=1`.** No win rate exists for it, canonical or diagnostic.
- **It runs slowly.** The vectorised batched kernels fall back to the legacy path under the flag (`pol_env/Tribes/py/batched/wiring.py:249`). The fast encoder handles it only together with `POLYVISION_FAST_ENCODER_EXTRA=1` (`polybots_fast_encoder.py:80-82`); otherwise the slow path runs.
- **Weak float features for new families.** New families use coordinate 0 in the float features, so their true tile reaches the network only through the integer columns and the grid gathers. Three older families (BUILD_ROAD, BURN_FOREST, DISBAND) have integer src/tgt that differ from the tile their id decodes to. This predates the full game, and it was left alone because econ11's scorer learned on those columns (CHANGELOG 185, "Noted, not changed").
- **Untested families.** DISEMBARK, FREEZE_AREA and BOOST have translator code but no asserted coverage on real positions. DISEMBARK is a tile family (source tile only), not a (src, tgt) pair.
- **Unused capacity.** UPGRADE reserves 8 variants (39-46) where the engine offered 3, and CLEAR_TILE_EFFECT reserves 8 options where it offered 2. Raw ids ≥ 64 (`FULL_GAME_MAX_ID = 64`) are dropped as unmapped.
- **Warm-start caveat.** Function preservation holds only where no new action is legal (§3.5). Elsewhere the new moves take probability mass immediately, at a logit set by the old scorer with a zero type embedding.
- **Name risks.** The temple 18/19 and monument 23-26 pairings cannot be verified on this machine (§3.6).
- **The live-bot parser fix is on its own branch** (`0a883ca4`) and unmerged. Kinds 32/33/37 are refused, not identified. The bot needs a merge and a restart before it benefits.
- **Episode and horizon caps** (1000 decisions / 3000 actions / 20 turns) are unchanged and not scaled by size (§3.8). They are the biggest remaining blocker for meaningful large-map, multi-seat full-game training.

---

## Part 4: Any number of players

### 4.1 Intuition

A real Polytopia game often has more than two tribes. Until this stage our bot only knew 1v1. The env code set the opponent to `3 - learner_seat`, there was one block of enemy inputs, and the reward was win, loss or timeout. Part 4 lets one training game have **2, 3 or 4 seats**. The seat-mix parser refuses any other count, with the message "the engine plays 2 to 4" (`pol_env/Tribes/py/n_players.py:56-57`). Making this work took five pieces:

1. **Seats.** Each game draws a seat count from a weighted mix. Every seat other than the learner's gets its own opponent policy, either a league snapshot or the scripted bot.
2. **Seeing each opponent separately.** The old inputs lumped all enemies together. Now each opponent also gets its own *slot*: two board planes (its units, its territory) and a 40-number summary vector. Slots are ordered by turn order after us: "the seat that moves right after me", "the one after that", and so on.
3. **A set encoder.** The network reads 1, 2 or 3 opponent slots with one shared small MLP, then pools over them (DeepSets). The same weights therefore work for any number of opponents.
4. **Placement reward and per-seat value.** With more than two players, "win or lose" is too coarse. The learner is paid by its final **place**: +1 for first, −1 for last, linear in between. An optional value head (`+nseat_value`) predicts a distribution over which seat wins.
5. **League with seats.** League results and the tribe-pairing table are scored by place against every opponent seat. The league launcher gains a `--seats` option.

The guiding rule is **invariance**. With the flag off, nothing changes. With the flag on, a 2-seat game is the same game as before: same rewards, same legal sets, and the same observation once the new block is removed. CHANGELOG 186 and build report r10 both record a test for this (mix `2,3,4` drawing 2, flag on vs off).

### 4.2 Switches and requirements

| What | Where | Notes |
|---|---|---|
| `POLYVISION_N_PLAYERS=1` | `pol_env/Tribes/py/environment_contract.py:524`, checked by `resolve_n_players` at `:536-555` | Requires combat mode (`POLYVISION_COMBAT_MODE=1` or `POLYVISION_PHASE=2`), `POLYVISION_ENGINE=polybots` and `POLYVISION_ANY_SIZE=1`. The env turns it on only together with any-size (`polybots_env.py:1774`). The seat count reaches the network through the any-size `n_seats/4` scalar (`pol_env/Tribes/py/any_size.py:314`). |
| Contract suffix `+n_players_v1` | `environment_contract.py:525` | `checkpoint_interface` records the flag (`polybots_env.py:281-282`). A checkpoint without it refuses the flag (`polybots_env.py:315-321`) unless a warm start lists it as growable. `ppo.py --init-from` does list it (`py_rl/cleanrl/cleanrl/ppo.py:597-602`). |
| Seat mix `POLYVISION_POLYBOTS_SEATS="2,3:2,4"` | `n_players.py:46-68` | Format is `n[:weight]`. The example parses to `[(2,1.0),(3,2.0),(4,1.0)]`, i.e. weights 1:2:1. The default is `"2"`. |
| Tribes per opponent `POLYVISION_POLYBOTS_SEAT_TRIBES="4,7;10,13;2"` | `n_players.py:71-89`, `:104-111`; first list handled in `polybots_env.py:1655-1662` | One list per opponent in turn order. The first list becomes opponent 1's list, replacing `POLYVISION_POLYBOTS_OPPONENT_TRIBES`. Setting both to different values is an error. Review r11 fixed a bug where this first list was silently ignored. For opponents 2 and 3, a missing list falls back to `POLYVISION_POLYBOTS_OPPONENT_TRIBES`. |
| Per-seat value head: arch suffix `+nseat_value` | `py_rl/cleanrl/cleanrl/spatial_any.py:47, 375-378`; factory `agent_factory.py:52` | Works with `spatial_resnet_any` only. `ppo_ragged` prints a warning when the mix goes above 2 seats and the arch lacks the suffix (`ppo_ragged.py:147-154`). |
| League launcher `--seats 2:3,3,4` | `tools/batched/launch_league.py:155-162, 238` | Sets `POLYVISION_N_PLAYERS=1` and `POLYVISION_POLYBOTS_SEATS`. Refused without `--sizes`. |

### 4.3 Seats, turn order and elimination

**Seat setup** happens in `PolybotsCombatEnv._setup_seats` (`pol_env/Tribes/py/polybots_env.py:2080-2119`):

- **Where the randomness comes from.** The seat count, the learner's seat and the extra tribes all come from `n_players.seat_rng(map_seed)` (`n_players.py:92-94`). This is `np.random.default_rng([map_seed & 0xFFFFFFFF, crc32(b"n_players_v1")])`.
  - It never draws from the env's own random stream. That is why a 2-seat game drawn from any mix matches the flag-off game.
- **The learner's seat.** It is uniform over 1..n only when the env would swap seats anyway: a league is running, or `swap_prob > 0`. Otherwise the learner takes seat 1 (`:2098-2103`).
- **The opponent.** `self.opponent_seat` becomes the **next seat in turn order** (`:2118`). In games of 3 or more seats this replaces `3 - me`. Games of 2 or fewer seats keep `3 - learner_seat` (`:2093-2095`).
- **kevinz917's bots.** They only play 1v1, so a game that picks one is forced back to 2 seats (`:2091-2092`).

**Seat policies** are set by `_setup_seat_policies` (`polybots_env.py:2121-2149`):

- The next seat keeps the opponent the env already chose.
- Each further seat (k = 2, 3) draws its own league snapshot, reseeded with `map_seed*31 + 7 + 1009*k`.
- If the league pick is the champion, or there is no league, that seat plays the scripted opponent (policy `None` falls through to `SCRIPTED[...]`).
- `_play_opponent` asks `_seat_policy(seat)` for every non-learner decision (`:2191-2211`).

**Turn order helpers** live in `n_players.py:114-120`:

- `seat_order(me, n)` lists the other seats in turn order after `me`. Running it confirms `seat_order(2, 3) = [3, 1]`.
- `offset_of(me, seat, n) = (seat − me) mod n` gives a seat's offset from the viewer: 0 = us, 1..3 = the next seats.

**Elimination.** The engine has no "eliminated" flag, but it skips a dead seat's turns.

- **How it is detected.** After `mover` ends its turn, `EngineGame.note_turn_passed` (`polybots_env.py:420-430`) calls `skipped_seats(prev_mover, new_mover, ...)` (`n_players.py:125-141`). Any live seat that the turn jumped over is appended to `eliminated`. Its `turns_ended` count at that moment is stored in `eliminated_turns`. Running `skipped_seats(1, 3, [1,2,3], [])` returns `[2]`.
- **When the learner is eliminated,** its episode ends immediately, even though the other seats could play on. `terminated = status == ENDED or self._learner_out()` (`:1984`), and `_outcome` returns "loss" (`_learner_out` at `:2156-2158`, `_outcome` at `:2181-2189`).

### 4.4 Per-opponent inputs (slots)

**Where the block goes.** The observation block is built by `n_players.observation_block` (`n_players.py:182-239`). `tools/arena_bot.translate` stores it in `obs["nPlayers"]` (`tools/arena_bot.py:602-615`). `insert_block` (`n_players.py:244-262`) then splices it into the flat vector:

- The planes go after the source layout's planes. The contract comment (`environment_contract.py:518`) places them before the any-size mask plane.
- The 120 slot scalars go after all the source layout's scalars.

**Planes.** `N_PLAYERS_PLANES` holds 6 planes: 3 slots × {units, territory} (`environment_contract.py:530-531`).

- Slot k−1 belongs to the seat with offset k.
- A cell is 1 on an *explored* tile that holds that seat's unit, or that belongs to its territory.
- The old aggregate enemy inputs are kept, so econ11's weights still mean what they meant.

**Slot vectors o_k.** There are `OPPONENT_SLOTS × OPPONENT_SLOT_DIM = 3 × 40 = 120` scalars (`environment_contract.py:325-328, 532`). One slot is laid out as follows:

| Index | Field | Notes |
|---|---|---|
| 0–15 | tribe one-hot | zero until met |
| 16 | met | |
| 17 | score / 1000 | zero until met |
| 18 | its cities we have seen / 10 | explored city tiles it owns; `OPP_CITIES_SCALE` |
| 19 | at peace | engine relation field == peace |
| 20–22 | seat-offset one-hot (offset 1, 2, 3) | doubles as the "slot present" flag |
| 23 | alive | 0 once eliminated |
| 24–39 | climate evidence | climates seen on that seat's territory |

**Translator.** With the flag on, every unit and city gets a `seatOffset` key (`tools/arena_bot.py:609-613`).

- **Departure from the design.** The existing `tribeID`/`tribeId` fields stay 0/1, because econ11's encoder and the reward read 1 as "enemy". This departs from the design's plan to change `side()` (build report r10).
- **Effect.** Every other seat is therefore still "the enemy" to the old inputs, and the new slots carry the per-seat detail.
- **BreakPeace** targets the move's seat offset (`arena_bot.py:739-744`).

**Concrete shapes.** Take a 3-seat game on a 14×14 board inside a padded side P (any-size pads to the shard's P):

- The N-player planes add 6 × P × P values. For P = 16 that is 6 × 256 = 1,536 floats.
- The slots add 120 floats. Slot index 2 (offset 3) is all zeros, because only 2 opponents exist.
- The seat-count scalar reads n_seats/4 = 0.75. The network recovers `round(0.75 × 4) = 3` (`spatial_any.py:469-473`).

### 4.5 ML backbone, part 1: the opponent set encoder (DeepSets)

**Code:** `OpponentSetEncoder` at `py_rl/cleanrl/cleanrl/spatial_any.py:243-261`, built at `:355`, wired into `scalar_embedding` at `:410-426`.

For opponent slots o_k ∈ ℝ⁴⁰ (k = 1..3) with presence mask m_k (true when the seat-offset one-hot is set; `opponent_present`, `:237-240`):

```
phi(o)  = ReLU(W2 · ReLU(W1 · o + b1) + b2)           W1: 40->32, W2: 32->32   (shared over k)
mean    = sum_k m_k phi(o_k) / max(1, sum_k m_k)       [B, 32]
max     = max_{k: m_k} phi(o_k)   (0 if no slot)       [B, 32]
e_opp   = P · [mean ; max]                             P: 64->64, ZERO-INITIALISED
pre     = W_s1 · scalars + b_s1 + e_opp                (added before the first ReLU of the 64-wide scalar branch)
```

How the pieces map to the literature:

- **The sum-decomposition `ρ(Σ φ(x))`** is DeepSets (Zaheer et al., 2017). Concatenating mean and max follows PointNet-style max pooling (Qi et al., 2017). Mean captures "how strong the opponents are on average". Max captures "the most dangerous one".
- **Permutation invariance with seat identity.** The output does not depend on slot order. Each o_k still carries its own seat-offset one-hot, so φ can tell "the seat that moves right after me" from "the seat two turns away". Build report r10 lists a test that checks permutation invariance with 1, 2 and 3 opponents. A quick check here, with a random (non-zero) projection and slots 0 and 1 swapped, gave a difference of exactly 0.0.
- **Zero-initialised projection P** (`_zero`, `:131-135`). This is the function-preserving trick of ReZero, Fixup and Net2Net. A network warm-started from econ11 computes exactly econ11's function at step 0, and the new path grows only as gradients arrive. A freshly built encoder gives `max|e_opp| = 0.0`.
- **Fallback on 1v1 layouts.** When the layout has no slot range, slot 0 is synthesised from the tribe-input block (`opponent_slots_from_tribe_block`, `:218-234`). The same network then runs on old 1v1 observations.
- **Per-slot tribe guess.** The opponent-tribe guess head (Part 1) now runs once per slot (`:416-426`): `g_k = head([spatial_emb (128) ; scalar_emb (64) ; tribe block ; φ(o_k) (32)])`. Only slot 0's softmax, detached, feeds back into the trunk.

**Shape walk-through** (checked by running it). Take a batch of 2: row 0 is a 1v1, row 1 is a 3-seat game.

- o has shape `[2, 3, 40]`, and present = `[[T, F, F], [T, T, F]]`.
- φ has shape `[2, 3, 32]`, `[mean; max]` has shape `[2, 64]`, and e_opp has shape `[2, 64]`.
- For row 0, mean and max both equal φ(o_1). For row 1, they average and max over two slots.

### 4.6 ML backbone, part 2: placement reward

**Placement** comes from `n_players.placements` (`n_players.py:144-163`):

- The k-th seat eliminated (0-based) gets place n − k.
- The winner, if any, gets place 1.
- All remaining seats **share the mean of the places left**. At a timeout, every survivor is therefore tied. Score is not used to break ties, because the other seats' scores come from stale views (build report r10).
- Places always sum to n(n+1)/2.

**Reward per place** is `placement_reward` (`n_players.py:166-171`):

  r(place) = 1 − 2·(place − 1)/(n − 1), which is +1 for first, −1 for last, linear in between.

With n = 2 this gives exactly win (+1), loss (−1) and draw (0).

**Payout.**

- `_game_over_placement` (`polybots_env.py:2163-2176`) sets `reward.pending_placement`.
- `CombatReward.step` (`polybots_env.py:1025-1031`) then pays

  R_outcome = v·w_win if v ≥ 0, else −v·w_loss, plus w_timeout if truncated.

- The default weights are w_win = 30, w_loss = −10, w_timeout = 0 (`pol_env/Tribes/py/register_env.py:5710-5720`). A run's reward config can override them.
- Shaping terms are added on top as before.

**Worked 3-player example.** Seats 1, 2 and 3 move in that order. The league is on, so the learner's seat is drawn uniformly; say it draws seat 2.

- `seat_order(2,3) = [3, 1]`, so slot 0 (offset 1) is seat 3 and slot 1 (offset 2) is seat 1.
- Seat 3 plays the env's chosen opponent. Seat 1 draws its own league snapshot.

Every number below was computed by calling `placements` and `placement_reward`:

| Scenario | `eliminated` list | Winner | Places {seat: place} | Learner v | Learner outcome reward (default weights) |
|---|---|---|---|---|---|
| A. Seat 1 is wiped out (the turn skips it), then the learner wins the game | [1] | 2 | {1: 3, 2: 1, 3: 2} | +1 | 30·1 = **+30** |
| B. Seat 1 dies, then the turn limit hits with seats 2 and 3 alive | [1] | none | {1: 3, 2: 1.5, 3: 1.5} | 1 − 2·0.5/2 = **+0.5** | 0.5·30 + 0 = **+15** |
| C. No one dies before the turn limit | [] | none | all 2.0 | 0 | **0** (same as the 2-seat timeout) |
| D. The learner is eliminated first | [2] | none (game goes on, learner's episode ends) | {2: 3, 1: 1.5, 3: 1.5} | −1 | −(−1)·(−10) = **−10**, outcome "loss" |

In scenario A, seat 3 is still alive when the game ends, so it takes the mean of the places left (2). It is not listed as eliminated.

In a 4-seat game where one seat dies and the other three time out, the dead seat takes place 4. The survivors share (1+2+3)/3 = 2: `placements([1,2,3,4],[4],0)` returns 2.0 each. Each survivor gets v = 1 − 2/3 = +1/3.

This is a **linear rank reward**. Because r is linear in place and places always sum to n(n+1)/2, the rewards summed over all seats are always 0, ties included. It turns "finished 2nd of 4" into a signal that a plain "lose" would hide. Related multi-player value work includes max^n search (Luckhardt & Irani, 1986) and vector-valued Multiplayer AlphaZero (Petosa & Balch, 2019).

### 4.7 ML backbone, part 3: per-seat value head (`+nseat_value`)

**Code:** `spatial_any.py:375-378` (head), `:475-481` (masking), `:483-491` (value).

```
combined = [spatial_emb (128) ; scalar_emb (64)]                 [B, 192]
z        = W2 · tanh(W1 · combined + b1) + b2   W1: 192->64, W2: 64->4 (init std 0.01)   [B, 4]
z_j      = -inf for j >= clamp(n_seats, 2, 4)   (seat 0 = us, then offsets 1..3)
p        = softmax(z)
V(s)     = 2·p_0 − 1                      if n_seats > 2
V(s)     = econ11 critic(combined)        if n_seats <= 2, or no n_seats scalar (unchanged)
```

The econ11 critic is Linear-Tanh-Linear-Tanh-Linear. Its last layer has no squashing (`:372-374`).

**Mini-calculation.** In a 3-seat game, take logits [1.2, 0.3, −0.5, −∞]. The exponentials are 3.32, 1.35 and 0.61, which sum to 5.28. So p_0 = 0.629 and V = 2·0.629 − 1 = +0.26.

Why it is built this way:

- **Gating on `n_seats > 2`** means 2-seat positions use econ11's critic bit for bit.
- **`init_from` keeps the critic** when the version gains `+n_players_v1` (`py_rl/cleanrl/cleanrl/init_from.py:252-255`).
- **`+nseat_value` may be added to an arch on warm start but never dropped** (`init_from.py:393-399`).
- **Tested equivalence.** CHANGELOG 186 and build reports r10/r11 record a test: econ11 warm-started into `spatial_resnet_any+nseat_value+tribe_guess` matches econ11's value and logits within 1e-5 on 2-seat 11×11 positions padded to 16×16.

### 4.8 League with seats

- **Per-seat league results** (`polybots_env.py:2313-2318`).
  - At the end of a multi-seat game, the learner records one result against **each** opponent seat's snapshot by comparing places: 1 if ahead, 0 if behind, 0.5 if tied.
  - With a league mix or role on, that score is recorded as is. This is AlphaStar's payoff convention (draw = 0.5) applied pairwise. Without a mix, only "ahead" counts as a win.
  - PFSP (Vinyals et al., 2019) then weights opponents by these per-snapshot results, the same way as in 1v1.
  - In scenario B, the learner (place 1.5) records 1.0 against seat 1's snapshot (place 3) and 0.5 against seat 3's (place 1.5).
- **Pairing table** (recording at `polybots_env.py:2335-2348`; sampler `combat_selfplay.py:315-330`, called from `_pairing_pick` at `polybots_env.py:2009-2035`).
  - With the flag on, the sampler draws the seat count from the mix's counts, then each extra opponent's tribe from its own list.
  - The game is recorded against every opponent tribe with score (n − place)/(n − 1): 1.0 for first, 0.0 for last. Scenario B gives (3 − 1.5)/2 = 0.75.
- **League roles** (main, main exploiter, league exploiter; Part 5) run unchanged on top, and `launch_league.py --seats` passes the mix to every role. Build report r12 notes that `--seats` was in the dry run but **not** in the real 3-minute league run. Multi-seat play with pairing is covered by an engine test only.

### 4.9 Data flow

```
engine (2-4 seats) --views--> arena_bot.translate --+-- units/cities: tribeId 0/1 (old) + seatOffset 0..3 (new)
                                                    +-- obs["nPlayers"]: planes [6,W,H], slots 3x40 (flat 120)
                                  insert_block ---> flat obs: [..planes.. | 6 N-player planes | ..scalars.. | 120 slot scalars]
                                  (any-size then pads planes to P, adds mask plane and any-size scalars incl. n_seats/4)
SpatialAnyAgent: trunk(planes) -> spatial_emb(128)
                 scalars -> Linear(.,64) + DeepSets(o_1..o_3) -> ReLU.. -> scalar_emb(64)
                 combined(192) -> policy scorer | critic (2 seats) | seat head softmax -> 2p_0-1 (3-4 seats)
game end: placements(seats, eliminated, winner) -> r = 1-2(place-1)/(n-1) -> CombatReward pays v*w_win / -v*w_loss
league: per-seat-snapshot result by place; pairing score (n-place)/(n-1)
```

### 4.10 Limits and what is deferred

1. **The reward and the privileged critic see only one opponent.** CHANGELOG 186 and r10 state that the engine's `batch.other_views()` returns only the next seat's view. It is read by `other_turn` (`polybots_env.py:483-493`). The shaping state and the privileged critic's input therefore describe a single opponent.
   - When neither the mover's view nor the other view belongs to the learner (the learner is out, or a further seat stopped at the turn limit), the previous state is reused (`polybots_env.py:2233-2238`).
   - Shaping terms such as damage trade and kills are therefore not computed from the further seats' own views.
2. **The old tribe-input block still names a single opponent.** It is the next seat, and its `met` flag means "any seat met". The per-seat slots carry the correct per-seat data (CHANGELOG 186).
3. **The evaluator is 1v1 only.** `tools/evaluate_polybots.py` accepts `--seats` of 1 or 2 only (`:264`). No canonical or diagnostic multi-seat win rates exist yet, and the build reports record **no training run with more than 2 seats**.
4. **The seat head has no placement cross-entropy.** It learns only through the PPO value loss on V = 2p_0 − 1 (build report r10). Two further points come from my own reading of the code:
   - (a) **Scale mismatch.** V is bounded in [−1, 1], while the returns it regresses to are in reward units (w_win = 30, plus shaping). The 2-seat critic's last layer is unbounded. `--norm-returns` exists but is off by default (`ppo.py:180`), so as built the head cannot fit full-scale returns.
   - (b) **Privileged critic.** The existing combat recipes use `--privileged-critic` (e.g. `cluster/kevinz_exploiter.sh:54`, `tools/batched/bench_trainer.py:45`). With it, the policy's own value is replaced by the privileged critic's in GAE (`py_rl/cleanrl/cleanrl/ppo_update.py:456-460`) and in the value loss (`:775-784`). The seat head is then neither used nor trained.
   - **Natural fix (deferred):** a per-seat placement-target loss, i.e. cross-entropy on the final ranking, as in vector-valued multiplayer AlphaZero.
   - **Initial bias.** The head's last layer starts with std 0.01, so the head starts near uniform and its initial value is about 2/n − 1: −1/3 for 3 seats, −1/2 for 4. The expected placement reward under a uniform rank is 0, so this is a small initial bias.
5. **Timeouts ignore score.** Survivors tie no matter how far ahead one is. This is deliberate: other seats' scores come from stale views (build report r10).
6. **Champion bots are 1v1 only.** kevinz917's bots force a 2-seat game. Extra seats that draw the champion from the league play the scripted opponent instead.
7. **Throughput.** Under the flag, the vectorised batched kernels fall back to the legacy per-env path (`pol_env/Tribes/py/batched/wiring.py:250`, inside `wrapper_eligible`). Multi-seat games therefore run slower.
8. **Minor issues:**
   - Extra seats that draw the same league snapshot share one object and reseed it (build report r10).
   - Under the recent-window tracker, multi-seat games weigh slightly more in the size/seat rates, because they add one row per opponent (build report r12).
   - Diplomacy appears only as the per-slot "at peace" flag and BreakPeace by seat offset. There is no alliance-specific modelling.
   - The vectorised pbx opponent kernel still uses `3 - me`. It never runs under the flag (CHANGELOG 186 review fixes, r11).

---

## Part 5: Evidence — measure first, tests and smoke runs

Before building anything new, the build measured what the current bots can already do. While it built, it kept a test record so we could tell "something broke" apart from "this test was already failing". This section covers three things: the 12-tribe sweep that settled which checkpoint to warm-start from, the tests each stage added (and how they compare with the failures that were already there), and the short smoke runs that show the new pieces run end to end. **Every win rate below is diagnostic, not canonical.** The canonical protocol (250 validation maps, 4 policies, 5 repeats) belongs to Phase 1 and does not apply to polybots combat. Each evaluation folder is labelled `"polybots diagnostic (not canonical)"`.

### 1. The measure-first sweep: econ11 vs econ12 on all 12 standard tribes

**Intuition.** The goal is a bot that plays any tribe. The obvious shortcut is "our best Oumaji bot probably plays other tribes reasonably well already". The sweep tests that shortcut. It also settles which checkpoint the new architecture copies its weights from (`docs/tribes-maps/DESIGN.md:7-8`: "econ12 replaces it if the 12-tribe sweep says so"). The models on Devin's econ line were trained as Oumaji only: the coaching config sets `LEARNER_TRIBES=10` (`docs/tribes-maps/scout/league.md:14`), and tribe id 10 is Oumaji (every Oumaji episode row in the sweep records `learner_tribe: 10`). They have never played as any other tribe. If they lose badly as every other tribe, any-tribe skill has to come from new inputs and new training, not from the checkpoint we already have.

**Setup.** This comes from `scratchpad/tribes/one.sh` and from each folder's `config.json`:

| Setting | Value |
|---|---|
| Models | econ11 = `lev_econ11_5002k/model_checkpoint_5002649` (live bot); econ12 at 3.5M = `lev_econ12_v0/model_checkpoint_3500791`; econ12 at 5M = `lev_econ12_v1/model_checkpoint_5001634` |
| Tool | `tools/evaluate_polybots.py --opponents champion_polybots --seed-start 5001 --seeds 200 --seats 1 2 --learner-tribe T --policy argmax`, **run from the `polyAI-wt-f3` checkout (branch `exp/kevin-allfeat-f3`)**, not from this worktree (see Limits) |
| Games per cell | 200 map seeds (5001-5200) x 2 seats = 400 |
| Opponent | `champion_polybots` (kevinz917's champion ported to this engine). It always plays Bardur (the `is_champion_spec` rule, `tools/evaluate_polybots.py:93` here), and every episode row in the 36 folders has `opponent_tribe=4` |
| Board | 11x11, map preset 1, 20-turn cap (`max_turns: 20`). A game still undecided at turn 20 counts as a timeout |
| Total | 36 cells x 400 = 14,400 games, run 8-way parallel with `xargs -P 8` (`run_all.sh`) |

Each game is a pure function of (opponent, map seed, seat, policy) (`tools/evaluate_polybots.py:16`). So the three models play the *same* 400 games in each cell, and the comparison is paired game by game.

**Results.** These are win rates (W/400) as `summary.json` reports them, cross-checked against `scratchpad/tribes/summary.json`, which holds [wins, losses, timeouts, games] for each cell. Diagnostic.

| Learner tribe | econ11 (5.0M) | econ12 (3.5M) | econ12 (5.0M) |
|---|---|---|---|
| Ai-Mo | 2.0% (8) | 1.25% (5) | 0.25% (1) |
| Bardur | 2.25% (9) | 1.0% (4) | 0.0% (0) |
| Hoodrick | 2.75% (11) | 2.5% (10) | 2.75% (11) |
| Imperius | 3.25% (13) | 2.5% (10) | 1.5% (6) |
| Kickoo | 1.0% (4) | 0.25% (1) | 0.5% (2) |
| Luxidoor | 2.75% (11) | 3.25% (13) | 1.5% (6) |
| **Oumaji** | **51.0% (204)** | **45.75% (183)** | **39.5% (158)** |
| Quetzali | 1.75% (7) | 1.75% (7) | 1.25% (5) |
| Vengir | 2.75% (11) | 1.75% (7) | 1.0% (4) |
| Xin-xi | 1.25% (5) | 0.5% (2) | 0.5% (2) |
| Yadakk | 0.5% (2) | 0.5% (2) | 0.5% (2) |
| Zebasi | 4.0% (16) | 5.5% (22) | 1.25% (5) |
| **11 non-Oumaji tribes, pooled** | **2.2% (97/4400)** | **1.9% (83/4400)** | **1.0% (44/4400)** |
| All 12 tribes, pooled | 6.3% (301/4800) | 5.5% (266/4800) | 4.2% (202/4800) |

Other detail from the same `summary.json` files:
- **Oumaji by seat:** econ11 wins 45% in seat 1 and 57% in seat 2. econ12 at 3.5M wins 43% and 48.5%; econ12 at 5M wins 36% and 43%.
- **Oumaji timeouts:** they rise from 23.5% (econ11) to 30.75% (econ12, 3.5M) to 41.75% (econ12, 5M). The longer-trained econ12 more often fails to finish the game by turn 20.
- **Other tribes:** losses run from 57.75% to 94.75%, and the rest are mostly timeouts. Hoodrick has the most timeouts (25.5-39.5%).

**A worked paired difference.** This was computed from `episodes.jsonl`, matching games on (seed, seat) (re-checked for this section). For Oumaji, econ11 minus econ12 at 3.5M is +5.25 points, with a paired standard error of 2.69 points: about 2 SE, borderline. econ11 minus econ12 at 5M is +11.5 points, SE 2.91: about 4 SE. Per game the difference is d_i = 1[econ11 wins] - 1[econ12 wins], and SE = sd(d)/sqrt(400). Pairing helps because games that both models win, or both lose, add nothing to the variance.

**Conclusions.**
1. **econ11 stays on the live bot and stays the warm start.** It is the best of the three as Oumaji, clearly so against the 5M econ12. Longer econ12 training made the bot slower to finish games, not stronger.
2. **Oumaji-only models do not transfer.** On the 11 other tribes all three models win only 0-5.5% of games per tribe (1-2% pooled) against the champion's Bardur, against 39.5-51% as Oumaji. The likely cause is that the policy has learned Oumaji's specific opening and economy. This is the evidence behind the build's design: tribe inputs, a tribe-guess head, and training with many tribes in the league.

**ML backbone.** This is a paired A/B evaluation with a fixed opponent, deterministic (argmax) policies, and common random numbers (the same map seeds and seats for every model). The design follows the paired-comparison practice the repo already uses: `tools/compare_evals.py` for Phase 1, and for polybots `--baseline DIR`, which makes `evaluate_polybots.py` write `paired.json` (`paired()` at `tools/evaluate_polybots.py:201-216`, written at `:420-423`). Fixing the seeds turns a two-sample comparison into a one-sample test on differences, which shrinks the standard error whenever outcomes are correlated across models.

**Where it lives.**

| Item | Location |
|---|---|
| Evaluator (this worktree) | `tools/evaluate_polybots.py`: `schedule()` at `:80-95`; it refuses training seeds, held-out seeds (20000-29999) and seeds below 1 at `:86-92`; champion-plays-Bardur rule at `:93`; `LEARNER_TRIBES` at `:60-61` |
| Evaluator used for the sweep | `/Users/kevinlai/repos/polyAI-wt-f3/tools/evaluate_polybots.py` (branch `exp/kevin-allfeat-f3`), whose `LEARNER_TRIBES` at `:55-57` lists all 12 standard tribes; Bardur rule at `:89` |
| Results | `outputs/evaluations/tribesweep_{e11,e12_35,e12_50}_<tribe>_vs_champion_5001x200/`: 36 folders, each with `config.json`, `episodes.jsonl` and `summary.json`, labelled "polybots diagnostic (not canonical)". Committed in 61b28a9b |
| Driver scripts | `scratchpad/tribes/{one.sh,run_all.sh,jobs.txt}` (scratch, not committed) |

**Limits.**
- Only one opponent (the champion, as Bardur) and one map preset at 11x11. These are not canonical evaluations.
- **Not reproducible from this branch as it stands.** In this worktree `LEARNER_TRIBES` (`tools/evaluate_polybots.py:60-61`) has only bardur, imperius, xinxi and oumaji, so `--learner-tribe aimo` (and the other 7 new tribes) would be rejected by argparse (`choices=sorted(LEARNER_TRIBES)`, `:265`). The 12-tribe evaluator lives on `exp/kevin-allfeat-f3` and has not been ported here.
- The `model_path` in each config is an absolute path into another checkout (`polyAI-wt-all`), and the weights live outside git.
- No `outputs/experiments/*.json` record or `docs/experiments.md` entry was written for the sweep.
- Argmax policies only; the sampled policy was not measured.

### 2. Tests added, and the baseline they are judged against

**Intuition.** Each stage adds new behaviour behind a flag that is off by default. Its tests must show two things: with the flag on, the new behaviour is right; with the flag off, or straight after warm-starting from econ11, nothing changes. Before any work started, the build recorded every test already failing at the base commit. After that, "no regressions" has a precise meaning: the same failure ids before and after.

**Baseline.** `docs/tribes-maps/baseline_failures_5e9f8189.txt` lists **89 unique pre-existing failures** at the base commit 5e9f8189: 83 `FAILED` and 6 `ERROR`. By location:
- **43 in upstream `py_rl/cleanrl/tests`:** Atari, MuJoCo, envpool, procgen, classic-control, enjoy, pettingzoo and utils tests that need environments not installed here.
- **46 in PolyAI tests**, among them:
  - `test_batched_opponents_m5h` (4) and `test_batched_pbx_threat` (3) golden traces: float differences around 1e-6;
  - `test_play_vs_agent` (5 errors);
  - `test_v3_turn_economy_and_fishing_mask` (6);
  - parity tests (`test_parity_001`, `test_parity_002`) and `test_environment_contract` (2);
  - 2 pbx tests in `tools/tests/test_batched_traces.py`.

**After each stage**, per the build reports (the full suites were not re-run for this section):

| Stage (report) | Full-suite comparison |
|---|---|
| Tribe inputs (r02/r03) | r02: 98 failed vs the baseline's 96 failed + 6 errors; 4 failures were "new", but they come from a pre-existing env-var leak (`tools/tests/test_league_mix_batched.py` sets `POLYVISION_ENGINE`/`COMBAT_MODE` at import) and pass alone. r03: `tools/tests` 37 failed, `pol_env` 9 failed, the same lists as base 5e9f8189 (compared with `diff`) |
| spatial_resnet_any (r04/r05) | r04: 54 failed before and after, identical set. r05: 97 failed vs 97 on parent 33cf6e20, "identical (84 unique ids)" |
| Any size (r06/r07) | r06: 89 failed before and after, identical list. r07: 89 failed, "identical to the earlier pre-stage baseline log" |
| Full game (r08/r09) | `tools/tests` 37 failed (identical set), `pol_env` 9, `py_rl` 43 |
| N players (r10/r11) | r10 saw 106 vs 89 before its final fix (all 17 extra in its own new tests); after it, r11: 97 failed on 32a00292 and on 48368f8d, "exactly the same" |
| Merge with league roles (r12) | `tools/tests` 37/37, `pol_env` 9/9, `py_rl` 43/43 vs 48368f8d, "failing test IDs are identical" |

The totals vary between runs (54, 89, 97, 98) because different reports ran different subsets and skipped different files. In every report, though, the failure set was compared with its own base run and came out the same.
- **Failures that persist when re-run individually** (r08): 4 in `tools/tests` (the 2 pbx tests in `test_batched_traces`, `test_league_snapshot_plays_the_opponent_seat`, `test_ppo_init_from_passes_unit_status_as_growable`) and 4 in `pol_env` (`test_batched_opponents_m5h` bitwise, 3 in `test_batched_pbx_threat`); all fail the same way on a clean `git archive` of the base. Running the failing *files* one at a time (r09) leaves more: 16 in `tools/tests` and 4 in `pol_env`, identical on both sides. r03 also names `test_ragged_update` padded rows among the failures that occur alone on base.
- **Failures only in the combined run:** the rest, caused by test order and by env vars leaking between modules.
- **CI script:** `tools/run_core_ci_checks.py` exits 1 on the 2 pbx tests in `test_batched_traces` (r01, r05, r08, r12), both on base and on the merged branch. r06 reports exit 0 with `--skip-java-build`.

**The new test files.** Counts are `def test_` per file; "added in" is the commit that created the file:

| File | Tests | Added in | What it checks |
|---|---|---|---|
| `tools/tests/test_econ11_tribe_warm_start.py` | 6 | 5fa8c0c0 | econ11 copied into `spatial_resnet_composed+tribe_guess` gives the same legal logits and value as econ11 to atol 1e-5, row by row and in padded batches, on real positions (dev seeds 5001-5012, both seats, before and after contact). Scrambling the 50 tribe scalars changes nothing (zero weights). The privileged critic grows with actor-pbx (V to rtol 3e-6, atol 1e-5). The anchor adapter strips the tribe block (KL < 1e-5) |
| `pol_env/Tribes/py/tests/test_batched_tribe_inputs.py` | 7 | 5fa8c0c0 | The tribe block follows the coach layout. The opponent's tribe stays hidden until contact, then shows. Climate flags count only explored tiles. The vectorised block equals the legacy translation. 3 wired-env parity tests (rush with special tribes, league, league with a tribe-input snapshot) need `POLYVISION_RUN_JAVA_TESTS=1`, `engine_fast` and `runs/init/allfeat_1m` (class skip at `:153`) |
| `tools/tests/test_tribe_aux_update.py` | 3 | 5fa8c0c0 | With `--opponent-tribe-aux-coef 0` nothing is logged and the guess head's zero output layer stays exactly 0. With it above 0, cross-entropy is logged and the head moves off zero. The ragged trainer adds `+tribe_guess` and checks the flags. No JVM needed |
| `tools/tests/test_spatial_any.py` | 25 | 94191c4d (+ review fixes) | Synthetic tests:<br>• masked global pooling is invariant to padding 11/14/16/30 (exact in float64), and garbage outside the board is ignored<br>• the opponent set encoder is permutation-invariant for 1/2/3 opponents, with per-slot guesses<br>• chunked scoring equals unchunked, and 3000 legal actions run forward and backward<br>• an unknown type id is refused<br>• the nseat value is used only above 2 seats<br>• also covered: factory suffixes, the `init_from` round trip, the second Adam group's LR window and flags, the legal-action ceiling<br>Real econ11 positions (dev seeds 5001-5006): logits and value equal to econ11, also with the board padded to 16x16 |
| `tools/tests/test_full_game.py` | 23 defs (26 collected: a subclass inherits 3) | 0186dc6c / 32a00292 | With flags off the catalog is unchanged; with them on, the new families are appended and decode round-trips. Also: layout, version and checkpoint-interface checks, monuments required and DIPLOMACY in the version, engine build/clear/grow on special tribes, translator coverage, more than 9 cities, fishing on lakes. econ11 warm start: value and logits equal, the new inputs start at zero, the fast encoder matches the slow one, a mixed-tribe batch included |
| `tools/tests/test_n_players.py` | 17 | f9760b3a / 48368f8d | Seat mix and tribe config only with `POLYVISION_N_PLAYERS=1`. Placement and the placement payout. Real eliminations in the engine. An unmet enemy is the next seat. 3- and 4-seat games finish with placements. A 2-seat game is identical with the flag on and off. The opponent set encoder with 1-3 opponents. econ11 warm-start equality. A slot-machine rollout |
| `tools/tests/test_league_roles.py` | 37 | 3d4c2a72 | Role config (main exploiter reset 1.0 / gate 1.0, league exploiter reset 0.25 / gate 0.5). Atomic publish. Publish/reset cycles, including the league exploiter's 0.25 reset rate. LR warmup/floor/scale/cycle decay, with the defaults equal to the old anneal bit for bit. Fingerprints and kNN distance. The novelty gate (paid only for score >= gate). Matchmaking: the main exploiter plays its target, falling back to variance PFSP; the league exploiter uses squared PFSP over pool and champion. The pairing sampler. Snapshot LRU. The launcher dry run |
| `tools/tests/test_league_new_model.py` | 13 | merge b1a1860a | The sampler picks seat lists and seat counts, weak seat counts more often, with 16 tribe labels. Pairing reaches the seat setup. N-seat tracker rows by place. The launcher overlay off/on, and its refusals. An any-size checkpoint loads as a snapshot at each size. A sharded rollout |

**Re-run of the 8 new files.** During drafting the 8 files were run with `pytest -q -x -p no:cacheprovider` (venv `polyAI-wt-f3/.venv`, `PYTHONPATH=/Users/kevinlai/engine-fast-patched:.`, from the worktree, `POLYVISION_RUN_JAVA_TESTS` unset), with this result:

> **129 passed, 5 skipped, 0 failed in 138 s.**

That run was not repeated during fact-checking, because it takes longer than a minute. `pytest --collect-only` on the same files collects 134 tests, which matches 129 + 5.
- **3 skips:** the wired parity tests in `test_batched_tribe_inputs.py` (defs at `:176,179,183`; class `skipUnless` at `:153`). They need `POLYVISION_RUN_JAVA_TESTS=1` and `runs/init/allfeat_1m`. r02 reports the file passing 7/7 with Java on (4 pass, 3 skip without it).
- **2 skips:** intentional `skipTest` calls in `test_full_game.py` (`:766,769`), "covered by Econ11FullGameWarmStartTest".
- **econ11 checks:** the warm-start tests ran rather than skipped, because the checkpoint and `engine_fast` were both present.

**ML backbone of the warm-start tests.** The central invariant (`DESIGN.md:14-19`) is function preservation: f_new(x; θ_old ⊕ θ_new) = f_old(x; θ_old). Every new path that feeds an existing activation is zero-initialised, in the style of Net2Net growth, ReZero/Fixup zero residual branches, and KataGo's added heads. The tests check this numerically: over legal actions, max |logit_new - logit_old| <= 1e-5, and the same for V. They also show that the network really ignores the new inputs at step 0: random values in the tribe block, or junk in absent opponent slots, leave the outputs unchanged. The padding-invariance test is the any-size counterpart. A masked mean or max over the board's H x W cells must not depend on how many padded cells surround it. It is exact in float64; in float32 the error is about 1e-6 relative, because convolutions sum in a different order (`tools/tests/test_spatial_any.py:88`).

**Limits.** The full suites were last run by the build agents; they were not re-run for this section. The Java-on tests (wired parity, slot-machine replays) were not run here. 3 slot-machine replays (`smoke_fixture_exact`, `legacy_kernels_reproduce`, `share_one_engine`) fail as they do on base, because the recorded traces do not match the installed engine build (r02, r10).

### 3. Smoke runs (diagnostic, from the build reports)

These numbers come from the build reports; no training was run for this section. Each run is a few thousand steps long, enough to show the code paths run, not that anything learns.

| Smoke | Setup | Result |
|---|---|---|
| Ragged trainer on `spatial_resnet_any` (r04) | 4 iterations from econ11, seed 1000001, legacy kernels with `+nseat_value+tribe_guess` and vec kernels | Both finish. Vec path: 6672 kernel slots, 0 fallbacks |
| First-update KL (r04) | Same smoke, new parameters in a second Adam group | approx_kl on update 1: **0.035** for composed, **0.23** for any at 1x LR, **1.1** for any at 3x LR |
| Throughput (r04) | CPU smoke | About **30 steps/s** for `spatial_resnet_any` vs **63** for composed; the 128-channel U-trunk roughly doubles trunk compute |
| League roles (r01) | CPU, 4-turn games, ~1.6k steps per role, warm start from econ11, champion removed | All 3 roles end to end:<br>• main published `main_*` and wrote main/latest and fingerprints<br>• the main exploiter played only `target`, then published and reset to main/latest<br>• the league exploiter published c0-c2, reset once, and was paid novelty from cycle 1<br>• LR warmup and per-cycle decay visible in TensorBoard; the pairing table covered 4 cells |
| League on the new model (r12) | Main role, `spatial_resnet_any` from econ11, CPU, 2 shards x 8 slots (one shard each for sizes 11 and 14), 256 rows, full game + tribe inputs, the 12 standard learner tribes | About **50 steps/s** over 31 updates (about 8.1k steps); all 17 loss tags finite; explained variance **0.88**; 8 checkpoints saved; 3 pool copies published; `self/latest` played 28 times; no snapshots rejected |

**Why the KL number matters (ML backbone).** PPO's clipped objective assumes small policy steps: approx_kl is typically about 0.01-0.02 for a clip of 0.2. Adam normalises each coordinate's step to roughly the learning rate, whatever the gradient's size. So a freshly zero-initialised weight moves about lr on its first step, and r04 counts about 73k such weights in `u_up` alone. Multiply the rate by 3 for "new" parameters and thousands of exactly-zero weights all move at once, breaking the function-preserving start in a single update (KL 1.1). r04 flagged the DESIGN default of 3x as risky and suggested an LR warmup or a multiplier below 1.

The code as merged:
- `--new-param-lr-mult` still defaults to 3.0 when only `--new-param-lr-updates` is given, but the second group is recorded only when `--new-param-lr-updates N > 0` (`py_rl/cleanrl/cleanrl/ppo_batched.py:291-300`), so it is off by default. Both flags require `--scheduler ragged` (`:214-215`).
- League LR warmup (`--lr-warmup-updates`, `ppo_batched.py:141`, CHANGELOG 190; also ragged-only, `:209-211`) exists, and every learning rate goes through `param_groups.set_learning_rate` (`py_rl/cleanrl/cleanrl/param_groups.py:34`; called from `ppo_ragged.py:1525,1828,1832`), so the second group keeps its multiplier (r12).

The safe recipe for the first real run is warmup on, with the new-parameter multiplier left off or kept at 1x or below. That combination has not been smoke-tested.

**Limits and what is deferred.**
- No real-length league run yet. The r01 smoke folders were deleted; the r12 smoke checkpoints are in the session scratchpad only.
- Warm-starting from econ11 needs `--critic-actor-pbx`, which the launcher does not add automatically (r12).
- Board size is fixed per shard and not sampled per game (r12).
- An exploiter reset does not reset the privileged critic, only the actor weights and Adam state (r01).
- Not run end to end: a real ragged training run with `--opponent-tribe-aux-coef` (unit tests only, r02), and a position with more than 512 legal actions on the vec path (r04).

---

