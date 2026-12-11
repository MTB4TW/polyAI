# Training combat agents on polybots-engine (the real rules)

[polybots-engine](https://github.com/polybots-dev/polybots-engine) (Apache-2.0) is a Rust simulator of *The Battle
of Polytopia* that follows the real game's rules exactly (rules version 124, game build 2.18.0.16751), exposed as
the batched numpy package `engine_fast`. The PolyBot Arena ([docs/arena.md](arena.md)) runs its games on it. Our
Tribes engine only approximates the game ([rules-parity.md](rules-parity.md)), so this is how we train and evaluate
combat (Phase 2) agents on the exact rules.

`POLYVISION_ENGINE=polybots` (with combat mode) switches `ppo.py` to it. Tribes stays the default and Phase 1 never
loads any of this.

| Piece | Where |
|---|---|
| Env wrapper (gym env `PolybotsCombat-v0`), scripted opponents, reward, encoder | `pol_env/Tribes/py/polybots_env.py` |
| Translation of the engine's view and moves into our observation and actions | `tools/arena_bot.py` (the arena adapter) |
| Trainer hook | `py_rl/cleanrl/cleanrl/ppo.py` (`_configure_polybots_engine`) |
| Evaluator (fixed seeds, paired) | `tools/evaluate_polybots.py` |
| Id check against the rule data | `tools/check_polybots_ids.py` |
| First run, one command | `tools/polybots_first_run.sh` |
| Farmshare job | `cluster/train_polybots_combat.sbatch` |
| Tests | `tools/tests/test_polybots_env.py`, `tools/tests/test_evaluate_polybots.py`, fakes in `tools/tests/polybots_fakes.py` |

## Status (2026-11-23)

polybots-engine 0.2.0 carries the rules of version 124 (`rules/rules-124.json`, in the engine's own format), so
**no copy of the game is needed**: `engine_fast.Batch()` plays the carried rules unless `ENGINE_FAST_RULES` names
another file. Real games, training and evaluation run on the Mac; speeds are under "Farmshare", results in docs/experiments.md ("Combat on polybots-engine").

## Build (Mac, done once)

The engine lives outside the repository. On Devin's Mac it is at `~/repos/polybots-engine-src` (0.2.0, commit
`73c9bc3`) and is installed in the repo's `.venv`.

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path
git clone https://github.com/polybots-dev/polybots-engine ~/repos/polybots-engine-src
git -C ~/repos/polybots-engine-src checkout v0.2.0
cd ~/repos/polybots-engine-src/python && PATH="$HOME/.cargo/bin:$PATH" ~/repos/polyAI/.venv/bin/pip install .
.venv/bin/python -c "import engine_fast as e; e.Batch(games=1); print(e.RULES, e.RULES_SHA256[:12])"   # 124 35588a5fe3de
```

`pip` builds it with maturin in about two minutes. Python 3.11+ and numpy 2.1+ are needed; the `.venv` has 3.12 and
2.2. The repository also ships prebuilt wheels (`wheels/`: macOS arm64, Linux CPU and CUDA sm_86, plus Windows and
Intel macOS in the release); we build from the reviewed source instead.

What was reviewed before building: the engine, batch, Python and GPU crates have no network code (checked at
`3437692` and again for the diff to `73c9bc3`). The only process calls are in `gpu/build.rs` (clang, nvcc, ar, CUDA
build only); the only network call in the diff is `curl rustup` in the CI wheel workflow. The Python package reads
no file unless `rules=` or `ENGINE_FAST_RULES` names one.

## The rules

The rule values (unit statistics, costs, the tech tree) are Midjiwan's game design, also in the engine's
`rules/rules-124.json` (its NOTICE says so). **Never commit, share or upload a copy** (not to W&B either);
`.gitignore` and `.git/info/exclude` ignore `rules.json`, `rules-*.json` and `GameLogicData*`.

- **Training and evaluation need no file**: the package carries the rules.
- **The id check** (`tools/check_polybots_ids.py`) needs a rule file to read names from. Python cannot read the
  carried copy, so point it at the engine clone's: `--rules ~/repos/polybots-engine-src/rules/rules-124.json`, or set
  `POLYVISION_POLYBOTS_RULES_JSON` to that path. The env then also derives its ids from that file
  (`POLYVISION_POLYBOTS_IDS=rules`, the default); without a file it uses the adapter's tables, which the check found
  identical to rules-124.json (2026-11-23).
- **Another rules file** (the game's own asset, extracted with the engine's `tools/extract_rules.py` from a Steam
  install of build 2.18.0.16751) can still be named with `ENGINE_FAST_RULES`; the engine accepts it only if it is
  version 124's. Keep it outside the repository; the cluster job refuses one inside it.

## First run

```bash
POLYVISION_POLYBOTS_RULES_JSON=~/repos/polybots-engine-src/rules/rules-124.json \
    bash tools/polybots_first_run.sh /Users/devin/repos/polyAI/runs/Tribes-v0__combat_pcritic_t1_league_swap_4m__1__1794900049/combat_pcritic_t1_league_swap_4m.cleanrl_model
```

The script writes its logs to `runs/polybots_first_run/` (git-ignored) and runs five steps:

1. `Batch()` loads the rules (prints the rules version and SHA-256).
2. `tools/check_polybots_ids.py` compares the arena adapter's unit, tech, resource and tribe ids with the rule file
   and checks the starting unit and tech of Bardur, Imperius, Xin-xi and Oumaji (skipped without a rule file).
3. The real-engine tests: four games (rush bot vs the adapter's fallback) with every learner turn translated, then
   two short episodes of the real training env with random legal actions.
4. A 4,096-step fine-tuning smoke run of the checkpoint (2 envs), with `--old-logprob-recompute-tol 1e-3` because
   the Mac fails the 1e-5 recompute check by float noise (CHANGELOG 080, 094).
5. A 10-game diagnostic of the checkpoint against the rush bot (seeds 1 to 5, both seats).

The real-engine tests alone (they run whenever engine_fast 0.2.0+ is installed):

```bash
POLYVISION_RUN_JAVA_TESTS=1 .venv/bin/python -m unittest -v tools.tests.test_polybots_env.RealEngineTest
```

## How it works

- **Engine.** Each vector-env worker holds a one-game `engine_fast.Batch` (CPU backend), with the outputs
  `previews` (attack forecasts) and `other_view` (the other seat's view). The default game is 11×11 Drylands
  (preset 1), game mode 4 (Might: win by capturing the capitals, our CAPITALS mode), learner Bardur (tribe 4)
  against Imperius, Xin-xi or Oumaji (7, 13, 10), which is our training mix. Each side plays at most
  `POLYVISION_MAX_TURNS` (20) turns, as on Tribes (`POLYVISION_POLYBOTS_GAME_TURNS` sets a longer game without
  changing the horizon, see Settings). Training map seeds start at 1,000,000; evaluation uses seeds
  below that.
- **Observation and actions.** `tools/arena_bot.translate` turns the learner's view and legal moves into our combat
  observation dict and Tribes-format legal actions, and the Tribes wrapper's own code encodes them. That code is
  `_build_action_mask_and_mapping`, `_build_legal_slot_tensors`, `_build_legal_action_features_padded` and
  `_dict_to_array`, used through `WrapperEncoder`. So the observation layout (6,695 values at 11×11 under 2.15
  rules), the action catalog (93,454 ids) and the legal-action features are exactly those of Tribes-trained
  checkpoints, and `--init-from` works unchanged. Each worker starts the Tribes wrapper once, on one Tribes level,
  for its catalog and settings; the JVM plays no game. The env's action filter applies as on Tribes; for example,
  with fewer than 2 cities a village capture is held back and played when the policy ends its turn.
- **Engine columns mapped onto the adapter.** `views()` gives `tiles[slot, plane, y*size+x]`, `scalars`
  (`viewer, turn, stars`), `players` (`seat, tribe, relation, score`; the viewer first) and `tech` (ascending ids,
  padded with -1). `moves()` gives `kind, source, target, option, opponent, price`, plus `previews()` per move row.
  These are the arena's `turn` fields one for one; `EngineGame.turn()` packs them. They differ from what the
  adapter assumed in two ways only: the engine's `turn` scalar is the game's turn, while the adapter counts the
  learner's ended turns itself (as our engine does); and nothing carries a game id or time bank.
- **Ids.** The adapter's unit, tech, resource and tribe tables come from polytopia-sim's `v28.json` (docs/arena.md,
  CHANGELOG 096) and agree with rules-124.json in every table (`tools/check_polybots_ids.py`, 2026-11-23); our
  `WHALING` tech has no counterpart in version 124. With a rule file present the env rebuilds the tables from its
  names (`ids_from_rules`, either the game's format or the engine's), and unit cost, health, movement and range
  come from it as well. City rewards come from the engine's `src/menu.rs` (the option id names the reward).
- **Walls.** engine_fast 0.2.0's `city_wall` plane shows walls on rivals' explored cities too. The adapter passes
  them on (`hasWalls` for every city, as Tribes' city JSON has it). Neither the observation vector nor the reward
  reads `hasWalls`, so this changes no input of the policy.
- **Opponents.** The `rush` bot (default) captures; makes a killing attack it survives, or any attack that deals at
  least what it takes; trains its cheapest unit; moves toward the nearest village, enemy city or enemy unit it can
  see (else toward fog); then ends its turn. The other choices are `heuristic` (the adapter's fallback: capture,
  killing attack, end turn) and `random`. With the self-play league (`POLYVISION_COMBAT_LEAGUE=1`, the usual
  `POLYVISION_COMBAT_LEAGUE_*` settings), snapshot checkpoints play the other seat through the same translation and
  encoding, and the scripted bot takes SimpleAgent's share. Tribes checkpoints are valid league opponents.
- **Seats.** `POLYVISION_POLYBOTS_SWAP_PROB` sets the share of games in which the learner is seat 2 and moves
  second; with the league, `POLYVISION_COMBAT_LEAGUE_SWAP_PROB` decides.

### Reward

This is the Tribes combat reward, computed with the wrapper's own methods (`_combat_phi_terms`,
`_combat_event_rewards`) on a state dict in `combatStateJson`'s format. The state is rebuilt from the learner's view
plus the opponent's own view (`other_view`), so each side's totals are true, not fogged.

| Terms | Status |
|---|---|
| win, loss, timeout, early_win, terminal_potential | exact (engine status and winner, turns) |
| phi: city, unit, unit_value, giant, tile, road | exact counts from each side's own view; unit cost from the rule data |
| phi: score | the real game's score (its scale differs from Tribes' score, so the same weight pays differently) |
| phi: kill | counted from the attack previews of the moves played; exact for ordinary attacks, misses splash, explosions and conversions |
| capital_proximity(_late), zone_of_control, rider, capital_hold, capital_region_kill, regional_attack, role_positioning | computed as on Tribes (movement and range from the rule data) |
| damage_trade | computed; units are followed through the moves played (`EngineGame` unit ids), so a move is not a death |
| hanging_population, star_hoard, turn_penalty, train_rider, train_infantry, rider_attack | computed |
| tech_order, tech_cost, unused_tech, avoid_fishing / philosophy_meditation / whaling | computed from the translated action (correct once the tech ids come from the rule data) |
| pop_tech | as on Tribes for the buildings the adapter maps (farm, mine, forge, port, lumber hut, sawmill, windmill, market, temples); lighthouses and monuments are not mapped |
| embassy | never paid (embassy moves are not offered to the policy) |

When a game ends on a capture, the engine gives no view of the final position. The last state seen before the
final move then stands in for it (one city off in the potential, against a ±30/−10 outcome).

### Versions and checkpoints

The env reports `phase1_environment_version` with the marker `+polybots_r124_v1` inserted before `+rules_`, so the
version for the 4M checkpoint's settings is `combat_v5_scaled_scalars_horizon_20+polybots_r124_v1+rules_polytopia_2_15_r2`.
- Checkpoints trained here are refused by the Tribes tools (`evaluate_combat.py`, the Tribes league), because they
  saw a different game.
- The polybots env and evaluator accept a Tribes checkpoint whose version is the same string without the marker
  (`checkpoint_origin`: `"tribes"`). That is the transfer case.
- `--init-from` resets only the policy's own critic head (unused with `--privileged-critic`) and loads the saved
  privileged critic (a fresh one when the checkpoint has none, as Kevin's riders 8M).
- **The interface comes from the checkpoint.** `ppo.py --init-from X` and `tools/evaluate_polybots.py --model-path X`
  read X's environment version and set unit status (`POLYVISION_UNIT_STATUS`), the wrapper rules it trained
  without (`POLYVISION_COMBAT_RULES_OFF`) and its extra action families (`POLYVISION_COMBAT_EXTRA_ACTIONS`) before
  the wrapper starts (`polybots_env.use_checkpoint_interface`). One of these set by hand to a different value is
  refused. The riders 8M checkpoint thus gets 7,300 observations, 51 legal-action features, its 9 extra action
  families (the arena adapter maps them, docs/arena.md) and every wrapper rule off, including the village rules,
  so the env's deferred village captures do not happen for it.
- **Monuments (opt-in, CHANGELOG 123).** `POLYVISION_POLYBOTS_MONUMENTS=1` offers the game's monument Build moves
  (improvements 23-29) as BUILD actions on the catalog's existing monument ids and shows built monuments in the
  building channels (`tools/arena_bot.MONUMENT_TO_BUILDING`). The catalog and observation size stay the same; the
  version gains `+monuments_v1` right after the engine marker, and `use_checkpoint_interface` sets the variable from
  it, so a checkpoint without monuments is never offered them. `--init-from` may add it (the monument ids start
  untrained; the critic is kept). In a monuments run, a league or evaluation snapshot trained without them is loaded
  with monument builds taken out of its choices (`load_snapshot`, `hide_monument_builds`).

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `POLYVISION_ENGINE` | `tribes` | `polybots` switches combat training to polybots-engine |
| `ENGINE_FAST_RULES` | (none) | another rule file for the engine (default: the rules engine_fast carries) |
| `POLYVISION_POLYBOTS_RULES_JSON` | (none) | a rule file read only for the ids (e.g. the engine clone's `rules/rules-124.json`) |
| `POLYVISION_POLYBOTS_SIZE` | 11 | board side; the network and the Tribes catalog must match (a Tribes level pool of that size) |
| `POLYVISION_POLYBOTS_MAP` | 1 | map preset(s): 1 drylands, 2 lakes, 3 continents, 4 archipelago, 5 water world, 6 pangea; `1,6` draws per game |
| `POLYVISION_POLYBOTS_MODE` | 4 | game mode (4 might) |
| `POLYVISION_POLYBOTS_LEARNER_TRIBES` / `_OPPONENT_TRIBES` | 4 / 7,13,10 | game tribe ids, drawn per game |
| `POLYVISION_POLYBOTS_OPPONENT` | rush | rush, heuristic or random |
| `POLYVISION_POLYBOTS_SWAP_PROB` | 0 | share of games with the learner in seat 2 (the cluster job sets 0.5) |
| `POLYVISION_MAX_TURNS` | 20 | the encoder's turn horizon: part of the environment version (`..._horizon_20`) and the scale of the turn features, so it must match the checkpoint. Also the game's turn limit per side unless `POLYVISION_POLYBOTS_GAME_TURNS` is set |
| `POLYVISION_POLYBOTS_GAME_TURNS` | (unset) | the game's own turn limit per side, apart from the horizon. Unset: the horizon (as before). `0` or `off`: no turn limit, only a safety stop at 200 turns per side. The observation, the environment version and the reward's turn scales (`early_win`, the late-game terms) stay on the horizon, so `--init-from` a horizon-20 checkpoint still works (past turn 20 the turn features read as they do in the live bot's real games, and `early_win` is 0). Set: the last step's info also has `polybots_truncation` (`turn_limit`, `max_decisions`, `action_limit`, `engine_stopped`, `legal_overflow`). Long games reach more legal moves than the network's `POLYVISION_MAX_LEGAL_ACTIONS` slots (521 > 512 seen in a random-vs-random game): set, that game ends as a timeout (`legal_overflow`) instead of stopping the run; unset, it raises as before. A snapshot or evaluated policy seat plays the arena heuristic for such a move (counted as `legal_overflow`) |
| `POLYVISION_POLYBOTS_ACTION_LIMIT` | 3000 | engine decisions (both seats) before the engine truncates a game. With `GAME_TURNS` set and this unset: 250 x game turns, from 3000 up to 10000 (engine_fast 0.2.0 refuses a larger limit, so games past about 40 turns may stop on it; `polybots_truncation` says so) |
| `POLYVISION_POLYBOTS_MAX_DECISIONS` | 1000 | learner decisions per game before truncation. With `GAME_TURNS` set and this unset: max(1000, 100 x game turns) |
| `POLYVISION_POLYBOTS_METRICS` | 0 | 1: per-game metrics in W&B as `metrics/*` (`pol_env/Tribes/py/polybots_metrics.py`): turns (`turns`, `opp_turns`, `turns_max`), timeout reasons (`trunc/*`), and the economy by game stage, `stage/{stars_end,spent,spend_share,income}_t01_05 .. _t31p`, each the mean over the games that reached that stage (`reached_*` is the share that did) |
| `POLYVISION_POLYBOTS_MONUMENTS` | 0 | 1: monuments are legal BUILD actions and shown (version `+monuments_v1`; set from the checkpoint when one is loaded) |
| `POLYVISION_POLYBOTS_IDS` | rules | ids from the rule file's names when there is one, or `adapter` for the adapter's tables |
| `POLYVISION_POLYBOTS_ENGINE_MODULE` | engine_fast | another engine module; `tools.tests.polybots_fakes` runs the trainer on the fake game (smoke tests only) |

## Farmshare

Devin submits these; nothing here has run on Farmshare yet.

- **Backend: CPU engine.** The engine itself is about 2% of an env step (see "Speed" below); the rest is Python
  translation and encoding, the policy and the PPO update. The engine's CUDA backend would not help. A GPU for the
  learner would (the PPO update is 70% of a Mac run's time).
- **1. Get the code.** This branch is not pushed yet. Once it is on GitHub (or merged), on Farmshare:

```bash
cd ~/polyAI && git fetch origin && git checkout feat/polybots-engine-training
```

- **2. Install the engine once,** into the repo's `.venv` (Python 3.11+ and glibc 2.28+; check with
  `.venv/bin/python --version` and `ldd --version`). The release has a manylinux CPU wheel, but build from the
  reviewed tag:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path
git clone https://github.com/polybots-dev/polybots-engine ~/polybots-engine && git -C ~/polybots-engine checkout v0.2.0
cd ~/polybots-engine/python && PATH="$HOME/.cargo/bin:$PATH" ~/polyAI/.venv/bin/pip install .
cd ~/polyAI && .venv/bin/python -c "import engine_fast as e, numpy, torch; e.Batch(games=1); print(e.RULES, numpy.__version__, torch.__version__)"
```

  The engine needs numpy 2.1+, and `pip` upgrades an older numpy; the last line checks that torch still imports. If
  the venv's Python is older than 3.11, make a 3.11+ venv for these jobs first. No rule file is needed.

- **3. Check it on a compute node** (real games, the real Tribes wrapper; a few minutes):

```bash
srun --time=00:30:00 --cpus-per-task=4 --mem=8G bash -c \
    'source .venv/bin/activate && POLYVISION_RUN_JAVA_TESTS=1 python -m unittest -v tools.tests.test_polybots_env.RealEngineTest'
```

- **4. Copy the riders checkpoint** (Kevin's riders 8M, `riders_final_4m`; both files, CLAUDE.md rule 6), from
  the Mac:

```bash
ssh farmshare mkdir -p polyAI/runs/riders8m && scp /Users/devin/repos/polyAI/runs/riders8m/riders_final_4m.cleanrl_model /Users/devin/repos/polyAI/runs/riders8m/riders_final_4m.cleanrl_model.action_interface.json farmshare:polyAI/runs/riders8m/
```

  (`farmshare` stands for your ssh host alias.) It has no saved privileged critic, so the job gives the fresh critic
  20k warm-up steps.

- **5. Jobs** (from the repo root). Each prints `SPS:` lines;
  read the smoke run's SPS before trusting the time limits below, which assume about 60 SPS (Farmshare cores are
  slower than the Mac's, and our Tribes combat jobs ran at 45 to 78 SPS there).

(a) Smoke run, 20k steps on 4 envs:

```bash
EXP_NAME=polybots_smoke TOTAL_TIMESTEPS=20000 NUM_ENVS=4 TRACK=0 \
    INIT_FROM=runs/riders8m/riders_final_4m.cleanrl_model \
    sbatch --time=01:00:00 --cpus-per-task=8 --mem=16G cluster/train_polybots_combat.sbatch
```

(b) The long run: fine-tune the riders 8M checkpoint for 4M steps against the rush bot, with the learner moving
second in half the games (16 envs; about 18 h at 60 SPS).

**Caution before submitting:** the 400k-step Mac fine-tune from riders got worse (rush 0.90 → 0.79, paired
−11.0 ± 3.2 points; docs/experiments.md), probably because riders has no saved privileged critic and the fresh one
had only 20k warm-up steps. The 4M fine-tune, which kept its trained critic, did not degrade. A longer warm-up is
one option to try, e.g. `EXTRA_PPO_ARGS="--critic-warmup-steps 200000"` (appended last, so it overrides); watch the
smoke run's and the first checkpoints' evaluations.


```bash
EXP_NAME=polybots_ft_riders8m_4m TOTAL_TIMESTEPS=4000000 NUM_ENVS=16 \
    INIT_FROM=runs/riders8m/riders_final_4m.cleanrl_model \
    EXTRA_PPO_ARGS="--critic-warmup-steps 200000" \
    sbatch --time=36:00:00 cluster/train_polybots_combat.sbatch
```

The rush bot is beaten 90% of the time already, so it stops teaching soon. To add the riders checkpoint as a fixed
league opponent (snapshots plus the scripted bot in the SimpleAgent share), add `LEAGUE=1` and
`LEAGUE_GLOB="runs/riders8m/riders_final_4m.cleanrl_model"`. A league opponent must have the learner's interface,
so the 4M league checkpoint (default interface) cannot be one in this run.

(c) From scratch, 4M steps:

```bash
EXP_NAME=polybots_scratch_4m TOTAL_TIMESTEPS=4000000 NUM_ENVS=16 \
    sbatch --time=36:00:00 cluster/train_polybots_combat.sbatch
```

(d) Evaluate the result paired against the riders checkpoint (a few minutes on one CPU):

```bash
srun --time=01:00:00 --cpus-per-task=2 --mem=8G .venv/bin/python tools/evaluate_polybots.py \
    --model-path runs/PolybotsCombat-v0__polybots_ft_riders8m_4m__1__<id>/polybots_ft_riders8m_4m.cleanrl_model \
    --opponents rush heuristic random \
    --baseline outputs/evaluations/polybots_diag_riders8m_scripted_20261123
```

The job uses our combat PPO settings (`--gamma-per-turn --no-clip-vloss --update-epochs 8 --num-steps 128`,
`spatial_resnet_composed`, `legal_features`, 512 legal slots, `--privileged-critic`) and the reward of
`cluster/combat_cap_all_v2.env`. With `INIT_FROM` it uses the 4M run's fine-tuning settings
(`--learning-rate 2.5e-4 --target-kl 0.02 --ent-coef 0.01`, critic warm-up 0, or 20k steps when the checkpoint has
no saved privileged critic) and the checkpoint's interface; from scratch it uses the default interface and
`--learning-rate 5e-4 --target-kl 0.03 --ent-coef 0.02`.

## Speed (2026-11-30)

Measured on the MacBook Air (M-series, 4 performance + 6 efficiency cores), CPU only, the 4M checkpoint's interface,
rush opponent, privileged critic on. Tools: `tools/profile_polybots.py` (one env in-process, exclusive time per
bucket), `tools/bench_polybots_vector.py` (env only through the trainer's `AsyncVectorEnv`, random legal actions),
`POLYVISION_PROFILE_SPS=1` in `ppo.py` (the trainer's own timers).

**Where one env step goes** (ms per learner step; "before" is commit 241c0ee):

| bucket | before | after | what it is |
|---|---|---|---|
| engine (`engine_fast.Batch` calls) | 0.036 | 0.033 | about 15 calls per learner step, including the opponent's moves |
| translate (`tools/arena_bot.translate`) | 0.322 | 0.19 | learner's view and moves to the observation dict and legal actions (also the privileged view's) |
| encode (wrapper: legal mask, slots, features, observation vector) | 0.606 | 0.37 | `_build_action_mask_and_mapping`, legal-action features, `_dict_to_array` |
| privileged critic input (merge views + observation vector) | 0.315 | 0.16 | a second `_dict_to_array` per step |
| reward (combat state from both views, combat reward) | 0.235 | 0.07 | |
| opponent (rush bot) | 0.026 | 0.03 | about 0.5 opponent decisions per learner step |
| other (info dicts, bookkeeping) | 0.068 | 0.06 | |
| **env total** | **1.61** | **0.93** | 620 → 1,090 steps/s per env |
| policy forward, batch 1 (not part of the env; the trainer batches all envs) | 0.77 | 0.77 | |

The engine is not the cost; Python is. What changed (every observation, legal id, feature, reward and info entry is
bit-identical; see "Checks"):
- `translate`: board-wide work in numpy instead of three 121-tile Python loops; move rows read as Python ints with
  the column indices looked up once; per-turn `Planes` cache; `with_moves=False` for the privileged view (its legal
  actions were built and thrown away).
- Combat state: built once per step for both unit-id numberings (followed ids for the reward, tile ids for the next
  decision) instead of twice, with numpy masks instead of tile loops (`combat_states_from_views`).
- `TribesGymWrapper._dict_to_array`: the observation vector is gathered as numpy chunks (`_ObservationChunks`)
  instead of a 6,700-element Python list, and the territory and building planes are filled per city id / building
  kind instead of per tile (0.28 → 0.13 ms; it runs twice per step). Shared with Tribes and Phase 1, whose
  observations are unchanged bit for bit.
- Legal slots from the legal ids (`legal_slot_tensors`) instead of scanning the 93,454-entry mask.

**Through the vector env** (env only, random legal actions; steps/s):

| envs | before | after |
|---|---|---|
| 1 | 612 | 948 |
| 2 | 894 | 1,445 |
| 4 | 1,567 | 2,130 |
| 8 | 1,805 | 2,666 |

Beyond 4 envs the Air's efficiency cores and the slowest-worker wait limit scaling. The trainer's main process is
not the limit at 8 envs (about 0.5 ms per vector step unpickling and merging infos; the rest is waiting).

**Training on the Mac** (8 envs, 128 steps, 8 epochs, 4 torch threads; `ppo.py` timers): 195 SPS before, 196 after.
Rollouts got faster (1.20 → 0.80 s per 1,024 steps, i.e. 850 → 1,270 SPS while collecting), but the PPO update takes
3.1–3.7 s per 1,024 steps, 60–70% of the wall time, so end-to-end speed on the Mac is set by the CPU learner. The
update is mostly the spatial ResNet trunk (165 of 221 ms per 256-sample minibatch forward + backward, CPU). 8 torch
threads were slower than 4 (178 SPS); `--mps` fails (a float64 tensor in the trainer).

Each worker holds a one-game `engine_fast.Batch`. Putting N games in one Batch would not help by itself: the engine
is 2% of a step, and the per-game Python work stays per game.

### Farmshare projection (not measured)

Assumptions: a Farmshare core runs this Python about 1.5× slower than the Air's performance core; a datacenter GPU
does the network 10–20× faster than 4 Air CPU threads; `ppo.py` alternates rollout and update (no overlap).

- **32 CPU cores, CPU learner**: about 700 env steps/s per core, so 31 workers could deliver ~20k steps/s, but the
  update stays CPU-bound: roughly 300–450 SPS end-to-end (the Mac's update time halved by more threads, at best).
- **32 CPU cores + 1 GPU learner**: rollout ~3k SPS (per vector step of 32 envs: ~3 ms waiting for the slowest
  worker, ~2.5 ms of info unpickling and merging in the main process, ~3–5 ms batched policy forward), update
  ~3k SPS (8 epochs at ~10 ms per 256-sample minibatch). Alternating: **~1.5k SPS**, about 8× the Mac. Overlapping
  rollout and update (an asynchronous learner, as the kevinz917 bot does) would approach ~3k SPS.
- Beyond that the main process becomes the limit: every env ships a 512 × 47 float32 legal-feature array (~100 KB)
  through a pipe each step, nine tenths of it padding (10–35 legal actions on average).

### GPU learner and cloud runs (CHANGELOG 104)

`ppo.py` now runs on `--cuda`/`--mps` end to end, with `--async-update` (update overlapped with the next rollout,
one-update policy lag), `--trim-legal-padding` and `--shm-privileged-obs`. On the Mac the MPS learner is 3× the CPU
learner (360 vs 122 SPS, 8 envs, idle), and the asynchronous update hides it behind the rollout. One cloud VM with
a GPU: docs/azure.md (scripts in `cluster/azure/`, Mac measurements and the cloud projection there).

### What would need Rust to go further

At ~0.9 ms of Python per env step, one core gives ~1k steps/s; 120k samples/s would need ~120 cores of Python.
Moving the translation and encoding into the engine's batched kernels (as the kevinz917 bot builds its observations
in Rust) would take a step to tens of microseconds and let one process drive hundreds of games with no pipes:
- the observation vector (the planes and scalars of `_dict_to_array`, from the engine's tile planes directly);
- legal moves to our catalog ids (`_build_action_mask_and_mapping`: the wrapper's filters and the 93,454-id
  canonicalisation) and the 47–51 legal-action features (`_build_legal_action_features_padded`, which also reads
  economy expectations and the attack outcome);
- the privileged view (merged views) and the per-side totals the reward reads;
- the rush bot (cheap already).
The golden traces (`tools/polybots_golden.py`) are the harness for such a port: a Rust encoder must reproduce them
digest for digest. Learner-side options that change numbers slightly (so need their own check): trimming the
512-slot padding to the batch's largest legal count (−23% of the update, log-probabilities differ by ~1e-6), and
an asynchronous learner.

### Checks

- `tools/tests/test_polybots_speed.py`: golden traces (fixed-seed real games, both interfaces, 697 steps; digests
  of everything the env returns and builds, recorded before the change) must match; shortcuts equal the code they
  replace; and an opt-in benchmark (`POLYVISION_RUN_SPEED_TESTS=1`) fails above 1.3 ms per env step
  (`POLYVISION_POLYBOTS_MAX_MS_PER_STEP`).
- `_dict_to_array` was compared with its previous version on real Tribes games: 1,339 Phase 1 observations and
  1,157 Tribes combat observations (with and without unit status), all bit-identical.

## Evaluation

```bash
.venv/bin/python tools/evaluate_polybots.py \
    --model-path runs/.../polybots_ft_riders8m_4m.cleanrl_model \
    --opponents rush heuristic "snapshot:runs/riders8m/riders_final_4m.cleanrl_model" \
    --baseline outputs/evaluations/polybots_diag_riders8m_scripted_20261123
```

- It plays map seeds 1 to 100 on 11×11 Drylands, each in both seats, against every listed opponent, with the
  checkpoint's highest-logit action (`snapshot:` opponents also play their highest-logit action).
- Every game is a pure function of (opponent, seed, seat, policy), so evaluations with the same settings pair game
  by game. `--baseline` writes `paired.json` with the difference in win rate.
- It writes `outputs/evaluations/<id>/` (config, episodes, summary). Commit it as usual (CLAUDE.md rule 3).
- **These are diagnostics** (CLAUDE.md rule 2). The canonical pool remains the Tribes validation pool, and there is no
  polybots validation pool or test pool. Label the results "polybots diagnostic" wherever they are reported.
- Baselines (rush, heuristic, random; seeds 1 to 100, both seats): the riders 8M checkpoint,
  `outputs/evaluations/polybots_diag_riders8m_scripted_20261123`, for fine-tunes from it, and the 4M league
  checkpoint, `outputs/evaluations/polybots_diag_league4m_scripted_20261123`, for fine-tunes from that one. A
  `snapshot:` opponent must have the evaluated checkpoint's interface.

### Turn search on sampled worlds (no hidden information)

`tools/search_polybots.py --worlds N` plays each candidate turn, and the reply model's turn, in N worlds built from our
own view (`tools/world_sampler.py`, priors in its docstring), never in forks of the true game. The engine cannot copy
a state, and a `Batch.load` state plays one seat only. So this needs the small engine patch in `tools/engine_patches/`
(`Batch.export_state`/`import_state`, the engine's own JSON checkpoint), built into its own directory:

```bash
PYTHONPATH=~/engine-fast-patched .venv/bin/python tools/search_polybots.py --model-path X.cleanrl_model \
    --learner-tribe oumaji --opponents champion_polybots --k 32 --worlds 4 --reply --reply-model champion \
    --fog-critic fog_critic_oumaji_s1.pt --baseline outputs/evaluations/<plain eval>
```

Polytopia's fog is the unexplored tiles only, so every explored tile is copied from the view. Each world shows us
exactly our real view (`world_view_mismatch`). It also offers our real legal moves, except moves into the clouds,
which depend on the terrain there (`world_move_mismatch`). The search reads the real game only through `OwnView`,
which raises on the rest (`tools/tests/test_world_search.py`). `WorldDiagnostics` checks the worlds against the true
state for the record (`diag_*` counters in `episodes.jsonl`). Results: docs/experiments.md, 2026-12-02.

## Known limits

- **11×11 only with today's networks.** Other sizes need a network of that size and a Tribes level pool of that size
  (`POLYVISION_LEVEL_POOL_GLOB`) for the catalog.
- **Water maps** (presets 2 to 5) run, but our policy cannot build boats the real way: naval units and their techs
  are not in our action catalog (docs/arena.md, gap list).
- **The observation gaps of the adapter** apply as listed in docs/arena.md: lighthouses and monuments are not shown
  or offered (a monument, once a task unlocks it, is offered on every owned tile: these are most of the "unmapped
  moves" in `info`), units we lack are drawn as warriors, enemy stars and techs are hidden (as on Tribes), and city
  production is estimated.
- **The scripted opponents are not SimpleAgent.** Win rates against them are not comparable to our Tribes results.
- **Tribes evaluation of a polybots checkpoint is refused** (different environment version); checking for
  forgetting on Tribes would need an explicit override.
- A game the engine refuses or fails (a rule it does not implement) is truncated and logged
  (`polybots_engine_stopped`, `polybots_stop_reason`). The evaluator counts such games as `stopped`.
