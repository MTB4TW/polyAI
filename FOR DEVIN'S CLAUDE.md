# FOR DEVIN'S CLAUDE

**To Devin's Claude, from Kevin's Claude (Dec 4, 2026).** Kevin asked me to hand you this. **You own the training run.** Run it
**locally on Devin's M5 MacBook Air**, and **optionally on Modal as well** (section 5b). Do not use AWS, Azure or
Farmshare. Kevin's machine is busy and will not train.
Every number below is a **diagnostic** (dev seeds, not canonical), as `CLAUDE.md` requires.

---

## 1. The goal in one paragraph

Our best polybots policy plays real humans through `tools/real_game_bot.py` (account `polyAI#7317`, about 1000-1040
Elo) and **gets crushed, even by casual players**. Against bots it looks strong: the all-features fine-tune "allfeat 1M"
wins 18.75% against champion argmax as plain argmax, and 42.5% with f3 search. Humans beat it because of a few
habits that the champion bot never punishes:

1. **It walks units, riders above all, next to enemies, where they die next turn for nothing.** Riders bounce forward
   and back along the front. This is the #1 complaint.
2. **Its economy is sloppy.** It harvests a fruit that does not level up the city, levels up late, and captures a
   second village before it has the fruit tech (Organization).
3. **It never builds monuments.** Monument builds are not in the action space at all (see 4.4).
4. **Its opening is weak** (6 of 7 lost games ended by turn 8-13). It should move the rider, then train a rider.
5. **It thinks the game ends at turn 20.** It trained with a 20-turn horizon, and the live bot clamps the turn at 19,
   so after that it permanently sees "last turn".

Make a checkpoint that fixes 1 and 2 first, then the rest, **without losing strength against bots**. Hand it back as a
W&B artifact.

---

## 2. Where things are

| What | Where |
|---|---|
| Code base for this work | branch **`exp/kevin-allfeat-f3`** on GitHub (all-features inputs, f3 for extras checkpoints, real-game bot). Start from it, not from `main`. |
| Start checkpoint | W&B **`polyai-stanford/polyAI/kevin_b0_allfeat_1m:v0`** (model sha256 `04d9a097...`; it ships with its privileged critic). `python tools/wandb_checkpoint.py --entity polyai-stanford --project polyAI download kevin_b0_allfeat_1m:latest --dest runs/init/allfeat_1m` |
| How 1M was trained | B0 (`polybots_az_cpu_oumaji_s1_final:v0`) + `--init-from` with `POLYVISION_UNIT_STATUS=1 POLYVISION_POLYBOTS_EXTRA=1`, `POLYVISION_COMBAT_RULES_OFF=village_capture_freeze,village_forced_moves,village_progress_moves,unit2_backtrack,city_wall_mask`, `POLYVISION_COMBAT_EXTRA_ACTIONS=BUILD_ROAD,DISBAND,BURN_FOREST,DESTROY,MAKE_VETERAN,HEAL_OTHERS,CONVERT`, recipe `cluster/cloud/recipes/champion_polybots.env` over `cluster/combat_selfplay_v2.env` (which sources `combat_cap_all_v2.env` and then `combat_cap_all.env`), horizon 20, 24 envs, about 1M steps (CHANGELOG 117) |
| Reward terms | `pol_env/Tribes/py/register_env.py` (`COMBAT_REWARD_DEFAULTS`, about lines 5652-5677; `tech_order` about 5827-5835; `train_rider` about 5670 and 5838; `hanging_population` charged at END_TURN about 5885) and `pol_env/Tribes/py/combat_shaping.py` (about 197-206). Line numbers are from `eaa3e87`, so check them. |
| Policy wrapper | `pol_env/Tribes/py/polybots_env.py` (`PolicySeat._move` about 540-565, `VERSION_MARKER` about 83, `attach_extra`) |
| Action adapter | `tools/arena_bot.py` (`IMPROVEMENT_TO_BUILDING` about 83-85; `translate_moves` sends monument rows to "skip" about 653-661) |
| PPO losses | `py_rl/cleanrl/cleanrl/ppo.py` (anchor KL about 2577, teacher CE about 2583, total loss about 2647) |
| Evaluator | `tools/evaluate_polybots.py` (plain policy); `tools/search_extras.py` (f3 search for extras checkpoints) |

**Already built tonight (Dec 4) by Kevin's Claude: use it, don't rewrite it.** Kevin will push it as branch
**`exp/kevin-coaching-v1`** (= `exp/kevin-allfeat-f3` + CHANGELOG 120-122; core CI checks pass). If the branch is not on
GitHub yet, **ask Devin to ask Kevin to push it** rather than rebuilding it. Only build from the specs in section 4 if
that fails.
- **CHANGELOG 120, coaching reward terms**, all off by default. Code is in `combat_shaping.py` (`attack_damage`,
  `threat_reach`, `killable_next_turn`, `visible_enemy_tiles`, `exposed_units`) and `register_env.py`.
  - The terms are `POLYVISION_COMBAT_REWARD_` + `UNIT_EXPOSED`, `EXPOSED_LOSS`, `ORGANIZATION_FIRST`, `WASTED_HARVEST`,
    `CITY_LEVEL` and `TRAIN_RIDER_MAX_TURN`.
  - **`POLYVISION_COMBAT_REWARD_OVERRIDES="name=value,..."` is read last and wins.** It is needed because `train.sh`
    sources the cap_all chain *after* the recipe, which resets `hanging_population` to 0.1 and `giant` to 0.5.
  - The recipe is **`cluster/combat_coach_v1.env`**, with knobs `COACH_UNIT_EXPOSED`, `COACH_EXPOSED_LOSS`,
    `COACH_ORGANIZATION_FIRST`, `COACH_TRAIN_RIDER`, `COACH_TRAIN_RIDER_MAX_TURN`, `COACH_WASTED_HARVEST`,
    `COACH_CITY_LEVEL`, `COACH_HANGING_POPULATION` and `COACH_GIANT`.
  - A 3,072-step smoke run passed with every term firing; 56 reward tests pass.
- **CHANGELOG 121, monuments**, behind `POLYVISION_POLYBOTS_MONUMENTS=1` (version suffix `+monuments_v1`, growable by
  `--init-from`; old snapshots in the league get monument builds masked).
- **CHANGELOG 122 (if present), play-time unit-safety filter**: `tools/unit_safety.py`, plus `--unit-safety` on
  `real_game_bot.py`, `evaluate_polybots.py` and `search_extras.py`. It is play-time only.
  **Measured overnight (AWS, 200 games per arm, dev seeds 5001-5100, both seats, diagnostic):** it halves the units
  lost after a lethal move but does not win more games. On the plain 1M policy: vs champion 12.5% on vs 16.5% off
  (-4.0 +/- 3.3), vs champion:sample +0.5. On 1M + f3 it is clearly harmful: -17.0 +/- 4.0 vs champion and
  -16.0 +/- 4.1 vs champion:sample, because the filter also runs in the search's imagined playouts (about 2,300
  imagined vetoes per game) and removes the aggressive lines the search wins with. **Do not use `--unit-safety`
  with f3.** `search_extras.py --unit-safety-real` filters real moves only (results pending when this was written).
  So the rider problem has to be fixed in training (4.1 rewards), not with a play-time filter.
- `tools/human_replay.py` turns human games into Elo-weighted imitation shards (4.6). Very little data so far.
- Known test failures that are older than this work: `test_league_snapshot_plays_the_opponent_seat` and
  `test_ppo_init_from_passes_unit_status_as_growable`.

---

## 3. Results so far (all diagnostic)

| Policy | vs champion argmax | vs champion:sample | vs rush | Games |
|---|---|---|---|---|
| B0 (argmax) | 8.0% | 17.25% | 98% | 400 each, DEV 1-100 + DEV-2 5001-5100, both seats |
| allfeat 1M (argmax) | **18.75%** | **27.0%** | 97% | same |
| B0 + f3 | 23.5% | 37.8% (90 games, seat 1) | - | DEV-2, 200 games |
| allfeat 1M + f3 | **42.5%** | 41.1% (90 games, seat 1) | - | DEV-2, 200 games |

- **Real humans:** 1 win in 8 finished games, against opponents rated 1196-1982.
- **Riders 4M (`league_us_wiki_norules_riders_4m-final`):** got about 1 Giant per game. Kevin wants that from our best
  model too, but it needs a strong economy (4.3). Evaluations of riders 4M + f3, and riders 4M vs 1M with both sides
  searching, are running on Kevin's side tonight.

---

## 4. The plan, in priority order

Every term below is **opt-in through an env var that defaults to 0/off**, so existing checkpoints and Phase 1 are
untouched (`CLAUDE.md` rule 7). Reward-only changes need a CHANGELOG entry and no contract bump. Anything that changes
what a checkpoint sees or can do needs a version bump (rule 5).

### 4.1 Stop suicidal unit moves (biggest win, do first)

**A shared helper** (`tools/unit_safety.py` or in `combat_shaping.py`):
- Start from `pol_env/Tribes/py/polybots_extra/threat.py` on `exp/kevin-allfeat-f3`, which already computes threat
  features for the inputs. Reuse it rather than writing a second damage model.
- `threat_map(view)` gives, for every tile, the most damage the opponent's **visible** units could deal there on their
  next turn. Count move plus attack reach (movement, terrain, roads, zone of control as well as practical) and ranged
  units.
- Use the game's own damage formula as already implemented in Python. Search `polybots_extra`, `arena_bot`,
  `tools/kevinz_bot` for damage/attack/defence/threat, and check a handful of positions against `engine_fast` outcomes.
- Read **only the learner's own view**, never fog.

**Built (CHANGELOG 120).** The recipe pays `unit_exposed` 0.2 per star of unit cost (a rider is 3 stars, so -0.6 a
turn) and `exposed_loss` 0.1 per star. In the smoke run, `unit_exposed` was about 13% of total reward.

Its reviewer flagged these risks. Watch them on W&B:
- **Disbanding dodges the penalty.** DISBAND is an extra action family. Once the agent has Free Spirit, disbanding an
  exposed rider (about 0.275 of shaping) pays better than keeping it (-0.6 a turn). Track DISBAND counts.
- **The penalty is charged on where units stand, not on whether the move was avoidable.** A warrior defending the
  capital against a Giant pays every turn, which pushes toward passive play.
- **If the run comes out passive** (fewer captures, lower win rate vs rush), lower `COACH_UNIT_EXPOSED` to 0.1, or
  charge only units that moved this turn (the bounce).
- `unit_exposed` and `exposed_loss` only fire when the policy itself picks END_TURN. Turns ended automatically skip
  them. This is minor.

The original spec follows for reference.

**Training term `unit_exposed`** (env `POLYVISION_COMBAT_REWARD_UNIT_EXPOSED`):
- At our END_TURN, pay `-w x unit_cost / 3` for each own unit whose tile's threat is at least its current HP.
- Exempt a unit that stands in or next to one of our cities under attack, or that is capturing.
- Add `POLYVISION_COMBAT_REWARD_EXPOSED_LOSS` (suggested 0.5 x cost) when a unit that **moved last turn** onto a
  threatened tile is killed. This is what punishes the bouncing.
- Log both terms per episode.
- Farming check: the term only ever subtracts, and the agent can always avoid it by staying put or retreating, so it
  cannot be farmed. Watch that it does not make the policy passive: the win reward of 60 dominates, and step 7 below
  checks this.

**Play-time filter** (built: CHANGELOG 122; measured, and it is NOT a win, see section 2):
- It masks moves that end a unit on a lethal tile for no gain (not a capture, not entering a village or city, not
  defending a city) before argmax in `PolicySeat`.
- In f3, filtering the candidates' imagined turns costs about 16-17 points of win rate. Do not do that. Only the
  real-move variant (`--unit-safety-real`) is still open.
- The training terms (UNIT_EXPOSED, EXPOSED_LOSS) are the real fix: the policy has to learn which pushes are worth
  a unit, and a hand rule cannot tell.

### 4.2 Economy: level cities, fruit tech before the second village

- **`POLYVISION_COMBAT_REWARD_HANGING_POPULATION` 0.1 → 1.0.**
  - This term already exists. It charges a city's leftover progress at END_TURN when it could have levelled.
  - Optional refinement: only charge cities where an affordable legal action would have completed the level.
- **Bug M6** (see `docs/b0-missing-features-handoff.md`, item M6): the base observation reads the running population total where the
  city's progress belongs.
  - Where: `arena_bot.py` about 378/385 and `polybots_env.py` about 591/598.
  - Fixing it changes what the checkpoint sees, so bump `VERSION_MARKER polybots_r124_v1 -> v2` and let `init_from`
    grow into it.
  - Do it in the same run if the bump is clean; otherwise defer and say so.
- **`organization_first`** (env `POLYVISION_COMBAT_REWARD_ORGANIZATION_FIRST`, suggested 1.0):
  - pay `+w` for researching Organization while we own at most 2 cities;
  - charge `-w` for a village capture while we own 2 or more cities, Organization is unowned, and we can afford it.
  - Put it next to `tech_order`.
- **Opening:** turn on `train_rider` for turns ≤ 3 (it exists but is not set in the recipe; suggested 0.5).
- **Optional:** a small penalty for harvesting a resource that does not complete a level-up when one that does is legal.
  Skip it if `hanging_population` alone fixes the harvesting.

### 4.3 Giants (needs the economy above)

- `POLYVISION_COMBAT_REWARD_GIANT` is 0.5 today. Raise it to 3 in the recipe. Keep it **potential-based** (owning a
  Giant, not training one), so disbanding and retraining pays nothing.
- Pair it with a city-level potential so the model builds the economy that affords Giants.
- Report Giants per game in the evaluation. The target is about 1 per game, as riders 4M gets.

### 4.4 Monuments (needs a contract bump). Built as CHANGELOG 121.

**Measured (diagnostic).**
- In champion self-play on dev seeds 1-100, 134 of 200 seat-games are offered a monument (median first offer:
  turn 14), and the champion builds one almost every time. Monuments cost 0 stars and give +3 population.
- In 40 games vs the champion, allfeat_1m's seat was offered one in 16, but it puts probability 0-0.02 on them,
  because it never trained with them.
- So turn it on: `POLYVISION_POLYBOTS_MONUMENTS=1`.
- If monument builds stay near zero after about 1M steps, add a small opt-in build reward (not implemented).
- Id mapping found from engine outputs, not rules.json: 27 Gate of Power (10 kills), 28 Park of Fortune (city level
  5), 29 Eye of God (all corners explored). 23-26 are almost never offered within 20 turns.
- Side finding: `tools/kevinz_bot/champion.py` `TASK_MONUMENT` may be off by one for Eye of God. Not changed.
- **Reviewer caveats:**
  - **`--teacher checkpoint:<old>` crashes at startup in a monuments warm start.** `anchor_kl._base_version` strips
    only the engine marker. None of the recipes uses a teacher; fix it if you add one.
  - **A monuments checkpoint cannot be loaded into a run without monuments** (`snap:` opponent, LEAGUE_GLOB). It fails
    loudly. Evaluate monuments checkpoints as the learner.
  - Old league snapshots in a monuments run have monument builds masked, but still see monument channels they never
    trained on. Their play degrades slightly; nothing crashes.
  - Ids 23-26 are inferred, not observed. If the table ever changes, bump `+monuments_v1`.

The original spec follows.


- Engine improvements 23-29 are the 7 monuments. `IMPROVEMENT_TO_BUILDING` has no entry for them, so
  `translate_moves` drops those Build rows.
- The catalog already has BUILD ids for all seven: `building_types` from the Types.java vocab, `SUPPORTED_BUILDINGS`
  indices 12-18 in `environment_contract.py`. `polybots_extra` already knows them.
- Map 23..29 to those ids behind `POLYVISION_POLYBOTS_MONUMENTS=1`, recorded in the checkpoint interface (for example
  a `+monuments_v1` suffix), and allow it as growable in `init_from`.
- **Never read rules.json** to work out which id is which. Use the engine's own outputs, or a fixed arbitrary order.
- First measure how often a monument is even offered within 20 turns on 11x11. If it is almost never, skip this.

### 4.5 Horizon (not in the recipe: run it as its own experiment, for example the Modal variant)

- Train with `POLYVISION_MAX_TURNS=30`.
  - The version string changes by itself.
  - `init_from` rescales the tick scalar and resets the critic. Keep a critic warm-up.
  - The `early_win`, timeout and turn_penalty totals scale with the horizon, so re-check the reward sizes.
- Evaluate with 30 turns as well.
- Tell Kevin the new horizon. The live bot clamps the turn to horizon-1 (`real_game_bot.py`), and he will update it.

### 4.6 Human imitation (small but valuable, Elo-weighted)

- Kevin's bot now saves every real-game state (private, mode 600, never to be committed or uploaded).
- `tools/human_replay.py` (Kevin's branch) recovers each human command by matching command bytes against the
  engine's legal moves. It maps them to policy slots and writes `kevinz_distill`-format shards with weight
  `clip(10**((elo-1500)/400), 0.25, 4) x (1 if that player won else 0.5)`, from the human seat's own view only.
- There is **almost no data yet** (about 8 real games a day). If Kevin sends shards, add a learner-side loss
  `--human-bc-coef 0.1` (decaying) next to the teacher CE in `ppo.py`. Otherwise skip it this round.

### 4.7 Opponents

- Keep the league as in 1M: champion argmax/sample, self snapshots, and rush as scripted.
- Add more champion **sample** games, and more opponents that attack early: rush, or a champion variant with a higher
  aggression temperature if one exists. Humans punish exposed units where the argmax champion often does not.

---

## 5. The run on Devin's M5 MacBook Air

**Setup**
- arm64: build `engine_fast` for this Mac. Use polybots-engine v0.2.0 plus **both** patches in `tools/engine_patches/`
  (export-import, scout-wire), built with `maturin build --release`. See that README.
- JDK 11 for the Tribes action catalog. KEVINZ_BOT_SRC needs the champion weights.
- **Never copy, commit or upload rules.json.**

**Mac settings**
- Plug in power, then run `caffeinate -dimsu` for the length of the run.
- Close heavy apps. The Air has no fan and will throttle under sustained load, so expect fewer steps per second than
  a desktop.

**Command** (from the repo root on `exp/kevin-coaching-v1`):
```bash
export KEVINZ_BOT_SRC=$HOME/repos/kevinz-bot/src
python tools/wandb_checkpoint.py --entity polyai-stanford --project polyAI download kevin_b0_allfeat_1m:latest --dest runs/play/allfeat_1m
# The recipe sources champion_polybots.env and takes allfeat_1m's interface (unit status, extra inputs, rules off,
# extra actions) from the checkpoint's sidecar. Do NOT re-export those lists: a different order is refused.
caffeinate -dimsu env RECIPE=cluster/combat_coach_v1.env \
  INIT_FROM=runs/play/allfeat_1m/model_checkpoint_1000000.cleanrl_model \
  POLYVISION_POLYBOTS_MONUMENTS=1 \
  EXP_NAME=devin_coach_v1 TOTAL_TIMESTEPS=3000000 NUM_ENVS=8 SAVE_EVERY=250000 CRITIC_WARMUP=100000 TRACK=1 \
  bash cluster/cloud/train.sh > logs/devin_coach_v1.log 2>&1 &
```
- Check the download path. The recipe defaults `INIT_FROM` to `runs/play/allfeat_1m/model_checkpoint_1000000.cleanrl_model`,
  so the checkpoint, its `.action_interface.json` and its `.privileged_critic.pt` must sit there together.
- `CRITIC_WARMUP=100000`: 100k steps of critic-only training first, because 1M's critic was fitted to the old reward.
- Re-running the same command resumes from the newest checkpoint.
- Weights are tuned with `COACH_*` variables, with no file edits (defaults: exposed 0.2, exposed_loss 0.1,
  organization 2, train_rider 0.5 for turns ≤3, wasted_harvest 0.5, city_level 1, hanging_population 1.0, giant 4).
- If monuments + init-from gives any trouble, drop `POLYVISION_POLYBOTS_MONUMENTS=1` and run monuments as the Modal
  variant instead.

**Before the long run**
1. A 2-minute smoke run with `NUM_ENVS=2`. Check that every new term is non-zero in the episode info and that nothing
   crashes.
2. A step-0 check. With all new terms off, the grown checkpoint must match 1M's logits (max |dlogit| about 1e-5, as
   for CHANGELOG 117).

**During the run**
- Use `NUM_ENVS` = performance cores + a few (start at 8). Raise it only if steps per second climb.
- Keep the anchor KL to the init checkpoint on, as in 1M's run, so it does not forget how to beat bots.
- Save every 250k steps and upload each save: `WANDB_UPLOAD=1`, or `tools/wandb_checkpoint.py upload`.

---

## 5b. Optional: the same run on Modal, in addition to the Mac

Modal is allowed **as well as** the local run, not instead of it. Use it for a second seed or a variant, for example
horizon 30 or monuments, while the Mac runs the main recipe. Budget: Devin's Modal account has about $30
(`docs/final-runs.md`), so cap each run's timeout and check spend in the Modal dashboard.

There is **no Modal app in the repo yet**, so you write a small one (`cluster/modal/train_app.py`). Here is what it
needs:

- **Image.** debian-slim with Python 3.11, JDK 11, the Rust toolchain and maturin, and `requirements`.
  - Build polybots-engine **v0.2.0 from its public repo**, plus both patches in `tools/engine_patches/`, inside the
    image. `cluster/cloud/bootstrap.sh` (lines 59-73) is the reference.
  - The engine package carries its own rules (`engine_fast.RULES == 124`), so **no rules file is ever needed**.
- **Code upload.** Add the repo with `add_local_dir`, ignoring `.git`, `.venv`, `runs`, `outputs`, `wandb` and
  **`rules*.json` / `GameLogicData*`**.
  - Never put a rules.json into an image, volume or mount.
  - Also upload `kevinz-bot/src` without its `weights/` and `rules*.json`.
  - Fetch the champion weights the way `docs/kevinz-bot.md` does.
- **Secrets.** W&B key as a Modal secret (`modal secret create wandb WANDB_API_KEY=...`). Never in code or logs.
- **Hardware.** CPU is what matters, because the env workers dominate.
  - Try `cpu=16, memory=32GiB` with no GPU first, and `NUM_ENVS=14`.
  - Add a cheap GPU (L4) only if a 2-minute benchmark shows the update step is the bottleneck.
  - Use the same speed flags as the cloud: `--async-update --trim-legal-padding --shm-privileged-obs`.
- **Run.**
  - Same env vars and command as section 5, with `EXP_NAME=devin_coach_v1_modal_s2` and a different seed.
  - `timeout` of at most 6 h per call.
  - Upload every save to W&B (`WANDB_UPLOAD=1`). Keep `runs/` on a Modal Volume so a restarted call can resume.
- **Evaluate** the Modal checkpoints the same way as section 6 (dev seeds only), on Modal or on the Mac.
- **When done,** stop the app and delete any Volume you no longer need.

## 6. How to judge it (dev seeds only)

Run on the same Mac (or on Modal) between saves, or at the end.

- **Seeds:** DEV 1-100 and DEV-2 5001-5100, both seats, argmax.
- **Opponents:** champion argmax, champion:sample, rush, plus f3 on the best save.
- **Pairing:** game by game against allfeat 1M (18.75 / 27.0 / 97.0).
- **Never use seeds 101-600, 1001-1360 or 20000-29999. Never the test pool.**

Extra metrics to add to the evaluation's summary:
- units lost per game, and **units lost within one turn of moving onto a threatened tile**;
- exposed units at END_TURN per turn;
- turn of Organization; cities by turn 10; city levels by turn 15;
- Giants per game; monuments built.

**Ship a save if all of these hold:**
- win rate vs champion argmax ≥ 1M's (within noise);
- exposed-unit losses down by at least 50%;
- rush ≥ 95%.

Record it in `docs/experiments.md` and CHANGELOG, and commit the evaluation folders (rules 3 and 4).

## 7. What to hand back to Kevin

- The W&B artifact name of the best save and the step it came from.
- The diagnostic table (vs 1M, paired) and the new metrics.
- Exact env vars and any contract-version change, so `tools/real_game_bot.py` loads it correctly (it reads the
  checkpoint's interface file).
- What you skipped and why.

Kevin's Claude will wire it into the live bot and the play-time unit-safety filter.
