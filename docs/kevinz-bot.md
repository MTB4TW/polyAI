# Playing kevinz917's superhuman-polytopia-bot

[kevinz917/superhuman-polytopia-bot](https://github.com/kevinz917/superhuman-polytopia-bot) (Apache-2.0) publishes
self-play PPO bots for Polytopia, their Rust engine and their weights. Its champion (519,267 parameters, trained
for 7.7B samples) reportedly beat the game's Crazy AI 48–0. This page covers how we play their bots against ours:
on their engine, with their own code and weights loaded at run time. It gives the first numbers, and how to train
an exploiter against a frozen champion.

All numbers here are **kevinz diagnostics**: fixed engine seeds on their engine, not the canonical Tribes validation
pool (CLAUDE.md rule 2).

## What is used, and from where

| What | Where it comes from | In this repository? |
|---|---|---|
| Their code (engine-rs, `polytopia_bot` package) | clone of commit `03b8dd2680e2fbff716e1a14d9857e951b87f0ea` at `~/repos/kevinz-bot/src` (`KEVINZ_BOT_SRC`) | no |
| Their weights | the clone's `weights/` (champion `final.npz` SHA-256 `90618f5a…4fc2c`, hero-1v1 `e6f4e197…934f`, plato `aced9e4e…9420`; their loader checks each hash) | **never**: do not commit them |
| Their virtualenv (JAX 0.11.2, their package, the engine wheel) | `~/repos/kevinz-bot/.venv` (`KEVINZ_BOT_PYTHON`) | no |
| Their engine as a Python extension | wheel built from `engine-rs/` with maturin, installed into their venv and into ours (it needs only numpy) | no |
| Our adapter | `tools/kevinz_bot/` (engine shim, client, server), `tools/evaluate_polybots.py --engine kevinz`, `pol_env/Tribes/py/polybots_env.py` | yes |
| The raw champion ported onto polybots-engine | `tools/kevinz_bot/champion.py` (needs only their weights file) | yes |

### Audit before running (2026-11-23)

I read the code before building or running anything.
- `engine-rs/` is pure game rules: no `std::net`, `std::process`, `std::fs` or `std::env`. Its dependencies are
  pyo3, numpy, serde, serde_json and rayon. It has no `build.rs`. The only `unsafe` is an AVX2 dispatch of the
  observation kernel.
- Their checkpoint loader (`rl/runner.load_checkpoint`) uses `np.load(allow_pickle=False)` and refuses a file
  whose SHA-256 does not match its `final.json`.
- Our server runs their code with `python -I`, in their own venv, from their clone's directory. It talks to us only
  through pipes carrying `.npz` frames without pickles. Training and engine-builder paths (Modal, CUDA) are not
  used.

### Setup (Mac, about 3 minutes)

```bash
git clone https://github.com/kevinz917/superhuman-polytopia-bot.git ~/repos/kevinz-bot/src
cd ~/repos/kevinz-bot && uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python "jax==0.11.2" "numpy>=2.1" "zstandard>=0.23" "maturin>=1.7,<2"
(cd src/engine-rs && PATH=$HOME/.cargo/bin:$PATH ../../.venv/bin/maturin build --release -i ../../.venv/bin/python -o ../../wheels)
uv pip install -p .venv/bin/python wheels/polytopia_engine_rs-*.whl && uv pip install -p .venv/bin/python --no-deps -e src
uv pip install -p /path/to/polyAI/.venv/bin/python wheels/polytopia_engine_rs-*.whl   # our side reads the engine too
```

Check it with `KEVINZ_RUN_SERVER_TESTS=1 .venv/bin/python -m unittest tools.tests.test_kevinz_bot`.

## Their bots

| | champion | hero-1v1 | plato | plato-t3 |
|---|---|---|---|---|
| Network | 2×64 residual CNN (normalized-v2), 519,267 params | 4×128 CNN, 1.97M | 6×128 hybrid conv + transformer, 3.21M | same, 3.24M |
| Trained on | research rules `bardur-1v1-v2`, played unchanged under 2.17.3 | the game's rules 2.17.3 | 2.17.3 | 2.17.3 |
| Board, maps | 14×14, their 10-type mix (15% classic) | 14×14, same mix | 14×14 classic | sizes 11 to 20, six real-generator map types |
| Tribes | Bardur vs Bardur | Bardur vs Bardur | Bardur vs Bardur | always Bardur, against all tribes |
| Fog-of-war value head (needed by their search) | **yes** | no | no | no |
| Peace | diplomacy legal | legal (by default) | legal in its last stage | legal |
| Works here | 11×11 and 14×14, raw and with search | 11×11 and 14×14, raw | **14×14 only** (its patch-2 tokenizer needs an even board) | no: released only as `plato.bin` for their WebAssembly runner |

**The champion is Bardur-only**, like every bot they publish: their engine implements only Bardur. Their CNNs are
board-size independent, so the champion runs on 11×11, but it never trained there.

### Their observation and actions

- **Observation:** the player's own fog-of-war view, packed by the engine (`kernels.rs observe`). It has 45 fields
  in sorted order, `(40 + 3) * n + 397 + 128` int16 values. Per-tile fields: terrain, structure, structure level,
  resource (crop, metal and starfish hidden until the tech is known), road, tile owner, capital, explored, unit
  type, owner, health, veteran, facing, and own-only unit and city fields. It also has 3 turns of enemy-unit
  history, techs, stars, turn, and relations. Their JAX code turns it into board planes (138 channels for the
  champion's observation version 1) and a global vector (`rl/observation.py`). Fog: an explored tile stays
  visible, and a cloak is hidden unless detected.
- **Actions:** a catalog of 17 families, each a (rows, columns) matrix for an `n = size²` board (`rl/actions.py`,
  version 2):
  - move (n,n), attack (n,n), train (n,128 unit), build (n,128 structure), research (1,128 tech), harvest (n,1)
  - forest (n,3: burn, clear, grow), city reward (n,9 reward id), capture/ruins/starfish (n,1)
  - recover/disembark (n,2), promote, disband, heal, destroy (n,1 each)
  - diplomacy (1,18: blocks of 6 per other seat), end turn, resign

  The head is autoregressive: family, then source tile, then target, each masked to legal entries. A turn is many
  sub-actions ending in end turn.
- **Ids** are the game's own (GameLogicData28): units, techs, structures, resources and city rewards (1 wall,
  2 park, 3 workshop, 4 explorer, 5 border growth, 6 giant, 7 resources, 8 population). These are the ids
  polybots-engine and the arena use, so `tools/arena_bot`'s tables apply unchanged.
- **Rules:** Steam 2.17.3, game version 123, data v28. They checked it against 27,785 recorded transitions; known
  differences are listed in their `docs/rules-alignment-2026-10-27.md`:
  - roads on unexplored tiles are refused
  - both seats get the +1 star difficulty handicap
  - dice differ
  - resignation is not modelled

  A game is won only by taking the opponent's last city. Losing the capital does not end it. Their harness caps
  games at 200 rounds.
- **Search** (`rl/search.py`, the settings their Studio serves): 16 candidate turns (the greedy one plus 15
  sampled). Each is scored over 64 sampled opponent replies with sequential halving, by the value head, on worlds
  sampled from the bot's own view (`determinize=True`). The plan is committed only up to the first move that
  reveals something new.

## The shared game: their engine, our policy through the arena translation (option b)

Options considered:
- **(a)** Their bots inside polybots-engine (rules 124).
- **(b)** Our policy inside their engine.
- **(c)** Their headless runner (`plato-t3/arena/play.py`). It serves only Plato T3, plays npz checkpoints against
  it on the WebAssembly engine, and has no seat for an outside policy.

We chose **(b)**:
1. **Their search needs their engine.** `TurnSearcher` steps engine-rs lanes for every candidate and reply. Under
   (a), "champion with search" would mean porting their search and belief sampler onto engine_fast, and no longer
   measuring their bot.
2. **No re-implementation of their observation.** Under (a) we would have to rewrite their 45-field encoder over
   engine_fast views and map their action catalog onto engine_fast moves. Any mistake would silently weaken the
   opponent we are trying to beat. Under (b) their policy sees exactly its own observation.
3. **The translation in the other direction already exists.** `tools/arena_bot.translate` turns an engine_fast-style
   view and its moves into our combat observation and legal actions, and `polybots_env.py` already trains on it.
   Their engine uses the same game ids, so a small shim that presents their game as an engine_fast `Batch`
   (`tools/kevinz_bot/engine.py`) is enough. Everything built for polybots-engine then runs on their engine:
   evaluator, training env, scripted bots and league.
4. **The rules are the same as 124 for us.** 123 and 124 share one data file, GameLogicData28 (see below), so a
   result on their engine carries over to polybots-engine and the arena.

Since 2026-12-01 the raw champion (no search) also runs under (a), for training on the exact rules against any
tribe: see "The champion on polybots-engine" below. The validation that (b) avoided is done there.

### Rules 123 vs 124

They share **the same rule data** (GameLogicData28). Kenzim/polytopia-sim maps game versions 120 to 124 to
`data/rules/v28.json`, and polybots-engine's `tools/extract_rules.py` notes one file, with one SHA-256, for 123 and
124. Unit stats, tech tree and costs, structures, city rewards and income are therefore identical. polybots-engine
and polytopia-sim also gate the following on version 124 in code:

| Change in 124 | Matters for Bardur vs Bardur? |
|---|---|
| Explode queues its command base first (Doomux, Segment, Bugegg, Boomchi) | no: Cymanti and Aquarion units only |
| A failed push when training onto an occupied tile adds an empty "Houdini" action | no gameplay change |
| Achievement bookkeeping (kill streaks, last violent action) | no |
| Nature's (the non-playing seat's) handicap 0 instead of 1, colour/name order | no effect in 1v1 |
| Cymanti/Elyrion naming (Algae → AlgaeSpawn) | no |

The differences that do matter are between **engines**, not rule versions:
- Their engine is Bardur only. polybots-engine and the arena have every tribe.
- Each engine has its own small list of known deviations from the game (theirs above).
- In the arena and polybots-engine's "might" mode, capturing the capital wins. Their engine plays domination: the
  last city decides.

Our 4M checkpoint was trained to win by capturing the capital within 20 turns. On their engine it must instead
take every city, and each side has up to 30 turns.

## How the pieces fit

```
our venv                                                  their venv (python -I, their clone as cwd)
---------------------------------------------------       ------------------------------------------------
tools/evaluate_polybots.py --engine kevinz                 tools/kevinz_bot/server.py
 or ppo.py + PolybotsCombat-v0                              load_checkpoint(final.npz)  (SHA-256 checked)
   EngineGame(tools.kevinz_bot.engine.Batch)                RustGames(size, 1)  <- import_(state)
     = polytopia_engine_rs.GameBatch (authoritative)        raw: network.sample argmax until end of turn
   our seat: arena_bot.translate -> WrapperEncoder          search: TurnSearcher(16 lanes, 64 replies,
             -> our checkpoint (torch)                               determinize).play_turn(state)
   their seat: KevinzSeat ---- export() as .npz ----->      -> [(family, source, target), ...]
               replays the turn's actions <-- .npz ------
```

- `tools/kevinz_bot/engine.py`: one game of their engine in engine_fast's API. The tile planes come from **their
  own fog-of-war view** (`observe`), plus the ruling-city plane, which is public. The moves are every legal catalog
  entry, as polybots-engine-style rows, plus `move_triples()`. Prices come from their rule table. Attack previews
  are computed by playing each attack on a copy of the game.
  - Limits: only map preset 1 (their port of the game's Drylands generator, "classic" in their code). Both seats
    are Bardur.
  - KEVINZ_BOT_MAX_ROUNDS sets the round cap (default 200, theirs).
- `tools/kevinz_bot/server.py`: runs only in their venv. It receives a full state, loads it into its own engine,
  and plays the mover's turn with their code.
  - Raw policy: it reads only `observe()`, the fog view.
  - Search: it plans on worlds sampled from the mover's view, as their Studio does.

  It returns the sub-actions, and our side replays them on the authoritative game. In every game so far the replay
  matched (`replans` = 0).
- `tools/kevinz_bot/client.py`: `KevinzClient` (one server per bot and board size) and `KevinzSeat` (hands out a
  planned turn move by move).

## Using it

Evaluate a checkpoint against the champion (each seed in both seats):

```bash
python tools/evaluate_polybots.py --engine kevinz --model-path runs/.../X.cleanrl_model \
    --opponents kevinz:champion kevinz:champion+search rush --seeds 50 --max-turns 30 --max-rounds 30
```

Their bot as the evaluated side (also 14×14): `--learner kevinz:champion+search --opponents rush --size 14`.
Specs:
- `kevinz:champion`, `kevinz:champion+search`, `kevinz:hero-1v1`, `kevinz:plato` (14×14 only)
- options: `:lanes=N:replies=N` (cheaper search), `:sample` (sample the raw policy instead of its argmax)

**Train an exploiter against the frozen champion** (fixed opponent):

```bash
POLYVISION_ENGINE=polybots POLYVISION_POLYBOTS_ENGINE_MODULE=tools.kevinz_bot.engine \
POLYVISION_POLYBOTS_OPPONENT=kevinz:champion POLYVISION_POLYBOTS_LEARNER_TRIBES=4 POLYVISION_POLYBOTS_OPPONENT_TRIBES=4 \
POLYVISION_POLYBOTS_SWAP_PROB=0.5 POLYVISION_PHASE=2 POLYVISION_COMBAT_MODE=1 POLYVISION_MAX_TURNS=20 \
python py_rl/cleanrl/cleanrl/ppo.py --init-from runs/.../combat_pcritic_t1_league_swap_4m.cleanrl_model \
    --network-arch spatial_resnet_composed --actor-mode legal_features --max-legal-actions 512 \
    --privileged-critic --gamma-per-turn --no-clip-vloss --old-logprob-recompute-tol 1e-4 ...
```

**Or mix it into the league** (as `POLYVISION_COMBAT_LEAGUE_SCRIPTED=polyfish` does on Tribes): add
`POLYVISION_COMBAT_LEAGUE=1 POLYVISION_COMBAT_LEAGUE_SCRIPTED=kevinz:champion` and
`POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB=0.25`. That share of games is played against the champion instead of a
snapshot. Those games are logged as `combat_end_raw_win_vs_kevinz` and `combat_league_opponent=kevinz:champion`,
and are not counted in the snapshots' PFSP statistics.

Notes for training:
- Checkpoints trained on their engine carry `+kevinz_r123_v1` in their environment version. The Tribes tools refuse
  them.
- Each env worker starts its own policy server, which takes about 300 MB and 5 s to load.
- Use the raw champion for training. Search costs about 1 s per champion turn on a Mac core, and 3 s with 4 jobs
  sharing the CPU.
- A 2,048-step smoke run (2 envs, `--init-from` the 4M checkpoint, opponent `kevinz:champion`) trained and saved a
  checkpoint at 12 steps/s while 4 evaluations ran beside it.
- The same run with the default `--old-logprob-recompute-tol 1e-5` stopped at the first update with a difference of
  6.6e-5. That is float noise between the batched and single forward passes, so use 1e-4.

## The champion on polybots-engine (`champion_polybots`)

Option (a) for the raw policy (2026-12-01): the champion, without search, plays a seat of a polybots-engine game,
so a learner of any tribe trains against it on the game's rules 124. `tools/kevinz_bot/champion.py` re-implements
in numpy, in the env worker's own process, what their policy needs: their observation, their feature encoder, their
network and their action catalog. Their search is not ported; for it, use their engine (`kevinz:champion+search`).

```bash
# a fixed opponent
POLYVISION_POLYBOTS_OPPONENT=champion_polybots
# or a share of the league's games
POLYVISION_COMBAT_LEAGUE=1 POLYVISION_COMBAT_LEAGUE_SCRIPTED=champion_polybots POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB=0.5
# evaluate a checkpoint against it (polybots diagnostic)
python tools/evaluate_polybots.py --model-path X.cleanrl_model --opponents champion_polybots rush --seeds 50
```

- **What it needs:** only the weights file, `$KEVINZ_BOT_SRC/weights/champion/final.npz`, or `KEVINZ_CHAMPION_WEIGHTS`.
  Its SHA-256 is checked against `final.json` and the champion's known hash; never commit it. No JAX, no policy
  server, no engine wheel.
- **Tribe:** the champion always plays Bardur (the env and the evaluator set it); the learner can be any tribe.
- **Logging:** games are logged like the other kevinz bots: `combat_end_raw_win_vs_kevinz`,
  `combat_league_opponent=champion_polybots`, `kevinz_policy` / `kevinz_unmapped_moves` / `kevinz_fallback` counts.
- **`:sample`** samples the policy instead of taking its argmax.

### Their observation and actions, exactly

The champion was trained at observation version 1. The fields of `kernels.rs observe` it reads (the history fields
and `unit_direction` of versions 2 and 3 are not read) are encoded by `rl/observation.encode_view` into 138 board
channels and 397 globals:
- **Board channels:** one-hots of terrain (0–7), resource (0–7), structure (35 ids) and unit type (46 ids). Then
  the owner, unit owner and capital, each as none / mine / theirs. Then 23 scalars:
  - explored, x, y, road, structure level / 10, health / 40, veteran, detect
  - six own-unit flags (moved, attacked, poisoned, frozen, boosted, invisible)
  - own unit kills / 10, home / n, passenger / 128
  - own city level, progress, population and production, each / 20; connected, riot
  
  Last, the own city's 9 reward counts / 10. Every board channel is zero on unexplored tiles.
- **Globals:** turn / 100, log(1 + stars) / 8, the seat (0 / 1), techs, monuments earned and buildings built
  (128 each), and the five relations (known, peace, embassies sent and received, peace offers) of the viewer and the
  other seat.

Their head is autoregressive:
1. a family (17 logits from the global vector)
2. a source tile (one logit per tile and family)
3. a target, from a query built from the source tile's features, the global vector and the family. Move and attack
   targets are keyed by tile features; the other families by a learned embedding of the parameter id.

Each step is a softmax over the legal entries only. The catalog (`rl/actions.py`, version 2) and how each
engine_fast move row maps onto it (`champion.row_to_triple`):

| Family (rows, columns) | engine_fast move |
|---|---|
| move (n, n), attack (n, n) | Move, Attack: source, target |
| summon (n, 128) | Train: target = the city, option = the unit; Upgrade (Raft into a Rammership, Scoutship or Bomber): source, option |
| build (n, 128) | Build: target, option = the game's improvement id, except the rows below |
| research (1, 128) | Research: option |
| harvest (n, 1) | Build of 7 fishing, 9 hunting or 15 harvest fruit |
| forest (n, 3) | Build of 11 burn forest (column 0), 10 clear forest (1), 14 grow forest (2) |
| reward (n, 9) | CityReward: target, option = the reward id |
| capture (n, 1) | Capture or ExamineRuins: source; Build of 46 starfishing: target |
| recover (n, 2) | Recover (column 0), Disembark (1) |
| promote, disband, heal, destroy (n, 1) | Promote, Disband, HealOthers: source; Destroy: target |
| diplomatic (1, 18) | BreakPeace (0), PeaceRequestResponse decline (1) and accept (2), EstablishEmbassy (3), PeaceTreaty (4); column 5 (their ability 22) has no engine_fast move |
| end (1, 1) | EndTurn |
| resign (1, 1) | none: their training never allowed it (`no_resign`), so Resign stays out, as does EndMatch |

`tools/arena_bot`'s ids are the game's, as are theirs. Every id in their rule table (35 structures, 46 units,
42 techs) has the same id in rules-124.json; names differ only by alias (Village = city, AltarOfPeace = monument1,
Strategy = shields, Raft = transportship, ...).

### Where engine_fast and their engine differ, and what the port does

Their engine plays rules 123 and polybots-engine 124. Both use one rule data file (GameLogicData28, see "Rules 123
vs 124"), so unit stats, costs, the tech tree and the city rewards are identical, and the 124-only changes concern
other tribes. What differs is what each engine's view shows:

| Their field | engine_fast | The port |
|---|---|---|
| terrain, owner, capital, road, structure, unit type / owner / veteran, explored, techs, stars, turn, own unit moved / attacked / kills / passenger | same meaning, same ids | copied (their home is tile + 1) |
| unit health | `ceil(hp)` | copied: health is whole HP in both engines (their float never had a fraction in 2,568 sampled states) |
| poisoned, frozen, boosted, invisible | `unit_effects` bits 1, 0, 2, 3 | decoded |
| structure level | cities only | city: level − 1 (theirs counts from 0); temples by age (1 + turns since built / 2, at most 5; age from the champion's memory); windmill, sawmill, forge: adjacent same-owner farms / lumber huts / mines; market: its neighbours' levels (at most 8); ruins and lighthouses 0; everything else 1 |
| resource | hidden under an improvement | farm → crop, mine → metal, otherwise the resource the champion last saw there; then their tech rule (crop without Organization / Farming / Construction, metal without Climbing / Mining / Smithery, starfish without Sailing / Navigation hidden) |
| detect | not shown | own units next to an enemy unit hidden from us (an invisible unit not at peace), from the other seat's view, which their `observe` reads from the true state |
| city rewards (9 counts) | walls, parks, super units | the champion's own choices, plus what a captured city shows: a workshop adds a star to `city_work`, a border growth widens the territory to radius 2, and resources is the wall's alternative |
| city production | not shown | level + parks + workshops (their economy.rs). `city_work` is that plus 1 in the owner's own capital, checked on 3,548 city observations |
| city riot | not shown | 0 (comes from infiltration) |
| monuments earned, buildings built | progression row | built monuments and completed tasks (task k unlocks monument k); temples from the champion's memory |
| embassies, peace offers | progression row; pending PeaceRequestResponse moves | read from those (attacks destroy embassies, so memory alone would be wrong) |

Rule and engine differences that touch its inputs or its games:
- **Win condition.** polybots-engine's might mode ends the game when a capital falls; their engine ends it when the
  last city falls. The champion never learned that its capital is decisive.
- **Other tribes.** The learner's units are mostly the shared ones. Ids outside their table (other tribes' units
  and buildings) get no one-hot, but their owner, health and so on still show.
- **Map generator.** The game's own Drylands generator, where their engine has a port of it.
- **Board size.** 11×11 here; the champion trained on 14×14, but its network is size-independent.
- **Engine deviations.** Each engine has its own small list of known deviations from the game (theirs:
  `docs/rules-alignment-2026-10-27.md`).

### Validation (`tools/kevinz_bot/validate_champion.py`)

Positions come from their engine, from 20 games (seeds 1–20) of the ported champion against itself (sampled, 10%
random moves), up to 1,500 decisions each: 24,502 positions in all. At each one, the engine_fast turn
polybots-engine's `view.rs` would show is emulated from their full state. `build_view` builds the champion's
observation from that turn, and it is compared with their own `observe()`. Results
(`outputs/kevinz_champion_port/validation_11x11.json`):
- **Catalog:** the engine_fast-format rows map back to exactly their legal entries at all 24,502 positions, one row
  each.
- **Network:** against their JAX network through their policy server's label op, on 6,125 positions and 415,769
  legal entries, the largest log-probability difference was 2.9e-5 (mean 1.2e-6). The argmax was the same at every
  position.
- **Fields:** 35 of the 40 fields the champion reads were identical at every position. The others differed in a
  share of positions:

  | Field | Positions differing | Why |
  |---|---|---|
  | resource | 9.2% | a hunt and a lumber hut in one enemy turn, or a ruin standing on a resource since the map was made |
  | structure level | 8.5% | an enemy windmill, sawmill or forge whose neighbours we have not explored; enemy temples (age counted from first sight) |
  | riot | 0.4% | no plane in engine_fast |
  | rewards, production | 0.03% | a city's level-up reward on offer at that moment |

  Features: board channels differed at 16% of positions (resource one-hots and structure level), the globals never.
- **Decisions:** the champion's argmax move was the same from the emulated view as from their own at **99.8%** of
  positions (24,459 of 24,502).
- **Real engine_fast:** the champion played polybots-engine games to the end against the rush bot (Oumaji). Its
  only unmapped moves were Resign and the EndMatch that confirms a win; that confirmation is the only time the
  fallback plays. It won 16 of 16.

### Results on polybots-engine (polybots diagnostics, not canonical)

Setup:
- 11×11 Drylands, map seeds 1–50, each in both seats, 30 turns each (as the kevinz diagnostics)
- our checkpoint plays its argmax as Bardur; the champion plays its argmax as Bardur

| Side | Opponent | W / L / T | Seat 1 / seat 2 wins | Folder | On their engine |
|---|---|---|---|---|---|
| riders 8M | champion_polybots | **1 / 98 / 1** | 1/50, 0/50 | `polybots_diag_riders8m_vs_champion_polybots_11` | 0 / 96 / 4 |
| riders 8M | rush | 99 / 0 / 1 | 50/50, 49/50 | same | 100 / 0 / 0 |
| d332k_sp | champion_polybots | **3 / 95 / 2** | 3/50, 0/50 | `polybots_diag_d332k_sp_vs_champion_polybots_11` | 9 / 72 / 19 |
| d332k_sp | rush | 100 / 0 / 0 | 50/50, 50/50 | same | 100 / 0 / 0 |

- **Riders:** the same as on their engine.
- **d332k_sp:** fewer wins (3 vs 9; about 1.8 standard errors, unpaired: the maps differ) and far fewer timeouts
  (2 vs 19). The likely cause is the win condition. On their engine d332k_sp often survived to the turn limit by
  holding one city; here, losing the capital ends the game. Its 9 wins there also took every champion city, which
  is harder than taking one capital, so the two numbers do not measure the same thing.
- **Not a gap from the port:** the decision agreement (99.8%) and the network check rule out a weaker champion
  from the port.

### Cost

On one Mac core, per champion decision: 0.6 ms in all.
- network 0.39 ms
- view 0.12 ms
- features 0.08 ms
- catalog 0.01 ms

Their JAX policy server cost 2.0 ms per decision on the same machine (0.57 ms inside JAX; the rest is the state
export, pipes and npz frames), plus a 300–400 MB process per env worker.

With the champion as the opponent, one env with random learner moves runs 409 learner steps/s (1,420 against rush;
the champion plays every turn in full). That is far above the trainer's own rate, so batching the champion or moving
it to PyTorch would not pay. A 3,072-step smoke run through `cluster/cloud/train.sh` with the recipe below ran at
170–330 SPS on 2 Mac envs, saved and reloaded checkpoints, and logged champion, snapshot and rush games.

### Launch recipe: the Oumaji learner against the ported champion

`cluster/cloud/recipes/champion_polybots.env`:
- learner Oumaji (`POLYVISION_POLYBOTS_LEARNER_TRIBES=10`)
- 50% of the games against the champion (argmax)
- of the rest, 20% rush and the others league snapshots (`LEAGUE_GLOB` plus the run's own checkpoints)
- the env's usual seat swap, might mode, 11×11 Drylands

On the VM, only the weights file is needed (at `~/kevinz-bot/src/weights/champion/` or `KEVINZ_CHAMPION_WEIGHTS`).
After `polybots_az_cpu_oumaji_s1` has finished:

```bash
RUN1=$(ls runs/PolybotsCombat-v0__polybots_az_cpu_oumaji_s1__1__*/polybots_az_cpu_oumaji_s1.cleanrl_model)
EXP_NAME=polybots_az_cpu_oumaji_vs_champion_s1 TOTAL_TIMESTEPS=... INIT_FROM="$RUN1" LEAGUE_GLOB="$RUN1" \
    CRITIC_WARMUP=0 SAVE_EVERY=1000000 SEED=1 WANDB_UPLOAD=1 RECIPE=cluster/cloud/recipes/champion_polybots.env \
    bash cluster/cloud/launch.sh start
```

- `CRITIC_WARMUP=0`: the run continues on the same engine and win condition, and keeps run 1's privileged critic.
- Evaluate with `--opponents champion_polybots rush` (add `--learner-tribe oumaji` once that option is merged).
  Pair against run 1's final with `--baseline`.

## Exploiter runs

`cluster/kevinz_exploiter.sh` trains a checkpoint against the frozen raw champion on their engine (Mac or Farmshare
CPU).
- **Init:** `--init-from` the starting checkpoint. The riders 8M has no saved privileged critic, so a fresh critic
  is fitted for the first `CRITIC_WARMUP` steps (20k) with the policy frozen.
- **Opponents:** `CHAMPION_PROB` (0.75) of the games are against the champion. The rest are league snapshots: the
  frozen starting checkpoint and the run's own snapshots, one every `SAVE_EVERY` steps, at most 6.
- **Game:** both seats (swap 0.5), 11×11 Drylands, Bardur mirror, 20 learner turns per game.
- **Reward:** the league recipe's combat reward, `cluster/combat_selfplay_v2.env`, the riders model's own. Their
  engine supplies the outcome, so a win means the opponent has no city left.
- **Wrapper settings:** unit status, extra actions and rules off are read from the checkpoint's version.

Mac:

```bash
# JDK 11 found under .runtime; rebuild the Java classes first (local/playground.py build)
INIT=runs/riders8m/riders_final_4m.cleanrl_model TOTAL=300000 NUM_ENVS=6 bash cluster/kevinz_exploiter.sh
```

**Farmshare (a longer run).** Devin submits the job. Their engine builds with a user-level Rust toolchain; JAX runs
on the CPU.

```bash
# once: their clone, venv and engine wheel, outside the repo
module load python/3.11 java/11
curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal && source ~/.cargo/env
git clone https://github.com/kevinz917/superhuman-polytopia-bot.git ~/kevinz-bot/src
cd ~/kevinz-bot/src && git checkout 03b8dd2680e2fbff716e1a14d9857e951b87f0ea
python3.11 -m venv ~/kevinz-bot/.venv
~/kevinz-bot/.venv/bin/pip install "jax==0.11.2" "numpy>=2.1" "zstandard>=0.23" "maturin>=1.7,<2"
(cd engine-rs && ~/kevinz-bot/.venv/bin/maturin build --release -i ~/kevinz-bot/.venv/bin/python -o ~/kevinz-bot/wheels)
~/kevinz-bot/.venv/bin/pip install ~/kevinz-bot/wheels/polytopia_engine_rs-*.whl && ~/kevinz-bot/.venv/bin/pip install --no-deps -e .
~/polyAI/.venv/bin/pip install ~/kevinz-bot/wheels/polytopia_engine_rs-*.whl     # the repo's venv reads the engine too
cd ~/polyAI && KEVINZ_BOT_SRC=~/kevinz-bot/src KEVINZ_BOT_PYTHON=~/kevinz-bot/.venv/bin/python KEVINZ_RUN_SERVER_TESTS=1     .venv/bin/python -m unittest tools.tests.test_kevinz_bot

# the run (16 CPUs: 14 envs, 2 learner threads; about 2-3x the Mac's rate); bring the checkpoint with tools/wandb_checkpoint.py
cd ~/polyAI && git checkout feat/kevinz-bot-opponent && .venv/bin/python local/playground.py build
sbatch --job-name=kevinz_exploiter --partition=normal --cpus-per-task=16 --mem=32G --time=24:00:00     --output=logs/%x-%j.out --error=logs/%x-%j.err --wrap "\
    module load java/11 python/3.11; export KEVINZ_BOT_SRC=~/kevinz-bot/src KEVINZ_BOT_PYTHON=~/kevinz-bot/.venv/bin/python; \
    INIT=runs/riders8m/riders_final_4m.cleanrl_model TOTAL=2000000 NUM_ENVS=14 SAVE_EVERY=200000 \
    EXP_NAME=kevinz_exploiter_riders8m_2m bash cluster/kevinz_exploiter.sh"
# then, per checkpoint (CPU job): paired against the starting point's folder
.venv/bin/python tools/evaluate_polybots.py --engine kevinz --seeds 50 --max-turns 30 --max-rounds 30 \
    --model-path runs/PolybotsCombat-v0__kevinz_exploiter_riders8m_2m__1__*/model_checkpoint_N.cleanrl_model \
    --opponents kevinz:champion rush kevinz:hero-1v1 --baseline outputs/evaluations/kevinz_diag_riders8m_vs_champion_raw_11
```

Each env worker runs its own policy server for the champion: one JAX process of about 300 MB, which takes 5 s to
start.

**First run (2026-11-23, Mac):**
- **Run:** riders 8M, 449k steps in 2h17 (55 steps/s with 6 envs). 75% champion, 25% the frozen start and own
  snapshots.
- **Champion:** **0 of 100 at every checkpoint** (75k to final, paired with the start: difference 0). It won 0 of
  5,612 training games against the champion. It also started dying sooner: 16.5 rounds at the start, 9 to 13 later.
- **Everything else got worse.** The final checkpoint beats rush 82% (the start: 100%, paired −18 ± 4 points). It
  scores 6 / 77 / 17 against its own starting point.
- **Reading:** with no win to learn from, the shaping terms alone pulled the policy away. Next attempts need a
  signal the learner can earn while losing, or an easier champion first (sampled), or more league games.
- **Records:** docs/experiments.md and `outputs/evaluations/kevinz_diag_exploiter450k_*`.
- **Two problems found on the way, both fixed:**
  - The old-logprob check needs a tolerance of 1e-3 here.
  - The engine marker must sit before the rules-off part of the version. Otherwise the run's own snapshots fail
    the league's compatibility check and are dropped silently.

## Results (kevinz diagnostics, not canonical)

Setup:
- Their engine, 11×11 or 14×14, their Drylands generator, Bardur mirror.
- Map seeds 1..N, each in both seats; the same seed is the same map for every opponent.
- Our 4M seat-swap league checkpoint (`combat_pcritic_t1_league_swap_4m`) plays its argmax. The champion plays its
  argmax, or the Studio search.
- Games end when a side has no city left, or after 30 turns each (40 on 14×14). A timeout is neither a win nor a
  loss.

Win / loss / timeout, from the first side's point of view. "Cap" is how often it held the other's capital at the
end. Folders are under `outputs/evaluations/`.

| Side | Opponent | Board | Games | W / L / T | Seat 1 / seat 2 wins | Mean rounds | Folder |
|---|---|---|---|---|---|---|---|
| **riders 8M** (Kevin) | champion, raw | 11×11 | 100 | **0 / 96 / 4** | 0/50, 0/50 | 16.5 | `kevinz_diag_riders8m_vs_champion_raw_11` |
| riders 8M | champion + search | 11×11 | 50 (seeds 1–25) | 0 / 50 / 0 | 0/25, 0/25 | 17.7 | `kevinz_diag_riders8m_vs_champion_search_11_s25` |
| riders 8M | hero-1v1, raw | 11×11 | 100 | 1 / 99 / 0 | 1/50, 0/50 | 15.3 | `kevinz_diag_riders8m_vs_champion_raw_11` |
| riders 8M | rush (scripted) | 11×11 | 100 | 100 / 0 / 0 | 50/50, 50/50 | 14.7 | `kevinz_diag_riders8m_vs_champion_raw_11` |
| 4M league (Devin) | champion, raw | 11×11 | 100 | **1 / 99 / 0** | 1/50, 0/50 | 13.6 | `kevinz_diag_league4m_vs_champion_raw_11` |
| 4M league | champion + search | 11×11 | 50 (seeds 1–25) | 0 / 50 / 0 | 0/25, 0/25 | 14.5 | `kevinz_diag_league4m_vs_champion_search_11` |
| 4M league | hero-1v1, raw | 11×11 | 100 | 1 / 99 / 0 | 1/50, 0/50 | 13.2 | `kevinz_diag_league4m_vs_hero1v1_raw_11` |
| 4M league | rush (scripted) | 11×11 | 100 | 90 / 4 / 6 | 45/50, 45/50 | 13.2 | `kevinz_diag_league4m_vs_champion_raw_11` |
| champion, raw | rush | 11×11 | 100 | 100 / 0 / 0 | 50/50, 50/50 | 12.4 | `kevinz_diag_champion_raw_vs_scripted_11` |
| champion, raw | random legal | 11×11 | 100 | 100 / 0 / 0 | 50/50, 50/50 | 9.9 | `kevinz_diag_champion_raw_vs_scripted_11` |
| champion, raw | rush | 14×14 | 100 | 100 / 0 / 0 | 50/50, 50/50 | 15.3 | `kevinz_diag_champion_raw_vs_scripted_14` |
| champion, raw | random legal | 14×14 | 100 | 100 / 0 / 0 | 50/50, 50/50 | 12.5 | `kevinz_diag_champion_raw_vs_scripted_14` |
| champion + search | rush | 11×11 | 50 (seeds 1–25) | 50 / 0 / 0 | 25/25, 25/25 | 13.4 | `kevinz_diag_champion_search_vs_rush_11_s25` |
| champion + search | rush | 14×14 | 50 (seeds 1–25) | 50 / 0 / 0 | 25/25, 25/25 | 17.0 | `kevinz_diag_champion_search_vs_rush_14_s25` |

The riders 8M rows were run from branch `feat/kevinz-bot-riders`: this branch plus `origin/feat/play-current-models`
(Kevin's unit status, extra actions and wrapper rules off; see "Running other interfaces"). The riders checkpoint is
`runs/riders8m/riders_final_4m.cleanrl_model`, from W&B artifact `league_us_wiki_norules_riders_4m-final`. Its file
says 4m: it is 4M riders steps on top of the no-rules 4M, 8M in total. Every game replayed the champion's planned turn
exactly (0 replans in every folder).

What this says:

- **Neither of our models is close.** Kevin's riders 8M, our strongest head to head on Tribes, wins 0 of 100
  against the raw champion and 1 of 100 against hero-1v1. The 4M league wins 1 of 100 against each. Both lose by
  elimination: they lose their capital in 96–99% of games, by round 13 to 17. With search, the champion has not
  dropped a game. Both of ours beat the rush bot (riders 100/100, 4M 90/100), so the bridge plays them sensibly.
- **The riders 8M lasts longer.** It survives about 3 rounds more than the 4M (16.5 vs 13.6) and reaches 4
  timeouts. This fits its longer games on Tribes, but it is not a win.
- **This is a lower bound for us, not a fair fight.** Our models play off their training distribution (see Caveats):
  other rules, a last-city win condition, and a 30-turn game. Even so, a 1% win rate leaves no room for that to
  explain the gap. The champion is off its distribution too (11×11), and still wins 99–100%.
- **The champion destroys our scripted bots** on both board sizes (400/400 raw, with search too), by round 10–15.
  The rush bot is no longer a useful yardstick at this level.
- **Next.**
  1. Train an exploiter of the riders 8M (or the 4M) against the frozen raw champion on their engine, mixed into
     the league (`POLYVISION_COMBAT_LEAGUE_SCRIPTED=kevinz:champion`). Measure with these same folders as baselines
     (`--baseline` gives the paired difference).
  2. Then do the same on 14×14, which needs a 14×14 network.

## What they found worked, and what did not (from their docs)

Elo is chained Bradley-Terry; +100 Elo ≈ 64%. Most comparisons are seat-paired, 256 to 512 games.

**Worked**
- **Omniscient (asymmetric) critic.** It sees both seats' full state; the policy stays fogged. Their largest single
  gain: +125 Elo after 1 h, the only one of 5 ablation arms to beat its parent, and 77% vs c3 after 6 h
  (`docs/c5-omni-long-2026-10-21.md`).
- **Turn-clock discounting.** γ and λ per game turn (0.99 / 0.95), not per sub-action. 1-h arms: 31.6% per decision
  vs 39.5% to 41.8% (`docs/c6-credit-readout-2026-10-21.md`).
- **Critic bootstrap at the round cap**, instead of scoring capped games as draws (the draw arm trailed and was
  stopped).
- **Pure self-play from random weights**, with no curriculum or teacher: 80% against itself, 20% against past
  snapshots. It passed the imitation-bootstrapped c3 after 2.3 h and ended at 92% vs c3 (+442).
- **One-turn search at play time**, with determinized hidden state: about +50 Elo on the champion, +83 to +104 on
  older bots. Champion with search vs OMNI c3 with search: 81%.
- **A fog-of-war value head fitted after training** (policy frozen, 1 h). This is what lets the from-scratch bots
  search.
- **Bigger network at equal samples, once the minibatch grows with it.** 4×128 with 16k minibatch: +26 Elo at 3B
  samples, about +50 at 6B. hero-1v1 beat the champion 68%.
- **Low-learning-rate polish** at the end (+41 Elo, confounded with more time). Their advice is never to warm-restart
  at full learning rate.
- **Carrying the parent's critic and optimizer into a continuation.** A fresh critic: −49 Elo.
- **Score-at-cap reward** (+1 to the side ahead on score at the cap). It was 2–3× more sample-efficient than
  loss-at-cap, and taught mid-game city growth.
- **On 18×18, omniscient critic plus turn clock together.** Only this combination beat the parent (62%).
- **Plato:** a 3.2M hybrid transformer from scratch (25.6B samples, $1,498): 89% vs hero-1v1 and 97% vs the champion
  with peace legal. A last peace curriculum stage was needed: separate peace / no-peace game sets, fixed
  non-colluding opponents, and a capped game counted as −1 for both.
- **Large batches** (262k samples per update, 16k minibatch) and a bf16 trunk with fp32 heads (1.66× faster).

**Did not work, or was abandoned**
- **UPGO:** +10 Elo [−33, 52]. It added little over GAE once the critic was omniscient.
- **Distilling search into the policy:** 23.4M labels, 7 students, all within ±3 Elo of the parent (87% of labels
  were within noise).
- **Deeper or wider search:** depth 2 +12 [−66, 94] at 1.75× compute; depth 3 −19. 64 replies vs 1: +72 on a weak
  policy, +16 on a strong one.
- **Search variants:** critic-only best-of-K, about 0. Distinct-first-action (Gumbel) root, −413.
- **Potential-based shaping:** −22 (it overbuilt units). The ±0.5 cap-score arm, and top-25% |A| filtering with EMA,
  were both neutral.
- **Unit-diversity KL and entropy bonuses:** worse.
- **Curriculum plus imitation of a scripted teacher** (league96 → c3). It looked good at first (64–0 vs the teacher),
  but 99% of recruits were warriors, the lineage kept its habits, and from-scratch runs passed it within hours.
- **The first pure-RL continuation:** it only learned to stop resigning, then its representation collapsed.
- **Global pooling in the trunk plus opponent-history observation** (farsight-v2): it tied the plain trunk per update
  at 2–3× the cost. Their reason: on 14×14 the convolutions already see most of the board, and the gap is macro
  play, not perception.
- **Hybrid attention trunk (lookout):** 0.31 vs farsight-v2 at equal samples, about 2.7× the learner cost.
- **Loss-at-cap from the start (bighero):** it plateaued with no mid-game city growth.
- **Training against frozen developer opponents (arm-c):** 57–39 vs its sparring partner, but only 4% vs the champion.
- **Big network on a short budget or small minibatch:** −85 Elo at a 4× smaller minibatch.
- **Bigger batch alone (65k):** no effect.
- **Peace learned by plain self-play:** it collapsed into mutual peace running out the clock. Plato trained without
  peace scored .33 vs hero-1v1 once peace was legal, and a Cloak exploiter beat it .87.
- **Transformer early:** worse per dollar than the CNN (.40 at $25 to $100).
- **The language-model line:** Qwen3.5-4B thinking won 2/30 games. Expert SFT of a 4B model reached 18/30 against a
  scripted bot.

What this suggests for us:
- **Exploiters against frozen bots lose to the real thing.** Their arm-c is the warning: 57–39 against its sparring
  partners, 4% against the champion. Keep the league in the mix (the `_SCRIPTED_PROB` share) rather than training on
  the champion alone.
- **Our privileged critic** is the same idea as their omniscient critic, their largest gain.
- **Their search is cheap to add** for any bot with a fog-view value head (about +50 Elo for theirs).
- **Their bots never saw a human game.** The human-games warm start (`feat/human-games-parser`) is something they did
  not try, but their imitation-bootstrapped c3 lost to from-scratch training.

## Running other interfaces (the riders 8M)

Kevin's riders 8M has a different interface from the 4M:
- observation 7,300 with `+unit_status_v1`
- 108,881 actions, with 9 extra action families
- 51 legal-action features with `+attack_outcome_v1`
- all wrapper rules switched off

All of it is computed in Python from the observation dict and the legal-action dicts. `tools/arena_bot.py` on main
(adapter v3) supplies all of it:
- `maxHP` on each unit
- the attack outcome (`attack_damage`, `attack_retaliation`, `attack_kills`, `attack_attacker_dies`), from the
  engine's attack preview
- the extra families. Their engine can express `BUILD_ROAD`, `DISBAND`, `HEAL_OTHERS`, `BURN_FOREST`, `DESTROY` and
  `MAKE_VETERAN`. It has no Bardur `CONVERT`, and no `DECLARE_WAR` or `SEND_STARS` in 1v1.

The shim emits burn forest as a Build of improvement 11 and puts a Destroy tile in `target`, as polybots-engine
does. `polybots_env.checkpoint_interface` / `use_checkpoint_interface` set `POLYVISION_UNIT_STATUS`,
`POLYVISION_COMBAT_EXTRA_ACTIONS` and `POLYVISION_COMBAT_RULES_OFF` from the checkpoint's version (the evaluator
through `start_tribes_wrapper(meta=...)`, `ppo.py` from `--init-from`). The wrapper code that reads them is on main,
so such checkpoints run from this branch after a Java rebuild (`local/playground.py build`, JDK 11).

The results above were produced on the integration branch `feat/kevinz-bot-riders`, before that code reached main.
That branch is not for a PR.

## Caveats

- **The champion plays off its training distribution on 11×11.** It trained on 14×14 boards across ten map types
  under the research rules. Its 11×11 numbers may understate it; 14×14 is its home.
- **Our checkpoint plays far off its training distribution here:**
  - different rules: the game's, not Tribes
  - a different win condition: last city, not capital
  - a 30-turn game where it trained on 20 (its encoder's turn horizon stays 20; the observation's turn feature
    passes 1)
  - Bardur vs Bardur
  - moves the arena translation cannot express are never offered to it (roads, monuments, forest actions,
    diplomacy, starfish)
- **Search and the fog.** The server receives the full true state. The raw policy reads only its fog view, and the
  search uses their determinized planner (worlds sampled from the bot's view). Their design says hidden state never
  reaches the search, but I have not audited `belief.py` line by line.
- **Results run before the engine marker was added** (all the folders above) record the encoder's environment version
  with `+polybots_r124_v1`. Their `config.json` also has `"engine": "kevinz"` and `engine_rules_version` 123.
