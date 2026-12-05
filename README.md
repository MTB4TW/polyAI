# PolyAI

PolyAI trains reinforcement-learning agents for *The Battle of Polytopia*. Our bot, **polyAI#7317**, plays real
1v1 games online as Oumaji on 11×11 Drylands maps. It is a PPO policy network with a turn search on top (f3).

PolyAI is a fork of [PolyVision](https://github.com/NeoLorenzo/PolyVision), developed by Kevin and Devin.
Attribution is at the [end of this file](#attribution-and-licensing).

- **The bot's games:** every finished online game, move by move, with its record by model:
  [docs/bot-games](https://github.com/MTB4TW/polyAI/tree/docs/bot-games/docs/bot-games). Opponents are shown as
  letters.
- **Experiment record:** [docs/experiments.md](docs/experiments.md).

## Play against the bot

### In the game (online)

1. In *The Battle of Polytopia* (Steam, iOS or Android), send a friend request to **polyAI#7317**. The bot accepts
   friend requests automatically.
2. Create a **persistent friends game** (not a Live game) and invite polyAI#7317 with these settings:
   - 2 players
   - 11×11 map, Drylands
   - Might game mode
   - Oumaji available (the bot always plays Oumaji)
3. The bot accepts within a few seconds while it is online. Start the game if it does not start by itself. The bot
   then plays its turns.

Expect a few seconds to a minute per turn: the search thinks before every move.

- **Game version:** you need the bot's game version (2.18.1). On another version the bot cannot read the game and
  makes no moves.
- **Map size:** use 11×11. The bot cannot read other map sizes and makes no moves in them.
- **Other settings:** other tribes, modes or more players are accepted, but the bot was not trained on them.
- **Resigning:** the bot never resigns.

### In your browser (local)

`tools/play_polybots.py` runs a local page where you play the policy on the real rules (polybots-engine). It needs
the [setup](#run-the-code) below, including polybots-engine and a checkpoint.

```bash
.venv/bin/python tools/wandb_checkpoint.py download \
    polyai-stanford/polyAI/devin_coach_v1_modal_s11_1500k:v0 --dest runs/play/coach_s11_1500k
.venv/bin/python tools/play_polybots.py \
    --model-path runs/play/coach_s11_1500k/model_checkpoint_1500000.cleanrl_model
```

Open http://127.0.0.1:8766.

- **Setup:** pick your seat, both tribes, a map seed and the agent's policy. The policies are `argmax` (as
  evaluated), `sample`, or `f3` search. f3 is slower and needs the [f3 extras](#f3-search-extras).
- **Playing:** click a unit or city, then a green tile, or pick from the list of legal moves.
- **After the game:** tick "Show the full board" to reveal it, or press "Watch replay". Each game is saved to
  `outputs/human_games_polybots/`.

## Run the code

### Setup (Mac or Linux)

You need Python 3.11+, JDK 11 (`javac` on `PATH`; on a Mac, a JDK unpacked in `.runtime/jdk-*` also works) and, for the real-rules
engine, Rust (`rustup`).

```bash
python3 -m venv .venv
.venv/bin/pip install -r local/requirements-mac.lock.txt    # Linux: cluster/requirements-linux.txt
.venv/bin/pip install wandb pytest
.venv/bin/python local/playground.py build                 # compiles the Java Tribes engine
.venv/bin/python local/playground.py check
.venv/bin/python local/playground.py smoke                 # a short training run
```

**polybots-engine (`engine_fast`, the real game rules).** The combat work and the bot use it:

```bash
git clone https://github.com/polybots-dev/polybots-engine ~/repos/polybots-engine-src
cd ~/repos/polybots-engine-src && git checkout v0.2.0
cd python && PATH="$HOME/.cargo/bin:$PATH" /path/to/polyAI/.venv/bin/pip install .
cd /path/to/polyAI
.venv/bin/python -c "import engine_fast as e; e.Batch(games=1); print(e.RULES, e.RULES_SHA256[:12])"   # 124 35588a5fe3de
```

More detail: [docs/polybots-engine.md](docs/polybots-engine.md).

#### f3 search extras

f3 (the play page's `f3` policy and the online bot's `--f3`) needs four more things:

- **Patched engine:** both patches in [tools/engine_patches/](tools/engine_patches/README.md), installed in
  `~/engine-fast-patched`. Run with `PYTHONPATH=~/engine-fast-patched`.
- **Champion weights** for the opponent's replies:
  `git clone https://github.com/kevinz917/superhuman-polytopia-bot ~/repos/kevinz-bot/src`, then
  `git -C ~/repos/kevinz-bot/src checkout 03b8dd2680e2fbff716e1a14d9857e951b87f0ea` (the audited commit,
  [docs/kevinz-bot.md](docs/kevinz-bot.md)). `KEVINZ_BOT_SRC` points at that clone (the default is
  `~/repos/kevinz-bot/src`).
- **Fog critic:**
  `wandb artifact get polyai-stanford/polyAI/fog_critic_oumaji_s1:v0 --root runs/init/b0/fog_critic_artifact`
  (or point `F3_FOG_CRITIC` at the file).
- **Privileged critic:** the checkpoint's `X.cleanrl_model.privileged_critic.pt` beside it. The W&B checkpoints
  include it.

### Tests

```bash
.venv/bin/python tools/run_core_ci_checks.py   # what CI runs
.venv/bin/python -m pytest pol_env/Tribes/py/tests tools/tests
```

### Checkpoints

Checkpoints are two files that stay together: `X.cleanrl_model` and `X.cleanrl_model.action_interface.json`. They
are shared through W&B (team `polyai-stanford`, project `polyAI`). Run `wandb login` once, then:

```bash
.venv/bin/python tools/wandb_checkpoint.py download polyai-stanford/polyAI/NAME:latest --dest runs/NAME
```

### Train

| What | Command |
|---|---|
| Phase 1 (economy) on Mac | `.venv/bin/python local/playground.py train --steps 500000` |
| Phase 1 on Farmshare (trains, then evaluates) | `cluster/run_experiment.sh NAME ARCH STEPS [SEED]` |
| Combat on polybots-engine (Farmshare) | `EXP_NAME=NAME [INIT_FROM=X.cleanrl_model] sbatch cluster/train_polybots_combat.sbatch` |
| Combat on one cloud GPU VM | `bash cluster/cloud/bootstrap.sh`, then `EXP_NAME=NAME TOTAL_TIMESTEPS=N bash cluster/cloud/launch.sh start` ([docs/azure.md](docs/azure.md)) |

Training and full evaluations take minutes to hours. Run them in the background or as SLURM jobs. Farmshare setup:
[cluster/FARMSHARE-GUIDE.md](cluster/FARMSHARE-GUIDE.md).

### Evaluate

```bash
# Phase 1, canonical: 250 validation maps, all 4 policies
.venv/bin/python tools/evaluate_phase1.py --model-path X.cleanrl_model --pool validation --suite full \
    --repeats-per-map 5 --seed 42
.venv/bin/python tools/compare_evals.py BASELINE_DIR CANDIDATE_DIR

# Combat on polybots-engine (a diagnostic, never canonical)
.venv/bin/python tools/evaluate_polybots.py --model-path X.cleanrl_model --learner-tribe oumaji \
    --opponents rush heuristic
```

### Run the online bot (operators)

The bot needs:

- **A Steam account of its own** with "bot" in its name or profile. It must own the game and have it installed on
  this machine (the game need not be running). Steam must be logged in to it.
- **[polybots-client](https://github.com/polybots-dev/polybots-client),** installed with
  `.venv/bin/pip install <clone of polybots-client>`.
- **The [f3 extras](#f3-search-extras)** above.

Then:

```bash
PYTHONPATH=~/engine-fast-patched KEVINZ_BOT_SRC=~/repos/kevinz-bot/src \
    .venv/bin/python tools/real_game_bot.py --name 'polyAI#7317' --f3 \
    --model-path runs/play/coach_s11_1500k/model_checkpoint_1500000.cleanrl_model
```

- `--name` must match the account's in-game name exactly. Otherwise the client reconnects every 30 s.
- `--semantic-version` (default `2.18.1.16768`) must match the game's About screen. A game update stops the bot
  until the engine and this flag are updated.
- `--dry-run` prints each move instead of sending it.
- The bot logs every game to `~/.local/state/polyai-bot/games.jsonl` and writes a live `dashboard.html` next to it.
- Everything in that folder is private: it holds opponents' usernames and saved game states. Never commit or share
  it.

## Repository layout

| Path | Contents |
|---|---|
| `pol_env/Tribes/src/` | Java Tribes engine (Phase 1 and the original combat work) |
| `pol_env/Tribes/py/` | Gymnasium wrappers: Tribes (`register_env.py`) and polybots-engine (`polybots_env.py`) |
| `py_rl/cleanrl/cleanrl/` | PPO trainer (`ppo.py`) and networks |
| `tools/` | Evaluators, the turn search, the online bot, the play page, W&B helpers, tests |
| `cluster/` | Farmshare SLURM jobs, cloud VM scripts and training settings (`*.env`) |
| `local/` | Mac playground |
| `outputs/` | Committed evaluation folders and experiment records |
| `docs/` | Documentation |

## Contributing

Read [CLAUDE.md](CLAUDE.md) first. The short version:

- Decide on the validation pool only. Never evaluate the test pool unless a person asks.
- A Phase 1 result counts only if it is canonical (250 validation maps, 4 policies, 5 repeats, seed 42). Label
  anything smaller as a diagnostic.
- Record every trained model in [docs/experiments.md](docs/experiments.md).
- Add a [CHANGELOG.md](CHANGELOG.md) entry for any change to the environment, reward, observation, actions, network
  or training loop.
- Never commit `runs/`, weights, `wandb/` or `.venv`.
- Never commit, upload or share the game's rule data (`rules.json`, which belongs to Midjiwan).
- Work on a branch and open a pull request for the other person to review.

More documentation: [polybots-engine](docs/polybots-engine.md), [cloud VM](docs/azure.md),
[evaluation](docs/evaluation.md), [rules parity](docs/rules-parity.md), [architecture](docs/architecture.md),
[troubleshooting](docs/troubleshooting.md).

## Attribution and licensing

PolyAI is a fork of [NeoLorenzo/PolyVision](https://github.com/NeoLorenzo/PolyVision), which began as a fork of
[ClaireBookworm/polytopia_rl](https://github.com/ClaireBookworm/polytopia_rl).

- **Engines:** the Java engine is the Tribes framework (Perez-Liebana et al., 2020). The real-rules engine is
  [polybots-engine](https://github.com/polybots-dev/polybots-engine).
- **Opponent and reply model:** the champion bot used in search comes from
  [kevinz917/superhuman-polytopia-bot](https://github.com/kevinz917/superhuman-polytopia-bot) (Apache-2.0).
- **Upstream results:** results marked "PolyVision upstream" in `docs/experiments.md` are PolyVision's, not ours.

PolyAI, like PolyVision, does **not currently have a repository-wide open-source license**. The upstream
`ClaireBookworm/polytopia_rl` repository has no root license, and this repository contains substantial code derived
from it, so the codebase cannot be relicensed as a whole until that is resolved.

Some components are licensed separately:

- **RL code:** [`py_rl/cleanrl`](py_rl/cleanrl/) contains code derived from [CleanRL](https://github.com/vwxyzjn/cleanrl)
  and keeps its notices in [`py_rl/cleanrl/LICENSE`](py_rl/cleanrl/LICENSE).
- **Vendored components:** vendored and third-party components keep their own licenses.
- **Game assets:** third-party game assets and trademarks are not relicensed.

*The Battle of Polytopia* and related names, assets, and intellectual property belong to their respective rights
holders. PolyAI is an independent research project and is not affiliated with or endorsed by Midjiwan AB.
