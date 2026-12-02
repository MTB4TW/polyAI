# Distilling kevinz917's champion into our combat policy

**The starting strength of these checkpoints comes from kevinz917's models**, not from our training.
[kevinz917/superhuman-polytopia-bot](https://github.com/kevinz917/superhuman-polytopia-bot) (Apache-2.0) published
self-play PPO bots for Polytopia. Their champion (519,267 parameters, 7.7B training samples) beats our best RL
checkpoints 99–100% of the time on their engine (docs/kevinz-bot.md). Matching it by self-play would cost far more
than our compute budget. Distilling it gives a strong starting policy for a few CPU-hours, and RL plus search
afterwards is how we might go beyond it. Their code and weights are read from a local clone at run time and never
committed (THIRD_PARTY_NOTICES.md).

All results here are **kevinz diagnostics**: fixed engine seeds on their engine (rules 123, Bardur mirror, 11×11
Drylands, win = last city), not the canonical Tribes validation pool (CLAUDE.md rule 2).

## Pipeline

```
their engine (tools/kevinz_bot.engine)            their venv (tools/kevinz_bot/server.py, op "label")
  game state ── export ──────────────────────────>  p(f) p(s|f) p(t|f,s) for EVERY legal catalog entry, value
  our obs + legal actions (arena_bot.translate,  <──  log-probabilities + value
   Tribes wrapper encode, the 4M interface)
  each legal action = one catalog entry (its move row)  ->  teacher distribution over our legal slots
        │
        ▼ shards (.npz, runs/distill_data/, never in git)
tools/kevinz_distill/train.py: CE to the teacher's distribution, critic on teacher value + outcome
        │
        ▼ X.cleanrl_model (+ sidecar, + distilled privileged critic)
cluster/kevinz_distill_rl.sh: PPO from X, KL(X || policy) annealed, opponents = champion + league
```

### 1. Teacher labels over our legal moves

- Their head is autoregressive: family, then source tile, then target, each a softmax over the legal entries at
  that level. The server's `label` op encodes the position once (`network.trunk`), then computes:
  - the family logits and the per-tile source logits once;
  - the target logits of every legal (family, source) pair, in one vmapped call padded to a power of two.

  log p(move) = log p(f) + log p(s | f) + log p(t | f, s) for every legal entry of their catalog.
- Checked (`tools/tests/test_kevinz_bot.py`, opt-in server test): the probabilities sum to 1, and the sequential
  argmax of them is the move their deterministic policy plays (50 of 50 positions).
- Each of our legal actions was translated from one move row of the engine shim, and each row is one catalog entry
  (`move_triples`). The teacher's probability of our slot is the probability of that entry. Mass on rows no slot
  plays (a kind we cannot express, or a move the 4M wrapper hides) is counted as **unexpressed**.
- Value: the champion's value head, the side to move, about −1..1, fitted on the fog-of-war view. It reads the
  same view as the policy.

**Teacher mass we cannot express** (4M interface `combat_v5_scaled_scalars_horizon_20`, 436k self-play positions):

| | mass |
|---|---:|
| mean per position | **5.5%** |
| positions with ≥ 10% unexpressed | 11.5% |
| teacher moves played that we cannot express | 5.4% |
| by kind: ClearForest | 2.0% |
| Promote (make veteran) | 0.67% |
| Research (techs the adapter does not map, e.g. Diplomacy) | 0.66% |
| Build (buildings outside our catalog) | 0.61% |
| BreakPeace / diplomacy | 0.44% |
| CityReward | 0.28% |
| Capture (village captures the wrapper defers with < 2 cities) | 0.26% |
| Move | 0.22% |
| GrowForest, Train, Destroy, Disband, Attack, ... | < 0.15% each |

On positions the student visits (DAgger, below), the unexpressed mass is higher, **10–13%**.
Kevin's extra-actions interface (`feat/kevinz-bot-riders`: make veteran, disband, burn forest, destroy, ...)
would recover part of this. Clear forest is in no interface yet.

### 2. Data

`tools/kevinz_distill/generate.py` plays one game per call of `play_game` on their engine, each side up to 30 of
its own turns (round cap 60), and records every decision. Each shard row holds:
- our observation and the privileged (merged-view) observation
- our legal slots, with their ids and features
- the teacher's probability of each slot, the unexpressed mass, and the teacher's value
- the seat, and the outcome (+1 / −1 / 0 undecided)

Modes:
- `selfplay`: the champion plays both seats, greedy (their raw policy) in half the games, sampled at temperature
  1 in the rest.
- `student`: a checkpoint plays one seat (alternating), the champion the other; `--beta` mixes in the teacher's
  moves (DAgger).

Seeds start at 1,000,000 (the evaluator uses 1..N).

| Data | Games | Positions | Speed (Mac, 4 workers, CPU shared with other jobs) | Outcomes |
|---|---:|---:|---|---|
| `runs/distill_data/selfplay` | 600 | 436,356 | 225 positions/s total (60–150 per worker, ~10 ms of it the teacher label) | seat 1 won 139, seat 2 109, undecided after 30 turns 352 |
| `runs/distill_data/dagger1` (stopped early) | ~100 | ~96k | 23 positions/s per worker (the student's forward pass on a loaded CPU) | — |

Storage is about 650 bytes per position compressed (observations are 3% non-zero), so 436k positions take 275 MB.

**14×14 is not possible** with our network: the observation and action catalog are 11×11. Data and evaluation are
11×11 only.

### 3. Distillation

`tools/kevinz_distill/train.py`:
- **Policy loss:** cross-entropy of our policy against the teacher's distribution renormalised over the slots we
  can express. Each position is weighted by the expressed mass, and positions under 20% expressed are dropped.
- **Value loss:** the actor's own critic head and a privileged critic, both regressed on
  0.5 × teacher value + 0.5 × outcome (scale −1..1).
- The privileged critic is saved as `X.cleanrl_model.privileged_critic.pt`, so RL starts with a fitted critic
  rather than a fresh one (the fresh-critic problem of the riders fine-tune and the exploiter).
- Held out: 5% of the games.
- AdamW, lr 1e-3 with cosine decay, batch 256, on the Mac GPU (MPS, ~700 samples/s for either size; the CPU did
  133 samples/s).

| Student | Arch | Params | Epochs | Held-out KL(teacher ‖ ours) | Top-1 agreement | Value MSE (actor / privileged) | Checkpoint |
|---|---|---:|---:|---:|---:|---|---|
| `d332k_sp` | `spatial_resnet_composed` (the 4M's network) | 331,682 | 3.5 | 0.292 | 52.4% | 0.071 / 0.091 | `runs/distill/final/d332k_sp.cleanrl_model` |
| `dwide_sp` | `spatial_resnet_composed_wide` (new, CHANGELOG 109) | 2,064,226 | 2.5 | 0.290 | 52.1% | 0.094 / 0.097 | `runs/distill/final/dwide_sp.cleanrl_model` |

Both were stopped before their planned 6 epochs, to hand off to RL sooner. **Capacity made no difference**:
held-out KL reached about 0.29 by epoch 2 for both and stayed there.

The likely limit is the interface, not the network:
- our observation is a lossy translation of theirs (no unit facing, no 3-turn enemy history, different city fields)
- our action scorer works per slot from hand-made features

Top-1 agreement of 52% is against a teacher whose own top move has 38% probability on average. The teacher's
entropy is about 2.0 nats, so a CE of 2.33 is close to it. Held-out value sign accuracy (58%) matches the
teacher's own value (60%) on those games, which are mostly undecided.

### 4. DAgger

Round 1 was started with `dwide_sp` at epoch 2 as the student (β = 0), 2 workers argmax and 2 sampled. It was
**stopped at about 100 games** to hand off to RL sooner. Its shards are in `runs/distill_data/dagger1`, and
`train.py --data runs/distill_data/selfplay runs/distill_data/dagger1 --init-from runs/distill/final/d332k_sp.cleanrl_model`
is the next step. Not done yet: retraining on it, and a second round.

## Evaluation (kevinz diagnostic, not canonical)

Map seeds 1–50 in both seats, 30 turns per side, argmax. Paired with
`kevinz_diag_riders8m_vs_champion_raw_11` (`--baseline`), the riders 8M on the same games.

| Checkpoint | vs raw champion W / L / T | Paired Δ vs riders 8M | Paired Δ vs 4M league | vs rush W / L / T | Evaluation |
|---|---|---|---|---|---|
| riders 8M (RL, reference) | 0 / 96 / 4 | — | — | 100 / 0 / 0 | `kevinz_diag_riders8m_vs_champion_raw_11` |
| 4M league (RL) | 1 / 99 / 0 | — | — | 90 / 4 / 6 | `kevinz_diag_league4m_vs_champion_raw_11` |
| **`d332k_sp`** (distilled, 332k) | **9 / 72 / 19** (seat 1: 12%, seat 2: 6%) | **+9.0 ± 2.9** (9 games gained, 0 lost) | +8.0 ± 2.7 (8 / 0) | 100 / 0 / 0 | `kevinz_diag_distill_d332k_sp_vs_champion_raw_11` |
| `dwide_sp` (distilled, 2.06M) | 9 / 76 / 15 (8%, 10%) | +9.0 ± 2.9 (9 / 0) | +8.0 ± 3.1 (9 / 1) | 99 / 0 / 1 | `kevinz_diag_distill_dwide_sp_vs_champion_raw_11` |

The hero-1v1 games were dropped, to hand off to RL sooner: the folders hold only the champion and rush games.
`paired.json` holds both pairings.

What this means:
- The distilled students are the first of our checkpoints to beat the champion at all with some regularity:
  9% against 0–1%.
- They still lose about three in four games. Distillation got the starting point closer, but it is far from
  teacher strength: the champion against itself wins about half.
- The student plays ~520 decisions per game against the champion, against ~270 for the 4M league, so games last
  longer. 15–19% reach the 30-turn limit.
- The two sizes are indistinguishable (same 9 wins). **Use `d332k_sp` for RL**: it is the cheaper network, and
  the 4M interface's network, so the league's existing snapshots play against it unchanged.

**Expect weakness outside Bardur.** The teacher only ever played Bardur against Bardur, on their engine (last-city
win). The students saw nothing else.

**polybots-engine** (rules 124, Bardur against Imperius / Xin-xi / Oumaji, capital win, 20 turns; seeds 1–100 in
both seats; polybots diagnostic). Paired with `polybots_diag_riders8m_scripted_20261123`:

| | `d332k_sp` | riders 8M | Paired Δ |
|---|---:|---:|---|
| rush | 0.93 (0 losses, 7% timeouts) | 0.90 | +3.0 ± 2.5 (16 games gained, 10 lost): not significant |
| heuristic | 1.00 | 1.00 | 0 |
| random | 1.00 | 0.995 | +0.5 ± 0.5 |

Folder: `outputs/evaluations/polybots_diag_distill_d332k_sp_scripted_20261130`. Against rush by opponent tribe:
Imperius 67/68, Xin-xi 60/66, Oumaji 59/66.
- Off Bardur and on the real rules, the student is at least as good as riders 8M, but not clearly better: the
  distilled strength mostly shows against the champion.
- A direct head-to-head with riders is not possible: both evaluators refuse checkpoints of different interfaces.

The distilled checkpoint starts a polybots-engine run as it is (`cluster/cloud/train.sh` with `INIT_FROM`, checked on
main). Its environment version maps from `+kevinz_r123_v1` to `+polybots_r124_v1`, and its privileged critic is
loaded.
- Caveat: the critic was fitted on outcome-scale values (about −1..1), while train.sh's shaped reward gives
  returns of std ~3. PopArt rescales, but a short `CRITIC_WARMUP` (100–200k) is the safer setting.

## Hand-off to RL

`cluster/kevinz_distill_rl.sh` (smoke-tested on the Mac: 1,024 steps, 2 envs):
- **Start:** `--init-from X` (policy) and X's distilled privileged critic (loaded; its value-normalisation
  statistics start at mean 0, std 1).
- **Anchor:** `--teacher checkpoint:X --teacher-coef 1.0 --teacher-decay-frac 0.5` adds coef(t) × KL(X ‖ policy)
  over the legal slots to the PPO loss, decaying to 0 over half of training (`anchor_kl.py`).
  - It runs in the learner only, one forward pass of X without gradients per minibatch, so it costs no env time
    and works on any engine and device.
  - It is a KL to the distilled student rather than to the live champion. That keeps env workers free of the
    ~6–10 ms teacher label per step, and works on polybots-engine too, where the champion cannot run.
- **Opponents:** the raw champion in 50% of games, the rest league snapshots: X frozen plus the run's own
  snapshots every 100k. Both seats.
- **Reward:** `REWARD=outcome` (default) is +1 win, −1 loss, nothing else, the scale the critic was fitted on.
  - Outcome-only from scratch failed before (`combat_pcritic_outcome_2m`), but this run starts from a policy that
    already wins some games, so the outcome pays.
  - `REWARD=shaped` keeps the league recipe's shaped reward. With it, set `CRITIC_WARMUP`, because the critic's
    scale is then wrong.
- **Lower lr:** lr 1e-4, 4 epochs, entropy 0.005, target KL 0.02.

```bash
INIT=runs/init/d332k_sp.cleanrl_model TOTAL=2000000 NUM_ENVS=8 bash cluster/kevinz_distill_rl.sh
```

On the GPU/Azure path:
- The anchor KL (`--teacher checkpoint:PATH`) is in main's ppo.py (PR #46, CHANGELOG 108). It works with
  `--async-update`, `--trim-legal-padding` and `--update-precision`, and refuses an anchor whose interface differs
  from the run's.
- Polybots-engine runs (`cluster/cloud/train.sh`, docs/final-runs.md) take the checkpoint as `INIT_FROM`, and add
  the anchor with `EXTRA_PPO_ARGS="--teacher checkpoint:$INIT_FROM --teacher-coef 1.0 --teacher-decay-frac 0.5"`.
- The champion only runs on their engine, so as an opponent it needs this script (or the league's
  `POLYVISION_COMBAT_LEAGUE_SCRIPTED`). Each env worker then runs one champion server (~300 MB, CPU).

**Shared checkpoint:** W&B `polyai-stanford/polyAI/distill_d332k_sp:v0` (model, sidecar, privileged critic; model
SHA-256 `acef01a7…4a877`):
`python tools/wandb_checkpoint.py --entity polyai-stanford download distill_d332k_sp:latest --dest runs/init`.

## The riders 8M interface, on Farmshare (Kevin, 2026-12-01; Bardur, superseded by the Oumaji section)

The students above use the 4M interface, which cannot express 5.5% of the teacher's mass (10–13% on DAgger
positions). The riders 8M interface (unit status, attack outcomes, extra actions, wrapper rules off; see
docs/kevinz-bot.md, "Running other interfaces") expresses most of it. With adapter v5 (CHANGELOG 111), the kevinz
engine's clear and grow forest moves map too.

**Unexpressed mass with the riders interface** (smoke runs, 4 self-play games, 3,246 positions; a diagnostic):

| | 4M interface (436k positions, above) | riders interface + adapter v5 |
|---|---:|---:|
| mean per position | 5.5% | **0.8–0.9%** |
| what is left | ClearForest, Promote, Research, Build, ... | Build (buildings outside our catalog) ~0.6%, Research ~0.25%, diplomacy < 0.01% |

**Running it on Farmshare** (free CPUs; their clone and venv at `~/kevinz-bot`, built as in docs/kevinz-bot.md with
`~/.cargo/bin` first on `PATH`, since the system cargo 1.75 cannot read their lock file):

```bash
# data: one worker per array task, 100 games each (worker ids 100+ keep the seeds apart from the Mac data)
INTERFACE=runs/init/riders_final_4m.cleanrl_model OUT=runs/distill_data/riders_selfplay GAMES=100 \
    sbatch -A operator --array=100-131 cluster/kevinz_distill_generate.sbatch
# training on one GPU (INIT_FROM optional, same architecture)
DATA=runs/distill_data/riders_selfplay INTERFACE=runs/init/riders_final_4m.cleanrl_model OUT=runs/distill/riders_sp \
    INIT_FROM=runs/init/riders_final_4m.cleanrl_model sbatch -A operator cluster/kevinz_distill_train.sbatch
# kevinz diagnostic of a path or a W&B artifact, 200 seeds by default
MODEL_PATH=runs/distill/riders_sp.cleanrl_model EVAL_ID=kevinz_diag_distill_riders_sp_vs_champion_raw_11_s200 \
    sbatch -A operator cluster/kevinz_eval.sbatch
```

- Speed on a Farmshare login node: about 30 positions/s per worker, with 20–22 ms of it the teacher's label (10 ms
  on the Mac). About 570 bytes per position on disk.
- `-A operator` is needed since 2026-12-01: submissions without an account are refused.
- Two fixes were needed before any of this ran:
  - `generate.py` called `polybots_env.checkpoint_wrapper_settings`, which main does not have (it is
    `checkpoint_interface`), so every `generate.py` run failed at start;
  - `train.py` applied only the rules, not the interface, before building the network, so only default-interface
    data could be trained.

  Both have tests in `tools/tests/test_kevinz_distill.py`.

**Superseded on 2026-12-01.** Our polybots runs train as Oumaji on polybots-engine (rules 124), not as Bardur on
kevinz917's engine, so this Bardur data was the wrong target. The two Bardur students and their evaluations were
cancelled before they ran (jobs 2050045, 2050046, 2050207, 2050208). The data (`runs/distill_data/riders_selfplay`,
3,200 games, 2,312,412 positions, 0.86% unexpressed) is kept, and one Oumaji student mixes it in (below).

The three Bardur baselines did finish (kevinz diagnostic, kevinz917's engine, raw champion, seeds 1–200 in both
seats, 400 games each, 30 turns):

| Model | Wins | Losses | Timeouts | Folder |
|---|---:|---:|---:|---|
| `d332k_sp` | 1.5% | 81.3% | 17.3% | `kevinz_diag_distill_d332k_sp_vs_champion_raw_11_s200` |
| riders 8M | 0.25% | 98.5% | 1.25% | `kevinz_diag_riders8m_vs_champion_raw_11_s200` |
| Azure run 1 (not comparable: an Oumaji model played as Bardur, see the folder's NOTE.md) | 0% | 99.75% | 0.25% | `kevinz_diag_polybots_az_cpu_oumaji_s1_vs_champion_raw_11_s200` |

`d332k_sp` against riders 8M, paired on the same 400 games: +1.3 ± 0.7 win points (6 games only one side won, 1
the other way).

## Oumaji on polybots-engine (Kevin, 2026-12-01; in progress)

This matches what our polybots runs train in (Devin's Azure runs): the learner plays **Oumaji** on
**polybots-engine** (engine_fast 0.2.0, rules 124, capital win), and the opponent is kevinz917's champion ported
to numpy (`champion_polybots`, CHANGELOG 112), which plays Bardur, the only tribe it knows.

**Data:** `generate.py --engine polybots` (CHANGELOG 113). The champion labels and plays. The learner seat is
Oumaji, alternating seat 1 and 2 by game, and the other seat is Bardur. By default (`--record learner`) only the
Oumaji positions are recorded. The champion has no tribe input and was trained on Bardur only, so as Oumaji it is
playing a tribe it has not seen. Its labels there are its best guess, not an expert's: as Oumaji it loses to itself
as Bardur in most games. Smoke runs (20 self-play games, 2,032 Oumaji positions; a diagnostic):

| | riders interface | 4M interface (`d332k_sp`, Devin's RL runs) |
|---|---:|---:|
| unexpressed mass per position | **1.7%** (peace treaty 1.1%, Build 0.6%) | 5.3% (Move, Capture, Research, Build, ...) |
| positions per game (Oumaji only) | about 100 | about 100 |
| speed on a login node | about 75 positions/s per worker (label 3 ms) | the same |

The label takes 3 ms here, against 20 ms through their JAX server on their engine. Adapter v5's forest moves
(CHANGELOG 111) do not apply: polybots-engine has no ClearForest move.

**Evaluation:** `ENGINE=polybots LEARNER_TRIBE=oumaji cluster/kevinz_eval.sbatch` runs `tools/evaluate_polybots.py
--engine polybots --learner-tribe oumaji --opponents champion_polybots rush` on seeds 1–200, both seats, 30 turns
(the limit Devin's `polybots_diag_*_vs_champion_polybots_11` used; those played Bardur on seeds 1–50). Pair after
the fact with `python tools/pair_polybots_evals.py CANDIDATE BASELINE`.

**Baselines** (finished; polybots diagnostic, 400 games against each opponent; full table in docs/experiments.md):

| Model | Wins against the champion | Wins against rush |
|---|---:|---:|
| Azure run 1 final | **19.3%** (paired against `d332k_sp`: **+18.0 ± 2.1**) | 99.5% |
| `d332k_sp` | 1.3% | 91.5% |
| riders 8M | 0.5% | 94.3% |

So the bar for an Oumaji student is run 1, not `d332k_sp`. A student that distils a Bardur-trained champion's
Oumaji play is unlikely to beat 19% on its own. It is meant as a better `INIT_FROM` for RL than `d332k_sp`, which
started below 2%.

**Jobs submitted 2026-12-01 (Kevin's Farmshare account, worktree `.claude/worktrees/distill`):**

| Job | What | Writes |
|---|---|---|
| 2053328 / 2053329 / 2053330 | Oumaji baselines: Azure run 1 final, `d332k_sp`, riders 8M | `outputs/evaluations/polybots_diag_{polybots_az_cpu_oumaji_s1,distill_d332k_sp,riders8m}_oumaji_vs_champion_s200` |
| 2053360 (array 200–231, 600 games each) | Oumaji champion self-play data, riders interface | `runs/distill_data/oumaji_selfplay/` |
| 2053410 (array 300–331, 600 games each) | the same, 4M interface | `runs/distill_data/oumaji_selfplay_4m/` |
| 2053403 (after 2053360) | student `oumaji_sp_riders_init`: Oumaji data, from riders 8M's weights | `runs/distill/oumaji_sp_riders_init.cleanrl_model` |
| 2053404 (after 2053360) | student `oumaji_mix_riders_init`: Oumaji plus the Bardur data, from riders 8M | `runs/distill/oumaji_mix_riders_init.cleanrl_model` |
| 2053411 (after 2053410) | student `oumaji_sp_4m_d332k_init`: 4M interface, from `d332k_sp` (a drop-in `INIT_FROM` for Devin's runs) | `runs/distill/oumaji_sp_4m_d332k_init.cleanrl_model` |
| 2053406 / 2053407 / 2053412 (after each student) | Oumaji evaluation of each student, paired with riders 8M (riders interface) or `d332k_sp` (4M) | `outputs/evaluations/polybots_diag_distill_<student>_oumaji_vs_champion_s200` |

How to finish:
1. Check that every job finished: `sacct -u kevlai -S 2026-12-01 -X -o jobid,jobname,state,elapsed | grep oj_`.
2. Summarise the data: `python tools/kevinz_distill/summarize.py runs/distill_data/oumaji_selfplay` (and `_4m`).
3. Pair: each student against its init and against run 1; run 1 against `d332k_sp`, its own init.
4. Commit the evaluation folders. Add `outputs/experiments/distill_<student>.json` and a results table here and in
   `docs/experiments.md`, labelled "polybots diagnostic, not canonical".
5. Upload the best students with `tools/wandb_checkpoint.py` (model, sidecar, privileged critic).
6. Run a DAgger round with the best one: `ARGS="--engine polybots --mode student --student
   runs/distill/BEST.cleanrl_model --student-sampled"`. Here the student plays Oumaji and the champion Bardur.
7. Hand the 4M-interface student to Devin as an `INIT_FROM` (in place of `d332k_sp`). The riders-interface
   students need riders-interface league snapshots.

## Reproduce

```bash
python tools/kevinz_distill/generate.py --out runs/distill_data/selfplay --games 150 --worker 0 \
    --interface runs/league4m/combat_pcritic_t1_league_swap_4m.cleanrl_model        # workers 0..3 in parallel
python tools/kevinz_distill/summarize.py runs/distill_data/selfplay
python tools/kevinz_distill/train.py --data runs/distill_data/selfplay --out runs/distill/d332k_sp \
    --interface runs/league4m/combat_pcritic_t1_league_swap_4m.cleanrl_model --network-arch spatial_resnet_composed --device mps
python tools/evaluate_polybots.py --engine kevinz --model-path runs/distill/d332k_sp.cleanrl_model \
    --opponents kevinz:champion rush kevinz:hero-1v1 --seeds 50 --max-turns 30 --max-rounds 30 \
    --baseline outputs/evaluations/kevinz_diag_riders8m_vs_champion_raw_11
```
