# Polybots combat evaluation protocol (S0)

The frozen evaluation every polybots combat checkpoint gets before it is compared with another one. It is a
**polybots diagnostic**, not a canonical result in CLAUDE.md's Phase 1 sense (rule 2 is about the 250-map Tribes
validation pool): label its numbers "polybots diagnostic, S0" (or "S0-quick80") wherever they are reported.

## The protocol

| | S0 (decisions) | S0-quick80 (screening only) |
|---|---|---|
| Evaluator | `tools/evaluate_polybots.py` (polybots-engine, rules 124) | same |
| Opponents | `champion_polybots` (the ported champion, raw argmax) and `rush` (scripted attacker, a sanity check) | same |
| Map seeds | 5001-5200 (`--seed-start 5001 --seeds 200`) | 5001-5040 (`--seeds 40`) |
| Seats | both (`--seats 1 2`) | both |
| Learner | `--learner-tribe oumaji`, `--policy argmax`, `--unit-safety off` | same |
| Map, size, turn limit | evaluator defaults: preset 1 (Drylands), 11x11, the checkpoint's training horizon (20 turns per side) | same |
| Games | **400 per opponent** | 80 per opponent |
| Precision | win-rate SE about 2.3 pts at 30% (95% interval about +/-5 pts); a paired difference is usually tighter | SE about 5 pts (95% about +/-10 pts) |

The equivalent single command (one process, about 55 CPU-minutes per checkpoint for both opponents):

```bash
python tools/evaluate_polybots.py --model-path runs/RUN/model_checkpoint_N.cleanrl_model \
    --opponents champion_polybots rush --seed-start 5001 --seeds 200 --seats 1 2 \
    --learner-tribe oumaji --policy argmax --unit-safety off \
    --eval-id NAME_s0_5001x200 [--baseline outputs/evaluations/BASELINE]
```

`--unit-safety off` is written out because the evaluator otherwise reads `POLYVISION_POLYBOTS_UNIT_SAFETY` from the
environment. The champion opponent always plays Bardur; `rush` cycles Imperius, Xin-xi, Oumaji with the seed.

Use S0-quick80 only to decide what deserves an S0 run (checkpoint sweeps, early kills). A decision ("B beats A",
"this recipe is the new reference") needs S0 on both sides. Smaller runs still are smoke tests.

## Running it: `tools/eval_protocol.py`

```bash
source <your engine/champion env>      # PYTHONPATH with engine_fast, KEVINZ_BOT_SRC, KEVINZ_CHAMPION_WEIGHTS
python tools/eval_protocol.py runs/RUN_A/model_checkpoint_N.cleanrl_model [runs/RUN_B/... ...] \
    --workers 8 [--quick] [--baseline outputs/evaluations/REFERENCE_s0_5001x200] [--nice 10]
```

- Each checkpoint's 200 seeds are cut into contiguous blocks; every (checkpoint, block) is one
  `evaluate_polybots.py` process with exactly the flags above, at most `--workers` at a time, under `nice`
  (`--nice 10` by default) and with one torch/BLAS thread each (`--threads-per-worker 1`). One thread gives the same
  games as the default (checked game by game) at about a fifth of the CPU: an unconstrained evaluator spreads every
  matrix product over all cores.
- The blocks are merged into one folder per checkpoint, `outputs/evaluations/<exp>_<step>_s0_5001x200` (or
  `_s0quick_5001x40`; `--eval-id` / `--id-prefix` to rename): `config.json` (with a `protocol` block: name,
  version, git commit, workers, block timings), `episodes.jsonl` (rows in single-process order, with the `index`
  a single process would give), `summary.json`, and with `--baseline` a `paired.json` in the evaluator's own
  format. Because the checkpoint plays argmax, a game is a pure function of (opponent, seed, seat, map), so the
  merged folder holds the same games as one process would; a 16-game check (seeds 5001-5004) matched a direct
  run row for row.
- It refuses a checkpoint without its `.action_interface.json`, an existing output folder, a baseline played with
  another learner tribe, policy, engine or unit-safety setting, and any seed in 101-600, 1001-1360 or 20000-29999.
  A baseline with another turn limit, map or size produces a warning (the pairs would not be the same games).
- `--dry-run` prints the commands. `--seeds N` exists for smoke tests only and labels the folder
  `S0-custom<2N> (not the protocol)`.

Cost on this Mac (16 cores, shared): about 4 CPU-seconds per game single-threaded when the machine is idle, so one
checkpoint's 800 games (both opponents) take about 55 CPU-minutes: roughly 7 minutes with `--workers 8` on an idle
machine, longer while training or the bot runs. The quick screen is a fifth of that.

## Paired comparison

Every S0 folder pairs game by game with any other S0 folder: `paired.json` gives, per opponent, the candidate and
baseline win rates over the shared games, the difference (candidate - baseline), its standard error
(`std(d, ddof=1) / sqrt(n)` over the per-game differences d in {-1, 0, 1}; `tools/compare_evals.py` pairs the
same way per map but reports a bootstrap interval) and the number of games only one side won. Roughly, a difference
of more than 2 SE is worth acting on. Pair after the fact with

```bash
python tools/pair_polybots_evals.py outputs/evaluations/CANDIDATE outputs/evaluations/BASELINE
```

Report a difference as "+X.X pts +/- SE (paired, 400 games, polybots diagnostic S0)". A quick80 folder pairs with
the first 80 games of an S0 folder (same seeds 5001-5040), and the result is a screening number.

## What may be evaluated

- Development map seeds only: S0 uses 5001-5200. **Never** seeds 101-600, 1001-1360 or 20000-29999 (held out;
  `evaluate_polybots.py` refuses 20000-29999 itself, `eval_protocol.py` refuses all three), never training seeds
  (1,000,000 and up), and never any test pool.
- Opponents other than the two above (snapshots, `champion_polybots:sample`) are fine as extra diagnostics with
  `--opponents`, but they are not S0 and are not compared with S0 numbers.

## Where results go

- Folders go to `outputs/evaluations/` and **get committed** (CLAUDE.md rule 3), quick80 folders too: they are the
  record of what was screened. Checkpoints stay out of git (`tools/wandb_checkpoint.py` shares them).
- Record trained models in `docs/experiments.md` with the S0 folder and the paired difference against the current
  polybots reference.
- `tools/winrate_vs_hours.py runs/PolybotsCombat-v0__NAME__* --plot out.svg` turns a run's evaluated checkpoints
  into win rate vs training wall-clock hours and "hours to X%" (from the checkpoint sidecar's
  `training_wallclock_seconds` when present, else checkpoint modification times; the source is printed per row).

## Off the training box

The evaluator needs only CPU, the engine (`engine_fast`), the champion weights and `pol_env/Tribes/out` (the encoder
runs on the JVM). Keep it off the machine that is training so it does not slow the run:

- **This Mac, after training finishes** (or with `--workers` small and `--nice 19` while it runs): the commands above.
- **Modal CPU**: the training image in `cluster/modal/` already builds the engine, the Java classes and the
  checksummed champion; an evaluation call would mount the runs Volume, run `tools/eval_protocol.py ... --workers 15`
  in a `cpu=16` container (about $1/h, so an S0 checkpoint costs cents) and copy the folder back for commit. No such
  entrypoint exists yet; add one to `train_app.py` rather than a separate image.
- **AWS (or any Linux VM)**: `cluster/cloud/bootstrap.sh` sets a VM up the same way; copy the checkpoint pair over,
  run `tools/eval_protocol.py` with `--workers` = cores - 1, and copy `outputs/evaluations/<folder>` back.

Either way use your own login (`modal setup`, your AWS profile); nothing in this repository handles credentials, and
the rule data (`rules*.json`) is never uploaded. A folder evaluated in the cloud pairs with one evaluated on the Mac
by key (opponent, seed, seat, map), but identical games across machines are not guaranteed (another CPU or torch
build can change floating point and so a near-tied argmax): before mixing machines in a comparison, evaluate one
checkpoint on both with `--seeds 4` and check that the rows match.
