# Training on Modal

`train_app.py` runs the combat training of "FOR DEVIN'S CLAUDE.md" (section 5b) on [Modal](https://modal.com), in
addition to the Mac run. One call is one CPU container that runs `cluster/cloud/train.sh` the way a cloud VM does.
All numbers from these runs are polybots **diagnostics** (CLAUDE.md rule 2).

| | |
|---|---|
| Hardware | `cpu=16`, 32 GiB, no GPU, about **$1.01/h** (`modal billing rates`: $0.0473 per core-hour, $0.008 per GiB-hour) |
| Time limit | 6 h per call; the trainer gets SIGTERM 15 min before it, saves a resumable checkpoint, and the Volume is committed |
| Checkpoints | Modal Volume `polyai-coach-runs`, mounted as the repo's `runs/` (committed every 10 min and at the end) |
| W&B | **off**: `TRACK=0`, `WANDB_MODE=disabled` are forced; no secret is attached, and any variable named like a key or token is refused |
| Engine | polybots-engine v0.2.0 (commit `73c9bc3`) from its public repo, both patches of `tools/engine_patches/`, built with maturin in the image |
| Java | Temurin JDK 11 (Adoptium apt repository); `pol_env/Tribes/out` is compiled inside the image |
| Champion | `final.npz` downloaded from kevinz917/superhuman-polytopia-bot at commit `03b8dd2` and SHA-256 checked (`90618f5a…4fc2c`, docs/kevinz-bot.md) |

**Never uploaded:** `rules*.json`, `GameLogicData*`, `.git`, `.venv`, `.runtime`, `runs/`, `outputs/`, `wandb/`, `logs/`,
the Mac's `pol_env/Tribes/out`, and from `~/repos/kevinz-bot/src` its `weights/`, `benchmark/`, build output and any
weight file. The engine's clone (which holds its own `rules-124.json`) is deleted in the same image layer that builds
the wheel, so no rules file is ever in the image; the engine carries its rules inside the compiled module.

## Once

```bash
pip install modal && modal setup                               # your own login; nothing here handles tokens
bash cluster/modal/runs_volume.sh put-init                     # runs/init/allfeat_1m -> the Volume's /init/allfeat_1m
```

## Smoke and benchmark (cents)

```bash
bash cluster/modal/run.sh smoke                                # <= 3 min, NUM_ENVS=4, current champion recipe
bash cluster/modal/run.sh bench --num-envs 14                  # 2 min of real training, steps/s and $ per 1M steps
```

`run.sh` runs `modal run cluster/modal/train_app.py::<entrypoint>` from a frozen copy of the working tree, because
Modal aborts the upload when a file changes while the image builds (an editor save, a pytest cache).
`SNAPSHOT=git` copies the committed tree plus `cluster/modal/` instead. `modal run cluster/modal/train_app.py::smoke`
directly also works when nothing is writing to the tree.

Measured 2026-12-04 (diagnostic): `bench --num-envs 14` ran at **~155 steps/s** end to end (rollout 165 SPS, update
187 SPS, learner wait ~0 with `--async-update`), about **$1.8 per million steps**: a 3M-step run is about 5.4 h and
$5.5. The 4-env smoke ran at 56-90 steps/s. The container shows 16 cores (`nproc`) and 32 hardware threads.

The batched pipeline on a GPU (docs/batched-pipeline/benchmark.md sections 4-5):

```bash
POLYAI_MODAL_GPU=L4 POLYAI_MODAL_BENCH_TIMEOUT_MIN=30 SNAPSHOT=git bash cluster/modal/run.sh l4bench --no-tests \
    --epochs 0 --cells ragged_async:512:8:0,ragged_async:504:14:3 --minutes 25
```

`POLYAI_MODAL_BENCH_TIMEOUT_MIN` (at most 55) is the hard timeout of the call, so the worst case is that many minutes
at the container's price (printed at launch). A cell `CONFIG:N:S:E` carries its own fixed epochs (0 = `target_kl`).

The first call builds the image (about 5-10 min, mostly the Rust engine). Later calls reuse it; a code change
rebuilds only the last two layers (code copy and `javac`, about a minute).

## The run

```bash
bash cluster/modal/run.sh --detach launch \
    --exp-name devin_coach_v1_modal_s2 --seed 2 --total-timesteps 3000000 \
    --recipe cluster/combat_coach_v1.env --env-file cluster/modal/allfeat_base.env \
    --sets "POLYVISION_MAX_TURNS=30"                             # e.g. the horizon-30 variant
```

- `--detach` keeps the call running when this terminal closes. Follow it in the Modal dashboard or with
  `modal app logs <app id>` (`modal app list` shows the id; a `modal run` app is ephemeral, so not by name).
- Settings: `--recipe` (sourced by train.sh, from the uploaded repo), `--env-file` (a shell-style `export A=1` file
  read on this Mac; `$VAR` expands only from keys read before it, and `$HOME` is `/root`), then `--sets "A=1,B=2"`.
  Defaults: `NUM_ENVS=14`, `SAVE_EVERY=250000`, `TORCH_THREADS=4`, `INIT_FROM` = `LEAGUE_GLOB` = allfeat 1M, and the
  train.sh speed options (`--async-update --trim-legal-padding --shm-privileged-obs`, all on by default there).
- `MINIBATCH_SIZE` defaults to a size near 512 that divides `NUM_ENVS x 128` (448 for 14 envs). train.sh's fixed
  512 with 14 envs gives 3 minibatches of 597 plus one of a single sample, whose advantage std is NaN: the first
  update turned every weight into NaN in the first benchmark.
- `cluster/modal/allfeat_base.env` holds the inputs and actions 1M was trained with (section 5 without the coaching
  terms); the start checkpoint needs them.
- **Resume:** run the same command again (same `--exp-name` and `--seed`). train.sh finds the run directory on the
  Volume and continues from its newest `.resume.pt`. A 3M-step run takes several 6-h calls if it runs below ~140
  steps/s.
- **Stop early:** `modal app stop <app id>` (from `modal app list`). Saves up to the last Volume commit (every 10 min) are kept; the
  steps since the last `SAVE_EVERY` save are lost. To end a call cleanly at a chosen time instead, give `--hours`
  (default 5.75): the trainer then gets SIGTERM, saves a resumable checkpoint, and the Volume is committed.

## Getting the saves back

```bash
bash cluster/modal/runs_volume.sh ls                           # run directories and modal_logs/
bash cluster/modal/runs_volume.sh get PolybotsCombat-v0__devin_coach_v1_modal_s2__2__<time>   # -> runs/
bash cluster/modal/runs_volume.sh log devin_coach_v1_modal_s2  # newest train log -> logs/
```

Then upload a save from the Mac with `tools/wandb_checkpoint.py upload` (both checkpoint files together, CLAUDE.md
rule 6) and evaluate it on dev seeds as section 6 says.

## Spend

```bash
bash cluster/modal/spend.sh                                    # billing summary this month, rates, running apps
```

The budget is about $30. Each `launch` call prints its own estimate (hours x $1.01) when it ends. When done, stop the
app and delete what is no longer needed: `bash cluster/modal/runs_volume.sh rm /<run dir>`, or the whole Volume with
`modal volume delete polyai-coach-runs` (no undo).
