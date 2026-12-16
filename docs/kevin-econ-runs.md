# Economy (roads/farming) runs: how to continue them

Kevin's Dec 14-15 runs on the fast ragged trainer, from B_250k: four plateau levers, then seven economy-reward
versions on top of lever 3 (the league mix). Results are in `docs/experiments.md` ("Economy (roads/farming) rewards"
and "Plateau levers"). They are all diagnostics: S0, dev seeds 5001-5200, 400 games per opponent.

| | vs champion (argmax, no search) | Paired vs arm 3 |
|---|---:|---|
| B_250k | 22.2% | — |
| lever arm 3 (league mix) | 30.8% | — |
| econ v6 | 36.0% | +5.2 ± 3.1 |
| **econ v7** | **43.8%** | **+13.0 ± 3.1** (+7.8 ± 3.0 vs v6) |

v7 now researches Roads in about a third of games and builds about 2 farms a game. It still connects no cities, so
the connection reward is never earned. That is the next thing to fix.

## Get the checkpoints

```bash
python tools/wandb_checkpoint.py download winter_B_250k:latest --dest runs/init/winter_B_250k
python tools/wandb_checkpoint.py download kevin_lev_econ8_3:latest --dest runs/init/econ_v7
python tools/wandb_checkpoint.py download kevin_lev_econ7_3:latest --dest runs/init/econ_v6
```

Each artifact holds the model, its `.action_interface.json` and its privileged critic. B_250k is always needed: it
is the league's first snapshot.

## Run (the v7 recipe, continuing from v7)

The launcher reproduces the v7 run's trainer arguments and environment exactly. This was checked against the
environment recorded in v7's checkpoint.

```bash
PYTHONPATH=<patched engine_fast>:. KEVINZ_BOT_SRC=<kevinz-bot/src> KEVINZ_CHAMPION_WEIGHTS=<champion final.npz> \
python tools/batched/launch_lever_run.py --arm 3 --steps 1000000 --tag econ9 \
    --init runs/init/econ_v7/model_checkpoint_1001116.cleanrl_model --econ 4 --critic-actor-pbx \
    --boost-techs ROADS --boost-eps 0.2 --boost-families BUILD_ROAD --boost-family-eps 0.2 \
    --teacher-from-init --teacher-decay-frac 1.0 --save 25000
```

- `--dry-run` prints the command and environment without starting.
- Extra trainer flags go after `--`.
- On a CUDA machine the recipe's `--mps` is ignored. For a bigger machine, raise `--shape shards,slots,rows` (default
  `4,512,4096`) and `--torch-threads`.
- `--save 25000` matters with W&B: chart rows are uploaded only once a checkpoint covers them. W&B's x axis is the
  environment step (CHANGELOG 174).
- `--critic-actor-pbx` (CHANGELOG 173) gives the critic the actor's extra polybots inputs.
  - A checkpoint trained with it refuses to resume without it.
  - Starting from v7 needs the flag.
- On Kevin's Mac (4 GB AMD GPU) v7 crashed twice from MPS out-of-memory faults and was resumed with
  `--resume <run dir>`. That is a Mac problem, not a problem with the recipe.

## Evaluate

```bash
python tools/eval_protocol.py runs/.../model_checkpoint_N.cleanrl_model --id-prefix NAME_ \
    --baseline outputs/evaluations/kevin_lev_econ8_kevin_lev_econ8_3_1001116_s0_5001x200
```

This is the S0 protocol: 800 games, paired against v7.
