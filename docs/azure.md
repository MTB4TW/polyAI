# Training combat on polybots-engine on Azure

One cloud VM (many CPU cores and one NVIDIA GPU) runs the polybots combat trainer (`ppo.py` on
`POLYVISION_ENGINE=polybots`, docs/polybots-engine.md) with the GPU learner, the asynchronous update and the other
speed options of CHANGELOG 104. The scripts are in `cluster/azure/`. Nothing here creates Azure resources until you
run it; nothing stores a secret (you run `az login` and `wandb login` yourself).

**The per-account runbook with the budget cap is docs/final-runs.md.** Shared scripts live in `cluster/cloud/`
(any Ubuntu VM), Azure-only ones in `cluster/azure/`; every Azure script takes `--subscription`.

Results are **polybots diagnostics** (CLAUDE.md rule 2): there is no polybots validation or test pool. Label them so
wherever they are reported.

## Which VM

The work splits into three parts that run side by side with `--async-update`:

- **Env workers** (one process per env, CPU): about 0.93 ms of Python per learner step on the Mac's performance
  cores, plus the league opponent's network in snapshot games. Expect roughly 400–600 steps/s per vCPU on a
  datacenter core.
- **The trainer's main thread** (one core): it batches every env's step, runs the policy on the GPU and merges the
  workers' results. On the Mac it costs about 0.15 ms per env step for the env side alone (with
  `--shm-privileged-obs`) plus a few ms per vector step for inference and bookkeeping. This one thread caps a single
  trainer at a few thousand steps/s however many cores the VM has.
- **The learner** (GPU): the PPO update (8 epochs, minibatch 512). An A100 does it several times faster than the
  rollout needs; a T4 is about at the limit in fp32.

So the best value is a GPU VM with 20–40 vCPUs, not the largest one. Free-trial and student subscriptions get
no GPU until upgraded to pay-as-you-go (docs/final-runs.md has the quota checklist and the fallback order). Prices below are Linux, East US, from Azure's
retail price API on 2026-11-30 (`bash cluster/azure/price.sh SIZE REGION` prints today's):

| size | vCPUs | GPU | pay-as-you-go $/h | Spot $/h | notes |
|---|---|---|---|---|---|
| **Standard_NC36ds_xl_RTXPRO6000BSE_v6** (default; West US 2 prices) | 36 | share of an RTX PRO 6000 | 1.44 | 0.29–0.32 | the GPU family visible on Devin's subscriptions; untested by us (driver: see docs/final-runs.md) |
| Standard_NC24ads_A100_v4 | 24 | A100 80 GB | 3.67 | 0.68 | balanced: 22 env workers, the GPU has room to spare (fp16 if needed) |
| Standard_NC40ads_H100_v5 | 40 | H100 NVL | 6.98 | 1.42–1.56 | more workers, but the main thread caps the gain |
| Standard_NC16as_T4_v3 | 16 | T4 | 1.20 | 0.38–0.41 | cheap test VM; the T4 limits the update in fp32 (`PRECISION=fp16`) |
| Standard_NC64as_T4_v3 | 64 | 4× T4 (1 used) | 4.35 | 1.36–1.49 | many workers, weak learner |
| CPU-only: Standard_HB120rs_v3 | 120 | – | 3.60 | 0.67 | CPU learner: a few hundred SPS end to end; for runs of ~100M steps |
| CPU-only: Standard_F72s_v2 / D96as_v5 | 72 / 96 | – | 3.05 / 4.13 | 0.68 / 0.87 | as above |

Spot VMs cost about a fifth and can be evicted; the setup below resumes automatically. Spot prices change; set
`--max-price` if you want a cap (default -1: up to the pay-as-you-go price). The OS disk (256 GB Premium SSD, about
$35 a month) is billed even while the VM is deallocated, until you delete the resource group.

**Projection (not measured on Azure).** On the NC24ads_A100_v4: about 22 envs × 400–600 steps/s of env capacity,
a main-thread ceiling around 2–3k steps/s, and an update well under the rollout time, so roughly **1.5–2.5k SPS**
end to end. At 2k SPS a billion steps take 139 h: about **$95 on Spot** or $510 pay-as-you-go. The 20-minute
benchmark (step 6) measures it on the actual VM before you commit to a long run. Mac measurements are under
"Speed on the Mac".

## Quota (student and sponsored subscriptions)

New subscriptions usually have **0 vCPUs of GPU quota**, and Spot has its own regional quota ("Total Regional Spot
vCPUs", also called Low-priority vCPUs), separate from each family's pay-as-you-go quota. Check both for your
region:

```bash
az vm list-usage --location eastus -o table | grep -Ei "Total Regional|Spot|Low-priority|NCADS_A100|NCASv3_T4|NCadsH100"
```

To raise one: Azure portal → **Quotas** → **Compute** → filter by region, select the family (e.g.
"Standard NCADS_A100_v4 Family vCPUs" for pay-as-you-go, or "Total Regional Spot vCPUs" for Spot) → **New quota
request** → 24 (the VM's vCPU count). Small increases are often approved automatically within minutes; GPU families
on free, student ("Azure for Students") and some sponsored offers are often refused or need a support ticket with a
short justification ("ML research, one NC24ads_A100_v4, 24 vCPUs, Spot"). If a region refuses, try another one
(`westus2`, `southcentralus`, `westeurope`) or the T4 family, which is approved more readily.

## Commands, from the first to the result

Steps 1–4 and 8 run on your Mac, steps 5–7 on the VM. Replace `<ip>` with the address `create_vm.sh` prints.

**1. Azure CLI and login** (once):

```bash
brew install azure-cli
az login
az account show -o table
```

(`az account set --subscription "<name>"` if the credit sits on another subscription.)

**2. A budget alert** (e-mails at 50, 80 and 100% of the amount; alerts do not stop anything by themselves):

```bash
bash cluster/azure/budget.sh --amount 450 --email <your e-mail>
```

**3. Create the VM** (prints the quota it sees first; `--dry-run` shows the commands without running them):

```bash
bash cluster/azure/create_vm.sh --size Standard_NC24ads_A100_v4 --region eastus --spot --disk-gb 256
```

It creates resource group `polyai-rg` and VM `polyai-train` from Microsoft's Ubuntu 22.04 HPC image (NVIDIA driver
and CUDA included), SSH key login only, and gives the VM a managed identity allowed to deallocate itself (used by
`AUTO_DEALLOCATE=1`). If the HPC image is refused, rerun with
`--image Canonical:0001-com-ubuntu-server-jammy:22_04-lts-gen2:latest` and install the driver with
`az vm extension set -g polyai-rg --vm-name polyai-train --name NvidiaGpuDriverLinux --publisher Microsoft.HpcCompute`.

**4. Code and the starting checkpoint.** From this checkout (commit first; the script sends HEAD as a git bundle, no
GitHub credentials on the VM), then the 4M league checkpoint, all three files:

```bash
bash cluster/cloud/push_code.sh azureuser@<ip>
ssh azureuser@<ip> mkdir -p polyAI/runs/init
scp /Users/devin/repos/polyAI/runs/Tribes-v0__combat_pcritic_t1_league_swap_4m__1__1794900049/combat_pcritic_t1_league_swap_4m.cleanrl_model* azureuser@<ip>:polyAI/runs/init/
```

(Once the branch is on GitHub you can instead `ssh -A azureuser@<ip>` and `git clone -b <branch>
git@github.com:MTB4TW/polyAI.git` with your Mac's forwarded key. A checkpoint on W&B comes down with
`.venv/bin/python tools/wandb_checkpoint.py download NAME:latest --dest runs/init` after step 5.)

**5. Bootstrap the VM** (about 15 minutes: packages, JDK 11, Python 3.12 venv, CUDA PyTorch, polybots-engine 0.2.0
built from its tag, the Azure CLI, the Java engine), then log in to W&B:

```bash
ssh azureuser@<ip>
cd polyAI && bash cluster/cloud/bootstrap.sh
.venv/bin/wandb login
POLYVISION_RUN_JAVA_TESTS=1 .venv/bin/python -m unittest tools.tests.test_polybots_env.RealEngineTest
```

**6. Benchmark** (20 minutes of the real recipe, W&B offline, nothing kept). Give the price you pay for this VM:

```bash
bash cluster/cloud/benchmark.sh --price-per-hour 0.68
```

It prints end-to-end SPS, the rollout and update times, the main thread's CPU per rollout (its ceiling), GPU
utilisation and load, and **dollars per million steps** and per billion. If `wait` is near 0 and the GPU is mostly
idle, the rollout is the limit (try `--num-envs` a few above or below the default, CPUs − 2); if `wait` is large,
the learner is (try `--precision fp16`, see "Precision" below).

**7. The long run** (in tmux; resumes by itself after a Spot eviction or reboot; at the end it evaluates, uploads the
checkpoint to W&B and, with `AUTO_DEALLOCATE=1`, deallocates the VM):

```bash
EXP_NAME=polybots_az_league4m_1b TOTAL_TIMESTEPS=1000000000 AUTO_DEALLOCATE=1 bash cluster/cloud/launch.sh start
bash cluster/cloud/launch.sh status
```

`launch.sh attach` shows it (detach with Ctrl-b d), `launch.sh stop` stops it after the iteration with a checkpoint
(`launch.sh resume` continues). Progress is on W&B (team `polyai-stanford`, project `polyAI`) and in
`logs/<EXP_NAME>.log`. Old periodic checkpoints are pruned every 15 minutes (`tools/prune_checkpoints.py`: the newest
40 and every 50M steps are kept).

**8. Spot restarts and the result.** On the Mac, while the run lasts (restarts the VM after an eviction; stops when
`finish.sh` has tagged the VM done):

```bash
bash cluster/azure/keep_running.sh
```

When it is done:

```bash
bash cluster/cloud/fetch_results.sh azureuser@<ip> polybots_az_league4m_1b
git add outputs/evaluations/polybots_diag_polybots_az_league4m_1b_*
```

then add the `docs/experiments.md` row (who ran it, the evaluation folder, the paired difference from `paired.json`,
"polybots diagnostic"), commit on a branch and open a PR (CLAUDE.md rules 3, 4, 8). The checkpoint is in W&B as
`polybots_az_league4m_1b` (with its privileged critic); `fetch_results.sh ... --with-checkpoint` also copies it.
Finally delete everything (the disk keeps costing money otherwise):

```bash
az group delete --name polyai-rg --yes
```

## Recipe

`cluster/cloud/train.sh` defaults (each is an environment variable; `EXTRA_PPO_ARGS` is appended last):

- **Warm start from the 4M league checkpoint** (`combat_pcritic_t1_league_swap_4m`), policy and privileged critic.
  The 400k riders fine-tune got worse (rush 0.90 → 0.79, paired −11.0 ± 3.2), most likely because riders has no
  saved privileged critic and the fresh one had 20k warm-up steps; the 4M fine-tune, which kept its critic, did
  not degrade (+2.5 ± 2.6). A checkpoint without a critic now gets `CRITIC_WARMUP=500000` steps of critic-only
  training with the policy frozen (on the VM that is a few minutes).
- **League**: half the games against the scripted rush bot, half against snapshots chosen by PFSP: the starting
  checkpoint itself (fixed) and the newest 16 of the run's own checkpoints, saved every 2M steps
  (`LEAGUE_MAX_SELF=16`, `SAVE_EVERY=2000000`). Seat swap 0.5 in both kinds of game.
- **Tested on the Mac** (400k steps, this recipe with snapshots every 100k, `polybots_recipe_league4m_400k_mac` in
  docs/experiments.md; polybots diagnostic): rush 0.895 → 0.935, paired **+4.0 ± 2.5** points; heuristic and
  random stay at 1.0; head to head against the 4M it started from, 0.70 wins / 0.23 losses (the 4M was one of its
  league opponents, so that overstates it). The riders fine-tune with a fresh critic and rush only was −11.0.
- Our combat PPO settings: `--gamma-per-turn --no-clip-vloss --update-epochs 8 --num-steps 128`,
  `spatial_resnet_composed`, `legal_features`, 512 legal slots, `--privileged-critic`, fine-tuning rates
  `--learning-rate 2.5e-4 --target-kl 0.02 --ent-coef 0.01`, annealed over the whole run; minibatches of 512 as in
  the 4M run (`MINIBATCH_SIZE`), so more envs mean more minibatches, not bigger ones.
- Speed: `--async-update --trim-legal-padding --shm-privileged-obs`, fp32 update (`PRECISION=fp16` if the
  benchmark shows the learner is the limit), envs = CPUs − 2.

## Run 2: against kevinz917's champion (CPU VM, 2026-12-01)

Bardur trains against kevinz917's frozen raw champion on their engine (docs/kevinz-bot.md), starting from run 1's
final checkpoint, with that checkpoint as a fixed league opponent. The recipe is
`cluster/cloud/recipes/kevinz_champion.env`:
- 75% of the games are against the champion, with no search (`LEAGUE_SCRIPTED`).
- The rest are league snapshots: run 1's final and the run's own checkpoints.
- There are no rush games.
- Seats are swapped half the time, on 11×11 Drylands.

**Setup on the VM** (once, about 10 minutes under `nice` beside another run; their code and weights stay on the VM):

```bash
git clone https://github.com/kevinz917/superhuman-polytopia-bot.git ~/kevinz-bot/src
git -C ~/kevinz-bot/src checkout 03b8dd2680e2fbff716e1a14d9857e951b87f0ea
cd ~/kevinz-bot && python3.12 -m venv .venv && .venv/bin/pip install "jax==0.11.2" "numpy>=2.1" "zstandard>=0.23" "maturin>=1.7,<2"
(cd src/engine-rs && CARGO_BUILD_JOBS=2 nice -n 19 ../../.venv/bin/maturin build --release -i ../../.venv/bin/python -o ../../wheels)
.venv/bin/pip install --no-deps wheels/polytopia_engine_rs-*.whl && .venv/bin/pip install --no-deps -e src
~/polyAI/.venv/bin/pip install --no-deps ~/kevinz-bot/wheels/polytopia_engine_rs-*.whl
```

Check it with `KEVINZ_RUN_SERVER_TESTS=1 KEVINZ_BOT_SRC=~/kevinz-bot/src KEVINZ_BOT_PYTHON=~/kevinz-bot/.venv/bin/python
.venv/bin/python -m unittest tools.tests.test_kevinz_bot` (8 tests).

**Launch**, after run 1's `finish.sh` has written `~/polyai-run.done`. Check out this branch in `~/polyAI` first
(its `git status` must show only the `train.sh` edit and `recipes/`):

```bash
RUN1=$(ls runs/PolybotsCombat-v0__polybots_az_cpu_oumaji_s1__1__*/polybots_az_cpu_oumaji_s1.cleanrl_model)
EXP_NAME=kevinz_az_cpu_champion_s1 TOTAL_TIMESTEPS=1944576 INIT_FROM="$RUN1" LEAGUE_GLOB="$RUN1" \
    CRITIC_WARMUP=50000 POLYBOTS_OPPONENT=kevinz:champion SAVE_EVERY=1000000 NUM_ENVS=6 SEED=1 WANDB_UPLOAD=1 \
    AUTO_DEALLOCATE=0 RECIPE=cluster/cloud/recipes/kevinz_champion.env \
    BUDGET_USD=5 PRICE_PER_HOUR=0.322 BENCH_SPS=45 bash cluster/cloud/launch.sh start
```

**Why these settings:**
- The critic warm-up is short (50k steps with the policy frozen) because run 1's privileged critic is kept. Their
  engine's win condition (taking the last city, not the capital) changes the value scale, so the critic gets time
  to adjust before the policy moves.
- `train.sh` sets `--old-logprob-recompute-tol 1e-3` by default.
- `launch.sh` saves only the variables it lists. The engine module, the tribes, their clone and venv, and the
  champion's share are therefore set in the recipe.

**Evaluation.** `finish.sh` evaluates on polybots-engine (rush, heuristic, random, and the starting checkpoint).
Against the champion, evaluate by hand on their engine (a kevinz diagnostic). Pair it with the same evaluation of
run 1's final:

```bash
export KEVINZ_BOT_SRC=~/kevinz-bot/src KEVINZ_BOT_PYTHON=~/kevinz-bot/.venv/bin/python
python tools/evaluate_polybots.py --engine kevinz --model-path "$RUN1" --opponents kevinz:champion rush \
    --seeds 50 --max-turns 20 --max-rounds 60 --eval-id kevinz_diag_polybots_az_cpu_oumaji_s1
python tools/evaluate_polybots.py --engine kevinz --model-path runs/PolybotsCombat-v0__kevinz_az_cpu_champion_s1__1__*/kevinz_az_cpu_champion_s1.cleanrl_model \
    --opponents kevinz:champion rush --seeds 50 --max-turns 20 --max-rounds 60 \
    --eval-id kevinz_diag_kevinz_az_cpu_champion_s1 --baseline outputs/evaluations/kevinz_diag_polybots_az_cpu_oumaji_s1
```

**Smoke test** (2026-12-01, on the VM beside run 1, everything at `nice -n 19`):
- Init: `runs/init/d332k_sp` with its version relabelled to polybots-engine, as run 1's final will be. This
  tested the cross-engine init and the same checkpoint as a league snapshot (loaded, not rejected).
- 9,216 steps, then a resume to 12,288: both exited 0. The resume started from the saved `.resume.pt`. Checkpoints
  were saved every 3,072 steps.
- The final checkpoint reloaded and played the champion: 4 games, 0 wins, 1 loss, 3 timeouts (a smoke check,
  not a result).
- In the last 100 games, 16% were league snapshots (expected 25%; small sample) and the rest the champion.
- Six champion servers, one per env worker, use about 0.4 GB each. The VM had 9 GB available with both runs
  going.
- Speed while sharing the CPU with run 1: 15–22 SPS, with about 2.9 of the 8 cores. Rollout was 42–50 s and
  update 35–41 s per 768 steps. Run 1 slowed from 152 to about 130 SPS meanwhile.
- **Alone on the VM, the estimate is about 45 SPS. This is not measured.** It matches the 55 SPS of the 6-env
  exploiter on the Mac. `TOTAL_TIMESTEPS=1944576` (2,532 iterations) is 12 h at 45 SPS, and the budget guard
  stops the run at $4.50 (about 14 h). Check the `SPS:` line in `logs/kevinz_az_cpu_champion_s1.log` after
  30 minutes. If it is far from 45, `launch.sh stop`, then restart with `TOTAL_TIMESTEPS` = SPS × 43,200 (the
  resume keeps the steps already done). `launch.sh start` resets the spend counter, so also pass
  `SPENT_USD` = the hours already run × `PRICE_PER_HOUR`, or the $4.50 stop counts from zero again.
- With `SAVE_EVERY=1000000`, the run saves only one or two snapshots of its own, so its league is mostly run 1's
  final.

## The speed options (ppo.py)

| flag | what it does | changes the numbers? |
|---|---|---|
| `--cuda` / `--mps` | inference and update on the GPU | float noise only |
| `--async-update` | update rollout k in a learner thread while rollout k+1 is collected with the parameters from before that update | yes: a policy lag of one update |
| `--trim-legal-padding` | legal slots up to the batch's largest count (rounded up to 32) instead of 512 | float noise; sampling draws differ |
| `--shm-privileged-obs` | the privileged observation through shared memory instead of the pipes | no (same float32 values) |
| `--update-precision bf16\|fp16` | autocast in the update's forward pass | yes, precision |

- **Why a one-update lag is valid.** PPO's ratio π_θ(a|s)/π_old(a|s) uses the log-probabilities stored when the
  action was taken, so any behaviour policy works as long as it is close to the learner's; one update behind is as
  close as the clip range expects (each update moves the policy by about the target KL, 0.02). The first minibatch
  of each update shows the lag: `losses/first_minibatch_abs_logratio` (≈0 without the flag). The old-logprob check
  recomputes with the parameters that collected the rollout. The checkpoint's sidecar records
  `training_async_update: {version: async_update_v1, policy_lag_updates: 1}`; resuming restarts the lag (the
  in-flight rollout is collected again).
- **Precision.** `losses/first_minibatch_abs_logratio` before any step is pure numerical noise. Measured on MPS
  (2 envs, 6 updates each): fp32 below 1e-5, **fp16 0.0009–0.0015, bf16 0.009–0.012**, against a clip range of 0.2.
  fp16 (with the gradient scaler) is the better choice where the GPU has fp16 tensor cores (T4, A10, A100, H100);
  bf16's 1% noise is tolerable but not free. `tools/tests/test_learner_speed.py` checks that a bf16 gradient points
  the same way as the fp32 one (cosine > 0.98). Use reduced precision only if the benchmark shows the learner is the
  limit, and compare `losses/approx_kl` and `losses/clipfrac` with fp32 over the first updates.

## Speed on the Mac (2026-11-30)

MacBook Air (4 performance + 6 efficiency cores), 8 envs, 128 steps, 8 epochs, minibatch 256 or 512, the 4M
checkpoint, privileged critic. **Other sessions' jobs were using most of the CPU during the comparisons**, so the
absolute numbers below are low and noisy; the configurations were run alternately to compare them under the same
load.

| setup | SPS | rollout per 1,024 steps | update per 1,024 steps |
|---|---|---|---|
| CPU learner (as before this change; start of the session) | 122 | 0.99 s | 6.35 s |
| MPS learner (start of the session) | 360 | 1.43 s | 1.35 s |
| MPS, loaded Mac (2 runs) | 182–201 | 2.8–3.1 s | 1.9–2.3 s |
| + `--trim-legal-padding`, loaded | 206–229 | 2.9–3.1 s | 1.6–1.7 s |
| + `--async-update`, loaded | 221–275 | 3.6–4.1 s | 1.1–1.2 s (overlapped) |
| + `--shm-privileged-obs`, loaded | 263–293 | 3.4–3.7 s | 1.1–1.3 s (overlapped) |
| the recipe with the league (snapshot opponents in the workers), loaded, 400k steps | 213 | 4.6 s | 1.8 s (overlapped) |

- The MPS learner alone is 3× the CPU learner. With `--async-update` the update disappears behind the rollout (the
  main thread never waits for the learner), so the Mac is then limited by its env workers.
- The trainer's main thread spends about 1.2 s of CPU per 1,024 steps on MPS (much of it launching small MPS
  kernels and waiting on device syncs; CUDA launches are cheaper). Env side only
  (`tools/bench_polybots_vector.py --trainer-wrappers`): 0.205 ms of main-process CPU per env step through the pipes,
  0.154 ms with `--shm-privileged-obs`.
- Exact-width trimming (no rounding) was slower on MPS (145 SPS): MPS compiles kernels for every new shape. Hence
  the rounding to multiples of 32.

## Beyond one trainer process

The main thread is the next limit (about 2–3k SPS). What would lift it, in order of effort: overlapping the main
thread's work with the workers' (the existing `--overlap-rollout` double buffering, not yet combined with the new
flags); fewer per-step Python info fields; several actor processes, each batching its own envs' inference and
sending finished rollouts to the learner (the design of the kevinz917 bot); and the Rust encoder of
docs/polybots-engine.md "What would need Rust to go further".
