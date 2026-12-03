# Kevin: starting your final runs (run B on Azure, control on AWS)

Everything is merged into `main`. The full runbook is `docs/final-runs.md`; this page is the short version for your
two accounts. Nothing here has run on Azure yet, so the first 20 minutes are a benchmark before any real spend.

| Your account | Budget | Run | Experiment name |
|---|---|---|---|
| Azure | $200 | **B**: distilled champion checkpoint → PPO on polybots-engine (real rules 124), seed 2 | `polybots_az_B_distill_s2` |
| AWS | $100 | **Control**: same PPO from riders 8M, no distillation | `polybots_aws_C_riders_s1` (waits for the AWS scripts PR) |
| Modal | $30 | benchmarks only | |

Devin runs A (same recipe, seed 1) on his Azure. Run B is the second seed, so A and B together tell us whether the
recipe holds up.

## 1. Before you start (can take days, so do it first)

- **Upgrade your Azure subscription to pay-as-you-go** (portal → Subscriptions → Upgrade). Free-trial and Azure for
  Students subscriptions can't use GPUs or raise quotas. Read your offer's terms first: a free trial keeps its unused
  credit after upgrading. After the upgrade you pay for anything past the credit, so set the budget alert in step 3.
- **Request quota in West US 2** (portal → Quotas → Compute → West US 2): 36 vCPUs each for
  "Standard NCdsRTXPRO6000BSEv6 Family vCPUs", "Total Regional Spot vCPUs" and "Total Regional vCPUs".
  If refused, see the fallback sizes in `docs/final-runs.md` (T4, then A100, then CPU-only).
- **AWS (control run):** request the EC2 Service Quotas "Running On-Demand G and VT instances" and "All G and VT
  Spot Instance Requests", 16 or 32 vCPUs, in us-east-1. The AWS scripts come in a follow-up PR.

## 2. On your Mac, once

```bash
git checkout main && git pull
```
```bash
brew install azure-cli
```
```bash
az login
```
You also need an SSH key at `~/.ssh/id_ed25519.pub` (`ssh-keygen -t ed25519` if not) and `wandb login` in our
`.venv` (team `polyai-stanford`).

## 3. Start run B

The starting checkpoint is the distilled champion, `d332k_sp`, which won 9/100 against the champion where riders 8M won 0.
It is being uploaded to W&B as `distill_d332k_sp`. Download it (three files):
```bash
.venv/bin/python tools/wandb_checkpoint.py --entity polyai-stanford --project polyAI download distill_d332k_sp:latest --dest runs/init
```
(If Devin says the distilled checkpoint isn't ready, use riders instead: `league_us_wiki_norules_riders_4m-final:latest`;
the launcher then gives the fresh critic 500k steps of warm-up.)

On the Mac (replace `<sub>` with your subscription name or id, `<ip>` with the VM's address it prints):
```bash
bash cluster/azure/budget.sh --subscription <sub> --amount 200 --email <your e-mail>
```
```bash
bash cluster/azure/create_vm.sh --subscription <sub> --spot
```
```bash
bash cluster/cloud/push_code.sh azureuser@<ip>
```
```bash
ssh azureuser@<ip> mkdir -p polyAI/runs/init
```
```bash
scp runs/init/d332k_sp.cleanrl_model* azureuser@<ip>:polyAI/runs/init/
```

On the VM (`ssh azureuser@<ip>`):
```bash
cd polyAI && bash cluster/cloud/bootstrap.sh && .venv/bin/wandb login
```
```bash
nvidia-smi
```
(If that fails, run the `az vm extension set ... NvidiaGpuDriverLinux` line `create_vm.sh` printed, on your Mac,
then reboot the VM.)
```bash
INIT_FROM=runs/init/d332k_sp.cleanrl_model bash cluster/cloud/benchmark.sh --price-per-hour 0.32
```
It prints the steps/s and dollars per million steps. **Send Devin that line before the long run.** Then:
```bash
EXP_NAME=polybots_az_B_distill_s2 SEED=2 INIT_FROM=runs/init/d332k_sp.cleanrl_model CRITIC_WARMUP=200000 BUDGET_USD=200 PRICE_PER_HOUR=0.32 BENCH_SPS=<from the benchmark> SPENT_USD=<so far, from Cost analysis> WANDB_UPLOAD=1 AUTO_DEALLOCATE=1 bash cluster/cloud/launch.sh start
```
`CRITIC_WARMUP=200000` trains only the critic for the first 200k steps, with the policy frozen. The distilled
checkpoint's critic was fitted on win/loss values (about −1..1), while the training reward is shaped (returns with a
std of about 3), so without it the first updates would learn from a mis-scaled critic.
It stops training (with a checkpoint) at 90% of the budget, evaluates, uploads to W&B and deallocates.
`bash cluster/cloud/launch.sh status` shows progress.

Back on the Mac, keep this running so Spot evictions restart the VM:
```bash
bash cluster/azure/keep_running.sh --subscription <sub>
```

## 4. When it finishes

```bash
bash cluster/cloud/fetch_results.sh azureuser@<ip> polybots_az_B_distill_s2
```
Then, on a branch: commit `outputs/evaluations/polybots_diag_polybots_az_B_distill_s2_*`,
`outputs/experiments/polybots_az_B_distill_s2.json` and the `docs/experiments.md` row (labelled *polybots
diagnostic*, with the paired difference from `paired.json`), and open a PR for Devin.

Delete the resource group, or its disk keeps costing about $1 a day:
```bash
az group delete --subscription <sub> --name polyai-rg --yes
```

## Notes

- Nothing on these runs touches the test pool; all results are diagnostics until a canonical evaluation.
- The kevinz champion isn't a league opponent on Azure yet (it needs their engine and venv on the VM), so the league
  is the rush bot, the starting checkpoint and the run's own snapshots.
- Watch the Azure budget e-mails: the guard counts training time at the price you give it, so a Spot price rise
  isn't caught by it.
