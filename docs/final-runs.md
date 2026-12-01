# Final runs: one page per account

Each credit is its own account or subscription and cannot be pooled, so each run lives on one account with its
own budget. Scripts: `cluster/azure/` (Azure only) and `cluster/cloud/` (any Ubuntu VM). Background and options:
docs/azure.md. Nothing below has run on Azure yet; the first VM's benchmark is the first real measurement.

| Account | Budget | Run | Experiment name |
|---|---|---|---|
| Devin Azure | $200 | **A**: distilled champion checkpoint → PPO on polybots-engine with the league | `polybots_az_A_distill_s1` |
| Kevin Azure | $200 | **B**: the same recipe, seed 2 (or one variant) | `polybots_az_B_distill_s2` |
| Kevin AWS | $100 | **Control**: the same PPO from riders 8M, no distillation | `polybots_aws_C_riders_s1` |
| Devin Azure | $100 | **Reserve**: extend the best run, final evaluations, hosting the arena bot | |
| Devin / Kevin Modal | $30 + $30 | benchmarks and smoke tests only | |

**Not in this PR:** the AWS scripts (`cluster/aws/`) and the Modal benchmark app follow in a separate PR. Until
then the control run and the Modal benchmarks wait; the Azure benchmark (step 4, about $0.10 on Spot) is the
measurement before the long runs.

**Init checkpoint.** `INIT_FROM` (three files: `X.cleanrl_model`, its `.action_interface.json` and, if it has one,
`.privileged_critic.pt`). Runs A and B use the distilled champion from the distillation session; if it does not
beat riders 8M on the polybots diagnostic, A and B start from riders (`runs/riders8m/riders_final_4m.cleanrl_model`,
no saved critic, so the launcher gives it 500k steps of critic-only warm-up). League opponents must have the
learner's interface; `LEAGUE_GLOB` lists ours (default: the init checkpoint itself). Playing the kevinz champion as
a league opponent needs the opponent hook from the distillation branch; until that is merged, the league is the
rush bot, the init checkpoint and the run's own snapshots.

## Before anything: what to request now

Free-trial and Azure for Students subscriptions **cannot use GPUs or raise quotas** until upgraded to
pay-as-you-go (portal → Subscriptions → *Upgrade*). Read the offer's terms first: a free trial keeps its unused
credit after the upgrade; check what an Azure for Students upgrade does to the student credit before you do it.

Checklist per subscription (run each line; `<sub>` is the subscription name or id):

1. `az account show --subscription <sub> -o table`: the right account, state *Enabled*.
2. Quotas in West US 2:
   `az vm list-usage --subscription <sub> --location westus2 -o table | grep -Ei "Total Regional|Spot|Low-priority|NCds|RTX"`
   - **GPU family**: "Standard NCdsRTXPRO6000BSEv6 Family vCPUs" must be ≥ 36 (pay-as-you-go VMs).
   - **Spot**: "Total Regional Spot vCPUs" (also shown as Low-priority) must be ≥ 36; it is separate from the
     family quota.
   - **Regional total**: "Total Regional vCPUs" ≥ 36.
3. Raise what is short: portal → **Quotas** → **Compute** → region West US 2 → the family (or "Total Regional Spot
   vCPUs") → **New quota request** → 36. Upgraded pay-as-you-go subscriptions usually get small GPU increases;
   a refusal needs a support ticket ("ML research, one Standard_NC36ds_xl_RTXPRO6000BSE_v6, 36 vCPUs, Spot").
4. **Fallback order** when the GPU quota is not granted (try the next size; each needs its own family quota):
   1. `Standard_NC36ds_xl_RTXPRO6000BSE_v6` (default; $1.44/h, Spot $0.29–0.32/h in West US 2, Azure's price
      API 2026-11-30)
   2. `Standard_NC16as_T4_v3` (16 vCPUs, T4; $1.20/h, Spot ~$0.40) or `Standard_NC8as_T4_v3` (8 vCPUs)
   3. `Standard_NC24ads_A100_v4` (24 vCPUs, A100; $3.67/h, Spot $0.68–0.75)
   4. **CPU only** (no GPU quota at all, or a subscription that cannot be upgraded): the largest general-purpose
      size the regional vCPU quota allows, e.g. `Standard_D16as_v5` / `Standard_F16s_v2`. The CPU learner gives
      roughly 100–300 SPS: good for smoke tests and runs of a few million steps, not for the main runs.
   Prices: `bash cluster/azure/price.sh <size> westus2`.

## Run A (Devin, Azure $200) and Run B (Kevin, Azure $200)

Kevin: the same steps on your Mac with your subscription; use run B's name and `SEED=2`. Replace `<sub>`, `<ip>`
and the e-mail.

**On the Mac** (once: `brew install azure-cli`, an SSH key in `~/.ssh/id_ed25519.pub`, this branch checked out):

```bash
az login
```
```bash
bash cluster/azure/budget.sh --subscription <sub> --amount 200 --email <your e-mail>
```
```bash
bash cluster/azure/create_vm.sh --subscription <sub> --spot
```
(`--no-spot` if Spot is refused; `--size ...` for a fallback size; `--dry-run` to see the commands first.)
```bash
bash cluster/cloud/push_code.sh azureuser@<ip>
```
```bash
ssh azureuser@<ip> mkdir -p polyAI/runs/init
```
```bash
scp <init checkpoint>.cleanrl_model* azureuser@<ip>:polyAI/runs/init/
```

**On the VM** (`ssh azureuser@<ip>`):

```bash
cd polyAI && bash cluster/cloud/bootstrap.sh && .venv/bin/wandb login
```
```bash
nvidia-smi
```
(If it fails, run the `az vm extension set ... NvidiaGpuDriverLinux` line `create_vm.sh` printed, on the Mac, then
reboot the VM.)
```bash
INIT_FROM=runs/init/<init>.cleanrl_model bash cluster/cloud/benchmark.sh --price-per-hour 0.32
```
It prints the end-to-end SPS and the dollars per million steps. Then start the run with the budget cap (the SPS
from the benchmark, the price you pay, and what the account has spent so far from the portal's Cost analysis):

```bash
EXP_NAME=polybots_az_A_distill_s1 SEED=1 INIT_FROM=runs/init/<init>.cleanrl_model \
  BUDGET_USD=200 PRICE_PER_HOUR=0.32 BENCH_SPS=<from the benchmark> SPENT_USD=<so far> \
  WANDB_UPLOAD=1 AUTO_DEALLOCATE=1 bash cluster/cloud/launch.sh start
```
It prints the step target that fits 90% of the budget. The guard stops training (with a checkpoint) once the
training time has cost `STOP_AT_USD`, then the evaluation runs, the checkpoint goes to W&B and the VM deallocates;
the remaining 10% covers the evaluation and slack. `bash cluster/cloud/launch.sh status` shows progress. The guard
counts only training time at the price you gave: if Spot prices rise, watch the budget e-mails.

**On the Mac, while it runs** (restarts the VM after Spot evictions; stops when the run is done):

```bash
bash cluster/azure/keep_running.sh --subscription <sub>
```

## Results (every run)

```bash
bash cluster/cloud/fetch_results.sh azureuser@<ip> <EXP_NAME>
```
Then, on a branch (CLAUDE.md rules 3, 4, 8): `git add outputs/evaluations/polybots_diag_<EXP_NAME>_*`, add
`outputs/experiments/<EXP_NAME>.json` (copy `polybots_recipe_league4m_400k_mac.json` and edit it), add the
`docs/experiments.md` row (who ran it, the folder, the paired difference from `paired.json`, labelled *polybots
diagnostic*), commit, open a PR for the other person to review. The checkpoint is in W&B as `<EXP_NAME>`
(`WANDB_UPLOAD=1`, with its privileged critic): `tools/wandb_checkpoint.py download <EXP_NAME>:latest --dest runs/<EXP_NAME>`.

## Teardown (every Azure run, after the results are home)

```bash
az group delete --subscription <sub> --name polyai-rg --yes
```
The deallocated VM's disk keeps costing about $1 a day until the group is deleted.

## Reserve (Devin, Azure $100)

After A, B and the control: extend the best run (`launch.sh start` with the same `EXP_NAME` on a VM holding its run
directory resumes it; give `BUDGET_USD=100`, `SPENT_USD=0` on the reserve subscription), run final evaluations, or
host the arena bot. Same budget, quota and teardown steps as above.

## Control (Kevin, AWS $100) and Modal benchmarks

Waiting for the follow-up PR (`cluster/aws/`, Modal app). What to request now on AWS: the EC2 Service Quotas
"Running On-Demand G and VT instances" and "All G and VT Spot Instance Requests", both in vCPUs and both 0 on most
new accounts; ask for 16 (g5.4xlarge) or 32 (g5.8xlarge) in us-east-1. On Modal: `pip install modal` and
`modal token new` (the token stays in Modal's own config).
