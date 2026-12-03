# Compute (infra owns this file)

Subscription `Azure for Students`. New mission VMs are in resource group `polyai-mission` (on-demand, not Spot: Spot
quota is 3 vCPUs/region). Budget: **$100 total mission spend** (raised by the user ~05:20Z Dec 3; was $60). Running total at 12:50Z: ~$50.0 spent (06:47Z ~$22.8 + 6.05 h x $4.49);
after the finals (~14:15Z) only eval + train stay up (~$0.75/h); deallocated VMs cost ~$0.03/h each for disk + IP. Projected ~$58-60 at 20:28Z.
x1-x6 (rg polyai-mission) created 06:45Z on the user's direct approval; SSH <ip> only from creation.

| Machine | Region | Size | IP | Owner | $/h | Status | Notes |
|---|---|---|---|---|---|---|---|
| polyai-train | westus2 (rg polyai-rg) | D8als_v7 (8 vCPU, 16 GB) | <ip> | search (offered 07:10Z) | 0.322 | search: f3 with 8 worlds, 4 procs (memory-bound), from ~09:30Z | search left ~/polyAI-search2, ~/engine-fast-patched, ~/tq/out (copied to Mac; harmless) | has W&B login (only VM that does; never copy ~/.netrc). Patched engine (export_state) installed 00:25Z in ~/polyAI/.venv and ~/polyAI-search/.venv | queued 09:20Z: f3 8 worlds, f3 K=48, timed halving, timed f3 + budget check, f3 DEV-2 5151-5200 (search)
| polyai-rl2 | westus3 | D8als_v7 | <ip> | search from ~04:25Z (rl before) | 0.322 | DEALLOCATED (finals f2+f3+f3b done + copied) | search output copied to mission/handover/rl2_sq_out_0300 |
| polyai-imit | eastus2 | D8als_v7 | <ip> | rl (from 07:10Z; search, value, imitation before) | 0.322 | DEALLOCATED 13:27Z (finals f3 done + copied) | |
| polyai-eval | centralus | D8als_v7 | <ip> | evaluator | 0.322 | DEALLOCATED 13:44Z (finals done, copied to the Mac; evaluator done) | apt mirror switched to us.archive.ubuntu.com (azure mirror was 200 KB/s); code = evaluator branch 1f14da13 |
| polyai-value | westus | D8als_v7 | <ip> | search (value before) | 0.378 | DEALLOCATED (finals f3 done + copied) | |
| polyai-search | southcentralus | D8als_v7 | <ip> | search | 0.385 | DEALLOCATED ~13:30Z (finals f3 done + copied) | | now: timed finalists, 7 procs (search, 09:25Z)
| polyai-x1 | eastus | D8als_v7 | <ip> | search | 0.322 | DEALLOCATED 13:18Z (finals f3 done + copied) | |
| polyai-x2 | northcentralus | D8als_v7 | <ip> | search (deep + successive halving, depth sweep) | 0.322 | DEALLOCATED ~13:30Z (finals f3 done + copied) | | now: timed finalists, 7 procs (search, 09:25Z)
| polyai-x3 | canadacentral | D8als_v7 | <ip> | rl ~08:10-09:10Z, then search | 0.358 | DEALLOCATED (finals f3 done + copied) | |
| polyai-x4 | swedencentral | D8als_v7 | <ip> | search (rl 06:55-07:55Z) | 0.344 | DEALLOCATED ~13:30Z (finals f3 done + copied) | northeurope refused the size (preflight) | now: timed finalists, 7 procs (search, 09:25Z)
| polyai-x5 | uksouth | D8als_v7 | <ip> | search (imitation before; #2 stopped) | 0.374 | DEALLOCATED 12:49Z (finals f2 done + copied) | |
| polyai-x6 | westeurope | D8als_v7 | <ip> | search (rl 06:55-07:55Z) | 0.389 | DEALLOCATED (finals f3 done + copied) | | now: timed finalists, 7 procs (search, 09:25Z)

Phase 3 (mission/plan-phase3.md): x1-x3 search, x5 imitation, x4 + x6 rl. **From 17:00Z all VMs go to the finals.**

## Phase 2 schedule (from plan-phase2.md section 2; infra enforces)

One search process per vCPU minus one (7 per VM); plain-policy evaluations take minutes and slot in between.
A 100-game search test is about 40-60 min on one VM. Infra checks `load.sh` hourly and fills any idle VM with the
"filler" column: the next pending replication on seeds 51-100, or more rank-1 data.

| Machine | 00:30-03:00 | 03:00-06:00 | 06:00-10:00 | 10:00-14:00 | 14:00-16:00 | 16:00-18:00 | Filler |
|---|---|---|---|---|---|---|---|
| polyai-train | rl-03 2M check (00:10-00:30; H3 closes unless it beats B0), then rank-1 data, 7 procs | plain-student DEV gate (03:00-03:30), then rank-1 round-2 data if passed, else replications | f2 + student (round 1/2) tests | replications of adopted variants, seeds 51-100 | stack DEV confirm | final held-out shard | rank-1 data |
| polyai-imit | rank-1 data, 7 procs; filter code; training 02:30-03:00 (4 threads, data continues on 3) | f2 + student vs sample seeds 1-50 (if gate passed), else rank-5/3 replications | round-2 training and test | stack runs | stack DEV confirm | final held-out shard | rank-1 data |
| polyai-rl2 | search-22..24 and search-30 extensions (running) | rank 5 test (sampled replies) | replications seeds 51-100 (ranks 2, 3, 5) | stack runs | stack DEV confirm | final held-out shard | replications |
| polyai-search | search-30 then search-31 (8 worlds) | rank 2 test (03:00-04:30), its replication (04:30-05:30) | rank 4 test and replication | stack runs | stack DEV confirm | final held-out shard | replications |
| polyai-value | value-04 (a) v3 and (b) ensemble, to about 02:30; then rank 3 (lambda 0.5 and 1.5, 4 procs each) | rank 3 continues; rank 6 if value-04(b) is +3 or more, else rank 3 replication | rank 6 test or rank 7 fair test | stack runs | stack DEV confirm | final held-out shard | replications |
| polyai-eval | f2 guards (rush, snapshot:B0, sample seeds 51-100) and B1 sample seeds 13-50, to about 01:30; then **bank held-out f2 and B0** (section 3) | held-out f2 continues to about 07:00 | independent re-grading of every adopted variant (two-stage rule) | re-grading, leaderboard | finalist DEV confirm | final held-out shard | held-out f2 |
| Mac (5 search procs + coordinator) | search-32/33 (f2 + q25, keep-argmax); evaluator's 10-min timeout check | search-19 (temperature 2 on f2) for rank 4; rank 7 oracle gate if its code is ready | rank 7 gate or rank-4 replications | coordinator builds the stack branch (12:00) and runs its seeds 1-50 smoke | spare capacity for reruns | report and commit folders | f2 extensions |

Key times:

- 03:30 rank-1 go/no-go. 05:30 first verdicts on ranks 2, 3, 5.
- 10:00 last new single-variant test may start.
- 12:00 stack = f2 + every adopted variant, on one branch; 12:00-14:00 the stack vs sample and champion,
  seeds 1-100 both seats (200 games each), paired with f2, spread over 4 VMs.
- 14:00 **freeze**: no code changes after this. 14:00-16:00 DEV confirm of the finalists (rush 100, snapshot:B0 100)
  and the per-game time check.


Coordinator overrides (00:40Z), which take precedence over the table:
- **polyai-train**: search's f2 + q25 first (running, tmux `tq`, ~1-1.5 h), then rank-1 expert-iteration data for imitation and rl.
- **polyai-rl2**: search until ~03:00, then rl's rank-5 test.
- **16:00-18:00**: the final held-out evaluation is sharded across all six VMs for the evaluator (infra sets the shards up).

Enforcement: `mission/idle_watch.sh` flags any VM idle 20 min; infra also checks `load.sh` hourly. An idle VM gets its
filler: each owner keeps an executable `~/filler.sh` on its VM (the next pending replication on seeds 51-100, or more
rank-1 data, detached, <= 7 procs); infra starts it with `nohup ~/filler.sh > ~/filler.log 2>&1 &` and tells the owner.

## Every new VM has

- `~/polyAI`: git clone from a bundle of `claude/world-search-467a10` tip `23305a1` (branch named `claude/mission-infra-87787f`),
  `.venv` (Python 3.12, CPU torch), JDK 11 on PATH (`~/.bashrc`), Java engine compiled.
- polybots-engine v0.2.0 **with the export/import patch** in `.venv` (`engine_fast.Batch.export_state` exists), source `~/polybots-engine`.
  No `rules.json` needed (the engine carries rules v124); Midjiwan data stays on the Mac.
- kevinz917's bot: `~/kevinz-bot/src` (weights, no `.git`/benchmark) and its `polytopia_engine_rs` wheel in `.venv`. Private: never commit/upload.
- B0: `~/polyAI/runs/PolybotsCombat-v0__polybots_az_cpu_oumaji_s1__1__1796109974/model_checkpoint_6832896.cleanrl_model` + `.action_interface.json`, `.privileged_critic.pt`, `.resume.pt`.
- Fog critic: `~/polyAI/fog_critic_oumaji_s1.pt` (+ `.json`).
- No W&B login, no credentials. The Azure CLI is installed but not signed in.

## Use

```bash
ssh azureuser@<ip>
# your own code (from your worktree on the Mac; keeps .venv, runs/):
bash cluster/cloud/push_code.sh azureuser@<ip>
# env for every job:
cd ~/polyAI && export KEVINZ_BOT_SRC=$HOME/kevinz-bot/src OMP_NUM_THREADS=1
# start detached, survive logout:
tmux new -d -s job1 'cd ~/polyAI && KEVINZ_BOT_SRC=$HOME/kevinz-bot/src OMP_NUM_THREADS=1 .venv/bin/python tools/... > ~/job1.log 2>&1'
# copy results back through the Mac:
scp -r azureuser@<ip>:polyAI/outputs/evaluations/<folder> outputs/evaluations/
scp -3 azureuser@<ipA>:path azureuser@<ipB>:path    # VM to VM via the Mac
```

Load of every VM in one sweep: `bash /Users/devin/repos/polyAI/mission/load.sh [polyai-name ...]` (IDLE = 1-min load < 1).

Stop a VM (keeps the disk and results; only the coordinator decides): `az vm deallocate -g polyai-mission -n <name>`;
restart: `az vm start -g polyai-mission -n <name>` (the public IP is static Standard SKU, it stays the same).

## Smoke test (passed = "ready")

2 games `tools/evaluate_polybots.py` B0 vs `champion_polybots` (DEV settings, seed 1, both seats) ~2 s, and 1 game
`tools/search_polybots.py --worlds 4 --k 8 --reply-model champion --fog-critic fog_critic_oumaji_s1.pt` ~8 s.

**Stopping jobs:** killing a tmux session kills the jobs in it (SIGHUP). To stop a queue, kill only its driver
(e.g. the `xargs` process: `pkill -f "xargs -P"`), or start jobs with `nohup`/`setsid` if they must outlive the session.

## Fillers in place

- polyai-train (02:20Z, infra): value's filler (f2 traced vs champion:sample, seeds 51-100, rank-3 baseline) on 3 procs,
  `setsid ~/valfill.sh`, code copy ~/polyAI-mat (ae00c03), out ~/value/out/f2_traced_vs_sample_s51_p*, done lines in ~/value/done.log.
- f2 vs champion seeds 51-100 baseline: polyai-search ~/q/out/f2_champ_s* (search filler, started 01:10Z). Do not duplicate.
- polyai-imit: imitation's rank-1 filler disabled (rank 1 closed 02:00Z).
- polyai-imit: `~/filler.sh` = 7 detached rank-1 data procs (tmux fill_w*, new seeds each run). Plan: data to ~02:15Z, then
  training (4 threads) + plain gate eval ~02:15-03:15Z with 3 fill procs started by imitation.
- polyai-train: tmux `exitwait` (rl) waits for search's `tq`, then starts imitation's 7 rank-1 data procs (exit_w20..26, ~1 h).
- polyai-rl2, polyai-search: `~/filler.sh` = f2 vs champion, seeds 51-100, nohup, 7 procs, skips finished blocks (search).
- polyai-rl2 handover at 03:00Z: infra runs `pkill -f "python tools/search_"` (kills the jobs), copies `~/sq/out` to the Mac for search,
  tells rl the VM is free. Note: on these VMs killing xargs (or tmux) kills its jobs too.
- polyai-value: `~/filler.sh` = f2 traced vs champion:sample, seeds 51-100, 7 procs (nohup), logs to `~/value/done.log`;
  the seeds 51-100 baseline for rank-3 replications. Value's queue (tmux v3 -> ens -> mat) runs to ~05:00Z.
- polyai-eval: `~/filler.sh` (idempotent) starts tmux `hoqueue` (held-out f2/B0, `xargs -P 7`, takes no new chunks after 07:00Z);
  already queued behind the f2 DEV guards (8 workers to ~02:30Z).

## Final held-out evaluation (16:00-18:00Z, all six VMs)

Template from the evaluator (finalists named by the coordinator ~14:00Z; exact per-VM list follows then):
`cd ~/polyAI_stack && KEVINZ_BOT_SRC=~/kevinz-bot/src OMP_NUM_THREADS=1 .venv/bin/python tools/search_champion_candidates.py <finalist flags> --model-path <B0> --learner-tribe oumaji --map 1 --seats 1 2 --opponents <opp> --first-seed S --seeds 10 --eval-id fin_<name>_<opp>_S --output-root ~/evalfin`
Shards: 10-seed chunks of 20001-20100 per opponent. Prep (infra, by 15:30Z): put the stack branch at `~/polyAI_stack` on every VM (never touch polyai-eval's `~/polyAI_f2`: f2 at 35b4bc9, used by the held-out queue until 07:00Z or `~/ho_done`)
(`git clone` from a bundle, `.venv` symlinked to `~/polyAI/.venv`, patched engine checked), smoke one chunk per VM.

## SSH access: Stanford range only (current rule)

Since ~03:40Z Dec 3 (user approved, applied by the coordinator): every VM's `default-allow-ssh` (port 22) allows only
**<ip>** (Stanford's NAT block, covers all three Mac egress addresses seen). Mac IP rotations within Stanford
need no action. If ssh still times out (e.g. the Mac is off the Stanford network), tell the coordinator the output of
`curl -s https://api.ipify.org`. No automated rule changes. History below.

### History: SSH restricted to the Mac's /32s (02:18Z Dec 3, user-approved "restrict to Macs address")

Each VM's NSG rule `default-allow-ssh` (port 22) now allows only the Mac's two public egress IPs, **<ip> and
<ip>** (Stanford NAT; the Mac alternates between them about every 50 min, seen in every VM's sshd log).
03:36Z: the Mac moved to a third Stanford NAT address, **<ip>**, added to all six (ssh verified). If ssh times out again, the Mac's IP has changed: send the coordinator the output of `curl -s https://api.ipify.org`; the coordinator re-points the rules (no automated rule changes). No IP guard runs: `ssh_ip_guard.sh` never started (blocked by the permission check) and stays disabled; the three /32s stay as they are until the user chooses manual updates or the Stanford range.
Nothing else in the NSGs was changed. Verified: ssh from the Mac works to all six; bot login attempts dropped to 0.

If ssh times out from the Mac (its IP changed), find the new IP (`curl -s https://ifconfig.me` on the Mac or the Azure portal)
and re-point every rule (add the new /32; `'*'` reopens to everyone):

```bash
for p in polyai-mission:polyai-rl2 polyai-mission:polyai-imit polyai-mission:polyai-eval polyai-mission:polyai-value \
         polyai-mission:polyai-search polyai-rg:polyai-train; do
  az network nsg rule update -g ${p%%:*} --nsg-name ${p##*:}NSG -n default-allow-ssh \
     --source-address-prefixes <ip> <ip> <NEW_IP>/32 -o none; done
```

Note (04:30Z): search saw `scp` to polyai-eval report success without writing the file; infra's test scp to it worked
(disk 13% used). If it happens, check the remote path exists, or use `ssh host 'cat > path' < file`.

## f3 command (search, for fillers; code claude/world-search-467a10 @ 91497dd in ~/polyAI-s5 on search's VMs)

`cd ~/polyAI-s5 && KEVINZ_BOT_SRC=~/kevinz-bot/src OMP_NUM_THREADS=1 ~/polyAI/.venv/bin/python tools/search_champion_candidates.py --model-path ~/polyAI/runs/PolybotsCombat-v0__polybots_az_cpu_oumaji_s1__1__1796109974/model_checkpoint_6832896.cleanrl_model --learner-tribe oumaji --opponents <opp> --first-seed <s> --seeds <n> --k 32 --worlds 4 --reply --reply-model champion --terminal critic --replay-missing stop --replan-on decisions --fog-critic ~/polyAI/fog_critic_oumaji_s1.pt --champion-value mix --two-ply --eval-id <id> --output-root <dir>`
Already done (do not rerun): f3 vs champion_polybots:sample seeds 5151-5200 (DEV-2 stage 2, polyai-value). Check the registry before any filler.

### Finals stack staged (infra, 11:36Z)
`~/polyAI_stack` on all 12 VMs at **1b4651d** (claude/mission-fastpaths: f3 + Kevin's fast paths; 40783e1 was wrong, only eval folders). In each:
- `.venv` -> `~/polyAI/.venv`
- `pol_env/Tribes/out` -> `~/polyAI`'s build
- `runs/<B0 dir>` -> `~/polyAI`'s, plus sidecars
- `fog_critic_oumaji_s1.pt` linked

engine_fast export_state + import_state True on all 12. Re-stage only if search names a later commit before 16:30Z.

Finalist command (from search):
`cd ~/polyAI_stack && PATH=/usr/lib/jvm/java-11-openjdk-amd64/bin:$PATH KEVINZ_BOT_SRC=$HOME/kevinz-bot/src OMP_NUM_THREADS=1 POLYVISION_FAST_CHAMPION=1 POLYVISION_FAST_ENCODER=1 ~/polyAI/.venv/bin/python tools/search_champion_candidates.py --model-path $HOME/polyAI/runs/PolybotsCombat-v0__polybots_az_cpu_oumaji_s1__1__1796109974/model_checkpoint_6832896.cleanrl_model --learner-tribe oumaji --opponents <opp> --first-seed S --seeds N --k 32 --worlds 4 --reply --reply-model champion --terminal critic --replay-missing stop --replan-on decisions --fog-critic $HOME/polyAI/fog_critic_oumaji_s1.pt --champion-value mix --two-ply --turn-deadline 24 --max-replans 8 --cap-fallback plan --eval-id fin_<opp>_sS --output-root ~/evalfin`
Finals launcher v2 (evaluator, notes finals/): `~/fin_launch.sh` (7725598e), `~/shards_1700.tsv` (e3aa1435), `~/shards_1430.tsv` (335b0aae), `~/f2_35b4bc9.tgz` (f2 arm) on all 12 VMs 11:55Z; old shards.tsv deleted. Arms f3, f2, b0. Launch `bash ~/fin_launch.sh polyai-<vm> ~/shards_1700.tsv 7` (or shards_1430 if the coordinator confirms 14:30 at 14:00) ONLY after the evaluator's GO; clear the VMs first. P=7 OK (f3 proc ~1.6 GB).
Evaluator GO received 11:43Z (smoke on train: b0, f2 reproduce banked games; f3 slowest turn 16.2 s). Waiting on the coordinator's 14:00 choice: 14:30 -> shards_1430.tsv, 17:00 -> shards_1700.tsv; P=7. Every VM must be empty of other jobs at launch.
Clearance rule (coordinator, sent 11:45Z to rl/search/imitation/value): no new jobs after 13:30Z unless done by 14:20Z; everything done or stoppable by 14:25Z. Exempt: value H4c and imitation watch-moves arms (end ~13:00-13:30). Coordinator confirms 14:30 vs 17:00 at 14:00Z.
Search ETAs (11:44Z): rl2 K=48 ~12:00, x6 dl26hfpC ~12:00, x2 dl26hfpC ~12:15, x5 f3w8C ~12:30. rl x1/imit ceiling split ~12:30. Free from then until the finals: fillers must end by 14:20Z.
Finals v3 (12:00Z): f2+B0 arms running (evaluator, tmux fin_shards_f2b0, ~90 min): train 7, eval 7, rl2 2, x5 2. Don't reuse those 4 VMs until ~/evalfin/DONE_fin_shards_f2b0. The f3 slot is one file on all 12 VMs: `bash ~/fin_launch.sh polyai-<vm> ~/shards_f3.tsv 7` (launcher 2ebd205f, shards_f3 4701edef; 160 shards, ~75 min). Use P=7 minus any f2b0 procs still on that VM. shards_1700/1430 deleted.
f2/B0 finals arms launched 11:47Z, ETA ~13:25Z. Infra filler (coordinator's default): the finalist (1b4651d) vs champion_polybots:sample on DEV-2 5101-5150, tmux dev2fill, out ~/dev2fill. x6 runs 5101-5125, x2 runs 5126-5150, each starting when search's dl26hfpC ends (~12:00/12:15); ~1 h, done well before 14:20. Free after ~12:30: rl2 (6 procs beside f2b0), x1, imit.
Early f3 finals (evaluator, coordinator's request, ~11:55Z): fin_shards_f3 running on rl2 (5 procs beside 2 f2b0); evaluator's watcher starts it on x1 and imit (7 procs) once their other jobs end. No new jobs on x1/imit. At slot time infra launches fin_shards_f3 only on the other 9 VMs: train, eval, x5 (after f2b0), value, search, x2, x3, x4, x6.
FREEZE 12:46Z (coordinator): finalist 1b4651d, finals started now. f3 finals running: x2 x3 x4 x6 search value (infra P=7), rl2 5 + x1 7 (evaluator), imit (evaluator's watcher). x5: auto-launch after search stops f3w8C. train/eval: auto-launch P=7 at DONE_fin_shards_f2b0. The DEV-2 filler was stopped (partial, diagnostic, ~/dev2fill on x2/x6).
12:49Z: x5 gets no f3 (evaluator moved its 14 shards to rl2, tmux fin_shards_f3b). infra's stray x5 launch was killed; partials are in x5:~/evalfin_x5_stray (none finished). x5 is free (f2b0 done 12:38). f3 arm ETA ~14:15Z.
Deallocation rule (coordinator 12:50Z): deallocate (not delete) a VM once its finals shards are done AND the evaluator confirms it copied the results. Keep polyai-eval until the final report; keep polyai-train (Devin decides). No disk or resource-group deletion. Log each deallocation here.
- 12:49Z polyai-x5 DEALLOCATED (evaluator copied 9 fin_f2 shards; disk kept, incl. ~/evalfin_x5_stray partials).
- 13:18Z polyai-x1 DEALLOCATED (evaluator copied 13 f3 shards; search's stray dl26hfpC partials in ~/sx/out on its disk).
- 13:27Z polyai-imit DEALLOCATED (evaluator copied; 13 finals summaries on disk)
- 13:28Z polyai-search DEALLOCATED (evaluator copied; 13 finals summaries on disk)
- 13:28Z polyai-x4 DEALLOCATED (evaluator copied; 14 finals summaries on disk)
- 13:28Z polyai-x2 DEALLOCATED (evaluator copied; 13 finals summaries on disk)
- 13:29Z polyai-value DEALLOCATED (evaluator copied; 13 finals summaries on disk)
- 13:33Z polyai-x3 DEALLOCATED (evaluator copied; 14 finals summaries on disk)
- 13:33Z polyai-x6 DEALLOCATED (evaluator copied; 14 finals summaries on disk)
- 13:39Z polyai-rl2 DEALLOCATED (evaluator copied; 36 finals summaries on disk)

### State after the finals (13:40Z)
- 10 VMs DEALLOCATED: x1, x2, x3, x4, x5, x6, imit, value, search, rl2. Disks and IPs kept, no deletions, results still on the disks.
- Still running: polyai-eval (until the evaluator's final report) and polyai-train (Devin decides).
- Spend: ~$52.7 at 13:40Z = $50.0 at 12:50Z + ~$2.1 for the 10 VMs until each was deallocated + ~$0.6 for train/eval.
- From here: ~$1.0/h (eval + train ~$0.72/h, 10 parked disks/IPs ~$0.30/h). Projected **~$60 at 20:28Z**, within the $100 budget.
- 13:44Z polyai-eval DEALLOCATED (evaluator copied; 46 finals summaries on disk)
- 13:44Z: only polyai-train is running now (~$0.37/h + 11 parked disks/IPs ~$0.33/h, ~$0.70/h). Projected ~$57.5 at 20:28Z. Infra is standing by.
- 13:51Z: evaluator finished (finals fully collected, report written). polyai-train is idle but kept running (Devin decides; RG polyai-rg). All other 11 VMs deallocated.

## Phase 4 (from 17:56Z Dec 3; deadline 02:30Z Dec 4, all VMs except train deallocated by 02:15Z)
- 17:56Z: Devin approved (directly in the infra session) starting the 11 deallocated mission VMs. All 11 running by 17:57Z, all 12 reachable over SSH by ~18:05Z (search and eval were slow to boot). NSG unchanged (<ip>, port 22).
- Allocation (coordinator): search -> search, x1, x2, x3 | value -> value, x4 | rl -> rl2, train | imitation -> imit | evaluator -> eval, x5, x6. Teams launch their own jobs; 7 single-thread procs per VM. From 23:15Z every VM serves the evaluator's finals.
- Code: the tips of claude/mission-fastpaths d76b3eb, mission-fast2 cb645fb, h1-tactical 10b5422, mission-h2-health ac4ca3a, mission-rl-us e077a9b and mission-eval-76a9dd d1dc376 are fetched into ~/polyAI_stack as refs/remotes/mac/<branch> on all 12 VMs, with no checkout (~/polyAI_stack HEAD stays at 1b4651d). Ask infra to refresh them after new commits.
- Spend projection (18:05Z): ~$55.6 at 17:50Z + 12 VMs x ~$0.37/h x 8.25 h (to 02:15Z) ~ $36.6 + disks/IPs ~$0.3 -> **~$92.5 at 02:15Z**. Alert line $95, hard ceiling $100. Little slack: each extra VM-hour past 02:15Z costs ~$0.37. Next projection ~20:00Z.
- 18:08Z up/down: all 12 RUNNING and reachable. train <ip> (rl) | rl2 <ip> (rl) | search <ip>, x1 <ip>, x2 <ip>, x3 <ip> (search) | value <ip>, x4 <ip> (value) | imit <ip> (imitation) | eval <ip>, x5 <ip>, x6 <ip> (evaluator). search and eval timed out on SSH until ~18:05Z (slow boot; NSG unchanged, IPs unchanged).
- 18:10Z evaluator: eval, x5 and x6 are busy (7 procs each, ~/h0: h0_q_dev2_eval / h0_q_base_* then h0_chain* queues) until ~20:00Z. Don't schedule anything else on them. From 21:45Z the evaluator also takes search, x1, x2, x3, value and x4 (agreed with the coordinator).
- 18:12Z search: the h1 jobs on polyai-search were restarted on purpose (aligned flags, evaluator's health wrapper). 7 procs each on search, x1, x2 and x3 since 18:09Z, done by 21:45Z at the latest (then the VMs go to the evaluator).
- 18:45Z allocation change (coordinator): polyai-imit moves from imitation to value (fog critic v2 screen). value now has value, x4, imit.
- 18:37Z claude/mission-fast2 at 386ecf1 (the adopted bit-exact speed branch) fetched on all 12 VMs as ~/polyAI_stack refs/remotes/mac/claude/mission-fast2 (no checkout).
- Allocation change (coordinator), effective ~19:30Z when value's in-play test ends: polyai-imit and polyai-x4 -> imitation (composition arm H4); polyai-value -> evaluator unless value reports a reason to keep it. Everything else unchanged.
- Schedule change (coordinator, 18:45Z): screening ends 22:00Z (screening VMs -> evaluator); FREEZE 23:45Z; finals 23:45Z-01:50Z on all 12 VMs; deallocate each VM after the evaluator confirms its results are copied; all deallocated by ~02:15Z except polyai-train (Devin decides).
- Spend projection (18:50Z): Azure Cost Management has booked $47.2 so far (Dec 1 $5.6, Dec 2 $13.7, Dec 3 $27.9 partial; it lags several hours, so our running estimate is the operative figure). Running estimate ~$59.6 at 18:45Z ($55.6 at 17:50Z + 12 VMs x $0.37/h x ~0.9 h). Ahead: 12 VMs x $0.37/h x 7.1 h to 01:50Z = $31.4; deallocation tail 01:50-02:15Z (11 VMs x ~0.4 h avg) ~$1.6; train 01:50-02:15Z + parked disks/IPs ~$0.4. **Projection ~$93.0 at 02:15Z**, under the $95 alert line with ~$2 slack. Every VM-hour past 02:15Z costs ~$0.37; if the finals overrun 01:50Z by more than ~20 min on all VMs, the projection crosses $95. Next projection ~20:45Z.
- Tail rules (coordinator, 18:50Z): deallocate each VM as soon as the evaluator confirms its finals shards are copied (don't wait for 01:50Z). If the running projection passes $97, tell the coordinator at once (it can cut a screening arm or a finals robustness arm). Hard cap $100, including polyai-train's time after 02:15Z (Devin decides on train).
- Allocation as of ~19:20Z (coordinator; supersedes the 18:45Z/19:30Z imit/x4 changes): evaluator -> eval, x5, x6, imit, x4, value (imit/x4/value for the TK DEV-2 confirmation) | search -> search, x1, x2, x3 | rl -> rl2, train.
- 20:27Z polyai-search, x1, x2, x3: idle (0 procs, load ~0), RESERVED FOR FINALS. Kept running, not deallocated (coordinator: a restart would need a fresh start approval and the boots were slow). Idle cost ~$1.5/h for the four (~$1.5 at 21:45Z if the evaluator takes them then; ~$5 if idle until 23:45Z). Already inside the projection, which assumes all 12 run.
- Spend projection (20:30Z): Azure has booked $57.3 (Dec 3 now $38.0, still lagging). Running estimate ~$67.1 at 20:27Z ($59.6 at 18:45Z + 12 x $0.37/h x 1.7 h). Ahead: 12 x $0.37/h x 5.4 h to 01:50Z = $23.9, + tail and train/disks ~$2.0. **Projection ~$93.0 at 02:15Z** (unchanged), under $95. Next ~22:30Z.
- 20:51Z polyai-search DEALLOCATED (Phase 4 ends without finals; idle, nothing pending; disk kept)
- 20:51Z polyai-x1 DEALLOCATED (Phase 4 ends without finals; idle, nothing pending; disk kept)
- 20:51Z polyai-x2 DEALLOCATED (Phase 4 ends without finals; idle, nothing pending; disk kept)
- 20:51Z polyai-x3 DEALLOCATED (Phase 4 ends without finals; idle, nothing pending; disk kept)
- 20:53Z: Phase 4 ends without finals (TK failed DEV-2). eval, x5, x6, imit, x4, value, rl2 are idle (0 procs); waiting on the evaluator's copy confirmation (and rl's for rl2) before deallocating. Running estimate ~$68.9 at 20:51Z; now 8 VMs up (~$3.0/h) + 4 more parked disks.
- 20:52Z polyai-rl2 DEALLOCATED (rl: H3 results copied and committed; weights/data ~/us_students, ~/us_rec stay on the kept disk)
- 20:55Z polyai-eval DEALLOCATED (evaluator copied; disk kept)
- 20:55Z polyai-x5 DEALLOCATED (evaluator copied; disk kept)
- 20:55Z polyai-x6 DEALLOCATED (evaluator copied; disk kept)
- 20:55Z polyai-value DEALLOCATED (evaluator copied; disk kept)
- 20:55Z polyai-imit DEALLOCATED (evaluator copied; disk kept)
- 20:55Z polyai-x4 DEALLOCATED (evaluator copied; disk kept)

### Phase 4 closed (20:55Z Dec 3)
- All 11 mission VMs DEALLOCATED (search, x1, x2, x3 20:51Z; rl2 ~20:52Z; eval, x5, x6, value, imit, x4 20:55Z). Disks and IPs kept, nothing deleted. Only polyai-train (polyai-rg) is running; Devin decides.
- **Final spend estimate: ~$69.1 at 20:55Z** ($67.1 at 20:27Z + 12 VMs to ~20:51Z + 8 VMs to ~20:55Z). Azure last booked $57.3 at 20:30Z (lags). Phase 4 cost ~$13.5 (from $55.6 at 17:50Z).
- From now: ~$0.70/h (train $0.37/h + 11 parked disks/IPs ~$0.33/h). ~$73 at the 02:30Z deadline. At this rate the $100 cap is reached ~16:40Z Dec 5; deallocating train drops it to ~$0.36/h for the parked disks.
