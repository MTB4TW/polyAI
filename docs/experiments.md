# Experiments

One row per trained model. Scores are mean final Turn-10 SPT for deterministic PPO (`ppo_argmax`).
"Canonical" means the full 250-map suite from `tools/evaluate_phase1.py` (4 policies, 5 repeats, seed 42),
so canonical validation rows are paired map-by-map and can be compared with `tools/compare_evals.py`.

How to add a row:

1. Run the experiment with `cluster/run_experiment.sh NAME ARCH STEPS [SEED]` (or evaluate an existing
   checkpoint with `cluster/eval_farmshare.sbatch`).
2. Copy the results back with `tools/fetch_results.sh NAME` and commit the evaluation folder and
   `outputs/experiments/NAME.json`.
3. Compare against the current reference:
   `python tools/compare_evals.py 20260827_phase1_v5_parity002_seed3_16m_terminal_spt_validation_canonical <new eval folder>`
4. Add the row below, newest first. Do not fill in a test score unless a test evaluation was explicitly requested.

Current reference: **v5 PARITY002 MLP, 16M, seed 3** (validation 20.52, test 20.17).

| Date | Name | Arch | Steps | Seed | Ran by | Validation SPT | Δ vs reference (95% CI) | Test SPT | Evaluation | Notes |
|---|---|---|---:|---:|---|---:|---|---:|---|---|
| 2026-11-13 | combined-ep2-local-1m-cpu-seed1 | spatial_resnet_local | 1M | 1 | Devin (Claude agent) | 25.05 | +4.54 [+3.96, +5.14], 205 W / 11 T / 34 L | — | `20261113_combined-ep2-local-1m-cpu-seed1_validation_canonical` | Combined winners `--norm-obs --no-clip-vloss --norm-returns --gamma-per-turn` `--update-epochs 2`; `--torch-threads 6`, 8 envs, CPU. Commit `fe641b7`. Budget 1/16 of the reference's. |
| 2026-11-13 | combined-ep2-local-1m-cpu-seed2 | spatial_resnet_local | 1M | 2 | Devin (Claude agent) | 24.84 | +4.32 [+3.71, +4.90], 187 W / 18 T / 45 L | — | `20261113_combined-ep2-local-1m-cpu-seed2_validation_canonical` | Combined winners `--norm-obs --no-clip-vloss --norm-returns --gamma-per-turn` `--update-epochs 2`; `--torch-threads 6`, 8 envs, CPU. Commit `fe641b7`. Budget 1/16 of the reference's. |
| 2026-11-13 | combined-ep2-local-1m-cpu-seed3 | spatial_resnet_local | 1M | 3 | Devin (Claude agent) | 24.94 | +4.43 [+3.84, +5.00], 198 W / 11 T / 41 L | — | `20261113_combined-ep2-local-1m-cpu-seed3_validation_canonical` | Combined winners `--norm-obs --no-clip-vloss --norm-returns --gamma-per-turn` `--update-epochs 2`; `--torch-threads 6`, 8 envs, CPU. Commit `fe641b7`. Budget 1/16 of the reference's. |
| 2026-11-13 | combined-mb2-local-1m-cpu-seed1 | spatial_resnet_local | 1M | 1 | Devin (Claude agent) | 24.72 | +4.21 [+3.63, +4.78], 189 W / 15 T / 46 L | — | `20261113_combined-mb2-local-1m-cpu-seed1_validation_canonical` | Combined winners `--norm-obs --no-clip-vloss --norm-returns --gamma-per-turn` `--num-minibatches 2`; `--torch-threads 6`, 8 envs, CPU. Commit `fe641b7`. Budget 1/16 of the reference's. |
| 2026-11-13 | combined-mb2-local-1m-cpu-seed2 | spatial_resnet_local | 1M | 2 | Devin (Claude agent) | 25.11 | +4.60 [+3.99, +5.20], 201 W / 12 T / 37 L | — | `20261113_combined-mb2-local-1m-cpu-seed2_validation_canonical` | Combined winners `--norm-obs --no-clip-vloss --norm-returns --gamma-per-turn` `--num-minibatches 2`; `--torch-threads 6`, 8 envs, CPU. Commit `fe641b7`. Budget 1/16 of the reference's. |
| 2026-11-13 | combined-mb2-local-1m-cpu-seed3 | spatial_resnet_local | 1M | 3 | Devin (Claude agent) | 23.67 | +3.15 [+2.57, +3.74], 180 W / 17 T / 53 L | — | `20261113_combined-mb2-local-1m-cpu-seed3_validation_canonical` | Combined winners `--norm-obs --no-clip-vloss --norm-returns --gamma-per-turn` `--num-minibatches 2`; `--torch-threads 6`, 8 envs, CPU. Commit `fe641b7`. Budget 1/16 of the reference's. |
| 2026-11-13 | combined-local-1m-cpu-seed1 | spatial_resnet_local | 1M | 1 | Devin (Claude agent) | 24.76 | +4.25 [+3.63, +4.86], 195 W / 8 T / 47 L | — | `20261113_combined-local-1m-cpu-seed1_validation_canonical` | Combined winners `--norm-obs --no-clip-vloss --norm-returns --gamma-per-turn`; `--torch-threads 6`, 8 envs, CPU. Commit `fe641b7`. Budget 1/16 of the reference's. |
| 2026-11-13 | combined-local-1m-cpu-seed2 | spatial_resnet_local | 1M | 2 | Devin (Claude agent) | 24.33 | +3.81 [+3.22, +4.41], 183 W / 18 T / 49 L | — | `20261113_combined-local-1m-cpu-seed2_validation_canonical` | Combined winners `--norm-obs --no-clip-vloss --norm-returns --gamma-per-turn`; `--torch-threads 6`, 8 envs, CPU. Commit `fe641b7`. Budget 1/16 of the reference's. |
| 2026-11-13 | normobs-local-1m-cpu-seed1 | spatial_resnet_local | 1M | 1 | Devin (Claude agent) | 21.74 | +1.23 [+0.64, +1.82], 130 W / 27 T / 93 L | — | `20261113_normobs-local-1m-cpu-seed1_validation_canonical` | 1M CPU matched-budget sweep (`--norm-obs`; all runs `--torch-threads 6`, 8 envs, JVM limits). vs baseline seed 1: +5.35 [+4.82, +5.88]. Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | normobs-local-1m-cpu-seed2 | spatial_resnet_local | 1M | 2 | Devin (Claude agent) | 21.60 | +1.08 [+0.49, +1.68], 122 W / 35 T / 93 L | — | `20261113_normobs-local-1m-cpu-seed2_validation_canonical` | 1M CPU matched-budget sweep (`--norm-obs`; all runs `--torch-threads 6`, 8 envs, JVM limits). vs baseline seed 2: +5.24 [+4.66, +5.78]. Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | normobs-local-1m-cpu-seed3 | spatial_resnet_local | 1M | 3 | Devin (Claude agent) | 21.93 | +1.41 [+0.81, +2.01], 140 W / 28 T / 82 L | — | `20261113_normobs-local-1m-cpu-seed3_validation_canonical` | 1M CPU matched-budget sweep (`--norm-obs`; all runs `--torch-threads 6`, 8 envs, JVM limits). vs baseline seed 3: +4.63 [+4.07, +5.17]. Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | noclipv-normret-local-1m-cpu-seed1 | spatial_resnet_local | 1M | 1 | Devin (Claude agent) | 23.95 | +3.44 [+2.85, +4.04], 174 W / 18 T / 58 L | — | `20261113_noclipv-normret-local-1m-cpu-seed1_validation_canonical` | 1M CPU matched-budget sweep (`--no-clip-vloss --norm-returns`; all runs `--torch-threads 6`, 8 envs, JVM limits). vs baseline seed 1: +7.56 [+6.96, +8.18]. Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | noclipv-normret-local-1m-cpu-seed2 | spatial_resnet_local | 1M | 2 | Devin (Claude agent) | 22.21 | +1.70 [+1.12, +2.29], 141 W / 20 T / 89 L | — | `20261113_noclipv-normret-local-1m-cpu-seed2_validation_canonical` | 1M CPU matched-budget sweep (`--no-clip-vloss --norm-returns`; all runs `--torch-threads 6`, 8 envs, JVM limits). vs baseline seed 2: +5.85 [+5.30, +6.39]. Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | noclipv-normret-local-1m-cpu-seed3 | spatial_resnet_local | 1M | 3 | Devin (Claude agent) | 17.16 | −3.36 [−3.97, −2.76], 50 W / 17 T / 183 L | — | `20261113_noclipv-normret-local-1m-cpu-seed3_validation_canonical` | 1M CPU matched-budget sweep (`--no-clip-vloss --norm-returns`; all runs `--torch-threads 6`, 8 envs, JVM limits). vs baseline seed 3: −0.14 [−0.70, +0.42]. Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | gammaturn-local-1m-cpu-seed1 | spatial_resnet_local | 1M | 1 | Devin (Claude agent) | 18.19 | −2.33 [−2.98, −1.71], 73 W / 22 T / 155 L | — | `20261113_gammaturn-local-1m-cpu-seed1_validation_canonical` | 1M CPU matched-budget sweep (`--gamma-per-turn`; all runs `--torch-threads 6`, 8 envs, JVM limits). vs baseline seed 1: +1.80 [+1.24, +2.36]. Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | gammaturn-local-1m-cpu-seed2 | spatial_resnet_local | 1M | 2 | Devin (Claude agent) | 20.53 | +0.02 [−0.62, +0.63], 116 W / 17 T / 117 L | — | `20261113_gammaturn-local-1m-cpu-seed2_validation_canonical` | 1M CPU matched-budget sweep (`--gamma-per-turn`; all runs `--torch-threads 6`, 8 envs, JVM limits). vs baseline seed 2: +4.17 [+3.60, +4.73]. Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | gammaturn-local-1m-cpu-seed3 | spatial_resnet_local | 1M | 3 | Devin (Claude agent) | 19.86 | −0.66 [−1.25, −0.08], 96 W / 16 T / 138 L | — | `20261113_gammaturn-local-1m-cpu-seed3_validation_canonical` | 1M CPU matched-budget sweep (`--gamma-per-turn`; all runs `--torch-threads 6`, 8 envs, JVM limits). vs baseline seed 3: +2.56 [+2.02, +3.08]. Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | composed-1m-cpu-seed1 | spatial_resnet_composed | 1M | 1 | Devin (Claude agent) | 19.07 | −1.44 [−1.97, −0.94], 89 W / 22 T / 139 L | — | `20261113_composed-1m-cpu-seed1_validation_canonical` | 1M CPU matched-budget sweep (composed action representation (327k params); all runs `--torch-threads 6`, 8 envs, JVM limits). vs baseline seed 1: +2.68 [+2.23, +3.13]. Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | composed-1m-cpu-seed2 | spatial_resnet_composed | 1M | 2 | Devin (Claude agent) | 17.53 | −2.99 [−3.58, −2.38], 59 W / 21 T / 170 L | — | `20261113_composed-1m-cpu-seed2_validation_canonical` | 1M CPU matched-budget sweep (composed action representation (327k params); all runs `--torch-threads 6`, 8 envs, JVM limits). vs baseline seed 2: +1.16 [+0.61, +1.72]. Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | composed-1m-cpu-seed3 | spatial_resnet_composed | 1M | 3 | Devin (Claude agent) | 17.84 | −2.68 [−3.25, −2.13], 65 W / 22 T / 163 L | — | `20261113_composed-1m-cpu-seed3_validation_canonical` | 1M CPU matched-budget sweep (composed action representation (327k params); all runs `--torch-threads 6`, 8 envs, JVM limits). vs baseline seed 3: +0.54 [+0.03, +1.02]. Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | bigupdate-local-1m-cpu-seed1 | spatial_resnet_local | 1M | 1 | Devin (Claude agent) | 11.98 | −8.54 [−9.13, −7.94], 8 W / 7 T / 235 L | — | `20261113_bigupdate-local-1m-cpu-seed1_validation_canonical` | 1M CPU matched-budget sweep (`--learning-rate 5e-4 --update-epochs 8 --target-kl 0.03`; all runs `--torch-threads 6`, 8 envs, JVM limits). vs baseline seed 1: −4.42 [−4.92, −3.89]. Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | bigupdate-local-1m-cpu-seed2 | spatial_resnet_local | 1M | 2 | Devin (Claude agent) | 15.49 | −5.02 [−5.62, −4.46], 28 W / 13 T / 209 L | — | `20261113_bigupdate-local-1m-cpu-seed2_validation_canonical` | 1M CPU matched-budget sweep (`--learning-rate 5e-4 --update-epochs 8 --target-kl 0.03`; all runs `--torch-threads 6`, 8 envs, JVM limits). vs baseline seed 2: −0.87 [−1.40, −0.36]. Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | bigupdate-local-1m-cpu-seed3 | spatial_resnet_local | 1M | 3 | Devin (Claude agent) | 15.33 | −5.19 [−5.80, −4.59], 37 W / 20 T / 193 L | — | `20261113_bigupdate-local-1m-cpu-seed3_validation_canonical` | 1M CPU matched-budget sweep (`--learning-rate 5e-4 --update-epochs 8 --target-kl 0.03`; all runs `--torch-threads 6`, 8 envs, JVM limits). vs baseline seed 3: −1.97 [−2.52, −1.44]. Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | baseline-local-1m-cpu-seed1 | spatial_resnet_local | 1M | 1 | Devin (Claude agent) | 16.39 | −4.12 [−4.66, −3.59], 28 W / 34 T / 188 L | — | `20261113_baseline-local-1m-cpu-seed1_validation_canonical` | 1M CPU matched-budget sweep (defaults; all runs `--torch-threads 6`, 8 envs, JVM limits). Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | baseline-local-1m-cpu-seed2 | spatial_resnet_local | 1M | 2 | Devin (Claude agent) | 16.36 | −4.15 [−4.74, −3.56], 42 W / 12 T / 196 L | — | `20261113_baseline-local-1m-cpu-seed2_validation_canonical` | 1M CPU matched-budget sweep (defaults; all runs `--torch-threads 6`, 8 envs, JVM limits). Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-13 | baseline-local-1m-cpu-seed3 | spatial_resnet_local | 1M | 3 | Devin (Claude agent) | 17.30 | −3.22 [−3.78, −2.66], 45 W / 10 T / 195 L | — | `20261113_baseline-local-1m-cpu-seed3_validation_canonical` | 1M CPU matched-budget sweep (defaults; all runs `--torch-threads 6`, 8 envs, JVM limits). Commit `fe641b7` (exp/phase1-cpu-matched). Budget is 1/16 of the reference's. |
| 2026-11-12 | farmshare_resnet_5m | spatial_resnet | 5M | 1 | Devin (training, 2026-10-20), Kevin (evaluation) | 19.84 [19.46, 20.22] | −0.67 [−1.21, −0.13], 102 W / 21 T / 127 L | — | `20261112_farmshare_resnet_5m_validation_canonical` | Checkpoint `da9894e0…`. Below the 16M MLP reference with under a third of its steps and a different seed; sampled PPO ties it (−0.05 [−0.37, +0.24]). The earlier 2-map diagnostic (21.5, `training_fixes_20261023_diagnostic.json`) reproduces exactly on those maps, which were favourable. Evaluated from an rsynced copy without `.git`, so no commit is recorded. |
| 2026-08-27 | v5 PARITY002 Terminal-SPT | mlp | 16M | 3 | PolyVision upstream | 20.52 | reference | 20.17 | `20260827_phase1_v5_parity002_seed3_16m_terminal_spt_validation_canonical` | Current reference. |
| 2026-08-26 | v4 PARITY001 Terminal-SPT | mlp | 16M | 3 | PolyVision upstream | 19.78 | — | 19.78 | `20260826_phase1_v4_parity001_seed3_16m_terminal_spt_validation_canonical` | Older observation contract; not pairable with v5 checkpoints. |
| 2026-08-25 | v3 Terminal-SPT | mlp | 16M | 3 | PolyVision upstream | 19.87 | — | 19.34 | `20260825_phase1_v3_seed3_16m_terminal_spt_validation_canonical` | Added the end-of-Turn-10 SPT bonus. |
| 2026-08-24 | v3 | mlp | 16M | 3 | PolyVision upstream | 17.18 | — | 16.88 | `20260824_phase1_v3_seed3_16m_validation_canonical` | 4M checkpoint scored 17.09 (validation). |
| 2026-08-23 | Seed 2 | mlp | — | 2 | PolyVision upstream | 15.34 | — | 15.28 | `20260823T161131Z_validation_canonical` | Corrected two-unit opening. |
| 2026-08-14 | Seed 1 | mlp | — | 1 | PolyVision upstream | 14.58 | — | — | `20260814T110912Z_validation_canonical` | Older mixed opening; shelved. |

### 2026-11-13: combined winners at 1M steps, plus PPO update size

Combined `--norm-obs --no-clip-vloss --norm-returns --gamma-per-turn` on `spatial_resnet_local`, 1M steps, CPU.
Seed-pooled paired differences (per-map SPT averaged over seeds; 95% bootstrap CI over maps):

| Config | Seeds | Mean SPT | Δ vs 1M baseline (16.68) | Δ vs combined |
|---|---:|---:|---|---|
| combined (4 minibatches × 4 epochs) | 2 | 24.55 | +7.86 [+7.43, +8.28], 247/1/2 maps | — |
| combined, `--update-epochs 2` | 3 | 24.94 | +8.26 [+7.85, +8.67] | +0.40 [−0.01, +0.81] |
| combined, `--num-minibatches 2` | 3 | 24.50 | +7.82 [+7.44, +8.19] | −0.04 [−0.41, +0.32] |

Every finished combined run beats the 16M reference (+3.15 to +4.60, all CIs above zero). The gains stack:
combined beats the best single change (`--norm-obs`, +5.07). Two epochs match four and trained ~9% faster.

`combined-local-1m-cpu-seed3` crashed at 43 min with `legal_action_count=261 exceeded max_legal_actions=256`
(no evaluation; its `outputs/experiments` record is kept). Stronger policies reach positions with more than
256 legal actions; use `--max-legal-actions 512` for new runs.

### 2026-11-13: 1M-step CPU PPO sweep (3 seeds each, diagnostic budget)

Seed-pooled paired difference vs the 1M baseline (`spatial_resnet_local`, defaults); per-map SPT averaged
over 3 seeds, 95% bootstrap CI over the 250 maps (does not include seed-to-seed variance):

| Config | Mean SPT (argmax) | Δ vs baseline | W/T/L maps | Seeds better than baseline |
|---|---:|---|---|---|
| `--norm-obs` | 21.76 | +5.07 [+4.74, +5.41] | 243/1/6 | 3/3 |
| `--no-clip-vloss --norm-returns` | 21.11 | +4.42 [+4.08, +4.77] | 233/5/12 | 2/3 (seed 3 ties) |
| `--gamma-per-turn` | 19.53 | +2.84 [+2.50, +3.18] | 208/6/36 | 3/3 |
| `spatial_resnet_composed` | 18.15 | +1.46 [+1.15, +1.77] | 180/6/64 | 3/3 |
| `--learning-rate 5e-4 --update-epochs 8 --target-kl 0.03` | 14.27 | −2.42 [−2.76, −2.08] | 39/11/200 | 0/3 |
| baseline | 16.68 | — | — | — |

All three `--norm-obs` seeds also beat the 16M reference at 1M steps. Per-seed comparisons are in
`outputs/comparisons/phase1_1m_cpu/`. Next: combine the winners and confirm at a longer budget.

Baselines on the same 250 validation maps: visible greedy 7.93, random legal 6.67.

## Combat (Phase 2)

### Combat on polybots-engine (diagnostics, real rules version 124)

`tools/evaluate_polybots.py` (docs/polybots-engine.md): 100 engine seeds × 2 seats against each scripted bot
(rush, heuristic, random), drylands map, 20 turns, argmax. **Diagnostics, not canonical**: there is no canonical
polybots evaluation yet. Paired by game (same seed, seat and opponent); ± is one standard error.

| Date | Name | Steps | Ran by | Evaluation | rush win | heuristic | random | Paired vs | rush Δ | Notes |
|---|---|---:|---|---|---:|---:|---:|---|---|---|
| 2026-11-30 | polybots_recipe_league4m_400k_mac | 400k | Devin (Claude agent, Mac) | `outputs/evaluations/polybots_diag_polybots_recipe_league4m_400k_mac_scripted_20261130` | 0.935 (seat 1 0.95, seat 2 0.92) | 1.0 | 1.0 | league_swap_4m (below) | **+4.0 ± 2.5** (17 / 9 games only one won) | Test of the long-run recipe of docs/azure.md: fine-tune of `combat_pcritic_t1_league_swap_4m` (policy and privileged critic) with the league: the rush bot in half the games, otherwise PFSP over the 4M checkpoint itself (fixed) and the run's own snapshots (every 100k here), seat swap 0.5; `cluster/cloud/train.sh` settings (minibatch 512, `--learning-rate 2.5e-4 --target-kl 0.02 --ent-coef 0.01`), with `--mps --async-update --trim-legal-padding --shm-privileged-obs`, 8 envs, 213 SPS on a Mac shared with other jobs. Loss 0.01, timeout 0.055 against rush. Head to head against the 4M (`polybots_diag_polybots_recipe_league4m_400k_mac_vs_init_20261130`, 100 seeds x 2 seats, both argmax): win 0.70, loss 0.23, timeout 0.07; the 4M was one of its training opponents, so this overstates the gain. Compare the riders fine-tune below (fresh critic, rush only): −11.0. |
| 2026-11-23 | polybots_ft_riders8m_400k_mac | 400k | Devin (Claude agent, Mac) | `outputs/evaluations/polybots_diag_ft_riders8m_400k_mac_scripted_20261123` | 0.79 (seat 1 0.77, seat 2 0.81) | 1.0 | 1.0 | riders8m (below) | **−11.0 ± 3.2** (10 / 32 games only one won) | Fine-tune of Kevin's riders 8M on polybots-engine 0.2.0, same settings as the 4M fine-tune, with the checkpoint's interface. The checkpoint has no saved privileged critic, so the critic started fresh with `--critic-warmup-steps 20000`. **Worse**: timeouts against rush rise 0.10 → 0.205 and wins come later (15.8 learner turns against 14.2); loss 0.005. Likely cause: the fresh critic's advantages (the 4M fine-tune kept its trained critic and did not degrade); not tested. About 60 steps/s (shared CPU). Commit `f3ea220`. |
| 2026-11-23 | riders8m (`riders_final_4m`) on polybots | (Tribes 8M) | Devin (Claude agent, Mac) | `outputs/evaluations/polybots_diag_riders8m_scripted_20261123` | 0.90 (seat 1 0.85, seat 2 0.95) | 1.0 | 0.995 | | | Kevin's riders 8M checkpoint, transferred without training, with its own interface (unit status, 9 extra action families, every wrapper rule off). Loss 0.0, timeout 0.10 against rush (14.2 learner turns on average, slower than the 4M's 12.3); one random-bot game timed out. Commit after merge `3cf3085`. |
| 2026-11-23 | polybots_ft_league4m_400k_mac | 400k | Devin (Claude agent, Mac) | `outputs/evaluations/polybots_diag_ft_league4m_400k_mac_scripted_20261123` | 0.92 (seat 1 0.91, seat 2 0.93) | 1.0 | 1.0 | league_swap_4m (below) | +2.5 ± 2.6 (16 / 11 games only one won) | Fine-tune of `combat_pcritic_t1_league_swap_4m` (policy and privileged critic) on polybots-engine 0.2.0 against the rush bot, seat swap 0.5, 8 envs, `--learning-rate 2.5e-4 --target-kl 0.02 --ent-coef 0.01`, about 104 steps/s. No measurable change. Loss 0.01, timeout 0.07. Commit `8a42e32`. |
| 2026-11-23 | combat_pcritic_t1_league_swap_4m on polybots | (Tribes 4M) | Devin (Claude agent, Mac) | `outputs/evaluations/polybots_diag_league4m_scripted_20261123` | 0.895 (0.88, 0.91) | 1.0 | 1.0 | | | The best Tribes combat model, transferred without training. Loss 0.025, timeout 0.08, 12.3 learner turns on average against rush. Rerun under adapter v3 (`polybots_diag_league4m_scripted_v3_20261123`): identical game for game. |

### Economy (roads/farming) rewards on top of lever arm 3 (S0 protocol, polybots diagnostics)

Same S0 protocol as the lever table below (200 dev seeds 5001-5200 × 2 seats, Oumaji, argmax), **paired against lever
arm 3** (`outputs/evaluations/kevin_lev_n2_kevin_lev_n2_3_246897_s0_5001x200`: 30.75% / 95.75%). **Diagnostics, not
canonical.** Each version continues the previous one with arm 3's league mix; the reward presets, boosts and the exact v7
command are in `tools/batched/launch_lever_run.py` and `docs/kevin-econ-runs.md`. Checkpoints on W&B: `winter_B_250k`,
`kevin_lev_econ7_3` (v6), `kevin_lev_econ8_3` (v7). Road/farm counts are from a 40-game probe vs the champion (seeds 5001-5020).

| Date | Name | Steps | Ran by | Evaluation | champion win | rush win | champion Δ vs arm 3 (only cand / only base) | rush Δ | Roads researched / farms per game (probe) |
|---|---|---|---|---|---:|---:|---|---|---|
| 2026-12-16 | kevin_lev_econ12_3 @ 5001634 (5M more from econ11 5M: preset 5 + focus 1, CHANGELOG 177) | 5002k | Devin (Claude agent, Mac M5 MPS) | `outputs/evaluations/kevin_lev_econ12_kevin_lev_econ12_3_5001634_s0_5001x200` | 39.5% | 93.0% | −4.2 ± 3.0 vs v7 (66 / 83) | −5.0 ± 1.4 vs v7 (7 / 27) | 31/40 (12.5), 3.70 farms, 12.25 roads (30/40), 37 connected (13/40). Timeouts 41.8% vs champion, 6.8% vs rush. W&B `kevin_lev_econ12_3:v1` (`outputs/evaluations/roads_probe_econ12_5001634`) |
| 2026-12-16 | kevin_lev_econ12_3 @ 3500791 (5M more from econ11 5M: preset 5 + focus 1, CHANGELOG 177) | 3501k | Devin (Claude agent, Mac M5 MPS) | `outputs/evaluations/kevin_lev_econ12_kevin_lev_econ12_3_3500791_s0_5001x200` | 45.8% | 100.0% | +2.0 ± 3.0 vs v7 (74 / 66) | +2.0 ± 0.7 vs v7 (8 / 0) | 34/40 (11.5), 2.93 farms, 12.53 roads (32/40), 36 connected (15/40). W&B `kevin_lev_econ12_3:v0` (`outputs/evaluations/roads_probe_econ12_3500791`) |
| 2026-12-16 | kevin_lev_econ12_3 @ 2002196 (5M more from econ11 5M: preset 5 + focus 1, CHANGELOG 177) | 2002k | Devin (Claude agent, Mac M5 MPS) | S0 crashed (516 legal actions, over the evaluator's 512 cap) | - | - | - | - | 28/40 (10.7), 2.13 farms, 7.35 roads (26/40), 22 connected (8/40) (`outputs/evaluations/roads_probe_econ12_2002196`) |
| 2026-12-16 | kevin_lev_econ11_3 @ 5002649 (5M long run: preset 5, from Run R final, anchored to Run R; continued although Run R failed the connection gate, Devin's call) | 5003k | Devin (Claude agent, Mac M5 MPS) | `outputs/evaluations/kevin_lev_econ11_kevin_lev_econ11_3_5002649_s0_5001x200` | **51.0%** | 99.0% | **+7.2 ± 3.0 vs v7** (87 / 58) | +1.0 ± 0.9 vs v7 (8 / 4) | 20/40 (mean turn 14.0), 2.38 farms, 5.20 roads (20/40 games ≥1), 14 connected (5/40 games). **Best checkpoint**, W&B `kevin_lev_econ11_3:v2` (`:latest`) (`outputs/evaluations/roads_probe_econ11_5002649`) |
| 2026-12-16 | kevin_lev_econ11_3 @ 3500657 (5M long run: preset 5, from Run R final, anchored to Run R; continued although Run R failed the connection gate, Devin's call) | 3501k | Devin (Claude agent, Mac M5 MPS) | `outputs/evaluations/kevin_lev_econ11_kevin_lev_econ11_3_3500657_s0_5001x200` | 47.5% | 98.5% | +3.8 ± 2.9 vs v7 (75 / 60) | +0.5 ± 0.9 vs v7 (8 / 6) | 26/40 (10.8), 1.28 farms, 4.40 roads (23/40), 9 connected (5/40). W&B `kevin_lev_econ11_3:v1` (`outputs/evaluations/roads_probe_econ11_3500657`) |
| 2026-12-16 | kevin_lev_econ11_3 @ 2002177 (5M long run: preset 5, from Run R final, anchored to Run R; continued although Run R failed the connection gate, Devin's call) | 2002k | Devin (Claude agent, Mac M5 MPS) | `outputs/evaluations/kevin_lev_econ11_kevin_lev_econ11_3_2002177_s0_5001x200` | 40.5% | 98.5% | −3.2 ± 2.9 vs v7 (63 / 76) | +0.5 ± 0.9 vs v7 (8 / 6) | 30/40 (10.1), 0.65 farms, 3.93 roads (26/40), 8 connected (5/40). W&B `kevin_lev_econ11_3:v0` (`outputs/evaluations/roads_probe_econ11_2002177`) |
| 2026-12-15 | kevin_lev_econ10_3 (**Run R**: econ preset 5 = preset 4 with connect 15, connect progress 2.5, missed 3, window end 10 (CHANGELOG 175); from v7) | 1001k | Devin (Claude agent, Mac M5 MPS) | `outputs/evaluations/kevin_lev_econ10_kevin_lev_econ10_3_1000895_s0_5001x200` | 45.2% | 98.0% | **+1.5 ± 2.9 vs v7** (68 / 62); not run vs arm 3 | +0.0 ± 0.9 vs v7 (7 / 7) | 19/40 (mean turn 15.0), 2.58 farms, 2.23 roads (16/40 games ≥1), **1 connected (1/40 games)**; gate failed on connections (`outputs/evaluations/roads_probe_econ10`) |
| 2026-12-15 | kevin_lev_econ8_3 (**v7**: econ preset 4, Roads + BUILD_ROAD boost 0.2, critic reads extra inputs; from v6) | 1001k | Kevin (Claude agent, Mac MPS) | `outputs/evaluations/kevin_lev_econ8_kevin_lev_econ8_3_1001116_s0_5001x200` | **43.8%** | 98.0% | **+13.0 ± 3.1** (108 / 56); +7.8 ± 3.0 vs v6 | +2.2 ± 1.1 | 13/40, 1.95 farms, 0.88 roads, 0 connected |
| 2026-12-15 | kevin_lev_econ7_3 (v6: preset 3, Roads/Farming + BUILD_ROAD boost, critic reads extra inputs (173); from v5 356k) | 1001k | Kevin (Claude agent, Mac MPS) | `outputs/evaluations/kevin_lev_econ7_kevin_lev_econ7_3_1001332_s0_5001x200` | 36.0% | 98.0% | **+5.2 ± 3.1** (89 / 68) | +2.2 ± 1.1 | 0/40, 1.77 farms, 0 roads |
| 2026-12-15 | kevin_lev_econ5_3 (v4: preset 3 + research boost (171); from v3) | 220k | Kevin (Claude agent, Mac MPS) | `outputs/evaluations/kevin_lev_econ5_kevin_lev_econ5_3_219546_s0_5001x200` | 32.0% | 97.2% | +1.2 ± 3.1 (78 / 73) | +1.5 ± 1.1 | 19/40, 0 farms, 1.10 roads |
| 2026-12-15 | kevin_lev_econ4_3 (v3: preset 3, Roads/Farming exempt from unused_tech; from v2) | 251k | Kevin (Claude agent, Mac MPS) | `outputs/evaluations/kevin_lev_econ4_kevin_lev_econ4_3_251325_s0_5001x200` | 32.5% | 96.5% | +1.8 ± 2.8 (64 / 57) | +0.8 ± 1.3 | — |
| 2026-12-15 | kevin_lev_econ3_3 (v2: preset 2; from arm 3) | 572k | Kevin (Claude agent, Mac MPS) | `outputs/evaluations/kevin_lev_econ3_kevin_lev_econ3_3_571868_s0_5001x200` | 28.7% | 98.5% | −2.0 ± 2.8 (58 / 66) | +2.8 ± 1.2 | 1/40 |
| 2026-12-15 | kevin_lev_econ2_3 (v1: preset 1; from arm 3) | 252k | Kevin (Claude agent, Mac MPS) | `outputs/evaluations/kevin_lev_econ2_kevin_lev_econ2_3_251740_s0_5001x200` | 31.5% | 98.8% | +0.8 ± 2.8 (62 / 59) | +3.0 ± 1.1 | 1/40 |

econ13 (devin_lev_econ13_3, Devin's Dec 17 rules, CHANGELOG 182; Devin's Claude agent, Mac MPS) trains 10M from econ12 at 5M (`kevin_lev_econ12_3:v1`, step 5001634) with every econ_rules mask (`--rules all`: explorer, no_suicide, attack_order, veteran) and the `--devin 1` rewards, on top of econ12's recipe (econ preset 5, focus 1, anchor-KL teacher = the init, decaying over the whole run). Devin asked for the decisions to be made and written down without waiting for him; they are: (1) explorers: hard mask once all four map corners (the lighthouses) are explored. (2, 3) attack order and no suicide: hard masks from the engine's own attack preview (strongest attack first unless one kills outright; no attack that dies without killing); "kill when possible" is the kill-first part of attack_order, chip attacks that survive stay legal. (3) veterans gifted: kill_veteran_threat 1.0 per kill of an enemy on 2 kills. (4) hanging population: hanging_population stays 1.0, plus hanging_stuck 0.3 per point of progress that hangs over a whole turn (lighthouse population not exempted: it cannot be told apart). (5) giants: giant_progress 0.5 per population point past level 4, giant_missed 1.0 per END_TURN with a population action or its tech left for a city within 3 of its next level. (6) monuments: flat pay off (monument and monument_city_level 0), +2 for reaching level 3, +6 per giant level, -2 for no level-up. (7) healing: engine_fast heals a unit that neither moves nor attacks by 4 in own territory, 2 elsewhere (measured, the same as Recover); nothing penalised idling, so nothing was exempted; safe_heal 0.25 per HP a damaged, unmoved unit will heal when it is out of every visible enemy's reach (Devin's definition: a warrior reaches 2 tiles, a rider 3, less through forest, mountains and zone of control; the threat map's movement model, checked on dev seeds 5001-5020: an enemy warrior reached a tile 3 away in 108 of about 19k cases, all by road) or when the enemy has better targets (it cannot kill the unit next turn and every enemy in reach can also hit our unit sieging an enemy city or village). A second launch (W&B `jve949jj`, a few minutes) was stopped to add that last case (`runs/superseded_econ13_v2__1797495867`). (8) veterans: veteran mask (the kill goes to our unit on 2 kills; if none can kill yet, the strongest attack that leaves the target killable by it goes first, exact battle formula with the defence bonus recovered from a preview) and kill_promotes 1.5. (9) mind benders: mindbender_reach 1.0 per unit of ours that ends the turn next to a visible enemy mind bender (engine_fast's mind bender converts adjacent units only and never converts after moving, measured: 0 offers in 2385 cases), on top of unit_exposed, which already counted a converter in reach as lethal but exempts capture tiles; a mind bender killed this turn is gone and a rider that hits and leaves is out of reach, so neither is penalised; the conversion loss itself stays counted once, by the potentials and hp_lost; no mask (attack order already kills a reachable mind bender first when it can). A third launch (W&B `te8a7m1z`, 137k steps, items 1-8) was stopped and restarted from econ12 5M to include item 9, since it was under 1M steps (`runs/superseded_econ13_v3__1797496051`). The fourth launch (W&B `p2v3npu3`, items 1-9) crashed about every 5-10 minutes on positions with 519-582 legal actions (over the 512 cap; econ11 and econ12 never hit it) and was resumed from its last save each time, until the supervisor's 30 resumes ran out at 3.53M steps (03:41, about 5.7 hours idle). It continues from its 3.526M save with `--legal-truncate` (CHANGELOG 183: such a position keeps an evenly spaced 512 of its legal actions, END_TURN always), same run and W&B id. The 2.5M S0 ran unpaired under a wrong folder name (a zsh quoting bug in the eval script, now fixed; renamed to `devin_lev_econ13_3_2503044_s0_5001x200`), and the masks-only econ12 S0 failed on the same bug and is rerun. `units_converted` in the `stats182_` econ11/econ12 folders, the 2.5M S0 and the masks-only econ12 S0 is not a conversion count (it counted same-kind kills; fixed in CHANGELOG 183, from the 5M S0 on), and no mind bender appeared in 28 probe games vs champion and rush, so item 9 has almost nothing to act on against these opponents (its stat `mindbender_reach_units` is 0 in every evaluation so far). safe_heal never fired (idle-heal units 0 in every evaluation) because the policy moves every unit every turn, so a reward paid only for units left still had nothing to reinforce; from about 3.7M steps the same term also charges a move that takes a damaged unit off a safe healing tile (-0.25 per HP given up, captures exempt; CHANGELOG 183), so steps before and after that point train on slightly different rewards. At 4.55M steps training was stopped (Dec 17 10:40) because the rollout shards leaked memory and crashed the Mac (CHANGELOG 183: a per-batch-size buffer cache in the snapshot opponents' exact forward); it resumes from the 4,553,206 save with the fix, the MPS watermarks at 0.5,0.4, the trainer at nice 10 and evaluations on 1 worker. The masks are play-time filters: the observation and action catalog are unchanged (no contract bump); the sidecar records them and evaluate_polybots applies them. League snapshots and the champion play unmasked. A first launch (W&B `wlgl20rl`, about 90k steps, items 1-6 only) was stopped when items 7-8 arrived and is not used (run dir moved to `runs/superseded_econ13_v1__1797495325`). Smoke (diagnostic, econ12 5M with the masks on vs off, seeds 5001-5004 x 2 seats per opponent, not committed): explorers after all lighthouses 2.1 -> 0 per game, suicide attacks 3.1 -> 0, units lost against the champion 11 -> 17 (econ12 never trained under the masks), safe idle-heal units 0 in both (on 11x11 the visible enemy reaches about 38% of the board, so a damaged unit is rarely out of reach). Evaluations: S0 of econ12 5M and econ11 5M again with the new per-item stats (`stats182_` folders, rules off), econ12 5M with the masks alone (`masks182_`), and econ13 at 2.5M, 5M, 7.5M and 10M paired against the `stats182_` econ12 evaluation. Results are added here as they arrive. econ13 5M S0 (diagnostic, dev seeds 5001-5200 x 2 seats, `devin_lev_econ13_3_5000146_s0_5001x200`, first evaluation with the safe_heal forfeit and the fixed conversion stat): vs champion 29.2% win / 25.0% loss / 45.8% timeout, -10.2 +/- 3.0 pts paired vs econ12 5M (39.5/18.8/41.7); vs rush 81.2 / 0.2 / 18.5, -11.8 +/- 2.1 (econ12 93.0/0.3/6.8); 2.5M was 29.8 / 86.8, so no gain from 2.5M to 5M. The masked items hold (suicide attacks and explorers after lighthouses 0) and the rewarded ones move the intended way vs econ12 (champion: giants 1.46 -> 1.71, monument level 3 0.75 -> 0.85, promotions 0.58 -> 0.65; rush: giants 0.93 -> 1.43, city levels at turn 15 13.4 -> 15.0), but idle-heal units stay 0 and heal-forfeit moves are about 16-17 per game against both opponents, units moved into reach rise (exposed moves vs champion 16.6 -> 23.6, vs rush 0.9 -> 4.8) and more games time out, so econ13 builds more and finishes fewer games. Because no unit was ever left to heal, Devin asked for a strong incentive (not a hard mask): from about 7.9M steps econ13 resumes on `--devin 2` (CHANGELOG 184: safe_heal 0.25 -> 1.0 per HP, both the END_TURN pay and the move-time charge), so the 7.5M S0 is the last one on preset 1 and the 10M S0 shows the effect after about 2M steps. econ13 7.5M S0 (diagnostic, `devin_lev_econ13_3_7503102_s0_5001x200`, preset 1): vs champion 29.8 / 20.2 / 50.0, -9.8 +/- 2.9 pts paired vs econ12 5M; vs rush 78.2 / 0.2 / 21.5, -14.8 +/- 2.2. Idle-heal units 0.0 / 0.04 and heal-forfeit moves 18.13 / 22.52 per game (champion / rush), giants 1.84 / 1.71, exposed moves 23.55 / 4.76: win rate flat from 2.5M, timeouts still rising. Training on the Mac was stopped at 8,561,975 steps (Dec 17 14:45, a clean save) so it can continue on another computer, with the learning rate set back to about 2.5e-4 for the new heal reward (base 1.75e-3 on the same linear anneal to 0 at 10M; learning_rate is a schedule setting, allowed on resume). To resume: `python tools/wandb_run_bundle.py download devin_lev_econ13_3-resume:latest` (W&B polyai-stanford/polyAI; the run directory with every league snapshot and the newest resume bundle, plus econ12 5M, econ11 5M and winter_B_250k), set KEVINZ_BOT_SRC and KEVINZ_CHAMPION_WEIGHTS to a kevinz-bot checkout, then run `tools/batched/resume_econ13.sh` in the background; it continues the same W&B run (`p2v3npu3`) and runs the final S0 when training finishes.

League ladder at 20 vs 30 turns (`outputs/league/devin_lev_e12_t20`, `outputs/league/devin_lev_e12_t30`; 9-player core set, seeds 5001-5040, 80 games per pair and seat order; model pairs in both seat orders, B_250k and fixed-bot pairs in one; diagnostic). The 20-turn ladder reuses the `devin_lev_e11_both` games for the old players and adds econ12's pairs; the 30-turn ladder replays every pair. The checkpoints were trained with a 20-turn horizon: the evaluator keeps the encoder at that horizon, so after turn 20 the turn inputs are clipped (turn fraction 1, turns remaining 0), not out of range but outside training. Elo at 20 / 30 turns: lev_e12_35 1104 / 1073, lev_e11 1078 / 1050, lev_e12 1068 / 1050, lev_e7 1018 / 987, champion 1000 / 1000, lev_e6 995 / 962, lev_3 942 / 888, B_250k 856 / 709, rush 365 / 219. The order holds; every model loses 25-55 points to the champion at 30 turns. Timeouts fall from 13-20% of each model's games to 2-5%, and against the champion they turn mostly into losses: econ12 5M goes from 46% wins / 21% losses / 32% timeouts to 50 / 38 / 12, econ12 3.5M from 39 / 26 / 35 to 44 / 49 / 8, econ11 5M from 52 / 25 / 22 to 55 / 42 / 2 (80 games each). So econ12's economy does not convert into wins given 10 more turns; the champion gains more from the extra time (or our models play turns 21-30 poorly, having never trained on them).

econ12 (kevin_lev_econ12_3, W&B run `n3326mt0`) trains 5M more from econ11 at 5M with the focus rewards (CHANGELOG 177). It builds the economy the rewards ask for: in training games from 2.7M to 4.4M, giants per game rose 0.70 to 1.08, cities at level 5 or higher 0.58 to 0.93, roads 5.7 to 7.3; the probe shows about 12 roads and 36-37 connected cities per 40 games against econ11's 5.2 and 14. It wins less: 45.8% against the champion at 3.5M and 39.5% at 5M (econ11 5M: 51.0%), with timeouts up to 41.8% against the champion and 6.8% against rush, so it builds instead of finishing games inside 20 turns. Neither checkpoint replaces econ11 5M as the best. The run was resumed after two Mac kernel panics (4.43M and 4.77M). Paired Δ are against v7.

The 5M long run (kevin_lev_econ11_3, W&B run `6akzf446`) continues Run R with preset 5 even though Run R failed the connection gate: Devin chose it over the brief's fallback (econ9, v7 recipe; started, then stopped at about 100k, not evaluated). Evaluated at 2M, 3.5M and 5M; the run was stopped by SIGTERM at 4.99M and resumed from 4,975,278 to finish. Paired Δ are against v7.

League ladder with econ11 at 5M (`outputs/league/devin_lev_e11_both`; Kevin's `kevin_lev_e7_both` games reused plus 1,920 new ones, seeds 5001-5040, model pairs in both orientations; diagnostic): **lev_e11 1055 (95% 1029 to 1078)**, champion 1000, v7 994, v6 989. lev_e11 beats the champion 64% (80 games), v7 55% (160) and v6 59% (160); its lowest pair is lev_2 at 46%. The pair with lev_e11 as learner against lev_2 crashed (a position with 514 legal actions, over the 512 cap: the evaluator raises instead of trimming; training never exceeded 429), so that pair has the other orientation only (80 games).

Run R (kevin_lev_econ10_3, W&B run `ka08o7r6`, artifact `kevin_lev_econ10_3:v0`) is Kevin's next step, run for Devin on Devin's Mac. Its Δ is **paired against v7**, not arm 3. Gate (all four needed): games with a connected city ≥ 8/40 (got 1, **fail**), roads/game ≥ 2.0 (2.23), champion Δ vs v7 ≥ −3.0 (+1.5), rush ≥ 96% (98.0%). Probe numbers come from `tools/econ_probe.py`, which reproduces Kevin's v7 probe exactly (`outputs/evaluations/roads_probe_econ_v7`: 13/40 at turn 12.3, 0.88 roads, 1.95 farms, 0 connected).

v5 (kevin_lev_econ6_3, BUILD_ROAD boost added) was stopped at 356k and continued as v6 with the critic change; it has
no evaluation of its own. Under Devin's f3 search (same flags as the 2026-12-04 allfeat run), a v7 test on seeds
5001-5100 is in progress; its first 19 games won 47% where plain v7 won 26% of the same games.

### Plateau levers from B_250k (S0 protocol, polybots diagnostics)

S0 = `tools/eval_protocol.py` (docs/polybots-eval-protocol.md): 200 dev seeds (5001-5200) × 2 seats vs champion_polybots
and rush, Oumaji, argmax, unit safety off; paired by game against B_250k. **Diagnostics, not canonical.** One seed per arm,
~247k steps each with B_250k's rewards and the fastest batched pipeline; arms 23, 2 and 3 resumed after MPS GPU faults,
arm 1 rerun. Summary: docs/levers/SUMMARY-2026-12-15.md.

| Date | Name | Steps | Ran by | Evaluation | champion win | rush win | Paired vs | champion Δ (only cand / only base) | rush Δ |
|---|---|---|---|---|---:|---:|---|---|---|
| 2026-12-15 | kevin_lev_n2_1234 (all four levers) | 246k from B_250k | Kevin (Claude agent, Mac MPS) | `outputs/evaluations/kevin_lev_n2_kevin_lev_n2_1234_246692_s0_5001x200` | 29.5% | 98.2% | B_250k (`outputs/evaluations/kevin_lev_B250k_S0`, 22.2% / 97.0%) | **+7.2 ± 2.8** (80 / 51) | +1.2 ± 1.0 |
| 2026-12-15 | kevin_lev_n2_2 (shaping anneal) | 246k from B_250k | Kevin (Claude agent, Mac MPS) | `outputs/evaluations/kevin_lev_n2_kevin_lev_n2_2_246843_s0_5001x200` | 31.2% | 95.0% | B_250k (`outputs/evaluations/kevin_lev_B250k_S0`, 22.2% / 97.0%) | **+9.0 ± 2.9** (87 / 51) | -2.0 ± 1.3 |
| 2026-12-15 | kevin_lev_n2_3 (AlphaStar league mix) | 246k from B_250k | Kevin (Claude agent, Mac MPS) | `outputs/evaluations/kevin_lev_n2_kevin_lev_n2_3_246897_s0_5001x200` | 30.8% | 95.8% | B_250k (`outputs/evaluations/kevin_lev_B250k_S0`, 22.2% / 97.0%) | **+8.5 ± 2.8** (80 / 46) | -1.2 ± 1.1 |
| 2026-12-15 | kevin_lev_n2_23 (levers 2+3) | 246k from B_250k | Kevin (Claude agent, Mac MPS) | `outputs/evaluations/kevin_lev_n2_kevin_lev_n2_23_246993_s0_5001x200` | 26.5% | 94.8% | B_250k (`outputs/evaluations/kevin_lev_B250k_S0`, 22.2% / 97.0%) | **+4.2 ± 2.7** (68 / 51) | -2.2 ± 1.3 |
| 2026-12-15 | kevin_lev_n2_4 (human BC aux) | 246k from B_250k | Kevin (Claude agent, Mac MPS) | `outputs/evaluations/kevin_lev_n2_kevin_lev_n2_4_246779_s0_5001x200` | 25.8% | 96.5% | B_250k (`outputs/evaluations/kevin_lev_B250k_S0`, 22.2% / 97.0%) | **+3.5 ± 2.8** (69 / 55) | -0.5 ± 1.2 |
| 2026-12-15 | kevin_lev_n2_C (no-lever control) | 247k from B_250k | Kevin (Claude agent, Mac MPS) | `outputs/evaluations/kevin_lev_n2_kevin_lev_n2_C_247092_s0_5001x200` | 24.0% | 96.2% | B_250k (`outputs/evaluations/kevin_lev_B250k_S0`, 22.2% / 97.0%) | **+1.8 ± 2.7** (62 / 55) | -0.8 ± 1.3 |
| 2026-12-15 | kevin_lev_n2_1 (KL anchor to B_250k) | 247k from B_250k | Kevin (Claude agent, Mac MPS) | `outputs/evaluations/kevin_lev_n2_kevin_lev_n2_1_247007_s0_5001x200` | 23.8% | 97.2% | B_250k (`outputs/evaluations/kevin_lev_B250k_S0`, 22.2% / 97.0%) | **+1.5 ± 2.7** (61 / 55) | +0.2 ± 1.1 |
| 2026-12-15 | kevin_lev_n2_234 (levers 2+3+4) | 246k from B_250k | Kevin (Claude agent, Mac MPS) | `outputs/evaluations/kevin_lev_n2_kevin_lev_n2_234_246818_s0_5001x200` | 19.8% | 98.0% | B_250k (`outputs/evaluations/kevin_lev_B250k_S0`, 22.2% / 97.0%) | **-2.5 ± 2.7** (55 / 65) | +1.0 ± 1.1 |

### Canonical combat results (eval_validation, 120 maps × 5 replicates, seed 42, vs SimpleAgent)

| Date | Name | Steps | Seeds | Ran by | Evaluation | argmax win (per seed) | Loss | Timeout | sampled win (per seed) | Notes |
|---|---|---:|---|---|---|---|---:|---:|---|---|
| 2026-11-18 | combat_pcritic_t1_league8m_seg1..4 | 4 × 2M (12M total) | 1 | Devin (Claude agent) | `outputs/evaluations/20261118_combat_pcritic_t1_league8m_seg{1,2,3,4}_combat_eval_validation_canonical` | 99.7 [99.2, 100.0], 99.8 [99.5, 100.0], 98.3 [97.3, 99.2], 99.3 [98.7, 99.8] (seg 1–4) | 0.0–0.2% | 0.0–1.5% | 98.3, 99.3, 96.8, 96.7 | 8M continuation of `combat_pcritic_t1_league_swap_4m`: four chained 2M segments, each `--init-from` the previous final model with `--no-anneal-lr`, league games only (`LEAGUE_SIMPLE_PROB=0`), and fixed opponents: the 9 of the 4M run plus the 4M final model and its 2M checkpoint, plus every earlier segment's final model and 1M checkpoint (`cluster/combat_league_segment.sh`). Paired vs the 4M league: win −0.3 [−0.8, +0.0], −0.2 [−0.5, +0.0], −1.7 [−2.7, −0.8], −0.7 [−1.3, −0.2] points. **No measurable gain against SimpleAgent** (the 4M model is already at 100%); mean win turn rises 8.8 (4M) → 9.2, 9.0, 9.5, 10.2. **Head-to-head it is weaker than the 4M model**: seg4 (A) vs 4M (B) A wins 43.7% [41.9, 45.3], B 50.0%, margin −6.3 [−9.3, −3.6] (4M vs itself control: −1.0 [−3.8, +1.7]); see below. Not a new best model. Commit `fa32201`, jobs 1995229/1995231/1995233/1995235 (~12 h each), evals 1995237–1995240, W&B `yc4lvjuc`, `my78e11z`, `mpjhan02`, `408y4599`. |
| 2026-11-17 | combat_pcritic_t1_league_swap_4m | 4M | 1 | Devin (Claude agent) | `outputs/evaluations/20261117_combat_pcritic_t1_league_swap_4m_combat_eval_validation_canonical` | **100.0%** [100.0, 100.0] (600/600) | 0.0% | 0.0% | 99.0% | Self-play league with seat swap (CHANGELOG 094), warm-started from `combat_pcritic_teacher_2m` seed 1 (policy and its pre-PopArt privileged critic). 9 fixed opponents (3 v2b, 3 `combat_v2b_pcritic_2m`, 3 `combat_pcritic_teacher_2m` seeds) plus the newest 20 of its own snapshots (every 200k), PFSP; SimpleAgent in half the games; learner plays tribe 1 in half the games (`LEAGUE_SWAP_PROB=0.5`). `--privileged-critic --critic-warmup-steps 0 --learning-rate 2.5e-4 --target-kl 0.02 --ent-coef 0.01`. Paired vs its init (teacher seed 1, 97.3%): win +2.7 [+1.2, +4.5] (11 maps better / 109 equal / 0 worse), loss −1.2 [−2.5, −0.2], timeout −1.5 [−3.0, −0.3]. Paired vs `combat_v2b_pcritic_2m` seed 2: win +3.7 [+2.0, +5.7] (17 / 103 / 0). One seed. Median win turn 9. Commit `fa32201`, job 1991618 (20.7 h), eval 1991619, W&B `xas5c932`. |
| 2026-11-16 | combat_v2b_pcritic_hoard_2m (diagnostic) | 2M | 1 (2, 3 not run) | Devin (Claude agent) | `outputs/evaluations/20261116_combat_v2b_pcritic_hoard_2m_seed1_combat_eval_validation_canonical` | 96.0% [93.8, 97.8] | 2.2% | 1.8% | 94.8% | **Diagnostic: one seed.** Seeds 2 and 3 were not run, by choice. `combat_v2b_pcritic_2m` plus the star-hoarding penalty (`cluster/combat_star_hoard_v2.env`, CHANGELOG 081: −0.02 per star above 10 at END_TURN). Paired vs `combat_v2b_pcritic_2m` seed 1: win +2.3 [−1.2, +6.0] (19 / 87 / 14), loss +0.3 [−1.3, +2.0], timeout −2.7 [−5.7, −0.0]. No clear win gain. Commit `9ebae6c` (PR #26), job 1991346, eval 1991347, W&B `2q00gp87`. |
| 2026-11-16 | combat_pcritic_s2_league_warm_2m | 2M | 1 | Devin (Claude agent) | `outputs/evaluations/20261116_combat_pcritic_s2_league_warm_2m_combat_eval_validation_canonical` | 96.8% [94.3, 98.8] | 0.7% | 2.5% | 96.7% | First privileged-critic league run, before the seat swap: warm start from `combat_v2b_pcritic_2m` seed 2 (policy and critic, CHANGELOG 092); fixed opponents 3 v2b + critic seeds 1 and 3, own snapshots every 100k, SimpleAgent in half the games. Paired vs its init (critic seed 2): win +0.5 [−2.5, +3.3] (17 / 93 / 10), loss −1.8 [−3.5, −0.2], timeout +1.3 [−0.5, +3.3], so no change. The diagnosis found the snapshots weak: a snapshot always played tribe 1 (moving second, a tribe it never trained as), so training games against them were won ~97%. This led to the seat swap (CHANGELOG 094). Commit `fd9704a`, job 1989784 (12.3 h), eval 1989786, W&B `tshecpce`. |
| 2026-11-16 | combat_pcritic_teacher_2m | 2M | 1, 2, 3 | Devin (Claude agent) | `outputs/evaluations/20261115_combat_pcritic_teacher_2m_seed{1,2,3}_combat_eval_validation_canonical` | **98.2%** (97.3 [95.5, 98.8], 99.0 [98.2, 99.7], 98.3 [97.2, 99.3]) | 0.8% | 1.0% | 96.6% (97.2, 96.3, 96.2) | From scratch: `combat_v2b_pcritic_2m` plus the tactical-search teacher (`cluster/combat_teacher_v2.env`: `--teacher tactical_search --teacher-coef 1.0 --teacher-decay-frac 0.3`; coefficient reached 0 at 602k steps). Paired vs `combat_v2b_pcritic_2m`, same seed: win +3.7 [+0.5, +7.0], +2.7 [+0.8, +4.8], +3.2 [+1.2, +5.3] points; seeds pooled (per-map mean over 3 seeds each): win +3.2 [+1.7, +4.8] (42 maps better / 67 equal / 11 worse), loss −1.2 [−2.2, −0.3], timeout −2.0 [−3.3, −0.8]. Better on every seed; sampled play pooled +2.3 [+0.8, +3.8]. Median win turn 9. Not slower: 78 / 74 / 45 mean steps/s (the 45 is node-dependent; reference 40–42), 8.5–14.6 h. Training-game diagnostic (last 500 games): 96 / 98 / 96% win. Commit `11bcd1c`, jobs 1989754/1989756/1989758, W&B `a83f75kt`, `xcxe4wf6`, `kbe2gtqy`. |
| 2026-11-16 | combat_pcritic_fogmem_2m | 2M | 1, 2, 3 | Devin (Claude agent) | `outputs/evaluations/20261115_combat_pcritic_fogmem_2m_seed{1,2,3}_combat_eval_validation_canonical` | 91.5% (89.3 [85.3, 93.0], 97.8 [96.2, 99.2], 87.3 [83.2, 91.0]) | 1.3% | 7.2% | 82.7% (92.3, 95.8, 59.8) | From scratch: `combat_v2b_pcritic_2m` plus fog memory (`cluster/combat_fog_memory_v2.env`, CHANGELOG 076; privileged observation checked to keep the same shape, with its memory block zero). Paired vs `combat_v2b_pcritic_2m`, same seed: win −4.3 [−8.3, −0.3], +1.5 [−0.8, +3.8], −7.8 [−11.8, −4.0] points; seeds pooled: win −3.6 [−5.8, −1.4] (22 / 58 / 40), loss −0.6 [−1.7, +0.4], timeout +4.2 [+2.4, +6.0]. **Seed 3's privileged critic collapsed to a constant** (`losses/value_std` ≈ 0, explained variance 0) from about 61k steps and never recovered, so that seed trained without a useful baseline; seeds 1–2 only: win −1.4 [−3.9, +1.1] (27 / 67 / 26), so no measurable gain from fog memory. Commit `11bcd1c`, jobs 1989748/1989750/1989752, W&B `hy7tx9zf`, `t99syeep`, `r9x3itdh`. |
| 2026-11-16 | combat_pcritic_outcome_2m | 2M | 1, 2, 3 | Devin (Claude agent) | `outputs/evaluations/20261115_combat_pcritic_outcome_2m_seed{1,2,3}_combat_eval_validation_canonical` | 62.8% (84.7 [80.7, 88.2], 89.8 [85.7, 93.5], 14.0 [10.5, 17.8]) | 5.1% | 32.1% | 51.9% (57.8, 88.3, 9.5) | From scratch: `combat_v2b_pcritic_2m` with the outcome-only reward of `cluster/combat_outcome_finetune.env` (shaping × 0, terminal potential 0; that file needs INIT_FROM, so set by hand, learning rate kept at 5e-4). Paired vs `combat_v2b_pcritic_2m`, same seed: win −9.0 [−12.8, −5.3], −6.5 [−11.0, −2.5], −81.2 [−85.0, −77.0] points; seeds pooled: win −32.2 [−34.5, −29.8] (1 / 2 / 117), loss +3.1 [+1.7, +4.4], timeout +29.1 [+26.9, +31.4]. **Seed 3's privileged critic collapsed to a constant** from about 131k steps (training win rate stayed below 10%); seed 1 learned slowly (13% training wins at 1M steps, against 87–92% for the reference). Seeds 1–2 only: win −7.8 [−10.5, −5.2] (12 / 53 / 55): win-only reward is worse from scratch even without the collapse. Commit `11bcd1c`, jobs 1989742/1989744/1989746, W&B `d7xy5ds4`, `robeqffm`, `omomgom8`. |
| 2026-11-15 | combat_v2b_pcritic_2m | 2M | 1, 2, 3 | Devin (Claude agent) | `outputs/evaluations/20261115_combat_v2b_pcritic_2m_seed{1,2,3}_combat_eval_validation_canonical` | **95.1%** (93.7 [90.7, 96.2], 96.3 [94.3, 98.0], 95.2 [93.2, 97.0]) | 1.9% | 3.0% | 94.3% (93.8, 95.5, 93.5) | **Current combat reference.** As v2b plus `--privileged-critic` (CHANGELOG 079: advantages from a full-information critic during training; the policy still plays from the fogged observation, and its checkpoint is unchanged). Paired vs v2b, same seed: win +9.2 [+4.2, +14.5], +22.8 [+17.3, +28.7], +25.0 [+19.3, +30.7] points; seeds pooled (per-map mean over 3 seeds each): win +19.0 [+15.4, +22.8] (89 maps better / 23 equal / 8 worse), loss −3.3 [−5.1, −1.7], timeout −15.7 [−18.5, −12.9]. Median win turn 9 (v2b seed 1: 10). Training-game diagnostic (second half of training): 93 / 95 / 91% win. Commit `11bcd1c`, jobs 1986031–1986033 (~16 h each), W&B `trmzxmtv`, `pth1oqsc`, `n41c36ge`. |
| 2026-11-15 | combat_v2b_s1_pcritic_warm_2m | 2M | 1, 2 (3 pending) | Devin (Claude agent) | `outputs/evaluations/20261115_combat_v2b_s1_pcritic_warm_2m_seed{1,2}_combat_eval_validation_canonical` | 84.3% (80.0 [74.7, 85.0], 88.5 [84.0, 92.5]) | 3.5% | 12.3% | 84.3% (81.0, 87.7) | Warm start from v2b seed 1 with `--privileged-critic --critic-warmup-steps 150000 --learning-rate 1e-4 --target-kl 0.015 --ent-coef 0.005`. Paired vs v2b seed 1: win −4.5 [−10.5, +1.3] and +4.0 [−1.3, +9.3] points, so no measurable change; the warm start keeps the policy near its source. Seed 3 trained (job 1986036) but its evaluation (job 1987832) had not run when this was recorded. Commit `11bcd1c`, W&B `ewyc9la3`, `ywdiu3qi` (seed 3 `4cll3jee`). |
| 2026-11-14 | combat_cap_all_v2b_2m | 2M | 1, 2, 3 | Devin | `outputs/evaluations/20261114_combat_cap_all_v2b_2m_seed{1,2,3}_combat_eval_validation_canonical` | **76.1%** (84.5 [79.5, 89.3], 73.5 [67.7, 79.2], 70.2 [64.3, 75.7]) | 5.3% | 18.7% | 48.7% (65.3, 40.0, 40.8) | 2.15 rules, `spatial_resnet_composed`, `cluster/combat_cap_all_v2.env` (win 60, loss −15, timeout −10, early win 60, rider potential). First canonical combat result; no earlier checkpoint exists to pair against (Kevin's cap_all checkpoints are not shared; the 2.15 cap_all runs saved none). Paired vs `random_legal` (0.3%): +84.2, +73.2, +69.8 points, no map worse. Training-game diagnostic (last 500 games, final 250k steps): 60.2 / 37.0 / 37.2% win. W&B `eeocxup2`, `97zognmo`, `5m7758zh`. |

### 2026-12-04: coaching fine-tunes of allfeat 1M, unit safety and economy (Devin's Claude agents, diagnostics)

**Plan:** Kevin's `FOR DEVIN'S CLAUDE.md` (stop suicidal unit moves, then the economy, without losing strength vs
bots). **Code:** branch `claude/coach-v1` (CHANGELOG 120-122): view-only threat map `tools/unit_safety.py`, opt-in
rewards `UNIT_EXPOSED`, `EXPOSED_LOSS`, `ORGANIZATION_FIRST`, `TRAIN_RIDER_TURNS`, `LEVEL_UP`, recipe
`cluster/combat_coach_v1.env`, coach metrics in the evaluator, Modal app `cluster/modal/`. **Runs:** 12 fine-tunes of
`kevin_b0_allfeat_1m:v0` (Modal CPU/L4 and Azure D8als_v7), varying the anchor KL to 1M (1.0 / 0.2 / none) and the
exposure weights (1.0/0.5, 1.5/0.75, 2.0/1.0). **Evaluation:** plain argmax, DEV 1-100 + DEV-2 5001-5100 both seats,
400 games per opponent, paired vs the 1M reference `polybots_diag_coach_ref_allfeat_1m_dev_dev2_20261204` (reproduces
Kevin's 220d3ad1 1200/1200); folders `polybots_diag_coach_<run>_<step>_dev_dev2_20261204`. Polybots diagnostics,
not canonical.

| Save | Anchor / exposure | vs champion (Δ vs 1M ± SE) | vs :sample | vs rush | Lost after exposed move (cut) | Units lost | Cities t10 / levels t15 |
|---|---|---|---|---|---|---|---|
| allfeat 1M (reference) | — | 18.8% | 27.0% | 97.0% | 8.91 | 18.6 | 2.50 / 3.80 |
| **modal s11 1.5M (shipped)** | none / 1.0, 0.5 | **26.8% (+8.0 ± 2.8)** | 38.8% | 96.5% | 5.79 (35%) | 13.9 | 2.32 / 3.44 |
| modal s11 2.5M | none / 1.0, 0.5 | 27.5% (+8.8 ± 2.8) | 39.2% | 94.0% | 5.60 (37%) | 13.1 | 2.31 / 3.25 |
| modal s15 750k (s11 1.5M + 750k, `LEVEL_UP` 1.0) | none / 1.0, 0.5 | 30.8% (+12.0 ± 2.8) | 35.5% | 96.2% | 5.17 (42%) | 13.1 | 2.32 / 3.80 |
| modal s12 1.25M | none / 1.5, 0.75 | 25.0% (+6.2 ± 2.5) | 29.2% | 95.8% | 5.55 (38%) | 11.9 | 2.24 / 3.06 |
| az noanchor_s6 2.28M | none / 1.0, 0.5 | 19.0% (+0.2 ± 2.7) | 25.8% | 95.0% | 6.35 (29%) | 13.6 | 2.27 / 2.90 |
| az strong_noanchor_s4 1M | none / 2.0, 1.0 | 14.8% (−4.0 ± 2.3) | 20.0% | 91.5% | 4.95 (44%) | 11.8 | 1.89 / 2.35 |
| anchored runs (s2, sample_s5, modal s1) to 1-2M | 1.0 / 1.0, 0.5 | within noise of 1M | | ~97% | 0-10% cut | | |

- **f3** (`search_extras.py`, DEV-2 200 games, paired with Kevin's 1M + f3 42.5%): s11 1.5M + f3 **46.0%**
  (+3.5 ± 4.7); noanchor_s6 1.25M + f3 36.0% (−6.5 ± 4.3). Folders `polybots_diag_coach_f3_*_vs_champion_dev2_20261204`.
- **Shipped:** W&B `devin_coach_v1_modal_s11_1500k:v0` (sha256 daa6bfaf). Passes "vs champion ≥ 1M" and rush ≥ 95,
  **misses the 50% exposure cut** (no save with rush ≥ 95 reached 50%). Follow-up candidate: W&B
  `devin_coach_v1_modal_s15_750k:v0` (sha256 7825190d; +4.0 ± 2.8 vs s11 1.5M, cut 42%, levels t15 +0.35 ± 0.23, none
  significant, no f3 yet).
- **Findings:** the anchor KL (1.0) kept every anchored run equal to 1M; no-anchor runs peak (~1.5M) then lose rush;
  doubled exposure weights cut 64-71% but lose wins; the play-time filter (`--unit-safety strict`) cuts exposed losses
  62-69% but wins fall to 6-8% with total losses unchanged; the opening is unchanged (rider turn 1, Organization turn 2).
- Details: `docs/coach-v1-handback.md`.

### 2026-12-04: B0 fine-tuned with all the extra polybots inputs, alone and under f3 (Kevin, diagnostics)

**Run:** `kevin_b0_allfeat_e24` on Kevin's Mac. It fine-tunes B0 (`--init-from`, CHANGELOG 117) with all the extra polybots inputs: `POLYVISION_POLYBOTS_EXTRA=1`, unit status, the wrapper's village rules and city-wall mask off, and 7 extra action families. 24 envs, about 1.5M steps, paused. The checkpoints are not on W&B yet; model_checkpoint_1000000 is sha256 04d9a09714d3.

**Without search.** Each cell is 400 games: DEV 1-100 plus DEV-2 5001-5100, both seats, argmax. Δ is the paired difference against the B0 rerun on the same games.

| Checkpoint | vs champion | vs champion:sample | vs rush | Folder (`outputs/evaluations/`) |
|---|---|---|---|---|
| B0 (rerun) | 8.0% | 17.2% | 98.0% | `polybots_diag_b0_rerun_dev_dev2_20261204` |
| step 0 (B0 grown to the new interface) | 5.2% (Δ −2.8 ± 1.5) | 11.3% (Δ −6.0 ± 2.2) | 92.2% (Δ −5.8 ± 1.4) | `polybots_diag_allfeat_step0_dev_dev2_20261204` |
| 200k | 5.2% (Δ −2.8 ± 1.6) | 9.5% (Δ −7.7 ± 2.2) | 90.7% (Δ −7.2 ± 1.6) | `polybots_diag_allfeat_200k_dev_dev2_20261204` |
| **1M** | **18.8% (Δ +10.7 ± 2.3)** | **27.0% (Δ +9.8 ± 2.8)** | 97.0% (Δ −1.0 ± 1.1) | `polybots_diag_allfeat_1m_dev_dev2_20261204` |
| 1.2M | 17.7% (Δ +9.8 ± 2.2) | 25.0% (Δ +7.7 ± 2.6) | 96.8% (Δ −1.3 ± 1.1) | `polybots_diag_allfeat_1200k_dev_dev2_20261204` |

- The step-0 drop comes from the interface change itself: with the rules off, B0 loses the wrapper's forced village moves.
- PPO recovers and then passes B0.
- 1M was picked as best on these dev seeds, so it is a selection, not a held-out result.

**Under f3.** This is Devin's f3 search with the flags of `polybots_diag_worlds4_f2_twoply_vs_champion_dev2s1_20261203`, run through `tools/search_extras.py` (CHANGELOG 118). AWS m7i-flex.large, DEV-2 5001-5100. The baselines are paired on the same games.

| Opponent | 1M + f3 | B0 + f3 (Devin) | Δ | 1M alone | B0 alone | Folder |
|---|---|---|---|---|---|---|
| champion (200 games, both seats) | **42.5%** | 23.5% | +19.0 ± 4.1 (55 / 17) | 16.6% | 8.5% | `polybots_diag_worlds4_f3_allfeat1m_twoply_vs_champion_dev2_20261204` |
| champion:sample (90 games, seat 1; time ran out) | 41.1% | 37.8% | +3.3 ± 7.3 (23 / 20) | 28.9% | 16.7% | `polybots_diag_worlds4_f3_allfeat1m_twoply_vs_sample_dev2s1_20261204` |

- Under f3 the 1M checkpoint takes about 27 s per turn on the VMs, against about 12 s for B0. The difference is the extra inputs, which have no fast encoder path.
- f3's model of the opponent's reply is the argmax champion. That may explain why the gain is large against the argmax champion and not significant against the sampling one.

### 2026-12-02: turn search on sampled worlds, with no hidden information (diagnostic)

Run by Devin (Claude agent) on Devin's Mac (CPU, 6 processes), on the `oumaji_s1` final checkpoint
(`model_checkpoint_6832896` of `PolybotsCombat-v0__polybots_az_cpu_oumaji_s1__1__1796109974`). **Diagnostic, not
canonical**: seeds 1–50 in both seats against the argmax champion (100 games), argmax learner, ± is one standard error
of the paired difference.

Settings are those of the fair K=32 row below (`--reply --reply-model champion --fog-critic`), plus `--worlds 4`.
The forks are no longer the true game. Each candidate turn, and the reply model's turn after it, is played in 4 worlds
built from our own view (`tools/world_sampler.py`), and the score is averaged over the worlds (a game that ends in a
world scores the outcome reward: 30 for a win, −10 for a loss).
- **How a world is built:** explored tiles, our stars, techs, tasks, units and cities are copied from our view. The
  rest is sampled:
  - unexplored terrain;
  - the enemy capital (on one of the quadrant centres);
  - other enemy cities and units (units last seen near where they walked into the clouds, plus enough to match our
    unit count);
  - enemy stars (what we had left at the end of our last turn) and enemy techs.
- **Reading the real game:** the search reads it only through `OwnView`. Tests make the other seat's view and
  true-state forks raise (`tools/tests/test_world_search.py`).
- **Engine patch:** this needs the small patch to polybots-engine in `tools/engine_patches/` (state export/import).
- **Replanning:** when the real game departs from the world the plan came from (a move into the clouds finds
  something else, or the next move is not legal), the rest of the turn is planned again.

| Search | K | Worlds | Win / loss / timeout | Paired Δ vs plain (7%) | Paired Δ vs fair, true-state forks (29%) | s per game | Evaluation |
|---|---:|---:|---|---|---|---:|---|
| Sampled worlds (no hidden information) | 32 | 4 | **13%** / 74% / 13% (seat 1: 16%, seat 2: 10%) | **+6 ± 4.0** (11 vs 5 games) | **−16 ± 4.9** (5 vs 21 games) | ~57 alone, 179 with 6 in parallel | `polybots_diag_worlds4_reply_k32_vs_champion_20261202` |

Baselines: `polybots_diag_oumaji_s1_final_vs_champion_20261201` (plain) and
`polybots_diag_fair_reply_k32_vs_champion_20261202` (fair, true-state forks).

How good the worlds were (checked against the true state after each plan, by `WorldDiagnostics`; the search never
sees these numbers):
- **Our view:** every one of the 12,840 worlds showed exactly our real view. 6.8% of them offered different legal
  moves: moves into the clouds, which depend on the terrain there. That part is the true game's legal-move list, which
  the plain policy also gets.
- **Hidden enemy units:** 37% of the true ones had a sampled unit within one tile (4,944 of 13,508, over worlds ×
  plans). 41% of the sampled ones had a true one within one tile (4,772 of 11,572).
- **Enemy capital:** when not yet seen, it was put on the right tile in 65% of worlds (3,609 of 5,560).
- **Enemy stars:** off by 3.4 on average.
- **Reply moves by hidden units:** 13% of the reply's unit moves came from units we cannot see, now sampled ones. The
  fair search on true forks had 15% from true hidden units.
- **Replanning:** 2.2 plans per turn. 1,592 replans came from the view departing from the world, and 167 from a planned
  move not being legal. 77 moves were left to the plain policy after 8 replans in one turn.

Results:
- Without hidden information the search still helps (+6 points over the plain policy, about 1.5 standard errors), but
  it keeps only about a quarter of the true-fork search's gain. So most of that search's +22 came from the hidden
  information.
- Losses rose to 74% (48% for the true-fork search). One likely cause is a confident plan built on a sampled position:
  the plan "wins" in a world by taking a capital or a city that is not where it was sampled. Another is a reply that
  misses the enemy units actually massing in the fog. Only 37% of hidden units are guessed within a tile.
- Next steps that would test this:
  - more worlds per turn (the average over 4 is noisy);
  - a better unit prior (from the enemy's score and its turns of production, rather than our own unit count);
  - scoring that discounts wins found only in some worlds.

### 2026-12-02: a fairer turn search against the champion (diagnostics)

Run by Devin (Claude agent) on Devin's Azure VM (CPU), on the `oumaji_s1` final checkpoint, with the same settings
as the 2026-12-01 section below. **Diagnostics, not canonical**: seeds 1–50 in both seats (100 games per row), argmax
learner, ± is one standard error of the paired difference. The search scores each candidate after the opponent's
whole reply. Two of the oracle's three leaks are removed:
- **Fog critic** (`tools/fog_critic.py`, `--fog-critic`): the critic reads only our observation. It was trained to
  predict φ + V_privileged on the true state, warm-started from the privileged critic, on 3,000 games
  (179k positions; seeds kept apart from these). Held-out R² is 0.966, against 0.786 for the privileged weights
  applied to the fogged input.
- **Generic reply model** (`--reply-model champion`): the reply comes from a fresh argmax champion with no game
  memory, not a copy of the real opponent.

**PARTLY ORACLE**: the forks still play out on the true state, so units and terrain under fog take part in the reply.
About 15% of the reply's unit moves came from units we could not see (`reply_hidden_unit_moves`). On 0.5 of our turns
per game the plan revealed new tiles, about 11 tiles each time (`plan_reveals`).

| Search | K | Opponent | Plain | Search win / loss / timeout | Paired Δ | Reply matched the real one | s per game | Evaluation |
|---|---:|---|---:|---|---|---|---:|---|
| Fair (fog critic, generic reply) | 32 | champion | 7% | 29% / 48% / 23% | +22 ± 4.4 | 1,278 / 1,381 | ~40 | `polybots_diag_fair_reply_k32_vs_champion_20261202` |
| Fair | 64 | champion | 7% | **32%** / 53% / 15% | **+25 ± 5.2** | 1,258 / 1,352 | ~54 | `polybots_diag_fair_reply_k64_vs_champion_20261202` |
| Fog critic, exact reply | 32 | champion | 7% | 30% / 48% / 22% | +23 ± 4.5 | 1,365 / 1,365 | ~40 | `polybots_diag_fogcritic_exactreply_k32_vs_champion_20261202` |
| Fair | 32 | champion:sample | 18% | 30% / 20% / 50% | +12 ± 5.6 | 167 / 1,556 | ~39 | `polybots_diag_fair_reply_k32_vs_sample_20261202` |
| Privileged critic, generic reply | 32 | champion:sample | 18% | 33% / 16% / 51% | +15 ± 5.8 | 181 / 1,515 | ~39 | `polybots_diag_oracle_modelreply_k32_vs_sample_20261202` |
| Fair | 32 | rush | 97% | 99% / 0% / 1% | +2 ± 2.0 | | ~21 | `polybots_diag_fair_reply_k32_vs_rush_20261202` |
| Plain policy (K=1) | 1 | champion:sample | | 18% / 30% / 52% | | | ~1 | `polybots_diag_plain_k1_vs_sample_20261202` |

"Plain" is the same checkpoint without search on the same games. For the argmax champion that is
`polybots_diag_oumaji_s1_final_vs_champion_20261201`.

Results:
- Most of the oracle's gain survives. Fair K=32 against the argmax champion is −7 ± 5.7 points from the full oracle
  (36%, `polybots_diag_search_oracle_reply_k32_20261201`).
- The fog critic costs nothing measurable: with the exact reply, it scores 30% against 29%.
- An imperfect opponent model still helps. Against the sampling champion, the generic model predicts the reply on
  only 11% of turns, and the search still gains +12.
- Not yet removed: forks on the true state. Fully fair worlds need a determinized state, which engine_fast cannot write. (Done the same day with a small engine patch: see the section above.)

**Expert iteration, round 1** (queued on the VM after these evaluations; `cluster/cloud/fair_search_next.sh`):
- **Search games:** fair search, K=8, 8 workers, seeds 1001+ (apart from evaluation seeds). 2,880 games against our
  own final snapshot, rush and both champions, 93 shards (`fair/out/searchdata_r1_w*` on the VM, not committed).
  The search won about 68% against our snapshot, 98% against rush, about 20% against the argmax champion and about
  24% against the sampling one.
- **Imitation:** `tools/kevinz_distill/train.py --init-from` the final checkpoint, 2 epochs, `--value-mix 0`.
  **It learned nothing measurable.** On held-out positions, agreement with the search's move was 64.8% before
  training and 63.4% after, and cross-entropy went from 1.197 to 1.211. The search picks a sampled turn over the argmax
  one on most turns (88% at K=32), but a sampled turn differs from the argmax one in only some of its moves, and
  which sample wins depends on the replayed forks, so the policy cannot predict it from its observation.
- **PPO:** league run `polybots_az_cpu_oumaji_searchimit_s1` from the imitated policy, with the champion in 10% of
  games and $5 capped. Since imitation changed little, this is in effect a league continuation of `oumaji_s1`. It was
  still training when this was written; it will be recorded when it finishes.

### 2026-12-01: Oumaji on polybots-engine, and an oracle turn search against the champion (diagnostics)

Ran by Devin (Claude agent): training on Devin's Azure VM (CPU), evaluations on the Mac. **Diagnostics, not
canonical**: `tools/evaluate_polybots.py --learner-tribe oumaji`, seeds 1–100 (search: 1–50) in both seats, drylands,
20 turns, argmax. Opponents are `champion_polybots` (kevinz917's champion ported onto polybots-engine, argmax;
its strength is theirs) and the rush bot. ± is one standard error of the paired difference.

**Training.** `polybots_az_cpu_oumaji_s1`: 6.83M steps from `distill_d332k_sp:v0` (Oumaji learner,
`CRITIC_WARMUP=200000`), W&B run `gfvm1w4r`, `outputs/experiments/polybots_az_cpu_oumaji_s1.json`.
`polybots_az_cpu_oumaji_vs_champion_s1` (still training when this was written) continues it against the champion;
its 2M checkpoint was evaluated to decide whether to keep it.

| Checkpoint | vs champion W / L / T | vs rush win | Paired vs `oumaji_s1` final | Evaluation |
|---|---|---:|---|---|
| `oumaji_s1` final (6.83M) | 7.5% / 78.5% / 14% | 98.0% | | `polybots_diag_oumaji_s1_final_vs_champion_20261201` |
| `oumaji_vs_champion_s1` 2M | 6.0% / 86.5% / 7.5% | 92.5% | champion −1.5 ± 2.2 (8 / 11), rush −5.5 ± 2.0 (3 / 14) | `polybots_diag_oumaji_vs_champion_2m_vs_champion_20261201` |

Head to head, 2M (A) against the `oumaji_s1` final (B), 200 games: A wins 45.5%, B 39.5%, timeout 15%
(`polybots_diag_oumaji_vs_champion_2m_h2h_oumaji_s1_20261201`). Training against the champion had not
helped by 2M steps (its training-game win rate against the champion stayed at 3–5%).

**Oracle turn search** (`tools/search_polybots.py`, on the `oumaji_s1` final). At each of our turns the game is forked
K times (reset with the same seed and a replay of every move; the engine is deterministic). Fork 0 plays the argmax
turn, the others sample it. The best candidate is played. **ORACLE**: the forks are the true game, and the score uses
the privileged critic (full board) and the opponent's own view. With `--reply` a copy of the real opponent (the argmax
champion, with its own copy of the game memory) plays its whole reply in each fork, so the search knows the exact reply
(the prediction matched the real reply in 2,645 of 2,645 checked turns). These are upper bounds for a fair search,
never arena results. K=1 reproduces the plain policy (8 of 8 games identical,
`polybots_diag_search_oracle_k1_check_20261201`). 100 games against the champion per row, paired with the plain policy
on the same games (7%).

| Score | K | vs champion win | Paired Δ (only search won / only plain won) | Loss / timeout | s per game | Evaluation |
|---|---:|---:|---|---|---:|---|
| φ + V before EndTurn | 8 | 10% | +3 ± 3.6 (8 / 5) | 65% / 25% | ~3 | `polybots_diag_search_oracle_k8_20261201` |
| φ + V before EndTurn | 32 | 23% | +16 ± 4.7 (20 / 4) | 63% / 14% | ~5 | `polybots_diag_search_oracle_k32_20261201` |
| φ + V before EndTurn | 64 | 7% | 0 ± 3.5 (6 / 6) | 71% / 22% | ~10 | `polybots_diag_search_oracle_k64_20261201` |
| φ + V before EndTurn | 128 | 17% | +10 ± 4.1 (14 / 4) | 66% / 17% | ~20 | `polybots_diag_search_oracle_k128_20261201` |
| φ + V after the reply | 8 | 26% | +19 ± 4.9 (23 / 4) | 63% / 11% | ~8 | `polybots_diag_search_oracle_reply_k8_20261201` |
| φ + V after the reply | 32 | 36% | +29 ± 5.0 (31 / 2) | 45% / 19% | ~26 | `polybots_diag_search_oracle_reply_k32_20261201` |
| φ + V after the reply | 64 | **40%** | **+33 ± 5.3** (36 / 3) | 38% / 22% | ~41 | `polybots_diag_search_oracle_reply_k64_20261201` |

Results:
- Scored before EndTurn, more candidates stop helping after K=32 (pooled K ≥ 32: about 16%, +9 points): picking the
  best of many by a noisy score picks the critic's errors.
- Scored after the opponent's reply, the gain grows with K. The before-EndTurn score could not see the
  counterattack.
- Against rush (K=8 and K=32, before EndTurn): 99% against 97%, +2.
- Not yet measured: how much of the gain survives without hidden information (fog-only critic, φ from our own view,
  a mismatched opponent model, commit up to the first reveal; fully fair worlds would need kevinz917's `belief.py`
  sampler, since engine_fast cannot write a state).

### 2026-11-30: distillation of kevinz917's champion into the 4M interface (diagnostic)

Ran by Devin (Claude agent), on the Mac. **The strength comes from kevinz917's champion** (Apache-2.0, 7.7B samples
of their self-play); these students only imitate it. Not a new combat reference: the canonical combat pool was not
run. Write-up: docs/distillation.md.

- **Data:** 600 champion self-play games on their engine (rules 123, Bardur mirror, 11×11 Drylands), 436,356
  positions, labelled by the champion over our legal actions. It puts 5.5% of its mass on moves our 4M interface
  cannot express. Speed: 225 positions/s with 4 workers.
- **Training:** `tools/kevinz_distill/train.py`, CE to the teacher's distribution; critic and privileged critic on
  0.5 × teacher value + 0.5 × outcome. MPS, ~700 samples/s.
- **DAgger:** one round of student data (~96k positions) was generated but not trained on yet.
- **Evaluation** (kevinz diagnostic): seeds 1–50 in both seats, 30 turns per side. Paired with
  `kevinz_diag_riders8m_vs_champion_raw_11`.

| Checkpoint | Arch, params | Epochs | Held-out KL / top-1 | vs champion W / L / T | Paired Δ vs riders 8M | vs rush | Evaluation |
|---|---|---:|---|---|---|---|---|
| `d332k_sp` | `spatial_resnet_composed`, 331,682 | 3.5 | 0.292 / 52.4% | 9 / 72 / 19 | +9.0 ± 2.9 points | 100 / 0 / 0 | `outputs/evaluations/kevinz_diag_distill_d332k_sp_vs_champion_raw_11` |
| `dwide_sp` | `spatial_resnet_composed_wide`, 2,064,226 | 2.5 | 0.290 / 52.1% | 9 / 76 / 15 | +9.0 ± 2.9 points | 99 / 0 / 1 | `outputs/evaluations/kevinz_diag_distill_dwide_sp_vs_champion_raw_11` |

Results:
- Capacity made no difference.
- Against the 4M league on the same games: +8 points for both.
- **polybots diagnostic** (rules 124, other tribes, seeds 1–100 in both seats): vs rush 0.93 against riders 8M's
  0.90, paired +3.0 ± 2.5 (not significant); heuristic 1.00, random 1.00. Folder:
  `outputs/evaluations/polybots_diag_distill_d332k_sp_scripted_20261130`.
- Not evaluated: hero-1v1.
- `d332k_sp` is on W&B as `polyai-stanford/polyAI/distill_d332k_sp:v0`. `dwide_sp` is local only.
- Next: `cluster/kevinz_distill_rl.sh` from `d332k_sp`.

### 2026-11-23: exploiter of the riders 8M against kevinz917's frozen champion (diagnostic)

Ran by Devin (Claude agent), on the Mac. Run `kevinz_exploiter_riders8m_450k`: 449,280 steps in 2h17. That is 55
steps/s with 6 envs and 2 learner threads, while the polybots fine-tune shared the CPU. Not a new reference.

- **Setup.** `cluster/kevinz_exploiter.sh`, from branch `feat/kevinz-bot-riders`:
  - `--init-from runs/riders8m/riders_final_4m.cleanrl_model` (Kevin's riders final, 8M total)
  - a fresh privileged critic warmed up for 20k steps, because the checkpoint has none
  - `--old-logprob-recompute-tol 1e-3`
  - on their engine (rules 123), 11×11 Drylands, Bardur mirror, both seats
- **Opponents.** 75% the raw champion. The rest league snapshots: the frozen starting point plus the run's own
  checkpoints every 75k.
- **Reward.** The league recipe's combat reward (`cluster/combat_selfplay_v2.env`), with their engine's
  last-city outcome; 20 learner turns per game.
- **Training games.** 5,612 against the champion, **0 won**. Against the starting point, 29 of 721 won.
- **Evaluation** (kevinz diagnostic, not canonical): map seeds 1–50 in both seats, 30 turns per side. Paired with
  `kevinz_diag_riders8m_vs_champion_raw_11` (`--baseline`).

| Checkpoint | vs champion (W / L / T) | Mean rounds | Paired Δ vs start | Evaluation |
|---|---|---:|---|---|
| start (riders 8M) | 0 / 96 / 4 | 16.5 | — | `outputs/evaluations/kevinz_diag_riders8m_vs_champion_raw_11` |
| 75k | 0 / 95 / 5 | 16.6 | 0.0 (0 / 0 maps) | `outputs/evaluations/kevinz_diag_exploiter450k_75000_vs_champion_raw_11` |
| 150k | 0 / 99 / 1 | 16.1 | 0.0 | `outputs/evaluations/kevinz_diag_exploiter450k_150000_vs_champion_raw_11` |
| 225k | 0 / 100 / 0 | 9.8 | 0.0 | `outputs/evaluations/kevinz_diag_exploiter450k_225000_vs_champion_raw_11` |
| 300k | 0 / 100 / 0 | 8.8 | 0.0 | `outputs/evaluations/kevinz_diag_exploiter450k_300000_vs_champion_raw_11` |
| 375k | 0 / 99 / 1 | 10.8 | 0.0 | `outputs/evaluations/kevinz_diag_exploiter450k_375000_vs_champion_raw_11` |
| final (449k) | 0 / 100 / 0 | 13.5 | 0.0 | `outputs/evaluations/kevinz_diag_exploiter450k_final_vs_champion_rush_riders_11` |

The final checkpoint also played:
- **vs rush:** 82 / 6 / 12. The starting point won 100 / 0 / 0 on the same seeds, so the paired difference is
  **−18.0 ± 3.9 points** (18 maps-seats lost, none gained).
- **vs its own starting point:** 6 / 77 / 17.

**Conclusion.** The run did not exploit the champion and made the model worse everywhere else. It never won a
training game against the champion, so the outcome reward never paid, and the shaping alone moved the policy to
die faster: from 16.5 rounds down to 9 to 13.

Not worth repeating as is. What might give a learning signal:
- a reward the learner can earn while losing (rounds survived, cities held, damage traded)
- a weaker champion first (sampled, or a temperature schedule)
- a larger league share

The Farmshare commands for longer runs are in docs/kevinz-bot.md.

### Overnight sweep from the riders final, final (2.0M; 2026-11-22, Kevin's Claude agent; diagnostic)

Same eight runs as the halfway table below, at their final 2M checkpoints, each head to head against the riders
final (480 games, sampled, wiki pool; score counts a timeout as ½; margin is A's win rate minus B's, 95% CI over maps).

| Run (final, 2.0M) | Change | Win | Timeout | Loss | Score | Margin |
|---|---|---:|---:|---:|---:|---|
| `sweep_norules_t13` | t13, from no-rules final | 30.0% | 42.5% | 27.5% | 0.512 | [−0.03, +0.08] |
| `sweep_riders_t13_lr1e4` | t13, LR 1e-4 | 28.5% | 44.8% | 26.7% | 0.509 | [−0.04, +0.08] |
| `sweep_riders_t13` | t13 | 26.5% | 46.3% | 27.3% | 0.496 | [−0.07, +0.05] |
| `sweep_riders_t14` | t14 | 25.2% | 47.9% | 26.9% | 0.492 | [−0.08, +0.05] |
| `sweep_riders_t13_seed2` | t13, seed 2 | 22.9% | 51.9% | 25.2% | 0.489 | [−0.08, +0.03] |
| `sweep_riders_t13_city2` | t13, city reward 2 | 22.7% | 47.3% | 30.0% | 0.464 | [−0.14, −0.01] |
| `sweep_riders_control` | none | 19.6% | 52.1% | 28.3% | 0.456 | [−0.14, −0.03] |
| `sweep_riders_t13_ent02` | t13, entropy 0.02 | 18.1% | 46.0% | 35.8% | 0.411 | [−0.23, −0.12] |

- No run beats the riders final after 2M more steps; every margin crosses zero or is negative.
- The unchanged control got worse (0.522 at 1M → 0.456), so more of the same league training does not help.
- Timeouts stay at 42–52%. The timeout penalty (−13/−14) does not remove them.
- `sweep_norules_t13` improved in its second million (0.484 → 0.512) and has the fewest timeouts; it is playable
  in the play tool as "No rules, timeout −13: final".
- Folders: `outputs/evaluations/20261122_sweep_*_final_vs_riders_final_wiki_h2h_diagnostic`.

### 2026-11-20: league with seat swap, 4M and a 12M continuation

The 4M seat-swap league (`combat_pcritic_t1_league_swap_4m`) is the first combat model to win all 600 canonical
games. Its 8M continuation (`combat_pcritic_t1_league8m_seg1..4`) measured no gain against SimpleAgent:

| Candidate | Baseline | win Δ (95% CI) | maps better / equal / worse | loss Δ | timeout Δ |
|---|---|---|---|---|---|
| league_swap_4m | pcritic_teacher_2m seed 1 (its init) | +2.7 [+1.2, +4.5] | 11 / 109 / 0 | −1.2 [−2.5, −0.2] | −1.5 [−3.0, −0.3] |
| league_swap_4m | v2b_pcritic_2m seed 2 | +3.7 [+2.0, +5.7] | 17 / 103 / 0 | −2.5 [−4.0, −1.2] | −1.2 [−2.5, −0.2] |
| league8m_seg1 | league_swap_4m | −0.3 [−0.8, +0.0] | 0 / 118 / 2 | +0.0 [+0.0, +0.0] | +0.3 [+0.0, +0.8] |
| league8m_seg2 | league_swap_4m | −0.2 [−0.5, +0.0] | 0 / 119 / 1 | +0.2 [+0.0, +0.5] | +0.0 [+0.0, +0.0] |
| league8m_seg3 | league_swap_4m | −1.7 [−2.7, −0.8] | 0 / 110 / 10 | +0.2 [+0.0, +0.5] | +1.5 [+0.7, +2.5] |
| league8m_seg4 | league_swap_4m | −0.7 [−1.3, −0.2] | 0 / 116 / 4 | +0.2 [+0.0, +0.5] | +0.5 [+0.0, +1.2] |
| pcritic_s2_league_warm_2m | v2b_pcritic_2m seed 2 (its init) | +0.5 [−2.5, +3.3] | 17 / 93 / 10 | −1.8 [−3.5, −0.2] | +1.3 [−0.5, +3.3] |
| v2b_pcritic_hoard_2m seed 1 (diagnostic) | v2b_pcritic_2m seed 1 | +2.3 [−1.2, +6.0] | 19 / 87 / 14 | +0.3 [−1.3, +2.0] | −2.7 [−5.7, −0.0] |

All from `tools/compare_combat_evals.py BASELINE CANDIDATE` (ppo_argmax, bootstrap CI over the 120 maps).

- **Segments.** Driver: `cluster/combat_league_segment.sh` (from Farmshare `~/polyAI-wt/league3/logs/league8m_segment.sh`;
  settings from that worktree's `logs/league_env.sh`, quoted in the 4M row). Chained with `--dependency=afterok`.
  What does not carry over between segments: Adam state, PFSP counts (in memory per env worker), own snapshots
  (each segment's run directory starts empty, hence the earlier models as fixed opponents), the W&B run.
- **League win rate is not a strength measure.** `runs/<run>/league_stats.json` (all league games of the run,
  both seats mixed): win against all league opponents 0.79 (4M), then 0.82, 0.81, 0.83, 0.80 for segments 1–4,
  with no trend. Each segment beat its own 200k snapshot 0.75–0.82 of the time, and every opponent, old or new,
  falls in the same band (lowest per-opponent rates 0.71–0.77).
- **Head-to-head** (`tools/evaluate_combat_h2h.py`, CHANGELOG 093; 120 eval_validation maps, 5 games per seat
  order, seed 42, both sides sampled; A's point of view; CIs over maps):

  | A vs B | Evaluation | A win | B win | Timeout | A win as tribe 0 / tribe 1 | Margin A − B (maps A ahead / level / B ahead) |
  |---|---|---|---|---|---|---|
  | seg4 vs league_swap_4m | `outputs/evaluations/20261120_combat_pcritic_t1_league8m_seg4_vs_league_swap_4m_combat_h2h_eval_validation` | 43.7% [41.9, 45.3] | 50.0% | 6.3% | 85.5% (B 8.0%) / 1.8% (B 92.0%) | −6.3 [−9.3, −3.6] (16 / 61 / 43) |
  | league_swap_4m vs itself (control) | `outputs/evaluations/20261120_combat_pcritic_t1_league_swap_4m_vs_itself_combat_h2h_eval_validation` | 48.1% [46.6, 49.5] | 49.1% | 2.8% | 90.8% / 5.3% | −1.0 [−3.8, +1.7] (24 / 69 / 27) |

  The control's margin is zero within its CI, so the evaluator is unbiased. Jobs 2000912 and 2000913.
- **Conclusion.** Against SimpleAgent the 4M model is saturated (100%), and 8M more league steps did not
  improve it; seg3 and seg4 are slightly worse and win later (mean win turn 8.8 → 10.2). Head-to-head, the 8M
  continuation (SimpleAgent games off) is **weaker** than its 4M starting point (−6.3 points), so it is not a
  new best model; **`combat_pcritic_t1_league_swap_4m` stays the best combat model.**
- **The seat decides most games.** Between equal models the first mover (tribe 0) wins about 90% and the second
  about 5% (seat gap +85.5 points, every map favours tribe 0).
- **Unexplained: training league win rate.** In training the learner beats league opponents 0.77–0.83 of the
  time, even near-copies of itself (its own 200k snapshot), with seats mixed 50/50. Here an equal opponent
  in mixed seats gets about 0.5. The two disagree, and the cause is not known. One possibility is that league
  opponents play worse during training than in the h2h evaluator (e.g. how they are loaded, observed or
  sampled in `combat_selfplay.py`). Worth checking before trusting any league-internal statistic.
### Overnight sweep from the riders final, halfway (1.0M of 2M; 2026-11-22, Kevin's Claude agent; diagnostic)

- Setup: every run warm-starts from the riders final, except `sweep_norules_t13`, which starts from the no-rules final.
- Each changes one setting. "t13" / "t14" mean `POLYVISION_COMBAT_REWARD_TIMEOUT` −13 / −14 (default −10; loss −15).
- Measured head to head against the riders final: 480 games each, sampled, wiki pool.

| Run (step 1.0M) | Change | Win | Timeout | Loss | Score | Margin |
|---|---|---:|---:|---:|---:|---|
| `sweep_riders_t13_seed2` | t13, seed 2 | 30.4% | 45.4% | 24.2% | 0.531 | [+0.01, +0.12] |
| `sweep_riders_control` | none | 29.8% | 44.8% | 25.4% | 0.522 | [−0.02, +0.11] |
| `sweep_riders_t13_city2` | t13, city reward 2 | 30.0% | 43.5% | 26.5% | 0.518 | [−0.03, +0.09] |
| `sweep_riders_t14` | t14 | 26.9% | 45.8% | 27.3% | 0.498 | [−0.06, +0.05] |
| `sweep_riders_t13` | t13 | 25.8% | 46.0% | 28.1% | 0.489 | [−0.08, +0.03] |
| `sweep_norules_t13` | t13, from no-rules final | 24.6% | 47.7% | 27.7% | 0.484 | [−0.09, +0.03] |
| `sweep_riders_t13_lr1e4` | t13, LR 1e-4 | 25.0% | 41.5% | 33.5% | 0.457 | [−0.15, −0.02] |

- After 1M steps no change beats the unchanged control, and the timeout penalty has not reduced timeouts (41–48%).
- The lower learning rate is worse.
- Folders: `outputs/evaluations/20261122_sweep_*_vs_riders_final_wiki_h2h_diagnostic`.

### Final league checkpoints (2026-11-21, Kevin's Claude agent; `phase2_pool_1v1_wiki`)

Against SimpleAgent (eval_validation of the wiki pool, 120 maps × 5, seed 42; canonical for that pool):

| Checkpoint | argmax W / T / L | sampled W / T / L | Folder |
|---|---|---|---|
| rules on, best (2.0M) | 99.7 / 0.0 / 0.3% | 98.7 / 0.8 / 0.5% | `outputs/evaluations/20261121_ruleson_best_2m_combat_eval_validation_wiki_canonical` |
| no rules, final (8M) | 96.0 / 2.7 / 1.3% | 94.0 / 5.5 / 0.5% | `outputs/evaluations/20261121_norules_final_8m_combat_eval_validation_wiki_canonical` |
| riders branch, final (8M total) | 99.3 / 0.7 / 0.0% | 98.3 / 1.7 / 0.0% | `outputs/evaluations/20261121_riders_final_8m_combat_eval_validation_wiki_canonical` |
| Devin's league, 12M (rules on, old maps) | 98.5 / 1.3 / 0.2% | 95.0 / 4.8 / 0.2% | `outputs/evaluations/20261121_devin_league_12m_combat_eval_validation_wiki_canonical` |

Head to head (480 games, sampled; diagnostic):

| A vs B | A win | Timeout | A loss | A score | Margin | Folder |
|---|---:|---:|---:|---:|---|---|
| riders final vs Devin's 12M | 61.3% | 26.5% | 12.3% | 0.745 | [+0.42, +0.55] | `outputs/evaluations/20261121_riders_final_vs_devin_league_12m_wiki_h2h_diagnostic` |
| riders final vs no-rules final | 27.3% | 49.2% | 23.5% | 0.519 | [−0.02, +0.09] | `outputs/evaluations/20261121_riders_final_vs_norules_final_wiki_h2h_diagnostic` |

- SimpleAgent is at the ceiling for all four checkpoints.
- The riders final beats Devin's newest checkpoint clearly. B plays under A's settings, with no wrapper rules, which costs a rules-trained model about 8 points (above).
- Against the no-rules final it is even. The riders branch was ahead at equal training (5.8M), and the no-rules run caught up by 8M.
- W&B: clean runs uploaded from the TensorBoard logs (group `league-2026-11`): `lwfxh78t` (rules on), `g69cysyd` (no rules), `2nm9j5r5` (riders).
- Checkpoint artifacts: `league_us_wiki_8m-best-2m`, `league_us_wiki_norules_8m-final`, `league_us_wiki_norules_riders_4m-final`.

### League runs in progress: head to head against their starting checkpoint (diagnostic, 2026-11-19, Kevin's Claude agent)

- Starting checkpoint (B): Devin's league8m segment 1 at 1.2M. The pool is `phase2_pool_1v1_wiki` eval_validation:
  120 maps × 2 replicates × both seat orders = 480 games per row, both sides sampling.
- Margin = A's wins − B's wins, with a bootstrap 95% CI over maps.
- In the no-rules rows, B plays under A's rules, with every wrapper rule off. That handicaps B by about 8 points
  (see the next section).
- Run on `feat/combat-optional-rules`, with the head-to-head fix of CHANGELOG 090.

| A (step of its run) | Run | A win | A loss | Timeout | Score | Margin | Folder |
|---|---|---:|---:|---:|---:|---|---|
| 1.0M | `league_us_wiki_8m` (rules on) | 52.9% | 24.4% | 22.7% | 0.643 | +0.29 [+0.21, +0.35] | `outputs/evaluations/20261119_progress_ruleson_1000000_vs_seg1_1200000_wiki_h2h_diagnostic` |
| 2.0M | rules on | 61.9% | 16.7% | 21.5% | 0.726 | +0.45 [+0.39, +0.52] | `outputs/evaluations/20261119_progress_ruleson_2000000_vs_seg1_1200000_wiki_h2h_diagnostic` |
| 3.4M | rules on | 55.8% | 20.8% | 23.3% | 0.675 | +0.35 [+0.28, +0.43] | `outputs/evaluations/20261119_progress_ruleson_3400000_vs_seg1_1200000_wiki_h2h_diagnostic` |
| 1.0M | `league_us_wiki_norules_8m` | 52.1% | 21.9% | 26.0% | 0.651 | +0.30 [+0.23, +0.38] | `outputs/evaluations/20261119_progress_norules_1000000_vs_seg1_1200000_wiki_h2h_diagnostic` |
| 2.2M | no rules | 42.9% | 19.0% | 38.1% | 0.620 | +0.24 [+0.18, +0.30] | `outputs/evaluations/20261119_progress_norules_2200000_vs_seg1_1200000_wiki_h2h_diagnostic` |

Top-move replays (`--mode argmax`, otherwise identical; 474 and 471 of 480 games distinct):

| A | Moves | A win | A loss | Timeout | Margin | Folder |
|---|---|---:|---:|---:|---|---|
| rules on 3.4M | sampled | 55.8% | 20.8% | 23.3% | [+0.28, +0.43] | (above) |
| rules on 3.4M | top move | 53.7% | 28.3% | 17.9% | [+0.18, +0.33] | `outputs/evaluations/20261119_progress_ruleson_3400000_vs_seg1_1200000_wiki_h2h_argmax_diagnostic` |
| no rules 2.2M | sampled | 42.9% | 19.0% | 38.1% | [+0.18, +0.30] | (above) |
| no rules 2.2M | top move | 37.7% | 22.9% | 39.4% | [+0.07, +0.23] | `outputs/evaluations/20261119_progress_norules_2200000_vs_seg1_1200000_wiki_h2h_argmax_diagnostic` |

Timeouts barely change without sampling (23 → 18%, 38 → 39%), so sampling noise is not why games time out. Decisive
games end around turn 14–15 either way.

Later checkpoints against earlier ones of the same run (480 games each, sampled, same pool and seeds):

| A vs B | A win | B win | Timeout | A score | Margin | Folder |
|---|---:|---:|---:|---:|---|---|
| rules on 4.8M vs rules on 2.0M | 31.7% | 33.1% | 35.2% | 0.493 | [−0.08, +0.05] | `outputs/evaluations/20261119_progress_ruleson_4800000_vs_ruleson_2000000_wiki_h2h_diagnostic` |
| no rules 3.2M vs no rules 1.0M | 41.5% | 25.4% | 33.1% | 0.580 | [+0.09, +0.23] | `outputs/evaluations/20261119_progress_norules_3200000_vs_norules_1000000_wiki_h2h_diagnostic` |

- The rules-on run has not improved since 2.0M: 2.8M more steps gave no measurable gain.
- The no-rules run (road reward from 2.38M) is still improving.

Riders branch against the plain no-rules run at equal training (both from the no-rules run's 4.0M; 480 games):

| A vs B | A win | B win | Timeout | A score | Margin | Folder |
|---|---:|---:|---:|---:|---|---|
| riders 1.8M (5.8M total) vs no rules 5.8M | 31.7% | 14.6% | 53.7% | 0.585 | [+0.12, +0.23] | `outputs/evaluations/20261120_riders_1800000_vs_norules_5800000_wiki_h2h_diagnostic` |

- The Riding / Rider / Roads rewards (CHANGELOG 091) made the branch stronger.
- More than half of these games time out.

### Wrapper rules switched off at evaluation time (diagnostic, 2026-11-18, Kevin's Claude agent)

This switches off the optional wrapper rules (CHANGELOG 090) for a checkpoint trained with them on. The checkpoint is
`combat_pcritic_t1_league_swap_4m` (Devin), and the code is `feat/combat-optional-rules` (PR #34).

**Against SimpleAgent** (eval_validation, 120 maps × 5, seed 42; paired by map with `tools/compare_combat_evals.py`):

| Rules | Evaluation | argmax win | sampled win | random_legal loss | Paired argmax win vs rules on |
|---|---|---:|---:|---:|---|
| all on (as trained; canonical) | `20261118_league_swap_4m_rules_on_eval_validation` | 100.0% | 99.0% | 18.2% | — |
| village rules off | `20261118_league_swap_4m_rules_village_off_eval_validation_diagnostic` | 99.7% | 99.2% | 24.2% | −0.3 [−0.8, +0.0] |
| all off | `20261118_league_swap_4m_rules_all_off_eval_validation_diagnostic` | 99.2% | 98.2% | 24.8% | −0.8 [−1.7, −0.2] |

SimpleAgent is at the ceiling for this checkpoint, so the comparison cannot show a gain. Without the rules, a random
player loses 6.7 points more often ([+2.5, +11.2]): the rules mainly protect weak play.

**Against itself** (`20261118_league_swap_4m_rules_off_vs_on_selfplay_diagnostic`):
- Setup: the same checkpoint plays both sides, sampling. One side has every rule off, the other every rule on, and
  each side plays both seats and both code paths. 800 games; win 1, timeout 0.5, loss 0.
- The rules-off side scores **0.419 [0.388, 0.450]**: 0.62 moving first and 0.22 moving second. The same matchup with
  the same rules on both sides scores 0.685 and 0.320.
- So a policy trained with the rules is about 8 points weaker without them. It learned to rely on them.
- An example: with fewer than 2 cities it never saw a village CAPTURE it could choose, because the rule made that
  capture itself.
- Whether training without the rules ends up stronger needs a run trained with them off, compared head to head.

### Training-game diagnostics (before the canonical evaluation)

Combat is judged by win rate against SimpleAgent (11×11, 1v1, CAPITALS mode, 20 turns). The canonical combat
evaluation (`tools/evaluate_combat.py`, docs/evaluation.md, CHANGELOG 072) was added on 2026-11-14; the rows below
predate it and are **diagnostics from training games** (rate over the last 500 games, averaged over each run's final
250k steps; about 9,000 games per run), not canonical results.

| Date | Name | Steps | Seeds | Ran by | Win (mean, per seed) | Loss | Timeout | Notes |
|---|---|---:|---|---|---|---:|---:|---|
| 2026-11-13 | combat_cap_all_2m | 2M | 1, 2, 3 | Kevin | **47.1%** (46.2, 48.3, 46.9) | 2.1% | 48.9% | All shaping, tech and capital terms. Best; still rising at 2M. W&B `vis7ipn7`, `lodsg4x4`, `4qzq4ajx`. |
| 2026-11-13 | combat_cap_good_2m | 2M | 1, 2, 3 | Kevin | 38.9% (41.7, 37.3, 37.8) | 1.5% | 59.5% | As `cap_all` without regional attack and early-win taper. Flat since 1M. W&B `ggq4vz9n`, `vse7p4e2`, `5l9u6h3f`. |
| 2026-11-13 | combat_cap_only_2m | 2M | 1, 2, 3 | Kevin | 36.8% (35.1, 37.9, 37.3) | 2.7% | 57.6% | Default reward plus `capital_hold=1`, `capital_region_kill=0.5`. W&B `liv3ko74`, `medxoi7u`, `p5li4rd7`. |
| 2026-11-13 | combat_none_2m | 2M | 1, 2, 3 | Kevin | 33.9% (42.9, 29.3, 29.5) | 1.9% | 65.0% | Default combat reward (win 30, loss −10, timeout 0). W&B `ydaqpk19`, `f688v065`, `3dhods8m`. |

All four: commit `64c8095`, `spatial_resnet_local`, 16 envs, seeded-random maps from `phase2_pool_1v1/train`.
In `cap_all`, 47% of timeouts end with one of our units within 1 tile of the enemy capital; the army is mostly
warriors (12.6 of 15.9 units), and the tech terms cut Philosophy/Meditation from 64%/80% (`none`) to about 1%.
Tech-researched rates from these runs undercount by the loss rate (fixed in CHANGELOG 069).

