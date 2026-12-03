# H3 gate: B0-US students as plain policies on DEV-2 (polybots diagnostic, not canonical)

B0-US = B0 widened to the unit-status interface (five view-only planes; the four attack-outcome features are zero
since the 19:45 fairness fix, `tools/arena_bot.translate`). Students = B0-US fine-tuned by `tools/kevinz_distill/train.py`
on f3's moves (finals settings, timed 24 s, two-ply) recorded with `--record-unit-status` on data seeds 39002-39073
(vs `champion_polybots`) and 39501-39572 (vs `champion_polybots:sample`), both seats: 72 shards, 41,213 positions
(72 blocks of 2 seeds x 2 seats = 288 games), attack-outcome columns zeroed. Gate: argmax plain policy, DEV-2 5001-5200 both seats, health-traced
(`tools/mission_rl/health_eval.py`), paired seed by seat with B0 (same code, same VM, polyai-rl2). Primary =
5001-5100 (200 games per opponent), as the coordinator asked; 5101-5200 secondary.

| student | fine-tune | held-out top-1 vs f3 (start 0.628) | champion, primary | champion, 5001-5200 | sample, primary | sample, 5001-5200 |
|---|---|---|---|---|---|---|
| usx_all | all positions, lr 3e-4, anchor KL 0.5, 3 ep | 0.607 | +0.5 +- 2.4 | -0.7 +- 1.7 | +1.5 +- 3.0 | +1.5 +- 2.2 |
| usx_dis | disagreements + 20% anchors, same | 0.609 | +1.5 +- 2.6 | -0.5 +- 1.7 | -1.0 +- 3.4 | +1.0 +- 2.3 |
| usx_a01 | all, lr 1e-3, anchor KL 0.1, 6 ep | 0.568 | -1.5 +- 2.1 | +0.0 +- 1.6 | -1.0 +- 3.3 | -1.5 +- 2.3 |
| usx_a0 | all, lr 1e-3, no anchor, 6 ep | 0.560 | +1.5 +- 2.7 | +1.5 +- 1.9 | -3.5 +- 3.4 | -0.3 +- 2.3 |

B0 (plain, same games): win 9.5% vs champion, 17.5% vs sample over 5001-5200.

Health (usx_all vs B0, 400 games vs champion): losing-trade share 46.3% vs 47.1%, attacker dies 23.7% vs 23.3%, kill
opportunities taken 78% vs 80%; vs sample 43.0% vs 43.5% losing trades. Attacks did not change.

Reading: no student beats B0; all differences are within about 1 SE. Fine-tuning does not fit the teacher: held-out
agreement with f3's move falls as training proceeds (0.628 -> 0.56-0.61), so f3's per-move choices (made by search
over sampled worlds and replans) are not a learnable target at this data size, with or without health inputs. H3 (a)
closes: not >= B0 by a margin that would justify a proposer test.

## H3 (b): view-only PPO from B0-US (us_ppo_kl2)

PPO from B0-US, KL anchor to B0-US (coef 1.0 constant), only the action head and the stem's unit-status channels
trainable (`--policy-trainable unit_status_heads`), `champion_polybots.env` recipe, 4 update epochs, 5 envs, ~165 SPS.
Checkpoint 500k: quick check DEV 1-50 both seats (`polybots_diag_usqc_ppo2_500000_*`, eval ids were
`polybots_diag_usqc_ppo_500000_*` on the VM): champion +1 +- 3.0, sample +4 +- 4.2 (100 games each). DEV-2 gate
(`polybots_diag_usgate_ppo2_500k_*`): champion primary +0.5 +- 2.3, 5001-5200 +0.0 +- 1.5; sample primary -3.5 +- 3.0,
5001-5200 -1.5 +- 2.0. Health vs champion: losing trades 47.9% (B0 47.1%), attacker dies 23.6% (B0 23.3%), kills taken
78% (B0 80%). Equal to B0. Stopped at 21:40 for the finals.

The first PPO run (us_ppo_kl, 18:12-19:45) is INVALID: its legal-action features carried the true-state attack
previews (audit-tk.md); its checkpoints and quick checks were set aside and are not reported.
