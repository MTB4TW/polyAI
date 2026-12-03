# 24-hour mission: final report (Oumaji, 11x11 Drylands, polybots-engine)

Mission window 2026-12-02 20:28 → 2026-12-03 20:28 UTC. Finals finished 13:45 UTC. All numbers are **polybots
diagnostics, not canonical** (CLAUDE.md rule 2). Full finals: `mission/finals.md` (evaluator, commit `a02339a` on
`claude/mission-eval-76a9dd`).

## Verdict

**We did not beat the champion.** The strongest agent, f3, wins **21.0% ± 2.5** (95% interval) of 1,000 held-out
games against kevinz917's argmax champion, against 8.2% for our starting policy B0. Nothing here supports
"superhuman" or elite-human play; no human games were available to test against.

## The final agent: f3

Tag `mission-safe-f3` = commit `1b4651d` (branch `claude/mission-fastpaths`, pushed). Exact command in
`mission/README.md` → "Deliverable". Components:
- **Policy B0**: `polybots_az_cpu_oumaji_s1` step 6,832,896 (332k-param `spatial_resnet_composed`, PPO from a
  distilled champion), W&B `polyai-stanford/polyAI/polybots_az_cpu_oumaji_s1_final:v0`.
- **Fair turn search** (`tools/search_polybots.py`, `tools/search_champion_candidates.py`, `tools/world_sampler.py`):
  32 candidate turns sampled from B0; each played in 4 worlds sampled from our own view only (unexplored terrain,
  enemy cities and units, stars are guessed); the champion network plays the opponent's reply (**opponent
  modelling with the champion's own weights, disclosed**); the score is the fog critic (`fog_critic_oumaji_s1:v0`
  on W&B) averaged with the champion's value head.
- **Two-ply**: each candidate is scored after the reply *and* our next turn (+8 vs the champion on DEV over f2).
- **Hard 30 s/turn limit**: internal 24 s deadline + a pre-replan budget check + best-plan fallback; Kevin's
  bit-exact fast paths (`eedb1bd`, 1.37x). 0 of 1,600 finals games had a turn over 30 s (slowest 27.6 s, mean 7.8 s).
- Fairness: an 18-agent audit (`mission/fairness-audit.md`) and a leak test with a negative control
  (`tools/tests/test_search_extensions_fair.py`) found no read of hidden state.

## Finals (held-out seeds 20001-20500 for the champion, 20001-20100 otherwise; both seats)

| Opponent | f3 W/L/T | f3 | f2 | B0 | f3 − f2 (paired) |
|---|---|---:|---:|---:|---|
| **argmax champion** (1,000 g) | 210/596/194 | **21.0%** | 16.8% | 8.2% | **+4.2 ± 1.6** (f3 − B0 +12.8 ± 1.5) |
| champion:sample (200) | 62/46/92 | 31.0% | 28.5% | 18.0% | +2.5 ± 4.2 |
| snapshot:B0 (200) | 145/31/24 | 72.5% | 67.5% | 59.5% | +5.0 ± 4.0 |
| rush (200) | | 99.0% | 98.5% | 97.0% | +0.5 ± 1.1 |

Held-out Elo (B0 = 1000): champion 1301, **f3 1153** (1132-1177), f2 1118, champion:sample 1097.
Caveats: (1) the argmax-champion numbers are champion-modelled (audit estimate 6-12 points of that opponent's
results); (2) f3 lost ~5 points from DEV to held-out (26-27.5% timed on DEV), the expected cost of choosing among many
variants on DEV; (3) f3's gain over f2 is significant only vs the argmax champion and B0.

## What we tried (24 h, 6 Claude research sessions + 1 coordinator, 12 Azure VMs)

Worked: sampled-world fair search (f2, +11.5 vs sample over B0); **two-ply** (f3); the turn-deadline fix (0
violations at ~1 point cost); fast paths (speed only).

Failed or flat (each with paired tests, many replicated on clean seeds):
- **Learning**: distilling the champion as Oumaji (it plays Oumaji worse than B0); 4 PPO runs from B0 (all drift
  down; pipeline verified bug-free); expert iteration on search moves; macro-only DAgger fine-tunes m1/m2 (DEV-1 gains
  never replicated on DEV-2).
- **Value**: retrained, ensembled, recalibrated-to-realised-return critics, a critic of f3's own play (all ≤ 0; the
  2-critic ensemble's +4.5 failed on clean seeds).
- **Search**: deeper fair lookahead (4-ply, halving at 3 sizes), more worlds, K=48, quantile aggregation,
  keep-argmax, temperature, deviation, counter-move and macro (research/spend/strike/champion) candidates, sampled
  replies, material term, scouting bonus, belief model for hidden units, particle filter, watched moves, longer games.
- **Key diagnostic**: with the true hidden units and cities, two-ply wins 42% vs 26% (+16; units +9, cities +5). Hidden
  information is the biggest measured gap, but every fair way of guessing it better (belief: recall 0.29 → 0.50;
  particles; scouting) won nothing.

## Remaining weaknesses (traced losses, `mission/weaknesses.md`)

Army 2 units behind by turn 6 in most losses, and no candidate trains more; B0 researches one tech in 399/400 games
and the search can't make research pay; the critic is optimistic until about turn 12 against strong opponents;
hidden enemy units and cities (worth +16 if known).

## Resources

12 Azure VMs (D8als_v7, 8 vCPU, Azure for Students), ~$57.5 total projected at the deadline (cap $100); all mission VMs
deallocated (disks kept); `polyai-train` left running for Devin. Kevin's agent ran on AWS (speed work).

## Code and records

Branches (local unless noted): `claude/world-search-467a10` (pushed `fd155b9`), `claude/mission-fastpaths`
(final, `1b4651d`), `claude/mission-imitation-154c17` (pushed `61979bf`; later commits local),
`claude/mission-value-ceda0a`, `claude/mission-rl-*`, `claude/mission-eval-76a9dd` (finals `a02339a`).
Shared state: `mission/` (log, registry, leaderboard, plans, audits). Pushed 2026-12-03: branch `claude/mission-fastpaths` (tip `d76b3eb` = f3 + the closed, off-by-default `--counter-candidates` flag) and tag `mission-safe-f3` (`1b4651d`). Finals branch `claude/mission-eval-76a9dd` (`a02339a`) pushed too.
