# Finals (Dec 3, run 11:47-13:49Z): held-out validation

**Polybots diagnostic (not canonical).** Held-out seeds 20001-20500 (vs the champion) and 20001-20100 (robustness),
11x11 Drylands, 20 turns, both seats, Oumaji vs Bardur. Run by the evaluator on 12 Azure D8als_v7 VMs, 7 processes per VM.

**Finalist:** f3 = `mission-safe-f3` = 1b4651d: f2 + `--two-ply`, fast paths, `--turn-deadline 24 --max-replans 8
--cap-fallback plan` (hard 30 s per turn). Comparison arms: f2 at 35b4bc9 (untimed, as banked) and B0 (plain policy).

**White-box disclosure (fairness audit C1):** f2's and f3's reply model and score are the champion's own weights, so
every number against `champion_polybots` is *champion-modelled*, estimated 6-12 points higher than against an
opponent the search cannot model. B0 is a plain policy and reads nothing of the champion.

## Phase 4 addendum (Dec 3, 20:50Z)

No phase-4 finals were run. The only candidate, TK kill_only (claude/h1-tactical ad11836, finals build b7aec14), failed
the pre-registered entry rule on DEV-2 (paired -5.2 +- 2.5 vs f3 on 400 champion games; leaderboard Phase 4 section,
`outputs/evaluations/polybots_diag_mission_h0_tkdev2_vs_champion_5001_5200_20261203/analysis.md`). No held-out seeds were
used in phase 4. The results below stand; f3 (1b4651d) remains the deliverable. Disclosure from the phase-4 audit: f3's
real-turn arena-bot heuristic move (rare) could read the real turn's attack previews; a hardened build chose the same
moves with zeroed previews in 20/20 DEV games, so any bias is small and favours f3.

## Verdict
- **The claim "f3 beats the argmax champion" does not hold:** 21.0% (95% CI 18.5-23.5%) over 1,000 games, far below 50%,
  and that is before the white-box discount.
- **f3 is the strongest agent we have:** +4.2 +- 1.6 (1 SE) over f2 and +12.8 +- 1.5 over B0 vs the champion, paired on
  the same 1,000 games. Against the robustness opponents f3 is level with f2 (sample +2.5 +- 4.2, snapshot:B0 +5.0 +- 4.0,
  rush +0.5 +- 1.1) and ahead of B0 on all of them.
- **Runtime:** 0 games with a turn over 30 s in 1,600 f3 games; slowest turn 27.6 s; mean 7.8 s per turn.
- **DEV-to-held-out drift:** f3 was 26-27.5% timed vs the champion on DEV, and +7 to +11 over f2. Held out it is 21% and +4.2.
  This is consistent with selecting f3 on DEV (winner's curse). f2 (18% to 16.8%) and B0 (7.5% to 8.2%) barely moved.
  Seed blocks are stable: 20001-20100 21.5%, 20101-20300 20.2%, 20301-20500 21.5%.
- **Pairing caveat:** f3, f2 and B0 run different code. Paired differences hold in expectation, not game for game: batched
  two-ply rounds floats differently from sequential code.

## Results
Win CIs are 95% normal. A "turn > 30 s" is counted per game, because only the slowest turn of each game is recorded.

| Agent | Opponent | Seeds | Games | Win (95% CI) | W/L/T | Games with a turn > 30 s | Slowest turn | Mean s/turn |
|---|---|---|---|---|---|---|---|---|
| f3 (1b4651d, timed) | champion_polybots | 20001-20500 | 1000 | **21.0%** +- 2.5% | 210/596/194 | 0 games | 27.6 s | 7.8 s |
| f3 (1b4651d, timed) | champion_polybots:sample | 20001-20100 | 200 | **31.0%** +- 6.4% | 62/46/92 | 0 games | 22.4 s | 7.3 s |
| f3 (1b4651d, timed) | snapshot:B0 | 20001-20100 | 200 | **72.5%** +- 6.2% | 145/31/24 | 0 games | 22.1 s | 7.6 s |
| f3 (1b4651d, timed) | rush | 20001-20100 | 200 | **99.0%** +- 1.4% | 198/0/2 | 0 games | 22.4 s | 7.8 s |
| f2 (35b4bc9, untimed) | champion_polybots | 20001-20500 | 1000 | **16.8%** +- 2.3% | 168/645/187 | - (untimed / plain) | - | - |
| f2 (35b4bc9, untimed) | champion_polybots:sample | 20001-20100 | 200 | **28.5%** +- 6.3% | 57/51/92 | - (untimed / plain) | - | - |
| f2 (35b4bc9, untimed) | snapshot:B0 | 20001-20100 | 200 | **67.5%** +- 6.5% | 135/31/34 | - (untimed / plain) | - | - |
| f2 (35b4bc9, untimed) | rush | 20001-20100 | 200 | **98.5%** +- 1.7% | 197/0/3 | - (untimed / plain) | - | - |
| B0 (plain) | champion_polybots | 20001-20500 | 1000 | **8.2%** +- 1.7% | 82/802/116 | - (untimed / plain) | - | - |
| B0 (plain) | champion_polybots:sample | 20001-20100 | 200 | **18.0%** +- 5.3% | 36/69/95 | - (untimed / plain) | - | - |
| B0 (plain) | snapshot:B0 | 20001-20100 | 200 | **59.5%** +- 6.8% | 119/43/38 | - (untimed / plain) | - | - |
| B0 (plain) | rush | 20001-20100 | 200 | **97.0%** +- 2.4% | 194/1/5 | - (untimed / plain) | - | - |

Paired (game for game on the same seed and seat; f3 vs f2/B0 hold in expectation, different code):
- f3 - f2 vs champion_polybots: +4.2 +- 1.6 (1 SE) (n=1000, seeds 20001-20500; only-cand 144, only-base 102)
- f3 - B0 vs champion_polybots: +12.8 +- 1.5 (1 SE) (n=1000, seeds 20001-20500; only-cand 180, only-base 52)
- f3 - f2 vs champion_polybots:sample: +2.5 +- 4.2 (1 SE) (n=200, seeds 20001-20100; only-cand 37, only-base 32)
- f3 - B0 vs champion_polybots:sample: +13.0 +- 3.7 (1 SE) (n=200, seeds 20001-20100; only-cand 42, only-base 16)
- f3 - f2 vs snapshot:B0: +5.0 +- 4.0 (1 SE) (n=200, seeds 20001-20100; only-cand 37, only-base 27)
- f3 - B0 vs snapshot:B0: +13.0 +- 3.8 (1 SE) (n=200, seeds 20001-20100; only-cand 44, only-base 18)
- f3 - f2 vs rush: +0.5 +- 1.1 (1 SE) (n=200, seeds 20001-20100; only-cand 3, only-base 2)
- f3 - B0 vs rush: +2.0 +- 1.2 (1 SE) (n=200, seeds 20001-20100; only-cand 5, only-base 1)
- f2 - B0 vs champion_polybots: +8.6 +- 1.4 (1 SE) (n=1000, seeds 20001-20500; only-cand 139, only-base 53)
- f3 vs champion seeds 20001-20100: 21.5% (200 games)
- f3 vs champion seeds 20101-20300: 20.2% (400 games)
- f3 vs champion seeds 20301-20500: 21.5% (400 games)


## Bradley-Terry Elo (held-out games; B0 = 1000; snapshot games excluded)
Bradley-Terry Elo (held-out seeds 20000-29999; timeout = draw; B0 = 1000; 95% bootstrap over map seeds, 500 resamples; 4200 games, games against snapshot: opponents left out of the fit). Polybots diagnostic (not canonical).

| Agent | Elo | 95% interval | Games |
|---|---:|---|---:|
| champion | 1301 | 1280 to 1321 | 3000 |
| f3 (finals, timed) | 1153 | 1132 to 1177 | 1400 |
| f2 | 1118 | 1093 to 1143 | 1400 |
| champion:sample | 1097 | 1068 to 1123 | 600 |
| B0 | 1000 | 1000 to 1000 | 1400 |
| rush | 293 | 165 to 378 | 600 |


## Folders
`outputs/evaluations/polybots_diag_mission_finals_f3_vs_champion_heldout_20001_20500_20261203`,
`..._finals_f3_robustness_heldout_20001_20100_20261203`, `..._finals_f2_vs_champion_heldout_20101_20500_20261203`,
`..._finals_B0_vs_champion_heldout_20101_20500_20261203`, and the banked `polybots_diag_mission_{f2,B0}_heldout_20001_20100_20261203`.
