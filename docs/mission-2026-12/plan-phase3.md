# Phase 3 (from 06:45 UTC Dec 3): aim to beat the argmax champion

The user reset the objective: beat the strongest champion (`champion_polybots`, argmax, Bardur), aiming well above
50%. 30% is a checkpoint, not the goal. Report calibrated numbers; don't let the forecast cap the attempt.

**Primary metric** is now the win rate vs `champion_polybots` (argmax), reported with the disclosure that the
search models the opponent with the champion's network. Robustness checks: `champion_polybots:sample`,
`snapshot:B0`, rush. Wins, losses, timeouts and per-turn runtime violations are reported separately.

**Runtime**: hard limit 30 s per turn on one core. Each finalist needs a deadline-aware interrupt with a legal
best-so-far fallback, and is evaluated under that limit. Development runs may use deterministic budgets (for pairing);
the finals run under the wall-clock limit and count violations.

**Schedule**: freeze moves to 16:30 UTC; finals 17:00-20:00 on all VMs (held-out seeds 20001-20100 and more).

## Ranked shortlist

| # | Intervention | Failure it addresses | Mechanism | Cheapest test | Budget | Scale / stop |
|---|---|---|---|---|---|---|
| 1 | **Deep search under the time limit**: successive halving (score all K after one ply, keep the top 8 for two-ply, the top 2-4 for 4-ply), batching, caching, a hard per-turn deadline with best-so-far fallback | short horizon; turns over the limit | depth helped at every step (one-ply 30%, two-ply 48%, four-ply 56% ORACLE; fair two-ply +11 vs the champion) | fair halving-deep vs champion, seeds 1-50, paired with capped two-ply | search, 3-4 h, x-VMs | scale if >= +5 vs two-ply; stop if flat at 2 sizes |
| 2 | **Macro candidates under deep search**: research lines, all-in unit production, capital strikes, turns from the champion as Oumaji, temperature-diverse B0, other checkpoints | B0 researches one tech in 399/400 games, loses the army race by turn 6; the search only sees B0's proposals | one-ply could not credit moves that pay off later (research/spend candidates were -3 at one ply); a two-ply or deeper search can | two-ply + 8 macro candidates vs champion, seeds 1-25, paired with two-ply | imitation, 3 h, 1-2 VMs | scale if >= +5 at 50 games; stop if <= 0 |
| 3 | **Loss analysis -> targeted fixes, then targeted learning**: trace two-ply's losses to the argmax champion (army gap, missed captures, bad trades, runtime fallbacks); then fine-tune only B0's macro decisions (research / train-unit) on the deep search's choices | B0's own priors are what the search starts from | data from a 30% teacher at the decisions where B0 is weakest | evaluator: analysis from traced games (1 h); rl: record + fine-tune (4 h), gated as plain policy and as the search's base | evaluator + rl | stop if the student is not >= B0 as plain policy |
