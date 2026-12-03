# Phase 2 plan: 00:30 to 20:28 UTC, Dec 3 (judge's ranking)

Written about 00:30 UTC Dec 3 by the phase-2 judge after reading README, log, leaderboard, weaknesses, audit, the
registry tail and the planners' four proposal sets. Every number is a **polybots diagnostic (not canonical)**.
Search agents' scores against `champion_polybots` are inflated (the reply model and half the value use the
champion's weights): champion:sample, rush and snapshot:B0 decide.

## 0. What the evidence says, in five lines

- f2 (29% vs champion:sample, 18% vs champion, seeds 1-50) is +11 over B0 on both opponents. Its +5/+6 over f1 is
  about 1 SE and was found among about 20 variants on the same seeds, so it may shrink on held-out seeds.
- Every search variant still plays B0's own candidate turns: one research, the same unit line, army gap +2 at t6,
  kill ratio about 0.25. Search reorders turns, it does not change the build order (weaknesses section 2).
- Adding turns from outside the policy failed three times: structured research/spend candidates -3,
  champion proposals -8, logit bonuses 0, forced research -12. Retrained critics failed (-3 to -14).
  PPO from B0 drifted down three times with no pipeline bug (rl-04).
- What has worked: better evaluation (champion-value mix +6, q25 aggregation +7 vs f1) and better world
  information (ORACLE all +13). More fair candidates bought little (K64 +3, noise).
- So the two credible levers are: (a) a better base policy that is still B0's own action interface (expert
  iteration from the strongest teacher we have), and (b) cheap scoring and budget changes inside f2.

## 1. Ranked experiments (hours 4-18: from about 00:30 to the 14:00 freeze)

Adoption rule for every row (skeptic proposal 2, adopted): a variant joins the stack only if it shows **at least +3
paired with f2 on seeds 1-50 vs champion:sample (100 games)**, repeats the sign on **seeds 51-100 (100 more
games)**, the combined 200 games are at least +1 SE (about +4), and rush stays at or above 95%. Results vs argmax
champion are reported but never decide alone. "Paired" means same seed and seat, f2 at 35b4bc9 (seeds 51-100: the
search-23 mix runs at da19b0e, which must reproduce 35b4bc9's play; spot-check 4 games first).

| Rank | Idea | Owner | Machine | First test | Hours | Expected gain | P | Stop rule |
|---:|---|---|---|---|---:|---|---:|---|
| 1 | **Expert iteration with a privileged teacher, disagreement positions only** (learning 1). The existing `--record` writer on true forks (PARTLY ORACLE teacher: K32, champion reply, fog critic; 29% vs champion, +22 over plain) labels positions; fine-tune B0 with `tools/kevinz_distill/train.py --init-from B0`, lr 3e-4, 1-2 epochs, value-coef 0, keeping only positions where the teacher's move differs from B0's argmax plus 20% agreeing anchors (new `--disagree-only`/anchor option, about 1 h). The student plays from its own view, so the deliverable stays fair. Optional: also record the candidate score vector for soft targets (learning 2) if it costs under 30 min. | imitation (trainer, filter); rl runs data and the plain-student evaluation | data: polyai-train + polyai-imit, 14 procs, 00:30-02:30, seeds 30000+, opponents 60% champion:sample / 30% champion / 10% rush, both seats (target 800+ games); training on polyai-imit | Plain student on DEV seeds 1-100 both seats: champion:sample 200, rush 200, champion 100, snapshot:B0 100, paired with B0 (minutes). If it passes, f2 with the student as the candidate policy vs sample seeds 1-50, paired with f2. Round 2 (student as the teacher's policy) from about 04:00 | 3.5 to the gate, +4 for round 2 | plain +4 to +8 vs sample; inside f2 +3 to +6 | 0.30 | Close at the gate (about 03:30) if the plain student is under +2 paired vs B0 on sample (200 games), or rush under 95%, or snapshot:B0 below B0's own 60.5%. Close round 2 if f2+student is not ahead of f2 on seeds 1-50 by 08:00 |
| 2 | **Search budget by game phase** (search 2 = strategy 1, merged). K=64 W=8 on our turns 0-7, K=32 W=4 on 8-12, K=16 W=2 from 13; total time per game within 1.3x f2. Choose K-heavy or W-heavy for the opening from search-31 (f2 with 8 worlds). Note: "K128 17%" in the audit is pre-EndTurn scoring and listed as not working, so this rests on the t6 finding and the +13 oracle gap, not on K. | search | polyai-search | f2 + `--k-schedule` vs sample seeds 1-50, paired with f2; then champion | 1 code + 1 test | +1 to +4 | 0.35 | Drop if under +2 paired at 100 games, or if seconds per game exceed 1.3x f2 |
| 3 | **Material term in the candidate score** (strategy 2, refined). Add lambda x (enemy units killed minus our units lost during our simulated turn and the champion reply), averaged over worlds, on turns 0-10. Use the change in material, not totals: totals depend on the sampler's guessed enemy units. This is a hand-set prior, not another retrained critic, and it targets the measured mechanism (champion kills 1.9 of ours by t6; phi weights units 0.1). | value (owns the critic scale), code reviewed by search | polyai-value from 02:30 (after value-04) | lambda 0.5 and 1.5 (critic units), each vs sample seeds 1-50 both seats, paired with f2, with `--trace`: report kill ratio and t6 unit gap too | 1 code + 1.5 test | +2 to +6 | 0.30 | Drop if both lambdas are under +2 paired and the kill ratio does not move. If the kill ratio improves but wins do not, try one lambda on seeds 51-100, then stop |
| 4 | **Local-deviation candidates** (search 1). About 20 of 32 candidates are the argmax turn with the 2nd or 3rd ranked action at one or two high-entropy decisions, then argmax; 12 stay sampled. Targets the 12.7/32 duplicate candidates and the tactical nature of search gains. First run the planned but never reported search-19 (temperature 2) on f2 as a cheap diversity check | search | Mac (search-19 on f2, 02:00) then polyai-search from about 05:30 | f2 + deviations vs sample seeds 1-50, paired with f2; then champion | 3-4 code + 1 test | +3 to +6 | 0.30 | Drop if under +2 paired at 100 games. If temperature 2 already loses 3 or more, cut the sampled share to 8 rather than dropping |
| 5 | **Sampled champion replies in 2 of 4 worlds** (search 4). `ChampionPolicy(sample=True)` with a per-fork RNG in `act_batch`; half the primary score is vs champion:sample, which f2 does not model. Expect a small loss vs argmax champion | rl (free after H3), imitation reviews the port change | polyai-rl2 from about 02:30 | f2 + sampled replies vs sample and vs champion, seeds 1-50, paired with f2 | 1.5 code + 2 test | +1 to +4 on sample; -1 to -2 on champion | 0.30 | Drop if the primary score (mean of both) is not up by 2 or more, or sample is under +2 |
| 6 | **Bagged fog critics**, only if value-04(b) (ensemble of original + shaped critic inside f2) shows +3 or more vs f2. 3 more shaped critics, different seeds and data splits, averaged; tests whether the gain is "two estimates" rather than champion knowledge. The root-value critic (learning 4b) is dropped: every retrained target so far lost | value | polyai-value, 05:00-08:00 | f2 with the 4-5 critic ensemble vs sample seeds 1-50, paired with f2 | 2 train + 1 test | +2 to +4 | 0.20 | Do not start if value-04(b) is under +3. Drop if the bag is not above the 2-critic ensemble |
| 7 | **Two-ply scoring rollout** (search 3), gated. After the reply, our argmax turn plus a second reply, then the critic mix; about 20 unique candidates to hold cost | search | Mac (gate), polyai-search (test) | Gate: depth-2 with `--world-oracle all` vs champion, seeds 1-25 both seats (50 games), against oracle depth 1 (25%) | 3-5 code + 0.5 gate + 1 test | +2 to +6 if the gate passes | 0.20 | Start only if search has ranks 2 and 4 running by 07:00. Drop if the oracle gate is not +5 or more over depth 1, or if it is not in a fair test by 10:00 |

**Rejected or folded in**

- Research DAgger (learning 3): its teacher still plays B0's candidates, which never learned to use new techs, and
  every forced-research test lost (rl-02 -12, search-18 -3). Not in 20 h.
- Capital-strike candidates (strategy 3): the same family as the spend/research candidates and champion proposals
  that all lost; belief guesses improved with no win gain (imit-08).
- Opening book from plain games (strategy 4): about 300 wins over a few confounded macro choices, many
  comparisons, map confounding. It also competes with rank 1 for the cheap plain-game compute.
- Endgame timeout mode (skeptic 4): vs champion:sample B0 leads on score in 3 of 107 timeouts and fair K32 in 10 of
  50 by cities, so the pool is small. Keep only the evaluator's 10-minute check of f2's 48 timeouts (score and city
  lead); reopen as one 100-game test only if 20 or more are leads.
- Fair ExIt from f2 soft targets (learning 2) as a separate track: teacher margin only +11; becomes the round-2
  option of rank 1 if the privileged round fails at the gate for "unlearnable hidden information" reasons.
- Leakage audit against rl-00@4M and oumaji_vs_champion@2M (skeptic 3): both are weaker than B0, so they test
  little. snapshot:B0 stays in the guards and in the final, and the claim states the leakage caveat.
- Already in flight and kept: search-30 (f2 + belief), search-31 (f2, 8 worlds), search-32/33 (f2 + q25,
  f2 + keep-argmax), value-04 (v3 critic, ensemble), search-22..24 (seeds 51-100 extensions). Each follows the
  adoption rule. f2 + q25 is the most likely early addition (q25 alone was +7 vs f1).

## 2. Compute allocation, now to 18:00 UTC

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

## 3. Evaluation plan

**Now (01:30-07:00, polyai-eval): bank f2 and B0 on held-out seeds 20001-20100** (skeptic 1, adopted). f2 is the
safe deliverable and therefore a final candidate, so this is within the README rule. It gives an honest floor,
measures how far dev scores drifted, and shortens the final (later finalists pair with these games). B0 is
minutes. If f2 drops more than 6 points below its dev 29% vs sample, every dev gain below +6 is treated as
suspect when building the stack.

**From 16:00: final held-out run**, evaluator only, seeds 20001-20100, both seats, fixed DEV settings (Oumaji,
map 1, 11x11, 20 turns), sharded by seed over all six VMs.

| Finalist | vs champion:sample | vs champion | vs rush | vs snapshot:B0 |
|---|---:|---:|---:|---:|
| F1: the stack (f2 + adopted variants), frozen at 14:00 | 200 | 200 | 100 (seeds 20001-20050) | 100 (seeds 20001-20050) |
| F2: runner-up (the stack minus its least certain part, or f2 + the plain student if rank 1 passed) | 200 | 200 | 100 | 100 |
| f2 at 35b4bc9 | banked | banked | banked | banked |
| B0 plain (and the plain student if rank 1 passed) | 200 | 200 | 200 | 200 |

About 600 search games per finalist (about 5 VM-hours each), so F1 and F2 take about 1.7-2 h on six VMs:
done by about 18:00, with 2.5 h of slack to 20:28 for reruns, the report and committing every folder.

Pre-committed decision rule: the deliverable becomes F1 (or F2) only if its paired primary score (mean of champion
and champion:sample) beats f2 on the same held-out games by at least +2, with rush at least 95% and snapshot:B0
at least B0's own rate on the same games. Otherwise f2 stays. Report W/L/T, seat split, paired differences vs f2
and B0 with SEs, timeouts, and the leakage caveat; label everything "polybots diagnostic (not canonical)".

Open question for the coordinator before scaling K or W: does the deliverable have a time limit per move? f2 takes
about 57 s per game alone; the rank-2 schedule keeps the total within 1.3x.

## 4. Safe deliverable

- **Now: f2** = `tools/search_champion_candidates.py --worlds 4 --k 32 --reply --reply-model champion --terminal
  critic --replay-missing stop --replan-on decisions --fog-critic fog_critic_oumaji_s1.pt --champion-value mix`,
  branch `claude/world-search-467a10` at **35b4bc9**, patched engine, base checkpoint B0 (worktree
  `f2-eval-35b4bc9` exists). Fair: plays from our own view. Tag it now and do not change it.
- Fallbacks: if f2's rush or snapshot:B0 guard fails (grading on polyai-eval, about 01:30), the deliverable is B1;
  B0 plain is the last resort.
- **Replacement**: at most once, at about 18:00-18:30, after the held-out final, under the rule in section 3.
  Dev results during the day change the stack, not the deliverable.
