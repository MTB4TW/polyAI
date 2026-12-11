# A general turn search that does not need someone else's bot

Status (2026-12-11): design only. Nothing here is built or measured yet. Numbers quoted from earlier work are
polybots diagnostics, not canonical results. Numbers marked "estimate" are guesses.

## The idea in one page

A Polytopia turn is many moves (move, attack, train, research, ... then EndTurn). The policy picks them one at a
time and never looks ahead. A search plays several whole candidate turns in imagined copies of the game, lets an
imagined opponent answer, scores what is left, and plays the best turn for real.

f3 (Devin's search, `tools/search_champion_candidates.py` over `tools/search_polybots.py --worlds`, run in real
games by `tools/real_game_bot.py --f3`) already does this, and it works: our 1M checkpoint went from 16.6% to 42.5%
against the argmax champion (DEV-2, 200 games; `docs/experiments.md`, 2026-12-04). But f3 leans on kevinz917's
champion in two places:

1. **The opponent model.** Every imagined reply is played by the argmax champion (`reply_model="champion"`).
2. **Half of the value.** f3 scores with `"mix"`: the mean of our fog critic and the champion's value head.

That is a problem for real games:

- Against the argmax champion, f3 is planning against the exact opponent it plays. That is the best case for a
  search and explains part of the gain. Against the sampling champion the gain was not significant (41.1% vs 28.9%
  raw, 90 games, +3.3 over B0+f3, within noise), which is what we expect when the reply model is wrong.
- A human is neither the argmax champion nor the sampling one. Humans exploit habits (exposed riders, open
  cities) that the champion does not punish the same way.
- It ties our bot to someone else's network, its rules version and its fast path.

The new search keeps what f3 got right and replaces the two champion parts with things we own:

- **Hidden information:** keep f3's determinization. Each imagined copy is a *world* built only from our own view
  (`tools/world_sampler.py`, `OwnView`): what we have seen is copied, what is under the fog is sampled from priors.
  This is the fairness guarantee and it must not change.
- **Opponent model:** our own policy playing the other seat, or a *mix* of opponents (league snapshots, a model
  cloned from human games). We do not need a perfect model of the human, only replies that are good enough to
  catch the turns that lose units or cities. Averaging over several opponent models makes the plan robust to any
  one of them being wrong.
- **Value:** a critic that is fair to use (see "Which value head is fair").
- **Budget:** a fixed wall-clock budget per turn, spent with successive halving: score many candidate turns
  cheaply, spend more compute only on the few that look best.

Expected effect, from kevinz917's own ablations (`docs/kevinz-bot.md`): a one-turn search with determinized hidden
state gave about +50 Elo on their champion; deeper search gave little (depth 2 +12, depth 3 −19); more replies
helped weak policies more than strong ones (64 replies vs 1: +72 weak, +16 strong); "critic-only best of K"
(no reply) gave about 0. So the opponent's reply is where most of the value is, and depth is not.

## What f3 does today (for reference)

Per decision in a real game (flags in `RealGameBot.f3_seat`):

- K = 32 candidate turns: the argmax turn plus 31 sampled from our policy.
- 4 worlds sampled from our own view. Each candidate is played in its home world, then replayed move by move in
  the other worlds (by move descriptor; `replay_missing="stop"` stops when a move does not exist there).
- EndTurn, then the champion's whole reply turn in each world, then our next turn by the argmax policy
  (`two_ply=True`), then the score: fog critic mixed with the champion's value (`"mix"`), +100 / −30 for a won /
  lost game (`terminal="critic"`).
- Mean over worlds; play the best candidate's next move; replan when the real game departs from the plan
  (`replan_on="decisions"`, at most 8 replans).
- Cost: median 8.6 s, mean 10.8 s, p99 47 s of search per learner turn on an AWS m7i-flex.large with the fast
  paths (`outputs/evaluations/aws_bench_f3trim_seeds30021-30065`, B0). The all-features 1M took about 27 s per
  turn because the extra inputs have no fast encoder path.

## Which value head is fair

| Value | Fair in a real game? | Notes |
|---|---|---|
| Privileged critic on the **real** state | **No** | It reads the merged views: the opponent's units, cities and stars under the fog. Oracle only. |
| Privileged critic on a **sampled world** | Yes | The world holds only our view plus samples, so the critic sees no real hidden information. But it takes the sample as truth, so its value inherits the sampler's errors. Averaging over worlds helps. |
| The policy's own value head | Yes, but useless | With `--privileged-critic`, `ppo.py` gives the policy's own head no loss (line ~2003). Its output is stale. |
| Fog critic (`tools/fog_critic.py`) | **Yes** | Input: the policy's observation (our view). Target: phi + privileged V on the true state, so it learns E[value given our view]. The one we have (`runs/init/b0/fog_critic_artifact/fog_critic_oumaji_s1.pt`) was fitted to **B0** and reads B0's layout; `search_extras.py` feeds it the run's observation with the extra blocks dropped. A coach_s11 / run B checkpoint needs its own fog critic. |
| Champion value head | Fair (it reads only our view) | It is someone else's network. Drop it. |

Plan: fit a fog critic for each checkpoint we search with (`tools/fog_critic.py collect` + `fit`, warm-started from
its privileged critic; a few hours on the Mac, estimate). The collect step may use any opponents, the champion
included, since it only shapes which positions get recorded, not what the search plays against; a champion-free
mix (rush, league snapshots, human-cloned model) is the clean choice. As a cross-check, compare it with "privileged
critic on the sampled world, mean over worlds" on the same candidates: if they agree, the cheaper one wins.

A later option for run B: train the fog value as an auxiliary head during PPO (regress the policy's own value head
onto the privileged critic's value, opt-in, weight 0 by default). Then every checkpoint ships with a fair value and
no separate fit is needed.

## The opponent model

All options play the other seat inside a sampled world, from that seat's view of the world (the engine's
`other_view` of the sampled world). This is fair: the world was built from our view, so the opponent model sees
only samples, never the real hidden state.

| Option | Cost | Strength | Risk |
|---|---|---|---|
| **A. Our own policy** (the searched checkpoint, argmax) | One forward per opponent decision, batched across worlds | Good: our policy beats the scripted bots and is in the champion's range | It trained as Oumaji (tribe 10) only; as the opponent it plays another tribe (out of distribution). It shares our blind spots: it will not punish what it would not do itself. |
| **A'. Our own policy, sampled** (temperature 1) | Same | Covers more replies | Noisier: needs more replies per world. |
| **B. League of our snapshots** (one snapshot per world or per reply) | Same, plus memory for loaded nets | Diversity: different blind spots | Weak old snapshots make the plan too optimistic; keep only recent, strong ones. |
| **C. Human-cloned model** (behaviour cloning on human moves) | Same | The only model of how humans actually play | Small data: play-page records and Kevin's real games (`tools/human_replay.py`, Elo-weighted). The Kenzim dataset has an open licence question (`docs/human-games-dataset.md`); do not ship a model trained on it until that is settled. |
| **D. Tactical worst case** (`tools/unit_safety.py` threat map) | Very cheap (no network) | Exact for "can this unit be killed next turn by what we see" | Only sees visible enemies and one turn; not a full reply. |

Recommended default: **A + D**, then add **C** when a cloned model exists.

- Score each candidate by the mean over worlds and over opponent models, then subtract a small pessimism term:
  `score = mean - lambda * spread` (spread = standard deviation over worlds × models). This prefers turns that are
  good against every reply model, which is what we want when no model is the human. `lambda` starts at 0 and is
  tuned on dev seeds.
- D is a cheap filter, not a reply: a candidate that leaves a unit or city that the visible enemy can kill next
  turn gets a penalty before any reply is played (the same view-only check the coach v1 play-time filter uses).
  This also lets us drop obviously bad candidates before the expensive part.
- Opponent memory: like f3's champion, each opponent seat starts with a fresh memory in the world
  (`polybots_extra` memory for our own policy as the opponent). That is an approximation; note it in results.

## The search over our own turn

Keep f3's skeleton, since it is tested and fair; change what is plugged into it.

1. **Candidates (root).** K whole turns from our policy: the argmax turn, sampled turns (temperature 1), and a few
   structured ones (`StructuredSeat`: open with a given move kind, then the policy). K = 16 to 32.
2. **Worlds.** W = 4 sampled worlds (as f3). Each candidate plays in its home world and is replayed in the others.
3. **Cheap first score.** At EndTurn, before any reply: fog critic + D's penalty. Keep the best K/2 (successive
   halving; f3 has `--halving`).
4. **Reply.** Each survivor gets the opponent's whole turn in every world, by each opponent model in the mix
   (lockstep batched forwards, as `_replies_lockstep` does for the champion). Score again; keep the best K/8.
5. **Two-ply.** Our next turn by the argmax policy, then the final score (as f3's `two_ply`). Only for the last
   few survivors.
6. **Play.** Play the best candidate's next move. Replan when the real game departs from the plan (a reveal, a
   failed move), as f3 does.

**Macro-actions (later milestone).** A turn is 10 to 30 decisions (estimate). Sampling whole turns wastes compute on
candidates that differ only in the order of independent moves. A macro-action is one unit's whole activity this
turn (move, then attack or ability) or one city's (train, upgrade), plus research and EndTurn. A beam search over
macros (beam width B, the policy proposes the top few macros for the next unit, partial turns scored by the fog
critic after each macro) gives K distinct turns with less duplication. Only try this after the plain version is
measured: kevinz917's distinct-first-action (Gumbel) root lost badly (−413), so diversity alone is not free.

**MCTS** over macros is possible but not recommended first: deeper search gained nothing for kevinz917, and the
critic is noisy mid-turn. One turn plus a reply plus the argmax next turn is the target.

## Compute budget in real games

Real games here are persistent with a 24-hour turn timer, so the clock is not the limit; the bot's worker is (one
worker plays every game in turn, and a human waits for the reply). Proposal:

- A soft budget of 30 s per turn and a hard cap of 90 s (f3 has `turn_deadline`; past it, the best so far stands).
- The budget sets K and the halving widths, not W: W = 4 worlds always, so fairness and variance stay the same.
- Our policy as the opponent costs more per decision than the champion's fast path (0.6 ms per champion decision on
  a Mac core, `docs/kevinz-bot.md`; our composed ResNet is 0.77 ms at batch 1 on the Air, more with the extras).
  Estimate: the reply step costs 1.5 to 3× f3's. Halving and D's filter should pay for it.
- Log per turn: candidates, worlds, replies played, seconds per phase, which candidate won, whether it was the
  argmax. Without these, "search helped" cannot be checked.

## Fairness rules (must hold in every mode)

- The search reads the real game only through `world_sampler.OwnView` (our view, our legal moves, public setup,
  turn counts, our memory). `tools/tests/test_world_search.py` already checks this for f3; extend it to the new
  opponent models and values.
- Never call the privileged critic, `other_view` or `merge_views` on the real game. Only on sampled worlds.
- The opponent model in a world reads that world's other view, never the real one.
- Oracle variants (forks of the true state) stay diagnostic-only and are never used in real games or reported as
  arena results.

## How to evaluate it

All of these are polybots diagnostics (not canonical) and must be labelled so.

- **Seeds:** DEV-2 5001-5100, both seats (200 games per opponent), the same games as f3's runs so the results pair
  game by game. Never the test pool.
- **Arms**, all on the same checkpoint (coach_s11 1.5M, later run B's): plain argmax; f3 (as is, champion reply and
  mix value); the new search with each opponent mix (A, A+D, A+B+D, A+C+D).
- **Opponents:** champion argmax, champion:sample, rush, and at least one opponent that none of the arms uses as
  a reply model (a league snapshot not in mix B, or the human-cloned model when it is not in the mix). The
  held-out opponent is the main test: it is the closest thing we have to a human. f3's advantage against the argmax
  champion is partly that it plans against the real opponent; the new search has no such advantage, so judge it on
  champion:sample and the held-out opponent first.
- **Pairing:** report paired differences with their standard error (as `tools/compare_evals.py` and the f3 rows in
  `docs/experiments.md` do). With 200 games, expect about ±4.5 points SE on a difference (f3's coach run:
  +3.5 ± 4.7).
- **Cost:** seconds per turn (median, p90, p99) from `tools/bench_search.py`-style timers, on the same machine for
  every arm.
- **Real games:** small numbers, so only a sanity check: win rate and Elo change over the bot's games, and the logs
  above. Never read or publish saved real-game states.
- **Ship rule (proposal):** the new search ships to the real-game bot if it is within noise of f3 against the
  argmax champion, better than f3 against champion:sample and the held-out opponent, and inside the time budget.

## Implementation plan

Each step is opt-in (a flag or a new file); f3 and plain argmax stay as they are. Effort is for one person with an
agent, and is an estimate.

| # | Milestone | What | Effort | Prototype? |
|---|---|---|---|---|
| 0 | Baselines | Plain argmax and f3 for coach_s11 on DEV-2 (f3: 46.0% vs champion exists; add champion:sample and a held-out snapshot). | 1 day (mostly compute) | yes |
| 1 | Own-policy reply | `reply_model="self"` in `search_polybots.py`: the checkpoint (argmax) plays the reply in each world, from that world's other view, batched like `_replies_lockstep`. Value stays f3's for now, to isolate the reply change. | 2-3 days | **first prototype** |
| 2 | Fair value without the champion | Fit a fog critic for coach_s11 (`tools/fog_critic.py`, champion-free collect); value mode `"fog"` (no champion). Cross-check with the privileged critic on sampled worlds. | 2-3 days (+ hours of compute) | yes |
| 3 | First full evaluation | Milestones 1+2 together vs f3 and argmax on DEV-2, all opponents above. Decide whether to continue. | 2 days (compute) | |
| 4 | Tactical filter | D's penalty from `tools/unit_safety.py` before replies; halving on by default. Measure seconds saved and win rate. | 2 days | |
| 5 | Opponent mixes | League snapshots (B) and the pessimism term; per-world model assignment; memory for several nets. | 3-4 days | |
| 6 | Human-cloned opponent | Train a BC policy on `tools/human_replay.py` shards (our network, Elo-weighted; `tools/human_bc.py`, being written on this branch, has the dataset, split and loss). A run B checkpoint trained with the human BC term may already serve. Use it as model C. Licence check first for any outside data. | 1 week | |
| 7 | Real-game integration | `real_game_bot.py --search NAME` beside `--f3`; time budget and logs; dry-run checks. | 2-3 days | |
| 8 | Macro-action beam | Only if 3-7 show the reply is not the limit: beam over unit macros, compared with plain sampled candidates at equal compute. | 1-2 weeks | |
| 9 | Fog value head in training | Auxiliary fair value head in `ppo.py` (opt-in, weight 0 by default, CHANGELOG entry), so run B checkpoints carry it. | 3-5 days | |

What to prototype first: milestone 1 with f3's other flags unchanged. It is the smallest change that answers the
main question ("does a reply model we own work as well as the champion?"), and it reuses all of f3's tested code
(worlds, replay, replanning, lockstep forwards). If our own policy as the reply model loses most of f3's gain even
against the sampling champion, the opponent model is the thing to work on (mixes, human cloning) before anything
else.

## Risks

- **Weaker reply model, smaller gain.** Our policy may not punish mistakes the champion does. Mitigation: mixes and
  the tactical worst case.
- **Wrong tribe.** Our policy trained as Oumaji; as the opponent it plays Imperius, Xin-xi, Bardur or whatever the
  human picked. Check its strength in those seats (league games already have snapshots in the other seat).
- **Fog critic quality.** A poor fog critic makes every comparison noisy. Check its held-out error and its
  correlation with game outcomes before trusting search results.
- **Sampler errors.** All worlds share the same priors (symmetric unit and city counts, capital quadrants). A human
  who plays very differently (many hidden units) breaks them. Logging how often the plan is dropped on a reveal
  shows this.
- **Speed.** Our network as the reply model and the extras' slow encoder can push turns past the budget. See
  `docs/winter/rust-plan.md` for what a faster encoder would give the search.
