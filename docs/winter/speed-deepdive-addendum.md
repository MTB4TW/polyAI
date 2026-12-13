# Addendum: search, human games, heuristics, live reward changes, and the 150k steps/s question (Dec 12, 2026)

This adds to `docs/winter/speed-and-scaling-deepdive.md`. It does not repeat that document's plan. It answers five
questions: how search, human games and heuristics fit with fast training; whether rewards can be changed while a
run is training; and what the "150,000 steps/s" claims by other Polytopia bot makers actually measure.

**Labels.** **Measured**: a number from our repo's records, or from today's microbenchmark. Today's numbers were
**measured under load on a throttling Intel Mac** (i9-9880H, `nice -n 19`, one process, load average 9 to 17
because run D and the live bot were running, `pmset` CPU speed limit 20-22%). Read today's absolute numbers as
pessimistic and the ratios as the useful part. **Sourced**: a paper, README or PR, cited by exact title or URL.
**Estimate**: my own arithmetic or judgement. Nothing here is a canonical evaluation; every win rate quoted is a
polybots diagnostic.

---

## Answer first

1. **The "150k steps/s" number measures something different from our "100 steps/s".** The source that fits it
   best is jakobnunnendorf/polytopia-ai-research PR #19 (sourced). It reports a Rust rules engine at 146k to 197k
   *actions* per second on **one core** (2-player games; 222k for 4-player 11x11), which is 5 to 7 µs per action.
   That figure covers bot-vs-bot games (greedy or scripted-bot seats) played inside Rust: no neural network, no
   observation encoding, no Python call per step, no learning. Our 100 steps/s is
   **end-to-end training**: engine, Python translate and encode, critic input, reward, pipes, network forward,
   opponent forward, and an 8-epoch PPO update on every sample. The engine is about **0.3%** of our end-to-end time
   (estimate: 0.033 ms measured engine time per step on the Air against ~10 ms per step end to end, section 5). A perfect engine alone would not speed our training up.
2. **Our engine is already in the right class.** polybots-engine, the engine we use, reports 55k decisions/s on one
   server core, 517k on 18 cores (36 threads) and 664k on its GPU backend with 65,536 games, all with random moves on
   11x11 (sourced, polybots-engine README; one 18-core server with an RTX 3090). Today, under load,
   the raw engine ran at **6,800 to 8,600 decisions/s** on one throttled core with 256 games per batch (measured).
   In the same hour our Python env ran at about **96 steps/s** (measured). That roughly **70× gap is all our Python
   layer**.
3. **Beating 6 µs per sample end to end is possible, but it means renting hardware, not tuning a laptop.** The one
   real end-to-end figure at that scale is kevinz917's champion: "120k+ training samples per second" with one H100
   learner fed by CPU actor containers (the README says 8 × 32 processes; it gives no total core count) (sourced).
   On a Mac the PPO update is the ceiling, at roughly 3 to 3.5 ms per sample on Devin's Air CPU (estimate from the
   measured ~196 SPS with the update taking 60-70% of the time, CHANGELOG 099).
4. **"Exponential" speed is not on offer. A one-time ~1,000× is (estimate).** Native encoder (10 to 20× on the env
   side per `docs/winter/rust-plan.md`; up to ~70× is the measured gap to the raw engine, an upper bound), no pipes
   (~10×), GPU learner (3 to 30×) and datacenter hardware (10 to 100×) each multiply once. Chained, they take ~100
   SPS to ~100k SPS. After that, more speed means more hardware, which is what scaling laws describe.
5. **Speed matters most because it unlocks search during training.** Search in the training loop (AlphaZero /
   Expert Iteration) costs 100 to 10,000 simulated decisions per real decision. At today's ~1.7 ms per simulated
   decision that is hopeless: about 58 core-days for a 1M-step run at f3's size. With a ~15 µs batched simulated
   decision it would be about 12 minutes (estimate, section 1).
6. **Make each step worth more, as well as cheaper.** Search distillation (now), human-game behaviour cloning (as
   soon as data exists), heuristic soft priors and scripted opponents (cheap), and a **reward schedule / hot reload**
   (about 1 to 1.5 days to build) each raise learning signal per second with no engine work.
7. **Changing rewards mid-training: yes, and we should.** OpenAI Five annealed a reward weight ("team spirit") over
   training and changed the game and network mid-run (sourced). Do it safely: switch only at
   episode boundaries, use potential-based terms, ramp changes slowly, and log the active weights. One finding
   (checked in code): our combat "potential" terms are **not** policy-invariant (no γ factor, and a terminal
   potential of 1.0 is kept). Our winter coaching terms are plain event bonuses. Both can teach a proxy goal instead
   of winning, which fits the pattern seen this week: shaped runs learned the shaped behaviour and lost win rate.
   One caution: kevinz917 tried potential-based shaping too and it cost them 22 Elo (it overbuilt units;
   `docs/kevinz-bot.md`), so the safest form is shaping that decays to zero.
8. **Human moves can be recovered from replays.** This has been done for Polytopia: bengreff/polytopia replays human
   tournament games through the game's own compiled rules code, keeps a game only if the replay reaches the server's
   recorded final state, and behaviour-clones 7,732 games. That model won 94% (188/200) against the built-in "Crazy"
   AI (sourced; the README's earlier 9% figure was measured before a seat-assignment bug fix, so it is not a valid
   "before"). Storage is small: the Kenzim set is about 27 KB per game of raw command data (340 MB for 12,567 games);
   the cost is re-encoding observations (section 2.4).

**Recommended order (estimate):** (a) reward fix + shaping anneal experiment on run D's recipe; (b) overnight search
distillation rounds with `tools/kevinz_distill/`; (c) human-BC auxiliary loss once a human shard exists; (d) the
staged speed plan from the main deep-dive (batch games in-process, native encoder, rented GPU box); (e) search in the
training loop only after a batched, state-cloning engine path exists.

---

## 1. Search

### 1.1 Intuition: search improves a policy

The policy network is a fast gut feeling. Search is slow deliberation: try several candidate turns in an imagined
copy of the game, see how the opponent answers, and keep the best.

The key idea behind AlphaZero and Expert Iteration is that **the result of a search is a better policy than the
network that guided it**. So the network can be trained to imitate its own search. The network gets better, so the
next search gets better, and so on. This is policy iteration with search as the improvement step.

### 1.2 Literature (sourced)

- **AlphaGo Zero / AlphaZero:** "Mastering the game of Go without human knowledge" (Silver et al., Nature 2017) and
  "A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play" (Silver et al.,
  Science 2018). The policy head is trained toward MCTS visit counts and the value head toward game outcomes, with
  about 800 simulations per move.
- **Expert Iteration:** "Thinking Fast and Slow with Deep Learning and Tree Search" (Anthony, Tian, Barber,
  NeurIPS 2017, arXiv:1705.08439). The same loop, framed as "apprentice imitates expert, expert uses apprentice".
- **MuZero:** "Mastering Atari, Go, chess and shogi by planning with a learned model" (Schrittwieser et al., Nature
  2020, arXiv:1911.08265). Search runs inside a learned model. This helps when the simulator cannot copy a state;
  engine_fast cannot, so f3 forks by reset plus replay (`tools/search_polybots.py` docstring). It helps less once an
  engine can clone a state in microseconds, because searching the real simulator is simpler and exact.
- **Gumbel AlphaZero / MuZero:** "Policy improvement by planning with Gumbel" (Danihelka, Guez, Schrittwieser,
  Silver, ICLR 2022). With few simulations, plain AlphaZero's target can be *worse* than its prior. Gumbel-top-k
  sampling plus sequential halving comes with a policy-improvement guarantee even with very few root simulations.
  It is the natural candidate if search ever goes into our training loop, with one warning: kevinz917 reports a
  "distinct-first-action (Gumbel) root" variant of their play-time search at −413 Elo (`docs/kevinz-bot.md`), so it
  must be tested, not assumed.
- **Sampled MuZero:** "Learning and Planning in Complex Action Spaces" (Hubert et al., ICML 2021, arXiv:2104.06303).
  Sample K actions from the policy, search those, and correct for the sampling. f3 already does a turn-level version
  (K = 32 sampled whole turns).
- **KataGo:** "Accelerating Self-Play Learning in Go" (Wu, 2019, arXiv:1902.10565). *Playout cap randomization*:
  run a full search on only about 25% of moves and record training targets only from those; use a cheap search on
  the rest. This is the practical answer to "search makes every step 100× more expensive".
- **Batched search tooling:** `google-deepmind/mctx` (GitHub) and "Pgx: Hardware-Accelerated Parallel Game
  Simulators for Reinforcement Learning" (Koyamada et al., NeurIPS 2023, arXiv:2303.17503). Both run thousands of
  searches in lockstep so each network evaluation is one large batch. **This is how a microsecond engine becomes a
  microsecond search.**

### 1.3 Three ways to use search

| Mode | What happens | Training cost | Our status |
|---|---|---|---|
| **A. At play time only** | PPO trains as now; search wraps the checkpoint in real games | none | **f3 does this.** Measured: 1M checkpoint 16.6% → 42.5% vs argmax champion (200 games, polybots diagnostic, not canonical; `docs/winter/search.md`) |
| **B. Distil search into the policy** | run search offline over many positions, train policy and value toward its choices, repeat now and then | one batch job per round; PPO itself is not slowed | partly built: `tools/kevinz_distill/`; Phase 1 `--teacher` kickstart (`teacher_kickstart.py`, `--teacher-coef`, `--teacher-decay-frac`) |
| **C. Search in the loop (ExIt / AlphaZero)** | some or all training decisions run a search; policy target = search result | × simulations per decision | not built; unaffordable at today's speed |

One caution from kevinz917's README (sourced): their one-turn lookahead (16 candidate turns per
`docs/kevinz-bot.md`) adds about 50 Elo at play time, but distilling it back into the policy did not pay off for
them (23.4M labels, 7 students, all within ±3 Elo of the parent, per `docs/kevinz-bot.md`). So mode B is a bet, not a sure win. It is a
cheap bet because the code exists.

### 1.4 Cost arithmetic (estimate from measured inputs)

- f3 takes a median of **8.6 s per learner turn** on an AWS m7i-flex.large (measured, `docs/winter/search.md`).
- Structure: 32 candidate turns × 4 worlds × (our turn + champion reply + our next turn). At 10 to 20 decisions per
  turn, that is about 32 × 4 × 40 ≈ **5,000 simulated decisions per real turn**.
- 8.6 s / 5,000 ≈ **1.7 ms per simulated decision**, the same order as our ~1 ms env step on an idle MacBook Air.
  The search pays for the same Python translate/encode path as training, not for the engine.
- **Mode C today**, at f3's size: a 1M-step run needs about 5 × 10⁹ simulated decisions ≈ **58 core-days**.
- **Mode C after the speed work**: a 6 µs engine step plus batched network evaluation (batch ≥ 1,024, about 2 to
  10 µs per position on a GPU) gives about 10 to 20 µs per simulated decision. With a Gumbel-style budget (~200
  simulated decisions per real decision) on 25% of decisions (KataGo-style): 1M × 0.25 × 200 × 15 µs ≈
  **12.5 minutes of simulation**.

**This is the concrete payoff of the speed work: it moves us from mode A to mode C.**

### 1.5 Fog of war

Polytopia hides the opponent's units and cities, so searching on the true state is cheating. f3's `--worlds` mode
samples worlds from our own view (`tools/world_sampler.py`).

- **Determinization / Perfect-Information Monte Carlo (PIMC)**, what f3 does: sample worlds consistent with what we
  see, search each as if fully visible, average. Sourced: "Understanding the Success of Perfect Information Monte
  Carlo Sampling in Game Tree Search" (Long, Sturtevant, Buro, Furtak, AAAI 2010). It works well when hidden
  information is revealed gradually and bluffing does not matter much, a fair description of Polytopia.
- Its known failure, **strategy fusion**: "Search in Games with Incomplete Information: A Case Study Using Bridge
  Card Play" (Frank & Basin, Artificial Intelligence 1998). Each world's search assumes it will later know which
  world it is in. f3 largely avoids this by replaying the *same* candidate turn in every world and averaging, which
  is the right design.
- **ISMCTS:** "Information Set Monte Carlo Tree Search" (Cowling, Powley, Whitehouse, IEEE TCIAIG 2012). The natural
  upgrade if we search deeper than one ply. But kevinz917's ablations say depth adds little (`docs/winter/search.md`:
  depth 2 +12 Elo, depth 3 −19).
- **ReBeL** ("Combining Deep Reinforcement Learning and Search for Imperfect-Information Games", Brown et al.,
  NeurIPS 2020) and **Student of Games** (Schmid et al., Science Advances 2023) reason about beliefs, as poker needs.
  For Polytopia this is research-grade overkill (estimate).

**Recommendation (estimate):** keep A (f3) for real games. Invest in B now: run search over a few hundred thousand
positions overnight, distil into the policy and the fog critic, fine-tune PPO from that. Move to C only once a
batched, state-cloning engine path exists, using Gumbel root selection with sequential halving (close to f3's
successive-halving idea in `docs/winter/search.md`).

---

## 2. Human games

### 2.1 Intuition

PPO only learns plans its own rollouts stumble into. A human game is a free demonstration: "in this position, a good
player chose this move". Each human sample needs **no simulation**, only a forward and backward pass, so it is the
cheapest learning signal we have per sample. The limits:

- the amount (thousands to tens of thousands of games, not billions of steps);
- the human is only as good as their rating;
- our observation and actions do not cover everything a human sees and does. About 10% of Kenzim commands (roads,
  farms, mines and so on) cannot be expressed (`docs/winter/human-games.md`).

### 2.2 Literature (sourced) and what fits us

1. **Behaviour cloning (BC), then RL.** AlphaGo ("Mastering the game of Go with deep neural networks and tree
   search", Silver et al., Nature 2016) trained on about 30M human positions first. AlphaStar ("Grandmaster level in
   StarCraft II using multi-agent reinforcement learning", Vinyals et al., Nature 2019) found BC from replays
   essential. Risk: RL fine-tuning quickly forgets the human prior, which is why items 2 and 3 exist.
2. **BC as an auxiliary loss during PPO.** "Kickstarting Deep Reinforcement Learning" (Schmitt et al., 2018,
   arXiv:1803.03835) and DAPG, "Learning Complex Dexterous Manipulation with Deep Reinforcement Learning and
   Demonstrations" (Rajeswaran et al., RSS 2018): an imitation term with a decaying weight. **Our Phase 1 kickstart
   code already has this shape** (`--teacher-coef`, `--teacher-decay-frac`, `kickstart_cross_entropy`). The human
   version is designed in `docs/winter/human-games.md` but not built.
3. **KL anchor to a human policy.** piKL, "Modeling Strong and Human-Like Gameplay with KL-Regularized Search"
   (Jacob et al., ICML 2022, arXiv:2112.07544), and Cicero's DiL-piKL, "Mastering the Game of No-Press Diplomacy via
   Human-Regularized Reinforcement Learning and Planning" (Bakhtin et al., ICLR 2023, arXiv:2210.05492). Intuition:
   pure self-play can drift into habits that only work against itself; a KL term toward a frozen human-BC network
   keeps play "human-like enough" to beat *humans*, which is our Steam-bot setting. Cost: one extra network forward
   per step.
4. **DAgger:** "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning" (Ross,
   Gordon, Bagnell, AISTATS 2011). It needs an expert we can query on the learner's own states. Humans cannot be
   queried; f3 and kevinz917's champion can. So DAgger belongs with search distillation, not with human data.
5. **Rating weighting.** `tools/human_bc.py` already weights by rating. Only the live bot's games carry a rating
   (`opponent_rating_before`); Kenzim has no rating field.

### 2.3 Prior Polytopia work (sourced)

- **bengreff/polytopia** (https://github.com/bengreff/polytopia): runs the game's own compiled rules code (no
  reimplementation), replays human World Championship games through it, accepts a replay only if it reaches the
  server's recorded final state, and behaviour-clones 7,732 games. The cloned model won 94% (188/200) against the
  built-in "Crazy" AI; self-play then took it to 98%. The README marks its 9% figure for an earlier clone as measured
  before a seat-assignment fix, so there is no valid "before" number. Its engine is slow (about 760 random
  decisions/s through Python, including observations) but exact. It is the closest prior work to Kevin's question 3.
- **kevinz917/superhuman-polytopia-bot**: no human games at all. Pure self-play at very large scale (7.7 billion
  samples for the champion). Their one imitation start (cloning a *scripted* teacher, not humans) kept the teacher's
  habits (99% of recruits were warriors) and was passed by from-scratch runs within hours (`docs/kevinz-bot.md`):
  another reason to keep imitation a decaying auxiliary term rather than the starting point.

These two show both routes work. Human data is the cheap route; scale is the expensive one.

### 2.4 Can we recover human moves, and what does it cost?

**Yes, by replay.** A human move is the difference between two consecutive game states. Re-simulate from the start
state, apply each recorded command, and check that the engine reaches the recorded next state. A match means the
command is the human's move in that position. `tools/human_replay.py` already does this for the live bot's games,
with one blocker (`docs/winter/human-games.md`): it can only replay forward from the first saved snapshot, and on 4
Dec the bot saved one snapshot per game. The bot must save **every state it receives**, including human-to-move and
final states. Expect about 1,000 labelled positions a day at about 8 games a day (estimate in that doc).

**Storage (sourced counts, estimated per-position sizes):**

- Raw: the Kenzim format is `init.bin` + `cur.bin` per game; the 12,567 games take 340 MB of `.bin` files (about
  27 KB per game), 87 MB as a packed git repo (`docs/human-games-dataset.md`). Our bot's saved states are of the same
  kind: whole-game snapshots, so tens of KB per state.
- Encoded: about 7 KB per position as int8 planes (6,695 values), up to tens of KB as float32 with legal features.
  10⁵ positions ≈ 0.7 GB (int8) to a few GB (float32 with features) uncompressed, much less compressed. 186k Kenzim positions fit on any laptop.
- Cheapest design: store commands, re-encode on the fly or once into a compressed cache.

**Compute (estimate):** a few epochs of cross-entropy over 10⁵ positions take minutes on CPU. Human data is the one
signal not limited by env speed.

**Limits on data.** The Kenzim set (about 186k labelled positions at 11x11) sits on Devin's machine only, has no
licence or clear terms, and needs polytopia-sim bindings to replay (`docs/winter/human-games.md`). It should not be
used until its terms are clear. The live bot's own games are usable now, once every state is saved.

**How much helps.** AlphaGo used ~30M positions for a strong BC policy. A few thousand can only nudge a pretrained
policy. So for us the right use is a **small, decaying auxiliary loss on top of PPO** or a **KL anchor**, not
pretraining from scratch. Set its schedule in env steps, not wall time, because a faster env shrinks the human term
per second.

---

## 3. Heuristics

### 3.1 Action masks

- Intuition: removing moves that are never good (a unit walking into a pointless death, sideways shuffling) shrinks
  what the policy must explore. That is free speed.
- Sourced: "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms" (Huang & Ontañón, FLAIRS 2022,
  arXiv:2006.14171). Masking is a valid policy-gradient operation and speeds learning a lot.
- **Risk:** a hard mask is a hard prior. If it is wrong in a rare case, the policy can never learn the exception.
- Safer: mask early and unmask later; or add the heuristic as an annealed **logit bias** (soft prior); or mask only
  inside search. Any mask must keep the empty-mask guarantee (CHANGELOG 127) and bump the action contract
  (CLAUDE.md rule 5).

### 3.2 Priors and rollouts for search

`tools/arena_bot.py`'s `heuristic_move` and `tools/tune_search_heuristic.py` can choose which candidate turns f3
samples, or serve as cheap rollout policies. Low risk, because the critic and the opponent reply still score each
candidate. AlphaGo's original fast rollout policy was this kind of hand-feature model (sourced, Silver et al. 2016).

### 3.3 Scripted opponents in the league

AlphaStar's league added "exploiter" agents whose only job was to find the main agent's weaknesses (sourced,
Vinyals et al. 2019). Scripted bots (rush, heuristic) are cheap exploiters: they punish specific bad habits (exposed
riders, open cities) more consistently than self-play, and need no network forward. Keep them to a minority of
league games, about 10 to 25% (estimate), to avoid overfitting a predictable script.

### 3.4 Heuristic reward shaping, and why ours hurt

A shaping term that is not potential-based changes **which policy is optimal**, so the agent optimizes the proxy.
Sourced: "Faulty Reward Functions in the Wild" (Amodei & Clark, OpenAI blog 2016, the CoastRunners boat circling for
points) and "Specification gaming examples in AI" (Krakovna et al., DeepMind list). Section 4 gives the safe form.

---

## 4. Changing rewards while training

### 4.1 Is it possible? Yes.

Self-play already means a moving target, since the opponent keeps changing. OpenAI Five annealed its "team spirit"
reward weight (how much each hero cares about the team's reward rather than its own) from 0 to 1 over training, and
changed the game version and the network about every two weeks of a 10-month run without restarting ("surgery")
(sourced: "Dota 2 with Large Scale Deep Reinforcement Learning", Berner et al., 2019, arXiv:1912.06680, and OpenAI's
"OpenAI Five" blog post). Three things must be right:

1. keep the **optimal policy** intact (potential-based terms, or decay shaping to zero);
2. keep the **critic** from being blindsided;
3. **record** which weights were active, so results stay comparable.

### 4.2 Potential-based shaping: the one provably harmless kind

Sourced: "Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping" (Ng, Harada,
Russell, ICML 1999). If shaping has the form F(s, s′) = γ·Φ(s′) − Φ(s), the optimal policies do not change.

Intuition: over an episode the terms **telescope**. The sum collapses to about −Φ(s₀), as long as Φ(terminal) = 0.
Shaping cannot change which episodes are better; it only gives earlier hints. It is a teacher saying "warmer,
colder" without moving the treasure. Wiewiora showed it is the same as initializing the value function with Φ
(sourced: "Potential-Based Shaping and Q-Value Initialization are Equivalent", JAIR 2003): shaping is a better critic
start. Changing Φ mid-training stays safe if each transition uses the same Φ for s and s′ (sourced: "Dynamic
Potential-Based Reward Shaping", Devlin & Kudenko, AAMAS 2012).

**What this means for our reward (checked in code, `register_env.py` around lines 1488-1510):**

- Our combat potential terms pay `tp * phi(s') - phi_prev(s)` with **no γ factor**, while PPO uses `gamma = 0.99`
  (`ppo.py` line 162). This is a small deviation from Ng et al.'s form.
- The larger one: at game end the `terminal_potential` (default **1.0**, `register_env.py` line 5645) of the final
  lead is **kept**, not zeroed. The code comment itself says so: the agent optimizes "outcome + phi(final), not the
  outcome alone". So the agent is paid for the final material or territory lead, not only for winning.
- Evidence it can still go wrong even when done "right": kevinz917's potential-based shaping arm scored −22 Elo
  (it overbuilt units; `docs/kevinz-bot.md`). Decaying shaping to zero (section 4.3) is the safer default.
- The winter coaching terms (monument, star_spend, unit_diversity, giant_use, frontline_road, explorer_waste in
  `winter_rewards.py`) are **event bonuses**, not potentials, so they can change the optimal policy. That fits
  "learned the shaped behaviour, lost win rate".
- Cheap fixes (estimate): set `POLYVISION_COMBAT_REWARD_TERMINAL_POTENTIAL=0`; optionally multiply Φ(s′) by γ (or by
  γ only on END_TURN with `--gamma-per-turn`); rewrite events as potentials where possible ("monuments owned"
  instead of "monument built"; `unit_types` already is one). This changes what checkpoints train toward, not what
  they see, so a CHANGELOG entry is enough.

### 4.3 Anneal shaping to zero

Even non-potential shaping is fairly safe if it **decays to zero** before training ends: it guides exploration early,
and at the end the agent optimizes only win or loss. Today `POLYVISION_COMBAT_REWARD_SHAPING_SCALE` (read in
`_load_combat_reward_weights`, lines 5741-5748) scales every non-outcome term but is **fixed for the whole run**.
Making it a schedule is the single most valuable change here.

### 4.4 Adaptive weights

- **Lagrangian (constrained RL).** State a limit ("expected exposed-unit losses per game ≤ c") and let the penalty
  weight λ rise when the limit is broken and fall to 0 when it holds. A thermostat for the penalty. Sourced: "Reward
  Constrained Policy Optimization" (Tessler, Mankowitz, Mannor, ICLR 2019); "Responsive Safety in Reinforcement
  Learning by PID Lagrangian Methods" (Stooke, Achiam, Abbeel, ICML 2020). It fits the rider-safety terms, where we
  want a behaviour bounded, not maximized.
- **Population-Based Training.** "Population Based Training of Neural Networks" (Jaderberg et al., 2017,
  arXiv:1711.09846). The Capture the Flag agents, "Human-level performance in 3D multiplayer games with
  population-based reinforcement learning" (Jaderberg et al., Science 2019), **evolved each agent's internal reward
  weights, selected by win rate**: exactly our situation. It costs N× compute (N = 8 to 16 is the usual minimum,
  estimate), so it needs a VM fleet or a fast env.

### 4.5 The critic problem

When weights change, every value target shifts, advantages are biased for a while, and PPO takes confident steps in
bad directions. From cheapest:

1. **Small, gradual ramps**, over at least 50 to 100 PPO updates (estimate).
2. **Return normalization:** `--norm-returns` already exists. For larger shifts, PopArt (sourced: "Learning values
   across many orders of magnitude", van Hasselt et al., NeurIPS 2016, arXiv:1602.07714).
3. **Critic warm-up after a change:** `--critic-warmup-steps` (`ppo.py` lines 107, 2082-2086) works at run start
   only. Extending it to "freeze the actor for N steps after any weight change" is a few lines.
4. **One value head per reward term** (sourced: "Hybrid Reward Architecture for Reinforcement Learning", van Seijen
   et al., NeurIPS 2017, arXiv:1706.04208). V = Σ wᵢ·Vᵢ, so changing wᵢ needs no relearning; the heads are just
   recombined. The right long-term design for online tuning or PBT. It changes the critic, so it needs a contract
   bump.

### 4.6 How to build it in our code (estimate: 1 to 1.5 days with tests)

Today the weights are read **once, at env construction**, from `POLYVISION_COMBAT_REWARD_<NAME>` variables
(`register_env.py` line 453 and lines 5721-5751). Workers are separate processes (`AsyncVectorEnv(..., context=
"spawn")`, `ppo.py` lines 1467-1468), so changing `os.environ` in the trainer does nothing to running workers.

1. An env method `set_reward_weights(overrides, at="next_reset")`, reusing the existing validation. Apply at the next
   reset by default so no episode mixes weights. If applied "now", recompute the previous potential under the new
   weights (Devlin & Kudenko) so the switch pays no phantom reward.
2. Broadcast with gymnasium's `AsyncVectorEnv.call("set_reward_weights", ...)`; add a forwarding `call` to
   `OverlappedVectorEnv`.
3. Weight sources: a piecewise schedule (`--shaping-scale-schedule "0:1.0,0.6:1.0,1.0:0.0"`, like `teacher_coef_at`);
   a watched JSON file checked once per update, so a human can edit weights during a live run; or a controller
   (Lagrangian or PBT).
4. Log active weights and a hash every update; store them in the checkpoint sidecar and resume state (both checkpoint
   files kept together, rule 6).
5. CHANGELOG entry; combat-only behind `POLYVISION_COMBAT_MODE=1` (rule 7). No schedule means today's behaviour, so the
   mechanism itself needs no contract bump.

**First experiment (cheap):** run D's recipe with `TERMINAL_POTENTIAL=0` and `SHAPING_SCALE` annealed 1 → 0 over the
last 40% of steps, against the same run with constant shaping, compared by paired evaluation. It tests directly
whether shaping helped early but cost win rate late.

---

## 5. The 150k steps/s question

### 5.1 Who claims what (sourced)

| Source | Claim | Unit | Includes | Excludes |
|---|---|---|---|---|
| jakobnunnendorf/polytopia-ai-research PR #19, "feat(engine)!: the rules engine runs in Rust (61-148x faster, identical games)" | 196,933 (11x11) and 145,986 (16x16) per second on 1 core, 2 players; ~765k (11x11) on 12 cores | actions | bot-vs-bot games (greedy or full-bot seats), games identical to its TypeScript engine | network, encoding, Python per step, learning; CPU model not stated |
| polybots-dev/polybots-engine README (our engine) | 55k (11x11) / 45k (16x16) on 1 core; 517k on 18 cores (36 threads); 664k on GPU (65,536 games) | decisions (one move by one player) | random moves, 2 players, games capped at 1,000 decisions; GPU rows end to end with restarts | network, learning; README does not say whether views were read in the CPU rows |
| kevinz917/superhuman-polytopia-bot README | "120k+ training samples per second to the learner" | training samples | **end to end**: Rust engine, CPU actor inference, PPO on one H100 | n/a; actors on CPU containers (8 × 32 processes), no total core count given |
| bengreff/polytopia | ~760 random decisions/s through Python, including observations | decisions | the game's own compiled rules code (exact) | n/a |

The jakob PR matches Kevin's "150k/s, 6 µs" closely, but I could not confirm it is the one he saw. A blog by
kevinz917 (https://thekevinz.com/blog/polytopia-bot) reportedly describes going "from 488 to 208k samples per
second"; only a search snippet was readable (a fetch on Dec 11 returned the title only), so that is **unverified**.

Why jakob's engine reports about 3.6× more per core than polybots (estimate, not checked): different hardware (jakob's
is not stated), different policies in the benchmark (bot seats vs random moves), and different rule coverage
(polybots aims to match the real game exactly; jakob's Rust engine matches its own TypeScript engine). Steps per
second are not comparable across engines with different rules and benchmarks.

### 5.2 What jakob's engine did to get there (sourced, PR #19)

Buffer reuse, precomputed per-map tables, unit-at-tile and id lookup tables, a cheaper search queue, fewer
allocations, checking conditions once per call instead of once per build, whole games in one Rust call, and a
rayon-parallel Python vector env that releases the GIL. Game creation fell from 2.6 ms to 0.75 ms (11x11, 2
players). kevinz917's lessons (sourced README): batched Python interface to the Rust engine, small network (2
residual blocks × 64 channels, 519,267 parameters), compressed trajectories streamed to the learner, and many CPU
actors feeding one GPU learner. Preallocated buffers and bit-packed masks are not in the README; they come only from
the unverified blog snippet, so treat them as general good practice rather than a quoted lesson.

**Lessons for us:** batch many games per call, never pay Python per decision, preallocate, pack masks, generate new
games in the background, keep the network small, and separate actors from the learner.

### 5.3 Our decomposition (measured)

| Part of one env step | MacBook Air (ms) | This Mac under load (ms) | Share of env |
|---|---|---|---|
| engine (Rust; ~15 calls per learner step on the Air, 18.6 here) | 0.033 | 0.39 | 2-4% |
| translate | 0.19 | 3.03 | 20-29% |
| encode (mask, slots, features, observation) | 0.37 | 2.86 | 27-40% |
| privileged critic input | 0.16 | 1.17 | 11-17% |
| reward | 0.07 | 1.15 | 8-11% |
| opponent (rush) | 0.03 | 0.37 | 3% |
| other | 0.06 | 1.32 | 6-13% |
| **env total** | **0.93** | **10.4** | |
| policy forward, batch of 1 | 0.77 | 10.3 | |

Air numbers are from `docs/polybots-engine.md` "Speed"; "this Mac" numbers are today's profile with B0, 400 steps.
Training side (`docs/winter/rust-plan.md`, quoting CHANGELOG 099): the Air ran at ~196 SPS with the CPU PPO update
at 60-70% of wall time (measured), so the update is roughly 3 to 3.5 ms per sample (estimate); the MPS learner
reached 360 SPS (measured). Run A on this Mac: about 27 s per 1,024 samples, i.e. ~26 ms per sample or 38 SPS,
update-bound (measured).

So Devin's "10 ms per step" is roughly 1 ms env (0.03 ms of it engine), 3 to 7 ms learner per sample, plus
inference, pipes, the champion forward and league overhead (estimate). **The engine is about 0.3% of the total.**

### 5.4 Today's raw-engine microbenchmark (measured under load on a throttling Intel Mac)

Uniform random legal moves (Resign and EndMatch excluded; otherwise a random player resigns in ~5 moves), the env's
own constructor, 11x11, 2 players. The package's bundled rules were used as-is; no rules file was opened.

| Configuration (games capped at 300 decisions) | µs per decision | decisions/s | `step()` µs | Python move picker µs | reset ms |
|---|---|---|---|---|---|
| 1 game per call | 668 | 1,498 | 131 | **388** | 19.1 |
| 256 games, no outputs | 147 | **6,815** | 93 | 4.1 | 19.5 |
| 256 games, env outputs + views read each step | 157 | 6,354 | 78 | 3.8 | 16.0 |

At a 3,000-decision cap, 256 games per call: 8,567 decisions/s (measured). A trivial Python-to-Rust call costs
1.27 µs. Random play averages 23.8 legal moves per decision (median 16).

What it shows:

1. **With one game per call, Python costs more than the engine** (388 µs of numpy vs 131 µs of Rust). Batching 256
   games cuts the picker to 4 µs. Our env has the same trap: ~18.6 engine calls and thousands of Python operations
   per step.
2. Engine compute here is ~80-110 µs per decision. Correcting for the 20-22% speed limit (factor ~4-5) gives roughly
   20-30 µs unthrottled, ~35-50k/s per core (estimate), consistent with polybots' 55k/s.
3. **Reset costs 16-19 ms per game** here (estimate 3-5 ms unthrottled), about a third of the ~59 ms per game in the
   256-game runs (measured). Fast pipelines generate new games on background threads (polybots' GPU `restart_finished` queue does this).
4. Same hour: raw engine ~6,800/s vs our env ~96/s. The ~70× gap is our Python layer.

### 5.5 What beating 6 µs per sample end to end requires (estimate)

At 150k samples/s, each stage needs 6.7 µs of throughput per sample, spread over many cores and GPUs:

| Stage | Today | Needed | Feasible? |
|---|---|---|---|
| Engine | ~20-30 µs/decision/core; GPU backend 664k/s (sourced) | 5-25 cores, or the GPU backend | yes, exists |
| Translate + encode + critic input + reward | 0.8 ms (Air) | native code into preallocated buffers, 10-50 µs per step (rust-plan.md), or GPU encoding from `device_arrays()` | yes; the largest job, 6-12 weeks |
| Data movement | pickled pipes, ~100 KB per env step; main process caps ~2-3k SPS (azure.md) | in-process batches, int8 planes (~7 KB), shared memory | yes, once pipes go |
| Policy inference | 0.77 ms batch-1 (Air) | B0 is ~60-70 MFLOP/sample → ~10 TFLOP/s batched on a GPU | datacenter GPU, not a Mac |
| PPO update | ~3-3.5 ms/sample (Air CPU, estimate) | ~1.5 GFLOP/sample at 8 epochs → ~225 TFLOP/s; 2-4 epochs in bf16 → 40-110 TFLOP/s | ~one H100 at 2-4 epochs; **the true ceiling** |

Sanity check (estimate): 1.5 GFLOP per sample at ~3.4 ms implies ~440 GFLOP/s on the Air CPU, plausible for M-series matrix
units. **The learner's FLOPs alone explain our 100-200 SPS on Macs.**

Realistic throughput (estimate): this Intel Mac 40-150 SPS even with a native env; Devin's MacBook with MPS and a
native env 500-2,000; one cloud box (32 cores + A100/H100) perhaps 20k-60k, CPU-actor-bound; 120k needs more actor
CPUs, as kevinz917 used (one H100 plus 8 × 32 actor processes; the existence proof); beyond
150k needs a GPU-resident loop (engine GPU backend + GPU encoder + learner on one device) and more than one GPU.
General technique (cited by title, not fetched): "EnvPool: A Highly Parallel Reinforcement Learning Environment
Execution Engine" (Weng et al., NeurIPS 2022); "Sample Factory: Egocentric 3D Control from Pixels at 100000 FPS with
Asynchronous Reinforcement Learning" (Petrenko et al., ICML 2020).

### 5.6 Scaling laws, explained

Scaling laws (Kaplan et al. 2020; "Scaling laws for single-agent reinforcement learning", Hilton et al. 2023, cited
by title) say performance improves as a **power law** in compute and data: doubling compute buys a roughly constant
step of improvement, not a doubling. kevinz917's champion used 7.7 billion samples. At 100 SPS that is ~2.4 years;
at 120k SPS it is ~18 hours. Speed decides whether we can be on the curve at all. But samples are not all equal:
search, human data, heuristics and good rewards make each sample worth more, and that multiplies with raw speed.
Amdahl's law applies to each speedup: it helps only until the next stage becomes the bottleneck, and today that is
the PPO update, not the engine.

---

## 6. How this fits the staged plan and the speed work

| Stage of the main plan (estimate) | Speed work | Learning-signal work that fits here |
|---|---|---|
| **Now, on Macs and small VMs** | batch many games per process; background game generation (reset is 16-19 ms here) | reward fix (`TERMINAL_POTENTIAL=0`, γΦ); **reward schedule / hot reload** (1 to 1.5 days) and the shaping-anneal experiment; scripted opponents as 10-25% of league games; f3 at play time; heuristics as soft priors in f3 |
| **Next, overnight batch jobs** | — | **search distillation rounds** (mode B, `tools/kevinz_distill/`); bot saves every state so human replays yield data; **human-BC auxiliary loss** or KL anchor once a shard exists |
| **Native encoder (6-12 weeks)** | translate/encode in Rust against golden traces; no pipes | f3 gets 2-4× faster too (rust-plan.md estimate), so more distillation positions per night; Lagrangian weights for rider safety |
| **Rented GPU box** | async learner, 2-4 epochs, bf16, batched inference | PBT over reward weights selected by win rate; decomposed value heads |
| **GPU-resident loop** | engine GPU backend, GPU encoding | **search in the training loop** (Gumbel root selection, playout-cap randomization, batched with `mctx`-style lockstep) |

Two points for the speed work itself:

- **Reward hot reload is a cheap tool, not a speed project.** It saves the steps already spent, because a reward
  change no longer means a restart, and it lets shaping fade out before the end of a run.
- **Search and human data do not replace speed.** Human BC works now because it needs no simulation. Search in the
  loop only becomes possible after the speed work. The metric to track across all of it is **wall-clock time to a
  given win rate against the champion**, not raw steps per second.

---

## Sources

Web (sourced): https://github.com/jakobnunnendorf/polytopia-ai-research/pull/19 ·
https://github.com/polybots-dev/polybots-engine · https://github.com/polybots-dev/polybots-engine/releases/tag/v0.2.0
· https://github.com/kevinz917/superhuman-polytopia-bot · https://thekevinz.com/blog/polytopia-bot (snippet only) ·
https://github.com/bengreff/polytopia · https://github.com/njweiss/polytopia-rl (no speed reported) ·
https://cdn.openai.com/dota-2.pdf · https://openai.com/index/openai-five/ ·
"Tribes: A New Turn-Based Strategy Game for AI Research" (Perez-Liebana et al., AIIDE 2020,
https://gaigresearch.github.io/afm/papers/TribesAIIDE20.pdf) · https://github.com/google-deepmind/mctx

Papers are cited by exact title in the text above.

Repo: `docs/polybots-engine.md` "Speed", `docs/winter/rust-plan.md`, `docs/winter/search.md`,
`docs/winter/human-games.md`, `pol_env/Tribes/py/register_env.py` (lines 453, 1488-1510, 5645, 5721-5751), `docs/kevinz-bot.md`,
`docs/human-games-dataset.md`, CHANGELOG 099,
`pol_env/Tribes/py/winter_rewards.py`, `py_rl/cleanrl/cleanrl/ppo.py` (lines 107, 162, ~1467, 2082-2086),
`py_rl/cleanrl/cleanrl/teacher_kickstart.py`, `tools/kevinz_distill/`, `tools/search_polybots.py`,
`tools/world_sampler.py`, `tools/arena_bot.py`, `tools/human_replay.py`, `tools/human_bc.py`.

Benchmark scripts and raw output (scratch, not committed):
`/private/tmp/claude-501/s/663901826866/scratchpad/deepdive-addon/bench_engine_short.py`,
`/private/tmp/claude-501/s/663901826866/scratchpad/deepdive-addon/bench_engine_raw.py`,
`/private/tmp/claude-501/s/663901826866/scratchpad/deepdive-addon/short_results.txt`,
`/private/tmp/claude-501/s/663901826866/scratchpad/deepdive-addon/raw_results.txt`,
`/private/tmp/claude-501/s/663901826866/scratchpad/deepdive-addon/profile_b0.txt`.
