# Architecture: what it would take to build the strongest Polytopia AI (Dec 12, 2026)

Written overnight Dec 11-12, 2026. Readers: students who want to learn how game-playing agents like AlphaStar are
built, and future developers of this repository (including future Claude). This report is the companion of
`docs/winter/speed-and-scaling-deepdive.md`. That report asks "how do we train faster?". This one asks "what should we
train, and how, so that the result is the strongest Polytopia AI anyone has built?". Speed only pays off if it is
spent on the right system.

**How to read the claims.** Every claim that is not plain reasoning carries a label:

- **[sourced]**: from a paper, blog post or public repository (listed in section 8).
- **[measured]**: a number from this repository's own runs. All polybots numbers here are **diagnostics**, not
  canonical results in the CLAUDE.md sense (they use dev seeds and 80-400 games, not the canonical protocol).
- **[estimate]**: my reasoning or projection. Treat it as a hypothesis to test.
- **[code]**: read from this repository's code (`spatial_agent.py`, `ppo.py`, `gae.py`, `environment_contract.py`).

**Review note (Dec 12).** An adversarial review checked the AlphaStar claims against the Nature preprint, its
pseudocode and the two DeepMind blog posts, the follow-up claims against the TStarBot-X, ROA-Star and AlphaStar
Unplugged papers, the Polytopia bots against their public READMEs, and the code comparison against our code. It
corrected the actor-lag description, the KL ablation reading, several bot-table rows, the Plato comparison and the
claim that TD(λ) and PFSP were missing (PPO already has both); it added the counter-evidence from kevinz917's
experiments (global pooling, attention trunks, potential-based shaping, imitation of a weak teacher) and the sample-scale
gap. kevinz917 numbers come from their repository's docs as summarised in `docs/kevinz-bot.md`.

Short names used throughout: **s11** is our best combat checkpoint (`coach_s11_1500k`). **The champion** is
kevinz917's published Polytopia bot, re-implemented on our engine (`tools/kevinz_bot`). **f3** is our two-ply
determinized turn search at play time (`tools/search_polybots.py`). **BC** is behaviour cloning (supervised imitation
of recorded moves). **PFSP** is prioritised fictitious self-play (pick training opponents you lose to more often).

---

## 1. The answer first

### The proposal in one paragraph

Build **one network that plays any tribe against any tribe on any board**, trained by a **small AlphaStar-style league**
(one main agent plus exploiters, with the champion and scripted bots as fixed members), started from **imitation of
human games** and kept near human play by a **KL anchor**, with a **strategy code z** so that one network holds many
openings, and used at play time as the **prior and value of a turn search**. The network is a size-agnostic
convolutional trunk over tiles with global pooling, an attention layer over unit and city tokens, a scalar encoder
that carries our tribe, the opponent's tribe once it is known, and z, an autoregressive action head
(action family, then acting unit or city, then target) that points at legal choices, and several value heads,
including a privileged critic used only in training. The learner stays PPO for now. It already has AlphaStar's
TD(λ)-style value target (GAE returns with λ = 0.95, optionally discounted per game turn) and PFSP with p = 2; the
cheap additions are AlphaStar's 35/50/15 opponent mix with a "forgotten opponents" slice, a measured tolerance for
policy lag so that actors and learner can run apart, and an upgoing-policy (UPGO) term as an experiment.

### Why it should beat what exists

The other learned Polytopia bots each use part of the AlphaStar recipe, but none uses all of it **[sourced, section 3]**:

| Ingredient | kevinz917 (champion, hero, Plato) | bengreff gen 7 | Kenzim r77 | Proposed |
|---|---|---|---|---|
| Privileged (omniscient) critic | yes (their biggest gain, +125 Elo) | not reported | not reported | yes (have it) |
| Autoregressive / pointer action head | yes (family, source tile, target) | pointer over legal moves | scores each legal command from trunk features at its source and target tiles (close to our scorer) | yes |
| Human imitation start | no (pure self-play; their imitation of a scripted teacher was overtaken by from-scratch RL) | yes, 7,732 games | imitation of the built-in AI, then a fine-tune on about 1,256 human games | yes |
| KL to an imitation policy during RL | no | KL limit per generation | yes, KL to the built-in-AI clone | yes, continuous, decaying |
| Strategy code z (many strategies, one net) | no | no | no | yes |
| League with exploiter agents | no league; exploiters tried as one-off experiments | no (generations) | no (pool + 55% promotion gate) | yes |
| Any tribe vs any tribe | no (Bardur only) | yes (12 tribes) | partial | yes, plus opponent-tribe inference |
| Search at play time | yes, one turn | no | no | yes, our own value and reply model |
| Exact multi-tribe engine | Bardur-only engine | the game's own code | polytopia-sim | polybots-engine (all tribes) |

"Not reported" means the public README does not say; it does not mean they lack it.

AlphaStar's ablations measure what each missing piece is worth in StarCraft **[sourced, measured by DeepMind]**: human
data with the KL anchor and z took test Elo from 149 (no human data) to 1540; adding exploiters took the main agent
from 1540 to 1824; the privileged critic took the average win rate from 22% to 82% (in a best-response test against
fixed opponents). Polytopia is a different game, so the sizes will differ, and some may be near zero
**[estimate]**. No one in the Polytopia space has combined all of these pieces. That is an opportunity, not evidence
that the combination wins: it has to be measured stage by stage (section 6). Being turn-based, Polytopia also gives us
something AlphaStar did not have: **search at play time costs compute and the turn timer, but no reaction-time
penalty**. Our own measurement already shows it: f3 lifts s11 from about 24% to about 46% against the champion
**[measured, diagnostic: 80-200 games on dev seeds]**.

Honest position: **we are behind today**. s11 wins about 24% against the argmax champion **[measured, diagnostic]**
on our setting (11x11 Drylands, Oumaji against the champion's Bardur, 20 turns, polybots-engine). kevinz917 report
that Plato beats their champion 97% **[sourced]**, but in their setting (14x14 classic maps, Bardur mirror, their
engine, peace legal), so the two numbers are not on one scale. What they do show is the size of the gap.

**Scale matters as much as architecture.** The champion trained on 7.7B samples and Plato on 25.6B (about $1,500)
**[sourced]**. Our checkpoints have seen on the order of millions to tens of millions of samples (s11's name records the
1.5M steps of its last stage) **[estimate]**: two to three orders of magnitude less. No architecture closes that gap
by itself. This is why the speed plan comes first, and why this report prefers the pieces that raise strength per
sample (privileged critic, priors, search) over pieces that only pay off at large scale.

The plan below is how to close the gap and then pass it. It is not a claim that we have.

### What "better than anything on the market" means

Beating Midjiwan's built-in Crazy AI is the floor: the published learned bots report 78-100% against it
**[sourced]**. The bar is (1) beating the strongest public learned bots head to head, raw and with search, in their own
settings (kevinz917's champion and Plato on Bardur, bengreff's generation 7 where reachable), and (2) a measured win
rate against rated humans, which no published bot reports **[sourced, absence]**. Our live Steam bot is one of the few
setups that logs rated human games. Section 3 gives the measurement protocol.

### Build order

Each step is useful on its own, and each one is measured before the next starts (details in section 6).

1. **A0, measure honestly.** A league evaluation harness: payoff matrix over all frozen players, minimum win rate,
   Elo with confidence intervals, champion raw and with search. No new model.
2. **A1, cheap learner fixes on today's network.** AlphaStar's opponent mix on top of our existing PFSP (p = 2),
   including a 15% "forgotten opponents" slice; per-turn discounting everywhere (`--gamma-per-turn`); win/loss as the main reward with coaching terms annealed away (and a no-shaping arm), UPGO as an A/B.
3. **A2, exploiters.** One main exploiter and one league exploiter, frozen into the league at 70% or a step timeout.
4. **A3, new network (narrow task).** Autoregressive head with pointers, unit/city attention, tribe and z inputs,
   size-agnostic contract. Kickstart it from s11 by distillation so we do not start from zero. Keep the
   legal-action scorer as the fallback.
5. **A4, human prior and z.** BC on whatever human games we can legally use, KL anchor during RL, z from human and
   league openings, z = 0 at evaluation.
6. **A5, breadth.** Tribes (own and opponent), then map sizes, then water maps and special tribes, then 3-4 players,
   each as a change of training data rather than a rewrite.
7. **Throughout: search.** Replace the champion parts of f3 with our own value and a league reply model
   (`docs/winter/search.md`), and decide carefully whether to distil search into the policy.

---

## 2. Lessons from AlphaStar, and how each maps to Polytopia

AlphaStar (DeepMind, 2019) reached Grandmaster level in StarCraft II, above 99.8% of ranked players, with one
network per race **[sourced]**. The two DeepMind blog posts Kevin linked give the outline (league with main and
exploiter agents, a new off-policy algorithm, imitation from human games, a latent variable for openings, distillation
toward human strategies, no conditioning at evaluation); the numbers and mechanisms below come from the Nature paper's
Methods and its published pseudocode, which the blog posts summarise. StarCraft and Polytopia are both strategy games with fog of war, an economy, a tech tree
and a huge number of possible moves, so most of AlphaStar's lessons transfer. Where they do not, it is usually because
Polytopia is turn-based, small and discrete.

### 2.1 The league: main agents plus exploiters

**What AlphaStar did [sourced].** Training against your current self (self-play) learns fast but can cycle: strategy
A beats B, B beats C, C beats A, and the agent keeps forgetting old counters. Fictitious self-play (train against a
uniform mix of all past selves) stops the cycling, but wastes games on opponents you already beat almost always. PFSP
samples opponent B with probability proportional to f(P[you beat B]); the default f_hard(x) = (1 - x)^p never schedules
an opponent you always beat. On top of this, AlphaStar added **exploiters**:

- **Main agents** (one per race, never reset): 35% self-play, 50% PFSP against all past league players, 15% against
  past main players they can no longer beat and past main exploiters.
- **Main exploiters**: play only the current main agents. When they win less than 20%, half their games go to
  f_var(x) = x(1 - x) PFSP over past main snapshots (opponents near their level, a curriculum). Frozen into the
  league once they beat the main agents in more than 70% of games, or after a timeout, then reset to the supervised
  policy.
- **League exploiters**: PFSP against everyone, frozen at 70% or a timeout, 25% chance of reset each time. Their job
  is to find "global blind spots" that no league member handles.

Measured on AlphaStar's ablation setup **[sourced]**: main agents alone 1540 test Elo; plus main exploiters 1693; plus
league exploiters 1824. Self-play alone had higher Elo than PFSP alone (1519 vs 1273) but a 46% minimum win rate
against its own past versions (it forgets); the mix of PFSP and self-play kept both (1540 Elo, 71% minimum).

**Intuition for students.** A main agent trained only to win on average gets comfortable: it beats the opponents it
sees and never learns about the rare trick that would beat it. An exploiter is a sparring partner who studies one
person and looks only for their weak spots. Once the main agent learns to handle that trick, the exploiter is frozen
(so the main agent keeps facing it and does not forget) and a new exploiter starts looking for the next hole.

**Mapping to Polytopia.** Our league today is "main agent only": PFSP over self snapshots with p = 2, plus a fixed
share of scripted opponents (champion, rush, simple). In AlphaStar's ablation this is the weakest configuration: the
league's relative population performance (a measure of how exploitable the whole league is) was 6%, against 62% with
both exploiter types **[sourced]**. Two differences soften the lesson for us: our league already contains a strong
outside bot (the champion), which plays part of an exploiter's role, and AlphaStar's numbers come from runs of 10^10
steps. Polytopia has real
counter-strategies that exploiters would find: early rider rushes, tower/defence turtles, naval or archer openings,
village grabs that starve the opponent of stars. Section 5.1 gives a league sized for our budget.

**Two warnings from lower-compute follow-ups.** "Lower" is relative: TStarBot-X used 144 V100 GPUs and 13,440 CPU
cores for 57 days, and ROA-Star 64 V100 GPUs and 4,600 CPU cores **[sourced]**. Both are still far beyond two
MacBooks and a rented box, so their lessons are about direction, not about what fits our budget.

- TStarBot-X (Tencent) built a scaled-down AlphaStar league (one main agent, two main exploiters, two league
  exploiters) at about 1/30 of AlphaStar's consuming speed, and it **did not work**: in several repeats the main
  agent converged to one of two early Zerg strategies within a few days, and the whole league used few unit types
  **[sourced]**. They conjectured insufficient exploration. Their fix was to force diversity from outside: some
  exploiters start from models fine-tuned on specific strategies. ROA-Star went further with exploiters conditioned
  on z, some of them always reset to the *latest main agent* **[sourced]**. At our compute, resetting exploiters to a
  strong starting point is the safer default **[estimate]**.
- kevinz917 trained an arm against frozen developer opponents: it beat its sparring partners 57-39 but won only 4%
  against the champion **[sourced]**. Training to beat one fixed opponent does not make a strong player.
  Exploiters exist to *feed* the main agent, not to replace it. We judge exploiters by how much the main agent
  improves, never by their own strength.

### 2.2 Off-policy learning from older policies (V-trace, TD(λ), UPGO)

**What AlphaStar did [sourced].** Actors generated games asynchronously and refreshed their copy of the parameters
from the learner every 10 seconds; the learner kept received data in a buffer and replayed it twice. So the data came
from a slightly older *behaviour* policy, not the policy being trained. The textbook fix is to weight each step by the
probability ratio π_new / π_old. The paper's reason for not relying on that alone: off-policy correction "can be
inefficient" in large, structured action spaces, where distinct actions can lead to the same behaviour, and the two
policies rarely match over many steps. (Intuition: multiply many ratios below 1 and the weight shrinks toward zero, so
most of the signal is discarded.) AlphaStar's answer:

- **V-trace** (from IMPALA) for the policy loss: truncated ratios, min(π/μ, 1), and separate ratios for each part of
  the action (action type, delay, target...), so they do not all multiply together.
- **TD(λ) with no off-policy correction** for the value function, λ = 0.8.
- **UPGO**, a new upgoing policy update: follow the actual game for as long as the agent's moves were at least as good
  as expected, then bootstrap from the value at the first worse-than-expected move. The agent copies its own good
  streaks and is not blamed for a later blunder.

Ablation, best response against fixed opponents **[sourced]**: V-trace alone 49% average win rate; plus TD(λ) 73%;
plus UPGO 82%.

**Why this also matters for speed.** The speed report's best architectures (IMPALA, SEED RL, Sample Factory) all
*decouple* actors from the learner: actors keep playing with slightly old weights while the learner trains, so neither
waits for the other. That only works if the learning rule tolerates stale data. Lag tolerance is the price of a
decoupled system, and V-trace/TD(λ)/UPGO is how AlphaStar paid it.

**Mapping to Polytopia.**

- Our learner is PPO, which is near on-policy: its clipped ratio already tolerates a little lag, and `--async-update`
  adds one iteration of it. That is fine today.
- Other StarCraft work found the estimator matters less than the ingredients: TStarBot-X saw no clear difference
  between distributed PPO + UPGO and V-trace + UPGO over 5 days, and SCC used PPO with asynchronous sampling
  **[sourced]**. So we keep PPO and add the cheap ingredients: a measured lag budget and UPGO as an A/B test. PPO's
  GAE returns (`compute_gae`, λ = 0.95) already are a TD(λ) value target; what AlphaStar adds is using such a target
  *without* off-policy correction once data is stale, which only matters after a switch to V-trace **[code]**.
- The per-step action space in Polytopia is small (about 55 legal moves on average in Tribes' measurement, 86 late in
  the game) **[sourced]**, so the ratio collapse that hurt AlphaStar is much milder for us **[estimate]**. If we adopt
  the autoregressive head (section 4), use one ratio per factor (family, source, target), as split V-trace does.
- kevinz917 measured UPGO at +10 Elo with a confidence interval of [-33, +52], which is noise **[sourced]**. So UPGO
  is an experiment, not a commitment.
- V-trace becomes worth building when (a) actors run several updates behind the learner (cloud actors, a learner on
  another machine), or (b) we want to learn from games we did not play with the current policy: old league games,
  search games, human games. Section 5.2 gives the switch condition.

### 2.3 Human imitation as the starting policy

**What AlphaStar did [sourced].** Supervised learning on 971,000 replays from the top 22% of players, one policy per
race, with the same network later used in RL; then fine-tuning on 16,000 winning games from players above 6200 MMR.
The imitation agent alone beat 84% of active players. A later study (AlphaStar Unplugged) showed that training on the
broad data and then fine-tuning on elite wins is clearly better than training on elite games only (89% vs 51-65%
against the built-in very_hard bot) **[sourced]**. TStarBot-X showed that plain imitation is dominated by filler
actions; down-weighting common actions and up-weighting rare ones raised their win rate against the built-in Elite AI
from 68% to 85% **[sourced]**.

**Intuition.** Exploration by random trial cannot find a 40-step plan that only pays off at the end. A policy that
already plays like a decent human starts in the region of strategy space where good play lives, and RL then refines
it.

**Mapping to Polytopia.** bengreff already showed this works in Polytopia: BC on 7,732 human tournament games gave
94% against Crazy, and PPO generations took it to 98% **[sourced]**. Two cautions **[sourced]**: bengreff's
generation 7 beats its own generation 0 only 58.5% head to head, so most of that bot's strength came from the human
data; and kevinz917's imitation-started lineage (it imitated a *scripted* teacher, not humans) kept the teacher's
habits and was passed by from-scratch self-play within hours. A prior is only as good as the play it copies. Our constraint is data, not method (section 5.3): the Kenzim set (about 12.5k
games) has unclear terms and no ratings, and the live bot yields about 1,000 labelled positions a day once it saves
every state **[measured, `docs/winter/human-games.md`]**. The lesson that carries over regardless: **down-weight
END_TURN and other filler moves** during BC, and fine-tune on the strongest games last.

### 2.4 The latent strategy code z

**What AlphaStar did [sourced].** Every policy input includes a statistic z summarising a human strategy: the build
order (first 20 buildings and units) plus a bit vector of which unit and building types appeared in the game. In
supervised learning z is the replay's own statistic, set to zero 10% of the time, so the network learns both a
z-conditioned and an unconditioned mode. In RL, z is sampled from human replays for the same map and races, and
pseudo-rewards pay the agent for following it (edit distance on the build order, Hamming distance on the
statistics), each active 25% of the time and faded out over game time. At evaluation on Battle.net, z = 0: the
network chooses its own strategy. Ablation: adding z on top of the KL anchor took test Elo from 1400 to 1540.

**Intuition.** Without z, RL tends to settle on whatever strategy first wins a little and stops exploring the rest.
z says "this game, try this opening", and the pseudo-reward pays the agent to carry it out long enough for the win/loss
signal to judge it. Because z values come from real games, the explored strategies are the ones real opponents use.
The result is one network that can play many strategies, and the league trains each of them.

**Mapping to Polytopia.** Polytopia has build-order-like openings: the order of the first techs, the first units
trained, which village or city gets captured first, and which city-level rewards are taken (workshop vs explorer,
walls vs resources). A Polytopia z:

- **Opening sequence:** the first ~10 "strategic events" (tech researched, unit type trained, city captured, city
  reward chosen) as tokens.
- **Cumulative statistics:** bits for which unit types, techs and buildings appeared by the end of the game (or by
  turn 20 under today's horizon).

Our winter shaping rewards (monuments, giants, unit diversity) try to buy breadth by paying for it in every game. z
should do it better **[estimate]**: breadth is chosen per game, it does not bias the win/loss objective at evaluation
(z = 0), and it can be switched off. Where human data is thin, z can be sampled from **our own league's openings**,
which still gives "many strategies in one network" (section 5.3), with one weakness: a league-sourced z can only
replay openings the league already found, so it preserves diversity rather than discovering it.

Cautions **[sourced / estimate]**: kevinz917 found unit-diversity KL terms and entropy bonuses made their bot worse,
so diversity pressure is not free; and AlphaStar sampled z from about a million human games, a pool we do not have. In
a 20-turn game a Polytopia opening is perhaps 5-10 strategic choices **[estimate]**, so z may matter less than in
StarCraft. z is an experiment with a "no effect" exit (stage A4), not a foundation.

### 2.5 KL distillation toward human play throughout RL

**What AlphaStar did [sourced].** A KL loss pulls the RL policy toward the fixed fine-tuned supervised policy on the
same observation (weight 2e-3 on all action arguments, with a stronger term on action types early in the game when
conditioned on z). Ablation (test Elo): RL with no human data 149; the supervised agent alone 936; RL initialised
from it 1020; plus the supervised KL 1400; plus z 1540. Starting from human play was the largest single step, and
keeping the policy near human play throughout added another large one.

**Intuition.** RL forgets. Once the policy has drifted away from the human starting point, it stops trying human
strategies it has not yet learned to win with, and exploration collapses. A small KL term keeps those strategies
available until RL learns to use them. It is a seatbelt, not a steering wheel.

**Mapping to Polytopia.** A KL term toward the BC policy (later: toward the BC policy fine-tuned on top games) with a
weight that is small and decays. Two extensions from lower-compute work are directly useful for us because our human
prior will be thin **[sourced]**:

- TStarBot-X added a KL to the agent's own snapshot from 12 hours earlier, which stabilises training without a strong
  human prior.
- Rule-Guided Policy Search: a KL toward a hand-written "teacher" distribution, only in a small set of critical
  states. For us, the champion bot and f3 search are natural teachers in critical states (a capital under threat, a
  free capture). The speed report's section 3.6 already lists a teacher-KL lever; this is its principled version.

### 2.6 Many strategies in one network

**What AlphaStar did [sourced].** One network per race, holding many strategies, selected by z in training and chosen
freely (z = 0) at evaluation. The final Battle.net agents were evaluated with the unconditioned policy.

**Mapping to Polytopia.** One network per tribe does not scale to 16 tribes and 16 x 16 matchups. bengreff already
plays any of the 12 regular tribes with one network **[sourced]**. We go further: **one network for all tribes**, with
a learned embedding for our tribe and for the opponent's tribe. AlphaStar hid the opponent's race in 10% of matches
and revealed it once an enemy unit was seen **[sourced]**; the same trick in Polytopia gives exactly Kevin's goal
"adapt once the opponent tribe is known": the opponent-tribe input is an "unknown" token until first contact, then the
true tribe. z handles strategies within a matchup; the tribe embeddings handle the matchup itself.

### 2.7 Privileged baselines

**What AlphaStar did [sourced].** The value networks saw the opponent's observations and hidden game information
during training only. The policy never sees them, so play stays fair. Ablation: 22% average win rate without
opponent information, 82% with it, one of the largest single effects in the paper.

**Intuition.** The critic's only job is to judge how good a state is so the policy gradient has low noise. Hiding
information from the critic only makes its judgements noisier; it does not make play fairer, because the critic is
not used to choose moves.

**Mapping to Polytopia.** We already have this (`--privileged-critic`, a merged two-seat view with PopArt), and
kevinz917 measured an omniscient critic as their largest single gain, +125 Elo **[sourced]**. Keep it. Two cautions:
(1) at play time, search must use a **fog-fair** value, not the privileged one (`docs/winter/search.md` already
enforces this); (2) for more than two players, the privileged critic needs one value per seat.

### 2.8 Things AlphaStar did that we should *not* copy

- **A deep LSTM core.** Polytopia games are 20-60 turns, the board is small, and explored terrain stays revealed
  (units under fog do not). Last-seen planes cover most of the memory need **[estimate]**. AlphaStar Unplugged found
  BC with *no* memory beat the LSTM (84% vs 70% against the very_hard bot), though a transformer memory over a long
  window did better still (89%) **[sourced]**. A small recurrent or attention state over *turns* is an option for
  later, not a starting point.
- **Delay heads, camera, APM limits.** Turn-based play needs none of them.
- **The compute scale.** 12 agents on 32 TPUv3 each for 44 days, about 900 league players **[sourced]**. Our league
  must be a few agents, time-sliced (section 5.1).
- **Search as a training target without care.** AlphaStar Unplugged found MCTS at inference time improved
  performance, but using MCTS targets during training collapsed the policy onto a few overestimated actions
  **[sourced]**. kevinz917
  measured search distillation at about +-3 Elo **[sourced]**.

---

## 3. The Polytopia AI landscape, and how to measure "better than anything"

### 3.1 Who is out there (as of Dec 2026)

| Bot | Method | Strength (public) | Scope | Open? |
|---|---|---|---|---|
| Midjiwan built-in (Easy to Crazy) | scripted, closed; difficulty changes income and aggression | Crazy is the floor: every learned bot below beats it | all | no |
| Tribes RHEA / MCTS / rule-based (QMUL, 2020) | forward-model search, no learned prior | RHEA lost 25 of 25 to a "moderately good human" | Tribes rules, 11x11 | yes |
| kevinz917 champion / hero-1v1 / Plato | pure self-play PPO, omniscient critic, autoregressive head, one-turn search | champion reportedly beat Crazy 48-0; hero-1v1 beats the champion 68%; Plato beats the champion 97% (peace legal) | Bardur vs Bardur, 14x14 (Plato: classic maps); a later Plato-T3 plays sizes 11-20 as Bardur against all tribes but ships only for their WebAssembly runner | Apache-2.0 with weights |
| bengreff generation 7 | BC on 7,732 human games, then PPO generations with a KL limit | beats Crazy 98% greedy, no search; 58.5% vs its own generation 0 | any of 12 tribes, 14x14 Lakes, Might, fog | code public, needs the game |
| Kenzim round 77 | imitation of built-in AI, PPO vs a pool with a KL to that clone, human fine-tune (about 1,256 games), 55% promotion gate | beats Crazy 89% (1v1 Might, no search); its models won about 1/3 of 368 live games against another bot ("BPolait"); flat since round 77 | trained on 2-4 player mixes earlier, 2 players from round 104; any map size by design | public |
| henry-LDR polybot | imitation (built-in AI games, then elite and strong human games; count not stated), then PPO with a KL to the clone | one 20-update PPO run beats Crazy 78% (the clone 72%) | not stated | public |
| PolyZero (polyzero.app) | unverified | claims "superhuman"; could not verify | tribe/map choice | ? |
| LLM agents | language-model reasoning | not competitive (Qwen3.5-4B 2 of 30 per kevinz917) | | some |
| **Ours (s11, s11+f3)** | PPO, privileged critic, legal-action scorer, PFSP + champion league, f3 search | about 24% / 46% vs the argmax champion **[measured, diagnostic]** | Oumaji, 11x11 Drylands, 2 players, 20 turns | private |

All rows except ours are **[sourced]** (section 8). Two observations:

- **Search without a learned prior is weak here.** Tribes' best planner (RHEA, 2,000 forward-model calls per
  decision) lost all 25 games to a "moderately good" human (Tribes rules, full observability) **[sourced]**. The action space
  per turn is 10^7 early to 10^23 late **[sourced, Tribes paper]**. Search needs a learned prior to know where to look.
  That is AlphaStar's exploration lesson, and the reason our network should be designed as a prior and value for
  search.
- **Nobody reports results against strong humans.** The ladder above is mostly "% vs Crazy", which saturates. The
  frontier claim has to be made head to head.

### 3.2 A benchmark ladder

From bottom to top. Every row is reported as paired, seat-swapped games with a 95% confidence interval, and labelled
canonical or diagnostic.

1. **Scripted floor:** simple and rush bots (already in the league). Expect about 100%.
2. **Midjiwan AI levels**, *if accessible*. Polybots-engine ships no built-in AI **[sourced]**, so these games are only
   possible in the real game client. The live Steam bot can play them against the client's own AI; whether this is
   allowed and practical needs checking before relying on it. Useful mainly as a public reference point.
3. **The champion, raw (argmax) and with its own search**, on our task and on its own task (Bardur vs Bardur,
   14x14). Our current number: 24% raw / 46% with f3 **[measured, diagnostic]**.
4. **hero-1v1 and Plato** (weights are public, Apache-2.0 **[sourced]**). They need the kevinz917 observation and action
   format on our engine, as we did for the champion. Plato runs only on even board sizes (14x14 in practice) through
   our bridge (`docs/kevinz-bot.md`), so beating it needs a network that plays 14x14 Bardur mirrors. Plato is the real
   target: "better than anything" means beating Plato in Plato's own setting.
5. **bengreff generation 7, Kenzim round 77**, where their code can be run against ours. This needs a bridge to their
   engines, so it may only be possible through the real game.
6. **Rated humans** through the live bot: win rate binned by `opponent_rating_before`, and a fitted Elo. This is the
   claim nobody has made.

### 3.3 Elo inside our own league

AlphaStar tracked a payoff matrix over all league players and reported Elo plus the *minimum* win rate against past
versions (a forgetting measure) **[sourced]**. For us:

- **Payoff matrix**: win rates between every frozen player (main snapshots, exploiters, champion, scripted bots).
- **Elo with confidence intervals** fitted on that matrix (Bradley-Terry). Anchor the champion at a fixed value, so
  numbers are comparable across months.
- **Minimum win rate** of the main agent against all frozen league players. A main agent that beats the champion but
  loses to an old exploiter is not robust.
- **Held-out validation agents**, as AlphaStar did with 17 fixed-strategy agents **[sourced]**: a few frozen agents
  never used as training opponents (for example a rider-rush specialist and a turtle), to test for overfitting to
  the league.

### 3.4 Canonical rules for the combat ladder

CLAUDE.md's canonical protocol (250 validation maps, 4 policies, 5 repeats, seed 42) is the Phase 1 evaluator. For
polybots combat there is no canonical protocol yet; every number in this report is a diagnostic **[measured]**. Before
any "beats the market" claim, fix one, in the same spirit:

- a fixed, committed set of validation map seeds; a separate test set never used for decisions (CLAUDE.md rule 1);
- both seats, every opponent, a fixed number of repeats, a fixed seed;
- at least 400 games per headline comparison (a 95% interval of about +-5 points near 50%) **[estimate, binomial]**;
- search budgets stated and equal where the comparison claims fairness;
- results committed under `outputs/evaluations/` with the paired difference against the current reference.

---

## 4. Proposed network

### 4.1 The whole network in one picture

```
 tiles (H x W x C planes, any H, W)        units / cities / villages (N tokens)       scalars
 terrain, resources, fog, last-seen,       type, owner (relative seat), HP, vet,      our tribe, opponent tribe (or
 ownership per relative seat               moved/attacked, position, city level...    "unknown"), techs, stars, turn,
            |                                          |                              score, z, skill knob
   size-agnostic conv trunk  <--- scatter ---  token MLP + 2-3 layers of attention              |
   (ResNet + global pooling blocks)  --- gather --->  (tokens see the tile features         scalar MLP
            |                                          under them)                              |
            +----------------------- pooled board + pooled tokens + scalars ---------------------+
                                                       |
                                    (optional later) small GRU over turns
                                                       |
                      +--------------------------------+---------------------------------+
               action head (autoregressive)                                       value heads
     1. family: move / attack / train / build / tech / city reward / end turn    - fog value (policy's own, used by search)
     2. source: pointer over legal units / cities / tech list                     - privileged critic (training only)
     3. target: pointer over legal tiles / units (from the tile map)              - per-seat value for > 2 players
     every step masked to legal choices                                           - aux: hidden-info prediction, score
```

### 4.2 Blocks, with reasons

**Spatial encoder: size-agnostic conv trunk with global pooling.** Keep the ResNet idea we have, but make every part of
it independent of board size: convolutions plus KataGo-style global pooling blocks (a pooled summary of the board
broadcast back to every tile) so a 30x30 board gets long-range information without a 30-layer stack. Kenzim's bot
uses this pattern in Polytopia **[sourced]**; kevinz917's CNNs are board-size independent and their champion is only
2x64 **[sourced]**. But kevinz917 also measured global pooling (with an opponent-history input) on 14x14: it tied the
plain trunk per update at 2-3x the cost, because the convolutions already see most of a 14x14 board **[sourced]**. So on
11x11 we should expect no gain; global pooling is plumbing for large boards, behind a flag, and earns its place only in
an A/B at 16x16 or larger **[estimate]**. Positions are encoded as relative coordinates or learned offsets, not divided
by a fixed board width. Water and special-tribe terrain go in as more input planes.

*Why not a pure tile transformer?* bengreff uses one (5.9M parameters over 196 tiles) **[sourced]**, and kevinz917's
Plato is a conv + transformer hybrid. But kevinz917 found early transformers worse per dollar than the CNN, and a
hybrid attention trunk scored 0.31 against the plain trunk at equal samples for about 2.7x the learner cost
**[sourced]**. Plato's later success with a hybrid came at 25.6B samples. Attention over 900 tiles (30x30) also costs
about 55x more than over 121 tiles (11x11) per layer **[estimate: quadratic in tokens, (900/121)^2]**. Convs are the
right default; attention goes where it is cheap (tokens, below), and even there it must win an A/B.

**Entity encoder: attention over units, cities and villages.** Units and cities become tokens (type, owner as a
relative seat, HP, veteran status, has-moved/has-attacked, position, city level and population). Two or three small
attention layers let units "see" each other directly: who can focus-fire a target, which city is threatened by which
riders. In AlphaStar's supervised ablation, adding components one at a time took the win rate against the Elite bot
from 36% (with pointer network) to 71% with the entity transformer and 87% with scatter connections **[sourced]**.
That was StarCraft, with hundreds of units and no other unit encoder; in Polytopia, where a few dozen units already
appear as planes our convolutions see, the gain may be much smaller **[estimate]**. Scatter (write each token's embedding
onto its tile) and gather (read the tile features under each token) connect the two streams. The token count is small
in Polytopia (tens of units), so this is cheap. It also replaces our fixed `MAX_OWNED_CITIES = 9` slot block, one of
the hard-coded size limits **[measured, code]**.

**Scalar encoder.** Stars, income, techs owned (a bit vector), turn (as an embedding), score, and:

- **our tribe** (learned embedding);
- **opponent tribe**: an "unknown" embedding until first contact, then the true tribe (section 2.6). For more than two
  players, one such slot per opponent, ordered by relative seat;
- **z** (section 2.4), encoded by a small attention layer over the opening tokens plus an MLP over the cumulative
  bits, zero 10% of the time in training and at evaluation. Following AlphaStar, z also *gates* the family logits
  through a GLU, so it changes which kinds of action are likely **[sourced]**;
- **a skill knob**: AlphaStar fed the imitated player's MMR during supervised learning and a fixed high value
  elsewhere **[sourced]**. For us: the human's rating during BC, a high fixed value in RL and at play.

**Opponent-tribe inference and hidden information.** Before contact we do not know the opponent's tribe; after contact
we know the tribe but not its techs, stars or units under fog. ROA-Star added an opponent-modelling module trained to
predict hidden enemy information, plus a scouting reward for reducing that uncertainty, and found AlphaStar rarely
scouted well **[sourced]**. For us: an auxiliary head that predicts the opponent's tribe (before contact), techs,
stars and unit counts from the fog view, with targets taken from the full state (which we have in training). It is
cheap, trains useful features, and gives search a better guess of what lies under fog. A scouting reward is a later
experiment.

**Memory.** Start with no recurrent core: keep and extend the explicit fog-memory planes (last seen, presence,
attacks) we already have. Add a small GRU over *turns* (not sub-actions) only if a measured test shows the fog view is
missing something, for example by checking whether the hidden-info head improves with memory. Within a turn, the
autoregressive head plus the updated board after each sub-action is enough.

**Action head: autoregressive pointers, with the legal-action scorer as the safe baseline.** Today one softmax runs
over up to 512 composed legal slots, each scored from the state embedding, an action-type embedding (from the 93,454-id
catalog), hand-made legal-action features, and the tile features at source and target **[measured, code]**. It works,
but the catalog depends on the board (it is built for 11x11) and the slot cap will not hold at 30x30 with 4 players.
The proposed head factorises a sub-action into three conditioned choices:

1. **family** (move, attack, train, build, research, city reward, disband, end turn...), masked to families that have
   a legal action;
2. **source**: a pointer over the legal actors for that family (units, cities, or the tech list for research),
   using the token embeddings as keys;
3. **target**: a pointer over legal target tiles or units, using the tile features from the spatial trunk (and token
   features for unit targets).

This is the AlphaStar pattern (action type, then selected units, then target) and kevinz917's (family, source tile,
target) **[sourced]**. It has no catalog and no slot cap, so it scales to any board and any number of units, and it
gives search a clean prior over turn plans. Importantly, our current slot features map straight onto step 3: the
type embedding and the source/target tile gathers become the target scorer's inputs.

**Keep the legal-action scorer as the fallback.** It is tested, it trains, and it is behind s11. Build the new head
behind a flag (CLAUDE.md rule 5: a new network and action interface means a new contract version and a CHANGELOG
entry), and compare both heads on the same trunk before switching. If the factorised head does not match the scorer
on the narrow task, we keep the scorer and only fix its catalog dependency.

**Value heads.**

- **Fog value**: the policy network's own value from its own view. Used by search at play time (fair).
- **Privileged critic**: separate, sees both seats (or all seats) in training only. Keep the PopArt normalisation.
- **Per-seat values** once there are more than two players (Kenzim's bot already predicts each player's win chance
  **[sourced]**).
- **Auxiliary heads**: hidden-info prediction (above) and final score or territory (bengreff uses a territory head
  **[sourced]**). Extra supervised targets are cheap features for a small-data regime.

### 4.3 Multiplayer and map-size generality

- **Relative seats.** Every ownership plane and token uses "me, next opponent, next..." rather than absolute seat
  numbers, so the same network plays any seat. Two-seat assumptions in code today (`swap_tribes(0, 1)`,
  `merge_views(learner, opponent)`, one opponent in `play_external_turn`, "theirs vs mine" channels) must become
  per-seat lists **[measured, code]**.
- **FFA objectives.** Two-player zero-sum tools (Nash mixtures, PFSP on one win rate) do not carry over directly. Use
  per-seat win (or rank) values, and expect new failure modes: kevinz917 found self-play with peace "collapsed into
  mutual peace" **[sourced]**. FFA is the last stage, not the first.
- **Map size.** The trunk, tokens and pointer head have no per-tile parameters, so one set of weights runs on any size.
  Train on a mix of sizes; batch games of the same size together for speed (the speed report's S3).

### 4.4 Compared with today's `spatial_resnet_composed`

| Part | Today | Proposed | Keep / change |
|---|---|---|---|
| Grid trunk | 3x3 stem + 3 residual blocks at 64 channels (wide: 6x128), global average pool to one vector; the per-tile grid is also kept and read at each legal action's source/target tile; 11x11 only by contract | same ResNet family, global-pooling blocks behind a flag (for large boards), any size | **keep** the trunk; remove the 11x11 contract checks and `coords*(BOARD_WIDTH-1)` |
| Scalars | 132 scalars (under the 2020 rules) through a 64-wide MLP, including 9 fixed city slots (`MAX_OWNED_CITIES`) | scalars plus tribe, opponent tribe, z, skill knob; cities move to tokens | **change** |
| Entities | units as one-hot planes, no attention | unit/city/village tokens with 2-3 attention layers, scatter/gather | **add** |
| Memory | fog-memory planes | same; GRU over turns only if measured useful | **keep** |
| Action head | flat softmax over <= 512 composed slots, catalog of 93,454 ids | family, source, target pointers, masked | **change**, keep the scorer as fallback |
| Critic | own MLP head on the fused fog state, or `--privileged-critic` (a separate training-only network, PopArt on by default) | fog value + privileged critic + per-seat values + aux heads | **keep and extend** |
| Inputs | Tribes-2020 unit/tech/building lists, no tribe identity | native encoder on engine arrays with the full polybots vocabulary (speed report rank 8) | **change** (native encoder) |

**Compute cost [estimate].** The trunk is unchanged in kind, so per-tile cost stays similar. Attention over about
20-60 tokens with 2-3 layers at width 128 is small next to the conv trunk on 11x11 in FLOPs. The factorised head runs
three small scorers instead of one scorer over up to 512 slots, so it may be cheaper per decision, but its three steps
run in sequence. FLOPs are not wall-clock: kevinz917 measured 2-3x learner cost for global pooling and about 2.7x for a
hybrid attention trunk **[sourced]**. Expect the full design to cost 1x to 3x today's per sample on 11x11, and measure
it before committing. On a 30x30 board, the conv trunk costs about 7.4x more
than on 11x11 (900 vs 121 tiles); that is the price of size, not of the new design. A larger width (kevinz917's
hero-1v1 at 4x128 and Plato at 3.2M parameters beat the 519k champion **[sourced]**) is a separate decision to make
once samples are cheap, which is the speed plan's job.

---

## 5. Training system

### 5.1 A league sized for our budget

We cannot run 12 learners for 44 days. A league that fits one machine (or one cloud box) time-slices a few learners.
Proposed membership **[estimate]**:

| Role | Count | Opponents | Freeze / reset rule |
|---|---|---|---|
| **Main agent** | 1 (later: one per tribe group, or still one with tribe embeddings) | 35% self-play, 50% PFSP (f_hard, p = 2) over all frozen league players, 15% over "forgotten" snapshots (main snapshots it now loses to) and past exploiters; fixed members included in the 50% | never reset; frozen copy into the league every K updates |
| **Main exploiter** | 1 | the current main agent only; f_var PFSP over past main snapshots when below 20% | frozen at > 70% vs the main agent or a step timeout; reset to the main agent's latest snapshot or to the BC policy, alternately (ROA-Star / TStarBot-X lesson) |
| **League exploiter** | 1 | PFSP (f_hard) over the whole league | frozen at > 70% vs all or a timeout; 25% reset chance |
| **Fixed members** | champion (raw), simple, rush, BC policy (once it exists), held-out validation agents (never trained against) | | never change |

Compute split between learners: about 60% main, 20% each exploiter **[estimate; AlphaStar gave every agent equal
compute, but its main agents were 3 of 12]**. The exploiters use the same network and code as the main agent, so the
only new machinery is the coordinator: a payoff table, the sampling rules, and freeze/reset logic. That table is also
the evaluation harness of section 3.3, so building it first (stage A0) pays twice.

**Why keep the champion as a fixed member but not over-weight it.** It is a strong, fixed opponent that behaves like a
permanent exploiter. But training too much against one fixed bot overfits to it (kevinz917's exploiter warning in
section 2.1), and a main agent that beats the champion but is beaten by our own exploiters has learned a counter, not
strength. The PFSP weighting already gives the champion more games while we lose to it.

**Strategy-conditioned exploiters, once z exists.** Following ROA-Star **[sourced]**: an *explorative* exploiter is
conditioned on a z the main agent plays badly against, starting from the BC policy; an *exploitative* exploiter is
conditioned on a z the main agent wins with, starting from the main agent, to sharpen that strategy. This forces
diversity from outside, which TStarBot-X found necessary at low compute.

### 5.2 RL algorithm: PPO now, V-trace when actors decouple

**Keep PPO** for stages A1-A4, with these additions:

- **Value targets: keep GAE / TD(λ)**, which PPO already computes **[code]**. AlphaStar used λ = 0.8, but per agent
  step in a game of thousands of steps **[sourced]**. For us the clock should be the game turn: kevinz917 found
  per-turn γ = 0.99 and λ = 0.95 clearly better than per-sub-action values **[sourced]**, and our `--gamma-per-turn`
  flag already does the γ half; extending it to λ is the small change. When the learner moves to V-trace, keep the
  value target free of importance weights, as AlphaStar did.
- **UPGO as an A/B**, with Q = r + V(s') as AlphaStar did. AlphaStar measured +9 points; kevinz917 measured noise
  **[sourced]**. Run it and keep it only if it helps on our ladder.
- **A measured lag budget.** Log the average policy lag (updates between acting and learning) and the fraction of
  clipped ratios. PPO is safe while lag stays at about one update **[estimate]**.
- **Per-factor ratios and entropies** once the action head is factorised.

**Switch to V-trace (an IMPALA-style learner)** when one of these holds **[estimate]**:

- the speed plan's decoupled actors run more than about two updates behind the learner (cloud actor fleets, a learner
  on another machine, the Rust batched env feeding a GPU learner);
- we want to train on games not played by the current policy: league games from older policies, search games, the
  live bot's games, or human games beyond BC.

V-trace and PPO share most code (advantage estimates, value loss, entropy), so the switch is a loss function, not a
rewrite. Both should be kept runnable for comparison.

### 5.3 Human data: BC start, KL anchor, data needs

**The pipeline [estimate, adapted from AlphaStar and Unplugged]:**

1. BC on all usable human games, down-weighting END_TURN and other filler, with the rating as the skill-knob input.
2. Fine-tune on the strongest games (highest-rated or winning), last.
3. Kickstart RL from the fine-tuned policy (or from s11 distilled into the new network, if the human data is too thin
   to beat it).
4. A KL term toward the fixed fine-tuned BC policy throughout RL. AlphaStar's relative weight was 2e-3 against a
   win/loss loss weight of 1 **[sourced]**; our weight must be tuned, starting small and decaying.

**Data reality [estimate, `docs/winter/human-games.md`].** The only source that has ratings and that our engine can
replay is the live bot's games: about 8 games and 1,000 labelled positions a day once the bot saves every state it
receives (whether it does yet still needs checking). The
Kenzim set (about 12.5k games, about 186k positions at 11x11) has no ratings and unclear terms, so it is unusable
until cleared. For scale: bengreff used 7,732 games and got a strong start (94% vs Crazy after fine-tuning)
**[sourced]**; SCC reports professional-level StarCraft play from about 105k replays, an order of magnitude fewer than AlphaStar's
971k **[sourced, not re-checked in this review]**. A rough target for a useful prior is a few thousand games, about 300k-1M positions **[estimate]**. At
1,000 positions a day that is a year, so:

- **Do**: make the live bot save every state (the prerequisite for any of this); ask the Kenzim data owners about
  terms; consider the play page for our own games.
- **Meanwhile**: use a *league prior* in place of a human prior. Distil s11 and the champion into the new network as
  the starting policy; use a KL to that distilled policy and to recent snapshots (TStarBot-X's DAPO) as the anchor;
  sample z from the openings of our own league's games. This gets "many strategies in one network" and "do not
  forget" without human data. The human prior is added when there is enough of it.

Respect licences: no dataset without clear terms, and never Midjiwan's rule data (CLAUDE.md).

### 5.4 Search: our edge over AlphaStar

Polytopia is turn-based, so we can think before every move, limited only by compute and the turn timer. AlphaStar
did no search at play time; AlphaStar Unplugged later found that MCTS at inference time improved performance
**[sourced]**. kevinz917's one-turn
search adds about +50 Elo to the champion **[sourced]**; our f3 roughly doubles s11's win rate against the champion
**[measured, diagnostic]**.

Plan, in order:

1. **Design the network as a prior and value for search.** The factorised head gives a clean prior over the moves of a
   turn; the fog value scores the end of a turn.
2. **Own the search** (`docs/winter/search.md`): replace the champion's value and reply model in f3 with our fog value
   and a reply model sampled from the league (main agent plus exploiters), so the system no longer needs someone
   else's bot.
3. **Distil search only with care.** Use search results as a policy target only with a KL anchor and a small weight,
   or only on critical states (the Rule-Guided Policy Search pattern), and measure on the ladder. Unplugged saw policy
   collapse with MCTS targets in training; kevinz917 saw about +-3 Elo **[sourced]**. The AlphaZero route (search
   targets as the main training signal) is a bigger bet for later.
4. **Report every result both raw and with search**, with the search budget stated.

### 5.5 Reward design: win-loss first

- **Main reward: +1 for a win, -1 for a loss** (AlphaStar used plus or minus one at the end with no discount
  **[sourced]**; kevinz917 used a per-turn γ = 0.99, which worked **[sourced]**; treat γ as a hyperparameter). At the
  20-turn cap, bootstrap from the critic or score the side ahead as the winner: kevinz917 found critic bootstrap
  better than scoring capped games as draws, and score-at-cap 2-3x more sample-efficient than loss-at-cap
  **[sourced]**.
- **Shaping only as annealed potentials.** Potential-based shaping (reward = Φ(next state) - Φ(state)) is the form
  that provably does not change which policy is optimal (Ng, Harada and Russell, 1999). Our coaching and winter terms
  should be rewritten in this form where possible, and faded to zero over training, the way AlphaStar faded its
  pseudo-rewards over game time **[sourced]**. Warning: "does not change the optimal policy" says nothing about
  learning speed with a finite budget. kevinz917 measured potential-based shaping at -22 Elo (it overbuilt units)
  **[sourced]**, so the cleanest option may be no shaping at all once the critic is good; test that arm too.
- **Strategy pseudo-rewards only through z.** Diversity is bought by z-following rewards that are active part of the
  time and absent at evaluation, not by permanent bonuses for monuments or giants.
- **Judge by win rate, never by shaped return** (CLAUDE.md already says this for combat).

---

## 6. Staged roadmap

Each stage has an entry condition, an exit condition, what to measure, and the speed work that plugs in (stage names
S0-S8 refer to the speed report's section 7.3). No stage has a time estimate here; the speed report puts an entity
or transformer encoder at 3-6 weeks with high risk, which is the right order of magnitude for A3 **[estimate]**.

| Stage | What | Entry | Exit | Measure | Speed work that plugs in |
|---|---|---|---|---|---|
| **A0** League evaluation harness | payoff table, Bradley-Terry Elo with intervals, minimum win rate, held-out agents, a fixed combat validation protocol (section 3.4) | now | every new checkpoint gets a ladder row automatically | Elo vs champion, min win rate, raw and with f3 | S0: runs on spare cores; batched evaluation games |
| **A1** Learner fixes on today's network | per-turn γ and λ, AlphaStar opponent mix (35/50/15 with a forgotten slice) on the existing PFSP, win/loss main reward with annealed shaping and a no-shaping arm, UPGO A/B | A0 done | +5 points vs champion over s11 at equal steps, measured on at least 400 paired games (smaller samples swing by about 12 points), or a clear "no effect" result for each change | win rate vs champion, min win rate, clipped-ratio fraction, policy lag | S0: barrier removal, central snapshot batching, MPS overlap; scaling check decides how long runs are |
| **A2** Exploiters | one main exploiter, one league exploiter, freeze/reset rules | A0, A1 | main agent's minimum win rate rises and stays up; exploiters find at least one counter the main agent then learns | payoff matrix over time; exploiter win rate vs main at freeze; main agent vs held-out agents | central batched inference (more distinct opponents per batch); time-slicing learners |
| **A3** New network, narrow task | native encoder, tokens + attention, tribe inputs, factorised head behind a flag, distilled from s11 | A1 shows the recipe learns; native encoder (speed S1) built with golden traces | new network matches s11 after distillation and beats it after RL at equal compute; or we keep the scorer | win rate vs s11 and champion; cost per sample; head-to-head of the two heads on one trunk | S1 native encoder; S2 Rust port once the encoder stops changing |
| **A4** Human prior and z | BC + fine-tune, KL anchor, z with pseudo-rewards; league prior if human data is thin | A3; the live bot saves every state | KL + z beats no-KL at equal compute on the ladder; policy holds several distinct openings at z = 0 | ladder; opening diversity (distinct z clusters played); win rate vs humans by rating | decoupled actors; V-trace if lag grows or off-policy data is used |
| **A5** Breadth | tribes (own and opponent), then map sizes, then water and special tribes, then 3-4 players | A3 network; the speed report's S0 exit (55% vs the champion) or its time box. Tribe breadth may start in parallel with A4, as the speed report's S2 puts it right after S1 | each new axis keeps the old ones (no drop on the narrow task) | per-matchup win rate matrix; per-size; per-seat values for FFA | S2-S4: Rust batched env, per-size batching, rented compute |
| **Throughout** Search | own value and league reply model in f3; careful distillation | A0 | search with our own value beats f3 with the champion's value | raw vs search Elo gap; time per move | batched search evaluation on the same inference server |

The order respects one rule: **never change two big things at once**. A1 changes the learning rule on a known network;
A3 changes the network on a known learning rule; A4 adds data on a known network. Each stage has a "no effect" exit, so
a negative result is still progress.

How this fits the speed report's "narrow training, general plumbing": A0-A4 train on 11x11 Drylands, Oumaji, two
players, while the network and encoder are built general from A3 on. A5 widens the training data. One consequence:
Plato can only be played on 14x14 (section 3.2), so the head-to-head against it cannot happen before the map-size step
of A5. Until then the champion is the measurable target.

---

## 7. Risks, and simpler fallbacks

| Risk | Why it might happen | Fallback |
|---|---|---|
| **Compute** | AlphaStar used 12 agents for 44 days; TStarBot-X's scaled-down league (still 144 GPUs) converged to early rushes **[sourced]**. Exploiters dilute the main agent's samples, and we are already 2-3 orders of magnitude short of the champion's samples. | One main agent plus one exploiter, time-sliced; or exploiters only in short bursts when the main agent plateaus. kevinz917 reached the champion with plain self-play + past snapshots and about 7.7B samples, and Plato with 25.6B for about $1,500 **[sourced]**, so scale alone is a known route. |
| **Human data is too scarce** | About 1,000 positions a day from the live bot; the large public set is not cleared **[measured]**. | League prior: distil s11/champion, KL to recent snapshots, z from league openings (section 5.3). |
| **League complexity and bugs** | Coordinator state, freeze/reset rules and seat swapping add many silent failure modes (an exploiter that never freezes, a payoff table that counts games twice). | Build A0 first; unit-test the coordinator; log every sampling decision; compare against the plain PFSP league as a control. |
| **New network underperforms** | Attention and the factorised head add parameters and failure modes; kevinz917 found early transformers worse per dollar, a hybrid attention trunk 0.31 at 2.7x cost, and global pooling no better at 2-3x cost **[sourced]**. | Keep the scorer head and the plain ResNet; add one component at a time behind flags, each with an A/B. |
| **Off-policy instability** | Decoupled actors with long lag break PPO's assumptions; V-trace is new code. | Cap lag; keep synchronous PPO as the control; Unplugged found offline actor-critic stable only with a fixed behaviour value **[sourced]**. |
| **Search distillation collapses the policy** | Overestimated search values pull the policy onto a few actions **[sourced, Unplugged]**. | Search at play time only; distil with KL and small weight, or not at all. |
| **Overfitting to the champion or our league** | Win rate against one bot is not strength. | Held-out validation agents; minimum win rate; humans through the live bot. |
| **Shaping hacks** | Coaching terms can be gamed (high shaped return, low win rate); even potential-based shaping cost kevinz917 22 Elo **[sourced]**. | Potential-based form, annealed to zero, with a no-shaping control arm; judge only by win rate. |
| **Contract drift** | A new observation or action interface silently changes what old checkpoints see. | CLAUDE.md rule 5: new contract versions, CHANGELOG entries, golden traces for the native encoder. |
| **FFA collapse** | Multiplayer self-play can collapse into mutual peace **[sourced]**. | Keep FFA last; per-seat values; rank-based rewards; scripted aggressive opponents as fixed members. |

**The simplest version that still gets most of the gain [estimate].** If only three things can be done: (1) the A0
harness and A1 learner fixes, (2) one exploiter, (3) our own search value. These need no new network and no human data,
and they are the parts where the evidence (AlphaStar's league ablation, our f3 measurement, kevinz917's critic and
search results) is strongest.

---

## 8. References

**AlphaStar**

- DeepMind blog, "AlphaStar: Mastering the real-time strategy game StarCraft II" (Jan 2019):
  https://deepmind.google/blog/alphastar-mastering-the-real-time-strategy-game-starcraft-ii/
- DeepMind blog, "AlphaStar: Grandmaster level in StarCraft II using multi-agent reinforcement learning" (Oct 2019):
  https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/
- Vinyals et al., "Grandmaster level in StarCraft II using multi-agent reinforcement learning", Nature 575 (2019):
  https://www.nature.com/articles/s41586-019-1724-z ; unformatted preprint with Methods:
  https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf
- Supplementary "detailed-architecture.txt" (Nature pseudocode.zip), read from a public mirror:
  https://github.com/chengyu2/learning_alpha_star/blob/master/detailed-architecture.txt

**Methods AlphaStar builds on**

- Espeholt et al., "IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures" (V-trace),
  ICML 2018.
- Oh et al., "Self-Imitation Learning", ICML 2018.
- Heinrich, Lanctot and Silver, "Fictitious Self-Play in Extensive-Form Games", ICML 2015.
- Ng, Harada and Russell, "Policy invariance under reward transformations: theory and application to reward shaping",
  ICML 1999.

**Follow-up StarCraft work**

- Mathieu et al., "AlphaStar Unplugged: Large-Scale Offline Reinforcement Learning", arXiv:2308.03526 (2023).
- Han et al., "TStarBot-X: An Open-Sourced and Comprehensive Study for Efficient League Training in StarCraft II Full
  Game", arXiv:2011.13729.
- Huang et al., "A Robust and Opponent-Aware League Training Method for StarCraft II" (ROA-Star), NeurIPS 2023.
- Wang et al., "SCC: an efficient deep reinforcement learning agent mastering the game of StarCraft II", ICML 2021,
  arXiv:2012.13169.
- OpenDILab DI-star: https://github.com/opendilab/DI-star ; Liu et al., "An Introduction of mini-AlphaStar",
  arXiv:2104.06890.

**Polytopia AIs, engines and data**

- Perez-Liebana et al., "Tribes: A New Turn-Based Strategy Game for AI Research", AIIDE 2020:
  https://rdgain.github.io/assets/pdf/papers/perez2020tribes.pdf ; https://github.com/GAIGResearch/Tribes
- kevinz917/superhuman-polytopia-bot: https://github.com/kevinz917/superhuman-polytopia-bot ; blog
  https://thekevinz.com/blog/polytopia-bot
- bengreff/polytopia: https://github.com/bengreff/polytopia ; results https://github.com/bengreff/polytopia-ai
- Kenzim/polytopia-ai: https://github.com/Kenzim/polytopia-ai
- henry-LDR/polybot: https://github.com/henry-LDR/polybot
- polybots-engine: https://github.com/polybots-dev/polybots-engine
- PolyZero: https://www.polyzero.app/ (maker and method unverified)
- Built-in AI difficulty: https://steamcommunity.com/app/874390/discussions/0/4390400383727805950/ ;
  https://polytopia.fandom.com/wiki/Game_Modes
- Human ratings: https://polychampions.com/elo/ ; https://www.challengermode.com/polytopia/ranking?lang=en

**This repository**

- `docs/winter/speed-and-scaling-deepdive.md` (the companion speed report and its stages S0-S4)
- `docs/winter/search.md` (own search value and reply model), `docs/winter/human-games.md` (human data plan)
- `docs/winter/rust-plan.md`, `docs/winter/SUMMARY-2026-12-11.md`, `docs/kevinz-bot.md`
- `py_rl/cleanrl/cleanrl/spatial_agent.py`, `py_rl/cleanrl/cleanrl/ppo.py`, `pol_env/Tribes/py/polybots_env.py`,
  `pol_env/Tribes/py/combat_selfplay.py`, `pol_env/Tribes/py/environment_contract.py`
