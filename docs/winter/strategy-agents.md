# DeepNash, game-theoretic agents, hierarchical RL and LLM agents: what is worth PolyAI's time

Researched 12-13 Dec 2026 from public sources. One pass researched each topic, a second wrote the synthesis, and a
third independently re-opened the sources and checked the numbers. Its corrections are folded in below.

Tags: **[F]** fact from a source we opened, **[I]** our inference, **[M]** PolyAI measurement. All PolyAI numbers
are polybots diagnostics (80-200 games on dev seeds), not canonical results.

The Science author-token link (science.org/stoken/author-tokens/ST-887/full) returned HTTP 403. The DeepNash
details come from the arXiv full text, the DeepMind blog and the last OpenSpiel R-NaD source.

## Bottom line

1. **Game-theoretic league and search methods are the most useful.** They fit what we already have: a league and
   f3, the determinized turn search.
2. **DeepNash/R-NaD: borrow two pieces, do not port it.** Take the anchor-KL stabilizer, and take action pruning
   only where moves are sampled.
3. **Hierarchical RL only in a soft form.** That means a turn-plan code fed to the existing actor, and plans used as
   f3 branches.
4. **LLMs offline only.** Use them for scripted league opponents, coaching, labelling and infrastructure. Every strong
   LLM game system relies on search or expert data, or keeps the LLM out of move choice.

## DeepNash (Stratego)

**Method [F].** R-NaD (Regularised Nash Dynamics) repeats three steps:
1. **Reward transformation.** Each player's reward becomes
   r_i − η·log(π_i/π_reg,i) + η·log(π_−i/π_reg,−i), with η = 0.2.
2. **Dynamics.** Learning runs on the transformed game until it reaches a fixed point.
3. **Update.** The fixed point becomes the next regularization policy.

In the tabular, monotone setting this converges to a Nash equilibrium instead of cycling. The deep agent has no such
guarantee and no exploitability measurement.

Deep version:
- Policy updates use NeuRD (Neural Replicator Dynamics), which pushes logits directly by advantage, with no π
  weighting. Values use two-player v-trace.
- The torso is a U-Net. It has deployment, select and move heads and one value head.
- There is no search and no belief model.

**Fine-tuning and test time [F].** During training the policy is thresholded at ε = 0.03 and discretized into 32
probability quanta for value estimates. At test time, low-probability actions are dropped and the rest renormalized,
so rare blunders do not accumulate over long games.

**Results [F].**
- Against humans: 84% (42/50) in ranked Gravon games, 3rd on both the 2022 ranking (1799) and the all-time ranking
  (1778).
- Against 8 Stratego bots: 97.1-100%.
- Compute: 768 TPU learner nodes plus 256 actor nodes, up to 7.21M learner steps of 768 full games each.

**Caveats [F].**
- From the Ataraxos paper: Gravon had only 25 ranked players in 2022, and DeepMind says the DeepNash code no longer
  works. Ataraxos estimates DeepNash cost $3-4.5M.
- OpenSpiel deleted R-NaD in 2025 (commit e165bbdd). The last copy is linked below.

**Successor: Ataraxos [F].** Superhuman Stratego for under $8k: 16 H100s for about a week, plus 4 H100s for 4 days.
- It beat Pim Niemeijer 15-1-4 and went 38-2 in a World Championship demo.
- Training is PPO-style self-play with a reverse KL toward a simple "magnet" policy and toward the data-collection
  policy.
- A CUDA simulator does about 10M state updates per second.
- At test time it searches, sampling hidden states from a 57M-parameter belief network:

  | Setting | Elo |
  |---|---|
  | No search | 2095 |
  | Search | 2218 |
  | Search without the KL to the move network | 1733 |

**NashPG [F].** PPO plus α·KL to a reference policy that resets every K updates, about 20 lines of code. It beat
R-NaD in Liar's Dice (+0.163 ± 0.041).

**What transfers [I].**
- **The anchor KL.** Use it as a PPO stabilizer next to the run-D fixes.
- **Action pruning, only where moves are sampled.** An example is f3's candidate sampling. Our live and evaluation bot
  plays argmax (`tools/real_game_bot.py`, `deterministic = True`), so pruning does nothing there.
- **Search that stays close to the policy.** Ataraxos shows search can hurt badly without it. f3 already gains about
  +26 points with a hard argmax, so softening it is a hypothesis to test, not a known fix.

**What does not transfer [I].**
- The equilibrium objective. We are judged on win rate against named opponents.
- Identity bluffing. Polytopia's fog hides positions, not piece types.
- The "no search" stance, which Ataraxos and f3 have both overtaken.
- The compute.

## Game-theoretic and generalist agents

**Evidence [F].**
- **Head-to-head strength is not unexploitability.** In Go, the agent that was +207 Elo head-to-head was the more
  exploitable one: a learned best response won about 40% against it, against about 20% for the weaker agent (ISMCTS-BR).
- **NeuPL.** An 8-policy population in one conditional network exploits equal-size PSRO populations trained with twice
  the gradient steps.
- **Pipeline PSRO.** 71% average against Barrage Stratego bots.
- **Spinning tops.** Non-transitive cycles are widest at middling skill.
- **AlphaStar league.** 3 main agents, 3 main exploiters and 6 league exploiters, almost 900 players over training,
  above 99.8% of human players.
- **Student of Games and ReBeL.** Strong in poker (ReBeL +165 ± 69 mbb against a human pro), but both need every hidden
  state of a public state enumerated. Their authors call that intractable when players share little knowledge.
- **Generalist agents (Gato, SIMA).** They trade strength for breadth. What helps us is generality *within*
  Polytopia: one conditional network across tribes, maps and plans.

**What transfers [I].**
- **Robust f3.** Reply with several opponent models (champion, self, a league snapshot, a scripted rusher), the
  Pluribus idea.
- **A learned belief model for f3's world sampler,** as in Ataraxos, or an enemy-under-fog head as in the Lux S3
  solution.
- **Distil f3 into the policy** (expert iteration).
- **Nash or max-entropy-Nash weights** over the frozen league.
- **Freeze exploiters into the league.**

A correction from the check: f3 is not shown to fail against a wrong opponent model. Against the argmax champion it
adds about +26 points (allfeat 1M, 200 games, paired). Against the sampling champion it adds about +12 (1M+f3 41.1%
against 1M 28.9%, 90 games, not paired), so its gain shrinks. The non-significant +3.3 ± 7.3 is 1M+f3 against B0+f3,
not f3's own gain.

## Hierarchical RL

**Evidence [F].**
- **Nachum et al. 2019.** Most of the benefit of hierarchy is better exploration, not the structure itself.
- **AlphaStar.** One network per race, conditioned on a strategy code z. The repo doc's Elo figure for z is
  unverified here.
- **TStarBot.** A learned controller choosing among 165 hand-coded macro actions (TStarBot1) beat a fully hand-coded
  hierarchy (TStarBot2). The useful thing is macro abstraction under a learned selector, not "flat beats hierarchical".
  Humans beat both.
- **microRTS, 2026 preprint.** The best direct test of a learned manager: a command-conditioned PPO executor plus a
  bandit manager beat matched flat PPO, going 0.01 → 0.34 against the 2023 winner. But:
  - it covers one map, with one run per arm;
  - only the economy and unit-mix commands changed behaviour;
  - a fixed command per opponent did as well as the adaptive manager.

  So the gain came from conditioned training.
- **Polytopia.** kevinz917 diagnosed "the gap is macro play" but found that strategy shaping hurt. Our shaping run
  (run D) did nothing for diversity, giants or roads, and an exposure penalty made the bot passive [M].

**What transfers [I].**
- One network conditioned on a small turn-plan code (target city, spend mode, push or hold), labelled in hindsight.
- Auxiliary strategy heads first.
- Plans as f3 candidates, so the candidates differ in strategy.

**What does not transfer [I].**
- The long-horizon credit argument. Games are 20-34 turns.
- Macro-actions to shrink the action space. We score at most about 500 legal actions.
- A second coupled learner on a PPO setup that is already unstable.

## LLM-driven strategic agents

**Evidence [F].**
- **polytopia-llm-bench.** Replicas of the built-in Normal AI (not the retail client), 14x14 and 16x16 maps,
  900 s per turn, with a simulate tool. Some frontier models went 12/12; Fable 5.2 went 9-12 of 12, and Claude Opus 5.5
  went only 3-5 of 12 in matched reruns. Beating the built-in AI is a low bar: dgaddes' RL bot reports 48-0 against
  Crazy.
- **Vox Deorum** (Civilization V, LLM as strategist, 2,327 games). No significant difference from the built-in AI
  (−2.65 points, p = 0.18). Only open models were tested, at about $0.86 per game.
- **An LLM choosing RL skills.** It beat flat RL 67% to 19%, but tied a hand-written behaviour tree (46.4% against
  51.5%). The flat baseline was weak.
- **TextStarCraft II.** GPT-4-Turbo won 12/20 against the level-5 AI, with large swings depending on the prompt.
- **CICERO** (seen in results only). Strategy came from piKL search plus RL anchored on human data. Dialogue
  conditioned its predictions of the other players. The games were 5-minute blitz.
- **kevinz917** [repo]. A 4B thinking model won 2/30 against a scripted bot; after expert fine-tuning, 18/30.

**Verdict [I].** Turn-based play makes LLMs *usable*: there are no latency losses. It does not make them *strong*.
Cost is not what rules out per-move play, since a small model would cost under $1 per game. Strength is.

**Good uses:**
- writing varied scripted league opponents;
- post-game coaching;
- offline plan labels;
- infrastructure and simulator speed work.

## Plan

Every item is measured as a paired comparison against the champion, labelled a polybots diagnostic, not canonical.
An 80-game paired diagnostic has a standard error of about 4-7 points, so gains under about 5 points cannot be
detected at 80-160 games. Judge those items on stability or robustness, or run many more games. Any training-loop or
observation change needs a CHANGELOG entry, and a contract bump if checkpoints see something different.

1. **Exploitability probe.**
   - Train an exploiter against frozen s11 for 500k-1M steps, 2 seeds, by retargeting `cluster/kevinz_exploiter.sh`.
     Cost: about a day per seed.
   - If it wins above 70%, freeze it into the league at about 15% (AlphaStar style).
   - This decides whether the robustness work matters. Lesson from kevinz917's arm-c: training against one frozen
     partner can look great (57-39) and still lose to the real thing (4% against the champion).
2. **PPO stability.**
   - The run-D fixes: refresh the anchor under async update, check the KL stop per minibatch, roll back bad updates,
     and carry the critic and optimizer into continuations.
   - Plus an anchor KL (NashPG style).
   - Judge on surviving past run D's failure point. Keep the resume-state hypothesis separate: run D collapsed right
     after a crash and resume.
3. **Our own robust search.**
   - Put our fog-view value head into f3.
   - Reply with several opponent models.
   - Optionally use a learned belief model for the world sampler.
4. **Distil f3 into the policy.** Log f3 turns from about 2,000 league games and feed them through the existing BC/KL
   term (CHANGELOG 128).
5. **Faster search.** Try sequential halving over f3's existing candidates. Treat sampling the root without replacement
   (Gumbel) as a separate, risky arm: kevinz917 measured −413 Elo for a distinct-first-action Gumbel root.
6. **League diversity.** Nash-weighted opponent sampling over a round-robin of about 10 players, plus 3-5 LLM-written
   scripted styles and the replay-derived styles from [arena-bots.md](arena-bots.md).
7. **Engine throughput.** Fast simulation is what made Ataraxos cheap, and it limits every item above.
8. **Later: the turn-plan code (soft HRL).**
   - First, auxiliary heads and a controllability test: does switching the plan change the moves?
   - Then plans as f3 branches.
   - It pairs with the longer-games contract bump.

**Not recommended now:**
- a full R-NaD port;
- ReBeL or Student of Games;
- FeUdal or HIRO two-network systems;
- an LLM in the training loop or choosing every move;
- a MuZero learned model (we already have an exact simulator).

## Links

DeepNash and successors:
- [DeepNash abstract](https://arxiv.org/abs/2206.15378) and [full text (ar5iv)](https://ar5iv.labs.arxiv.org/html/2206.15378)
- [DeepMind DeepNash blog](https://deepmind.google/blog/mastering-stratego-the-classic-game-of-imperfect-information/)
- [Last OpenSpiel R-NaD code (Apache-2.0)](https://raw.githubusercontent.com/google-deepmind/open_spiel/b5bf06573ed0b50142d6279dc85702cc807ab0d2/open_spiel/python/algorithms/rnad/rnad.py)
- [Ataraxos](https://arxiv.org/html/2511.07312v1)
- [NashPG](https://arxiv.org/html/2510.18183v3)

Game-theoretic agents:
- [Student of Games](https://arxiv.org/abs/2112.03178)
- [ReBeL](https://arxiv.org/abs/2007.13544)
- [Pipeline PSRO](https://arxiv.org/abs/2006.08555)
- [NeuPL](https://arxiv.org/abs/2202.07415)
- [NFSP](https://arxiv.org/abs/1603.01121)
- [Approximate exploitability (ISMCTS-BR)](https://arxiv.org/abs/2004.09677)
- [Spinning tops](https://arxiv.org/abs/2004.09468)
- [AlphaStar notes](https://github.com/nicholaschenai/ai-games/blob/main/papers/alphastar-final.md)
- [OpenAI Five](https://arxiv.org/abs/1912.06680)

Hierarchical RL:
- [Why hierarchy works (Nachum et al.)](https://arxiv.org/abs/1909.10618)
- [TStarBots](https://arxiv.org/html/1809.07193v3)
- [Hierarchical RL for StarCraft II (Pang et al.)](https://arxiv.org/abs/1809.09095)
- [Command-conditioned RL in microRTS](https://arxiv.org/html/2610.11663)
- [FeUdal Networks](https://arxiv.org/abs/1703.01161)
- [Option-critic](https://arxiv.org/abs/1609.05140)
- [Lux S1 winner](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021)
- [Lux S3 solution](https://github.com/tonykozlovsky/lux-ai3-pub)

LLM agents:
- [CivRealm](https://arxiv.org/html/2401.10568v1)
- [Vox Deorum](https://arxiv.org/html/2512.18564v2)
- [LLM choosing RL skills](https://arxiv.org/html/2606.20014v3)
- [TextStarCraft II](https://arxiv.org/html/2312.11865v3)
- [polytopia-llm-bench](https://github.com/JackYBT/polytopia-llm-bench)
- [polytopia-bench](https://github.com/chaber15/polytopia-bench)
