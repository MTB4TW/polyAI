# Architecture literature deep-dive for the any-tribe / any-size / N-seat league model

**Method note.** I did not use web search. Every literature citation and number below comes from my own knowledge (cutoff mid-2026), so treat it as INFERRED and check it against the paper before quoting it in a doc. Code claims marked VERIFIED are from files I read in `/Users/kevinlai/repos/polyAI/.worktrees/tribes12` (read-only; I edited nothing and ran nothing that touches rule data).

## 0. What our network is today (VERIFIED)

- **Fixed board size.** `BOARD_WIDTH = BOARD_HEIGHT = 11` at `py_rl/cleanrl/cleanrl/spatial_agent.py:18-19`. The constructor refuses any other observation shape at `spatial_agent.py:125-136`, and `ppo_ragged.py:846` imports the same constants.
- **Trunk.** A plain ResNet: 3x3 stem, then `blocks` × `ResBlock` (conv-relu-conv, add, relu) at `spatial_agent.py:46-60, 66-75`. The blocks have no normalisation and no global path.
- **Widths.** The default is 64 channels / 3 blocks (`spatial_agent.py:34`); the wide variant is 128 / 6 (`spatial_agent.py:35`).
- **One board summary.** `AdaptiveAvgPool2d(1)` → Linear → concatenated with a 64-dim scalar MLP → tanh fusion (`spatial_agent.py:76, 88, 149-161, 205-214`). There is exactly one global read-out, at the end of the trunk.
- **Critic.** A single scalar tanh MLP on the concatenated embedding (`spatial_agent.py:164-170`).
- **Composed action scorer.** Each legal action is scored from its type embedding, its 47 hand-made features, and the grid features gathered at its source and target tiles. Tile-less actions are zeroed (`spatial_agent.py:174-200, 250-275`). The gather turns normalised coordinates back into tiles with `(coords*(BOARD_WIDTH-1)).round()` (`spatial_agent.py:234-235`), so it is tied to 11x11.
- **Init and masking.** The scorer's last layer starts with std 0.01 (`spatial_agent.py:199`). Illegal actions are masked with `masked_fill(-1e8)` (`spatial_agent.py:275`).
- **League.** The league already has AlphaStar-style PFSP with 'squared' (1-x)^p, 'variance' x(1-x) and 'linear' weightings (`pol_env/Tribes/py/combat_selfplay.py:136`). The main-agent mix is SELF,PFSP,VERIFY (`combat_selfplay.py:42-51`; `ppo_ragged.py:148-182`). The p=2 default is at `combat_selfplay.py:21`.
- **Missing pieces.** There are no exploiters and no novelty term (INFERRED from grep: only main-agent branches appear).
- **Learning rate.** Optional linear `--anneal-lr` by step (`ppo_ragged.py:1530`) on top of Adam, eps 1e-5 (`ppo_ragged.py:874`).
- **Tribe-guess head.** The opponent-tribe guess head exists only on origin/main (`git show origin/main:py_rl/cleanrl/cleanrl/tribe_guess.py`, class `TribeGuessAux`, CHANGELOG 123).

## 1. Board-size-agnostic conv nets (INFERRED, literature)

**KataGo (Wu 2019, arXiv:1902.10565).**
- **Global-pooling bias structure.** Inside some residual blocks, a group of channels is pooled to a vector: the mean, a size-scaled mean (×(√area−14)/10), and the max. An FC layer turns that vector into per-channel biases, which are added to the remaining channels.
- **Placement.** The structure is used in a few blocks, about every third block in later nets, not in every block. The policy and value heads also pool globally.
- **Multiple sizes.** Training mixes boards from 7x7 to 19x19, all padded to 19x19 with an on-board mask. The mask zeroes off-board activations after every conv, and the mean divides by the number of on-board cells rather than 361.
- **Results.** The paper reports roughly a 50x cut in self-play compute to reach ELF/Leela-Zero strength. Much of the gain is credited to global pooling plus auxiliary ownership and score targets.

**Polygames (Cazenave et al. 2020, arXiv:2001.09832).**
- Fully convolutional nets with global pooling and no FC layers tied to board size.
- Nets trained on one board size transfer zero-shot or warm-start to larger boards (Hex, Havannah).
- Reported the first win against a top human at 19x19 Hex.
- **Lesson:** keep every spatial head per-cell or pooled, never flatten.

**AlphaZero / Leela Chess Zero.**
- AlphaZero (Silver et al. 2018) uses a fixed 19x19 or 8x8 board with a flatten policy head, so it does not transfer across sizes.
- Lc0 added Squeeze-Excitation: a global average pool feeding sigmoid channel gates plus a bias, in every block. That is functionally KataGo's global-pooling bias, applied everywhere.
- Lc0 later moved to transformers ("BT" nets, 2023+, with "smolgen" dynamic attention biases), which handle board-wide relations directly.

**Large-grid RTS-style games.**
- **Gridnet** (Han et al. 2020, ICML, "Grid-Wise Control"): an encoder-decoder conv net that emits a per-cell action map.
- **Gym-μRTS** (Huang et al. 2021, CoG): Gridnet plus invalid-action masking for microRTS; the paper reports it beat past competition bots.
- **Goodfriend 2024 (arXiv:2402.08112):** won the 2023 microRTS competition. It used "DoubleCone", a ResNet with an inner 4x-downsampled stack and upsample-and-skip, essentially a shallow U-Net, plus a deeper "squnet" for maps up to 64x64, with fine-tuning per map size.
- **Lux AI S1 winner, Toad Brigade (2021):** a fully convolutional ResNet of about 24 blocks with SE layers, padding 12–32 maps to 32x32 with masks, trained with IMPALA + UPGO + TD(λ).
- **Neural MMO baselines** (Suarez et al. 2019/2021): a local tile conv plus attention over entities.
- **Takeaway for 30x30.** A 3-block 3x3 trunk has a receptive field of 7 tiles, which cannot see across 30 tiles. Fixes, in rough order of evidence:
  1. A global path in each block (KataGo pooling-bias or SE). It is cheap and has the strongest board-game evidence.
  2. One or two downsample levels (U-Net / DoubleCone). Good RTS evidence.
  3. Dilation. Weaker evidence, and it produces gridding artefacts.
  4. Full attention over 900 tokens. Strongest expressivity, but expensive on CPU ragged rollouts.

## 2. Set encoders for variable opponents and units (INFERRED)

- **DeepSets** (Zaheer et al. 2017, NeurIPS): ρ(Σφ(x)) is a universal permutation-invariant form. Sum or mean pooling; max pooling also works.
- **Set Transformer** (Lee et al. 2019, ICML): self-attention blocks over the set (SAB, and the cheaper inducing-point ISAB), pooled by attention with learned seeds (PMA). It beats DeepSets when elements interact.
- **AlphaStar** (Vinyals et al. 2019, Nature):
  - The entity encoder is a transformer over up to 512 entities; its mean-pooled output feeds the core.
  - "Scatter connections" write entity embeddings back onto the spatial map.
  - The core is an LSTM.
- **OpenAI Five** (Berner et al. 2019, arXiv:1912.06680): per-unit embeddings, max-pooled by unit category, into a 4096-unit LSTM. It beat OG 2-0 and won 99.4% of about 7k public games.
- **Fit for us.** Opponents number 1–3, so a set encoder is cheap. A shared φ over per-opponent vectors (tribe one-hot, score, cities, stars and tech counts where visible, seat-relative index, alive flag), then mean+max pooling, gives a permutation-invariant summary. Keep the per-opponent embeddings as well, so a per-player value head can read them.
- **Units on the map.** Units are already planes. Scatter them via the spatial trunk; do not add a unit transformer.

## 3. League training (INFERRED)

**AlphaStar's league** (Vinyals et al. 2019, Nature; pseudocode in the supplement):
- **Composition.** 3 main agents, 3 main exploiters and 6 league exploiters, one set per race.
- **Main agents.** 35% self-play, 50% PFSP against all past players, 15% against forgotten players or exploiters. A snapshot is added every 2e9 steps, and main agents are never reset.
- **Main exploiters.** Play the current main agents. When their win rate against the current mains is below about 0.1–0.2, they fall back to PFSP-var against the mains' history. Each is snapshotted and reset to the supervised parameters when it reaches 70% against the mains, or after 4e9 steps.
- **League exploiters.** PFSP against the whole league. Snapshotted at 70% or after 2e9 steps; reset with probability 0.25 after each snapshot.
- **PFSP weightings.** f_hard(x) = (1−x)^2 focuses on opponents we lose to; f_var(x) = x(1−x) focuses on even matches.
- **Ablations (Fig. 3).** The full league gave the most robust agent, measured by the Elo of the least-exploitable strategy. Removing exploiters left blind spots.

**OpenAI Five.**
- 80% of games against the latest self and 20% against past versions, sampled by a softmax over a per-opponent "quality" score that drops when the learner beats that opponent.
- A new opponent snapshot was added about every 10 iterations.
- **Mapping to our code:** VERIFY ≈ past opponents and PFSP ≈ AlphaStar main-agent PFSP. Exploiter roles are not implemented.

## 4. Diversity (INFERRED)

- **Novelty search** (Lehman & Stanley 2011): reward is the distance to the k-nearest neighbours in behaviour space.
- **Quality-diversity / MAP-Elites** (Mouret & Clune 2015): keep an archive of elites, one per behaviour-descriptor cell.
- **AlphaStar's z.** The policy is conditioned on a statistic z taken from human replays: the first 20 constructed units and buildings plus cumulative counts. A pseudo-reward (edit distance or Hamming distance to z) is switched on at random, and z is a large source of strategic diversity.
  - **Our analogue:** z = an opening tech sequence plus counts of roads, giants and cities taken by turn N. Condition the main agent on z (or on z=0 for "free") and reward matching it.
- **DvD** (Parker-Holder et al. 2020, NeurIPS): the log-determinant of a kernel matrix over behaviour embeddings of a population, with adaptive weighting.
- **Diversity in PSRO.**
  - PSRO: Lanctot 2017.
  - Rectified-Nash PSRO: Balduzzi 2019, "Open-ended learning in symmetric zero-sum games".
  - DPP-PSRO: Perez-Nieves et al. 2021, ICML, "Modelling behavioural diversity…".
  - Unifying behavioural and response diversity: Liu et al. 2021, NeurIPS. Response-diversity measures the new agent's payoff vector against the population.
- **Recommendation for the novelty reward of the league exploiter.**
  - Descriptor: a low-dimensional behaviour vector per game, such as the first-6-tech order embedding, the turn of the first attack, and unit-mix fractions.
  - Reward: the episode-end kNN distance against an archive of league-snapshot descriptors, added only for the league exploiter.
  - Gate: apply it only to games the exploiter wins, or multiply by the win indicator, so novelty cannot pay for losing (a known QD failure mode).

## 5. Learning rate and warm-starting (INFERRED)

**Constant vs anneal.**
- Self-play is non-stationary. AlphaStar, OpenAI Five and KataGo all used roughly constant learning rates with occasional manual drops, not anneal-to-zero. Five ran for months at a constant rate with batch-size and learning-rate step changes.
- Linear annealing to 0 (our `--anneal-lr`, `ppo_ragged.py:1530`) suits fixed-length runs but freezes the learner as the league moves.
- Plasticity-loss work supports keeping a floor, or periodic shrink-and-perturb:
  - Dohare et al. 2024, Nature, "Loss of plasticity".
  - Nikishin et al. 2022, primacy bias / resets.
  - Ash & Adams 2020, shrink-and-perturb.
- **Recommendation:** constant learning rate, or cosine to about 0.3× the peak, never to 0.

**Function-preserving growth.**
- **Net2Net** (Chen, Goodfellow & Shlens 2016, ICLR): wider or deeper nets that compute the same function as the original.
- **OpenAI Five's "surgery"** used the same idea for every architecture or observation change across 10 months.

**Zero-init residual branches.**
- Goyal et al. 2017: zero γ in the last batch-norm of each block.
- Fixup (Zhang et al. 2019, ICLR): zero-init the last layer of each branch and rescale the others.
- SkipInit (De & Smith 2020) and ReZero (Bachlechner et al. 2020): a learned scalar α=0 on each branch.
- A new block or new input channel initialised this way leaves the econ11 output unchanged at step 0.
- **Separate learning rate for new parameters.** Discriminative fine-tuning (Howard & Ruder 2018, ULMFiT) is standard. Use about 3–10× the base rate on new parameters for the first few hundred updates, or freeze the old ones briefly. Watch KL against econ11 so the warm start's competence is not lost.

## 6. Large and variable legal-action sets (INFERRED)

- **Pointer networks** (Vinyals et al. 2015) score each candidate against a query. Our composed scorer is already a pointer-style scorer: it concatenates rather than taking a dot product (`spatial_agent.py:250-275`, VERIFIED).
- **AlphaStar's autoregressive heads.** Action type → delay → queued → selected units (pointer) → target unit (pointer) or target location (deconv map), each step conditioned on the earlier choices.
- **Honor of Kings** (Ye et al. 2020, AAAI): a multi-label head with target attention, plus dual-clip PPO.
- **Invalid-action masking** (Huang & Ontañón 2022, FLAIRS): masking logits is a valid policy gradient and scales far better than penalties. That is what we do (`spatial_agent.py:275`, VERIFIED).
- **Chunked scoring.** Wolpertinger (Dulac-Arnold et al. 2015) does kNN over action embeddings; chunking simply scores in blocks for memory. With 30x30 maps, legal counts will exceed our 512 cap (commit 34d75f63 widened positions over 512).
- **Gridnet** emits per-cell maps, which is natural for a 30x30 grid but wasteful when only a few dozen units can act.

## 7. Concrete recommendation for our network (INFERRED design; anchored on VERIFIED code)

**1. Trunk.**
- Pad to 30x30 with a mask channel; every conv output is multiplied by the mask.
- Use about 8 residual blocks at 96–128 channels.
- Give every block a KataGo-style global-pooling bias: masked mean, size-scaled mean and max over about 1/4 of the channels → FC → biases.
- Why every block rather than one board summary: the current single pool (`spatial_agent.py:76, 88`) can only influence the heads. Lc0's SE-in-every-block is cheap (≈1% FLOPs), and on 30x30 the 3x3 receptive field cannot carry information across the board otherwise.
- Warm start: zero-init each new FC so econ11's function is preserved.

**2. U-Net depth.**
- One downsample level (stride-2 to 15x15, 2–3 blocks, upsample + skip), DoubleCone-style. Add it only if the 30x30 diagnostics show long-range failures after the pooling biases.
- Skip dilation; pooling bias plus one cone covers range more cheaply than attention on CPU.

**3. Pooling choice.** Masked mean, plus the size-scaled mean, plus max, all KataGo-style. Plain `AdaptiveAvgPool2d` counts padding, so it must be replaced.

**4. Opponent encoder.**
- A DeepSets φ over 1–3 opponent vectors, including the tribe one-hot from origin/main CHANGELOG 112 inputs, seat index relative to us, and alive flag.
- Mean+max pool into the fusion; keep the per-opponent embeddings for the value head.
- Port the tribe-guess auxiliary loss (origin/main `tribe_guess.py`) as a head on the per-opponent embedding.
- A Set Transformer is unnecessary at N ≤ 3.

**5. Action scoring.**
- Keep the composed pointer-style scorer (`spatial_agent.py:174-200`).
- Fix the coordinate gather to use absolute integer tile indices; it currently scales by BOARD_WIDTH−1 (`spatial_agent.py:235`).
- Score in chunks of 512 to remove the cap.
- Add a factorised option for unit actions: first pick the unit (pointer), then score that unit's targets. This is AlphaStar-lite, and it cuts scorer cost on 30x30 boards where each unit has many moves.

**6. Value head for N players.**
- Replace the scalar tanh critic (`spatial_agent.py:164-170`) with a per-seat head. A softmax over seats gives each player's win probability; optionally add a placement distribution. This follows the per-player value vectors of Petosa & Balch 2019 (Multiplayer AlphaZero) and Anthony et al. 2020 (Diplomacy, per-power share of supply centres).
- The PPO baseline is our seat's entry, mapped to a [−1, 1] return.
- Add KataGo-style auxiliary targets: per-tile ownership at game end and a final-score distribution. These densify the learning signal on large maps.

**7. League and optimiser.**
- Add a main exploiter (reset to econ11 when it reaches 70% against main or at a step cap) and a league exploiter (PFSP over the whole league, novelty reward gated by wins, reset with 25% probability).
- Main agent: keep SELF/PFSP/VERIFY (`combat_selfplay.py:42-51`), with 'variance' weighting for the exploiter fallback.
- Use a constant learning rate with a floor instead of anneal-to-0, and give new parameters a higher learning rate with a KL watch against econ11.