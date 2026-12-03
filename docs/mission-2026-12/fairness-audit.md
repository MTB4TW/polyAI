# Fairness audit: f2 (tag mission-safe-f2, 35b4bc9)

Audit lenses: hidden-state, champion-value, data-leakage. A finding counts as confirmed only if it survived two independent verification votes.

## Verdict

f2 is fair under fog. It never reads the hidden state of the real game while it decides. Every real-game read goes through `world_sampler.OwnView`. Every `other_turn`, merge or critic read happens on sampled-world forks, and those forks are built only from our own view and memory. A guarded run of the real f2 command recorded zero hidden-state reads over 3 games, including 1160 lockstep replies. Two evaluation problems remain, and neither is a fog leak. (1) The reply model and half of the value score are the `champion_polybots` network itself. This is white-box knowledge of the opponent, and it inflates results against the argmax champion by roughly 6-12 pp. (2) f2's fog critic was trained on map seeds 101-600, so the "fresh DEV" replications on seeds 101-200 are not independent. The headline DEV seeds 1-100 and the held-out seeds 20000-29999 are clean.

## Confirmed findings

### C1. White-box opponent: the reply model and value mix are the champion's own weights (eval-bias, 2/2 lenses, 4/4 votes)
- **Evidence.** `--reply-model champion` builds `ChampionPolicy(sample=False)` (search_polybots.py:274, 654). `--champion-value mix` averages the fog critic with `ch_net = ChampionPolicy(load_params()).net` (search_champion_candidates.py:67-75, 105-126). `load_params` pins `CHAMPION_SHA256` (champion.py:103-129), and `champion_polybots` loads that same file (polybots_env.py:1091). The inputs are sampled worlds plus fresh memory, so no hidden state is read. The log figures fit an opponent-specific gain:
  - B0 -> B1: +6 vs argmax, +0.0 +-4.7 vs sample.
  - f1 -> f2: +6 +-3.7 vs argmax, about +1 vs sample over 200 games.
  - f2 vs B0: +13.5 +-3.3 vs argmax (7.5% -> 21%), +11.5 +-3.6 vs sample.
- **Unmeasured.** The world path never measures reply accuracy: `reply_checked = reply_matched = 0` in both f2 DEV episodes.jsonl files, because `expected` is set only in the true-fork `_plan`.
- **Impact.** f2's 21% vs `champion_polybots` (argmax) overstates its strength against that opponent by about 6-12 pp. It must not be compared directly with B0's 7.5%. The README's Leakage note admits the bias, but the win-rate tables do not repeat it.
- **Fix.** Put the caveat next to every number against the argmax champion. Lead with the results vs champion:sample, snapshot:B0 and rush. If time allows, add one opponent that shares no weights with the reply or value model, or run f2 with a non-champion reply model as an ablation.

### C2. Against champion:sample the bias is small; against rush and snapshot:B0 there is none (eval-bias, 2/2 votes)
- **Evidence.** The reply model is the argmax mode of the sample opponent and shares no RNG with it (`champion_k` = 0, so `ch_sample` is never reached). The mix adds about +1 vs sample over 200 games. Rank 5 (sampled replies) gave -5 +-5.2. f2 vs snapshot:B0 is +10 +-5 (73% vs 63%) with no shared weights, about the same size as its +11.5 vs sample.
- **Impact.** The +11.5 vs sample is mostly real. Any inflation is about 1-3 pp and cannot be separated from noise at 200 games.
- **Fix.** Report sample, snapshot and rush alongside the argmax champion, as the README advises. Label sample as "shares weights, low bias".

### C3. f2's critic `fog_critic_oumaji_s1.pt` was trained on seeds 101-600, which overlap the DEV replications on 101-200 (possible-leak, 2/2 votes)
- **Evidence.** polyai-value `~/value/fogdata` holds 3000 games on seeds 101-600 (vs champion, champion:sample and rush, both seats, map 1). They contain 198,104 positions, which matches the .json (179,321 train + 18,783 held out). `fog_critic.py collect` uses the same `ev.schedule` and `play_game` as evaluation, with the same reseeding, so seed s is the same game. Half of the collection games ((seed//2)%2==0) are exactly the argmax B0 games. fair_search_next.sh:4 itself says "critic data 101-600". Registry line 125 (value-04d, "fresh DEV seeds 101-150") and line 133 (search-60, f2 on 101-200 paired with plain B0) both use these seeds.
- **Impact.** On seeds 101-200, f2 scores positions with a critic that has already seen those maps. Plain B0 uses no critic, so the whole bias favours f2. It is probably small: the target is phi+V_priv rather than the game outcome, and held-out R2 is 0.966, close to the training fit. Even so, 101-200 is not an independent replication. Seeds 1-100 and 20000-29999 are clean.
- **Fix.** Relabel the 101-200 results as "critic-training seeds, diagnostic only" in the registry and log. If a fresh replication is needed, use DEV seeds outside 101-600 and 30000+, for example 601-700.

### C4. The shaped critic (the second critic in f2+ensemble) also contains seeds 101-600 (possible-leak, 2/2 votes)
- **Evidence.** `fog_critic_shaped.pt.json` lists data `~/value/all`: 7000 games, 1000 unique seeds, made of the old 3000 games on 101-600 plus 4000 games on 30000-30499. Seeds 101-150 are present as `old_*` files. fog_critic_v3 also includes the old 101-600 games. The registry (line 61) says "old 3000" without the seed range.
- **Impact.** value-04d decides on seeds 101-150 whether the ensemble enters the stack, and both of its arms use critics trained on those maps. Much of the bias cancels in the paired difference, but not all of it. The test is not clean. This does not affect the f2 deliverable or its 1-100 numbers.
- **Fix.** Rerun the value-04d gate on seeds not in 101-600, and record the old seed range in the registry.

### C5. The same white-box issue, raised by the data-leakage lens (eval-bias, 2/2 votes)
This duplicates C1 and is not seed leakage. The fairer measures are champion:sample (27%, +11.5), rush and snapshot:B0. The log flags it at 02:17 and 03:01.

## Refuted findings

- **`fog_critic.py collect` defaults to `--seeds 1-100` (the DEV seeds).** Refuted 2/2. No critic behind any reported number used this default: the original critic used 101-600 and the retrained ones used 30000+ explicitly. It is still a latent risk for future runs. Changing the default to 30000+ (tools/fog_critic.py lines 14 and 229) would remove it.

## Checked and found clean

- **Subclass guard.** `ChampionCandidateSearch` does not override `move_game`, so the real game is reached only through `OwnView`, which raises `LeakError` on `other_turn`, history, batch, slot, `reset_args` and `_fork`. `turns_ended` and `kills` are copies.
- **Forks.** All `other_turn`, merge and champion `detect` reads, the lockstep replies and the champion value head run on `self.sim` forks. Those forks are loaded from sampled-world checkpoints with random template seeds, never the map seed.
- **Unreachable paths.** The privileged critic branch, the true-state `_fork`, `oracle_truth`/`export_state` and `SearchDataWriter` cannot be reached with f2's flags. `--watch-moves` and `--champion-k` are off. Reply model `exact`, which reads the real opponent's memory, is refused under `--worlds`.
- **Reply model.** A new `ChampionSeat` with an empty Memory is built for every fork on every plan. It shares no state or RNG with the real opponent.
- **Champion memory.** It is built only from our own view and our own moves.
- **Replanning.** The check compares our real view with the world's predicted own view, and it uses our real legal moves.
- **Bookkeeping.** `WorldDiagnostics` and `play_game` read the truth only after the search has moved, and only for `diag_*` and city-count columns that the search never reads.
- **Guarded run.** A run of the exact f2 command, raising on any real-game hidden read while deciding, gave zero hits over 2 four-turn games and 1 full game (22 plans, 1160 replies). Harness: `scratchpad/guard/run_guard.py`.
- **Pairing.** All mission comparison folders use max_turns 20, map 1, seats 1 and 2, Oumaji, seed 42 and argmax. Games are keyed on (opponent, seed, seat, map), and champion:sample is reseeded per game with seed*2+seat. f1 and f2 configs differ only in the champion-value mix.
- **Seeds.** Held-out seeds 20000-29999 were never used for training or tuning. B0 was trained on seeds of 1,000,000 and up. All of f2's flags were chosen on seeds 1-100, which overlap no training data. f2 does not use the belief model.
- **Minor, no fairness effect.** At the max_turns cap, the champion value scores the opponent's sampled view using our own memory, which is a slight mis-specification. world_sampler's capital-position prior was calibrated on an unrecorded set of "200 map seeds". That is three coarse numbers, so the effect is negligible, but the seeds should be recorded.
- **Test gap.** The repo's leak test (`test_search_never_reads_the_true_game`) covers only the base class with stubs. Add a test for `ChampionCandidateSearch` with lockstep on, a stub fog critic and `--champion-value mix`.

## Implications for the final evaluation

1. **Held-out set.** The 20000-29999 set is clean for f2 and B0, so the final numbers can be reported as fair under fog.
2. **Argmax champion.** Report the result against the argmax champion with the caveat beside it: about 6-12 pp inflation from a white-box opponent model. Do not headline the 21% vs 7.5% (2.8x).
3. **Headline opponents.** Lead with champion:sample (low bias, about 1-3 pp), snapshot:B0 and rush (no shared weights).
4. **Seeds 101-200.** Do not cite them as a fresh or independent replication for any arm that uses a critic. That covers search-60 and the value-04d ensemble gate. Redo the gate on seeds outside 101-600 before the ensemble enters the stack.
5. **Labels.** Keep every number below 250 maps labelled as diagnostic. Leave the test pool alone unless a human asks for it.
