# Mission audit: current system and ranked opportunities

Shared audit for the 24-hour Polytopia mission, combining five independent read-only audits (training, interface, engine, search, results). Code references are to the worktree `/Users/devin/repos/polyAI/.claude/worktrees/world-search-467a10` (branch `claude/world-search-467a10`).

**Every number below is a polybots diagnostic, not a canonical result.** Most rows are 100 games, which gives an SE of about ±4.5 points. Every search agent's win rate against `champion_polybots` is inflated because the search uses the same champion weights as its reply model (leakage). The target is kevinz917's champion. The kevinz-engine rows use 30 turns; the polybots rows use 20.

## Summary

- **Plain policy B0** (`oumaji_s1`, `model_checkpoint_6832896`, `spatial_resnet_composed`, about 332k parameters) scores 7.5% against the argmax champion, 18% against champion:sample and 98% against rush (200/100/200 games).
- **How B0 wins and loses.** Every win is an early capital rush (median turn 8, none after turn 14). In losses B0 holds 1.8 cities to the enemy's 4.7 and kills 4.0 units to their 17.6. The overall kill ratio is 0.25.
- **PPO has not helped against the champion.**
  - rl-run2 (champion-heavy) turned passive: rush fell to 67.5% with 31.5% timeouts.
  - The 2M champion fine-tune lost 1.5 points against the champion and 5.5 against rush.
  - The exploiter won 0 of 5,612 games.
  - rl-00 (champion in 10% of games) is at 4.0M of 6.55M steps.
- **The reward encourages stalling.** Loss is -15 and timeout -10, against a win of +60 plus an early bonus. The dense phi and event shaping (capital_hold, embassy 5) carry most of the signal when only about 7% of games are won.
- **Search is the only lever that has worked.**
  - Fair search on true forks: 29% (K32) and 32% (K64). These are PARTLY ORACLE.
  - Oracle search scored after the reply: 26/36/40% at K8/32/64.
  - Fully fair world search (B1, 4 worlds): 13%, only +6 ± 4.0 over plain. It wrecks 5 of the plain policy's 7 wins.
- **The search is slow.** B1 takes about 57 s per game when run alone. The champion reply is 71% of that time, run sequentially at batch 1. Replans double the planning work (2.2 plans per turn).
- **Distillation has stalled at 9%.** d332k_sp and dwide_sp both reach 9% against the kevinz champion, and d332k_sp drops to 3% against the polybots champion. Expert iteration round 1 did not improve agreement with the search (64.8 → 63.4%).
- **Gaps in the observation and actions.**
  - B0 sees no unit HP or status, no attack-outcome features, no fog memory and no enemy economy.
  - Wrapper rules are still on.
  - 5.5% of the champion's probability mass is on moves we cannot express (10-13% on the positions the student visits).
- **Throughput is limited by Python, not the engine.** Encoding takes 35% of the time, policy forward at batch 1 23%, the champion's numpy net 19%, and the engine 1.6%.
- **Infrastructure.** The search needs the patched engine wheel with `export_state`/`import_state`. `local/polybots/rules.json` does not exist (the adapter's ids match rules 124). The evaluator has no shard option.

## Ranked opportunities

Ranked by expected gain in win rate against kevinz917's champion per wall-clock hour. Gains are the auditors' estimates, discounted where the evidence is thin. Ideas without measured evidence are ranked lower.

| Rank | Idea | Evidence | Expected gain | Hours | Owner |
|---:|---|---|---|---|---|
| 1 | **Make a timeout cost as much as a loss in the next PPO launch.** Set `POLYVISION_COMBAT_REWARD_TIMEOUT` to -15 or -20 and terminal_potential to 0.25 or less. In the same launch, use `NUM_STEPS` 256 with 4 epochs on the CPU VMs and log approx_kl and the early-stop epoch. | rl-run2 had 31.5% rush timeouts and went 23W/27L/50T against `oumaji_s1`. B0 times out in 14% of champion games and 52% against champion:sample. The batch change has no evidence beyond the sample count (about 3k per update). | +2-6 vs champion; mainly stops the passivity and rush regression | 0.3 + run | H3 |
| 2 | **Champion as the proposal policy for our own candidates.** First run a 50-seed diagnostic of the champion playing our Oumaji seat, then sample part of the K candidates from the champion and select with the critic. | The champion's per-level softmax is exposed and it is tribe-agnostic at inference. It beats B0 by a wide margin (B0 wins 7%). Risk: it was trained on Bardur under rules 123, so the transfer is untested. | 0 to +15; the diagnostic decides in under an hour | 0.5 diagnostic, 2-3 | NEW |
| 3 | **Fix world aggregation in the fair-world search.** Abort or score a world as missing on the first unmatched move, remove duplicate candidates, score by the 25th percentile or mean minus λ·std, and keep the argmax turn unless most worlds agree it is worse. | 31,950 world-replay skips; W→L on 5 of the plain policy's 7 wins; 74% losses against 78.5% for plain; a 16-point gap to true forks. | +3-6 (B1 13% → 16-19%) | 2-4 | H2 |
| 4 | **Use champion:sample as the main scripted opponent, with argmax at 10-15%.** This needs a temperature env var or a second scripted slot. | 18% vs 7% means about 2.5x more wins to learn from. Demoted because training directly against the champion has failed three times so far. | +2-5 | 1-2 + run | H3 |
| 5 | **Replan only on decision-relevant view differences**, and spend the freed compute on 8 worlds. | 1,592 view replans out of 3,210 plans (2.2 per turn). | about 40% less compute; +1-3 through more worlds | 1 | H2 |
| 6 | **Convert won positions at the end of the game.** Add a search bonus for capture or score when 3 or fewer turns are left, or a reward on city lead at turn 20. | 14 of 23 fair K32 timeouts and 13 of 28 plain timeouts are city leads with no win. Against champion:sample, though, we lead in only 10 of 50 timeouts, so the gain is smaller there. | +2-5 | 2-4 | NEW (touches H3 reward) |
| 7 | **Batch the reply and the candidate forward passes across the K*N forks**, which would allow K64 with N=8. | The reply is 71% of search time at batch 1. Fair K32 → K64 gained only +3 (noise-level); the oracle after-reply trend is 36 → 40. | +2-5 | 4-6 | H2 |
| 8 | **Train the fog critic on post-reply positions and check its scale** against the win 30 / loss -10 sentinels. | The search scores post-reply positions, but the critic was trained on turn starts. The after-reply value is what scales with K (26 → 40). The fog critic is otherwise free (30% vs 29% with the exact reply). | +3-6 for every search agent | 4-8 | H4 |
| 9 | **Turn on unit status (HP, veteran and move/attack planes) and the attack-outcome action features**, then fine-tune. | Not measured. The case is that B0 cannot see enemy HP, and the 0.25 kill ratio fits that. The machinery exists (`register_env.py:6616`, `:6643`). Needs a contract bump. | +2-6 (estimate only) | 1 + 4-8 fine-tune | H3 / H1 |
| 10 | **Turn wrapper rules off, turn extra actions on (MAKE_VETERAN, BURN_FOREST, DESTROY, DISBAND, BUILD_ROAD) and fix the ClearForest translation.** | 5.5% of the champion's mass is inexpressible (10-13% on positions the student visits); ClearForest alone is 2.0%. village_* rules also restrict the search's candidate moves. Needs a new catalog fingerprint and retraining. | +1-4 (H1); widens H2's action set | 3-5 + retrain | H1 / H2 |

**Below the line** (enablers, or not enough evidence):
- Vectorise the legal-action features and `_dict_to_array`: encoding is 35% of time, which gives about 1.5x throughput. H2/H3, 3-5 h.
- Shard the evaluator by seed. NEW, 1 h, wall-clock only.
- Speed up the champion port in torch: about 2x per reply. H1/H2, 2-3 h.
- Learned sampler prior for capital and hidden units: today only 37% of hidden units are sampled within one tile and the capital is right in 65% of worlds. H2/H4, 4-6 h.
- Python-side fog memory. NEW, 4-6 h + retrain.
- Enemy scalars (critic first). NEW/H4, 2 h + retrain.
- Wide trunk. H1/H4, unproven: dwide_sp equalled d332k_sp at 9%.
- Distil the per-candidate score softmax. H1, uncertain.
- Sparse reward for champion games. H3, unclear.
- Start PPO from the H1 student. Free if H1 beats B0, but that is a dependency, not an idea of its own.

**Not worth doing:** optimising the Rust engine or Py4J (under 2% of time together).

**Owner gaps.** Nobody owns these yet:
- rank 2 (champion as proposal policy)
- rank 6 (endgame conversion)
- the evaluator sharding
- fog memory
- enemy scalars

---

## 1. Training (PPO)

### Facts
- **Launcher.** `cluster/cloud/train.sh:119-138` execs `ppo.py`. The env files are sourced in this order: `RECIPE=cluster/cloud/recipes/champion_polybots.env`, then `combat_selfplay_v2.env`, then `combat_cap_all_v2.env`, then `combat_cap_all.env`.
- **Hyperparameters.**
  - gamma 0.99 with `--gamma-per-turn`; gae_lambda 0.95, clip 0.2, no value clipping, vf_coef 0.5, max_grad_norm 0.5, normalised advantages (`ppo.py:164-194`).
  - 8 epochs; `--num-steps` 128; minibatch 512 (`train.sh:68-82`).
  - Envs: nproc-2 on GPU machines and nproc*3/4 on CPU (24 envs on 32 cores, which gives 6 minibatches and about 3k samples per update).
  - Warm start: lr 2.5e-4, target-kl 0.02, ent 0.01. From scratch: lr 5e-4, target-kl 0.03, ent 0.02 (`train.sh:107-111`).
  - fp32, async update, trimmed legal padding, privileged observations in shared memory. Network `spatial_resnet_composed`, `legal_features` actor, 512 legal actions.
- **Critic and resume.**
  - The privileged critic is always on (`train.sh:135`).
  - Critic warm-up is 500k steps with the policy frozen if `INIT_FROM` has no `.privileged_critic.pt` next to it, otherwise 0. `CRITIC_WARMUP` overrides it (`train.sh:99-105`).
  - Resume (`train.sh:90-95`) restores the full state from `*.resume.pt`. `--init-from` is stripped on a resume (`:63-64`).
  - League snapshots are saved every `LEAGUE_SNAPSHOT_EVERY` (default 100k).
- **Reward** (outcome in `polybots_env.py:686-713`, phi in `register_env.py:5719-5746`).
  - Outcome: win +60; early_win 60*(1-t/20); loss -15; timeout -10; turn_penalty 0.25 per turn; terminal_potential 0.5.
  - Phi (mine minus theirs): city 1, score 1/1000, kill 0.25, unit 0.1, unit_value 0.05, giant 0.5, tile 0.05, road 0.05, capital_proximity 0.3, capital_proximity_late 0.6, zone_of_control 0.05, rider 0.3 (own riders only).
  - Events: capital_hold 1, capital_region_kill 0.5, regional_attack 0.3, damage_trade 0.02, pop_tech 0.2, unused_tech 0.5, embassy 5, avoid_* 2-5.
  - Horizon: 20 learner turns (`polybots_env.py:50`).
- **League** (`combat_selfplay_v2.env`).
  - `LEAGUE_SCRIPTED=champion_polybots` (argmax) at 0.5 (the code default is 0.25, `polybots_env.py:1170`).
  - Of the remaining games, 0.2 go to rush and the rest to snapshots (`MAX_SNAPSHOTS` 8).
  - Seat swap 0.5; PFSP power 2 (`ppo.py:2159`).
  - The champion runs in-process and always plays Bardur; the learner is Oumaji (tribe 10).
- **Outcomes.**
  - B0 `oumaji_s1`: 7% vs champion, 18% vs champion:sample, 97-98% vs rush.
  - rl-run2: abandoned (rush 67.5%, 31.5% timeouts, 23W/27L/50T vs `oumaji_s1`).
  - rl-00 (champion in 10% of games): still running, 4.0M of 6.55M steps.

### Diagnosis
- **A timeout is the cheapest outcome against an opponent the learner cannot beat.** It costs -10, only 5 points better than a loss, while a win is +60 plus up to +60 early bonus. That fits the passivity in rl-run2.
- **Shaping dominates.** With about 7% wins, almost all advantage signal comes from the dense phi and event terms (a city is worth about 2% of a win).
- **Few samples and few wins.** About 3k samples per update with 8 epochs. The 6.55M-step budget is roughly 30k-60k games, a few thousand of them against the champion, with only a few hundred wins.
- **The scripted opponent is the hard version.** argmax gives 7% wins while champion:sample gives 18%, and only argmax is used.
- **Critic warm-up is all or nothing.** It costs about 8% of the budget when cold, and is 0 when a critic file exists even after a reward-scale change.

### Opportunities
1. **Make a timeout cost as much as a loss.** Set `POLYVISION_COMBAT_REWARD_TIMEOUT` to -15 or lower and terminal_potential to 0.25 or less. +3-8 points; 0.2 h. H3.
2. **Use champion:sample as the main scripted opponent, with argmax at 10-15%.** +5; 1-2 h. H3.
3. **Sparser reward for champion games** (±1-scale outcome, phi cut about 5x, per-turn events off). About +3, with risk; 1 h. H3.
4. **Bigger batches on the CPU VMs.** `NUM_STEPS` 256 and 4 epochs; log approx_kl and the early-stop epoch. About +2; 0.1 h. H3.
5. **Start PPO from the H1 DAgger student** with about 200k critic warm-up steps. Large if H1 lands; 0 h. H1+H3.

## 2. Interface (observation, action space, network)

### Facts
- **Encoder.**
  - `pe.WrapperEncoder` (`polybots_env.py:883-940`) drives a Java `TribesGymWrapper` (`start_tribes_wrapper` :946, combat mode, rules `polytopia_2_15`).
  - It calls `_build_action_mask_and_mapping`, `legal_slot_tensors` (:869), `_build_legal_action_features_padded` and `_dict_to_array` (`register_env.py:6369`).
- **B0 sidecar.**
  - obs_dim 6695, action_space_n 93454, max_legal_actions 512 (default 256, `register_env.py:369`), legal_action_feature_dim 47.
  - Version `combat_v5_scaled_scalars_horizon_20+polybots_r124_v1+rules_polytopia_2_15_r2`. It has no fog_memory, unit_status, extra_actions or wrapper_rules_off suffix.
- **Planes** (11x11, x-major, `register_env.py:6380-6512`), 54 planes x 121 = 6534 values:
  - terrain 1 (fog = 7)
  - unit type 12 (signed)
  - our city territory 9 (enemy territory only as -1 in plane 0)
  - our units' home city 9
  - road 1
  - buildings 19
  - resource 1
  - Cloak/Dagger 2
- **Scalars** (161 values, :6514-6602):
  - legacy 6
  - economy 12 (stars, SPT, turn/20, turns remaining, cities, city level and progress)
  - own techs 24
  - own city slots 90
  - diplomacy
- **Missing from the actor's observation.**
  - Unit HP, veteran and move/attack status (`UNIT_STATUS` :6616, off).
  - Attack-outcome action features (:6643, off).
  - Fog memory: `POLYVISION_FOG_MEMORY=1` raises SystemExit on polybots (:966-967).
  - Enemy stars, SPT, techs, score, city count, city level and walls. Score and cities exist in `_assemble_state` (:600, :608) but are used only for the reward and the critic. `merge_views` (:617) feeds the critic only.
- **What it does have.** Turn/20 and turns remaining (horizon 20 is in the version string). Villages appear through the terrain plane, plus 3 nearest-visible-village action features.
- **Network** (`spatial_agent.py:34,146-200`, `agent_factory.py:28`).
  - Trunk: stem 54→64, 3 residual blocks of 64, global average pool, 128-unit linear layer.
  - Scalar MLP 161→64→64. Fusion (128+64)→64, tanh. Critic 192→64→64→1.
  - Composed action head: type embedding 64 + grid features at the action's tiles + a 47→32→32 MLP over the legal-action features, scorer →64→1.
  - Global average pooling drops position. A wide variant exists (128 channels, 6 blocks, `WIDE_WIDTHS` :35).
- **Contract checks.**
  - `validate_checkpoint_compatibility` (`environment_contract.py:904`), `checkpoint_origin` (`polybots_env.py:154`) and `use_checkpoint_interface` (:187) rebuild the env vars from the sidecar suffixes.
  - The catalog fingerprint `8dda48f0...` and obs_dim must match.
  - `legal_slot_tensors` raises above 512 legal actions (:874).
- **Champion moves we cannot express** (`docs/distillation.md:45-63`).
  - 5.5% of the champion's mass on average; 11.5% of positions have 10% or more; 10-13% on the positions the DAgger student visits.
  - By kind: ClearForest 2.0%, veteran 0.67%, Diplomacy research 0.66%, buildings outside the catalog 0.61%, diplomacy 0.44%, CityReward 0.28%, deferred village capture 0.26%, Move 0.22%.
  - `CLEAR_FOREST` is in the catalog (`register_env.py:106,359`), so the loss is probably in translation (not checked).
- **Wrapper rules on in B0** (`environment_contract.py:272-287`): village_capture_freeze, village_forced_moves, village_progress_moves (fewer than 2 cities), unit2_backtrack, city_wall_mask, fishing_mask.
- **Extra action families off in B0** (:346): BUILD_ROAD, DISBAND, BURN_FOREST, DESTROY, MAKE_VETERAN, HEAL_OTHERS, CONVERT, DECLARE_WAR, SEND_STARS.

### Opportunities
1. **Unit status planes and attack-outcome features.** About 1 h to confirm polybots supplies the data, then a 4-8 h fine-tune (init_from extends the new channels). +5-10 (estimate). H3, and H1 if the student is retrained.
2. **Wrapper rules off, extra actions on, ClearForest fixed.** +2-5 for H1 and a wider action set for H2; 2-4 h + retrain (new fingerprint). H1/H2.
3. **Python-side fog memory** (last-seen enemy units with age, remembered cities). +2-5; 4-6 h + retrain. NEW (overlaps H2's sampler and H4).
4. **Enemy scalars from public information.** +1-3; 2 h + retrain. NEW or H4 (critic first).
5. **Wide trunk or position-aware pooling.** The 7x7 receptive field is close to the 11x11 board. +0-4; 1 h + full retrain. H1/H4.

Each of these needs a contract bump and a `CHANGELOG.md` entry (rule 5). All effects are estimates.

## 3. Engine and throughput (polybots diagnostic)

Profiling outputs are in `/private/tmp/claude-501/-Users-devin-repos-polyAI/6d63d41b-cb1f-42e3-b802-08315d1e116a/scratchpad/prof_sim/` (`eval2.prof`, `noprof_b0/`, `raw.py`).

### Facts
- **Engine version and patch.**
  - `engine_fast` 0.2.0 with rules 124 built in. `local/polybots/rules.json` is missing, so the README's `ENGINE_FAST_RULES` points at nothing (the adapter's ids match rules 124).
  - The stock `Batch` has no `export_state`/`import_state`. The patched wheel (`tools/engine_patches/README.md`) adds them at about 0.5 ms export and 0.7 ms import.
- **Setup.**
  - `make_batch` (`polybots_env.py:225`) uses `games=1` in both the env and the evaluator.
  - `EngineGame` is at :233-351.
  - Ids (:89-92): map 1 = drylands; mode 4 = might; Bardur 4, Imperius 7, Xin-xi 13, Oumaji 10; training seeds start at 1,000,000.
  - Turn cap 20 per side (`_play_opponent` :1332, `evaluate_polybots.py:101`).
  - Limits: action_limit 3000, max_decisions 1000, 200 decisions per turn (`arena_bot.py:150`).
- **Opponents.**
  - The champion always plays Bardur (`evaluate_polybots.py:79`).
  - Scripted opponents cycle Imperius, Xin-xi and Oumaji. They are defined at `SCRIPTED` :443; rush at :379.
- **The JVM** is started once, for the catalog only. Py4J costs 0.001 s in total.
- **Profile run.** B0, map 1, 11x11, 20 turns, argmax, seeds 1-15, both seats, against rush and the champion. 60 games and 13,585 engine moves; 26.25 s in total.
  - **Learner encode 35%** (1.38 ms per decision), of which:
    - `_build_legal_action_features_padded` 19%: 175,822 calls to `_legal_action_feature`, a Python loop at `register_env.py:2536`
    - `_dict_to_array` 8.8%
    - action mask 6.4%
  - **Policy forward 23%** (0.92 ms at batch 1; the trunk is 3.38 s of it).
  - **Champion 19%** (0.89 ms per move; encode 2.39 s, numpy net 2.79 s).
  - `arena_bot.translate` 8%.
  - `combat_state_from_views` 3.4%.
  - Startup 11%.
  - **Engine 1.6%.**
  - Rush 1%.
- **Throughput.**
  - About 2.6 ms per learner decision.
  - Against rush: 563 decisions/s, 0.23 s per game.
  - Against the champion: 362 decisions/s, 0.89 s per game.
  - Random play with every view read reaches 10.3k moves/s (1 slot) and 12.7k (64 slots); the engine alone could do about 60k.
  - The training env also rebuilds `_combat_states` on every step and runs a second translate and encode for the privileged view (:1384). Each env process starts its own JVM.

### Opportunities
1. **Vectorise the legal-action features and `_dict_to_array`** with a bit-exact equality test (no contract bump). About 1.5x throughput; 3-5 h. H2/H3.
2. **Play N games per Batch and batch the forward passes** (evaluator, search, DAgger). 1.5-2x; 4-6 h. H2/H1.
3. **Champion port in torch with `inference_mode`, or batched across worlds**, checked as argmax-identical. About 2x per reply; 2-3 h. H2/H1.
4. **Shard the evaluator by seed** (`--seed-start/--seed-end` plus a merge step). Wall-clock only; 1 h. NEW.
5. **Small trims**: compute the final combat state once per game, skip the unused privileged encoding, cache `move_kinds`. 3-8%; under 1 h. H3.

Not worth doing: optimising the Rust engine or Py4J (under 2%).

## 4. Search

### Facts
- **Oracle mode** (`tools/search_polybots.py`).
  - `_fork` (:159) replays `game.history` into K slots. Fork 0 plays argmax and forks 1..K-1 sample (`_candidate_seat` :186).
  - Scoring is phi+V_priv on merged true views (:198-219), or the fog critic (:205).
  - Reply (:238): a full `ChampionSeat` opponent turn, scored ±inf on a game end.
  - Selection is `max(score, -k)` (:327, :471), so ties go to argmax. A game that stops inside the turn scores -inf (:323).
- **Worlds mode** (`_plan_worlds` :418).
  - N worlds are imported into K*N slots (:389). Candidate k is generated in its home world k%N (:430) and replayed elsewhere by a 5-field match (`_find_move`).
  - A move that is not found is skipped with `continue` (:455).
  - Score is a plain mean over worlds (:466), mixing win 30 / loss -10 sentinels (:92) with critic values on an unchecked scale.
  - Any view difference triggers a replan (:353), up to `max_replans=8`.
- **Everything runs one position at a time.** The K*N batch is used only as storage.
- **World sampler** (`tools/world_sampler.py:1-40`).
  - Unexplored terrain comes from a dummy-seed map.
  - The enemy capital is placed on the quadrant centres (diagonal 49%, each other 26%).
  - Enemy cities and units follow a symmetric prior; units we saw are kept near their last seen tile.
  - Enemy stars are set equal to ours; enemy techs are its starting techs plus ours; population is uniform.
  - Each draw is a point estimate with no likelihood weighting.
- **Fog critic** (`tools/fog_critic.py`): an MLP on the policy observation, warm-started from the privileged critic. Its target is phi+V_priv at turn starts plus a share of other decisions, collected against champion, champion:sample and rush.
- **Champion port** (`tools/kevinz_bot/champion.py`).
  - numpy, 2 residual blocks, width 64, 519k parameters.
  - Tribe-agnostic at inference, but trained on Bardur under rules 123.
  - Moves outside its catalog map to None (`row_to_triple` :562).
  - `act` returns logp and value (:678). `log_probs` (:692) uses slow nested loops. `ChampionPolicy(sample=True)` samples at temperature 1.
- **Engine patch** (`tools/engine_patches/`): export 0.5 ms, import 0.7 ms, about 90 KB JSON per game.
- **Cost** (`outputs/evaluations/polybots_diag_*2026120*/summary.json`).
  - B1 (`worlds4_reply_k32_vs_champion`): 13% (seat 1: 16%, seat 2: 10%), 13% timeouts, 178.9 s per game under contention (about 57 s alone). Per game: replay/import 7.0 s, **reply 125.7 s (71%)**, own rollouts about 35.8 s, score 8.4 s. 402,464 reply turns at about 31 ms each.
  - Oracle K32 with reply, per game: replay 2.3 s, reply 12.8 s, rollout 23.2 s, score 1.3 s. K64 is about 1.5x that.
  - `plain_k1`: about 1.2 s per game.
- **Search counts in B1.**
  - 3,210 plans for 1,469 turns: replans_view 1,592, replans_missing 167.
  - 31,950 skips over about 308k (candidate, world) pairs.
  - world_move_mismatch 870; chose_sampled 2,336 of 3,210.
  - plan_reveals and revealed_tiles are never set in worlds mode (dead counters).

### Weaknesses
1. **Biased world scores.** A skipped move still lets the rest of the turn and the reply play, so that world scores a different turn than the one chosen.
2. **No risk control.** A plain mean of sentinels and critic values, with no lower quantile and an unchecked scale.
3. **Duplicate candidates are not removed.**
4. **Plans fit a single world** (k%N).
5. **Replans trigger on harmless reveals.**
6. **Reply leakage.** The reply model shares weights with the `champion_polybots` opponent.
7. **13% of games time out.**

### Opportunities
1. **Batch the reply and the candidate forward passes across the K*N forks.** This allows K64/N8 at today's cost; +5-10 claimed. 4-6 h. H2.
2. **Fix world aggregation** (abort on a missing move, remove duplicates, mean minus λ·std or the 25th percentile). +2-5; 1-2 h. H2.
3. **Replan only on decision-relevant differences.** About 40% less compute; 1 h. H2.
4. **Champion as the proposal policy for our candidates** (50-seed transfer diagnostic first). +5-15 if it transfers; 2-3 h. NEW.
5. **Rescale the fog critic against the sentinels and train it on post-reply positions; learn the sampler prior from 30k+ seeds.** +3-8; 3-5 h. H4 (prior: H2).

## 5. Results (all polybots diagnostics; folders under `outputs/evaluations/` in the worktree)

B0 = `oumaji_s1` `model_checkpoint_6832896`. Settings are 11x11 drylands, 20 turns and argmax unless noted. kevinz rows ran on their engine at 30 turns.

| Agent | Opponent | Games | W / L / T % | Seat 1 / 2 win % |
|---|---|---:|---|---|
| B0 plain | champion | 200 | 7.5 / 78.5 / 14 | 8 / 7 |
| B0 plain | champion:sample | 100 | 18 / 30 / 52 | 20 / 16 |
| B0 plain | rush | 200 | 98 / 1.5 / 0.5 | 97 / 99 |
| oumaji_vs_champion 2M | champion / rush | 200 / 200 | 6 / 86.5 / 7.5, rush 92.5 | |
| oumaji_vs_champion 2M | B0 (head to head) | 200 | 45.5 / 39.5 / 15 | 41 / 50 |
| Fair-world search K32, 4 worlds (B1) | champion | 100 | 13 / 74 / 13 | 16 / 10 |
| PARTLY ORACLE fair K32 (true forks) | champion | 100 | 29 / 48 / 23 | 36 / 22 |
| PARTLY ORACLE fair K64 | champion | 100 | 32 / 53 / 15 | 42 / 22 |
| PARTLY ORACLE fog critic, exact reply K32 | champion | 100 | 30 / 48 / 22 | 36 / 24 |
| PARTLY ORACLE fair K32 | champion:sample | 100 | 30 / 20 / 50 | 30 / 30 |
| PARTLY ORACLE fair K32 | rush | 100 | 99 / 0 / 1 | |
| ORACLE, privileged critic, model reply K32 | champion:sample | 100 | 33 / 16 / 51 | |
| ORACLE before EndTurn K8 / 32 / 64 / 128 | champion | 100 each | 10 / 23 / 7 / 17 win | |
| ORACLE after reply K8 / 32 / 64 | champion | 100 each | 26 / 36 / 40 win (L 63 / 45 / 38) | |
| d332k_sp distill (polybots, 30 turns) | champion / rush | 100 / 100 | 3 / 95 / 2, rush 100 | 6 / 0 |
| riders8m (polybots, 30 turns) | champion / rush | 100 / 100 | 1 / 98 / 1, rush 99 | |
| kevinz: d332k_sp, dwide_sp | kevinz champion | 100 each | 9 / 72 / 19 and 9 / 76 / 15 | |
| kevinz: riders8m, league4m, exploiter450k | kevinz champion | 100 each | 0-1% win | |
| kevinz: league4m, riders8m | champion + search | 50 each | 0% | |
| Tribes league4m, ft_league4m, recipe_league4m, ft_riders8m, riders8m, d332k_sp | rush (polybots) | 200 each | 89.5, 92, 93.5, 79, 90, 93 | |

**What worked:**
- Oracle search scored after the reply: +29 / +33 (K32 / K64).
- Fair search on true forks: +22 ± 4.4 (K32) and +25 ± 5.2 (K64).
- The fog critic costs nothing measurable (30% vs 29%).
- Fair search against champion:sample: +12 ± 5.6.
- Fully fair worlds: +6 ± 4.0.
- The recipe fine-tune beat its init 70/23 in head to head (overstated, since the init was one of its training opponents).

**What did not work:**
- More candidates when scoring before EndTurn: K64 7%, K128 17%.
- The champion-trained 2M checkpoint: -1.5 against the champion, -5.5 against rush; training win rate 3-5%.
- The exploiter: 0 of 5,612 games won.
- Distillation stalled at 9% (3% on the polybots champion).
- Expert iteration round 1: agreement 64.8 → 63.4%, cross-entropy 1.197 → 1.211.
- The riders fine-tune with a fresh critic: rush -11.0.
- Fair worlds compared with true forks: -16 ± 4.9.

**Loss patterns** (argmax champion; cities counted at our last decision):
- **Plain, 200 games.**
  - Wins (15): own 3.7 / enemy 0.7 cities, kills 2.8 / 4.0, median turn 8 (range 5-14).
  - Losses (157): own 1.8 / enemy 4.7, kills 4.0 / 17.6, median turn 15. By turn: 8-11: 20, 12-15: 69, 16-19: 63.
  - Timeouts (28): own 3.3 / enemy 3.1, kills 9.1 / 30.3; we led in cities in 13 of them.
  - Kill ratio 0.25. We kept the kill count even in only 2 of 157 losses. No seat effect.
- **Fair K32.** Losses own 1.8 / enemy 4.9, kills 4.7 / 17.3. Timeouts 23, with a city lead in 14. Kill ratio 0.37.
- **Kill ratios elsewhere.** Fair K64 0.34; oracle reply K64 0.51; fair worlds4 0.29.
- **Paired with plain** (plain outcome → search outcome):
  - Fair K32: L→W 15, T→W 8, W→L 1.
  - Worlds4: L→W 6, T→W 5, **W→L on 5 of the 7 plain wins**.
  - Oracle K64: L→W 26, L→T 20.
- **Hard maps.** 12 of 100 games are lost by all six agents; 70 are won by at least one.

**Strategic weaknesses:**
1. **We cannot win a long game.** Every win is an early rush; when it fails, the champion out-expands us 4.7 to 1.8 cities.
2. **We lose the fighting**, at a 1:4 kill ratio.
3. **We do not convert leads.** Most fair K32 timeouts are city leads (14 of 23), but against champion:sample we lead in only 10 of 50 timeouts.
4. **Fair-world search plans on sampled positions** and wrecks wins.

### Opportunities
1. **Cautious aggregation**: minimum or lower quantile, 8 worlds, argmax fallback. +4-8 (B1 13 → 17-21%); 3-5 h. H2.
2. **Better hidden-unit and capital prior**: today 37% of hidden units are sampled within one tile and the capital is right in 65% of worlds. About +5; 4-6 h. H2/H4.
3. **Post-reply value**: train the fog critic on search-game positions after the reply. +3-6; 4-8 h on `polyai-value`. H4.
4. **Convert timeouts** (late capture bias, or terminal potential on city lead). +5-10 if half are converted; 2-4 h. NEW.
5. **Distil the per-candidate score softmax instead of the chosen turn**, and check H1 DAgger early against B0's 7%. 0 to +10; 4-6 h. H1/NEW.

Caveats:
- An SE of about ±4.5 per 100-game row; the K64 7% and many deltas under 5 points are noise.
- Kills count only Attack-move kills.
- All search win rates against `champion_polybots` are inflated by reply leakage.
