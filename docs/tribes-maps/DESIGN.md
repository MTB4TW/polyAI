# Any tribe, any map size, any number of players: build spec (Dec 17, 2026)

This is the build spec the implementation agents follow. The evidence behind each decision is in `docs/tribes-maps/scout/*.md`,
cited as [network], [encoder], [tribeport], [league], [engine], [commands] and [research].

Branch `exp/kevin-econ-12tribes`, worktree `.worktrees/tribes12`, based on Devin's econ line (`exp/devin-econ-roads` @ 5e9f8189).
The warm start is econ11 (`/Users/kevinlai/repos/polyAI-wt-f3/runs/play/lev_econ11_5002k/model_checkpoint_5002649.cleanrl_model`);
econ12 replaces it if the 12-tribe sweep says so.

## 0. Invariants (every part must keep these)

1. **Opt-in, default off.** With no new env var or flag set, every existing test and every existing checkpoint behaves exactly
   as before. Phase 1 and the Tribes Java engine are untouched (CLAUDE.md rule 7).
2. **Function-preserving warm start.** On an 11x11 1v1 Oumaji position, a new-architecture network warm-started from econ11 gives
   the same logits and value as econ11, within 1e-5. This holds for padded batches too. A test checks it.
   - Every new parameter that feeds an existing path is zero-initialised: Fixup / ReZero / KataGo style, Net2Net-style growth
     ([research] §5).
   - `init_from` must zero new input columns, never fall back to orthogonal init for them ([network] §3: "fresh" means
     `layer_init`, not zero).
3. **Contract bumps.** Each change to what a checkpoint sees or does adds a version suffix:
   - `+tribe_inputs_v3` (ported);
   - `+any_size_v1` (geometry-free interface);
   - `+full_game_v1` (new planes, families and ids);
   - `+n_players_v1` (opponent slots, placement reward);
   - `+league_roles_v1` (info and reward only).
   Old checkpoints are refused by new code paths instead of being misread (CLAUDE.md rule 5). Add CHANGELOG entries 182+.
4. **Midjiwan data.** Never open, print, copy or commit rules.json / rules-124.json / GameLogicData or the game install folder.
   - New game ids are carried as **raw game ids** (generic families keyed by id). No names are needed or invented from rule data.
   - Ids whose names already appear in `tools/arena_bot.py` keep their existing families.
5. **Seeds.** Dev seeds 1-100 and 5001-5200 for diagnostics; training seeds are 1,000,001 and up. Never 101-600, 1001-1360 or
   20000-29999.

## 1. Network: `spatial_resnet_any` (new `--network-arch`, composed scorer)

Name: `spatial_resnet_any`. Optional suffixes `+tribe_guess` and `+nseat_value`. Added to `ALLOWED_ARCH_CHANGES` from
`spatial_resnet_composed`.

```
planes  [B, C, H, W]  (+ mask plane M: 1 on board tiles, 0 on padding)      H, W per row, padded to the batch max
  stem   conv3x3 C->64, ReLU, xM                                   [econ11 stem; new input channels zero]
  res1   ResBlock(64) + GPB, xM                                     [econ11 res1; GPB zero-init]
  res2   ResBlock(64) + GPB, xM                                     [econ11 res2]
  res3   ResBlock(64) + GPB, xM  -> F (full-res features)           [econ11 res3]
  U      down: conv3x3 stride 2, 64->128, ReLU; mask down = maxpool2x2(M)
         2 x ResBlock(128) + GPB at half size
         up: nearest x2, conv3x3 128->64 (ZERO init), crop to H x W, xM
  grid = F + U(F)                                                    (= F at init)
  pool   [masked mean | masked mean*(sqrt(area)-11)/10 | masked max] -> Linear(192->128)
         (econ11 head.0 weights on the mean third, zeros on the other two)
scalars [B, S]: econ11's 401 + tribe block 50 + any-size block + n-player block, all new columns zero-weighted
  scalar MLP 64 ; + opponent set encoder (below) added to its first layer's output (zero-init projection)
fusion  combined = [pool 128 | scalar 64] -> state_fusion (econ11)
critic  econ11 critic on combined (2 seats); +nseat_value: extra per-seat head, used when seats > 2
scorer  per legal action: [h | type_emb[type_id] | feat_enc(f[:161]) | grid[src] | grid[tgt]] -> econ11 scorer MLP
         type_id, src, tgt come from 3 integer columns the env appends to each legal row (never decoded from the global id)
         scored in chunks of 512 slots
```

### Building blocks

- **GPB (global pooling bias, KataGo):**
  - Masked mean, size-scaled mean and max over the block's first 32 channels (96 numbers).
  - Linear to C biases, added to every tile's features inside the block, between conv1 and conv2.
  - The output layer is zero-initialised.
  - Why: each tile learns what exists anywhere on the board (counts, threats) for about 1% extra compute, at any size. This is
    the "board-wide summary fed back to every tile" from Kevin's question, made per block ([research] §1, §7.1).
- **Masking:** every conv output is multiplied by M, so padding never leaks into features, means or maxima. With no padding,
  M = 1 everywhere, so econ11's output is unchanged.
- **One shrink and grow (U):** about 8 more tiles of exact positional reach in each direction at a quarter of the cost per pass.
  - Nearest-neighbour copy plus a 3x3 conv instead of a transposed conv, to avoid checkerboard artifacts.
  - Zero-initialising the last conv makes U a no-op at the start.
- **Opponent set encoder ("one shared small network", DeepSets, [research] §2):**
  - Each opponent slot k (up to 3) has a vector o_k: tribe one-hot 16 if met, met flag, score/1000 if met, seen cities/10,
    relation (peace/war), seat offset from us (one-hot 3), alive flag, climate evidence (16).
  - The SAME small MLP φ (o_k → 32 → 32, ReLU) runs on every slot.
  - Slots are pooled with masked mean and max (64), then projected to 64 with zero init and added to the scalar branch.
  - Why: the same weights describe "an opponent" whoever it is and in whichever seat. The pooled summary does not care about
    order or count, so 1, 2 or 3 opponents use the same network.
- **Tribe guess** (ported from origin/main CHANGELOG 123), generalised per opponent slot:
  - g_k = head([pool, scalar_emb, φ(o_k)]) gives 16 logits.
  - Aux cross-entropy against the privileged label, balanced over pre- and post-contact.
  - The detached softmax of slot 0 feeds back through a zero-init Linear(16→64), as on main.
  - "What the terrain tells us": climate-seen flags (main's v3) plus per-opponent climate shares.
- **Value for N seats (+nseat_value):**
  - Head → N_max=4 logits. The softmax gives each seat's win probability, from our seat's view.
  - The PPO baseline is 2·p(our seat) − 1, in the same [-1, 1] range as econ11's tanh critic.
  - In 2-seat games the econ11 critic is used unchanged.

### Legal actions: no 512 cap

- The rollout store is already ragged (CSR) [network] §2.
- Remove the hard `raise` in `legal_slot_tensors` / `csr_legal_host` / the catalog kernel. `--max-legal-actions` becomes a safety
  ceiling, default 16384, that raises an error naming the position, so a bug can't hide.
- Update-time densification pads each minibatch to its own maximum, rounded to 32 (already exists).
- The scorer runs over slots in chunks of 512, so peak memory is bounded whatever the count.
- Action ids are **size-free** for the network: it reads (type_id, src_tile, tgt_tile) from columns the env appends, so the
  per-size global catalog is only an env-side index and `action_type_starts` is never used by `spatial_resnet_any`.

## 2. Env and interface: any size (`POLYVISION_ANY_SIZE=1`, `+any_size_v1`)

- **Board size:**
  - Per-game board sizes from a configured mix (`POLYVISION_POLYBOTS_SIZES=11,14,16` with weights).
  - engine_fast needs one `Batch` per size [engine], so each shard owns one size, or a batch per size.
- **Catalog and layout:** built from (W, H) without a JVM level (`GlobalActionCatalog` needs only W, H [encoder] §5). Cache one
  encoder per size, as `arena_bot.SizedPolicy` already does.
- **Observation stored padded** to the run's max size P, x-major, plus a mask plane (padding is zeros). The network reads the
  true (W, H) from two scalars.
- **Size scalars:** W/30, H/30, area/900, n_seats/4, map preset one-hot 6, and turn as both turn/30 and log1p(turn)/log(61)
  (never clipped).
  - Old clipped turn scalars stay, for compatibility.
  - Scales that saturate on big maps (cities/6, score/1000, kills/10) get extra size-normalised copies; old ones are kept.
- **Integer legal columns:** each legal row gets three extra columns (type_id, src = x*H + y or -1, tgt or -1), after the
  existing 161. The feature encoder reads only the first 161.
- **Decisions per turn:** the cap scales as max(200, round(200 * area / 121)), like the arena bot's `turn_cap`.
- **Checkpoint compatibility:** under `+any_size_v1`, geometry keys (map_width, map_height, observation_dim, action_space_n,
  catalog fingerprint) are exempt, as `arena_bot.GEOMETRY_KEYS` already does. The sidecar lists `supported_sizes`.
- **Batched path:**
  - `batched/spec.py` constants become per-size (a `Spec(size)` factory). The vec kernels take the size.
  - The `/10.0` in `kernels/legal_features.py` becomes `(size-1)`, which is identical at 11.
  - Where a kernel can't be generalised tonight, fall back to the legacy path for non-11 sizes and log it.
- **Slot machine:** oracle pins are re-derived when a pinned method changes [tribeport] gap 2.

## 3. Full game (`POLYVISION_FULL_GAME=1`, `+full_game_v1`)

**Observation, new planes, all zero-weighted at warm start:**
- Unit kinds not in `SUPPORTED_UNIT_TYPES`: naval 41-45, scout and every special-tribe unit. One ±1 plane per raw game unit id in
  a fixed list of the ids the engine produced [engine] §5, plus an "other unit id" plane.
- Terrain: ice, wetland, mangrove.
- Climate: the tile's climate as a tribe id, 16 one-hot planes, visible tiles only.
- Resources: 7, 8, 9.
- Improvements: unmapped ids, one plane each.
- Tile effects: 8 bit-planes. Unit effects: 8 bit-planes.
- Embarked: an embarked flag plus passenger kind.
- **City overflow:** cities after the 9th share territory/home plane 9, an "other own cities" aggregate. Their actions stay
  legal. Today `_cap_owned_cities` hides them [encoder] §1.

**Actions, new families keyed by raw game id, each with canonicaliser + translator branches:**
- `GAME_TRAIN[unit_id]` (tile): units without an existing TRAIN variant.
- `GAME_BUILD[option]` (tile): Build options without an existing family. This includes 10 and 14, after an engine-side check
  that they are clear and grow forest; if confirmed, they map to the existing CLEAR_FOREST / GROW_FOREST.
- `GAME_RESEARCH[tech_id]`: unmapped techs, including 25, 26, 44 and the special techs.
- `UPGRADE[option]` (tile; boats 41/42/44), `DISEMBARK` (pair), `FREEZE_AREA`, `BREAK_ICE`, `EXPLODE`, `BOOST`, `DECOMPOSE`,
  `SWARM` (tile), `CLEAR_TILE_EFFECT[option]` (tile).
- **Diplomacy:**
  - PeaceTreaty → OFFER_PEACE[seat], PeaceRequestResponse → ACCEPT_PEACE / DECLINE_PEACE[seat],
    EstablishEmbassy → BUILD_EMBASSY[seat].
  - BreakPeace reads the move's `opponent` field instead of the hard-coded tribe 1.
- Resign and EndMatch stay excluded.

**Fixes:**
- **Fishing mask:** `fishing_mask` is forced off on polybots under full game (the map profile otherwise always resolves to
  DRYLANDS) [encoder] §3.
- **Special tribes no longer fall back to Bardur:** the tribe identity comes from the tribe one-hot. `TRIBE_TO_OURS` falls back
  only for Tribes-engine-only paths.

## 4. N players (`POLYVISION_N_PLAYERS=1`, `+n_players_v1`)

- **Seats:**
  - `PolybotsConfig.seats` is a mix (2, 3, 4) with weights, and tribes are a list per seat.
  - Each non-learner seat gets its own opponent policy, drawn from the league.
  - `opponent = 3 - me` is replaced everywhere listed in [encoder] §4.
- **Translator:**
  - `side()` keeps the owner's seat offset from us (0 = us, 1..3 = the next seats in turn order).
  - Diplomacy rows are per seat.
- **Encoder:**
  - Existing aggregate enemy planes are kept (econ11 compatibility).
  - Per-opponent-slot unit and territory planes are added (3 slots × 2), along with the opponent slot scalar vectors o_k
    for the set encoder.
- **Reward:**
  - Placement reward at game end: 1st +1, last −1, linear in between (2 seats: the existing win/loss).
  - Eliminated seats are recorded in the end info.
- **Limits:** `other_views` returns only the next seat [engine], so the privileged critic sees one opponent; documented, not
  fixed tonight.

## 5. League engine (`POLYVISION_LEAGUE_ROLE=main|main_exploiter|league_exploiter`, `+league_roles_v1`)

Based on [league] §"Proposed minimal design". The filesystem layout is shared:
- `runs/league/<name>/pool/` (main_<step>, mexp_c<k>, lexp_c<k>);
- `main/latest`;
- `fingerprints/`.

**Main:**
- Keeps the SELF/PFSP/VERIFY mix, and the GLOB covers the pool, so exploiter snapshots join mid-run.
- The verify branch includes exploiters.
- Publishes a frozen copy every N steps.

**Main exploiter:**
- Starts from the latest main and plays mostly main's `latest`.
- Falls back to variance-PFSP over past mains when its win rate is ≤ 0.1.
- Publishes and resets to the latest main when its win rate is ≥ 0.7 or at `cycle_steps`.

**League exploiter:**
- Squared-PFSP over the whole pool plus the champion.
- Resets with probability 0.25 after publishing.

**Exploiter reward:**
- Win/loss only: `SHAPING_SCALE=0`, `TURN_PENALTY=0`, `EARLY_WIN=0`, `TERMINAL_POTENTIAL=0`, no teacher.
- **Novelty:** a bonus paid only in games scored ≥ 0.5 (win, or timeout for the league exploiter):
  β · min(kNN distance of the game fingerprint to the archive of main's and past exploiters' fingerprints, cap).
- The fingerprint is a standardised vector:
  - econ end stats;
  - full unit mix by type;
  - first-attack turn;
  - first-research turn of each tech (top-k order);
  - first contact, cities, roads, end turn, kills.
- Missing info fields are added in `_end_info`; they are info only, so they don't affect the observation.

**Learning rate:**
- main: linear warmup (`--lr-warmup-updates`), then constant (`--no-anneal-lr`, `--lr-floor`), halved by hand
  (`--lr-scale` on resume).
- exploiters: warmup, then linear decay to `lr_floor` within each cycle, restarting each cycle.
- new parameters: a second Adam group at `--new-param-lr-mult` (default 3) for `--new-param-lr-updates`, then the same rate.

**Pairing table and sampler:**
- A 16×16 (learner tribe × opponent tribe) win-rate table, plus per size and per seat count, shared per process
  (`share_league_stats` extended to the non-mix path).
- Sampling of the learner's tribe, the opponent tribes, the size and the seat count leans toward cells where main is weakest,
  with a floor for unvisited cells.
- Exploiters sample toward cells where they are at 20-60%.

**Launcher:** `tools/batched/launch_league.py` starts the three roles (MPS, MPS, CPU on this Mac: at most 2 MPS learners).

## 6. Live-bot side (branch off `exp/kevin-allfeat-f3`, NOT the running checkout)

- `binfmt` pending-queue payload sizes (27: 16 bytes, 44: 4, 45: 2, 30: variable) so that the 21 unreadable files parse
  [commands].
- Stay (21) documented as an AI-only hold.
- Kinds 32/33/37: never observed. The parser records "unobserved kind N" with its offset and refuses to guess.

## 7. Tests (each part)

- Logit and value equality vs econ11 at 11x11:
  - unpadded and padded to 16;
  - with all new flags on and the new inputs zero.
- Masked-pool invariance: the same 11x11 position padded to 11/14/16/30 gives the same output.
- Opponent-encoder permutation invariance; 1/2/3 opponents run.
- Chunked scoring equals unchunked; 3000 legal actions run with no cap error.
- Per-size catalog, layout and legal integer columns for sizes 11/14/16/20/30; the decode round-trips.
- Translator coverage: special-tribe games on water maps produce no dropped kinds except Resign/EndMatch.
- N-seat env: 3- and 4-seat games finish, with placement rewards.
- League: publish/reset cycle, LR schedules, novelty gate, pairing sampler.
- `python tools/run_core_ci_checks.py` and the existing suites still pass with every flag off.
