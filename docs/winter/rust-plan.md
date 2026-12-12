# Moving the env hot path to Rust: plan and cost

Status (2026-12-11): plan only, nothing built. Measured numbers say where they come from. Everything marked
"estimate" is a guess.

## The idea in one page

The game engine (polybots-engine, `engine_fast`) is already Rust and costs about 2% of an env step. The other 98%
is our Python: turning the engine's view and legal moves into the observation vector, the 93,454-id action catalog,
the legal-action features, the privileged critic's input and the reward. Moving that Python into Rust would take an
env step from about a millisecond (Air) or about 20 ms (this Intel Mac, under load, with the extra inputs) to tens
of microseconds (estimate), and would let one process step hundreds of games with no pipes between processes.

**But on this Mac, at today's settings, training would not get faster.** The PPO update, not the env, sets the
speed: the env workers already finish their rollout while the learner is still updating. A Rust env helps only once
the learner is fast (a GPU) and the env becomes the limit, or for the search, which steps env copies many times per
real move.

So the honest summary: Rust is a few weeks of work (estimate 6 to 12 weeks for everything) that pays off for cloud
GPU training at thousands of steps per second and for faster search; it buys nothing for a CPU learner on this Mac.

**Update, 03:30 the same night (measured, diagnostic): the Mac GPU changes this.** Moving the PPO update to the
Mac's GPU (`DEVICE=mps`, about 10 s per 1,024 samples against 26-50 s on CPU) made run A go from about 40 to about 70
steps per second, and after that the rollout (env workers plus one policy forward per step on the GPU) is the
longer half: rollout 15 s vs update 7 s per 1,024 samples with one run alone. With two runs sharing the GPU each
drops to about 40 steps per second and the rollout grows to 25 s, while the CPU sits half idle (load about 7 of 16
threads), and 16 envs per run was slower, not faster. So on this Mac the limit is now per-step GPU latency in the
rollout plus env time, and a faster env does matter again, though batching the policy forward across more games
per call (what "one process stepping many games" gives) matters as much as the encoder itself.

## Where the time goes today

### One env step (measured)

From `docs/polybots-engine.md` ("Speed"), MacBook Air, 4M checkpoint interface (no extra inputs), rush opponent,
after the speed work (ms per learner step):

| bucket | ms | share of env |
|---|---|---|
| engine (`engine_fast.Batch` calls) | 0.033 | 4% |
| translate (`tools/arena_bot.translate`) | 0.19 | 20% |
| encode (legal mask, slots, features, observation vector) | 0.37 | 40% |
| privileged critic input (merged views + second observation vector) | 0.16 | 17% |
| reward (combat state, combat reward) | 0.07 | 8% |
| opponent (rush bot) | 0.03 | 3% |
| other (info dicts, bookkeeping) | 0.06 | 6% |
| **env total** | **0.93** | about 1,090 steps/s per core |
| policy forward, batch 1 (not env) | 0.77 | |

Measured today on this Mac (Intel i9-9880H, 8 cores / 16 threads) with `tools/profile_polybots.py`, coach_s11
1.5M and its interface (unit status, the 8 extra input groups, 161 legal-action features), rush opponent, 400 steps,
**while run A was training on the same machine** (so absolute numbers are inflated; read the shares):

| bucket | ms per step | share of env |
|---|---|---|
| engine | 0.37 | 1.8% |
| translate | 2.54 | 12.3% |
| encode | 5.73 | 27.7% |
| privileged | 2.76 | 13.4% |
| reward | 1.02 | 4.9% |
| opponent (rush) | 0.29 | 1.4% |
| other | 7.89 | 38.2% |
| **env total** | **20.7** | 48 steps/s |
| policy forward, batch 1 | 10.8 | |

"other" is large here because the extra inputs (`polybots_extra`) are not a separate bucket; CHANGELOG 117
measured them at 1.8 ms per decision on the Air. The engine is still under 2%.

### One training iteration (measured, run A)

Run A (`logs/kevin_winter_longA.log`): 8 envs × 128 steps = 1,024 samples per iteration, CPU learner, 8 epochs,
`--async-update --trim-legal-padding`, half the games against the champion (its network runs in the workers),
league snapshots in the rest:

| per 1,024 samples | seconds |
|---|---|
| rollout (workers stepping, plus batched policy forward in the main process) | 12 to 14 (main process CPU 3.3 to 3.8) |
| PPO update (overlapped with the next rollout) | 26 to 29 |
| main process waiting for the learner | 13 to 15 |
| **end to end** | about 27, i.e. **38 SPS** |

In `ps`, the main process (the learner's torch threads) used about 650% CPU while each env worker used about 27%.
The workers spend most of their time waiting.

So at our current settings the **update is the whole critical path**: the rollout (13 s) hides behind the update
(27 s). Making the env infinitely fast changes the wall clock by about 0%. It would free about 2 cores the workers
use now, which the learner might turn into 5-15% (estimate; on the Air 8 torch threads were slower than 4).

The same was true on the Air before: CHANGELOG 099 ("~196 SPS, the CPU PPO update is 60-70% of the time") and the
MPS learner tripled the speed (122 → 360 SPS) without any env change.

### When the env does become the limit

With a GPU learner and `--async-update`, the update hides behind the rollout and the env side sets the speed
(`docs/azure.md`): the trainer's main thread caps out around 2-3k SPS (unpickling infos, ~100 KB of padded legal
features per env per step through the pipes, the batched forward), and each Python worker gives about 1k steps/s
(Air) per core. That is where Rust helps: in-process batched envs with no pipes and no per-step Python.

## What a Rust env would give (estimates)

| setting | today | with a Rust env | why |
|---|---|---|---|
| This Mac, CPU learner (run A) | 38 SPS | about 40-45 SPS | update-bound; only freed cores help |
| This Mac, faster learner (fewer epochs or a working GPU) | unknown | rises until the env limit | the env limit moves from ~8 workers × ~50-100 steps/s under load to thousands |
| Cloud: 32 cores + 1 GPU, `--async-update` | ~1.5-2.5k SPS projected (`docs/azure.md`) | about 3-5k SPS, then GPU-update-bound | no pipes; one process steps all games; policy forward batched over hundreds of games |
| f3 / new search, seconds per turn | median 8.6 s (B0), ~27 s (extras) | perhaps 2-4× faster (estimate) | the search translates and encodes every world's every decision; the networks and the champion stay |

The per-step estimate: the engine itself is ~33 µs per learner step (Air); a Rust encoder writing straight into
numpy buffers should add 10-50 µs (the observation is 6,695 floats; the legal list is 10-35 actions with 51 or 161
features each). So 50-100 µs per step all in (estimate), against 930 µs (Air) today: about 10-20× on the env side.

What it does not touch: the policy forward and the PPO update (torch), the champion's network in the workers, and
league snapshot forwards. With the champion in half the games, its forward is part of the rollout cost too.

## Options for where the Rust lives

1. **A separate crate (`polyai_fast`), PyO3 + maturin, reading `engine_fast`'s numpy outputs.** The engine already
   hands out `views()` (tiles, scalars, players, tech), moves and previews as numpy arrays. The crate takes those
   arrays (zero copy) and writes the observation, legal ids, slots and features into preallocated buffers. Engine
   upgrades do not touch it as long as the view layout holds. **Recommended.**
2. **Inside our patched engine** (we already patch it for `export_state` / `import_state`,
   `tools/engine_patches/`). Direct access to the game state, no view round trip, and batched across games in the
   engine's own loop. Faster (estimate: another 2×), but every engine release means re-applying a large patch, and
   the code mixes Midjiwan-rules engine internals with our encoding.
3. **The whole env step in Rust**: engine + encoder + reward + rush bot + episode logic, a `VecEnv` that steps N
   games and returns stacked arrays. Opponent networks (league snapshots, champion) run in Python, batched across
   all games that need a reply this step. This is the end state of option 1, not a separate path.

## Order of work (value early)

Each milestone ships behind its own flag, off by default (`POLYVISION_RUST_ENCODER=1` style), with a verify mode that
runs both paths and raises on any difference (`..._VERIFY=1`, like `POLYVISION_FAST_POLICY_VERIFY`). Settings the
Rust path does not cover hand back to Python, as `polybots_fast_encoder.py` does. Effort is for one person with an
agent; all estimates.

| # | Milestone | What | Effort | Value |
|---|---|---|---|---|
| 0 | Measure first | Profile the extras interface on an idle machine and on a cloud GPU VM; split "other" into its parts (extras, info dicts); profile one f3 turn with `tools/bench_search.py`. Decide go / no-go from the numbers. | 2-3 days | decides everything below |
| 1 | Crate and build | PyO3 + maturin crate in the repo (`rust/polyai_fast/`), abi3 wheel, CI job that builds it, Python import guarded (falls back to Python if missing). | 3-4 days | none yet |
| 2 | Observation vector | `_dict_to_array` from the engine's tile planes and scalars, for both our view and the privileged (merged) view. That is encode's observation part plus all of "privileged": about 30-40% of the env. | 1.5-2 weeks | first real speed-up, and it helps the search's critic inputs |
| 3 | Legal actions | engine moves → catalog ids (the wrapper's filters and the 93,454-id canonicalisation), mask and slots, and the 51 legal-action features (economy expectations, attack outcomes from previews). The hardest part: many rules live in the wrapper. | 2-3 weeks | translate + the rest of encode: another ~40% |
| 4 | Extra inputs | The 8 `polybots_extra` groups (161 features) with the per-seat memory kept in Rust. | 1.5-2 weeks | the extras interface (coach, run B) |
| 5 | Reward and info | Combat state from both views, the combat reward terms that are on, the episode metrics. | 1 week | the last per-step Python |
| 6 | Batched env | One process steps N games (engine + Rust encoder), rush bot in Rust, opponent networks batched in Python; new vector env in `ppo.py` behind a flag. | 2-3 weeks | removes pipes and the main-thread cap: the cloud gain |

Milestones 0-2 alone (about 3 weeks, estimate) are the cheapest useful piece: they speed up the search (critic
inputs on every world) and cut the env by a third.

## Keeping it bit-identical

The Rust path must give exactly the Python path's bytes, or checkpoints see something different from what they
trained on.

- **Golden traces.** `tools/polybots_golden.py` and `tools/tests/test_polybots_speed.py` already record fixed-seed
  real games (both interfaces, 697 steps) as digests of everything the env returns. The Rust path must reproduce
  them digest for digest. Add a trace for the extras interface (coach_s11) and one with the champion opponent.
- **Recorded states.** Save a few thousand positions (engine `export_state` of training and evaluation games, never
  real-game states) and compare every output array element by element, with the first difference printed.
- **Floats.** Compute where Python computes: if the Python feature is a float64 division cast to float32, do the
  same in Rust; keep summation order where it matters. Integer-valued planes are easy; ratios and expectations
  (economy features, attack outcomes) are where last-bit differences hide.
- **Shadow mode in training.** A run can turn on `..._VERIFY=1` for its first N thousand steps: both paths run, any
  difference stops the run.
- **Contract.** If bit-identity holds, no contract version changes. If any output differs on purpose, that is a
  new interface and needs a contract bump and a CHANGELOG entry (CLAUDE.md rule 5).
- **Double maintenance.** Every new input (run B's features included) must be added in Python and in Rust, with
  golden traces updated. With a new interface every week or two, this is the main ongoing cost.

## Build and distribution

- **Toolchain.** rustup (already installed on the Macs that built `engine_fast`), maturin, PyO3 with the abi3
  feature (one wheel per platform for Python 3.11+).
- **Mac.** This Mac is Intel (x86_64); Devin's is Apple silicon. Build both, or a universal2 wheel. `maturin
  develop --release` for local work.
- **Linux (Farmshare, AWS, Azure).** manylinux2014 x86_64 wheels from CI (the maturin GitHub Action), or build from
  source in the bootstrap scripts (`cluster/azure/`, the AWS setup) the way they already build `engine_fast`. No root
  needed: rustup installs in the home directory.
- **Optional dependency.** The repo must keep working without the crate: CI runs the Python path; the Rust tests run
  only when the crate is importable (opt-in, like `POLYVISION_RUN_SPEED_TESTS`).
- **Licences.** Our crate reads the engine's numpy output, so it does not include engine code. Option 2 (inside the
  engine) would be an Apache-2.0 derivative; keep our patch separate as now. Never embed rule data
  (`rules-124.json` is Midjiwan's).

## Cost against simply training longer

- **On this Mac:** no gain at today's settings (update-bound). A week of training is about 23M steps at 38 SPS.
  Cheaper ways to go faster here: fewer update epochs or a larger minibatch (changes training, needs a check), a GPU
  learner if this Mac's GPU works with torch (not tested; Intel Macs have no Apple-silicon MPS path to rely on), or
  moving long runs to a cloud GPU.
- **On a cloud GPU VM:** the projected Python ceiling is ~1.5-2.5k SPS (`docs/azure.md`); Rust might give 1.5-2.5×
  on top (estimate), once the update is overlapped. Python-side steps from `docs/azure.md` come first and are
  cheaper: combining `--overlap-rollout` with the new flags, fewer per-step info fields, several actor processes.
- **For the search:** the clearest win. A 2-4× faster search (estimate) means more candidates and replies within
  the same seconds per turn in real games. Milestones 0-2 serve this directly.
- **Total:** 6-12 weeks (estimate) for milestones 0-6, plus ongoing double maintenance. That is most of a winter
  break of one person's time. Training longer costs nothing in people's time.

**Recommendation:** do milestone 0 now (a few days). Start milestones 1-2 only if (a) long runs move to a GPU
learner and the env shows up as the limit there, or (b) the new search (`docs/winter/search.md`) is the product and
its seconds per turn are spent mostly in translate / encode. Otherwise put the time into the learner and into
training longer.
