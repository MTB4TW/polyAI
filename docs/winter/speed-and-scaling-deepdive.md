# Training speed and scaling: options, literature and a staged plan (Dec 12, 2026)

Written overnight Dec 11-12, 2026. Readers: Kevin and Devin as students who want to learn how fast RL training
works, and whoever maintains this later (including future Claude).

This report merges five research passes from the same night: a profile of our pipeline, a literature review, a
comparison of env backbones (Rust and the alternatives), a completeness and staging study, and a resources and
cost study. It builds on `docs/winter/rust-plan.md` (read that for the Rust milestones in detail). It was revised
after a fact-check pass and a reasoning review the same night; the verification note at the end says what was
checked and what was not.

**How to read the numbers.** Every number carries a label:

- **[measured: where]**: someone measured it. "Under load" means on Kevin's Mac while run D and the Steam bot
  were running and macOS was throttling the CPU (`CPU_Speed_Limit` 20-35%). Read the ratios from those, not the
  absolute milliseconds.
- **[source: which]**: from a paper, a web page or a repo document.
- **[estimate]**: reasoning, not measurement. Treat it as a hypothesis to check.

Nothing in this report is a canonical result in the CLAUDE.md sense. All polybots numbers are diagnostics.

**Companion reports from the same night** (read these alongside this one):

- `docs/winter/speed-deepdive-addendum.md`: search, human games, heuristics, changing rewards during training, and
  where the "150k steps/s" claims come from (most likely bot-vs-bot games inside a Rust engine, with no network or
  learning). It includes a raw engine microbenchmark: about 6,800 decisions/s for engine_fast against about 96
  steps/s for our Python env under load, so the gap is our Python layer, not the engine.
- `docs/winter/architecture-deepdive.md`: AlphaStar lessons (league with exploiters, imitation start, KL to human
  play, strategy code z), the Polytopia bot landscape, a proposed network and league, and a staged roadmap A1-A5.
  Its main point for this report: the strongest bots trained on 7.7B-25.6B samples, against our 10^6-10^7, so
  speed is the bottleneck before architecture is.
- `docs/winter/human-games.md`: human moves recovered from the live bot's saved states (5,604 labelled positions
  from 63 games, 95% of replayed decisions), a supervised fine-tune of s11, and an opt-in BC term in PPO
  (CHANGELOG 128). First check: s11_bc_kl1 vs the champion 21.25% vs s11 23.75%, paired -2.5 points (SE 6.2),
  80 games, polybots diagnostic: no detectable change yet.

---

## 1. The answer first

**Seven terms used in this section** (fuller glossary in section 9):
**s11** is our current best combat checkpoint (`coach_s11_1500k`); **the champion** is kevinz917's published
Polytopia bot, re-implemented on our engine, always playing Bardur; **league snapshots** are frozen copies of our own
earlier checkpoints used as training opponents; **MPS** is PyTorch's backend for the Mac's GPU; a **barrier** is a
point where every parallel worker must wait for the slowest one; **SEED-style** means running all opponents' neural
network calls together in one batch on the accelerator instead of one at a time in each worker; **golden traces** are
stored fingerprints of every env output for fixed seeds, used to prove a rewrite computes exactly the same thing.
**Milestone 0** of `docs/winter/rust-plan.md` is simply "profile the real recipe on an idle machine".

### What to do next, in plain words

1. **Find out whether more steps even help, before buying speed.** Runs of 1-2M steps have not beaten s11 (about
   24% win rate against the champion) [diagnostic: runs A-C, 80 games vs the champion on dev seeds, not canonical;
   run D only just started]. Speed only matters if the learning curve keeps rising with more steps. The first spend
   should be **one scaling check**: either 10M steps on Modal 32 cores + L4 overnight (6-9 h, about $20-25
   [estimate]) or 20M steps on Modal's measured 16-core setup over about 1.5 days (about $36 at the rate of a
   2-minute benchmark). The recipe, evaluation protocol and decision rule are in section 8.4. If the curve is flat,
   the bottleneck is the recipe (reward, opponents, network), and no amount of speed will fix it; section 3.6 then
   lists levers that raise win rate per hour without raising SPS.
2. **Stop slowing the Mac down.** The single biggest speed factor on Kevin's Mac is not code: it is heat and
   sharing. Contention and throttling move throughput by 3-10x [measured: run D fell from about 51 to 15 SPS while
   two small niced processes ran; run C logged 5-7 SPS while sharing the Mac]. One job per Mac (the live Steam bot
   counts as a job: section 8.5 says where it can go), raised off the desk with clear vents, cleaned fans, possibly a
   cooling pad and Turbo Boost off. Cost $0-60.
3. **Benchmark Devin's laptop and Farmshare.** We do not know Devin's laptop spec. If it is Apple silicon with a
   fan, it is likely the team's best free trainer. Farmshare's GPU nodes (16 CPUs + 1 GPU, 24 h jobs) are free and
   have never run polybots training. One idle-machine profile of the real recipe (rust-plan milestone 0) turns most
   of the estimates in this report into facts.
4. **Fix the convoy problem in the Python we already have.** The profile suggests a large inefficiency: every env
   step waits for the slowest of the 8 env workers, and about one step in ten contains the whole opponent turn
   (200 ms to 1 s instead of about 50 ms). If the gap between rollout time and main-thread CPU time is mostly that
   wait, the workers sit idle roughly 60-75% of the time [estimate: part of the gap may be time blocked on the GPU;
   the idle profile must split it]. Three fixes that do not change what the model learns: remove the per-step wait
   (rank 4 below), batch league-snapshot opponents centrally (rank 5), and overlap the update with the rollout again
   on MPS (rank 6). They attack different parts of the iteration, so their gains do not simply multiply; Amdahl's law
   caps the combination at about 2-3x on the Mac [estimate].
5. **Build the general encoder before porting anything to Rust.** The current encoder goes through a translation
   to the old Java Tribes vocabulary, which is a real time cost and the main reason the bot cannot use naval units,
   special tribes, larger maps or more than 2 players. The fix for completeness and an important Python speed fix are
   the same component: a **native encoder** reading the engine's own arrays. Write it in Python/numpy first, freeze
   its spec, and only then port it to Rust. Porting today's encoder to Rust would port code we are about to throw
   away.
6. **Rust is the right long-term backbone, but it is a stage-2 tool.** It pays off once training runs on a GPU box
   where the env becomes the limit, and for faster search. On this Mac a batched Rust env could plausibly reach a few
   hundred SPS, because one MPS forward could then cover 32-64 games [estimate; depends on the unmeasured MPS
   forward cost at large batch, section 4]. The reason to wait is not a speed cap: it is that the encoder it would
   port is about to change, and the Intel Mac is a throttling, unofficially supported platform.

### Ranked shortlist

Gains are against today's pipeline on Kevin's Mac (M) and a cloud box with one GPU and 12-32 physical cores (C). All
gains are estimates unless marked.

| Rank | Option | Expected gain | Money | Effort | Bug risk | Changes what is learned? |
|---|---|---|---|---|---|---|
| 1 | Scaling check (section 8.4): 10M steps on Modal 32 cores + L4, or 20M on 16 cores; 400 games vs the champion every 2M | answers "does speed help at all?" | $20-40 | hours to set up (scripts exist); 6-36 h to run | none | no |
| 2 | One job per machine; cooling and Turbo off | one job: 1.5-3x vs sharing [measured]; cooling, Turbo off: 1.1-1.3x [estimate] | $0-60 | an evening | none | no |
| 3 | Idle-machine profile + benchmark Devin's laptop + Farmshare setup | turns estimates into facts; Farmshare 150-250 SPS free [estimate] | $0-few | 1-2 days | none | no |
| 4 | Remove the per-step barrier (each env runs its 128 steps at its own pace) | M: 1.2-2x, lower confidence until the idle profile splits the wait (section 3.1.2); C: 1.5-2x | 0 | 1-2 weeks | medium | no, if each env still gives exactly 128 steps |
| 5 | Batch league-snapshot opponents centrally (SEED-style) | M: 1.2-1.5x; C: 1.5x | 0 | 1-2 weeks | medium | no |
| 6 | Bring back rollout/update overlap on MPS; remove per-step device syncs | M: 1.1-1.3x combined | 0 | 3-6 days | low-medium | no |
| 7 | Update tuning (epochs 8 to 4, bigger minibatches), judged by win rate per hour | 1.05-1.1x on MPS; up to 2x on a CPU learner | 0 | hours (flags exist) | low | **yes, it is an experiment** |
| 8 | Native encoder (Python/numpy on engine arrays, no Tribes translation, no JVM) | removes translation (about 12% of env time [source: rust-plan share]) and makes encode/privileged cheaper by an unknown factor; the extras (38%) must be re-specified or dropped. 1.1-2x of env time [estimate] | 0 | 3-6 weeks [estimate] | medium (golden traces) | yes: new interface, kickstart from s11 |
| 9 | Rust port of the frozen native encoder, then a Rust batched vector env | C: env 10-20x faster, SPS then set by the learner [projection, unmeasured]; M: a few hundred SPS if the MPS forward is launch-bound [estimate, unmeasured] | 0 | 4-8 calendar weeks [estimate] | medium | no, if bit-identical |
| 10 | Rent a GPU box with many cores (Modal 32 cores + L4; Azure Spot A100, 12 physical cores) | 180-450 SPS on today's code depending on core count [estimate scaled from the one Modal measurement, section 2.6] | $0.6-2.6 per 1M steps | 0.5-2 days | low | no |
| Not now | Full JAX rewrite, C++/EnvPool, Java, Mojo/Go/Zig/Julia, eGPU for the Intel Mac, big GPU with few CPUs | | | | | |

Rank 1 is not a speed option: it decides whether ranks 2-10 are worth doing. Levers that raise win rate per hour
without touching SPS (distillation from the champion, a teacher KL term, search distillation) are compared in
section 3.6.

### The staged plan in one table

The full roadmap with entry and exit criteria is in section 7. The short version is **"narrow training, general
plumbing"**: keep training on 11x11 Drylands, Oumaji, 2 players until we beat the champion, while building the
plumbing (encoder, network, config) so that widening later is a change of training data, not a rewrite.

| Stage | What we train on | Speed work that belongs here |
|---|---|---|
| S0 now (time-boxed) | 11x11 Drylands, Oumaji vs champion + league | Cooling, one job per Mac, profile, scaling check, Farmshare, barrier removal, central snapshot batching, MPS overlap; distillation and teacher-KL levers (3.6) |
| S1 | Same task, new native encoder | The native encoder itself (in numpy), including the extras. Golden traces. No JVM. |
| S2 | Tribe breadth, own and opponent together (self-play across tribes, scripted bots per tribe as anchors) | Port the now-stable encoder to Rust; batched in-process env once a GPU learner makes the env the limit |
| S3 | Several map sizes | Size-free trunk with bigger receptive field; per-size batching |
| S4+ | Full tribe matrix at all sizes, water maps, special tribes, 3-4 players | Driven by the same Rust env; compute grows, rent or buy then |

S0 is time-boxed (section 7.3): if the scaling check is flat and the 3.6 levers do not move win rate within about
four weeks, we widen anyway rather than polish one matchup forever.

### Unresolved disagreements (details in the sections cited)

- **How fast would a cloud box be with today's code?** The profile pass projects 1-2k SPS on one GPU + 24-40 vCPUs;
  the resources pass, scaling from the one real measurement (Modal, 155 SPS on 16 physical cores = 32 hardware
  threads, about 10 SPS per physical core, in a 2-minute benchmark), expects 180-450 SPS depending on core count.
  The 1-2k number assumes a per-core env rate about 100x higher than the real recipe showed, so this report treats it
  as a projection contradicted by the only measurement. **Plan with 180-450.** Section 2.6.
- **How long the MPS update takes.** 1.5-3 s per 1,024 samples in run D's logs tonight, about 7 s in the rust-plan
  (run A at 03:30), about 10 s in the overnight notes. Different runs, different load. The conclusion (the rollout
  is the bigger half on MPS) holds in all three.
- **When to start Rust.** The backbone pass ranks Rust milestones 0-2 second, right after the Python restructure;
  the completeness pass says not to port until the native encoder spec is frozen (after S1). This report sides with
  the completeness pass for the encoder, and allows Rust earlier only for the search, where it pays off directly.

---

## 2. How our training spends its time today

### 2.1 Vocabulary you need first

- **SPS (steps per second).** One "step" is one learner decision in one game. 8 games each making one decision is
  8 steps. SPS = training samples produced per second of wall time. At 50 SPS, 10M steps take 2.3 days.
- **Rollout and update.** PPO alternates two phases. In the **rollout** the current policy plays: 8 envs x 128 steps
  = 1,024 samples. In the **update** the network trains on those samples: 8 epochs, each split into 4 minibatches of
  256. Then the cycle repeats.
- **Batching.** A GPU has a large fixed cost per call (launching kernels, synchronizing with the CPU) and a small cost
  per extra sample. A forward pass over 8 games costs about the same as one over 256. Batching means arranging the
  work so that each call carries many samples. On a CPU the gain is smaller because the CPU's cost really does
  scale with the work.
- **Vector env.** gymnasium's `AsyncVectorEnv` runs each game in its own process (a "worker"). The main process sends
  8 actions, waits for 8 results, runs one batched policy forward, repeat. With `SAME_STEP` autoreset, a finished
  game resets inside the same step.
- **Actor and learner.** The **actor** is whatever plays games and picks actions (workers + the policy forward); the
  **learner** computes gradients and updates weights. In a simple trainer they take turns. In fast systems they run
  at the same time on different hardware.
- **Policy lag.** If the learner keeps updating while actors play, the actors use slightly old weights. The data is
  then "off-policy" by that lag. PPO tolerates a small lag because its ratio uses the stored behaviour
  log-probabilities and clips large changes; bigger lags need a correction (V-trace, decoupled PPO, section 3.2).
  Our `--async-update` is lag 1.
- **Amdahl's law.** If 85% of the time is rollout, an infinitely fast update makes training at most 1/0.85 = 1.18x
  faster. Money and effort go where the time goes.

### 2.2 One iteration of 1,024 samples (run D, its best stretch tonight)

From run D's own timers in its log, around 23:50Z [measured: run D, under load]:

| part | seconds per 1,024 | what it is |
|---|---|---|
| rollout | 16.7-19 | 128 vector steps x about 130-150 ms |
| of which: main-thread CPU | 4.5-5.4 | about 35-42 ms per vector step: policy forward on MPS (kernel launches + syncs), legal tensors to the device, info merge, logging |
| of which: the rest (wall minus main-thread CPU) | about 12-14 [estimate: computed, not timed] | mostly waiting for the slowest worker, **but** it also contains any time the main thread is blocked on MPS (each forward, `.cpu()` copies, `torch.equal`/`torch.all` syncs), which is wall time but not CPU time. Timing `envs.step` separately from the forward (milestone 0) splits the two |
| PPO update (MPS) | 1.5-3 (spikes 7-11 under contention) | **serial**: since CHANGELOG 127, MPS runs the update inline because MPS is not thread-safe, so it no longer overlaps the rollout |
| total | about 19-20 s, so **about 51 SPS** | matches the 45-62 SPS seen all week |

When the Mac is busier the same lines show 15-30 SPS; run C, sharing the Mac, logged rollouts of 108-161 s (5-7 SPS)
[measured: winterC log]. **Contention and throttling move SPS by 3-10x; nothing in the code moves it that much.**

### 2.3 Inside one env step

Shares of env time per learner step on this Mac, s11 interface, rush opponent, under load [source:
`docs/winter/rust-plan.md`, `tools/profile_polybots.py`]:

| bucket | share |
|---|---|
| engine (`engine_fast`, Rust) | 1.8% |
| translate (engine view to the Tribes vocabulary) | 12% |
| encode (mask, slots, features, observation) | 28% |
| privileged critic input | 13% |
| reward | 5% |
| opponent (rush) | 1.4% |
| other (mostly the 8 extra-input groups and info dicts) | 38% |

On an idle M-series Air with the older 4M interface (no extras), the whole env step is 0.93 ms [source:
`docs/polybots-engine.md`]. On this Mac under load with the extras interface (161 legal features, 8 extra groups;
the extras alone cost about 1.8 ms on the Air [source: CHANGELOG 117]) it is about 20 ms. The two are not the same
work, so do not read the ratio as a machine comparison. **Either way the engine is about 2%. The other 98% is our
Python.**

A small engine benchmark tonight [measured: random legal moves, engine calls only, `nice -n 19`, under load; scratch
run whose output was not saved, see the verification note]: `step`
about 109 us per decision with one game per Batch, about 91 us with 64 games per Batch. So putting many games into
one engine Batch saves only 15-20% on the engine itself. What matters is the Python around it, not the engine call.

### 2.4 The new finding: the convoy effect

The opponent plays its whole turn *inside* the learner's END_TURN step (`PolybotsCombatEnv._play_opponent`). So most
steps are short and about one in eight to ten is long [measured: one env in-process, 300 steps per opponent kind,
under load; scratch run, output not saved]:

| opponent | mean step | p50 | p90 | p99 | steps with an opponent turn | step without / with |
|---|---|---|---|---|---|---|
| champion (numpy, in the worker) | 69 ms | 56 | 106 | 319 | 10% | 55 / 197 ms |
| league snapshot (torch batch 1, in the worker) | 105 ms | 49 | 272 | 1,048 | 13% | 51 / 475 ms |

A synchronous vector env waits for **all** 8 workers every step. Resampling the measured step times, the expected
maximum of 8 steps is 167 ms for the champion (2.4x the mean) and 385 ms for snapshots (3.7x the mean); with 32 envs,
281 and 774 ms [measured, then resampled]. So the workers would sit idle about 60-75% of the time [estimate]. That
is consistent with the 12-14 s gap in section 2.2, but the gap also holds GPU waits, so the true share is open until
the idle profile times `envs.step` on its own. If it holds, it explains two puzzles from the week:

- "CPU half idle, load about 7 of 16" (rust-plan): the workers are waiting, not working.
- **16 envs was slower than 8**: the maximum over more draws grows, and the extra workers fight for throttled cores.

**Intuition.** Picture a convoy that waits at every junction for its slowest truck. If 90% of trucks take one minute
and 10% take five, a convoy of eight nearly always has a five-minute truck, so every junction costs five minutes. If
instead each truck drives the whole route on its own and the convoy only regroups at the end, the slow legs average
out over 128 junctions (law of large numbers), and the wait at the end is short.

Cost per opponent decision under load: about 20 ms for the champion, about 63 ms for a snapshot (a full translate +
encode + extras of the opponent's view plus a batch-1 forward on one CPU thread) [measured, scratch run]. For
comparison, `docs/kevinz-bot.md` gives 0.6 ms per champion decision "on one Mac core" (network, view and features
only; the machine and its load are not stated). The two numbers do not cover the same work for certain, so their ratio is not a
clean machine comparison. Across the comparable
pairs we have, this loaded Intel Mac runs our Python roughly 8-30x slower than an idle Air [rough estimate; the pairs
differ in interface].

### 2.5 Policy forward and batching on CPU

CPU forward, 2 threads, under load [measured: `fwd_batch.py`, scratch run, output not saved]:

| batch | 512 legal slots: ms per call (per sample) | trimmed to 64 slots |
|---|---|---|
| 1 | 12.3 (12.3) | 14.9 (14.9, noise) |
| 8 | 57.7 (7.2) | 44.6 (5.6) |
| 32 | 190 (5.9) | 122 (3.8) |
| 128 | 926 (7.2) | 428 (3.3) |

On CPU batching gives only about 2x and trimming the slots about 2x more at large batches: the CPU is compute-bound
beyond a batch of 8. On a GPU the picture is the opposite: the network is tiny (64 channels x 3 residual blocks on
11x11, about 50 MFLOP per sample [estimate]), so the cost per call is launches and syncs, and bigger batches are
nearly free. The MPS forward was not measured tonight (the GPU was off limits); the main thread's 35-42 ms per step
is an upper bound for forward + bookkeeping at batch 8. The rollout loop also forces several host-device syncs per
step (`bool(torch.all(slot_valid))`, `torch.equal(...)`, `action.cpu()`, a teacher `.item()`, and a per-step `.cpu()`
for `--gamma-per-turn`).

Data transfer is not a problem at our speed: 0.15-0.2 ms per env step through pipes/shared memory on the Air
[source: `docs/azure.md`]. It becomes a cap of about 2-3k SPS on a big box.

### 2.6 A simple model of our SPS, and what limits it where

```
SPS ~= 1024 / (T_rollout + T_update_not_hidden)
T_rollout ~= 128 x (T_main_per_vector_step + E[max over N workers of the env step])
```

With overlap, the sum inside the bracket becomes a max.

- **Kevin's Mac.** Limits in order: (1) throttling and contention; (2) the per-step barrier; (3) the serial main
  thread (MPS forward + syncs); (4) the serial MPS update. Ceiling with today's Python after the cheap fixes: roughly
  100-150 SPS for one run alone [estimate]; best observed about 70 SPS [source: rust-plan, run A alone].
- **Devin's laptop.** Spec unknown; not guessed. The repo has measurements from an M-series Air (not confirmed to be
  Devin's): 360 SPS on an older, lighter recipe with an MPS learner [source: `docs/azure.md`, which says other jobs
  were using most of the CPU at the time; `docs/polybots-engine.md` calls the same comparison idle]. On today's recipe
  perhaps 100-200 SPS [estimate]. Fanless Airs throttle after 10-20 minutes, so a 20-minute benchmark is the real
  test.
- **A cloud box with one GPU and many cores.** First a unit warning: a **vCPU is a hardware thread**, and on most
  clouds two vCPUs share one physical core (SMT/hyper-threading). Our env workers are CPU-bound Python, so physical
  cores are the right unit. Modal bills physical cores (its 16-core container shows 32 hardware threads); Azure's
  NC24ads_A100_v4 has 24 vCPUs, about 12 physical cores; AWS c7a has no SMT, so 32 vCPUs are 32 cores. Here the two
  research passes disagree:
  - The profile pass estimates env capacity of about (vCPUs - 2) x 200-350 steps/s, halved by the barrier, and
    the single main thread becoming the cap at 1-3k SPS. Expected 1-2k SPS with today's code [projection].
  - The resources pass points at the one real measurement: Modal, 16 physical cores, no GPU, 14 envs, the allfeat
    recipe, ran at **155 SPS end to end** (rollout 165, update 187) [measured: `cluster/modal/README.md`,
    2026-12-04, a 2-minute `bench --num-envs 14`]. That is about 10 SPS per physical core, roughly 100x below the
    env-only micro-benchmark of about 1,000 steps/s per core. Scaling from that, with a GPU learner freeing the cores
    the CPU update used, it expects 15-25 SPS per physical core [estimate]: about 180-300 SPS on Azure NC24ads (12
    cores), 250-350 on c7a.8xlarge (32 cores, no GPU, CPU learner), 300-450 on Modal 32 cores + L4.
  - Why they differ: the Modal run includes opponent forwards in the workers, the extras interface, the barrier and
    a CPU learner stealing cores. Which of those dominates is exactly what the idle profile must answer. **Until
    measured, plan with the lower numbers; every cloud figure above about 500 SPS in this report is a projection that
    the only measurement contradicts.**
- **A many-core CPU box with no GPU.** The CPU learner becomes the limit (26-50 s per 1,024 samples on this Mac's CPU
  [measured: run A]; 3.1-3.7 s on the Air with the old interface [source: `docs/polybots-engine.md`, "Speed",
  training on the Mac]). A few hundred SPS end to
  end [estimate]. The AWS account we hold allows only 2-vCPU types: good for spreading evaluations, not for one fast
  training run.

### 2.7 Measurements still missing (all need an idle machine)

- MPS forward latency against batch size and slot width on Kevin's Mac
- The split of the main thread's 35 ms (forward, syncs, copies, infos)
- The update's split (forward, backward, optimizer, old-logprob recompute)
- The extras' cost on the Intel Mac
- One cloud GPU run of the current recipe (the `docs/azure.md` projection of 1.5-2.5k SPS predates the extras, the
  champion and the 22k-float observation)
- Devin's laptop on the real recipe
- The gradient noise scale (section 3.1.8), which tells us how far batching can go before it wastes samples

---

## 3. The options

Each option has: **intuition** (why it works), **literature** (what others report), and **for us** (gain, setup time
with our resources, complexity and bug risk, flexibility).

### 3.1 Within-Python levers

#### 3.1.1 One job per machine and fix the heat

- **Intuition.** The i9-9880H is a 45 W chip; CPU and discrete GPU share one heat-pipe and fan system. When the GPU
  runs the update it heats the shared cooler and macOS lowers the CPU speed limit (20-35% overnight [measured:
  `pmset -g therm`]). Two jobs compete for the same throttled cores and the same GPU queue.
- **Evidence.** Two runs sharing the GPU got about 40 SPS each versus about 70 for one alone [source: rust-plan];
  run D fell from 51 to 15 SPS during two small niced measurement processes [measured].
- **For us.** Free to an evening. Details in section 8. No risk, no change to training.

#### 3.1.2 Remove the per-step barrier (lever 1 in the profile)

- **Intuition.** The convoy (section 2.4): wait once per rollout instead of once per step. Each env collects
  exactly 128 steps at its own pace; the main thread runs a batched forward over envs that are ready.
- **The catch on MPS.** The MPS forward costs about the same per call whatever the batch (launches and syncs, about
  35-42 ms of main-thread time per call at batch 8 [measured upper bound]). Forwarding "whichever envs are ready" means
  more calls with smaller batches, which can eat the gain. The standard answer is EnvPool's knob: wait for the first
  *k* of *N* envs (`batch_size < num_envs`), so each forward still carries k games while the slowest N-k are left
  behind. Run the small-batch forward on the CPU (12 ms at batch 1, 58 ms at batch 8 under load, section 2.5) as an
  alternative. Measure both before trusting the gain below.
- **Literature.**
  - EnvPool (Weng et al., NeurIPS 2022 Datasets and Benchmarks) has an async mode that returns the first
    `batch_size` of `num_envs` envs to finish.
  - Sample Factory (Petrenko et al., ICML 2020) double-buffers so inference never waits for the slowest env.
  - DD-PPO (Wijmans et al., "DD-PPO: Learning Near-Perfect PointGoal Navigators from 2.5 Billion Frames", ICLR 2020)
    preempts stragglers once most workers are done.
  - PufferLib uses a pooled vectorization with the same idea.
- **For us.** M: 1.2-2x, C: 1.5-2x [estimate; the Mac figure was 1.5-2.5x before allowing for GPU waits inside the
  12-14 s gap and for smaller MPS batches, and stays low-confidence until the idle profile]. 1-2 weeks. Medium risk:
  a custom vector env, per-env buffers, and care with SAME_STEP autoreset semantics and GAE bootstrapping per env.
  Does not change learning if every env still contributes exactly 128 consecutive steps. Our problem is stragglers;
  per-call Python synchronization overhead (the problem PufferLib's vectorization is designed around) matters only at
  thousands of steps per second, far above our 50 SPS [estimate].

#### 3.1.3 Several games per worker (lever 2)

- **Intuition.** A worker's per-step time becomes a sum of K games, which is smoother than one game. Fewer processes
  also means less per-process overhead and memory (each worker is about 0.35-0.4 GB [measured]).
- **For us.** M: 1.1-1.2x [estimate]. 2-3 days. Low risk (each game stays bit-identical). A natural stepping stone to
  the actor design in 3.2.

#### 3.1.4 Central batched inference for league snapshots (lever 6, SEED-style)

- **Intuition.** Snapshot opponents run a batch-1 torch forward on one CPU thread inside each worker, which is the
  1-second tail. Instead the env hands "opponent to move" back to the trainer, which runs one batched GPU forward for
  every game whose opponent is to move.
- **Literature.** SEED RL (Espeholt et al., ICLR 2020) moves all inference to the accelerator so actors only step
  envs. Sample Factory's separate policy workers do the same on one machine.
- **For us.** M: 1.2-1.5x, C: 1.5x [estimate]. 1-2 weeks; medium risk (changes the env protocol). The champion is
  already cheap (0.6 ms per decision for its own network and features [source: `docs/kevinz-bot.md`]), so it need
  not move. Cheaper alternatives: an ONNX Runtime (section 3.4 says why it is faster) or
  trimmed (`POLYVISION_POLICY_TRIM=1`, approximate, not bit-exact) batch-1 forward, 1.1-1.2x in 1-3 days; or a lower
  snapshot share, which changes the curriculum and therefore training.

#### 3.1.5 Get the rollout/update overlap back on MPS, and cut device syncs (levers 3-5)

- **Intuition.** Two resources (GPU, CPU workers) should be busy at the same time. Since CHANGELOG 127 the update
  runs while workers idle. Options: a learner process that owns MPS while the rollout forward runs on CPU; a
  lock-serialized thread; or `--overlap-rollout` (one half of the envs steps while the other half's forward runs,
  currently exclusive with `--async-update` and trim). Separately, each host-device sync stalls the CPU until the GPU
  queue drains; moving rollout sanity checks to the CPU masks that already exist and doing one copy per rollout
  instead of one per step removes several stalls per step.
- **For us.** 1.1-1.15x from overlap, 1.1-1.25x from `--overlap-rollout`, 1.05-1.15x from fewer syncs [estimate].
  Days each, low-medium risk, no change to learning (lag stays 1).

#### 3.1.6 Update tuning: epochs, minibatches, rollout size (levers 8, 9)

- **Intuition.** Every PPO knob trades "squeeze more learning out of each sample" (more epochs, smaller minibatches)
  against "go faster in wall time" (fewer epochs, bigger minibatches). There is no free lunch here.
- **Literature.** Andrychowicz et al., "What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical
  Study" (ICLR 2021) found epochs and minibatch size among the influential choices; more envs per iteration can hurt
  sample efficiency per step unless other settings are adjusted. Huang et al., "The 37 Implementation Details of
  Proximal Policy Optimization" (ICLR Blog Track 2022) is the checklist when changing these.
- **For us.** On MPS the update is about 10-15% of the iteration, so 1.05-1.1x; on a CPU learner (run A, update was
  the whole critical path) up to about 2x [estimate]. Flags exist; hours of effort. **This changes training**, so
  judge it by win rate per wall-clock hour, not SPS. A bigger rollout (more steps or envs) is about 1x on the Mac (16
  envs measured slower) and up to 1.3x on a cloud box.

#### 3.1.7 Mixed precision, torch.compile, CUDA graphs (levers 10, 11)

- **Intuition.** Mixed precision (Micikevicius et al., "Mixed Precision Training", ICLR 2018) runs matrix math in
  16-bit on tensor cores: it helps only when arithmetic is the cost. `torch.compile` fuses operations; with CUDA
  graphs (`mode="reduce-overhead"`) the whole forward replays as one launch, which attacks the launch-bound cost of a
  tiny network.
- **For us.** Precision: about 0 on the Mac (untested on AMD MPS), 1.3-2x of the update only on T4-class GPUs; fp16
  noise about 0.001, bf16 about 0.01 [source: `docs/azure.md`]. `--update-precision` exists. Compile/graphs: not on
  MPS (support is limited; hedged, test before relying on it); 1.3-2x of the rollout forward on CUDA at fixed shapes
  (trim buckets of 32) [estimate]; 3-5 days; watch for recompiles.

#### 3.1.8 Measure the gradient noise scale (how much batching is useful)

- **Intuition.** A minibatch gradient is the true gradient plus noise. Below the **critical batch size** (roughly
  B_noise = tr(Sigma)/|G|^2), doubling the batch nearly halves the steps needed: free speed on parallel hardware.
  Above it, doubling the batch barely helps: wasted samples. B_noise grows during training.
- **Literature.** McCandlish, Kaplan, Amodei et al., "An Empirical Model of Large-Batch Training" (arXiv 2018). OpenAI
  Five's huge batches were justified by Dota's very large noise scale (Berner et al. 2019).
- **For us.** A roughly 50-line diagnostic comparing gradient norms at two batch sizes [estimate]. If our critical
  batch is around 10k, our 1,024-sample updates are deep in the noisy regime and bigger batches on a GPU are nearly
  free speed; if around 1k, they are not. This is the principled answer to "how much should we batch", and it costs
  a day.

#### 3.1.9 Already done, and things that do not help

Done: torch threads (3 in the winter launchers `cluster/winter/long_c.sh` and `long_d.sh`, 4 by default in
`cluster/cloud/train.sh`; `OMP_NUM_THREADS=1` in workers); legal padding trim and compact legal infos (update 1.9-2.3 s
to 1.6-1.7 s per 1,024 on the Air, about -15 to -30% [source: `docs/azure.md`, "Speed on the Mac" table]);
shared-memory privileged observation. Not worth it now: observation
compression (only matters above about 2k SPS), caching (states rarely repeat), shrinking the catalog or network
(the net is already small).

### 3.2 Architecture: actors, learners and how fast systems are arranged

The systems below are the "design patterns" of fast RL. Learning them is worth it even if we never adopt one whole.

| System | Core idea | Reported speed | What we take |
|---|---|---|---|
| A3C / A2C (Mnih et al., ICML 2016) | Many CPU workers; A2C waits for all and does one batched update | multi-core CPU Atari | We are A2C-shaped already. Lesson: sync + batched usually beats async, **unless step times are uneven** (ours are) |
| IMPALA (Espeholt et al., ICML 2018) | Actors send trajectories, not gradients, to one GPU learner; V-trace corrects policy lag | about 250k frames/s with many CPU actors and one learner [source: IMPALA paper, arXiv 1802.01561] | V-trace if we push lag beyond 1-2 |
| SEED RL (Espeholt et al., ICLR 2020) | Inference moves to the accelerator; actors only step envs | about 2.4M frames/s on Atari with a TPU [source: SEED RL paper, arXiv 1910.06591] | Central batched opponent inference (3.1.4) |
| Sample Factory (Petrenko et al., ICML 2020) | Rollout workers, policy workers, learner; shared-memory buffers; double-buffered sampling | over 10^5 frames/s on one machine with one GPU [source: arXiv 2006.11751] | The closest single-machine blueprint: shared buffers + two env groups per worker |
| Podracer (Hessel et al., arXiv 2104.06272, 2021) | Anakin: env in JAX on the chip. Sebulba: CPU threads step big env batches, accelerator infers and learns | TPU scale | **Sebulba is our realistic target** once a batched Rust env exists |
| EnvPool (Weng et al., NeurIPS 2022 D&B) | C++ thread pool, no GIL, no pipes, preallocated batch buffers, async first-N-ready | about 1M Atari frames/s on a DGX-A100 (env only); about 2.8x subprocess envs on a laptop [source: arXiv 2206.10558] | Copy its interface in Rust: fixed-shape buffers, `send`/`recv`, env ids per batch |
| PufferLib (Suarez, arXiv 2406.12905; PufferLib 2.0, RLC 2025) | Flatten all spaces into one array; fast multiprocess vectorization; v2: envs in plain C | 300k-1.2M SPS training on one GPU with C envs (v2) [source: PufferLib 2.0, RLJ vol. 6, pp. 1378-1388; https://puffer.ai/blog/2.0/]. No checked v1 figure | Keep the env dumb native code returning flat arrays |
| CleanRL fast variants, Cleanba (Huang et al., JMLR 2022; Cleanba ICLR 2024, arXiv 2310.00036) | Same PPO, EnvPool env, JIT-compiled update; Cleanba is Sebulba-style and reproducible | | Most code-compatible path for a CleanRL-derived trainer; reproducibility of async runs matters for our eval rules |

#### Intuitions worth remembering

- **IMPALA and V-trace.** "Trust stale data less, but never so little that you throw it away": clipped importance
  weights between the current and behaviour policy, truncated at 1, scale the value targets and the policy gradient.
- **Decoupled PPO.** Hilton, Cobbe, Schulman, "Batch size-invariance for policy optimization" (NeurIPS 2022):
  importance-weight against the (stale) behaviour policy, but clip against a separate "proximal" policy (for example
  an EMA of recent weights). About 30-80 lines [estimate]; the safe path if we ever run several rollouts in flight.
- **SEED.** Accelerators are good at big batches and bad at batch 1, so never give them batch 1.
- **Double-buffered sampling.** Split each worker's envs into two groups; while group A waits for actions from the
  GPU, group B steps on the CPU. Neither resource waits.
- **Sebulba vs Anakin.** If the env can be written as array code, put everything on the chip (Anakin). If not (ours
  cannot, see 3.3), use a few host threads that each step a large batch of native envs (Sebulba).

#### For us

- On the Mac: too few cores for a multi-actor design; take the single-machine ideas (3.1.2-3.1.5).
- On a cloud GPU box: order of value is barrier removal, then overlap (`--async-update` already works on CUDA), then
  central opponent inference, then several actor processes (lifts the single main thread's 2-3k SPS cap, needs
  V-trace or decoupled PPO beyond lag 1-2; 2-3 weeks), then observation compression, then Rust [estimate].
- Adopting a whole library (Sample Factory, PufferLib) is hard because of our custom legal-action slots, privileged
  critic and league opponents. Borrow ideas, not code.

### 3.3 Env backbone: what language runs the env step

First, the five things that make code fast. Every option below wins through some of these, and keeping them apart is
the main lesson:

1. **Interpreter overhead per element.** CPython spends roughly 50-100 ns of bookkeeping per bytecode. Our encoder
   touches thousands of values per step through Python loops and dicts. Compiled code (Rust, C++, numba, Cython) or one
   big numpy call does the same work in a few ns per element.
2. **Crossing a boundary.** Pickling infos, copying through pipes, waking a process, a Py4J socket: each costs per
   call. Fewer, bigger calls win.
3. **Batching for the accelerator.** Fixed launch latency per kernel; tiny network; so more games per forward.
4. **Parallelism.** Python needs processes because of the GIL; Rust/C++ can release the GIL and use threads
   (`engine_fast` already does).
5. **The learner.** If the update is the limit, none of the above shows in SPS.

#### (a) Stay in Python, restructure

- **What.** A few actor processes each stepping many games, batched policy and opponent forwards, shared-memory
  rollouts, numpy vectorized across games where natural, numba `@njit` for the 2-3 hot loops that do not vectorize
  (never `fastmath`: outputs must stay bit-identical). Intuition for numba: it compiles one Python function to machine
  code the first time it is called, using the types it sees, so a loop over numpy arrays runs at C speed without
  leaving Python. It only works on plain numbers and arrays, not on dicts or our objects, which is why it suits a few
  hot loops and not the whole encoder.
- **Why fast.** Reasons 2 and 3, plus 1 in the numba spots.
- **For us.** 1-3 weeks. Mac 60-110 SPS [estimate]; on cloud it spreads inference across actors. Low-medium risk;
  fully debuggable. Highest flexibility (a new feature is a Python edit). Limit: Python per-game work is still about
  0.5-1 ms per step per core [measured on the Air]. Do not attempt a full structure-of-arrays rewrite in Python: that
  is as big as the Rust work.

#### (b) Rust hot path via PyO3/maturin, ending in a Rust batched vector env

- **What.** A crate (`polyai_fast` in the rust-plan) that reads `engine_fast`'s numpy outputs and writes observation,
  legal ids, slots and features into preallocated buffers. End state: one call `step(actions[N])` advances N games
  (engine, encoder, reward, rush bot, autoreset), releases the GIL, spreads games over threads with rayon, returns
  stacked arrays EnvPool-style.
- **Why fast.** All five reasons: compiled loops (about 50-100 us per step all in vs 930 us on the Air, 10-20x
  [estimate, rust-plan]), no pipes, one process with threads, forwards over 64-512 games.
- **For us.** Milestones 0-2 about 3 weeks; full plan 6-12 person-weeks [source: rust-plan estimate], perhaps 4-8
  calendar weeks for two students plus Claude [estimate]. Mac: a few hundred SPS if one MPS forward can serve 32-64
  games at about the batch-8 cost (section 4 shows the arithmetic) [estimate, unmeasured]; cloud: env 10-20x faster,
  so SPS is then set by the GPU learner and the main thread (rust-plan projects 3-5k; a projection, never measured
  on our recipe); search 2-4x [estimate]. Medium risk: silent drift between Python and Rust outputs, which
  the existing golden traces largely guard against. Ongoing cost: every feature written twice until Python retires.
- **A Rust-specific trap.** Holding a borrowed numpy slice while the GIL is released is debated as unsound
  [source: https://github.com/PyO3/rust-numpy/issues/497]. Design from day one so that Rust owns the buffers and
  hands out read-only views, or copies inputs before releasing the GIL.

#### (c) C++ via pybind11, or EnvPool's framework

Same speed reasons as Rust. But our engine is Rust, so C++ adds a Rust-to-C++ bridge, two native toolchains, and no
memory safety. No gain over Rust. Borrow EnvPool's *design* (async ready-batch, buffers written once, autoreset
inside the native step), not its code. **Not recommended.**

#### (d) A JAX-native env (Pgx, gymnax, PureJaxRL, Craftax style)

- **Why fast.** The whole loop compiles to one XLA program; `jax.vmap` turns one-game code into 10,000-game code; no
  host-device copies. Pgx: 10-100x over Python game libraries [source: arXiv 2303.17503]. Craftax: about 250x over
  Crafter, PPO reaching about 90% of optimal on Craftax-Classic with 1B interactions in about an hour on one GPU
  [source: arXiv 2402.16801]. PureJaxRL: about 10x from compiling one agent end to end; the headline 1000-4000x comes
  from training many agents in parallel [source: https://github.com/luchris429/purejaxrl and the blog].
- **Why not for us.** (1) Static shapes: variable units, cities, legal moves, map sizes all padded to a maximum; the
  Lux AI JAX port JUX notes throughput tracks the buffer size [source: https://github.com/RoboEden/jux]. (2) Branchy
  rules: each `if` becomes a `where` that computes both branches for every game; Polytopia's rules are far branchier
  than Pgx's hardest games. (3) **Rules ownership**: a rewrite needs Midjiwan's unit and tech numbers, which we must
  never read or copy; a reimplementation from public knowledge would diverge from the real game. (4) No JAX backend
  for the Mac's AMD GPU. 3-6+ months, very high bug risk (a second rules engine to keep in parity forever), hard
  debugging inside `jit`. **Not recommended.**
- **A realistic variant (d').** `engine_fast` ships a CUDA backend [source: engine package metadata]: `Batch(backend=
  "gpu")`, `device_arrays()` as CUDA arrays, `step_device(actions)`, `queue`/`restart_finished`. If our encoder were
  batched torch ops on those arrays, the whole rollout would stay on the GPU, with the real engine and in PyTorch.
  Limits: CUDA wheel for compute capability 8.6-8.9 only (A10, L4, RTX 30/40), not on either Mac, action-table calls
  CPU-only, fixed per-game storage. 3-6 weeks plus a parity harness [estimate]. Worth a 2-3 day spike once training
  is on an L4/A10-class GPU, and only after the native encoder exists.

#### (e) Java (Tribes over Py4J, JNI, GraalVM)

The Phase 1 bottleneck was the Py4J socket and JSON (legal-action parsing 1.38 s to 0.03 s after batching calls
[source: CHANGELOG]). JNI or GraalVM native-image could remove the socket, but Tribes is a research
re-implementation, not the real rules; combat moved to polybots for exactly that reason. **No reason to go back.**

#### (f) Others

Mojo (young; I have not checked its current state), Go (cgo + a second GC, no numpy story), Zig (tiny community, no
gain over Rust), Julia (a second runtime and compile latency). None beats Rust when the engine is already Rust.

#### Backbone comparison table

All gains are estimates against today's pipeline.

| | (a) Python restructure + numba | (b) Rust PyO3, then batched env | (c) C++ / EnvPool | (d) JAX rewrite | (d') engine GPU + torch encoder | (e) Java Tribes |
|---|---|---|---|---|---|---|
| Env-side speedup | 1.5-3x | 10-20x | about Rust | 100x+ in theory | large | n/a (wrong rules) |
| Kevin's Mac end-to-end SPS | 60-110 | a few hundred if the MPS forward is launch-bound (unmeasured) | about Rust | not on Mac | not on Mac | n/a |
| Cloud 1 GPU SPS | 180-450 today, more with several actors (projections of 2-4k are contradicted by the only measurement, 2.6) | env no longer the limit; learner-bound (3-5k is a projection) | about Rust | ? | possibly above (b), unmeasured | n/a |
| Setup time (2 students + Claude) | 1-3 weeks | 3 weeks (M0-2), 4-8 weeks full | Rust + 1-2 weeks | 3-6+ months | 3-6 weeks | n/a |
| Bug risk | low | medium (parity harness exists) | medium-high (memory safety) | very high (second rules engine) | medium-high | n/a |
| Debuggability | best | good with Rust tests | worse | hard (jit) | medium | n/a |
| Readable for successors | best | good if kept plain | fair | poor for rule logic | fair | n/a |
| Changing obs/reward/action | trivial | recompile + traces | recompile + traces | hard (static shapes) | rewrite in torch ops | n/a |
| Batching many games | processes | threads, one call | threads | vmap | device batch | n/a |
| PyTorch fit | native | zero-copy numpy | zero-copy numpy | switch to JAX | native CUDA tensors | n/a |
| Rules ownership | uses engine | uses engine | uses engine | **blocked** | uses engine | wrong rules |

### 3.4 Network and inference

- **Kevin's Mac (Intel + AMD via MPS).** MPS made the update 2.6-5x faster than the CPU on this Mac (26-50 s to
  about 10 s per 1,024 [source: rust-plan, overnight notes]) and tripled end-to-end SPS on the Air (122 to 360
  [source: `docs/azure.md`]). MPS compiles kernels
  per shape, so varying shapes hurt; that is why trimming rounds to multiples of 32. Official PyTorch stopped shipping
  Intel-macOS wheels after 2.2; recent builds for AMD MPS on Intel are unofficial community builds [source: PyTorch
  Forums thread "MPS support for Intel macs with Metal 3 compatible AMD graphics cards?" and
  https://github.com/paperniuk/torch-mps-amd]. This is an aging, fragile platform: do not invest money in it.
- **MLX** (https://github.com/ml-explore/mlx) is Apple's array framework for Apple-silicon unified memory. Not on the
  Intel Mac; would mean a second network and checkpoint format. Only interesting if Apple-silicon Macs become the
  main trainers, and even then PyTorch MPS is cheaper.
- **torch.compile / CUDA graphs**: real gain on cloud CUDA for the rollout forward (3.1.7). **TorchScript** is in
  maintenance mode (hedged); do not start new work on it.
- **ONNX Runtime** for frozen opponents (champion, league snapshots) in actors. Intuition: eager PyTorch runs a
  network one operation at a time, and for each operation Python dispatches a call, checks types and allocates an
  output. At batch 1 that bookkeeping costs more than the arithmetic. ONNX Runtime receives the whole graph ahead of
  time, fuses neighbouring operations (convolution + batch norm + ReLU become one kernel), plans memory once and runs
  without Python in the loop. It also avoids importing torch in the worker. 1.5-3x over eager at small batch
  [estimate, unverified]. Adds an export step and parity checks.
- **The network is not the bottleneck.** 64 channels x 3 blocks is small. Making it smaller buys nothing on a GPU;
  making it bigger (for larger maps, section 6) will eventually make a real GPU worthwhile.

### 3.5 Hardware and compute (summary; full detail in section 8)

- Our workload wants **many CPU cores and a modest GPU**, not a big GPU. Every GPU marketplace pod with a 4090 and 6-16
  vCPUs would leave the GPU idle.
- Free first: thermal fixes, Devin's laptop, Farmshare GPU nodes (16 CPUs + 1 GPU, 24 h), student credits.
- Cheapest proven rental: Modal 16 cores, **$1.8 per 1M steps, 155 SPS** [measured in a 2-minute benchmark].
  Cheapest on paper: AWS c7a.8xlarge Spot (32 physical cores) at about $0.60-0.67/h, about $0.5-0.75 per 1M steps, or
  Azure Spot NC24ads A100 (24 vCPU = about 12 physical cores) at about $0.68/h, about $0.6-1.0 per 1M steps
  [estimates], both needing account upgrades and quota requests.
- Buying (a 16-core desktop or an M5 Pro Mac mini, about $1,700-2,300) only pays off after hundreds of millions to
  billions of steps; rent until the scaling check says long runs help.

### 3.6 Faster to a strong bot without more SPS: sample-efficiency levers

Kevin's real goal is the fastest path to a strong bot, and SPS is only one factor: **win rate per hour = (steps per
hour) x (win rate gained per step)**. The levers in 3.1-3.5 raise the first factor. The ones below raise the second,
and some are already half-built in this repo. If the scaling check (rank 1) comes back flat, these come first.

| Lever | Intuition | Literature | In this repo | For us |
|---|---|---|---|---|
| **Behaviour cloning (BC) / distillation from a strong bot** | Copying a good player's choices is plain supervised learning: every sample says "this was the right move", while RL must discover it from a win or loss many moves later. A cheap, strong starting point | AlphaStar started from supervised learning on human games before RL (Vinyals et al., Nature 2019) | Done for the champion: `docs/distillation.md` (the champion itself took 7.7B training samples [source: that doc]; distilling it cost a few CPU-hours). Human-game BC is built (`tools/human_bc.py`) but blocked on data | Already the base of s11. A second round, from the champion **plus search**, is the natural next step |
| **DAgger** | Pure BC learns only on the expert's states; once the student drifts, it meets states the expert never showed it. DAgger lets the student play, asks the expert what it would have done in the student's states, and trains on those | Ross, Gordon & Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning", AISTATS 2011 | The champion already runs inside our env as an opponent, so it can be queried on our engine; but it was trained as Bardur only, so its labels for an Oumaji learner's states are off its training distribution | A few days on top of the distillation pipeline [estimate]; no SPS change |
| **Kickstarting / teacher KL** | Add a term to the PPO loss that pulls the student toward a teacher's action distribution, with a weight that decays. Early on the student gets dense guidance; later RL is free to surpass the teacher | Schmitt et al., "Kickstarting Deep Reinforcement Learning", arXiv 1803.03835 | `--teacher` and `py_rl/cleanrl/cleanrl/teacher_kickstart.py`; `COACH_ANCHOR` (a KL toward the start checkpoint, off in runs C/D) | Hours to try as an experiment; judge by win rate per hour |
| **Search distillation (expert iteration)** | A search (like f3) plays better than the raw network because it looks ahead. Train the network to imitate the search's choices, then the better network makes the search better, and repeat. The "thinking slow" teaches the "thinking fast" | Anthony, Tian & Barber, "Thinking Fast and Slow with Deep Learning and Tree Search", NeurIPS 2017; AlphaZero (Silver et al., Science 2018) | f3 search and its champion-reply model exist (`docs/winter/search.md`) | Costly per sample (seconds per search decision), so this is where a Rust search pays off first [estimate] |
| **PFSP (prioritized fictitious self-play)** | Sample league opponents in proportion to how often they still beat you, so training time goes to opponents you can learn from, not ones you already crush | Vinyals et al., Nature 2019 (AlphaStar league) | League snapshots exist; sampling is not prioritized | Days; changes the curriculum, so it is an experiment |

None of these change the speed numbers above; all of them change what is learned, so each is an experiment judged by
the frozen stage evaluation (section 7.2).

---

## 4. Rust versus the alternatives (Kevin's question)

`docs/winter/rust-plan.md` already made the central point and everything tonight agrees: **the engine is not the
cost; our per-game Python is, plus the fact that the network runs on small batches.** Rust is the best tool to fix
both at once, but timing matters.

### Why Rust beats the other compiled options for us

- **The engine is already Rust/PyO3.** One toolchain (cargo, maturin), one way of handing numpy buffers to Python,
  abi3 wheels built exactly like `engine_fast`. C++ would add a second native language and a bridge.
- **Memory safety without a garbage collector.** No use-after-free or data races in safe code. For two students and
  successors maintaining it, that removes the worst class of native bugs.
- **Mature ecosystem.** PyO3, rust-numpy, maturin, rayon, the maturin GitHub Action.
- **It keeps the real rules.** Unlike a JAX rewrite, it calls the real engine, so rules ownership is not an issue.

### Why Rust should not be the next thing we do

1. **On this Mac its gain is uncertain, not capped.** A batched Rust env changes the arithmetic, because the MPS
   forward costs about the same per call (launches and syncs), not per sample. Per 1,024 samples:
   `SPS ~= 1024 / (1024/N x T_forward(N) + T_update + T_env)`, where N games share one forward. With
   T_forward about 40 ms if it stays launch-bound (the measured batch-8 upper bound), T_update 1.5-3 s [measured: run
   D] and T_env about 0.1 s (1,024 x 50-100 us [rust-plan estimate]): N = 8 gives 1024 / (5.1 + 1.5..3) = 120-155
   SPS; N = 32 gives 1024 / (1.3 + 1.5..3) = 240-360 SPS; N = 64 gives 280-470 SPS [estimate]. The update alone caps
   it at 340-680 SPS. The whole result hangs on whether T_forward really stays flat from batch 8 to batch 64 on this
   AMD GPU, which is the first missing measurement in section 2.7. Today's Python cannot use large N because each
   game costs about 20 ms of Python per step under load, so 8 workers supply at most a few hundred steps per second
   before the barrier; that is why the Python fixes top out near 100-150 SPS [estimate] while Rust might not.
   This argument is therefore about *size of gain*, and it does not by itself justify waiting. The next two do.
2. **It would port the wrong encoder.** Today's encoder goes engine view, then Tribes translation, then a
   Tribes-format observation. Section 6 shows that format cannot express naval units, special tribes, other sizes or
   more than 2 players. A Rust port of it gets thrown away at S1.
3. **Features still change weekly.** Every change would be written twice. Freeze the spec for a stage, then port.
4. **The Mac is the wrong place to bank on.** It throttles to 20-35% of its CPU speed limit under sustained load and
   runs an unofficial PyTorch build for its AMD GPU (section 3.4). A Rust gain measured there is hard to reproduce
   and may not last.

### When Rust becomes first priority

- Long runs move to a cloud GPU box and the profile shows the env (not the learner, not the main thread) as the limit.
- The search becomes the product: for live games, seconds per turn matter, and Rust speeds up search directly (2-4x
  [estimate, rust-plan]). This is the one case where milestones 0-2 could start before S1, scoped to what the search
  needs.
- The native encoder (S1) is stable and its golden traces exist.

### Rust versus the others in one line each

- **vs Python restructure:** Python restructure first (weeks, helps the Mac now); Rust later (more weeks, helps the
  cloud).
- **vs C++/EnvPool:** same speed, worse fit. Take EnvPool's interface design into Rust.
- **vs JAX:** JAX could be faster in theory, but needs a second rules engine we are not allowed to write from the
  rule data, plus a framework switch. No.
- **vs engine GPU backend (d'):** a complement, not a competitor; a spike once we train on sm_86-89 GPUs, after the
  native encoder.
- **vs Java:** wrong rules. No.

---

## 5. Robustness and maintainability

A fast pipeline that silently computes something different is worse than a slow one: a speed change that changes
learning is a hidden experiment. The defences, roughly in order of value:

1. **Golden traces.** `tools/polybots_golden.py` and `tools/tests/test_polybots_speed.py` already record fixed-seed
   real games as digests of every env output (697 steps). Any new path (vector env, Rust, native encoder) must match
   digest for digest, or the difference must be explained and the contract bumped. Add traces for the extras
   interface, the champion opponent, and, as the stages widen, other sizes, tribes and seat counts.
2. **Shadow (differential) mode.** Ship each new piece behind a flag with a `..._VERIFY=1` mode where both paths run
   and the first differing element is printed. `polybots_fast_policy.py` already has such a runtime mode
   (`POLYVISION_FAST_POLICY_VERIFY`); `polybots_fast_encoder.py` counts its fallbacks in `STATS` (so a check cannot
   pass by silently falling back everywhere), and `tools/check_fast_paths.py` plus `tools/tests/test_fast_encoder.py`
   check its equivalence offline. Run a verify mode for the first few thousand steps of every run.
3. **Recorded states.** Export a few thousand positions from real training and evaluation games and compare every
   output array element by element.
4. **Property tests** (hypothesis in Python, proptest in Rust): every legal id maps back to an engine move; mask bit
   count equals slot count; features are finite; the privileged view is a superset of the player's view; a seed gives
   identical outputs regardless of which other games share the batch.
5. **Floats.** Same order and precision as the reference (float64, cast to float32 once). Never `fastmath`.
6. **Contracts.** Bit-identical outputs move no contract version. Any intentional change bumps the contract and gets a
   CHANGELOG entry (CLAUDE.md rule 5).
7. **A named observation spec.** Every feature group declares its plane, scalar and legal-feature names (the pattern in
   `polybots_extra/__init__.py`). The checkpoint stores the names; the contract fingerprint becomes a hash of (names,
   engine `RULES_SHA256`, encoder version), and a mismatch prints a readable diff ("missing feature terrain.ice")
   instead of an opaque `+marker` string.
8. **One typed run config.** There are about 125 distinct `POLYVISION_*` names in Python files, about 155 counting
   shell, `.env` and `.sbatch` files [measured by a reviewer at commit 78949d45 with
   `git grep -hoE 'POLYVISION_[A-Z0-9_]*[A-Z0-9]' -- '*.py' | sort -u | wc -l`; the count depends on scope]. Replace them with a dataclass or YAML saved into the checkpoint metadata (sizes, presets, tribes,
   seats, opponent mix, reward terms, feature groups), with env vars as overrides only. This ends "what did run C
   actually use?" archaeology.
9. **CI that works without the native crate.** Python-only CI keeps passing; Rust tests and parity checks run when
   the crate is importable.
10. **Speed changes reported separately from learning changes.** A PR either changes speed (and proves bit-identity)
    or changes learning (and shows win rates). Not both.

**What to avoid.**

- Two "current" encoders for long. Freeze the legacy Tribes path for old checkpoints and the live bot; new work only
  on the native path.
- Optimizations that are approximate by default (for example the policy trim) without a label in logs and configs.
- Async beyond lag 1-2 without an off-policy correction.
- Clever code without a plain reference implementation next to it. The Python reference is documentation.
- Benchmarks on a loaded, throttled machine reported as absolute numbers.

---

## 6. Flexibility and completeness

### 6.1 Where we are versus the goal

Goal: any map size and type, any tribe vs any tribe, adapt once the opponent tribe is known, all legal actions,
more than 2 players.

**The engine already supports the target** [source: engine API; measured under load with random play]: board sides 8
and 11-30, 2-4 seats, tribe ids 2-17 including the four special tribes, six map presets. 4-seat 30x30 games and
2-seat Archipelago games ran with zero refusals. It has its own per-size action table (39,784 slots at 11x11, 996,396
at 30x30) and each move row is `(kind, source, target, option, opponent)`: already a factorized action description.

**The network is closer to general than it looks**: a convolutional trunk with global average pooling, and actions
scored from type embedding + features gathered at source and target tiles. **The input plumbing is not.**

| Capability | What blocks it today | What it would take |
|---|---|---|
| Any board size | `spatial_agent.py` hard-codes `BOARD_WIDTH = BOARD_HEIGHT = 11`, the reshape and the coordinate gather; level pool and catalog are 11x11 | Dynamic H/W, integer tile gather, mean+max pooling plus a size scalar (the Lux AI recipe), drop the flat catalog |
| Catalog tied to size | `GlobalActionCatalog`: at least 5 x tiles^2 ids (move + 3 capture + attack = 73,205 at 11x11); about 6.4 x tiles^2 with the coach recipe's extra actions, 93,454 at 11x11, roughly 4-5M at 30x30 [computed from `register_env.py`] | Describe each action by the engine row instead of a global id |
| 512 legal-slot cap | `LegalOverflowError` | Raw engine moves per decision under random play: 11x11 max 472, 16x16 Archipelago max 700 [measured under load; scratch run, output not saved]. Pad per batch, remove the cap from the contract |
| Unit types | Naval, scouts and special units drawn as warriors; several units excluded from TRAIN | Unit-kind embedding over engine ids |
| Techs, terrain, resources | Some techs not offered; ice/wetland/mangrove mapped to other terrain; some resources dropped | Embed by engine id from the engine's tile planes |
| Own tribe (16) | Special tribes shown as Bardur | Tribe embedding, FiLM conditioning |
| Opponent tribe + adaptation | Partly there (`enemy_tribe_*`, `met`, inferred techs); champion is Bardur only | Explicit "unknown" token before contact, train against every tribe, memory |
| More than 2 players (engine ceiling: 4 seats) | All opponents folded into "side 1"; reward keyed "0"/"1"; league two-seat; `other_views` shows only the next seat | Seat-relative encoding, opponent set encoder, N-player reward, N-1 league sampling, multi-view critic |
| Cities on big maps | `MAX_OWNED_CITIES = 9` | City tokens or per-tile city planes |
| Map type | Presets accepted but no naval actions | Naval vocabulary + map-type embedding (the most expensive axis: a whole sub-game) |
| Game modes | Only Might used; other mode ids not verified | Mode embedding + mode-specific reward |
| Horizon 20 | Turn divided by `MAX_TURNS`, clamped at 19 | Absolute turn + optional turns-remaining (`GAME_TURNS` half done) |
| Scalar scales | Fixed divisors (cities/6, ...) | Log scaling or running normalization |
| Wrapper rules | Six Phase 1 restrictions (`RULES_OFF`) | Off in the native env |
| Extra actions | Many kinds opt-in or absent | Descriptor actions offer every engine row (except Resign/EndMatch) by default |
| JVM dependency | Every polybots worker starts the Java Tribes wrapper for its catalog and settings | The native encoder removes the JVM: faster start, less memory, fewer failure modes |

**The key insight:** the translation layer is a real time cost (12% of env time directly, and it forces the
Tribes-format encode that costs another 28%) and the biggest completeness blocker. The fix for both is one
component, a native encoder. Two cautions so its speed gain is not oversold: a numpy encoder still has to build the
mask, slots, features and privileged view, so those get cheaper by an unknown factor rather than vanishing; and the
largest bucket, "other" at 38% (mostly the 8 extra-input groups), is untouched unless S1 re-specifies the extras on
engine arrays or drops the ones that do not earn their cost. Rust-plan treats the extras as a separate milestone
(M4); in this report they are part of S1.

**Seat ceiling.** The engine accepts 2-4 seats [source: engine API]. The real game allows more players on larger
maps (we believe well beyond 4 on the biggest map sizes, but did not check the exact number: unverified). So "more
than 2 players" is achievable up to 4 with our code changes alone; going beyond 4 would need a change to the
engine, which we do not own.

### 6.2 Architecture choices that generalize

- **Size-independent trunk (convolutions + global pooling).** A convolution is a small filter with the same weights at
  every position, so it does not care how many positions exist; only flattening ties a net to a size. Precedents:
  Lux AI Season 1 winner (Toad Brigade) trained one fully convolutional ResNet on 12-32 maps, zero-padded to 32x32,
  masking after each convolution, plus a board-size feature [source:
  https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021]; "Train on Small, Play the Large" (Ben-Assayag & El-Yaniv,
  arXiv 2107.08387) transferred small-board training to large boards. Caveat from the microRTS winner (Goodfriend,
  arXiv 2402.08112): size-independent architecture does not make the agent good at an unseen size; you still train at
  that size. Receptive field: 3 blocks of 3x3 convs see about 7 tiles each way, fine at 11x11, local at 30x30; add a
  downsample-upsample (U-Net) or attention above about 16x16.
- **Legal-action scoring with engine-row descriptors.** We already score each legal action and softmax over the list
  (ancestor: DRRN, He et al., ACL 2016; see also Dulac-Arnold et al., arXiv 1512.07679). Cost scales with the number
  of *legal* moves (mean 47 at 11x11, 73 at 20x20 under random play [measured under load; scratch run, output not saved]), not with the action
  space. Change the descriptor from "global id to type" to the engine row: kind embedding (29 kinds), option
  embedding keyed by kind, trunk features at source and target, seat-relative opponent embedding, plus today's
  hand-made legal features. This one change removes the catalog, the size dependence, the 512 cap and the opt-in
  extra actions. Invalid-action masking theory (Huang & Ontañón, "A Closer Look at Invalid Action Masking in Policy
  Gradient Algorithms", FLAIRS 2022) says this is a valid policy gradient.
- **Optional attention across candidates.** 1-2 self-attention layers over the legal actions so the scorer compares
  alternatives ("attacking A beats attacking B"). O(L^2) with L about 50-300, small next to the trunk [estimate].
- **Entity/transformer encoders** (AlphaStar, Vinyals et al., Nature 2019; OpenAI Five, Berner et al. 2019): units as
  tokens, pointer-style actions. The clean long-term route to any size and many players, but 3-6 weeks and high risk;
  the hybrid above gets most of the benefit first.
- **Tribe conditioning with FiLM** (Perez et al., AAAI 2018): the tribe embedding scales and shifts every trunk
  channel, effectively switching feature detectors on and off. About 20 lines over plain concatenation. One network
  per tribe (AlphaStar per race) costs 16x compute: not for us.
- **Opponent tribe adaptation.** The game reveals the tribe after contact, so the learning problem is *using* it:
  an `unknown` input before contact, training against all opponent tribes (otherwise the input has no signal), and
  memory. Literature: DRON (He et al., ICML 2016); AlphaStar's league for diversity; an LSTM core later to infer style.
- **More than 2 players.** Seat-relative ordering (the engine's players table lists the viewer first), owner
  embeddings instead of +/-1, an opponent set encoder (Deep Sets, Zaheer et al., NeurIPS 2017) so one weight set
  handles 1-3 opponents. Training changes too: kingmaking and alliances (Pluribus, Brown & Sandholm, Science 2019;
  Cicero, Meta FAIR, Science 2022 found anchoring to a reference policy helps against strategies that only work on
  copies of oneself).
- **Growing without restarting.** Named inputs make warm starts by name possible: map old first-layer columns to new
  ones, zero-initialize new inputs, so the network computes exactly what it did before (Net2Net, Chen, Goodfellow &
  Shlens, ICLR 2016; OpenAI Five's "surgery", which they report saved months). When inputs change too much (Tribes
  format to native), use **kickstarting** (Schmitt et al., arXiv 1803.03835): PPO loss plus a decaying KL toward the
  old s11 policy, the teacher reading the same engine state through the legacy encoder.

### 6.3 Flexibility checklist

- Config-driven training distribution: `sizes=[11]`, `seats=[2]`, `presets=[1]`, `learner_tribes=[oumaji]`.
  Widening a stage is then a config change, not a code branch.
- New features prototyped in Python behind the fallback, ported to Rust only once stable.
- Phase 1 untouched behind its existing switches (CLAUDE.md rule 7).

### 6.4 The target pipeline as modules

Kevin asked for modular steps. This is the map: each box has one job, a narrow interface, and can be swapped
(Python to Rust, CPU to GPU) without touching its neighbours, as long as its outputs stay identical (golden traces)
or its contract version is bumped.

```
 run config ........................ read by every module, saved in the checkpoint

 engine --arrays--> native encoder --obs, legal rows--> vector env --batch--> policy --actions--> vector env --> engine
                                                            |
                                                            +--"opponent to move"--> opponent service --actions--> engine
                                                                                     (scripted bots, champion,
                                                                                      league snapshots, batched)
 vector env --rollouts--> learner --weights--> policy
 learner --checkpoints--> league --opponent pool--> opponent service
 learner --checkpoints--> evaluator --win rates with CIs--> humans
```

| Module | Input -> output | Today | Later | Changed in stage |
|---|---|---|---|---|
| Engine (`engine_fast`) | actions -> game state arrays | Rust, not ours, read only | same (CUDA backend is an option, 3.3 d') | never by us |
| Native encoder | engine arrays -> observation planes/scalars, legal rows + features, privileged view, reward inputs | Tribes translation + Python encode + extras | numpy (S1), then Rust (S2+) | S1, then each widening adds named feature groups |
| Vector env | N games -> stacked fixed-shape arrays; autoreset; per-env step counts | gymnasium `AsyncVectorEnv`, one process per game | barrier-free Python (S0), then a Rust batched env (S2+) | S0, S2 |
| Opponent service | "opponent to move" + its view -> its actions | inside each worker, batch 1 | central and batched for neural opponents (S0) | S0, S2 (per-tribe bots), S7 (N-1 opponents) |
| Policy / inference | obs + legal rows -> action, log-prob, value | torch, MPS or CPU | torch on CUDA, maybe compiled | S1 (descriptor actions), S3 (size-free trunk) |
| Learner | rollouts -> new weights | CleanRL PPO, serial on MPS | PPO with overlap; V-trace/decoupled PPO only if lag > 1-2 | S0 (overlap), S7 (multi-view critic) |
| League | checkpoints -> opponent pool + sampling weights | uniform snapshots | PFSP, per-tribe and per-size pools | S0 (PFSP), S2, S7 |
| Evaluator | checkpoint + frozen seed list -> win rates with CIs | `tools/evaluate_polybots.py` | one frozen stage evaluation per stage (7.2) | each stage |
| Run config | one file -> every module's settings | about 125 `POLYVISION_*` env vars | typed dataclass/YAML, env vars as overrides | S1 |

The rule that keeps this robust: a module may change its insides freely, but its *outputs* change only with a
contract bump and a CHANGELOG entry.

---

## 7. Staging

### 7.1 The open question: master tiny Drylands first, or general from the start?

**For narrow first.**

- Compute: at 45-62 SPS, spreading samples over 16 x 16 tribe matchups x 6 presets x sizes x seats gives each
  matchup almost nothing.
- Precedent: OpenAI Five started with a restricted hero pool; AlphaStar trained per race; the microRTS winner trained
  mostly at a fixed padded size.
- Debugging: a regression is visible against one fixed champion; on a broad task it hides in averages.

**For general from the start.**

- Generalization needs diversity: Procgen (Cobbe et al., ICML 2020) showed agents trained on few levels overfit badly;
  domain randomization (Tobin et al., IROS 2017) makes robustness the default.
- Automatic curricula reduce the dilution: Prioritized Level Replay (Jiang, Grefenstette & Rocktäschel, ICML 2021),
  PAIRED (Dennis et al., NeurIPS 2020), ACCEL (Parker-Holder et al., ICML 2022).
- Lux AI's winner trained on all four sizes at once.
- Retrofitting is expensive: a net trained only on Oumaji vs Bardur may encode "the enemy is Bardur" everywhere.

**Recommendation: "narrow training, general plumbing".** The two sides mostly disagree about *data*, not *code*. So
build the general encoder and network now (size-free, descriptor actions, tribe/size/seat/map inputs present but
constant), train narrowly until the champion is beaten, then widen one axis at a time, ordered by how little new
vocabulary each axis needs. From the second widening on, sample configurations PLR-style (weight matchups near 50% win
rate or with high value error) and keep 20-30% of games on earlier stages so nothing is forgotten [estimate for the
share]. Reasoning: we cannot afford broad training at today's speed, but we also cannot afford to rebuild the
plumbing at every widening.

### 7.2 Evaluation per stage

CLAUDE.md's canonical protocol is the Phase 1 Tribes evaluator; polybots results are diagnostics. Define a frozen
**polybots stage evaluation** per stage: fixed seeds, for example 400 games per configuration, which gives about +/-5
percentage points 95% confidence at 50% win rate. Keep it frozen within a stage so numbers stay comparable.

### 7.3 Roadmap with entry and exit criteria

| Stage | Training distribution | Entry | Exit | Speed work in this stage |
|---|---|---|---|---|
| **S0 narrow mastery (now, time-boxed)** | 11x11 Drylands, Might, 2 players, Oumaji vs champion (Bardur) + league | none | at least 55% vs the champion on the stage evaluation, CI above 50%; **or** the time box runs out (see below) | Cooling, one job per machine; idle profile; scaling check on Modal; Farmshare setup; Devin's benchmark; barrier removal; central snapshot batching; MPS overlap and sync removal; update tuning as experiments; the 3.6 levers (DAgger from the champion, teacher KL, PFSP, search distillation) for the plateau. **No Rust port of the encoder.** |
| **S1 native encoder, same task** | Same as S0 | S0 path stable (does not require S0 exit) | Native-encoder agent, kickstarted from the best S0 checkpoint, reaches the S0 win rate within about 1M steps; golden traces pass; no JVM in the polybots path | The native encoder in numpy on engine arrays, **including the extras** (re-specified on engine arrays, or dropped where an ablation shows they do not earn their cost); descriptor actions; named observation spec; typed run config. Removes translation (about 12% of env time [source: rust-plan share]); encode, privileged and extras get cheaper by an unknown factor; 1.1-2x of env time overall [estimate] |
| **S2 tribe breadth, own and opponent together** | Learner and opponent each drawn from the 12 standard tribes, 11x11 Drylands | S1 exit | On a stratified sample of matchups: at least 50% vs a frozen S1-strength agent piloting the same tribes, a clear win rate against the scripted bots for every tribe; Oumaji-vs-champion win rate drops at most 3 points | **Port the stable encoder to Rust** against the golden traces; batched in-process env once a GPU learner makes the env the limit |
| **S3 map sizes** | 11, 14, 16 (later 18-20), Drylands | S2 exit | at 16x16 within 5 points of 11x11 strength; no regression at 11x11 | U-Net or downsampling trunk; per-size batching; env cost grows with tiles, so Rust pays more |
| **S4 full matrix at all sizes** | 12 x 12 standard tribes at the S3 sizes | S3 exit | at least 50% vs frozen S3 on a stratified sample of (matchup, size) | FiLM conditioning; PLR sampling across matchups and sizes |
| **S5 map types, naval** | Lakes, Continents, Archipelago, Water World, Pangea | S4 exit | Ships trained and used; stable win rates on water maps | Naval vocabulary comes free with descriptor actions; expect a long training phase |
| **S6 special tribes** | Aquarion, Elyrion, Polaris, Cymanti | S5 exit | as S4 | Fresh embeddings for new kinds |
| **S7 3-4 players** | Free-for-all, 2-4 seats | at least S4 | Placement metrics vs a field of frozen agents | Seat-relative encoding, N-player reward, multi-view critic (engine patch or several `views` calls), N-1 league sampling; the most compute |
| **S8 other modes** | Perfection, Domination, ... (mode ids not verified) | any time after S4 | | Mode embedding + reward |

S2 and S3 can swap or interleave depending on what the live bot needs; S7 can start after S4 if multiplayer matters
more than water. Order rationale: S2 adds tribe conditioning but no new vocabulary, S3 needs only the S1 plumbing,
S4 combines the two, S5-S6 add sub-games, S7 changes reward, league and critic (most invasive).

**Who plays the other tribes in S2?** This is why own-tribe and opponent-tribe breadth are one stage here, not two.
A learner cannot learn to beat a tribe nobody plays. The sources we have:

- **Our own agent, piloting other tribes (self-play).** Once the network has a tribe input (S1 plumbing), the learner
  can play any tribe, and its league snapshots then play other tribes too. This is the only source that scales to
  every matchup, and it is why opponent-tribe breadth needs own-tribe breadth.
- **The scripted bots** (`rush`, `heuristic`) already play several tribes (the default opponent mix is Imperius,
  Xin-xi and Oumaji, `POLYVISION_POLYBOTS_OPPONENT_TRIBES`). Whether they handle all 12 standard tribes sensibly is not
  checked; they are anchors against forgetting, not strong opponents.
- **The champion** always plays Bardur: it was trained on an engine that has only Bardur [source: `docs/kevinz-bot.md`].
  Making it play another tribe on our engine is possible in principle, but it would face units and techs it never
  saw, so its strength there is unknown and probably low. Treat it as the Bardur specialist in the pool.

The "adapt to the opponent's tribe" goal comes from the same data: the opponent-tribe input only carries signal if
training includes many opponent tribes.

**The S0 time box (what if we never reach 55%?).** S0 should not run forever. Proposed rule [a judgement call for
Kevin and Devin]: after the scaling check, give S0 about four weeks of calendar time or about 30M training steps,
whichever comes first.

- If the scaling check rises, spend that budget on long runs and the speed levers.
- If it is flat, spend it on the 3.6 levers (DAgger from the champion, teacher KL, search distillation, PFSP) instead
  of more steps.
- If neither reaches 55% by the end of the box, move to S1 and S2 anyway. Their plumbing is needed regardless, and
  tribe breadth adds the diversity that may itself break the plateau (Procgen's lesson). Record the S0 best as the
  baseline that later stages must not lose more than 3 points against.

### 7.4 Which speed work belongs where, and why

- **S0:** spec-independent wins only. They help whatever encoder comes next.
- **S1:** the native encoder is itself a Python speed fix (size unknown until built: 1.1-2x of env time [estimate])
  and the completeness fix.
- **S2 onward:** Rust, once the spec is frozen and a GPU learner makes the env the bottleneck. The engine CUDA backend
  (d') is a later experiment, only if the encoder also runs on the GPU.
- **Anytime:** Rust for the search, scoped to what search needs, if live play is the priority.

---

## 8. Resources

### 8.1 What we have

- **Kevin's MacBook Pro 16" (2019).** Intel i9-9880H (8 cores / 16 threads), AMD Radeon Pro 5500M 4 GB, 32 GB RAM
  [measured: sysctl / system_profiler]. 45-70 SPS alone with the MPS update; two runs about 40 each [measured].
  10M steps: about 2.3 days at 50 SPS. Torch on Intel macOS is unofficial now: fragile platform.
- **Devin's laptop.** Spec unknown. The repo describes Devin's machine as Apple silicon (rust-plan) and has
  measurements from a "MacBook Air (M-series, 4 performance + 6 efficiency cores)", but it is not confirmed that this
  Air is Devin's. To check: `sysctl -n machdep.cpu.brand_string hw.memsize hw.perflevel0.physicalcpu
  hw.perflevel1.physicalcpu`, `system_profiler SPHardwareDataType` (Air without fan or Pro with fan?), torch and MPS
  availability, `pmset -g therm` during a run, and a 20-minute run of the real recipe reading rollout, update and wait
  from the `SPS:` lines.
- **Farmshare** (Stanford): GPU partition, 1 GPU + 16 CPUs + 32 GB, 24 h per job. Free. Polybots has never run there;
  needs rustup and maturin in the home directory to build `engine_fast` (about 1 h first time). Estimate 150-250 SPS
  [estimate].
- **Modal**: per-second billing; CPU $0.0472 per physical core-hour, L4 $0.74/h, A10 $0.99/h, A100-80GB $2.69/h
  [source: modal.com/pricing, GPU prices revised 2026-12-07]. Proven: 155 SPS, $1.8 per 1M steps on 16 cores
  [measured in a 2-minute benchmark, `cluster/modal/README.md`]. Scripts exist (`cluster/modal/`).
- **Azure**: Spot NC24ads_A100_v4 (24 vCPU = about 12 physical cores, + A100) about $0.68/h [source: `docs/azure.md`, Azure retail API
  2026-11-30]. Student/free-trial subscriptions get no GPU quota until upgraded. Scripts exist (`cluster/azure/`).
- **AWS** free plan, about $100 credits, 2-vCPU types only: good for evaluation fleets, not for training.
- **W&B**: logging and checkpoints, not compute.

### 8.2 Cheap wins first: fix the Mac's throttling

Cheapest first (gains are estimates):

1. **Raise the laptop with the lid open and vents clear** (stand or books, $0-30). The fans pull air from bottom and
   side vents. Perhaps 10-30% higher sustained clocks.
2. **Clean fans and vents** (compressed air, about $10). Years of dust are common.
3. **A cooling pad** under the intake ($25-40); helps most on Intel MacBooks.
4. **Charge from the right-hand ports** (community advice for the 2019 16", unverified).
5. **Test Turbo Boost off** (a utility such as Turbo Boost Switcher). Counter-intuitive: lower peak heat can give
   steadier clocks than turbo-then-throttle. Measure SPS both ways.
6. **One run at a time, 6-8 envs.** Two runs on one GPU are slower in total (2 x 40 vs 70).
7. **No sleep mid-run:** `caffeinate -dims` around the job; log `pmset -g therm` next to SPS so throttling shows up in
   the record.

### 8.3 What to rent or buy

**Dollars per 1M steps** = price per hour / (SPS x 3600 / 1e6). Our workload is "many CPU cores, a small GPU", so
shop for the CPU-to-GPU ratio, counted in **physical cores** (a vCPU is usually half a core; section 2.6). Only the
first row is measured, and only over 2 minutes; every 10M-step time and cost is an extrapolation [estimate].

| Option | $/h (source) | Expected SPS | $ per 1M steps | 10M steps | Setup |
|---|---|---|---|---|---|
| Modal 16 cores, no GPU | $1.01 (16 x $0.0473 core-h + 32 GiB x $0.008 GiB-h [source: `cluster/modal/README.md`]) | **155 [measured, 2-min bench]** | **$1.8 [measured, 2-min bench]** | 18 h, $18 [estimate] | done |
| Modal 16 cores + L4 | about $1.75 ($1.01 + L4 $0.74 [source: modal.com/pricing]) | 200-260 [estimate] | about $2.0 | 11-14 h | small edit |
| Modal 32 cores + L4 | about $2.77 (32 cores, 64 GiB, L4 at the same rates) | 300-450 [estimate] | $1.7-2.6 | 6-9 h, $17-26 | small edit |
| AWS c7a.8xlarge Spot (32 physical cores, no SMT, no GPU) | about $0.60-0.67 [source: third-party snapshot from spot.rackspace.com seen in search results, Dec 2026; the page did not load for a reviewer; on-demand $1.64 in us-east-1; check the EC2 console's Spot price history] | 250-350 [estimate] | $0.5-0.75 | 8-11 h | paid-plan upgrade + Spot vCPU quota request |
| Azure Spot NC24ads A100 (24 vCPU = about 12 physical cores) | $0.68 [source: docs/azure.md] | 180-300 [estimate; see 2.6] | $0.6-1.0 | 9-15 h | pay-as-you-go + GPU quota |
| Hetzner AX102 dedicated (16 cores) | EUR 259/month + EUR 129 setup [source: hetzner.com] | 200-300 [estimate] | about EUR 0.45 if busy 24/7 | 10-14 h | monthly commitment |
| RunPod RTX 4090 community | $0.34 [source: runpod.io] | 60-150 [estimate] | about $0.9 | 18-45 h | wrong shape: too few CPUs |
| vast.ai interruptible | 3090 from $0.09, 4090 about $0.40-0.47 [source: vast.ai/pricing and reviews] | 150-400 depending on host cores [estimate] | $0.2-1 | 7-18 h | hosts vary |

**Spot intuition.** Clouds sell spare capacity at 60-80% off with the right to reclaim it. We checkpoint and resume
anyway (`.resume.pt`, `train.sh`, `cluster/azure/keep_running.sh`), so losing one save interval is a fine trade.

**Student and university options (none granted yet; check eligibility).** Azure for Students ($100 for 12 months, CPU
VMs; GPU needs an upgrade) [source: creditforstartups.com]; the GitHub Student Developer Pack (DigitalOcean's student
credit ended 2026-08-01 [source: aistudentdiscount.com]); Google Cloud education credits via a course instructor;
Stanford Sherlock needs a faculty sponsor and is not for coursework [source: sherlock.stanford.edu]; Stanford Marlowe
(DGX H100) needs a faculty PI to apply, new PIs get 5,000 introductory GPU-hours [source:
marlowe-research.stanford.edu/access]. Marlowe is GPU-rich; check how many CPU cores come with an allocation.

**Buying.**

| Purchase | Price (source) | Expected SPS today | Verdict |
|---|---|---|---|
| Stand + cooling pad + cleaning | $25-60 [estimate] | 50 to maybe 60-80 sustained [estimate] | **Do it now** |
| eGPU for the Intel Mac | about $500-800 [estimate] | about the same (CPU-bound) | **Skip**: AMD only, unofficial torch, wrong bottleneck |
| Mac mini, base chip (listed as M6) | from $899 [source: MacRumors, 2026-08-25 article] | 150-300 [estimate] | Good value if Devin's Apple-silicon benchmark looks good |
| Mac mini, Pro chip (listed as M5 Pro) | from $1,699 [source: MacRumors, same period] | 250-450 [estimate] | Lowest-maintenance strong option |
| Ryzen 9 9950X desktop + 64 GB + modest used NVIDIA GPU | about $1,800-2,300 [estimate; CPU $500 per pcguide, Dec 2026; RAM prices high] | 300-500 [estimate] | Best SPS per dollar to own; Linux + CUDA like the cloud; someone must maintain it |
| Same with a used RTX 3090 | box about $2,500-3,000+ [estimate; no dated used-price source was saved] | about the same (env-bound) | Not yet; pays off only once a Rust env makes us learner-bound |

**Buy vs rent.** 10M steps costs about $18 on Modal [extrapolated from the 2-minute benchmark] or about $5-10 on Spot
[estimate]. A $2,000 desktop
breaks even after roughly 100-400 such runs, i.e. 1-4 billion steps. We run 1-3M steps per run today and the plateau
is open, so **rent until the scaling check shows that long runs help**. A fair counter-argument: an always-on machine
that is free to use means more experiments get tried, which matters for students.

### 8.4 Cost ladder

| Rung | Spend | Setup | What you get | Precondition |
|---|---|---|---|---|
| 0 | $0 | 0-1 day each | Idle profile; Mac thermals (50 to 60-80 SPS); Devin's benchmark (100-200 SPS if Apple silicon with fan [estimate]); Farmshare (150-250 SPS free [estimate]); student-credit applications; email a professor about Marlowe/Sherlock | none |
| 1 | under $50 | an hour to set up (scripts exist), 6-36 h to run | The scaling check (protocol below): 10M steps on Modal 32 cores + L4 (6-9 h, $17-26 [estimate]) or 20M on 16 cores (about 36 h, about $36 [extrapolated]); a cooling pad | none |
| 2 | under $300 | 0.5-2 days (account/quota hoops) | Spot many-core boxes (AWS c7a about $0.5-0.75 per 1M, Azure NC24ads about $0.6-1.0 per 1M [estimates]): about 300-600M steps, or several seeds in parallel from a job queue | Scaling check shows win rate still rising |
| 3 | about $2,000 | a weekend + upkeep | A Pro-chip Mac mini (low maintenance) or a 9950X desktop (most SPS per dollar, CUDA) | Rungs 0-2 show long training helps and we will use it for months |

Days to 10M steps: Kevin's Mac today 2.3 days [measured rate]; with cooling about 1.5-2 days; Farmshare or Devin's Mac
0.5-1 day [estimate]; Modal 16 cores 18 h [extrapolated from a 2-minute benchmark]; Modal 32 cores + L4 6-9 h, a Spot
A100 box 9-15 h [estimates]; a Rust env on a 32-core GPU box perhaps a few hours [projection: rust-plan's under-1-h
figure assumes the env-only rate that the Modal measurement contradicts; weeks of engineering, not a purchase].

**The scaling check, step by step** (rank 1; the protocol is a proposal, not yet run):

1. **What to train.** Continue s11 (`runs/init/coach_s11_1500k/model_checkpoint_1500000.cleanrl_model`) with run A's
   recipe (`cluster/combat_coach_v1.env`, no anchor, league = s11; see `cluster/winter/long_a.sh`). Run A is already
   the "does time alone help?" control with diagnostics at 0.25-2M, so the check extends a curve we have instead of
   starting a new one. Changing the recipe at the same time would mix two questions.
2. **Where.** Modal via `cluster/modal/run.sh`: upload s11 to the Volume the way `runs_volume.sh put-init` uploads
   allfeat, and set `INIT_FROM`, `LEAGUE_GLOB` and `RECIPE` to run A's values (Modal's defaults point at allfeat 1M).
   (`bash cluster/modal/runs_volume.sh put-init runs/init/coach_s11_1500k`). Option A, 16 cores as measured: about
   36 h for 20M over several 6-h calls that resume when rerun. Option B,
   32 cores + L4: a small, untested edit to `train_app.py`; run `smoke` and a 2-minute `bench` first (cents) and only
   launch if the bench shows at least about 250 SPS. Keep `NUM_ENVS x 128` divisible by the minibatch count (the
   README's NaN pitfall). `SAVE_EVERY=1000000`.
3. **How to evaluate.** Every 2M steps, and for the start checkpoint:
   `python tools/evaluate_polybots.py --model-path <ckpt> --learner-tribe oumaji --opponents champion_polybots
   --seed-start 5001 --seeds 200` (200 dev map seeds x both seats = 400 games, argmax). 400 games give about
   +/-4-5 points 95% CI on one win rate near 24-50%. Run these on the AWS 2-vCPU fleet from a job queue or on
   whichever laptop is not training, never on the box that is training. (The time per 400-game evaluation is not
   measured here.) Label every number a polybots diagnostic.
4. **How to read it.** The difference between two checkpoints at 400 games each has a standard error of about 3
   points near 24%, so a 95% interval of about +/-6 points. **Rising:** two consecutive checkpoints each at least 8
   points above the start. **Flat:** no checkpoint after 4M more than 6 points above the start. Requiring two in a
   row guards against one lucky checkpoint among 5-10 comparisons. **In between:** extend 10M to 20M only if the
   newest checkpoint is the best so far; otherwise call it flat.
5. **What follows.** Rising: speed work (ranks 2-10) and rented long runs pay off. Flat: the recipe is the
   bottleneck; go to section 3.6 before spending more on speed.

**Do not buy:** a big GPU for today's recipe, an eGPU for the Intel Mac, single-GPU pods with few CPU cores.

### 8.5 Two laptops: who runs what

The two MacBooks are different platforms (Intel + AMD GPU vs, possibly, Apple silicon), so treat them as two
separate machines with different roles, not as one cluster.

| Machine | Role | Why |
|---|---|---|
| Kevin's Intel Mac | Development, tests, short diagnostics, evaluation runs, and the live Steam bot; at most one training run, and only when nothing else runs | It throttles, its torch build is unofficial, and the bot already lives there |
| Devin's laptop (spec unknown) | The main free long-run trainer if the benchmark (section 8.1) shows Apple silicon with a fan; one run at a time | Likely the faster and cooler machine [estimate until benchmarked] |
| Rented cloud (Modal, Spot) | The scaling check and any run over about 5M steps | Hours instead of days; neither laptop is tied up |
| AWS 2-vCPU fleet | Evaluations from a job queue | Cheap, parallel, keeps evaluation off the training machines |

**The live Steam bot is a second job on Kevin's Mac.** Options, with trade-offs:

- *Schedule around it*: train only while the bot is idle, or keep the bot at one worker (as now) and accept a slower
  run. Free, but the training run inherits the bot's load.
- *Move it to Devin's laptop or a small always-on machine*: frees Kevin's Mac for one clean job; costs coordination or
  a purchase.
- *Move it to a cloud box*: only if the bot does not need the macOS Steam client and a GUI session. Whether it does
  is not checked here; if it does, a headless Linux box will not work.

**Why not combine the two laptops into one training run** (remote actors over the LAN)? Each env step would cross
Wi-Fi (milliseconds of latency, against about 50 ms of work per step), the two machines run different torch
backends, and the extra failure modes (one laptop sleeps, the run dies) outweigh a gain of at most about 2x at our
speeds [estimate]. Two independent runs, for example two seeds or two recipes, give more information for the same
compute.

**Sharing.** Checkpoints through W&B with `tools/wandb_checkpoint.py` (both files together, CLAUDE.md rule 6);
evaluation folders and the experiment record in git; one person owns each running job, written down in the run's
launcher comment.

---

## 9. Glossary and references

### Glossary

- **A2C / A3C**: synchronous / asynchronous advantage actor-critic; many workers feeding one policy.
- **Actor / learner**: the part that plays and picks actions / the part that computes gradients.
- **Amdahl's law**: speeding up a fraction p of the work can at most give 1/(1-p) overall.
- **Autoreset (SAME_STEP)**: a finished game resets within the same vector step.
- **Barrier / straggler**: a synchronization point where everyone waits for the slowest member.
- **Champion**: kevinz917's published Polytopia bot, re-implemented on our engine (`tools/kevinz_bot`); always Bardur.
- **DAgger**: imitation learning where the expert labels the states the *student* reaches, not only its own.
- **Batching**: arranging work so one call carries many samples, amortizing fixed per-call costs.
- **Critical batch size / gradient noise scale**: the batch size above which bigger batches stop reducing the number
  of updates needed.
- **CUDA graphs**: record a sequence of GPU kernels once, replay with one launch.
- **Curriculum / PLR**: ordering or sampling training configurations by difficulty or learning signal.
- **Expert iteration / search distillation**: train the network to imitate a search that uses the network; repeat.
- **Descriptor actions**: representing each legal action by its features (kind, source, target, option) instead of a
  global id.
- **Double-buffered sampling**: two env groups per worker so CPU and GPU alternate without waiting.
- **FiLM**: conditioning that scales and shifts network channels from an embedding.
- **GIL**: CPython's global interpreter lock; one thread runs Python bytecode at a time.
- **Golden trace**: stored digests of every env output for fixed seeds and actions; the regression test for any
  rewrite.
- **Kickstarting / distillation**: training a new network with a KL term toward an old one.
- **League / league snapshot / PFSP**: a population of opponents, including frozen copies (snapshots) of our own
  earlier checkpoints; prioritized fictitious self-play samples opponents by how often you still lose to them.
- **ONNX Runtime**: an inference engine that runs a whole exported network graph with fused kernels and no Python
  dispatch per operation.
- **MPS**: Apple's Metal Performance Shaders backend for PyTorch.
- **Policy lag**: how many updates old the weights that collected the data are.
- **PyO3 / maturin**: Rust bindings for Python / the tool that builds them into wheels.
- **Rollout / update**: data collection phase / training phase of PPO.
- **s11**: our current best combat checkpoint, `coach_s11_1500k`.
- **SEED-style inference**: all neural-network calls for many games batched together on the accelerator.
- **SPS**: steps (learner decisions) per second.
- **Spot / preemptible**: discounted cloud capacity that can be reclaimed.
- **Surgery / Net2Net**: transforming trained weights into a new architecture while preserving behaviour.
- **V-trace**: IMPALA's clipped importance-weighted correction for policy lag.
- **vCPU**: one hardware thread; with SMT, two vCPUs share one physical core.
- **vmap / JIT**: JAX's automatic vectorization / just-in-time compilation.

### References

Throughput and systems

- Mnih et al., "Asynchronous Methods for Deep Reinforcement Learning", ICML 2016. https://arxiv.org/abs/1602.01783
- Espeholt et al., "IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures", ICML
  2018. https://arxiv.org/abs/1802.01561
- Espeholt et al., "SEED RL: Scalable and Efficient Deep-RL with Accelerated Central Inference", ICLR 2020.
  https://arxiv.org/abs/1910.06591
- Wijmans et al., "DD-PPO: Learning Near-Perfect PointGoal Navigators from 2.5 Billion Frames", ICLR 2020.
  https://arxiv.org/abs/1911.00357
- Petrenko et al., "Sample Factory: Egocentric 3D Control from Pixels at 100000 FPS with Asynchronous Reinforcement
  Learning", ICML 2020. https://arxiv.org/abs/2006.11751
- Hessel et al., "Podracer architectures for scalable Reinforcement Learning", 2021. https://arxiv.org/abs/2104.06272
- Weng et al., "EnvPool: A Highly Parallel Reinforcement Learning Environment Execution Engine", NeurIPS 2022 D&B.
  https://arxiv.org/abs/2206.10558 ; https://github.com/sail-sg/envpool
- Suarez, "PufferLib: Making Reinforcement Learning Libraries and Environments Play Nice", 2024.
  https://arxiv.org/abs/2406.12905 ; "PufferLib 2.0: Reinforcement Learning at 1M steps/s", RLC 2025.
  https://rlj.cs.umass.edu/2025/papers/Paper151.html (RLJ vol. 6, pp. 1378-1388) ; https://puffer.ai/blog/2.0/
- Huang et al., "CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms", JMLR
  2022. https://github.com/vwxyzjn/cleanrl
- Huang et al., "Cleanba: A Reproducible and Efficient Distributed Reinforcement Learning Platform", ICLR 2024.
  https://arxiv.org/abs/2310.00036
- Koyamada et al., "Pgx: Hardware-Accelerated Parallel Game Simulators for Reinforcement Learning", NeurIPS 2023 D&B.
  https://arxiv.org/abs/2303.17503
- Matthews et al., "Craftax: A Lightning-Fast Benchmark for Open-Ended Reinforcement Learning", ICML 2024.
  https://arxiv.org/abs/2402.16801
- Lu et al., "Discovered Policy Optimisation", NeurIPS 2022 (PureJaxRL). https://arxiv.org/abs/2210.05639 ;
  https://github.com/luchris429/purejaxrl
- Makoviychuk et al., "Isaac Gym", NeurIPS 2021 D&B. https://arxiv.org/abs/2108.10470
- Freeman et al., "Brax", NeurIPS 2021 D&B. https://arxiv.org/abs/2106.13281
- Bonnet et al., "Jumanji", ICLR 2024. https://arxiv.org/abs/2306.09884
- JUX (Lux AI S2 in JAX). https://github.com/RoboEden/jux
- Küttler et al., "The NetHack Learning Environment", NeurIPS 2020. https://arxiv.org/abs/2006.13760
- Lanctot et al., "OpenSpiel: A Framework for Reinforcement Learning in Games", 2019. https://arxiv.org/abs/1908.09453
- rust-numpy GIL soundness discussion. https://github.com/PyO3/rust-numpy/issues/497
- MLX. https://github.com/ml-explore/mlx

PPO at scale

- Andrychowicz et al., "What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study", ICLR 2021.
  https://arxiv.org/abs/2006.05990
- Huang et al., "The 37 Implementation Details of Proximal Policy Optimization", ICLR Blog Track 2022.
  https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/
- McCandlish, Kaplan, Amodei et al., "An Empirical Model of Large-Batch Training", 2018.
  https://arxiv.org/abs/1812.06162
- Hilton, Cobbe, Schulman, "Batch size-invariance for policy optimization", NeurIPS 2022.
  https://arxiv.org/abs/2110.00641
- Micikevicius et al., "Mixed Precision Training", ICLR 2018. https://arxiv.org/abs/1710.03740 (id from memory)

Game agents and generalization

- Berner et al., "Dota 2 with Large Scale Deep Reinforcement Learning", 2019. https://arxiv.org/abs/1912.06680
- Vinyals et al., "Grandmaster level in StarCraft II using multi-agent reinforcement learning", Nature 575, 2019.
  https://www.nature.com/articles/s41586-019-1724-z
- Perolat et al., "Mastering the game of Stratego with model-free multiagent reinforcement learning", Science 2022.
  https://arxiv.org/abs/2206.15378
- Toad Brigade, Lux AI 2021. https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021 ;
  https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc
- Huang, Ontañón, Bamford, Grela, "Gym-µRTS: Toward Affordable Full Game Real-time Strategy Games Research with Deep
  Reinforcement Learning", IEEE CoG 2021. https://arxiv.org/abs/2105.13807
- Huang & Ontañón, "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms", FLAIRS 2022.
  https://arxiv.org/abs/2006.14171
- Goodfriend, "A Competition Winning Deep Reinforcement Learning Agent in microRTS", 2024.
  https://arxiv.org/abs/2402.08112
- Ben-Assayag & El-Yaniv, "Train on Small, Play the Large", 2021. https://arxiv.org/abs/2107.08387
- Perez-Liebana et al., "Tribes: A New Turn-Based Strategy Game for AI Research", AIIDE 2020.
  https://github.com/GAIGResearch/Tribes
- PolyVision (upstream of this fork; its results are upstream results). https://github.com/NeoLorenzo/PolyVision
- Meta FAIR, "Human-level play in the game of Diplomacy by combining language models with strategic reasoning",
  Science 2022. https://www.science.org/doi/10.1126/science.ade9097
- Bard et al., "The Hanabi Challenge: A New Frontier for AI Research", Artificial Intelligence 2020.
  https://arxiv.org/abs/1902.00506
- Cited by title and venue only (from memory, not re-checked): Brown & Sandholm, "Superhuman AI for multiplayer poker",
  Science 2019; He et al., "Deep Reinforcement Learning with a Natural Language Action Space", ACL 2016; Dulac-Arnold et
  al., "Deep Reinforcement Learning in Large Discrete Action Spaces", arXiv 1512.07679; Perez et al., "FiLM: Visual
  Reasoning with a General Conditioning Layer", AAAI 2018; He et al., "Opponent Modeling in Deep Reinforcement
  Learning", ICML 2016; Zaheer et al., "Deep Sets", NeurIPS 2017; Chen, Goodfellow & Shlens, "Net2Net", ICLR 2016;
  Schmitt et al., "Kickstarting Deep Reinforcement Learning", arXiv 1803.03835.

Sample efficiency and imitation (by title and venue; the arXiv ids are from memory)

- Ross, Gordon & Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning",
  AISTATS 2011. https://arxiv.org/abs/1011.0686
- Anthony, Tian & Barber, "Thinking Fast and Slow with Deep Learning and Tree Search", NeurIPS 2017.
  https://arxiv.org/abs/1705.08439
- Silver et al., "A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play",
  Science 2018.
- Schmitt et al., "Kickstarting Deep Reinforcement Learning", arXiv 1803.03835 (also listed above).
- Repo: `docs/distillation.md` (champion distillation), `tools/human_bc.py`, `docs/winter/search.md` (f3),
  `py_rl/cleanrl/cleanrl/teacher_kickstart.py`.

Self-play, leagues and curricula

- Heinrich, Lanctot, Silver, "Fictitious Self-Play in Extensive-Form Games", ICML 2015.
  https://proceedings.mlr.press/v37/heinrich15.html
- Heinrich & Silver, "Deep Reinforcement Learning from Self-Play in Imperfect-Information Games", 2016.
  https://arxiv.org/abs/1603.01121
- Lanctot et al., "A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning", NeurIPS 2017.
  https://arxiv.org/abs/1711.00832
- By title and venue (from memory): Cobbe et al., "Leveraging Procedural Generation to Benchmark Reinforcement
  Learning", ICML 2020; Tobin et al., "Domain Randomization for Transferring Deep Neural Networks from Simulation to the
  Real World", IROS 2017; Jiang, Grefenstette & Rocktäschel, "Prioritized Level Replay", ICML 2021; Dennis et al.,
  "Emergent Complexity and Zero-shot Transfer via Unsupervised Environment Design", NeurIPS 2020; Parker-Holder et al.,
  "Evolving Curricula with Regret-Based Environment Design", ICML 2022; Bengio et al., "Curriculum Learning", ICML
  2009.

Prices and resources (read Dec 11-12, 2026)

- Modal pricing: https://modal.com/pricing
- Hetzner AX102: https://www.hetzner.com/dedicated-rootserver/ax102/
- AWS c7a Spot comparison: https://spot.rackspace.com/comparison/aws/ec2/c7a.8xlarge/
- RunPod 4090: https://www.runpod.io/gpu-models/rtx-4090 ; vast.ai: https://vast.ai/pricing
- Mac mini / Mac Studio 2026: https://www.macrumors.com/2026/08/25/apples-mac-mini-mac-studio-available-pre-order/
- PyTorch MPS on Intel Macs: https://discuss.pytorch.org/t/mps-support-for-intel-macs-with-metal-3-compatible-amd-graphics-cards/164041 ;
  https://github.com/paperniuk/torch-mps-amd
- Student credits: https://creditforstartups.com/students/azure-for-students ; https://education.github.com/pack
- Stanford: https://www.sherlock.stanford.edu/docs/getting-started/ ; https://marlowe-research.stanford.edu/access/

Repo sources

- `docs/winter/rust-plan.md`, `docs/polybots-engine.md` ("Speed"), `docs/azure.md`, `cluster/modal/README.md`,
  `docs/winter/overnight-notes.md`, `docs/winter/SUMMARY-2026-12-11.md`, `docs/kevinz-bot.md`, `CHANGELOG.md`
  (entries 099, 117, 126, 127), `pol_env/Tribes/py/polybots_env.py`, `register_env.py`, `environment_contract.py`,
  `polybots_fast_encoder.py`, `py_rl/cleanrl/cleanrl/spatial_agent.py`, `ppo.py`, `tools/polybots_golden.py`,
  `tools/tests/test_polybots_speed.py`.
- `docs/distillation.md`, `cluster/winter/long_a.sh`, `long_d.sh`, `tools/evaluate_polybots.py`,
  `cluster/modal/runs_volume.sh`, `pol_env/Tribes/py/polybots_fast_policy.py`, `tools/check_fast_paths.py`.
- Tonight's under-load diagnostic scripts (scratch, not committed): `step_dist.py`, `fwd_batch.py`,
  `bench_engine2.py`, `legal_counts.py` in the session scratchpad. **Their outputs were not saved**, so the
  step-time distribution (2.4), the CPU forward table (2.5), the engine Batch timing (2.3) and the legal-move counts
  (6.1-6.2) cannot be re-checked from the repo. Treat them as one-off diagnostics on a loaded, throttled machine,
  and rerun them on an idle machine (milestone 0) before relying on them.

**Verification note.** A fact-check pass re-checked against the repo and live logs: the env-step shares, run D's
and run C's timers, CHANGELOG 127, the Modal README figures, `docs/azure.md`'s prices and timings, the code facts
(board width, city cap, overflow error, flag exclusions, network size), the engine's GPU-backend claims and the Mac's
spec. On the web it confirmed the arXiv ids and titles it checked (Cleanba's venue is now corrected to ICLR 2024),
the EnvPool, Pgx, Craftax, Sample Factory and PufferLib 2.0 figures, rust-numpy issue #497, and the Modal, Hetzner,
MacRumors, RunPod and Marlowe prices. The IMPALA (250K frames/s) and SEED (about 2.4M frames/s) figures now cite
their papers. Still unverified: the spot.rackspace.com page (did not load for the reviewer; the price is a
third-party snapshot), torch.compile on MPS, TorchScript's status, Mojo's current state, the ONNX Runtime gain, GCP
Spot prices, AWS credit carry-over on upgrade, the right-port charging tip, Devin's laptop spec, the real game's
maximum player count, whether the scripted bots handle every tribe, which game-mode ids the engine accepts, and the
Mac mini model names (a base M6 next to an M5 Pro looks odd; the prices match the cited article, but check Apple's
current lineup before buying). The ids in the "from memory" lists were not re-checked. A PufferLib v1 throughput
figure and a PufferLib "syncs per core" threshold from the first draft were removed because no source was found.
