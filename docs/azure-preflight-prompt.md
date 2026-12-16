# Prompt: Azure pre-flight review (for Claude Fable 5.2)

Paste everything below the line into a new Claude Code session started in the PolyAI repository. Facts below
were checked on 2026-12-01; the prompt asks the agent to re-check them.

---

You are the senior ML engineer doing the pre-flight review before the PolyAI team spends a small, fixed compute
budget on Azure: **about $600 in total, split across several separate Azure accounts** (credits and quotas cannot
be pooled, and each account may have its own limits). Once the money is spent there is no more, so every dollar
must buy a result that changes a decision. Your job is to find what would waste it, answer the questions an
expert would ask before the handoff, and produce a concrete, costed plan. You are not launching it.

## Hard constraints

- **Do not create Azure resources or spend Azure money.** No `az vm create`, no deployments. Reading pricing pages
  and quota documentation is fine. Farmshare (Stanford's free cluster, SLURM) is free and is where you run any
  smoke tests, benchmarks and evaluations.
- Follow `CLAUDE.md` exactly. In particular: never evaluate the test pool; label anything smaller than a canonical
  evaluation as a diagnostic; work on a branch and open a PR, never commit to `main`; never commit `runs/`, weights,
  `wandb/` or `.venv`; a checkpoint is two files that travel together.
- polybots-engine carries Midjiwan's rule data (`docs/polybots-engine.md`, "The rules"). Never put a copy of a
  rules file or game data in git, W&B, a container image you would publish, or Azure storage. Installing the
  engine from its public repository on a VM is fine.
- Ask Kevin or Devin only for decisions that are theirs (goals, money, accounts). Look everything else up.

## Read first, in this order

1. `CLAUDE.md`, then `docs/HANDOFF.md` (the combat league work of 2026-11-17 to 11-23: models, results, pitfalls).
2. `docs/experiments.md`, the Combat (Phase 2) sections, newest first.
3. `docs/polybots-engine.md` and `docs/arena.md` (training on the real rules; PR #38).
4. Open PRs: `gh pr list --repo MTB4TW/polyAI`. Read #32 (the league work, against `main`), #39 (polybots training
   speed) and #40 (human-games parser) and anything newer, and note what they change about cost or plans.
5. `cluster/` job scripts used for league training (`cluster/league_unit_status_wiki.sbatch`,
   `cluster/train_polybots_combat.sbatch`) and the resume logic (`AUTO_RESUME`, exit code 3, CHANGELOG 085).

## What is known (verify before relying on it)

- **Best combat model:** the "riders final" (Kevin's `riders_final_4m`, called "riders 8M" in Devin's docs), trained
  on the Tribes engine. It beats Devin's 12M league checkpoint head to head with score 0.745 (timeout counts ½).
  Every recent checkpoint beats SimpleAgent 94–100%, so SimpleAgent no longer measures progress.
- **More of the same does not help.** In an overnight sweep, 8 runs of 2M steps each started from the riders final.
  They varied the timeout penalty, seed, learning rate, entropy and city reward. None beat it: the best scored 0.512
  and 0.509, which is even, and the unchanged control fell to 0.456. Earlier, Devin's 8M continuation of the 4M
  league model was weaker than its start.
- **Timeouts are the open problem.** 42–52% of games between strong models reach the 20-turn limit. Armies are
  85–90% warriors, and roads are almost never built. Reward bonuses got gamed, and timeout penalties changed
  nothing.
- **The seat matters a lot.** Between equal models the first mover won about 90% in Devin's 4M analysis. Head to
  head evaluations therefore play both seats.
- **League win rates are not a strength measure.** In training they read 0.77–0.83 even against near-copies, for
  reasons nobody has explained. Judge strength only with `tools/evaluate_combat_h2h.py` (480 games, both seats) or
  `tools/evaluate_polybots.py`.
- **Real rules (#38):** fine-tuning the riders model for 400k steps on polybots-engine made it worse against the
  rush bot (0.90 to 0.79, paired −11.0 ± 3.2). The suspected cause, a fresh critic with only 20k warm-up steps, is
  untested.
- **Throughput:**
  - Tribes combat training ran at 45–78 steps/s on Farmshare CPU.
  - polybots ran at about 104–140 steps/s on a Mac CPU.
  - The policy network and the PPO update dominate, not the game simulation. PR #39 may change this.
  - At 60 steps/s, 1M steps is about 4.6 hours of one machine.

## The questions to answer

Answer each with evidence (file:line, command output, measured numbers, or a cited pricing/quota page) and a
recommendation. Say "unknown" and how to find out when you cannot answer.

**A. Is there anything worth buying?**
1. What is the goal the compute serves: beating the riders final on Tribes, playing well on PolyBot Arena (real
   rules), or a project deliverable with a date? Which engine follows from that? If it is unclear, this is the first
   question for the humans.
2. Given that more steps of the current recipe did not help, which one or two changes have a real chance of
   working? Candidates from the handoff include:
   - an opponent that punishes warrior spam (a scripted rider rush);
   - potential-based economy or army-value rewards;
   - a time-gated Riding bonus;
   - the real-rules engine with a properly warmed critic.

   For each, what is the cheapest test that would show it works, and can that test run on Farmshare for free?
3. Is the problem compute at all? Use the existing curves (the 8M continuation, the sweep, step-by-step
   head-to-heads in `docs/experiments.md`) to say whether more steps have ever bought strength since 4M.
4. For every proposed Azure run, write the success criterion before it starts. For example: head-to-head score
   ≥ 0.55 against the riders final, with the margin CI above 0, and timeouts below X%. Also write the decision it
   informs. A run whose result would change nothing should not be bought.
5. How many seeds does a claim need? Use the sweep (same settings, different seeds) to estimate seed-to-seed spread
   and the smallest effect a 480-game head-to-head can detect.

**B. What does a step cost on Azure?**

6. **Cost per 1M training steps.** Give it for 2–3 candidate VM sizes, CPU-only and one GPU size, on-demand and
   spot. Base it on throughput measured on Farmshare with the same settings and thread counts, not on guesses. If
   #39 changes throughput, measure with it. Does a GPU help the network and update enough to pay for itself?
7. **The accounts.** For each one, list:
   - subscription type (Azure for Students and free-trial accounts often have low vCPU quotas, region limits, no
     spot, or a hard spending limit);
   - vCPU quota per region and family;
   - credit left and its expiry;
   - whether spot is allowed.

   These are questions for the humans if you can't read them; give the exact `az` commands they can run
   (`az vm list-usage`, `az consumption`, ...).
8. **The budget table:** per account, the runs, machine-hours, training cost, storage, egress and idle overhead,
   with a 20% reserve kept unspent. Show which runs fit an account's quota and credit, and which don't.

**C. Will a run survive and stay cheap?**

9. **Preemption and resume.** Spot VMs get evicted. Has stop and resume (`AUTO_RESUME`, resume bundles, exit
   code 3) been tested by killing a run and resuming on a different machine? Where do checkpoints and resume
   bundles go so an evicted VM loses at most one save interval (Blob storage, W&B artifacts via
   `tools/wandb_checkpoint.py`)? Which checkpoint frequency balances lost work against storage?
10. **Reproducible setup.** Write one setup script or container recipe for a fresh Ubuntu VM: JDK 11, the
    Python/numpy/torch versions the code needs (polybots needs Python 3.11+ and numpy 2.1+), the Java build, the
    engine build from its tagged source, and the repo at a recorded commit. Test it on Farmshare or a local
    container. Check that its first ~20k steps match a Farmshare run (same seed: similar losses and SPS).
11. **Inputs a run needs on the VM:**
    - the init checkpoint (both files);
    - every fixed league opponent (the league globs in `cluster/league_unit_status_wiki.sbatch`; see the HANDOFF
      note on globs picking up extra files);
    - the map pool.

    List them with sizes.
12. **A run must never burn money idle.** Cover a budget alert per account, VM auto-shutdown at job end and on
    crash, a maximum wall-clock limit, and one command that tears everything down. Who gets the alert?

**D. Will the result be valid?**

13. **Interface decisions to make before training.** Changing them afterwards invalidates the checkpoints:
    - `pushedUnitsStartFresh` as the training default (a rules revision);
    - dropping `DECLARE_WAR` and `SEND_STARS` from the extra actions;
    - Tribes vs polybots;
    - the turn limit.

    List each one, what it costs to change later, and a recommendation.
14. **Code version.** Train from `main` after #32 merges, at a recorded commit, with the CHANGELOG and contract
    version written into the experiment record.
15. **Evaluation and early stopping.**
    - What is evaluated, where (Farmshare, free), and at which steps?
    - What kill criterion stops a run early? For example, a 200k- or 500k-step head-to-head that is clearly below
      the start.
    - Which metrics in training logs are trustworthy, and which are not? League win rate is not.

**E. People**

16. Who runs which account, and what is Devin running meanwhile (PRs #39, #40, any jobs)? Make sure no run
    duplicates another and every run is recorded in `docs/experiments.md` by whoever ran it.

## What to deliver

1. **Free checks on Farmshare.** Run what you can answer for free there, in the background or as SLURM jobs, never
   in the foreground:
   - throughput benchmarks;
   - a resume test;
   - a setup-script test;
   - a short critic-warm-up diagnostic for the polybots fine-tune, if the plan depends on it.

   Label every result a diagnostic.
2. **A plan document.** Write `docs/azure-plan.md` on a new branch (`docs/azure-plan`) and open a PR for Kevin and
   Devin to review. It should contain:
   - a one-paragraph recommendation (spend now, spend after a free test, or don't spend);
   - the answers above, each with its evidence;
   - the budget table per account, with the reserve;
   - the run list, each with hypothesis, settings, steps, cost, success criterion and kill criterion;
   - the setup script and the teardown command;
   - **decisions for the humans**, as a short numbered list. Each item gives the choices and your recommendation.
3. **A short summary in chat:** the recommendation, the three biggest risks to the budget, and the decisions you need.

If the evidence says Azure money would not buy a better agent right now, say so plainly and propose the free
experiment that would change your mind. That is a valid and valuable outcome.
