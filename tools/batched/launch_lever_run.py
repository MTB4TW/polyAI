#!/usr/bin/env python
"""Launch one lever / econ training run with the fast trainer (ppo_batched.py --scheduler ragged), as Kevin ran the
Dec 14-15 lever and econ runs on his Mac (docs/kevin-econ-runs.md has the results and the exact v7 command).

    PYTHONPATH=<patched engine_fast> KEVINZ_BOT_SRC=<kevinz-bot/src> KEVINZ_CHAMPION_WEIGHTS=<champion final.npz> \
    .venv/bin/python tools/batched/launch_lever_run.py --arm 3 --steps 1000000 --tag econ8 \
        --init runs/init/econ_v6/model_checkpoint_1001332.cleanrl_model --econ 4 --critic-actor-pbx \
        --boost-techs ROADS --boost-eps 0.2 --boost-families BUILD_ROAD --boost-family-eps 0.2 \
        --teacher-from-init --teacher-decay-frac 1.0 --save 25000

Base: winter B_250k's rewards and the coach league mix (tools/batched/bench_combined.coach_env), every batched kernel
on, 4 shards x 512 slots, 4096 rows per rollout, --async-update, advantage filtering (q 0.75). Levers (--arm, any
combination of the digits, or C for control): 1 = anchor-KL teacher (B_250k), 2 = shaping decays to 0 over the last
40% (terminal potential off), 3 = AlphaStar-style league mix 0.35/0.50/0.15, 4 = human behaviour cloning.
--econ N adds the econ reward preset N (CHANGELOG 167-171, 175): 4 is v7's, 5 is Run R's (stronger roads). The run logs to W&B unless --no-track.
The device is CUDA when available, else MPS (the recipe's --mps is ignored on a CUDA machine), else CPU.
Prints the trainer command, then replaces this process with it."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

B_250K = REPO / "runs/init/winter_B_250k/model_checkpoint_250000.cleanrl_model"
R = "POLYVISION_COMBAT_REWARD_"

BASE_REWARDS = dict(LEVEL_UP="1.0", STAR_HOARD="0.05", STAR_HOARD_THRESHOLD="8", GIANT="5", MONUMENT="2.0",
                    MONUMENT_CITY_LEVEL="0.5", EXPLORER_WASTE="1.0", UNIT_DIVERSITY="0.5", UNIT_TYPES="0.2",
                    GIANT_USE="0.05", GIANT_KILL="0.5", STAR_SPEND="0.015", FRONTLINE_ROAD="0.1",
                    UNIT_EXPOSED="1.5", EXPOSED_LOSS="1.0")

# econ presets (CHANGELOG 167, 169, 170 and v7); each also turns frontline_road off (econ_road_attack replaces it)
ECON = {
    1: dict(ECON_TECH_FIRST="3.0", ECON_TECH_SECOND="2.0", ECON_TECH_FARM_FIRST="1.0", ECON_TECH_MISSED="0.25",
            ECON_CONNECT="2.0", ECON_CONNECT_PROGRESS="0.15", ECON_ROAD_ATTACK="0.25", ECON_FARM="0.3",
            ECON_FARM_LEVEL="0.2", ECON_FARM_LEVELUP="0.5", ECON_CAPITAL_LEVEL="0.5"),
    2: dict(ECON_TECH_FIRST="6.0", ECON_TECH_SECOND="4.0", ECON_TECH_FARM_FIRST="3.0", ECON_TECH_MISSED="0.5",
            ECON_TECH_BONUS_MULTIPLE="0", ECON_TECH_MISSED_MULTIPLE="2.0", ECON_CONNECT="3.0",
            ECON_CONNECT_PROGRESS="0.3", ECON_ROAD_ATTACK="0.4", ECON_FARM="0.5", ECON_FARM_LEVEL="0.25",
            ECON_FARM_LEVELUP="1.0", ECON_CAPITAL_LEVEL="0.5"),
    3: dict(ECON_TECH_FIRST="6.0", ECON_TECH_SECOND="4.0", ECON_TECH_FARM_FIRST="3.0", ECON_TECH_MISSED="1.0",
            ECON_TECH_BONUS_MULTIPLE="0", ECON_TECH_MISSED_MULTIPLE="1.0", ECON_CONNECT="3.0",
            ECON_CONNECT_PROGRESS="0.3", ECON_ROAD_ATTACK="0.4", ECON_FARM="0.5", ECON_FARM_LEVEL="0.25",
            ECON_FARM_LEVELUP="1.0", ECON_CAPITAL_LEVEL="0.5"),
    # v7: v6 bought Farming in 26/40 probe games but Roads in 0; Roads-first 6->10, Farming-first 3->2, missed 1->2,
    # connections 3->6, progress 0.3->0.8, attack roads 0.4->0.8 (cap 4->6); farms unchanged
    4: dict(ECON_TECH_FIRST="10.0", ECON_TECH_SECOND="4.0", ECON_TECH_FARM_FIRST="2.0", ECON_TECH_MISSED="2.0",
            ECON_TECH_BONUS_MULTIPLE="0", ECON_TECH_MISSED_MULTIPLE="1.0", ECON_CONNECT="6.0",
            ECON_CONNECT_PROGRESS="0.8", ECON_ROAD_ATTACK="0.8", ECON_ROAD_ATTACK_CAP="6", ECON_FARM="0.5",
            ECON_FARM_LEVEL="0.25", ECON_FARM_LEVELUP="1.0", ECON_CAPITAL_LEVEL="0.5"),
}
# Run R (CHANGELOG 175): v7 researched Roads in 13/40 probe games, built 0.88 roads/game and connected 0 cities, so
# preset 4 with stronger road terms: connections 6->15, progress 0.8->2.5, missed 2->3, middle game ends at turn 10
# (default 14). Farm, road-attack and boost terms as in preset 4.
ECON[5] = dict(ECON[4], ECON_CONNECT="15.0", ECON_CONNECT_PROGRESS="2.5", ECON_TECH_MISSED="3.0",
               ECON_WINDOW_END="10")

# focus presets (CHANGELOG 177, pol_env/Tribes/py/focus_rewards.py): Devin's Dec 16 review of econ11's games. Small
# rewards for stepping on and examining ruins, convex pay for high city levels and for building in our biggest
# cities (giants), and a small penalty for moving off a foreign village with no enemy within 3 tiles.
FOCUS = {
    1: dict(RUIN_STEP="0.5", RUIN_EXAMINE="1.0", CITY_LEVEL_FOCUS="0.5", FOCUS_BUILD="0.3", VILLAGE_BOUNCE="1.0",
            VILLAGE_BOUNCE_RADIUS="3"),
}

# Devin's Dec 17 presets (CHANGELOG 182, pol_env/Tribes/py/econ_rules.py): progress toward a level-up that hangs over
# a whole turn, population in cities close to a giant and the spend that gets them there, monuments valued by the
# level their population reaches (the flat per-monument pay of BASE_REWARDS is turned off), and killing enemy units
# about to become veterans; healing damaged units out of reach (0.25 per HP healed) and kills that promote (1.5).
# hanging_population (pop gained without a level-up) stays at the coach's 1.0.
DEVIN = {
    1: dict(HANGING_STUCK="0.3", GIANT_PROGRESS="0.5", GIANT_MISSED="1.0", GIANT_NEAR_POP="3",
            MONUMENT_LEVEL3="2.0", MONUMENT_GIANT="6.0", MONUMENT_WASTE="2.0", MONUMENT="0", MONUMENT_CITY_LEVEL="0",
            KILL_VETERAN_THREAT="1.0", SAFE_HEAL="0.25", KILL_PROMOTES="1.5",
            MINDBENDER_REACH="1.0"),
}
# 2 (CHANGELOG 184): preset 1 with safe_heal 4x stronger. At 0.25 per HP econ13 (5M) still left no unit to heal and
# gave up a safe heal about 16-17 times per game; 1.0 per HP makes a 4-HP heal worth +4 at END_TURN and moving off it -4.
DEVIN[2] = dict(DEVIN[1], SAFE_HEAL="1.0")


def build(a) -> tuple:
    import tools.batched.bench_combined as bc
    import tools.batched.record_traces as rt

    base = Path(a.base).resolve()
    rt.ALLFEAT_1M = base  # coach_env's league glob default
    init = Path(a.init).resolve() if a.init else base
    for p in (base, init):
        if not p.exists() or not Path(str(p) + ".action_interface.json").exists():
            raise SystemExit(f"checkpoint or its sidecar missing: {p} (tools/wandb_checkpoint.py download ...)")
    env = bc.coach_env(True)
    env["POLYVISION_COMBAT_LEAGUE_GLOB"] = str(base) if init == base else f"{base}:{init}"
    env["POLYVISION_POLYBOTS_MONUMENTS"] = "1"
    env.pop("POLYVISION_POLYBOTS_DIPLOMACY_TECH", None)
    env.update({R + k: v for k, v in BASE_REWARDS.items()})
    if a.econ:
        env.update({R + k: v for k, v in ECON[a.econ].items()})
        env[R + "FRONTLINE_ROAD"] = "0"
        if a.econ >= 3:
            env["POLYVISION_COMBAT_UNUSED_TECH_EXEMPT"] = "ROADS,FARMING"
    if a.elo_anchors:  # running Elo on W&B (CHANGELOG 179): opp=rating,... from the league ladder
        env["POLYVISION_ELO_ANCHORS"] = a.elo_anchors
    if a.focus:
        env.update({R + k: v for k, v in FOCUS[a.focus].items()})
    if a.devin:
        env.update({R + k: v for k, v in DEVIN[a.devin].items()})
    if a.legal_truncate:  # CHANGELOG 183: keep max_legal of the legal actions instead of crashing on a rare position
        env["POLYVISION_TRAIN_LEGAL_TRUNCATE"] = "1"
    if a.rules:  # play-time masks (econ_rules.py): the learner trains under them, its sidecar records them
        from pol_env.Tribes.py import econ_rules
        env[econ_rules.RULES_ENV_VAR] = econ_rules.rules_label(econ_rules.parse_rules(a.rules))
    rec = list(bc.RECIPE)
    rec[rec.index("--init-from") + 1] = str(init)
    rec[rec.index("--torch-threads") + 1] = str(a.torch_threads)
    rec[rec.index("--save-frequency") + 1] = str(a.save or max(a.steps // 4, 4096))
    shards, slots, rows = (int(x) for x in a.shape.split(","))
    flags = ["--adv-filter-quantile", "0.75", "--adv-filter-min", "0.01", "--learner-uploads"]
    levers = set() if a.arm in ("C", "control") else set(a.arm)
    teacher = None
    if "1" in levers:
        teacher = (str(base), "0.5")
    if a.teacher_from_init:
        teacher = (str(init), str(a.teacher_decay_frac))
    if teacher:
        flags += ["--teacher", f"checkpoint:{teacher[0]}", "--teacher-coef", "1.0", "--teacher-decay-frac", teacher[1]]
    if "2" in levers:
        flags += ["--shaping-scale-schedule", "0:1.0,0.6:1.0,1.0:0.0"]
        env[R + "TERMINAL_POTENTIAL"] = "0"
    if "3" in levers:
        env["POLYVISION_COMBAT_LEAGUE_MIX"] = "0.35,0.50,0.15"
        flags += ["--league-latest-every", str(max(1, 12288 // rows))]
    if "4" in levers:
        flags += ["--human-bc-data", str(REPO / "runs/human_bc/b250k_recovered"), "--human-bc-coef", "0.05",
                  "--human-bc-decay-steps", str(a.steps), "--human-bc-batch", "128"]
    if a.resume:
        i = rec.index("--init-from")
        del rec[i:i + 2]
        flags += ["--resume", a.resume]
    if not a.no_track:  # W&B live (CHANGELOG 166); x axis = environment step (CHANGELOG 174)
        flags += ["--track", "--wandb-project-name", "polyAI", "--wandb-entity", "polyai-stanford"]
    flags += a.extra
    env["POLYVISION_COMBAT_LEAGUE_ANCESTOR"] = str(init)
    if a.boost_techs:  # CHANGELOG 171-172
        env["POLYVISION_ANCHOR_BOOST_TECHS"], env["POLYVISION_ANCHOR_BOOST_EPS"] = a.boost_techs, str(a.boost_eps)
    if a.boost_families:
        env["POLYVISION_ANCHOR_BOOST_FAMILIES"] = a.boost_families
        env["POLYVISION_ANCHOR_BOOST_FAMILY_EPS"] = str(a.boost_family_eps)
    if a.critic_actor_pbx:  # CHANGELOG 173
        env["POLYVISION_PRIVILEGED_CRITIC_ACTOR_PBX"] = "1"
    if not a.no_mps_watermark:  # a 4 GB AMD GPU faults when MPS oversubscribes its VRAM; harmless elsewhere
        high, low = (a.mps_watermark or "1.0,0.8").split(",")  # a 24 GB MacBook Air needs less: its UI shares the memory
        env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"], env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = high, low
    argv = [str(bc.BATCHED), *bc.ALL_ON, "--shards", str(shards), *rec, "--num-envs", str(slots), "--num-steps", "8",
            "--num-minibatches", "8", "--scheduler", "ragged", "--slots", str(slots), "--rows-per-rollout", str(rows),
            "--async-update", "--save-model", *flags, "--total-timesteps", str(a.steps), "--seed", str(a.seed),
            "--exp-name", f"{a.prefix}_{a.tag}_{a.arm}"]
    return argv, env


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arm", required=True, help="lever digits (e.g. 3, 23, 1234) or C for control")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--tag", required=True, help="exp name = PREFIX_TAG_ARM")
    p.add_argument("--prefix", default="kevin_lev")
    p.add_argument("--base", default=str(B_250K), help="B_250k: the league's first snapshot and lever 1's teacher")
    p.add_argument("--init", help="start from this checkpoint (default --base); joins the league glob as ancestor")
    p.add_argument("--econ", type=int, choices=sorted(ECON), help="econ reward preset (4 = v7, 5 = Run R: stronger roads)")
    p.add_argument("--elo-anchors", default="champion_polybots=1000",
                   help="league opponents with fixed ladder ratings, opp=rating,... (179): logs elo/estimate")
    p.add_argument("--focus", type=int, choices=sorted(FOCUS), help="focus reward preset (177): ruins, city levels, "
                   "village bounces")
    p.add_argument("--devin", type=int, choices=sorted(DEVIN), help="Devin's Dec 17 reward preset (182): hanging "
                   "population, giants, monument placement, veteran threats")
    p.add_argument("--legal-truncate", action="store_true", help="a position with more legal actions than "
                   "--max-legal-actions keeps an evenly spaced subset (END_TURN always) instead of crashing (183)")
    p.add_argument("--rules", default=None, help="play-time masks (182): all, or a comma list of "
                   "explorer,no_suicide,attack_order,veteran")
    p.add_argument("--critic-actor-pbx", action="store_true", help="critic reads the actor's extra inputs (173)")
    p.add_argument("--boost-techs", help="research boost techs, e.g. ROADS or ROADS,FARMING (171)")
    p.add_argument("--boost-eps", type=float, default=0.1)
    p.add_argument("--boost-families", help="action families to boost, e.g. BUILD_ROAD (172)")
    p.add_argument("--boost-family-eps", type=float, default=0.15)
    p.add_argument("--teacher-from-init", action="store_true", help="anchor-KL teacher = --init (v6, v7)")
    p.add_argument("--teacher-decay-frac", type=float, default=0.5)
    p.add_argument("--save", type=int, help="checkpoint every N steps (W&B rows wait for a checkpoint: use ~25000)")
    p.add_argument("--resume", help="resume this run directory (keeps its W&B run)")
    p.add_argument("--shape", default="4,512,4096", help="shards,slots,rows per rollout")
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-track", action="store_true")
    p.add_argument("--no-mps-watermark", action="store_true")
    p.add_argument("--mps-watermark", default=None, help="HIGH,LOW MPS watermark ratios (default 1.0,0.8); lower keeps "
                   "the GPU's pool from pinning the memory a laptop's window server needs")
    p.add_argument("--dry-run", action="store_true", help="print the command and exit")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="after --: more trainer flags")
    a = p.parse_args(argv)
    a.extra = [x for x in a.extra if x != "--"]
    cmd, env = build(a)
    print("ARGV", " ".join(cmd), flush=True)
    print("ENV+", {k: v for k, v in sorted(env.items()) if k.startswith(("POLYVISION_COMBAT_LEAGUE", "POLYVISION_ANCHOR",
                                                                         "POLYVISION_PRIVILEGED", R))}, flush=True)
    if a.dry_run:
        return 0
    os.chdir(REPO)
    os.execve(sys.executable, [sys.executable, "-W", "ignore", *cmd], env)


if __name__ == "__main__":
    sys.exit(main())
