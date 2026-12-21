#!/usr/bin/env python
"""Launch a three-role league (DESIGN.md section 5, CHANGELOG 190): main, main exploiter and league exploiter, each a
fast-trainer run (ppo_batched.py --scheduler ragged) sharing runs/league/<name>/ (py_rl/cleanrl/cleanrl/league_roles.py).

    PYTHONPATH=<patched engine_fast>:. KEVINZ_BOT_SRC=... KEVINZ_CHAMPION_WEIGHTS=... \
    .venv/bin/python tools/batched/launch_league.py --name l1 --init <econ11 .cleanrl_model> --steps 5000000 --dry-run

Each role is tools/batched/launch_lever_run.build (coach league, every batched kernel, --async-update) with:
- main (MPS): lever 3 (league mix 0.35/0.50/0.15, --league-latest-every), the pool as its GLOB, the econ / focus
  presets, --lr-warmup-updates and --no-anneal-lr (a constant rate after the warmup), anchor-KL teacher if asked.
- main exploiter (MPS): plays main/latest (falls back to variance PFSP over pool/main_* below 10%), outcome-only
  rewards, no teacher, per-cycle LR (warmup, then decay to --exploiter-lr-floor), resets to main's latest weights.
- league exploiter (CPU, smaller --exploiter-shape): squared PFSP over the pool plus the champion, outcome-only
  rewards and the win-gated novelty bonus, resets with probability 0.25 after each publish.
At most two learners use MPS on this Mac (a 4 GB AMD GPU); the league exploiter therefore runs on the CPU.

The new model (CHANGELOG 191; every option off by default, the commands above unchanged):
- --arch spatial_resnet_any[+...]: the network (the 512 legal-action cap becomes the arch's 16384 safety ceiling).
- --sizes 11,14[:w]: POLYVISION_ANY_SIZE=1 and the size mix (needs an any arch; each shard plays one size, so every
  role's shape needs shards >= sizes). Under any-size the league holds only any-size checkpoints: the GLOB is the
  pool (not --init) and there is no ANCESTOR, and league snapshots run batch1 (snapshot_exact is 11x11 only).
- --full-game (POLYVISION_FULL_GAME=1), --seats 2:3,3,4 (POLYVISION_N_PLAYERS=1 + the seat mix; needs --sizes),
  --tribe-inputs (POLYVISION_TRIBE_INPUTS=1). The pairing sampler then picks each game's tribes and seat count.
- --runs-dir DIR: POLYVISION_RUNS_DIR (the run folders' parent; default runs/). Trainer flags go after --.

League extensions (CHANGELOG 200-204; every option off by default, the commands above unchanged):
- --pairing-persist: each role keeps its pairing table in <root>/pairing/<role>.json (merged over its shards, kept
  across restarts, beside every checkpoint and snapshot); each exploiter snapshot carries <name>.pairing.json with
  its games against main in that cycle, and main adds them (seen from its side) to its own cells.
- --pairing-groups branch|start_tech: the pairing sampler draws groups of tribes by starting tech, then a tribe.
- --reset-critic: an exploiter reset also puts the value heads and the privileged critic back to the start.
- --new-param-lr-per-cycle cycle|reset: the exploiters' new-parameter LR window restarts per cycle (with
  --new-param-lr-updates after --).
- --diversity-every N: main logs league/diversity/* over the fingerprint files every N rollouts.
- --main-teacher-floor F (CHANGELOG 227): with --main-teacher, main's anchor-KL coefficient decays as before but never
  below F (ppo_batched --teacher-floor). Default 0: unchanged.
- --pfsp-persist (CHANGELOG 225): each role keeps its PFSP win-rate table in <its run folder>/pfsp_state/ (one
  pfsp_shard<offset>.json per shard, POLYVISION_COMBAT_LEAGUE_PFSP_STATE=pfsp_state), reloaded with halved counts
  when the role resumes.
- --elo-v2 (CHANGELOG 228): every role's training Elo also scores games against rated pool snapshots (each role
  writes <snapshot>.elo.json with its elo/estimate when it publishes), over a window of the last --elo-window-steps
  steps (default 200000), with the detail scalars (POLYVISION_ELO_SNAPSHOT_ANCHORS=1, POLYVISION_ELO_WINDOW_STEPS,
  POLYVISION_ELO_DETAIL=1). The main exploiter, which never plays the champion, gets an estimate this way.
  It also logs elo/per_hour, the Elo change per wall-clock hour over the last 2 hours (POLYVISION_ELO_RATE_HOURS=2,
  CHANGELOG 229).
Training seeds are 1,000,001 and up (one per role). --dry-run prints each command and its league settings and exits;
otherwise each role starts in the background with its log in <root>/logs/<role>.log and its pid in <root>/pids.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ROLES = ("main", "main_exploiter", "league_exploiter")
DEVICES = {"main": "mps", "main_exploiter": "mps", "league_exploiter": "cpu"}
SEED_BASE = 1_000_001  # training seeds (never the evaluation or held-out ranges)
MAX_MPS_LEARNERS = 2


def lever_ns(a, role: str, seed: int):
    """The argparse namespace launch_lever_run.build expects, for one role."""
    exploiter = role != "main"
    return argparse.Namespace(
        arm="C" if exploiter else "3", steps=a.steps, tag=f"{a.name}_{role}", prefix="league", base=a.init,
        init=a.init, econ=None if exploiter else a.econ, elo_anchors=a.elo_anchors,
        focus=None if exploiter else a.focus, critic_actor_pbx=a.critic_actor_pbx, boost_techs=None, boost_eps=0.1,
        boost_families=None, boost_family_eps=0.15, teacher_from_init=bool(a.main_teacher and not exploiter),
        teacher_decay_frac=a.main_teacher_decay_frac, save=a.save, resume=None,
        shape=a.exploiter_shape if role == "league_exploiter" else a.shape, torch_threads=a.torch_threads, seed=seed,
        no_track=a.no_track, no_mps_watermark=False, dry_run=True, extra=[])


def role_command(a, role: str, root: Path, seed: int):
    from py_rl.cleanrl.cleanrl import league_roles as LR
    from tools.batched import launch_lever_run as L

    argv, env = L.build(lever_ns(a, role, seed))
    cfg = LR.RoleConfig(role=role, root=str(root), pairing_persist=bool(getattr(a, "pairing_persist", False)))
    env.update(cfg.league_environ())
    env.update(league_extension_env(a, role))
    pool = cfg.pool_glob("*")
    env["POLYVISION_COMBAT_LEAGUE_GLOB"] = f"{pool}:{Path(a.init).resolve()}"
    env["POLYVISION_SNAPSHOT_POOL_MAX"] = str(a.snapshot_pool_max)
    env["POLYVISION_LEAGUE_PUBLISH_EVERY"] = str(a.publish_every)
    env["POLYVISION_LEAGUE_CYCLE_STEPS"] = str(a.cycle_steps)
    if a.learner_tribes:
        env["POLYVISION_POLYBOTS_LEARNER_TRIBES"] = a.learner_tribes
    if a.opponent_tribes:
        env["POLYVISION_POLYBOTS_OPPONENT_TRIBES"] = a.opponent_tribes
    flags = ["--lr-warmup-updates", str(a.lr_warmup_updates)]
    if role == "main":
        flags += ["--no-anneal-lr"]
        if float(getattr(a, "main_teacher_floor", 0.0) or 0.0) > 0.0:  # CHANGELOG 227 (needs --main-teacher)
            flags += ["--teacher-floor", str(float(a.main_teacher_floor))]
    else:
        env.update(LR.OUTCOME_ONLY_REWARD_ENV)
        env.pop("POLYVISION_COMBAT_LEAGUE_MIX", None)
        env["POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB"] = "0" if role == "main_exploiter" else env.get(
            "POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB", "0.35")
        env["POLYVISION_LEAGUE_NOVELTY_BETA"] = str(a.novelty_beta)
        for k in ("POLYVISION_ANCHOR_BOOST_TECHS", "POLYVISION_ANCHOR_BOOST_FAMILIES"):
            env.pop(k, None)
        flags += ["--lr-floor", str(a.exploiter_lr_floor)]
        if "--teacher" in argv:
            raise SystemExit("internal: an exploiter command carries --teacher")
    argv, env = new_model_overlay(a, argv, env, root)
    if DEVICES[role] == "cpu" or getattr(a, "cpu", False):
        argv = [x for x in argv if x != "--mps"] + ["--no-cuda"]
        env.pop("PYTORCH_MPS_HIGH_WATERMARK_RATIO", None)
        env.pop("PYTORCH_MPS_LOW_WATERMARK_RATIO", None)
    for kv in getattr(a, "set_env", None) or []:  # CHANGELOG 223: --set-env KEY=VALUE, every role, applied last
        key, value = kv.split("=", 1)
        env[key] = value
    i = argv.index("--total-timesteps")
    argv = argv[:i] + flags + argv[i:]
    return argv, env


def league_extension_env(a, role: str) -> dict:
    """The CHANGELOG 200-204 (and 225, 228) options' variables for one role (empty with none of them)."""
    env = {}
    if getattr(a, "pairing_groups", None):
        env["POLYVISION_LEAGUE_PAIRING_GROUPS"] = a.pairing_groups
    if role != "main":
        if getattr(a, "reset_critic", False):
            env["POLYVISION_LEAGUE_RESET_CRITIC"] = "1"
        if getattr(a, "new_param_lr_per_cycle", None):
            env["POLYVISION_LEAGUE_NEW_PARAM_LR_PER_CYCLE"] = a.new_param_lr_per_cycle
    elif int(getattr(a, "diversity_every", 0) or 0) > 0:
        env["POLYVISION_LEAGUE_DIVERSITY_EVERY"] = str(int(a.diversity_every))
    if getattr(a, "pfsp_persist", False):  # CHANGELOG 225: relative, so inside the role's run folder (ppo_ragged)
        env["POLYVISION_COMBAT_LEAGUE_PFSP_STATE"] = "pfsp_state"
    if getattr(a, "elo_v2", False):  # CHANGELOG 228: snapshot anchors, a step window, the detail scalars
        env["POLYVISION_ELO_SNAPSHOT_ANCHORS"] = "1"
        env["POLYVISION_ELO_WINDOW_STEPS"] = str(int(getattr(a, "elo_window_steps", 200_000)))
        env["POLYVISION_ELO_DETAIL"] = "1"
        env["POLYVISION_ELO_RATE_HOURS"] = "2"  # CHANGELOG 229: elo/per_hour over the last 2 wall hours
    return env


def _flag_value(argv, flag):
    return argv[argv.index(flag) + 1] if flag in argv else None


def _set_flag(argv, flag, value):
    argv = list(argv)
    if flag in argv:
        argv[argv.index(flag) + 1] = str(value)
    else:
        argv += [flag, str(value)]
    return argv


def _drop_flag(argv, flag):
    argv = list(argv)
    if flag in argv:
        i = argv.index(flag)
        del argv[i:i + 2]
    return argv


NEW_MODEL_KEYS = ("arch", "sizes", "full_game", "seats", "tribe_inputs", "runs_dir", "extra", "size_curriculum",
                  "stratz_coef", "stratz_turn")


def new_model_overlay(a, argv, env, root: Path):
    """--arch / --sizes / --full-game / --seats / --tribe-inputs / --runs-dir / extra trainer flags (CHANGELOG 191).
    With none of them the command and environment are returned unchanged."""
    from py_rl.cleanrl.cleanrl.spatial_any import parse_any_arch

    a = argparse.Namespace(**{k: getattr(a, k, None) for k in NEW_MODEL_KEYS})
    any_arch = bool(a.arch) and bool(parse_any_arch(a.arch)[0])
    if a.arch:
        argv = _set_flag(argv, "--network-arch", a.arch)
        if any_arch:  # the arch's safety ceiling (ppo_ragged.any_legal_ceiling) instead of the 512 cap
            argv = _drop_flag(argv, "--max-legal-actions")
    if a.sizes:
        if not any_arch:
            raise SystemExit("--sizes (POLYVISION_ANY_SIZE=1) needs --arch spatial_resnet_any[+...]")
        from pol_env.Tribes.py import any_size as AS

        mix = AS.parse_sizes(a.sizes)
        shards = int(_flag_value(argv, "--shards") or 1)
        if a.size_curriculum:  # sizecurr: shards take turns at the sizes, so fewer shards than sizes is fine
            from pol_env.Tribes.py import size_curriculum as SC
            if a.size_curriculum not in SC.MODES:
                raise SystemExit(f"--size-curriculum {a.size_curriculum!r}: expected one of {SC.MODES}")
            if len(mix) < 2:
                raise SystemExit("--size-curriculum needs --sizes with at least two sizes")
            env[SC.CURRICULUM_ENV_VAR] = a.size_curriculum
        elif shards < len(mix):
            raise SystemExit(f"--sizes {a.sizes}: {len(mix)} sizes need shards >= {len(mix)} (one engine Batch per "
                             f"size); this role's shape has {shards}")
        env["POLYVISION_ANY_SIZE"] = "1"
        env["POLYVISION_POLYBOTS_SIZES"] = a.sizes
        env.pop("POLYVISION_POLYBOTS_SIZE", None)
        # any-size leagues hold any-size checkpoints only (CHANGELOG 184 known gaps): the pool, not --init
        env["POLYVISION_COMBAT_LEAGUE_GLOB"] = LR_pool_glob(root)
        env.pop("POLYVISION_COMBAT_LEAGUE_ANCESTOR", None)
        argv = _set_flag(argv, "--snapshot-batch", "batch1")
    if a.size_curriculum and not a.sizes:
        raise SystemExit("--size-curriculum needs --sizes (POLYVISION_ANY_SIZE=1)")
    if a.full_game:
        env["POLYVISION_FULL_GAME"] = "1"
        env["POLYVISION_POLYBOTS_MONUMENTS"] = "1"  # enable_full_game refuses without it
    if a.seats:
        if not a.sizes:
            raise SystemExit("--seats (POLYVISION_N_PLAYERS=1) needs --sizes (POLYVISION_ANY_SIZE=1)")
        from pol_env.Tribes.py import n_players as NP

        NP.parse_seats(a.seats)  # validated here, before anything starts
        env["POLYVISION_N_PLAYERS"] = "1"
        env["POLYVISION_POLYBOTS_SEATS"] = a.seats
    if a.tribe_inputs:
        env["POLYVISION_TRIBE_INPUTS"] = "1"
    if a.stratz_coef is not None:  # strategy z (stratz_v1): main is conditioned; the exploiters always get the free z
        from py_rl.cleanrl.cleanrl.strategy_z import has_stratz_suffix
        if not has_stratz_suffix(a.arch):
            raise SystemExit("--stratz-coef (POLYVISION_STRATZ=1) needs --arch spatial_resnet_any...+stratz_v1")
        main = env.get("POLYVISION_LEAGUE_ROLE") == "main"
        env.update({"POLYVISION_STRATZ": "1", "POLYVISION_LEAGUE_FINGERPRINT": "1",
                    "POLYVISION_STRATZ_TURN": str(int(a.stratz_turn if a.stratz_turn is not None else 10)),
                    "POLYVISION_STRATZ_COEF": str(float(a.stratz_coef)) if main else "0",
                    "POLYVISION_STRATZ_FREE_PROB": env.get("POLYVISION_STRATZ_FREE_PROB", "0.25") if main else "1"})
    if a.runs_dir:
        env["POLYVISION_RUNS_DIR"] = str(Path(a.runs_dir).resolve())
    if a.extra:
        i = argv.index("--total-timesteps")
        argv = argv[:i] + list(a.extra) + argv[i:]
    return argv, env


def LR_pool_glob(root: Path) -> str:
    from py_rl.cleanrl.cleanrl import league_roles as LR

    return LR.RoleConfig(role="main", root=str(root)).pool_glob("*")


def build_all(a):
    root = Path(a.root or (REPO / "runs" / "league" / a.name)).resolve()
    roles = [r.strip() for r in a.roles.split(",") if r.strip()]
    for r in roles:
        if r not in ROLES:
            raise SystemExit(f"--roles: {r!r} is not one of {ROLES}")
    mps = [r for r in roles if DEVICES[r] == "mps" and not getattr(a, "cpu", False)]
    if len(mps) > MAX_MPS_LEARNERS:
        raise SystemExit(f"at most {MAX_MPS_LEARNERS} MPS learners on this Mac (got {mps})")
    out = []
    for k, role in enumerate(ROLES):
        if role in roles:
            argv, env = role_command(a, role, root, a.seed + k)
            out.append((role, argv, env))
    return root, out


def shown_env(env: dict) -> dict:
    keep = ("POLYVISION_LEAGUE", "POLYVISION_COMBAT_LEAGUE", "POLYVISION_SNAPSHOT_POOL", "POLYVISION_POLYBOTS_LEARNER",
            "POLYVISION_POLYBOTS_OPPONENT_TRIBES", "POLYVISION_ANY_SIZE", "POLYVISION_POLYBOTS_SIZES",
            "POLYVISION_SIZE_CURRICULUM",
            "POLYVISION_FULL_GAME", "POLYVISION_N_PLAYERS", "POLYVISION_POLYBOTS_SEATS", "POLYVISION_TRIBE_INPUTS",
            "POLYVISION_STRATZ",
            "POLYVISION_RUNS_DIR", "POLYVISION_COMBAT_REWARD_SHAPING_SCALE",
            "POLYVISION_COMBAT_REWARD_TURN_PENALTY", "POLYVISION_COMBAT_REWARD_EARLY_WIN",
            "POLYVISION_COMBAT_REWARD_TERMINAL_POTENTIAL")
    return {k: v for k, v in sorted(env.items()) if k.startswith(keep)}


def parse_args(argv=None):
    """The launcher's arguments (also used by tools/batched/resume_loop.py)."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True, help="league name: runs/league/NAME")
    p.add_argument("--init", required=True, help="warm start of every role (e.g. econ11) and the first pool member")
    p.add_argument("--steps", type=int, required=True, help="total steps per role")
    p.add_argument("--root", help="shared league folder (default runs/league/NAME)")
    p.add_argument("--roles", default=",".join(ROLES))
    p.add_argument("--econ", type=int, default=4, help="main's econ preset (launch_lever_run ECON)")
    p.add_argument("--focus", type=int, help="main's focus preset")
    p.add_argument("--main-teacher", action="store_true", help="main: anchor-KL teacher = --init")
    p.add_argument("--main-teacher-decay-frac", type=float, default=0.5)
    p.add_argument("--main-teacher-floor", type=float, default=0.0,
                   help="main, with --main-teacher: the anchor-KL coef never decays below this (ppo_batched "
                        "--teacher-floor, CHANGELOG 227; default 0 = decays to 0 as before)")
    p.add_argument("--critic-actor-pbx", action="store_true")
    p.add_argument("--elo-anchors", default="champion_polybots=1000")
    p.add_argument("--publish-every", type=int, default=250_000, help="main: steps between frozen pool copies")
    p.add_argument("--cycle-steps", type=int, default=1_000_000, help="exploiters: steps per cycle")
    p.add_argument("--novelty-beta", type=float, default=0.1)
    p.add_argument("--lr-warmup-updates", type=int, default=20)
    p.add_argument("--exploiter-lr-floor", type=float, default=0.1)
    p.add_argument("--snapshot-pool-max", type=int, default=24)
    p.add_argument("--learner-tribes", help="POLYVISION_POLYBOTS_LEARNER_TRIBES (e.g. 4,7,10,13)")
    p.add_argument("--opponent-tribes", help="POLYVISION_POLYBOTS_OPPONENT_TRIBES")
    p.add_argument("--shape", default="4,512,4096", help="main / main exploiter: shards,slots,rows")
    p.add_argument("--exploiter-shape", default="2,256,2048", help="league exploiter (CPU): shards,slots,rows")
    p.add_argument("--save", type=int, default=25_000)
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=SEED_BASE)
    p.add_argument("--no-track", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the three commands and exit")
    # the new model (CHANGELOG 191): all off by default
    p.add_argument("--arch", help="--network-arch for every role (e.g. spatial_resnet_any)")
    p.add_argument("--sizes", help="POLYVISION_ANY_SIZE=1 with this size mix, e.g. 11,14:2,16")
    p.add_argument("--size-curriculum", choices=("rotate", "weak"),
                   help="POLYVISION_SIZE_CURRICULUM: shards take turns at the sizes (rotate: the --sizes weights over "
                        "time; weak: weights lean toward sizes with a weak recent score). Knobs: "
                        "POLYVISION_SIZE_CURRICULUM_* (pol_env/Tribes/py/size_curriculum.py)")
    p.add_argument("--full-game", action="store_true", help="POLYVISION_FULL_GAME=1")
    p.add_argument("--seats", help="POLYVISION_N_PLAYERS=1 with this seat mix, e.g. 2:3,3,4")
    p.add_argument("--tribe-inputs", action="store_true", help="POLYVISION_TRIBE_INPUTS=1")
    p.add_argument("--stratz-coef", type=float, help="strategy z (stratz_v1; --arch ...+stratz_v1): main's "
                   "pseudo-reward coefficient (0: conditioning only); the exploiters play the free z")
    p.add_argument("--stratz-turn", type=int, help="POLYVISION_STRATZ_TURN: the turn of z's counts (default 10)")
    p.add_argument("--runs-dir", help="parent folder of the run folders (POLYVISION_RUNS_DIR; default runs/)")
    p.add_argument("--cpu", action="store_true", help="every role on the CPU (smoke tests)")
    # league extensions (CHANGELOG 200-204): all off by default
    p.add_argument("--pairing-persist", action="store_true",
                   help="persist / merge each role's pairing table and hand exploiter tables back to main")
    p.add_argument("--pairing-groups", choices=("branch", "start_tech"),
                   help="pairing sampler over groups of tribes by starting tech")
    p.add_argument("--reset-critic", action="store_true", help="exploiter resets also reset the critic")
    p.add_argument("--new-param-lr-per-cycle", choices=("cycle", "reset"),
                   help="exploiters: restart the --new-param-lr-updates window per cycle")
    p.add_argument("--diversity-every", type=int, default=0, help="main: league/diversity/* every N rollouts")
    p.add_argument("--pfsp-persist", action="store_true",
                   help="keep each role's PFSP win-rate table in <run folder>/pfsp_state across --resume "
                        "(POLYVISION_COMBAT_LEAGUE_PFSP_STATE, CHANGELOG 225)")
    p.add_argument("--elo-v2", action="store_true",
                   help="training Elo also against rated pool snapshots, over a step window, with CIs, rates and "
                        "splits (POLYVISION_ELO_SNAPSHOT_ANCHORS / _WINDOW_STEPS / _DETAIL, CHANGELOG 228)")
    p.add_argument("--elo-window-steps", type=int, default=200_000,
                   help="with --elo-v2: POLYVISION_ELO_WINDOW_STEPS (games older than this many steps are dropped)")
    p.add_argument("--set-env", action="append", default=[], metavar="KEY=VALUE",
                   help="an environment variable for every role, set after the launcher's own (repeatable); the "
                        "launcher drops the calling shell's POLYVISION_* variables, so options without a flag of "
                        "their own (POLYVISION_SCALE_EPISODE_CAPS, POLYVISION_WANDB_LIVE, ...) go here")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="after --: more trainer flags for every role")
    a = p.parse_args(argv)
    a.extra = [x for x in a.extra if x != "--"]
    for kv in a.set_env:
        if "=" not in kv or not kv.split("=", 1)[0].strip():
            raise SystemExit(f"--set-env {kv!r}: expected KEY=VALUE")
    if a.main_teacher_floor < 0 or (a.main_teacher_floor > 0 and not a.main_teacher):
        raise SystemExit("--main-teacher-floor needs --main-teacher (and must be >= 0)")
    if a.elo_window_steps <= 0:
        raise SystemExit("--elo-window-steps must be positive")
    if a.seed < SEED_BASE:
        raise SystemExit(f"--seed {a.seed}: training seeds start at {SEED_BASE}")
    return a


def main(argv=None):
    a = parse_args(argv)
    root, cmds = build_all(a)
    for role, argv_, env in cmds:
        print(f"[{role}] device={'cpu' if a.cpu else DEVICES[role]}", flush=True)
        print(f"[{role}] ARGV {' '.join(argv_)}", flush=True)
        print(f"[{role}] ENV+ {json.dumps(shown_env(env), sort_keys=True)}", flush=True)
    if a.dry_run:
        return 0
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    pids = {}
    for role, argv_, env in cmds:
        with open(logs / f"{role}.log", "ab") as log:
            proc = subprocess.Popen([sys.executable, "-W", "ignore", *argv_], cwd=str(REPO), env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        pids[role] = proc.pid
        print(f"[{role}] started pid {proc.pid}, log {logs / (role + '.log')}", flush=True)
    (root / "pids.json").write_text(json.dumps(pids, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
