#!/usr/bin/env python
"""P7-style M2 gate (batched-pipeline plan): tools/evaluate_polybots.py driven through the slot machine.

The evaluator plays one game at a time on its own 1-slot EngineGame. Here the same schedule is played G games at a
time on one shared EngineBatch: each game is the evaluator's own `play_game`, turned into a slot coroutine by a
source transform (its single `kind = game.play(index)` becomes `kind = yield from _machine_play(game, index)`,
everything else is the evaluator's code, so it cannot drift), on a `slot_machine.MachineGame`, and
`SlotMachine.run` plays every pending move of the wave with one batched engine step. Each slot has its own learner
PolicySeat (its own encoder copy and snapshot model) and its own champion seat; rush opponents are built per game
exactly as the evaluator builds them.

    python tools/batched/eval_slots.py --model-path X.cleanrl_model --opponents rush champion_polybots \\
        --seed-start 1 --seeds 20 [--slots 8] [--output-root runs/batched_eval]

runs the evaluator itself (sequential, the reference) and the slot version into --output-root (default
runs/batched_eval, never outputs/evaluations: diagnostics, not committed), and compares episodes.jsonl row by
row; every field must be equal except the wall-clock `duration_seconds`. Exit 0 when identical. Polybots engine
and --model-path learners only. Diagnostic, not canonical (CLAUDE.md rule 2); seeds 20000-29999 are refused by
the evaluator's own checks.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import textwrap
import time
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PLAY_LINE = "kind = game.play(index)"
LEARNER_LINE = "index = pe.seat_move(learner, turn, game.turns_ended[mover], game.tribe_pair(mover))"  # CHANGELOG 182
SKIP_FIELDS = ("duration_seconds",)


def _machine_play(game, index):
    pre = game.begin_play(int(index))
    applied = yield ("play", int(index))
    return game.finish_play(pre, applied)


def play_game_gen(wired: bool = False):
    """evaluate_polybots.play_game as a slot coroutine (same globals, one line changed). `wired` (kernel wiring,
    batched/wiring.py): the learner's PolicySeat.move becomes a coroutine whose encode is answered by the machine's
    ObservePipeline (a second one-line change)."""
    from tools import evaluate_polybots as EP

    src = textwrap.dedent(inspect.getsource(EP.play_game))
    if src.count(PLAY_LINE) != 1:
        raise RuntimeError(f"evaluate_polybots.play_game changed: expected exactly one {PLAY_LINE!r}")
    src = src.replace("def play_game(", "def play_game_gen(", 1).replace(
        PLAY_LINE, "kind = yield from _machine_play(game, index)")
    if wired:
        if src.count(LEARNER_LINE) != 1:
            raise RuntimeError(f"evaluate_polybots.play_game changed: expected exactly one {LEARNER_LINE!r}")
        src = src.replace(LEARNER_LINE,
                          "index = yield from _wired_move(learner, turn, game.turns_ended[mover], "
                          "game_tribes=game.tribe_pair(mover))")
    ns = dict(vars(EP))
    ns["_machine_play"] = _machine_play
    if wired:
        import functools

        from pol_env.Tribes.py.batched.wiring import ROLE_LEARNER, policy_seat_move_gen
        ns["_wired_move"] = functools.partial(policy_seat_move_gen, role=ROLE_LEARNER)  # memory bank row 0
    exec(compile(src, f"<slot {EP.__file__}:play_game>", "exec"), ns)
    return ns["play_game_gen"]


def run_slots(argv: List[str], slots: int = 8, kernels: str = "all=legacy") -> Path:
    """The evaluator's schedule and settings (its own parse_args and setup steps), played G games at a time."""
    from tools import evaluate_polybots as EP
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from tools.evaluate_combat import clear_training_only_environment, environment_settings

    args = EP.parse_args(argv)
    if args.engine != "polybots" or args.model_path is None:
        raise SystemExit("eval_slots: --engine polybots with a --model-path learner only")
    if any(o.startswith(("snapshot:", "kevinz:")) for o in args.opponents):
        raise SystemExit("eval_slots: opponents rush, heuristic, random and champion_polybots only")
    rules_path = os.environ.get(pe.RULES_ENV_VAR) or None
    model = args.model_path.resolve()
    meta = read_checkpoint_metadata(str(model))
    rules, max_turns, max_legal = environment_settings(meta, "polytopia_2_15", 20)
    horizon = max_turns
    if args.max_turns is not None:
        max_turns = int(args.max_turns)
    clear_training_only_environment(os.environ)
    os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
    os.environ.setdefault("POLYVISION_ENGINE", "polybots")
    ef = pe.import_engine()
    if args.ids == "rules":
        pe.use_rule_ids(rules_path)
    encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=horizon, max_legal_actions=max_legal,
                                                          meta=meta))

    from pol_env.Tribes.py.batched import engine_batch as EB
    from pol_env.Tribes.py.batched import slot_machine as SM

    G = int(slots)
    eb = EB.EngineBatch(G, 1, size=args.size, rules=rules_path)
    games = [SM.MachineGame(eb, i) for i in range(G)]
    snaps, learners, champions = [], [], {}
    for _ in range(G):
        snap = pe.load_snapshot(str(model), encoder)
        snap.deterministic = args.policy == "argmax"
        snaps.append(snap)
        learners.append(pe.PolicySeat(encoder.copy(), snap.act, unit_safety=args.unit_safety))
    for spec in {o for o in args.opponents if pe.is_champion_spec(o)}:
        champions[spec] = [pe.make_kevinz_seat(spec, ef, args.size) for _ in range(G)]

    class _EvalMachine(SM.SlotMachine):
        def sync_state(self, which):  # no SlotEnvs here
            return None

    machine = _EvalMachine(eb, [None] * G)
    from pol_env.Tribes.py.batched.wiring import ObservePipeline
    machine.observer = ObservePipeline.from_flag(eb, kernels)
    gen_fn = play_game_gen(wired=machine.observer is not None)
    sched = EP.schedule(args.opponents, EP.seed_range(args), tuple(args.seats), args.map,
                        learner_tribe=EP.LEARNER_TRIBES[args.learner_tribe])
    out_dir = args.output_root / (args.eval_id or f"slots_{model.stem}_{int(time.time())}")
    out_dir.mkdir(parents=True, exist_ok=False)
    rows: Dict[int, dict] = {}
    for start in range(0, len(sched), G):
        wave = sched[start:start + G]
        gens = {}
        for i, g in enumerate(wave):
            opp = champions[g.opponent][i] if g.opponent in champions else EP.make_opponent(g.opponent, encoder, g.seed)
            snaps[i].reseed(args.seed * 1_000_003 + g.index)
            gens[i] = gen_fn(games[i], g, learners[i], opp, max_turns, metrics=args.coach_metrics)
        for i, row in machine.run(gens).items():
            rows[wave[i].index] = row
    with open(out_dir / "episodes.jsonl", "w") as fh:
        for k in sorted(rows):
            fh.write(json.dumps(rows[k], sort_keys=True) + "\n")
    (out_dir / "machine_stats.json").write_text(json.dumps(machine.stats, indent=2, default=str) + "\n")
    return out_dir


def compare(a: Path, b: Path):
    ra = [json.loads(x) for x in open(a / "episodes.jsonl")]
    rb = [json.loads(x) for x in open(b / "episodes.jsonl")]
    if len(ra) != len(rb):
        return len(ra), [f"row count {len(ra)} vs {len(rb)}"]
    diffs = []
    for k, (x, y) in enumerate(zip(ra, rb)):
        x = {f: v for f, v in x.items() if f not in SKIP_FIELDS}
        y = {f: v for f, v in y.items() if f not in SKIP_FIELDS}
        if x != y:
            keys = sorted(f for f in set(x) | set(y) if x.get(f) != y.get(f))
            diffs.append(f"row {k} ({x.get('opponent')}, seed {x.get('seed')}, seat {x.get('seat')}): {keys}")
    return len(ra), diffs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--reference", type=Path, default=None, help="an existing evaluator folder (skip the reference run)")
    ap.add_argument("--kernels", default="all=legacy", help="kernel flag for the slot run (batched/wiring.py); "
                    "all=vec: every available vec kernel")
    ns, rest = ap.parse_known_args(argv)
    if not any(a == "--output-root" or a.startswith("--output-root=") for a in rest):
        rest += ["--output-root", str(REPO_ROOT / "runs" / "batched_eval")]
    tag = f"{int(time.time())}_{os.getpid()}"
    saved = dict(os.environ)
    from tools import evaluate_polybots as EP
    ref = ns.reference
    t0 = time.perf_counter()
    if ref is None:
        EP.main(rest + ["--eval-id", f"ref_{tag}"])
        ref = EP.parse_args(rest).output_root / f"ref_{tag}"
        os.environ.clear()
        os.environ.update(saved)
    t1 = time.perf_counter()
    cand = run_slots(rest + ["--eval-id", f"slots_{tag}"], slots=ns.slots, kernels=ns.kernels)
    try:
        st = json.loads((cand / "machine_stats.json").read_text())
        if "kernels" in st:
            fb = st["kernels"]["fallback"]
            print("[P7] kernels " + ns.kernels + ": " + ", ".join(
                f"{k} {v['fallback']}/{v['slots']}" for k, v in fb.items()), flush=True)
    except Exception:
        pass
    t2 = time.perf_counter()
    n, diffs = compare(ref, cand)
    print(f"[P7] reference {ref} ({t1 - t0:.0f} s); slots {cand} ({t2 - t1:.0f} s)")
    if diffs:
        print(f"[P7] FAIL: {len(diffs)} of {n} rows differ")
        for d in diffs[:20]:
            print("  " + d)
        return 1
    print(f"[P7] PASS: {n} episodes.jsonl rows identical (except {', '.join(SKIP_FIELDS)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
