#!/usr/bin/env python
"""Does part of kevinz917's champion's play transfer to another tribe? A hybrid learner: the ported champion
(tools/kevinz_bot/champion.py, argmax) plays its seat's first --switch-turn turns and a checkpoint plays the rest
(`--order champion-first`), or the other way round (`--order model-first`). Same schedule, games and output format
as tools/evaluate_polybots.py, so the folders pair with its evaluations (--baseline).

    KEVINZ_BOT_SRC=... python tools/champion_hybrid_eval.py --model-path B0.cleanrl_model --learner-tribe oumaji \
        --switch-turn 6 --opponents champion_polybots champion_polybots:sample rush --seeds 50 --eval-id ID

polybots diagnostic (not canonical).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from tools import evaluate_polybots as ev  # noqa: E402


class HybridSeat:
    """The champion for the seat's turns before `switch` and the checkpoint after (or the reverse). The champion's
    memory sees only the turns it plays (rewards and temples chosen by the checkpoint are not in it)."""

    def __init__(self, champion, model_seat, switch: int, champion_first: bool = True):
        self.champion, self.model, self.switch, self.champion_first = champion, model_seat, int(switch), champion_first
        self.counts = {"champion": 0, "model": 0, "unmapped_moves": 0, "fallback": 0}
        self.client = self

    def reset(self, seed: int = 0):
        self.champion.reset(seed)
        self.model.reset()

    def close(self):
        pass

    def move_game(self, game) -> int:
        te = int(game.turns_ended[game.mover()])
        if (te < self.switch) == self.champion_first:
            self.counts["champion"] += 1
            before = dict(self.champion.counts)
            index = self.champion.move_game(game)
            for k in ("unmapped_moves", "fallback"):
                self.counts[k] += self.champion.counts[k] - before[k]
            return index
        self.counts["model"] += 1
        return self.model.move(game.turn(), te)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--switch-turn", type=int, required=True)
    p.add_argument("--order", choices=["champion-first", "model-first"], default="champion-first")
    p.add_argument("--opponents", nargs="+", required=True)
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--seats", type=int, nargs="+", default=[1, 2])
    p.add_argument("--learner-tribe", choices=sorted(ev.LEARNER_TRIBES), default="oumaji")
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-id", required=True)
    p.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/evaluations")
    p.add_argument("--baseline", type=Path, default=None)
    args = p.parse_args(argv)

    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from tools.evaluate_combat import clear_training_only_environment, environment_settings

    model = args.model_path.resolve()
    meta = read_checkpoint_metadata(str(model))
    rules, horizon, max_legal = environment_settings(meta, "polytopia_2_15", 20)
    removed = clear_training_only_environment(os.environ)
    os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
    ef = pe.import_engine()
    rules_path = os.environ.get(pe.RULES_ENV_VAR) or None
    pe.use_rule_ids(rules_path)
    encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=horizon, max_legal_actions=max_legal,
                                                        meta=meta))
    snap = pe.load_snapshot(str(model), encoder)
    snap.deterministic = True
    learner = HybridSeat(pe.make_kevinz_seat("champion_polybots", ef, 11), pe.PolicySeat(encoder.copy(), snap.act),
                         args.switch_turn, args.order == "champion-first")
    game = pe.EngineGame(pe.make_batch(ef, 11, rules=rules_path), ef)
    games = ev.schedule(args.opponents, range(1, args.seeds + 1), tuple(args.seats), 1,
                        learner_tribe=ev.LEARNER_TRIBES[args.learner_tribe])
    out_dir = args.output_root / args.eval_id
    out_dir.mkdir(parents=True, exist_ok=False)
    config = {"schema_version": ev.SCHEMA_VERSION, "label": "polybots diagnostic (not canonical)", "engine": "polybots",
              "learner": f"hybrid:{args.order}:switch={args.switch_turn}", "model_path": str(model),
              "learner_tribe": args.learner_tribe, "opponents": args.opponents, "seeds": [1, args.seeds],
              "seats": args.seats, "map": 1, "policy": "argmax", "max_turns": args.max_turns, "seed": args.seed,
              "removed_training_settings": removed, "started": datetime.now(timezone.utc).isoformat()}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True, default=str) + "\n")
    rows, opponents = [], {}
    with open(out_dir / "episodes.jsonl", "w") as fh:
        for g in games:
            if g.opponent not in opponents:
                if pe.is_champion_spec(g.opponent):
                    opponents[g.opponent] = (None, pe.make_kevinz_seat(g.opponent, ef, 11))
                elif g.opponent.startswith("snapshot:"):
                    s = ev.make_opponent(g.opponent, encoder, g.seed)
                    opponents[g.opponent] = (s, pe.PolicySeat(encoder.copy(), s.act))
            if g.opponent in opponents:
                s, opp = opponents[g.opponent]
                if s is not None:
                    s.reseed(args.seed * 100_003 + g.index)
            else:
                opp = ev.make_opponent(g.opponent, encoder, g.seed)
            snap.reseed(args.seed * 1_000_003 + g.index)
            row = ev.play_game(game, g, learner, opp, args.max_turns)
            rows.append(row)
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
    summary = {"schema_version": ev.SCHEMA_VERSION, "label": config["label"], "by_opponent": ev.summarize(rows),
               "games": len(rows), "finished": datetime.now(timezone.utc).isoformat()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if args.baseline is not None:
        base = [json.loads(line) for line in open(args.baseline / "episodes.jsonl")]
        (out_dir / "paired.json").write_text(json.dumps({"baseline": str(args.baseline),
                                                         "by_opponent": ev.paired(rows, base)}, indent=2) + "\n")
    print(json.dumps({k: round(v["win_rate"], 3) for k, v in summary["by_opponent"].items()}))
    encoder.wrapper.close()


if __name__ == "__main__":
    main()
