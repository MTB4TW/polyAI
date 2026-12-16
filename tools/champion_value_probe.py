#!/usr/bin/env python
"""Is kevinz917's champion's value head a better judge of our (Oumaji) positions than our fog critic?

Plays a checkpoint (argmax) as --learner-tribe against the given opponents on data seeds, and at the start of each of
its turns records, from its own view only: the champion's value (tools/kevinz_bot/champion.py, the seat to move =
us) and the fog critic's value (tools/fog_critic.py). Writes one row per position with the game's outcome, and
prints each judge's win AUC (win vs not-win) by turn bucket and its range, so the search can map it onto the critic's
scale. polybots diagnostic (not canonical).

    KEVINZ_BOT_SRC=... python tools/champion_value_probe.py --model-path B0 --fog-critic F.pt \
        --opponents champion_polybots:sample champion_polybots --first-seed 30000 --seeds 100 --out probe.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from tools import arena_bot as ab  # noqa: E402
from tools import evaluate_polybots as ev  # noqa: E402
from tools.kevinz_bot import champion as ch  # noqa: E402


def champion_value(net, game, memory) -> float:
    """The champion's value for the seat to move, from that seat's own view (other_turn only for `detect`)."""
    turn = game.turn()
    v = ch.build_view(turn, game.other_turn(), memory, ch.progression_row(game), ch._output_row(game, "city_work"))
    board, glob = ch.encode(v, int(turn.size))
    with np.errstate(all="ignore"):
        _, _, value = net.encode(board[None], glob[None])
    return float(value[0])


class ProbeSeat:
    def __init__(self, model_seat, net, encoder, fog_critic):
        self.model, self.net, self.encoder, self.fog = model_seat, net, encoder, fog_critic
        self.rows, self.last_turn, self.memory = [], None, ch.Memory()
        self.counts = {}

    def reset(self, seed=0):
        self.rows, self.last_turn, self.memory = [], None, ch.Memory()
        self.model.reset()

    def move_game(self, game) -> int:
        import torch

        me = game.mover()
        te = int(game.turns_ended[me])
        if te != self.last_turn:
            self.last_turn = te
            turn = game.turn()
            cv = champion_value(self.net, game, self.memory)
            vec = self.encoder.array(ab.translate(turn, te, with_moves=False).obs, te)
            with torch.inference_mode():
                fv = float(self.fog(torch.as_tensor(vec, dtype=torch.float32).reshape(1, -1))[0, 0])
            self.rows.append({"turn": te, "champion": cv, "fog": fv})
        return self.model.move(game.turn(), te)


def auc(scores, labels) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    if y.all() or not y.any():
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):  # ties: average rank
        m = s == v
        ranks[m] = ranks[m].mean()
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def report(rows):
    out = {}
    for name, lo, hi in (("all", 0, 99), ("t0-4", 0, 4), ("t5-9", 5, 9), ("t10-14", 10, 14), ("t15+", 15, 99)):
        sub = [r for r in rows if lo <= r["turn"] <= hi]
        if len(sub) < 20:
            continue
        y = [r["outcome"] == "win" for r in sub]
        out[name] = {"n": len(sub), "wins": int(sum(y)), "auc_champion": round(auc([r["champion"] for r in sub], y), 3),
                     "auc_fog": round(auc([r["fog"] for r in sub], y), 3),
                     "auc_mean_rank": round(auc(np.argsort(np.argsort([r["champion"] for r in sub]))
                                                + np.argsort(np.argsort([r["fog"] for r in sub])), y), 3)}
    c = np.array([r["champion"] for r in rows])
    f = np.array([r["fog"] for r in rows])
    out["range"] = {"champion": [round(float(np.percentile(c, q)), 3) for q in (1, 25, 50, 75, 99)],
                    "fog": [round(float(np.percentile(f, q)), 2) for q in (1, 25, 50, 75, 99)],
                    "corr": round(float(np.corrcoef(c, f)[0, 1]), 3)}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--fog-critic", type=Path, required=True)
    p.add_argument("--opponents", nargs="+", required=True)
    p.add_argument("--first-seed", type=int, default=30000)
    p.add_argument("--seeds", type=int, default=100)
    p.add_argument("--learner-tribe", default="oumaji", choices=sorted(ev.LEARNER_TRIBES))
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from tools.evaluate_combat import clear_training_only_environment, environment_settings
    from tools.search_polybots import load_fog_critic

    model = args.model_path.resolve()
    meta = read_checkpoint_metadata(str(model))
    rules, horizon, max_legal = environment_settings(meta, "polytopia_2_15", 20)
    clear_training_only_environment(os.environ)
    os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
    ef = pe.import_engine()
    rules_path = os.environ.get(pe.RULES_ENV_VAR) or None
    pe.use_rule_ids(rules_path)
    encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=horizon, max_legal_actions=max_legal,
                                                        meta=meta))
    snap = pe.load_snapshot(str(model), encoder)
    snap.deterministic = True
    fog = load_fog_critic(args.fog_critic, int(np.prod(encoder.observation_space.shape)))
    net = ch.Network(ch.load_params())
    seat = ProbeSeat(pe.PolicySeat(encoder.copy(), snap.act), net, encoder, fog)
    game = pe.EngineGame(pe.make_batch(ef, 11, rules=rules_path), ef)
    games = ev.schedule(args.opponents, range(args.first_seed, args.first_seed + args.seeds), (1, 2), 1,
                        learner_tribe=ev.LEARNER_TRIBES[args.learner_tribe])
    opponents, rows = {}, []
    with open(args.out, "w") as fh:
        for g in games:
            if pe.is_champion_spec(g.opponent):
                opp = opponents.setdefault(g.opponent, pe.make_kevinz_seat(g.opponent, ef, 11))
            else:
                opp = ev.make_opponent(g.opponent, encoder, g.seed)
            snap.reseed(g.index)
            res = ev.play_game(game, g, seat, opp, args.max_turns)
            for r in seat.rows:
                r.update(opponent=g.opponent, seed=g.seed, seat=g.seat, outcome=res["outcome"])
                fh.write(json.dumps(r) + "\n")
            rows += seat.rows
    summary = {"label": "polybots diagnostic (not canonical)", "games": len(games), "positions": len(rows),
               "by_opponent": {o: report([r for r in rows if r["opponent"] == o]) for o in args.opponents},
               "all": report(rows)}
    print(json.dumps(summary, indent=1))
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    encoder.wrapper.close()


if __name__ == "__main__":
    main()
