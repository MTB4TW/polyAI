#!/usr/bin/env python
"""Roads/farms probe: tools/evaluate_polybots.py with four economy fields added to each episodes.jsonl row, then a
summary. Diagnostic only (Kevin's econ runs, docs/kevin-econ-runs.md).

    python tools/econ_probe.py --model-path CKPT --opponents champion_polybots --seeds 20 --seed-start 5001 \
        --seats 1 2 --learner-tribe oumaji --max-turns 20 --policy argmax --eval-id roads_probe_NAME
    python tools/econ_probe.py --summarize outputs/evaluations/roads_probe_NAME

Every argument except --summarize goes to evaluate_polybots.py unchanged, so the games are the same games. The fields
come from the learner's own view at its decisions (pol_env/Tribes/py/econ_rewards.Board, the board the econ rewards
read), last seen at the learner's final decision:
- roads_turn:    the learner's turns_ended when Roads was first seen researched (as organization_turn), else null
- end_roads:     road tiles inside our territory
- end_connected: our cities connected to the capital, the capital not counted
- end_farms:     farms inside our territory
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ECON_FIELDS = ("roads_turn", "end_roads", "end_connected", "end_farms")


def econ_state(turn) -> dict:
    from pol_env.Tribes.py import econ_rewards as er
    from tools import arena_bot as ab

    b = er.Board(turn)
    p = ab.planes(turn)
    farm = next((k for k, v in ab.IMPROVEMENT_TO_BUILDING.items() if v == "FARM"), None)
    farms = int((b.own & (p["improvement"] == farm)).sum()) if farm is not None else 0
    connected = b.connected()
    return {"end_roads": int((b.road & b.own).sum()), "end_farms": farms,
            "end_connected": max(0, len(connected) - (1 if b.capital in connected else 0)),
            "roads": "ROADS" in er.owned_techs(None, turn)}


def install() -> None:
    from tools import coach_metrics

    base = coach_metrics.GameMetrics

    class EconMetrics(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._econ = {"roads_turn": None, "end_roads": 0, "end_connected": 0, "end_farms": 0}

        def observe(self, turn, turns_ended: int) -> None:
            super().observe(turn, turns_ended)
            s = econ_state(turn)
            if s.pop("roads") and self._econ["roads_turn"] is None:
                self._econ["roads_turn"] = int(turns_ended)
            self._econ.update(s)

        def finish(self, outcome: str) -> dict:
            return {**super().finish(outcome), **self._econ}

    coach_metrics.GameMetrics = EconMetrics


def summarize(folder: Path) -> dict:
    rows = [json.loads(line) for line in open(folder / "episodes.jsonl")]
    n = len(rows)
    turns = [r["roads_turn"] for r in rows if r.get("roads_turn") is not None]
    s = {"games": n,
         "roads_researched": len(turns),
         "roads_turn_mean": round(sum(turns) / len(turns), 2) if turns else None,
         "roads_per_game": round(sum(r["end_roads"] for r in rows) / n, 3),
         "games_with_road": sum(r["end_roads"] >= 1 for r in rows),
         "connected_cities": sum(r["end_connected"] for r in rows),
         "games_with_connected": sum(r["end_connected"] >= 1 for r in rows),
         "farms_per_game": round(sum(r["end_farms"] for r in rows) / n, 3),
         "win_rate": round(sum(r["win"] for r in rows) / n, 4)}
    (folder / "econ_probe_summary.json").write_text(json.dumps(s, indent=2) + "\n")
    return s


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--summarize"]:
        print(json.dumps(summarize(Path(argv[1])), indent=2))
        return 0
    install()
    from tools import evaluate_polybots

    rc = evaluate_polybots.main(argv)
    eval_id = argv[argv.index("--eval-id") + 1] if "--eval-id" in argv else None
    if eval_id:
        print(json.dumps(summarize(REPO_ROOT / "outputs" / "evaluations" / eval_id), indent=2))
    return int(rc or 0)


if __name__ == "__main__":
    raise SystemExit(main())
