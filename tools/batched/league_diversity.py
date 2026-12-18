#!/usr/bin/env python
"""Population diversity of a league from its behaviour fingerprints (CHANGELOG 200-204; diagnostic).

    .venv/bin/python tools/batched/league_diversity.py runs/league/NAME [--bandwidth 1.0] [--per-member 500]

Reads <root>/fingerprints/*.jsonl (one member per file: main, mexp_c0, lexp_c1, ...) and prints, as JSON, the
league/diversity/* values the trainer logs with POLYVISION_LEAGUE_DIVERSITY_EVERY (league_roles.diversity_metrics):
the DvD log-determinant of an RBF kernel over member embeddings, the mean pairwise distance, and the same over games.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("root", help="the league folder (runs/league/NAME)")
    p.add_argument("--bandwidth", type=float, default=1.0, help="RBF length scale (standardised RMS units)")
    p.add_argument("--per-member", type=int, default=500, help="newest games per fingerprint file")
    p.add_argument("--max-games", type=int, default=256, help="games in the game-level kernel")
    a = p.parse_args(argv)
    from py_rl.cleanrl.cleanrl import league_roles as LR

    cfg = LR.RoleConfig(role="main", root=a.root, diversity_bandwidth=a.bandwidth)
    out = LR.league_diversity(cfg, per_member=a.per_member, max_games=a.max_games)
    print(json.dumps({"root": cfg.root, "label": "diagnostic", **out}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
