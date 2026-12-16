"""How many training steps a cloud budget buys (cluster/cloud/launch.sh, docs/final-runs.md).

  .venv/bin/python tools/budget_plan.py --budget-usd 200 --price-per-hour 1.44 --sps 1800 [--spent-usd 3]

steps = (budget x (1 - reserve) - spent - setup) / price x 3600 x sps, rounded down to whole iterations.
The reserve (default 10%) is left for the evaluation, the upload and slack; `spent` is what the account has
already used (benchmark, bootstrap: read it in the portal); setup is the hours of start-up per Spot restart
you expect (default 0.5 h in all). The SPS must be the benchmark's measurement on the same VM size
(cluster/cloud/benchmark.sh); the price is what you pay per hour (Spot or pay-as-you-go).
Prints the step target; with --shell, `export TOTAL_TIMESTEPS=... STOP_AT_USD=...` for launch.sh.
"""
from __future__ import annotations

import argparse
import sys


def plan(budget_usd, price_per_hour, sps, spent_usd=0.0, reserve=0.10, setup_hours=0.5, batch=1):
    train_usd = budget_usd * (1.0 - reserve) - spent_usd - setup_hours * price_per_hour
    if train_usd <= 0 or price_per_hour <= 0 or sps <= 0:
        return {"steps": 0, "train_usd": max(0.0, train_usd), "hours": 0.0, "stop_at_usd": budget_usd * (1 - reserve)}
    hours = train_usd / price_per_hour
    steps = int(hours * 3600 * sps) // max(1, batch) * max(1, batch)
    return {"steps": steps, "train_usd": train_usd, "hours": hours,
            "stop_at_usd": budget_usd * (1.0 - reserve) - spent_usd}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget-usd", type=float, required=True)
    ap.add_argument("--price-per-hour", type=float, required=True)
    ap.add_argument("--sps", type=float, required=True, help="the benchmark's end-to-end SPS on this VM size")
    ap.add_argument("--spent-usd", type=float, default=0.0)
    ap.add_argument("--reserve", type=float, default=0.10)
    ap.add_argument("--setup-hours", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=1, help="steps per iteration (num_envs x num_steps)")
    ap.add_argument("--shell", action="store_true")
    a = ap.parse_args(argv)
    p = plan(a.budget_usd, a.price_per_hour, a.sps, a.spent_usd, a.reserve, a.setup_hours, a.batch)
    if a.shell:
        print(f"export TOTAL_TIMESTEPS={p['steps']} STOP_AT_USD={p['stop_at_usd']:.2f}")
    else:
        print(f"{p['steps']:,} steps in {p['hours']:.1f} h for ${p['train_usd']:.2f} of training; "
              f"hard stop when this VM has cost ${p['stop_at_usd']:.2f} (reserve {a.reserve:.0%} for evaluation)")
    return 0 if p["steps"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
