#!/usr/bin/env python
"""Check the arena adapter's game ids against the game's rule data (polybots-engine's rules.json).

    python tools/check_polybots_ids.py --rules ~/repos/polybots-engine-src/rules/rules-124.json
    python tools/check_polybots_ids.py --json        # ENGINE_FAST_RULES or POLYVISION_POLYBOTS_RULES_JSON

tools/arena_bot.py maps the real game's numeric ids (units, techs, resources, tribes) to our Tribes names. Most of
those ids were assumed from the game's enum order (docs/arena.md, "Ids: confirmed and assumed"). The rule data
names every id, so this prints, table by table, where the adapter and the rule data disagree, and checks the
starting unit and tech of the four tribes we train with. Exit status 1 if anything disagrees.

The polybots training env and evaluator already use the ids derived from the rule data by default
(POLYVISION_POLYBOTS_IDS=rules); the arena bot, which has no rule data, still uses the adapter's tables, so fix those
tables from this output. Nothing from the rule data is written to a file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402

# Game tribe id -> (rule data name, expected starting unit, expected starting tech): our four training tribes.
EXPECTED_TRIBES = {pe.TRIBE_BARDUR: ("bardur", "warrior", "hunting"),
                   pe.TRIBE_IMPERIUS: ("imperius", "warrior", "organization"),
                   pe.TRIBE_XIN_XI: ("xinxi", "warrior", "climbing"),
                   pe.TRIBE_OUMAJI: ("oumaji", "rider", "riding")}


def tribe_checks(rules: dict) -> list:
    out = []
    by_name = {pe._norm(k): v for k, v in pe.rule_section(rules, "tribes").items()}
    for gid, (name, unit, tech) in EXPECTED_TRIBES.items():
        t = by_name.get(name)
        if t is None:
            out.append(f"tribe {name}: not in the rule data")
            continue
        if int(t.get("idx", -1)) != gid:
            out.append(f"tribe {name}: id {t.get('idx')}, the env uses {gid}")
        if pe._norm(t.get("startingUnit", "")) != unit:
            out.append(f"tribe {name}: starting unit {t.get('startingUnit')!r}, expected {unit!r}")
        techs = [pe._norm(x) for x in (t.get("startingTech") or [])]
        if tech not in techs:
            out.append(f"tribe {name}: starting tech {t.get('startingTech')!r}, expected {tech!r}")
    return out


def main(argv=None) -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--rules", default=pe.rules_json_path(),
                   help=f"rule file, the game's asset or the engine's rules/rules-124.json "
                        f"(default ${pe.RULES_ENV_VAR}, else ${pe.RULES_JSON_ENV_VAR})")
    a.add_argument("--json", action="store_true", help="print the derived tables as JSON (ids and our names only)")
    args = a.parse_args(argv)
    if not args.rules:
        raise SystemExit(f"pass --rules or set {pe.RULES_ENV_VAR} / {pe.RULES_JSON_ENV_VAR}")
    rules = pe.load_rules(args.rules)
    derived = pe.ids_from_rules(rules)
    diff = pe.compare_ids(derived)
    tribes = tribe_checks(rules)
    if args.json:
        print(json.dumps({k: {str(i): v for i, v in t.items()} for k, t in derived.items()}, indent=2, sort_keys=True))
    for table, rows in diff.items():
        print(f"{table}: {len(rows)} difference(s) between the adapter and the rule data")
        for r in rows:
            print(f"  {r}")
    missing_units = sorted(set(pe.ab.OUR_UNIT_KEYS) - set(derived["units"].values()) - {"BOAT", "SHIP", "BATTLESHIP"})
    missing_techs = sorted(set(pe.ab.OUR_TECH_ORDER) - set(derived["techs"].values()))
    if missing_units or missing_techs:
        print(f"our names with no rule-data entry: units {missing_units}, techs {missing_techs}")
    for line in tribes:
        print(line)
    print(f"unit stats from the rule data (cost, health, movement, range): {derived['unit_stats']}")
    ok = not diff and not tribes
    print("ids agree" if ok else "ids differ: see above")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
