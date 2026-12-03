"""tools/evaluate_polybots.py with tools/mission_health_diag.py's read-only health hooks (plain policies; the H0
tool's own `run` mode drives the search). One trace per game in $HEALTH_DIR; summarise with
`python tools/mission_health_diag.py summary DIR --baseline B0_DIR`. Same games as without the hooks.

    HEALTH_DIR=out/health .venv/bin/python tools/mission_rl/health_eval.py <evaluate_polybots.py flags>
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None):
    if not os.environ.get("HEALTH_DIR"):
        sys.exit("set HEALTH_DIR")
    from pol_env.Tribes.py import polybots_env as pe
    from tools import evaluate_polybots as ev
    from tools import mission_health_diag as hd
    from tools import search_polybots as sp

    hd.install_hooks(ev, sp, pe, Path(os.environ["HEALTH_DIR"]))
    return ev.main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
