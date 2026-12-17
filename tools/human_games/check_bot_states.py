"""Local-only check: how many of the live bot's saved states ``binfmt.read_blob`` now reads exactly.

Reads ``~/.local/state/polyai-bot/states`` and ``.../unreadable`` read-only and prints counts only: no bytes,
usernames or account ids. The states themselves never go into the repository.

    PYTHONPATH=. python tools/human_games/check_bot_states.py [STATE_ROOT]
"""

from __future__ import annotations

import collections
import os
import sys
from pathlib import Path

from tools.human_games import binfmt


def _files(root: Path):
    return sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else []


def check(root: Path) -> dict:
    out = {}
    for sub in ("states", "unreadable"):
        files = _files(root / sub)
        if sub == "states":
            files = [f for f in files if f.suffix == ".bin"]
        c = collections.Counter()
        errors = collections.Counter()
        kinds = collections.Counter()
        for f in files:
            try:
                blob = binfmt.read_blob(f.read_bytes(), True)
            except binfmt.FormatError as e:
                c["error"] += 1
                errors[str(e).split(" at ")[0]] += 1
                continue
            c["exact" if blob.exact else "inexact"] += 1
            if blob.pending:
                c["with_pending"] += 1
                c["with_pending_exact" if blob.exact else "with_pending_inexact"] += 1
                kinds.update(a.kind for a in blob.pending)
        out[sub] = {"files": len(files), **c, "errors": dict(errors.most_common(10)),
                    "pending_action_ids": dict(sorted(kinds.items()))}
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = Path(argv[0]) if argv else Path(os.path.expanduser("~/.local/state/polyai-bot"))
    for sub, r in check(root).items():
        print(sub, r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
