"""Golden traces of the polybots-engine training env: proof that a speed-up changes nothing the trainer sees.

Plays fixed-seed games on the real engine (engine_fast 0.2.0, rules 124) with random legal learner actions from a
fixed generator, and digests, at every step, everything the env hands the trainer and everything it builds on the
way: the observation vector, reward, flags, every info entry (legal ids, mask, features, privileged observation,
telemetry), and the translated observation dict, legal actions and combat state (in insertion order). The test
(tools/tests/test_polybots_speed.py) compares a fresh trace with the one committed in tools/tests/data/.

  .venv/bin/python tools/polybots_golden.py --interface default --out trace.json
  .venv/bin/python tools/polybots_golden.py --interface riders --check tools/tests/data/polybots_golden_riders.json

`--interface riders` uses Kevin's riders 8M interface (unit status, attack outcomes, extra actions, rules off).
Each interface needs its own process (the Tribes wrapper is configured once per process).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

INTERFACES = {"default": None, "riders": REPO_ROOT / "tools/tests/data/riders8m_action_interface.json"}
GAME_ENV = {"POLYVISION_ENGINE": "polybots", "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1",
            "POLYVISION_SOLO_NO_OPPONENT_MODE": "0", "POLYVISION_INFO_MODE": "fast", "POLYVISION_MAX_TURNS": "12",
            "POLYVISION_POLYBOTS_OPPONENT": "rush", "POLYVISION_POLYBOTS_SWAP_PROB": "0.5",
            "POLYVISION_RULES": "polytopia_2_15", "POLYVISION_LEVEL_POOL_GLOB": "levels/phase2_pool_1v1/validation/*.csv",
            "POLYVISION_PRIVILEGED_OBS": "1", "POLYVISION_MAX_LEGAL_ACTIONS": "512", "POLYVISION_POLYBOTS_IDS": "adapter",
            "POLYVISION_COMBAT_REWARD_DAMAGE_TRADE": "0.1", "POLYVISION_COMBAT_REWARD_STAR_HOARD": "0.05",
            "POLYVISION_COMBAT_REWARD_CAPITAL_PROXIMITY": "0.1", "POLYVISION_COMBAT_REWARD_ZONE_OF_CONTROL": "0.05",
            "POLYVISION_COMBAT_REWARD_CAPITAL_REGION_KILL": "0.5", "POLYVISION_COMBAT_REWARD_ROLE_POSITIONING": "0.1",
            "POLYVISION_COMBAT_REWARD_RIDER": "0.3", "POLYVISION_COMBAT_REWARD_CAPITAL_HOLD": "0.2",
            "POLYVISION_COMBAT_REWARD_TIMEOUT": "-5"}


def _feed(h, value):
    import numpy as np

    if isinstance(value, np.ndarray):
        h.update(f"nd{value.dtype}{value.shape}".encode())
        h.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value, dict):
        h.update(b"{")
        for k, v in value.items():
            h.update(repr(k).encode())
            _feed(h, v)
        h.update(b"}")
    elif isinstance(value, (list, tuple)):
        h.update(b"[")
        for v in value:
            _feed(h, v)
        h.update(b"]")
    elif isinstance(value, (float, np.floating)):
        h.update(float(value).hex().encode())
    else:
        h.update(repr(value).encode())


def digest(*values) -> str:
    h = hashlib.sha256()
    for v in values:
        _feed(h, v)
    return h.hexdigest()[:20]


def choose(env, info, rng) -> int:
    """A random legal action, ending the turn only one time in ten when anything else is offered (so games get
    to fights, captures and promotions within the turn limit)."""
    ids = info["legal_global_ids_padded"][info["legal_action_valid_mask"]]
    rest = [int(g) for g in ids if env._tr.legal[env._enc.id_to_raw[int(g)]]["type"] != "END_TURN"]
    return int(rng.choice(rest)) if rest and rng.random() < 0.9 else int(rng.choice(ids))


def trace(episodes: int = 6, max_steps: int = 600, seed: int = 7) -> dict:
    import numpy as np

    from pol_env.Tribes.py import polybots_env as pe

    env = pe.PolybotsCombatEnv()
    rng = np.random.default_rng(seed)
    out = {"engine_rules": int(env.ef.RULES), "episodes": []}
    for ep in range(episodes):
        obs, info = env.reset(seed=seed * 1000 + ep)
        steps = [digest(obs, dict(sorted(info.items())), env._tr.obs, env._tr.legal, env._state)]
        for _ in range(max_steps):
            obs, r, term, trunc, info = env.step(choose(env, info, rng))
            steps.append(digest(obs, r, term, trunc, dict(sorted(info.items())), env._tr.obs, env._tr.legal,
                                env._state))
            if term or trunc:
                break
        out["episodes"].append({"seed": seed * 1000 + ep, "outcome": info.get("combat_outcome"), "steps": steps})
    env.close()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interface", choices=sorted(INTERFACES), default="default")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--out")
    ap.add_argument("--check")
    args = ap.parse_args(argv)
    for k, v in GAME_ENV.items():
        os.environ[k] = v
    os.chdir(REPO_ROOT)
    from pol_env.Tribes.py import polybots_env as pe

    path = INTERFACES[args.interface]
    pe.use_checkpoint_interface(json.loads(Path(path).read_text()) if path else None)
    got = trace(args.episodes)
    got["interface"] = args.interface
    if args.out:
        Path(args.out).write_text(json.dumps(got, indent=1) + "\n")
    n = sum(len(e["steps"]) for e in got["episodes"])
    if args.check:
        want = json.loads(Path(args.check).read_text())
        for i, (a, b) in enumerate(zip(want["episodes"], got["episodes"])):
            for j, (x, y) in enumerate(zip(a["steps"], b["steps"])):
                if x != y:
                    print(f"MISMATCH episode {i} step {j}: want {x}, got {y}")
                    return 1
            if len(a["steps"]) != len(b["steps"]):
                print(f"MISMATCH episode {i}: {len(a['steps'])} steps wanted, {len(b['steps'])} played")
                return 1
        print(f"OK: {n} steps identical to {args.check}")
        return 0
    print(f"{n} steps traced: " + ", ".join(f"{e['outcome']} in {len(e['steps'])}" for e in got["episodes"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
