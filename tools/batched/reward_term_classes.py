"""Generate the act-time / close-time classification of the combat reward terms (batched-pipeline plan M3, E3).

Plays live slot games (the coach reward with every opt-in term switched on in a shadow CombatReward, so every
event can fire), records every learner reward call (the reward object before the call plus the step's arguments),
and recomputes each call with `post` / `next_pre` swapped for those of other calls of the same slot and with the
outcome flipped. A component that ever changes is close-time; one that was nonzero but never changed is act-time.
Prints the classes and whether they agree with kernels/reward_split.py's ACT_TERMS / CLOSE_TERMS. Also checks that
act + close equals the legacy reward per call (float32 cast) and that every component is classified.

    python tools/batched/reward_term_classes.py --slots 6 --steps 300
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# reward weights that are parameters, not terms (never switched on)
PARAMETERS = ("star_hoard_threshold", "train_rider_turns", "terminal_potential", "win", "loss", "timeout")


class RecordingReward:
    """Forwards to the slot's own CombatReward (whose numbers the env uses) and mirrors every call into a shadow
    CombatReward with all terms on, recording (shadow copy before the call, arguments)."""

    def __init__(self, inner, shadow, slot: int, sink: list):
        self.inner, self.shadow, self.slot, self.sink = inner, shadow, slot, sink

    def reset(self, state):
        self.shadow.reset(state)
        return self.inner.reset(state)

    def step(self, post, action, legal, start_obs, outcome, terminated, truncated, turns_ended, next_pre=None,
             view=None):
        from pol_env.Tribes.py.batched.kernels.reward_split import copy_reward
        kw = dict(post=post, action=action, legal=legal, start_obs=start_obs, outcome=outcome, terminated=terminated,
                  truncated=truncated, turns_ended=turns_ended, next_pre=next_pre, view=view)
        self.sink.append({"reward": copy_reward(self.shadow), "slot": self.slot, **kw})
        self.shadow.step(**kw)
        return self.inner.step(**kw)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def all_on_weights(weights: dict) -> dict:
    w = dict(weights)
    for k in w:
        if k not in PARAMETERS:
            w[k] = 1.0 if not w[k] else float(w[k])
    return w


def record(n: int, steps: int, seed: int, opponent: str = "rush", max_turns: str = "6"):
    from tools.batched import slot_replay as S

    S.setup_coach_process()
    os.environ.update({"POLYVISION_COMBAT_LEAGUE": "0", "POLYVISION_POLYBOTS_OPPONENT": opponent,
                       "POLYVISION_MAX_TURNS": max_turns})
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.batched import slot_machine as SM
    from pol_env.Tribes.py.batched.scheduler import LockstepScheduler

    machine, _ = SM.build_shard(n, privileged_obs=False)
    sink: list = []
    for i, env in enumerate(machine.slots):
        shadow = pe.CombatReward(all_on_weights(env.reward.weights), env.reward.host.MAX_TURNS)
        env.reward = RecordingReward(env.reward, shadow, i, sink)
    sched = LockstepScheduler(machine)
    rng = np.random.default_rng(seed)
    obs, infos = sched.reset(seed=seed)
    for _ in range(int(steps)):
        acts = []
        for inf in infos:
            ids = np.asarray(inf["legal_global_ids_padded"])[np.asarray(inf["legal_action_valid_mask"], bool)]
            # favour non-END_TURN actions so turns are busy (more events), but end turns regularly
            nz = ids[ids != 0]
            acts.append(int(rng.choice(nz)) if len(nz) and rng.random() < 0.85 else int(ids[0] if 0 in ids else rng.choice(ids)))
        obs, rew, te, tr, infos = sched.step(np.array(acts))
    return sink


def run(n: int = 6, steps: int = 300, seed: int = 30700, opponent: str = "rush", verbose: bool = True) -> dict:
    sink = record(n, steps, seed, opponent)
    from pol_env.Tribes.py.batched.kernels import reward_split as RS

    ev = RS.evidence(sink, np.random.default_rng(seed))
    classes = ev.classes()
    disagree = {k: c for k, c in classes.items()
                if (c == "close" and k not in RS.CLOSE_TERMS) or (c == "act" and k not in RS.ACT_TERMS)}
    unclassified = sorted(set(classes) - set(RS.ACT_TERMS) - set(RS.CLOSE_TERMS))
    sum_bad = 0
    for c in sink:
        a, cl, legacy = RS.split_reward(c)
        if np.float32(a + cl) != np.float32(legacy):
            sum_bad += 1
    out = {"calls": ev.calls, "perturbations": ev.perturbations, "classes": classes, "nonzero": ev.nonzero,
           "changed": ev.changed, "disagree": disagree, "unclassified": unclassified, "sum_mismatch": sum_bad,
           "unobserved": sorted((set(RS.ACT_TERMS) | set(RS.CLOSE_TERMS)) - set(classes))}
    if verbose:
        print(json.dumps(out, indent=1, sort_keys=True))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--slots", type=int, default=6)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=30700)
    p.add_argument("--opponent", default="rush")
    a = p.parse_args(argv)
    r = run(a.slots, a.steps, a.seed, a.opponent)
    ok = not r["disagree"] and not r["unclassified"] and r["sum_mismatch"] == 0
    print("[REWARD_CLASSES]", "PASS" if ok else "FAIL", f"calls={r['calls']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
