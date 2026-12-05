#!/usr/bin/env python
"""Check that a widened checkpoint (tools/widen_checkpoint.py) plays exactly like its source on real games.

    python tools/check_widened_logits.py --model-path runs/init/b0/model_checkpoint_6832896.cleanrl_model \\
        [--widened runs/init/b0_unit_status/b0_unit_status.cleanrl_model] --decisions 200

Two polybots-engine envs (PolybotsCombatEnv, the training env) run in lockstep from the same seed: one with unit
status off, read by the source checkpoint, one with POLYVISION_UNIT_STATUS=1, read by the widened checkpoint (or,
without --widened, by the network ppo.py --init-from would build in this process). At every learner decision it
- asserts the two envs offer the same legal actions, the same observation outside the unit-status planes and the
  same first legal-action features;
- compares the logits over the legal actions (max |delta|), the argmax, the policy's own value and, when both
  checkpoints have one, the privileged critic's value on the privileged observation;
- steps both envs with the same action (the source's argmax, or a seeded sample with --policy sampled).

Exits 1 if max |delta logit| > --tol (1e-4) or any argmax differs. A polybots diagnostic (development seeds), not
an evaluation. The learner is Oumaji; the opponent is kevinz917's ported champion when its weights are present,
otherwise the rush bot.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from tools import widen_checkpoint as wc  # noqa: E402

HELD_OUT_SEEDS = range(20000, 30000)  # never played by development tools (tools/evaluate_polybots.py)


def champion_available() -> bool:
    try:
        from tools.kevinz_bot.champion import weights_path
        return weights_path().is_file()
    except Exception:
        return False


def make_env(meta: dict, unit_status: bool, max_turns: int, privileged: bool):
    """A PolybotsCombatEnv whose encoder has `meta`'s interface (`unit_status` on or off)."""
    from tools.evaluate_combat import environment_settings

    rules, horizon, max_legal = environment_settings(meta, "polytopia_2_15", 20)
    os.environ.pop("POLYVISION_UNIT_STATUS", None)  # start_tribes_wrapper sets it from the checkpoint
    os.environ.pop("POLYVISION_POLYBOTS_EXTRA", None)
    encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=horizon, max_legal_actions=max_legal,
                                                        meta=meta))
    if bool(getattr(encoder.wrapper, "UNIT_STATUS", False)) != bool(unit_status):
        raise SystemExit(f"the encoder's unit status is not {unit_status}")
    pe.checkpoint_origin(meta, encoder.metadata(actor_mode=meta["actor_mode"], max_legal_actions=max_legal))
    os.environ["POLYVISION_MAX_TURNS"] = str(int(max_turns))
    return pe.PolybotsCombatEnv(encoder=encoder, privileged_obs=privileged)


def unit_status_slice(meta_on: dict):
    from py_rl.cleanrl.cleanrl.init_from import observation_layout_for

    layout = observation_layout_for(meta_on)
    return layout.unit_status_start, layout.unit_status_end


def new_ranges(meta_on: dict):
    """The (start, end) ranges of the widened observation the source does not read (unit status, polybots extra)."""
    from py_rl.cleanrl.cleanrl.init_from import observation_layout_for

    lay = observation_layout_for(meta_on)
    return [r for r in ((lay.unit_status_start, lay.unit_status_end), (lay.polybots_extra_start, lay.polybots_extra_end),
                        (lay.polybots_extra_scalar_start, lay.polybots_extra_scalar_end)) if r[1] > r[0]]


def drop_ranges(vec, ranges):
    keep, at = [], 0
    for a, b in ranges:
        keep.append(vec[at:a])
        at = b
    keep.append(vec[at:])
    return np.concatenate(keep)


def decide(agent, obs, info, torch):
    ids = torch.as_tensor(np.asarray(info["legal_global_ids_padded"], dtype=np.int64)).reshape(1, -1)
    valid = torch.as_tensor(np.asarray(info["legal_action_valid_mask"], dtype=bool)).reshape(1, -1)
    feats = np.asarray(info["legal_action_features_padded"], dtype=np.float32)
    feats = torch.as_tensor(feats).reshape(1, ids.shape[1], -1)
    x = torch.as_tensor(np.asarray(obs, dtype=np.float32)).reshape(1, -1)
    with torch.no_grad():
        logits = agent.get_action_distribution(x, legal_global_ids=ids, legal_action_valid_mask=valid,
                                               legal_action_features=feats).logits[0]
        value = float(agent.get_value(x).reshape(-1)[0])
    v = valid[0]
    return logits[v].double().numpy(), ids[0][v].numpy(), value


def critic_value(critic, info, torch):
    from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_INFO_KEY

    x = torch.as_tensor(np.asarray(info[PRIVILEGED_OBS_INFO_KEY], dtype=np.float32)).reshape(1, -1)
    with torch.no_grad():
        return float(critic(x).reshape(-1)[0])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model-path", type=Path, required=True, help="the source X.cleanrl_model")
    p.add_argument("--widened", type=Path, default=None,
                   help="its widened copy; default: grow the source in this process (ppo.py --init-from's code)")
    p.add_argument("--decisions", type=int, default=200, help="learner decisions to compare")
    p.add_argument("--seed-start", type=int, default=5001, help="first map seed (development range 5001-5200)")
    p.add_argument("--seed-end", type=int, default=5200, help="last map seed")
    p.add_argument("--seats", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    p.add_argument("--learner-tribe", type=int, default=pe.TRIBE_OUMAJI, help="game tribe id (10 Oumaji)")
    p.add_argument("--opponent", default=None, help="champion_polybots (default when its weights exist) or rush")
    p.add_argument("--map", type=int, default=1, choices=sorted(pe.MAP_PRESETS))
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--policy", choices=["argmax", "sampled"], default="argmax", help="how the shared action is chosen")
    p.add_argument("--seed", type=int, default=0, help="--policy sampled: the sampling seed")
    p.add_argument("--tol", type=float, default=1e-4, help="largest allowed |delta logit|")
    p.add_argument("--json-out", type=Path, default=None, help="also write the report here")
    p.add_argument("--extra", action="store_true", help="also the extra polybots inputs (POLYVISION_POLYBOTS_EXTRA=1)")
    args = p.parse_args(argv)
    if args.seed_end < args.seed_start:
        p.error("--seed-end must be >= --seed-start")
    bad = [s for s in range(args.seed_start, args.seed_end + 1) if s in HELD_OUT_SEEDS or s >= pe.TRAINING_SEED_BASE]
    if bad:
        p.error(f"seeds {bad[0]}..{bad[-1]} are held out (20000-29999) or training seeds; use the development seeds")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    import torch

    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from tools.evaluate_combat import clear_training_only_environment

    clear_training_only_environment(os.environ)
    opponent = args.opponent or ("champion_polybots" if champion_available() else "rush")
    os.environ.update({"POLYVISION_ENGINE": "polybots", "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1",
                       "POLYVISION_FOG_MEMORY": "0", "POLYVISION_POLYBOTS_OPPONENT": opponent,
                       "POLYVISION_POLYBOTS_LEARNER_TRIBES": str(args.learner_tribe),
                       "POLYVISION_POLYBOTS_MAP": str(args.map), "POLYVISION_POLYBOTS_SWAP_PROB": "0"})
    source = str(args.model_path.resolve())
    meta_off = read_checkpoint_metadata(source)
    state_off = torch.load(source, map_location="cpu", weights_only=True)
    agent_off = wc.make_policy(meta_off, state_off)
    critic_path = source + ".privileged_critic.pt"
    critic_off = None
    if os.path.isfile(critic_path):
        saved = torch.load(critic_path, map_location="cpu")
        critic_off = wc.make_privileged_critic(meta_off, saved)
        critic_off.load_state_dict(saved)
    if args.widened is not None:
        widened = str(args.widened.resolve())
        meta_on = read_checkpoint_metadata(widened)
        expected = wc.widened_meta(meta_off, extra=args.extra)
        for k in ("phase1_environment_version", "observation_dim", "legal_action_feature_dim",
                  "legal_action_feature_version", "action_catalog_fingerprint", "action_space_n"):
            if str(meta_on.get(k)) != str(expected.get(k)):
                raise SystemExit(f"{widened}: {k}={meta_on.get(k)!r}, expected {expected.get(k)!r}")
        agent_on = wc.make_policy(meta_on, torch.load(widened, map_location="cpu", weights_only=True))
        critic_on = None
        if os.path.isfile(widened + ".privileged_critic.pt"):
            saved = torch.load(widened + ".privileged_critic.pt", map_location="cpu")
            critic_on = wc.make_privileged_critic(meta_on, saved)
            critic_on.load_state_dict(saved)
        grown_by = widened
    else:
        meta_on = wc.widened_meta(meta_off, extra=args.extra)
        agent_on, _ = wc.grow_policy(source, meta_on)
        critic_on = wc.grow_privileged_critic(source, meta_on)
        grown_by = "init_from in process"
    privileged = critic_off is not None and critic_on is not None

    env_off = make_env(meta_off, False, args.max_turns, privileged)
    env_on = make_env(meta_on, True, args.max_turns, privileged)
    # The widened checkpoint's interface is the one a fresh unit-status env reports (validate_checkpoint_compatibility).
    pe.checkpoint_origin(meta_on, env_on.encoder.metadata(actor_mode=meta_on["actor_mode"],
                                                          max_legal_actions=int(meta_on["max_legal_actions"])))
    us0, us1 = unit_status_slice(meta_on)
    ranges = new_ranges(meta_on)
    base_features = int(meta_off["legal_action_feature_dim"])
    rng = np.random.default_rng(args.seed)
    seeds = list(range(args.seed_start, args.seed_end + 1))
    # As tools/evaluate_polybots.py: the champion plays Bardur, the scripted bots cycle with the seed.
    opponent_tribes = ((pe.TRIBE_BARDUR,) if pe.is_champion_spec(opponent)
                       else (pe.TRIBE_IMPERIUS, pe.TRIBE_XIN_XI, pe.TRIBE_OUMAJI))

    started = time.perf_counter()
    n = games = argmax_diff = 0
    max_logit = max_value = max_critic = 0.0
    max_status_feature = 0.0  # largest |attack-outcome feature| seen: the new inputs were exercised
    status_plane_nonzero = 0
    attack_decisions = 0
    outcomes = []
    game_i = 0
    while n < args.decisions:
        if game_i >= len(seeds) * len(args.seats):
            break
        seed, seat = seeds[game_i // len(args.seats)], args.seats[game_i % len(args.seats)]
        game_i += 1
        options = {"map_seed": seed, "learner_seat": seat, "learner_tribe": args.learner_tribe, "map": args.map,
                   "opponent_tribe": opponent_tribes[(seed - 1) % len(opponent_tribes)]}
        obs_off, info_off = env_off.reset(seed=seed, options=options)
        obs_on, info_on = env_on.reset(seed=seed, options=options)
        games += 1
        done = False
        while not done and n < args.decisions:
            ids_off, valid_off = (np.asarray(info_off["legal_global_ids_padded"]),
                                  np.asarray(info_off["legal_action_valid_mask"], bool))
            ids_on, valid_on = (np.asarray(info_on["legal_global_ids_padded"]),
                                np.asarray(info_on["legal_action_valid_mask"], bool))
            if not (np.array_equal(valid_off, valid_on) and np.array_equal(ids_off[valid_off], ids_on[valid_on])):
                raise SystemExit(f"seed {seed} seat {seat} decision {n}: the legal actions differ")
            o_on = np.asarray(obs_on, dtype=np.float32)
            if not np.array_equal(drop_ranges(o_on, ranges), np.asarray(obs_off, dtype=np.float32)):
                raise SystemExit(f"seed {seed} seat {seat} decision {n}: the observations differ outside unit status")
            f_off = np.asarray(info_off["legal_action_features_padded"], np.float32)
            f_on = np.asarray(info_on["legal_action_features_padded"], np.float32).reshape(f_off.shape[0], -1)
            if not np.array_equal(f_on[:, :base_features], f_off.reshape(f_off.shape[0], -1)):
                raise SystemExit(f"seed {seed} seat {seat} decision {n}: the base legal-action features differ")
            extra = np.abs(f_on[valid_on, base_features:])
            max_status_feature = max(max_status_feature, float(extra.max()) if extra.size else 0.0)
            attack_decisions += int(extra.size > 0 and extra.max() > 0)
            status_plane_nonzero += int(max(np.abs(o_on[a:b]).max() for a, b in ranges) > 0)
            l_off, slot_ids, v_off = decide(agent_off, obs_off, info_off, torch)
            l_on, _, v_on = decide(agent_on, obs_on, info_on, torch)
            max_logit = max(max_logit, float(np.abs(l_off - l_on).max()))
            argmax_diff += int(int(np.argmax(l_off)) != int(np.argmax(l_on)))
            max_value = max(max_value, abs(v_off - v_on))
            if privileged:
                c_off, c_on = critic_value(critic_off, info_off, torch), critic_value(critic_on, info_on, torch)
                max_critic = max(max_critic, abs(c_off - c_on))
            if args.policy == "argmax":
                k = int(np.argmax(l_off))
            else:
                p = np.exp(l_off - l_off.max())
                k = int(rng.choice(len(p), p=p / p.sum()))
            action = int(slot_ids[k])
            obs_off, r_off, term_off, trunc_off, info_off = env_off.step(action)
            obs_on, r_on, term_on, trunc_on, info_on = env_on.step(action)
            n += 1
            if (term_off, trunc_off) != (term_on, trunc_on) or abs(float(r_off) - float(r_on)) > 1e-6:
                raise SystemExit(f"seed {seed} seat {seat} decision {n}: the two envs diverged "
                                 f"(reward {r_off} vs {r_on}, done {(term_off, trunc_off)} vs {(term_on, trunc_on)})")
            done = term_off or trunc_off
        if done:
            outcomes.append(info_off.get("combat_outcome") or info_off.get("polybots_stop_reason") or
                            ("terminated" if term_off else "truncated"))
    ok = n >= args.decisions and max_logit <= args.tol and argmax_diff == 0
    report = {"label": "polybots diagnostic (development seeds; not an evaluation)", "ok": bool(ok),
              "source": source, "source_sha256": wc.sha256_of(source), "widened": grown_by,
              "source_environment_version": meta_off["phase1_environment_version"],
              "widened_environment_version": meta_on["phase1_environment_version"],
              "opponent": opponent, "learner_tribe": args.learner_tribe, "map": args.map, "max_turns": args.max_turns,
              "policy": args.policy, "seeds": [seeds[0], seeds[(game_i - 1) // len(args.seats)]], "seats": args.seats,
              "games": games, "decisions": n, "max_abs_delta_logit": max_logit, "argmax_disagreements": argmax_diff,
              "max_abs_delta_value": max_value,
              "max_abs_delta_privileged_critic": max_critic if privileged else None,
              "decisions_with_attack_outcome_features": attack_decisions,
              "decisions_with_nonzero_unit_status_planes": status_plane_nonzero,
              "max_abs_attack_outcome_feature": max_status_feature, "tol": args.tol,
              "seconds": round(time.perf_counter() - started, 1)}
    print(json.dumps(report, indent=2))
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    for env in (env_off, env_on):
        env.encoder.wrapper.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
