#!/usr/bin/env python
"""Canonical PolyVision combat (Phase 2) evaluator: win/loss/timeout against the scripted opponent.

    python tools/evaluate_combat.py --model-path runs/.../NAME.cleanrl_model

plays every map of the `eval_validation` pool (120 maps never used for training) 5 times per policy
(`ppo_argmax`, `ppo_sampled`, `random_legal`) with seed 42, against SimpleAgent in CAPITALS mode, and writes
`outputs/evaluations/<id>/` (config, episodes, per-map rates, summary). The rules and the turn limit are read
from the checkpoint's environment version, and the checkpoint is checked against the environment before any
game is played. Compare two evaluations map by map with `tools/compare_combat_evals.py`.

`--opponent mcts|rhea` replaces SimpleAgent with the engine's MCTS or RHEA (2000 forward-model calls per move,
planning on their own fogged view; `--opponent-budget`, `--opponent-full-information`). The opponent is part of the
evaluation id and config, and `tools/compare_combat_evals.py` only pairs evaluations against the same opponent.
Canonical against MCTS/RHEA means the usual settings plus the default budget and the fogged view.

`--opponent polyfish` plays a greedy port of the polyfish move scorer (players.PolyfishAgent; HenBOMB/polyfish,
Apache-2.0) on its own fogged view, like MCTS/RHEA but with no search budget. Canonical means the usual settings and
the fogged view.

`eval_test` is held out: it needs `--pool eval_test --confirm-test` and must only be used when a person asks.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.combat_eval_core import (  # noqa: E402
    ALL_POLICIES, MANIFEST_REL, OPTIONAL_POLICIES, OUTCOMES, POOL_VERSION, SCHEMA_VERSION, TEST_POOLS, aggregate, build_schedule, is_canonical,
    load_verified_pool, paired_difference, per_map_rates,
)
from tools.phase1_eval_core import PPOPolicy, RandomLegalPolicy, json_safe, sha256_file, write_csv  # noqa: E402

HORIZON_RE = re.compile(r"horizon_(\d+)")
DIAGNOSTICS = {  # episode field <- end-of-game info key (engine-side facts, not used by the policy)
    "enemy_capitals_held": "combat_end_enemy_capitals_held",
    "min_unit_dist_to_enemy_capital": "combat_end_min_unit_dist_to_enemy_capital",
    "own_cities": "combat_end_own_cities",
    "enemy_cities": "combat_end_enemy_cities",
    "first_contact_tick": "combat_first_contact_tick",
    "units_ours": "combat_end_raw_units_ours",
    "units_theirs": "combat_end_raw_units_theirs",
    "kills_ours": "combat_end_raw_nKills_ours",
    "kills_theirs": "combat_end_raw_nKills_theirs",
    "riders_ours": "combat_end_raw_units_RIDER_ours",
    "warriors_ours": "combat_end_raw_units_WARRIOR_ours",
    "swordsmen_ours": "combat_end_raw_units_SWORDMAN_ours",
}


# Training-only settings that must never reach an evaluation: reward weights (outcomes do not depend on them),
# the self-play league (it would replace SimpleAgent with snapshots in some games), the search teacher, the
# full-information critic input, and the fog-memory see-moves switch (evaluation uses its default, on).
TRAINING_ONLY_ENV_PREFIXES = ("POLYVISION_COMBAT_REWARD_", "POLYVISION_COMBAT_LEAGUE")
TRAINING_ONLY_ENV_KEYS = ("POLYVISION_TEACHER", "POLYVISION_PRIVILEGED_OBS", "POLYVISION_FOG_MEMORY_SEE_MOVES")


def clear_training_only_environment(environ) -> list:
    """Drop training-only POLYVISION_* settings from `environ` and force the league off; returns what was removed."""
    removed = sorted(k for k in environ
                     if k.startswith(TRAINING_ONLY_ENV_PREFIXES) or k in TRAINING_ONLY_ENV_KEYS)
    for key in removed:
        del environ[key]
    environ["POLYVISION_COMBAT_LEAGUE"] = "0"
    return removed


def assert_evaluation_environment(env) -> None:
    """Fail before any game if the wrapper would play a league opponent or run a teacher."""
    if getattr(env, "_combat_league", None) is not None:
        raise SystemExit("Combat evaluation must play SimpleAgent: the self-play league is active")
    if getattr(env, "_teacher_enabled", False) or getattr(env, "_teacher_mode", None) is not None:
        raise SystemExit("Combat evaluation must not run a search teacher (POLYVISION_TEACHER)")
    if getattr(env, "_privileged_obs", False):
        raise SystemExit("Combat evaluation must not export privileged observations (POLYVISION_PRIVILEGED_OBS)")


OPPONENTS = ("simple", "mcts", "rhea", "polyfish")
SEARCH_OPPONENTS = ("mcts", "rhea")
# Opponents that act on their own (fogged unless full information) copy of the state: PythonEnv.playsOwnView().
VIEW_OPPONENTS = SEARCH_OPPONENTS + ("polyfish",)
DEFAULT_SEARCH_BUDGET = 2000  # forward-model calls per move: the engine's AlgParams.num_fmcalls default
OPPONENT_NAMES = {"simple": "SimpleAgent", "mcts": "MCTS", "rhea": "RHEA", "polyfish": "Polyfish"}


def opponent_label(opponent: str, budget: int, full_information: bool) -> str:
    """Evaluation-id tag for the opponent: '' for SimpleAgent (ids unchanged), else e.g. 'mcts' or 'rhea_b500_full'."""
    if opponent == "simple":
        return ""
    tag = opponent
    if budget != DEFAULT_SEARCH_BUDGET:
        tag += f"_b{budget}"
    if full_information:
        tag += "_full"
    return tag


def canonical_for_opponent(opponent: str, budget: int, full_information: bool, pool: str, n_maps: int, repeats: int,
                           seed: int, policies, max_maps) -> bool:
    """The usual rule (pool, maps, repeats, seed, three policies) for every opponent; for MCTS/RHEA also the default
    budget and the fogged view, for polyfish the fogged view (other settings are diagnostics)."""
    base = is_canonical(pool, n_maps, repeats, seed, policies, max_maps)
    if opponent == "simple":
        return base
    if opponent == "polyfish":
        return base and not full_information
    return base and budget == DEFAULT_SEARCH_BUDGET and not full_information


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def environment_settings(checkpoint_meta, rules_arg, max_turns_arg):
    """(rules, max_turns, max_legal_actions) for the run: from the checkpoint when there is one."""
    if checkpoint_meta is None:
        return rules_arg, int(max_turns_arg), 512
    from py_rl.cleanrl.cleanrl.init_from import rules_of_version

    version = str(checkpoint_meta.get("phase1_environment_version", ""))
    if not version.startswith("combat_"):
        raise SystemExit(f"Not a combat checkpoint (environment version {version!r})")
    m = HORIZON_RE.search(version)
    if not m:
        raise SystemExit(f"Cannot read the turn limit from environment version {version!r}")
    return rules_of_version(version), int(m.group(1)), int(checkpoint_meta.get("max_legal_actions", 512))


class SearchAssistedPolicy:
    """ppo_search: the combat tactical search (CombatTactics) when it finds a tactical sequence that beats stopping
    now, otherwise the policy's highest-logit action. Measures what search adds at play time."""

    name = "ppo_search"

    def __init__(self, agent, device, env, episode_seed):
        self.ppo = PPOPolicy(agent, device, False, None)
        self.env, self.episode_seed, self.decision = env, int(episode_seed), 0
        self.search_moves = 0

    def choose_action(self, obs, info):
        from pol_env.Tribes.py import search_teacher

        ids = np.asarray(info["legal_global_ids_padded"]).reshape(-1)
        valid = np.asarray(info["legal_action_valid_mask"], dtype=bool).reshape(-1)
        seed = search_teacher.decision_seed(self.episode_seed, self.decision)
        self.decision += 1
        slot = search_teacher.tactical_slot(self.env.tribes_env._env, self.env.tribes_env._gateway, ids, valid,
                                            self.env._current_legal_id_to_raw_index, seed)
        if slot >= 0:
            self.search_moves += 1
            return int(ids[slot]), int(slot)
        return self.ppo.choose_action(obs, info)


class SimpleAgentPolicy:
    """simple_agent (diagnostic): the engine's SimpleAgent plays our seat (tribe 0) on the live state, seeded with the
    policy seed, choosing among the learner's legal actions (no tech research or diplomacy, as for our models).
    Baselines an opponent: how strong is MCTS/RHEA against the bot our models already beat?"""

    name = "simple_agent"

    def __init__(self, env, policy_seed):
        self.env = env
        java_env = env.tribes_env._env
        jvm = env.tribes_env._gateway.jvm
        self.agent = self.make_agent(jvm, int(policy_seed) & 0x7FFFFFFFFFFFFFFF)
        ids = jvm.java.util.ArrayList()
        for i in range(2):  # combat maps are 1v1
            ids.add(i)
        self.agent.setPlayerIDs(0, ids)
        self.java_env = java_env
        self.fallbacks = 0

    def choose_action(self, obs, info):
        ids = np.asarray(info["legal_global_ids_padded"], dtype=np.int64).reshape(-1)
        valid = np.asarray(info["legal_action_valid_mask"], dtype=bool).reshape(-1)
        gs = self.java_env.getGameState()
        acts = gs.getAllAvailableActions()
        jvm = self.env.tribes_env._gateway.jvm
        candidates = jvm.java.util.ArrayList()
        by_raw = {}
        for slot in np.flatnonzero(valid):  # SimpleAgent chooses among the learner's legal actions only
            raw = self.env._current_legal_id_to_raw_index.get(int(ids[slot]))
            if raw is not None and int(raw) not in by_raw:
                by_raw[int(raw)] = (int(ids[slot]), int(slot))
                candidates.add(acts.get(int(raw)))
        action = self.agent.actAmong(gs, candidates) if candidates.size() else None
        raw = int(acts.indexOf(action)) if action is not None else -1
        if raw in by_raw:
            return by_raw[raw]
        self.fallbacks += 1  # never expected: the first legal slot
        slot = int(np.flatnonzero(valid)[0])
        return int(ids[slot]), slot

    @staticmethod
    def make_agent(jvm, seed):
        return jvm.players.SimpleAgent(seed)


class PolyfishAgentPolicy(SimpleAgentPolicy):
    """polyfish_agent (diagnostic): the polyfish port (players.PolyfishAgent) plays our seat on the live state, seeded
    with the policy seed, among the learner's legal actions (as simple_agent). Its scorer reads only explored tiles."""

    name = "polyfish_agent"

    @staticmethod
    def make_agent(jvm, seed):
        return jvm.players.PolyfishAgent(seed)


def make_policy(name, agent, device, policy_seed, env=None, episode_seed=0):
    if name == "simple_agent":
        return SimpleAgentPolicy(env, policy_seed)
    if name == "polyfish_agent":
        return PolyfishAgentPolicy(env, policy_seed)
    if name == "ppo_search":
        return SearchAssistedPolicy(agent, device, env, episode_seed)
    if name == "ppo_argmax":
        return PPOPolicy(agent, device, False, None)
    if name == "ppo_sampled":
        return PPOPolicy(agent, device, True, policy_seed)
    if name == "random_legal":
        return RandomLegalPolicy(policy_seed)
    raise ValueError(name)


def run_game(env, policy, game, max_decisions: int) -> dict:
    # The runner pins the map; the policy only ever sees observations and legal actions.
    env._level_pool = [game.map.path]
    env._level_pool_size = 1
    started = time.perf_counter()
    obs, info = env.reset(seed=game.episode_seed)
    actual = str(Path(env._current_level_file).resolve())
    if actual != game.map.path or sha256_file(Path(actual)) != game.map.csv_sha256:
        raise RuntimeError(f"Scheduled map mismatch: expected {game.map.path}, got {actual}")
    decisions = 0
    terminated = truncated = False
    while not (terminated or truncated):
        ids = np.asarray(info["legal_global_ids_padded"], dtype=np.int64).reshape(-1)
        valid = np.asarray(info["legal_action_valid_mask"], dtype=bool).reshape(-1)
        gid, slot = policy.choose_action(obs, info)
        if slot < 0 or slot >= ids.size or not valid[slot] or int(ids[slot]) != int(gid):
            raise RuntimeError("Policy selected an invalid legal slot")
        obs, _reward, terminated, truncated, info = env.step(int(gid))
        decisions += 1
        if info.get("fallback_to_end_turn") or info.get("illegal_sampled_global_id"):
            raise RuntimeError("Unexpected illegal-action fallback during evaluation")
        if decisions > max_decisions:
            raise RuntimeError(f"Game exceeded the safety cap of {max_decisions} decisions")
    outcome = str(info.get("combat_outcome"))
    if outcome not in OUTCOMES:
        raise RuntimeError(f"Game ended without a combat outcome: {outcome!r}")
    row = {
        "schema_version": SCHEMA_VERSION, "policy": game.policy, "map_filename": game.map.filename,
        "map_csv_sha256": game.map.csv_sha256, "map_seed": game.map.map_seed, "our_tribe": game.map.our_tribe, "opponent_tribe": game.map.opponent_tribe,
        "replicate_index": game.replicate_index, "episode_seed": game.episode_seed, "policy_seed": game.policy_seed,
        "outcome": outcome, "win": int(outcome == "win"), "loss": int(outcome == "loss"),
        "timeout": int(outcome == "timeout"), "end_turn": int(info.get("turn_count", info.get("turn", -1))),
        "decisions": decisions, "duration_seconds": float(time.perf_counter() - started),
    }
    for field, key in DIAGNOSTICS.items():
        row[field] = info.get(key)
    return json_safe(row)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", type=Path, help="Combat checkpoint (needed for the ppo_* policies)")
    p.add_argument("--pool", choices=["eval_validation", "eval_test"], default="eval_validation")
    p.add_argument("--confirm-test", action="store_true", help="Required to evaluate the held-out eval_test pool")
    p.add_argument("--policy", action="append", choices=ALL_POLICIES + OPTIONAL_POLICIES,
                   help="Repeat for a narrower policy set; ppo_search (search at play time) is opt-in")
    p.add_argument("--repeats-per-map", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-maps", type=int)
    p.add_argument("--opponent", choices=OPPONENTS, default="simple",
                   help="Scripted opponent: SimpleAgent (default, the canonical baseline), the engine's MCTS / RHEA, or "
                        "polyfish (greedy port of HenBOMB/polyfish's move scorer)")
    p.add_argument("--opponent-budget", type=int, default=DEFAULT_SEARCH_BUDGET,
                   help="MCTS/RHEA: forward-model calls per move (reproducible, independent of node speed)")
    p.add_argument("--opponent-full-information", action="store_true",
                   help="MCTS/RHEA/polyfish act on the full state instead of their own fogged view (a privileged test)")
    p.add_argument("--rules", default="tribes_2020", help="Without --model-path: POLYVISION_RULES to play")
    p.add_argument("--max-turns", type=int, default=20, help="Without --model-path: turn limit")
    p.add_argument("--rules-off", default=None,
                   help="Optional wrapper rules to switch off (comma-separated names, 'all' or 'none'; "
                        "environment_contract.COMBAT_OPTIONAL_RULES). Default: as the checkpoint was trained. "
                        "Overriding the checkpoint's setting makes the evaluation a diagnostic")
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-decisions-per-game", type=int, default=5000)
    p.add_argument("--progress-every", type=int, default=50)
    p.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/evaluations")
    p.add_argument("--evaluation-id")
    return p.parse_args()


def print_summary(pool, n_maps, summary, paired, out_dir, opponent="SimpleAgent"):
    print("\n" + "=" * 72 + f"\nPOLYVISION COMBAT — {pool.upper()} EVALUATION ({n_maps} maps) vs {opponent}\n" + "=" * 72)
    print(f"{'Policy':14s} {'Games':>6s} {'Win':>7s} {'95% CI':>16s} {'Loss':>7s} {'Timeout':>8s} {'Win turn':>9s}")
    for policy, v in summary.items():
        ci = v["win_rate_ci95"]
        turn = f"{v['mean_win_turn']:.1f}" if v["mean_win_turn"] is not None else "-"
        print(f"{policy:14s} {v['games']:6d} {v['win_rate']:7.1%} [{ci[0]:6.1%}, {ci[1]:6.1%}] "
              f"{v['loss_rate']:7.1%} {v['timeout_rate']:8.1%} {turn:>9s}")
    for key, v in paired.items():
        if v:
            print(f"{key}: win rate {v['mean_difference']:+.1%} [{v['ci95'][0]:+.1%}, {v['ci95'][1]:+.1%}], "
                  f"{v['maps_better']} better / {v['maps_equal']} equal / {v['maps_worse']} worse maps")
    print(f"\nResults: {out_dir}")


def main():
    args = parse_args()
    if args.pool in TEST_POOLS and not args.confirm_test:
        raise SystemExit("Refusing the held-out eval_test pool without --confirm-test (evaluate it only when asked)")
    if args.repeats_per_map < 1 or (args.max_maps is not None and args.max_maps < 1):
        raise SystemExit("Replicate and map counts must be positive")
    search = args.opponent in SEARCH_OPPONENTS
    own_view = args.opponent in VIEW_OPPONENTS
    if not search and args.opponent_budget != DEFAULT_SEARCH_BUDGET:
        raise SystemExit("--opponent-budget only applies to --opponent mcts|rhea")
    if not own_view and args.opponent_full_information:
        raise SystemExit("--opponent-full-information only applies to --opponent mcts|rhea|polyfish")
    if args.opponent_budget < 1:
        raise SystemExit("--opponent-budget must be positive")
    policies = tuple(dict.fromkeys(args.policy or (ALL_POLICIES if args.model_path else ("random_legal",))))
    if any(p.startswith("ppo_") for p in policies) and not args.model_path:
        raise SystemExit("--model-path is required for the ppo_* policies")

    from pol_env.Tribes.py.environment_contract import (
        environment_compatibility_metadata, read_checkpoint_metadata, validate_checkpoint_compatibility,
    )

    manifest, maps, manifest_path = load_verified_pool(REPO_ROOT, args.pool, args.max_maps)
    canonical = canonical_for_opponent(args.opponent, args.opponent_budget, args.opponent_full_information, args.pool,
                                       len(maps), args.repeats_per_map, args.seed, policies, args.max_maps)
    label = "canonical" if canonical else "partial-diagnostic-noncanonical"
    opp_tag = opponent_label(args.opponent, args.opponent_budget, args.opponent_full_information)
    pool_tag = f"{args.pool}_{opp_tag}" if opp_tag else args.pool
    evaluation_id = args.evaluation_id or f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_combat_{pool_tag}_{label}"
    if opp_tag and opp_tag not in evaluation_id:
        raise SystemExit(f"--evaluation-id must name the opponent ({opp_tag!r}), e.g. ..._combat_{pool_tag}_{label}")
    out_dir = args.output_root / evaluation_id
    if out_dir.exists():
        raise SystemExit(f"Output directory already exists: {out_dir}")
    schedule = build_schedule(maps, policies, args.repeats_per_map, args.seed)

    model_path = args.model_path.resolve() if args.model_path else None
    checkpoint_meta = read_checkpoint_metadata(str(model_path)) if model_path else None
    sidecar = Path(str(model_path) + ".action_interface.json") if model_path else None
    rules, max_turns, max_legal = environment_settings(checkpoint_meta, args.rules, args.max_turns)
    from pol_env.Tribes.py.environment_contract import fog_memory_of_version
    fog_memory = (fog_memory_of_version(checkpoint_meta.get("phase1_environment_version")) if checkpoint_meta
                  else os.environ.get("POLYVISION_FOG_MEMORY", "0").strip() == "1")
    from pol_env.Tribes.py.environment_contract import unit_status_of_version
    unit_status = (unit_status_of_version(checkpoint_meta.get("phase1_environment_version")) if checkpoint_meta
                   else os.environ.get("POLYVISION_UNIT_STATUS", "0").strip() == "1")
    from pol_env.Tribes.py.environment_contract import tribe_inputs_of_version
    tribe_inputs = (tribe_inputs_of_version(checkpoint_meta.get("phase1_environment_version")) if checkpoint_meta
                    else os.environ.get("POLYVISION_TRIBE_INPUTS", "0").strip() == "1")
    from pol_env.Tribes.py.environment_contract import (
        COMBAT_RULES_OFF_ENV_VAR, extra_actions_of_version, resolve_combat_rules_off, rules_off_of_version, with_rules_off)
    trained_rules_off = rules_off_of_version(checkpoint_meta.get("phase1_environment_version")) if checkpoint_meta else frozenset()
    if args.rules_off is None:
        rules_off = trained_rules_off
    else:
        rules_off = resolve_combat_rules_off({COMBAT_RULES_OFF_ENV_VAR: args.rules_off, "POLYVISION_COMBAT_MODE": "1"})
    rules_override = rules_off != trained_rules_off
    if rules_override:
        canonical, label = False, "rules-override-diagnostic"
        if not args.evaluation_id:
            evaluation_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_combat_{args.pool}_{label}"
            out_dir = args.output_root / evaluation_id
        print(f"Wrapper rules switched off: {sorted(rules_off) or 'none'} (the checkpoint trained with "
              f"{sorted(trained_rules_off) or 'none'} off): a diagnostic, not a canonical result", flush=True)
    removed_settings = clear_training_only_environment(os.environ)
    if removed_settings:
        print("Ignoring training-only settings: " + ", ".join(removed_settings), flush=True)
    os.environ.update({
        "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_SOLO_NO_OPPONENT_MODE": "0",
        "POLYVISION_LEVEL_POOL_GLOB": f"levels/{POOL_VERSION}/{args.pool}/*.csv",
        "POLYVISION_LEVEL_SELECTION_MODE": "round_robin", "POLYVISION_INFO_MODE": "fast",
        "POLYVISION_MAX_TURNS": str(max_turns), "POLYVISION_RULES": rules,
        # Combat fog memory follows the checkpoint (it changes the observation); without one, the caller's setting.
        "POLYVISION_FOG_MEMORY": "1" if fog_memory else "0", "POLYVISION_UNIT_STATUS": "1" if unit_status else "0",
        "POLYVISION_TRIBE_INPUTS": "1" if tribe_inputs else "0",
        "POLYVISION_MAX_LEGAL_ACTIONS": str(max_legal),
        COMBAT_RULES_OFF_ENV_VAR: ",".join(sorted(rules_off)),
        # Extra action families follow the checkpoint: they are part of its action catalog.
        "POLYVISION_COMBAT_EXTRA_ACTIONS": ",".join(extra_actions_of_version(checkpoint_meta.get("phase1_environment_version"))) if checkpoint_meta else "",
    })

    from pol_env.Tribes.py.register_env import TribesGymWrapper
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.obs_normalization import observation_normalization_from_metadata
    from tools.evaluate_phase1 import runtime_provenance

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    env = TribesGymWrapper()
    assert_evaluation_environment(env)
    agent, env_meta = None, None
    try:
        java = env.tribes_env._env
        if search:
            java.setSearchOpponentBudget(int(args.opponent_budget))
        if own_view:
            java.setSearchOpponentFullInformation(bool(args.opponent_full_information))
        java.setOpponentAgent(args.opponent, 0)  # reseeded with the episode seed at every reset
        opponent_config = json.loads(str(java.opponentConfigJson()))
        opponent_config.update({"name": OPPONENT_NAMES[args.opponent], "label": opp_tag or "simple"})
        if checkpoint_meta:
            env_meta = environment_compatibility_metadata(env, actor_mode=checkpoint_meta["actor_mode"],
                                                          max_legal_actions=checkpoint_meta["max_legal_actions"])
            check_meta = dict(env_meta)
            if rules_override:  # what is legal differs on purpose; everything else must still match
                check_meta["phase1_environment_version"] = with_rules_off(env_meta["phase1_environment_version"], trained_rules_off)
            validate_checkpoint_compatibility(checkpoint_meta, check_meta)
            adapter = SimpleNamespace(single_observation_space=env.observation_space, single_action_space=env.action_space)
            agent = make_agent(adapter, network_arch=checkpoint_meta.get("network_arch", "mlp"),
                               actor_mode=checkpoint_meta["actor_mode"], max_legal_actions=checkpoint_meta["max_legal_actions"],
                               legal_action_feature_dim=checkpoint_meta["legal_action_feature_dim"],
                               observation_normalization=observation_normalization_from_metadata(checkpoint_meta)).to(device)
            agent.load_state_dict(torch.load(model_path, map_location=device))
            agent.eval()
        started = utc_now()
        episodes = []
        for i, game in enumerate(schedule, 1):
            policy = make_policy(game.policy, agent, device, game.policy_seed, env, game.episode_seed)
            row = run_game(env, policy, game, args.max_decisions_per_game)
            row["opponent"] = args.opponent
            if own_view:
                row["opponent_forced_end_turns"] = int(java.getSearchForcedEndTurns())
                row["opponent_infeasible_actions"] = int(java.getSearchInfeasibleActions())
            if isinstance(policy, SearchAssistedPolicy):
                row["search_moves"] = policy.search_moves
            if isinstance(policy, SimpleAgentPolicy):
                row[f"{policy.name}_fallbacks"] = policy.fallbacks
            episodes.append(row)
            if args.progress_every and (i % args.progress_every == 0 or i == len(schedule)):
                print(f"{game.policy}: {i}/{len(schedule)} games", flush=True)
        summary, per_map = aggregate(episodes, args.seed)
        rates = per_map_rates(episodes)
        paired = {}
        if "ppo_argmax" in rates and "random_legal" in rates:
            paired["ppo_argmax_vs_random_legal"] = paired_difference(rates["ppo_argmax"], rates["random_legal"], "win", args.seed)
        if "ppo_search" in rates and "ppo_argmax" in rates:
            paired["ppo_search_vs_ppo_argmax"] = paired_difference(rates["ppo_search"], rates["ppo_argmax"], "win", args.seed)
        if "ppo_sampled" in rates and "random_legal" in rates:
            paired["ppo_sampled_vs_random_legal"] = paired_difference(rates["ppo_sampled"], rates["random_legal"], "win", args.seed)
        config = {
            "evaluation_schema_version": SCHEMA_VERSION, "evaluation_id": evaluation_id, "status": "complete",
            "canonical": canonical, "classification": label, "started_utc": started, "ended_utc": utc_now(),
            "pool": args.pool, "manifest_path": str(manifest_path.relative_to(REPO_ROOT)),
            "manifest_sha256": sha256_file(manifest_path), "evaluated_map_count": len(maps),
            "ordered_maps": [m.__dict__ for m in maps], "evaluation_seed": args.seed,
            "repeats_per_map": args.repeats_per_map, "policies": list(policies),
            "opponent": f"{OPPONENT_NAMES[args.opponent]} (seeded by the episode seed)",
            "opponent_type": args.opponent, "opponent_config": opponent_config,
            "game_mode": "CAPITALS", "rules": rules, "fog_memory": bool(fog_memory), "max_turns": max_turns,
            "wrapper_rules_off": sorted(rules_off), "wrapper_rules_override": bool(rules_override),
            "schedule_rules": "episode seed depends on map and replicate only, so every policy and evaluation with the same seed meets the same games; policy seed is policy-specific",
            "policy_semantics": {"ppo_argmax": "highest-logit valid slot", "ppo_sampled": "sampled from the policy with a per-game generator",
                                 "random_legal": "uniform over valid slots",
                                 "ppo_search": "combat tactical search (depth 3, beam 8, fogged) where it beats stopping, else highest-logit slot",
                                 "simple_agent": "diagnostic: the engine's SimpleAgent plays our seat on the live state (policy-seeded)",
                                 "polyfish_agent": "diagnostic: the polyfish port plays our seat on the live state (policy-seeded)"},
            "model_path": str(model_path) if model_path else None,
            "checkpoint_sha256": sha256_file(model_path) if model_path else None,
            "sidecar_sha256": sha256_file(sidecar) if sidecar else None,
            "checkpoint_metadata": checkpoint_meta, "environment_interface_metadata": env_meta,
            "runtime": runtime_provenance(),
            "polyvision_environment": {k: v for k, v in os.environ.items() if k.startswith("POLYVISION_")},
        }
        full_summary = {"evaluation_schema_version": SCHEMA_VERSION, "evaluation_id": evaluation_id, "canonical": canonical,
                        "pool": args.pool, "rules": rules, "max_turns": max_turns,
                        "opponent_type": args.opponent, "opponent_config": opponent_config,
                        "primary_metric": f"win rate against {OPPONENT_NAMES[args.opponent]} (per-map mean over replicates, mean over maps)",
                        "bootstrap": {"samples": 5000, "unit": "map"}, "policies": summary, "paired": paired}
        out_dir.mkdir(parents=True, exist_ok=False)
        (out_dir / "config.json").write_text(json.dumps(json_safe(config), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with (out_dir / "episodes.jsonl").open("w", encoding="utf-8") as fh:
            for row in episodes:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
        write_csv(out_dir / "per_map.csv", per_map)
        (out_dir / "summary.json").write_text(json.dumps(json_safe(full_summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        write_csv(out_dir / "summary.csv", [{"policy": p, **{k: v for k, v in s.items() if not isinstance(v, dict)}}
                                            for p, s in summary.items()])
        print_summary(args.pool, len(maps), summary, paired, out_dir, OPPONENT_NAMES[args.opponent])
    finally:
        env.close()


if __name__ == "__main__":
    main()
