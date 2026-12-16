#!/usr/bin/env python
"""f3 (tools/search_champion_candidates.py over tools/search_polybots.py --worlds) for a checkpoint that reads the
extra polybots inputs (POLYVISION_POLYBOTS_EXTRA, CHANGELOG 117), e.g. the B0 all-features fine-tunes.

    PYTHONPATH=<patched engine_fast> KEVINZ_BOT_SRC=... OMP_NUM_THREADS=1 python tools/search_extras.py \
        <every tools/search_champion_candidates.py flag>

For a checkpoint with unit status but without the extras (e.g. the Tribes riders/no-rules checkpoints) only the
B0-view fog critic is installed, and with --fog-critic the privileged critic is optional (install_b0_view). For any
other checkpoint (B0) this runs tools/search_champion_candidates.py unchanged: nothing below is installed, so B0
games are the same as before. The search files themselves are not edited (the subclass sits under the
champion-candidates subclass, as that one sits under TurnSearchSeat).

What changes for an extras checkpoint (CHANGELOG 118):

* The real seat's memory. The extras include a per-seat, per-game memory (polybots_extra: memory, terrain,
  territory, opponent groups). In evaluation PolicySeat keeps it, updated at each of its own decisions except the
  env's held-back village captures. Here `_pbx_real` is that memory, updated from our real own view after every
  real decision with PolicySeat's rule (a shadow of its `pending` captures).
* Candidates. Every candidate seat (and the unplanned argmax seat) starts from a copy of the real memory as it was
  before this decision (polybots_extra.copy_memory), so its first decision in the sampled world sees what
  PolicySeat would see in the real game; imagined moves never touch the real memory.
* Other worlds and the two-ply follow-up. Candidate k is played in its home world by its seat (whose memory follows
  it) and replayed by descriptor in the other worlds; each of those forks gets its own copy of the pre-decision
  memory, updated at every replayed move of ours from that world's own view (at the moves where the home seat
  updated its memory). The two-ply turn (our next turn by the argmax policy) then reads each fork's own memory.
  The champion's reply does not touch our memory (PolicySeat does not see the opponent's turn either).
* The fog critic keeps B0's input: it was distilled from B0's privileged critic and reads B0's observation
  (no unit status, no extra planes or scalars). It is built with B0's layout and fed the run's observation with
  those blocks dropped (the same ranges combat_selfplay.without_unit_status drops for a B0 league snapshot).
* Every input is computed from the mover's own view of the real game (world_sampler.OwnView) or of the sampled
  world (fork.turn()): nothing beyond our own view is read.

`--unit-safety` (any checkpoint, off by default; CHANGELOG 122) adds the play-time unit safety filter of
tools/unit_safety.py with the live bot's f3 semantics (tools/real_game_bot.py --f3 --unit-safety): every candidate's
PolicySeat filters its MOVEs from our own view in its sampled world, the unplanned argmax moves are filtered in the
real game, and a planned move the filter vetoes in the real game drops the rest of the plan, which is planned again.

polybots diagnostic (not canonical).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402

ab = pe.ab


def checkpoint_reads_extra(model_path) -> bool:
    from pol_env.Tribes.py.environment_contract import polybots_extra_of_version, read_checkpoint_metadata

    meta = read_checkpoint_metadata(str(model_path))
    return polybots_extra_of_version(meta.get("phase1_environment_version"))


def b0_observation_ranges(width: int = 11, height: int = 11, rules_version=None):
    """(the run's observation dim, the (start, end) ranges B0's observation does not have: unit status planes,
    extra polybots planes, extra polybots scalars), for the active settings (environment variables, as the
    wrapper read them). B0's observation is the rest, in order."""
    from pol_env.Tribes.py.environment_contract import observation_layout

    lay = observation_layout(width, height, rules_version)
    ranges = [(lay.unit_status_start, lay.unit_status_end), (lay.polybots_extra_start, lay.polybots_extra_end),
              (lay.polybots_extra_scalar_start, lay.polybots_extra_scalar_end)]
    return int(lay.expected_obs_dim), sorted((int(a), int(b)) for a, b in ranges if b > a)


def keep_index(dim: int, ranges) -> np.ndarray:
    keep = np.ones(int(dim), dtype=bool)
    for a, b in ranges:
        keep[a:b] = False
    return np.flatnonzero(keep)


def load_fog_critic_b0_view(path, obs_dim: int):
    """The fog critic (B0's input) behind a column selection: called with the run's observation [B, obs_dim], it
    reads B0's columns of it (index_select copies values exactly)."""
    import torch
    from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic

    full, ranges = b0_observation_ranges()
    if full != int(obs_dim):
        raise SystemExit(f"fog critic: the run's observation is {obs_dim}, its layout says {full}")
    keep = keep_index(full, ranges)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    # PrivilegedCritic sizes its spatial input from the active layout: build it with B0's (no unit status, no extras)
    with patch.dict(os.environ, {"POLYVISION_UNIT_STATUS": "0", "POLYVISION_POLYBOTS_EXTRA": "0"}):
        critic = PrivilegedCritic(len(keep), norm_obs=any(k.startswith("obs_normalizer") for k in sd), value_norm=True)
    critic.load_state_dict(sd, strict=True)
    critic.eval()

    class FogCriticOnB0View(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.critic = critic
            self.register_buffer("keep", torch.as_tensor(keep, dtype=torch.long))
            self.full_dim = full

        def forward(self, x):
            if x.shape[-1] != self.full_dim:
                raise ValueError(f"fog critic view: input width {x.shape[-1]} != {self.full_dim}")
            return self.critic(torch.index_select(x, -1, self.keep))

    return FogCriticOnB0View().eval()


def make_extras_class(base):
    """A subclass of the search class `base` (TurnSearchSeat or a subclass) that keeps the extra inputs' memory."""
    from pol_env.Tribes.py import polybots_extra
    from tools import search_polybots as sp

    class ExtrasSearch(base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if not pe.encoder_reads_extra(self.encoder):
                raise SystemExit("tools/search_extras.py: the encoder does not compute the extra polybots inputs")
            if not self.worlds:
                raise SystemExit("tools/search_extras.py adapts the sampled-world search only (--worlds N)")
            self._pbx_enc = self.encoder.copy()  # for the shadow's held-back captures (its own wrapper state)
            self._pbx_real: dict = {}  # the real seat's memory (as PolicySeat.memory in evaluation)
            self._pbx_pending = None  # the real seat's held-back village captures (as PolicySeat.pending)
            self._pbx_base: dict = {}  # the real memory before the current decision: candidates copy it
            self._pbx_me = None
            self._pbx_forks = None
            self._pbx_records = {}  # candidate k -> [(descriptor, whether its seat updated its memory)]

        def _pbx_count(self, key, n=1):
            self.counts[key] = self.counts.get(key, 0) + n

        def reset(self, seed=0):
            super().reset(seed)
            self._pbx_real, self._pbx_pending, self._pbx_base = {}, None, {}
            self._pbx_forks, self._pbx_records = None, {}

        # --- the real game -----------------------------------------------------------------------------------

        def _move_worlds(self, view):
            turn = view.turn()
            me = view.mover()
            te = int(view.turns_ended[me])
            self._pbx_me = me
            self._pbx_base = self._pbx_real  # read-only below: every user takes a copy
            index = int(super()._move_worlds(view))
            self._pbx_observe(turn, te, index)
            return index

        def _pbx_observe(self, turn, te: int, index: int):
            """Update the real memory with this real decision as PolicySeat would have: at every decision except
            the env's held-back village captures (and the EndTurn that follows them)."""
            t0 = time.perf_counter()
            if self._pbx_pending is not None:
                pending = self._pbx_pending
                i = pe.deferred_capture_index(turn, te, pending)
                if i is not None and i == index:
                    self._pbx_count("pbx_real_deferred")
                    return
                self._pbx_pending = None
                if i is None and pe.move_kind(turn, index) == "EndTurn":
                    self._pbx_count("pbx_real_deferred")
                    return
                self._pbx_count("pbx_real_left_pending")  # the plan left the captures: a decision of its own
            tr = ab.translate(turn, te)
            pe.attach_extra(self.encoder, tr, turn, te, self._pbx_real)
            self._pbx_count("pbx_real_updates")
            if tr.legal and pe.move_kind(turn, index) == "Capture":
                # PolicySeat: the policy chose EndTurn with held-back village captures, so it plays the first one
                enc = self._pbx_enc.encode(tr.obs, tr.legal, te)
                offered = {int(r) for r in enc.id_to_raw.values()}
                raws = [r for r in range(len(tr.legal)) if int(tr.arena_index[r]) == index]
                if enc.queued and raws and raws[0] not in offered:
                    pending = set(enc.queued)
                    if pe.deferred_capture_index(turn, te, pending) == index:
                        self._pbx_pending = pending
            self.timing["pbx"] = self.timing.get("pbx", 0.0) + time.perf_counter() - t0

        # --- candidates and their forks ----------------------------------------------------------------------

        def _world_forks(self, view, worlds):
            forks = super()._world_forks(view, worlds)
            self._pbx_forks = forks
            self._pbx_records = {}
            for f in forks:  # replayed forks: a copy of the memory, made at their first replayed move
                f._pbx_memory, f._pbx_replay = None, {"at": 0}
            return forks

        def _plan_worlds(self, view):
            try:
                super()._plan_worlds(view)
            finally:
                self._pbx_forks, self._pbx_records = None, {}

        def _candidate_seat(self, k):
            seat = super()._candidate_seat(k)
            ps = seat.seat if isinstance(seat, sp.StructuredSeat) else seat
            if not isinstance(ps, pe.PolicySeat):
                return seat
            ps.memory = polybots_extra.copy_memory(self._pbx_base)
            if self._pbx_forks is None:  # an unplanned move: the argmax policy with the real memory's copy
                return seat
            record = self._pbx_records[k] = []
            inner = ps.move

            def move(turn, turns_ended):
                updates = ps.pending is None  # PolicySeat updates its memory unless it plays held-back captures
                index = inner(turn, turns_ended)
                record.append((tuple(int(x) for x in np.asarray(turn.moves)[index][:5]), updates))
                return index

            ps.move = move
            n = self.worlds
            home = self._pbx_forks[k * n + k % n]
            home._pbx_memory, home._pbx_replay = ps.memory, None  # the seat's own memory follows it there
            return seat

        def _pbx_replayed(self, f, index):
            """Before a replayed move of ours in fork f (another world than the candidate's home): update that
            fork's own memory copy from that world's own view, where the candidate's home seat updated its memory."""
            rep = getattr(f, "_pbx_replay", None)
            if rep is None or not f.playing() or f.mover() != self._pbx_me:
                return
            t0 = time.perf_counter()
            if f._pbx_memory is None:
                f._pbx_memory = polybots_extra.copy_memory(self._pbx_base)
            turn = f.turn()
            desc = tuple(int(x) for x in np.asarray(turn.moves)[int(index)][:5])
            record = self._pbx_records.get(f.slot // self.worlds, [])
            j = rep["at"]  # the replay walks the candidate's moves in order (skipping ones this world lacks)
            while j < len(record) and record[j][0] != desc:
                j += 1
            updates = True  # a move the candidate's seat did not choose (the turn ended for it): a decision
            if j < len(record):
                updates, rep["at"] = record[j][1], j + 1
            if updates:
                te = int(f.turns_ended[self._pbx_me])
                tr = ab.translate(turn, te)
                pe.attach_extra(self.encoder, tr, turn, te, f._pbx_memory)
                self._pbx_count("pbx_replay_updates")
            self.timing["pbx"] = self.timing.get("pbx", 0.0) + time.perf_counter() - t0

        def _step_forks(self, pairs):  # lockstep replays (f3)
            for f, index in pairs:
                self._pbx_replayed(f, index)
            return super()._step_forks(pairs)

        def _replay(self, f, descs, kinds, me):  # fork-by-fork replays (--no-lockstep or no --reply)
            if getattr(f, "_pbx_replay", None) is None:
                return super()._replay(f, descs, kinds, me)
            play = f.play

            def tracked(index):
                self._pbx_replayed(f, index)
                return play(index)

            f.play = tracked
            try:
                return super()._replay(f, descs, kinds, me)
            finally:
                del f.play  # back to EngineGame.play

        def _pbx_fork_memory(self, f):
            """The fork's memory for our next turn there; replaying into it stops."""
            if getattr(f, "_pbx_memory", None) is None:
                f._pbx_memory = polybots_extra.copy_memory(self._pbx_base)
            f._pbx_replay = None
            return f._pbx_memory

        # --- our next turn in a fork (two-ply, extra cycles, halving): tools/search_polybots.py's code, with each
        # fork's memory attached before encoding (as PolicySeat) -------------------------------------------------

        def _next_turns_lockstep(self, forks, me):
            t0 = time.perf_counter()
            live = [f for f in forks if not (self.max_turns is not None and f.turns_ended[me] >= self.max_turns)]
            memory = {f.slot: self._pbx_fork_memory(f) for f in live}
            pending = {f.slot: None for f in live}  # the env's held-back village captures, as PolicySeat keeps them
            for _ in range(ab.MAX_DECISIONS_PER_TURN):
                pairs, need = [], []
                for f in live:
                    turn = f.turn()
                    te = f.turns_ended[me]
                    if pending[f.slot] is not None:
                        i = pe.deferred_capture_index(turn, te, pending[f.slot])
                        if i is not None:
                            pairs.append((f, i))
                        continue  # (no capture left: the turn ends here)
                    tr = ab.translate(turn, te)
                    pe.attach_extra(self.encoder, tr, turn, te, memory[f.slot])  # before the checks, as PolicySeat
                    if not tr.legal:
                        continue
                    enc = self.encoder.encode(tr.obs, tr.legal, te)
                    if not enc.valid.any():
                        continue
                    need.append((f, turn, te, tr, enc))
                if need:
                    gids = self.snap.act_batch([(e.vec, e.ids, e.valid, e.feats) for _, _, _, _, e in need])
                    for (f, turn, te, tr, enc), gid in zip(need, gids):
                        index = int(tr.arena_index[int(enc.id_to_raw[int(gid)])])
                        if pe.move_kind(turn, index) == "EndTurn":
                            if enc.queued:
                                pending[f.slot] = set(enc.queued)
                                i = pe.deferred_capture_index(turn, te, pending[f.slot])
                                if i is not None:
                                    pairs.append((f, i))
                            continue
                        pairs.append((f, index))
                if not pairs:
                    break
                self._step_forks(pairs)
                live = [f for f, _ in pairs if f.playing() and f.mover() == me]
            self.counts["two_ply"] = self.counts.get("two_ply", 0) + len(forks)
            self.timing["two_ply"] = self.timing.get("two_ply", 0.0) + time.perf_counter() - t0

        def _play_our_next_turn(self, fork, me):
            if not (fork.playing() and fork.mover() == me):
                return
            if self.max_turns is not None and fork.turns_ended[me] >= self.max_turns:
                return
            t0 = time.perf_counter()
            seat = pe.PolicySeat(self.encoder.copy(), self._act(True))
            seat.memory = self._pbx_fork_memory(fork)
            for _ in range(ab.MAX_DECISIONS_PER_TURN):
                if not fork.playing() or fork.mover() != me:
                    break
                turn = fork.turn()
                index = seat.move(turn, fork.turns_ended[me])
                if fork.kind(index) == "EndTurn":
                    break
                fork.play(index)
            self.counts["two_ply"] = self.counts.get("two_ply", 0) + 1
            self.timing["two_ply"] = self.timing.get("two_ply", 0.0) + time.perf_counter() - t0

    return ExtrasSearch


def model_path_of(argv) -> Path:
    if "--model-path" not in argv:
        raise SystemExit("--model-path is required")
    return Path(argv[argv.index("--model-path") + 1])


def install():
    """Put the extras subclass under tools/search_polybots.TurnSearchSeat (search_champion_candidates builds its
    class on top of whatever TurnSearchSeat is when its main runs) and the B0-view fog critic loader."""
    from tools import search_polybots as sp

    sp.TurnSearchSeat = make_extras_class(sp.TurnSearchSeat)
    sp.load_fog_critic = load_fog_critic_b0_view
    label = sp.search_label

    def search_label(args):
        return label(args) + "; extras checkpoint: real-game memory kept from our own views, a copy per candidate " \
                             "and per world, fog critic on B0's view of the observation (tools/search_extras.py)"

    sp.search_label = search_label


def checkpoint_has_unit_status(model_path) -> bool:
    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata, unit_status_of_version

    meta = read_checkpoint_metadata(str(model_path))
    return unit_status_of_version(meta.get("phase1_environment_version"))


class _NoPrivilegedCritic:
    """Stands in for a checkpoint's missing privileged critic when --fog-critic scores every position (the search
    reads self.critic only without a fog critic, tools/search_polybots.py _score)."""

    def __call__(self, *a, **kw):
        raise RuntimeError("this checkpoint has no privileged critic: the search must score with --fog-critic")


def install_b0_view(fog_critic_given: bool):
    """For a checkpoint without the extra inputs whose observation is B0's plus the unit-status planes (e.g. Kevin's
    Tribes riders/no-rules checkpoints, every wrapper rule off and 9 extra action families): the fog critic reads
    B0's view of the run's observation (the unit-status block dropped, as for an extras checkpoint), and with
    --fog-critic a missing privileged critic is not required (it is never read then). Nothing else changes: the
    policy, its memory-free PolicySeat and the search are tools/search_champion_candidates.py's."""
    from py_rl.cleanrl.cleanrl.privileged_critic import privileged_critic_path
    from tools import search_polybots as sp

    sp.load_fog_critic = load_fog_critic_b0_view
    load_critic = sp.load_critic

    def load_critic_or_stub(model_path, obs_dim):
        if fog_critic_given and not Path(privileged_critic_path(str(model_path))).exists():
            return _NoPrivilegedCritic()
        return load_critic(model_path, obs_dim)

    sp.load_critic = load_critic_or_stub
    label = sp.search_label

    def search_label(args):
        return label(args) + "; unit-status checkpoint: fog critic on B0's view of the observation (unit-status " \
                             "planes dropped), privileged critic not used (tools/search_extras.py)"

    sp.search_label = search_label


def install_unit_safety(real_only=False):
    """Put a subclass that turns the unit safety filter on (tools/unit_safety.guard_search) under
    tools/search_polybots.TurnSearchSeat, and say so in the output folder's label."""
    from tools import search_polybots as sp
    from tools import unit_safety

    base = sp.TurnSearchSeat

    class UnitSafeSearch(base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            unit_safety.guard_search(self, real_only)

    sp.TurnSearchSeat = UnitSafeSearch
    label = sp.search_label

    def search_label(args):
        return label(args) + "; unit safety filter on: our MOVEs onto tiles where visible enemy units could kill " \
                             "the unit next turn are vetoed unless they gain something (tools/unit_safety.py)" + \
            ("; real moves only (the candidates' imagined turns unfiltered)" if real_only else "")

    sp.search_label = search_label


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    from tools import search_champion_candidates as scc

    real_only = "--unit-safety-real" in argv  # the filter on real moves only, not the candidates' imagined turns
    if real_only:
        argv.remove("--unit-safety-real")
    safety = real_only or "--unit-safety" in argv
    if "--unit-safety" in argv:
        argv.remove("--unit-safety")
    model = model_path_of(argv)
    if checkpoint_reads_extra(model):
        install()
    elif checkpoint_has_unit_status(model):
        install_b0_view("--fog-critic" in argv)
    if safety:
        install_unit_safety(real_only)
    scc.main(argv)


if __name__ == "__main__":
    main()
