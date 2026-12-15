"""Human-move recovery and training on synthetic data only (no saved states, no engine, no private data).

    .venv/bin/python -m pytest tools/tests/test_human_recover.py -q

- tools/human_replay.py: parse_commands on made-up state bytes; replay_real_game on a fake engine (snapshot chain,
  a failed snapshot check restarting from the next snapshot, human decisions only).
- tools/human_recover.py: shards + manifest, idempotent re-run, a changed game rebuilt alone, no game ids written.
- tools/human_bc.py train: the held-out loss falls on toy data, the checkpoint round-trips (critic copied unchanged).
- py_rl/cleanrl/cleanrl/human_bc_aux.py: off by default, coefficient schedule, interface checks, a finite loss.
"""

import json
import os
import struct
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tools import human_bc as hb  # noqa: E402
from tools import human_recover as hrec  # noqa: E402
from tools import human_replay as hr  # noqa: E402
from test_human_bc import COACH, write_shard  # noqa: E402

torch = pytest.importorskip("torch")
nn = torch.nn


# --- parse_commands ------------------------------------------------------------------------------------------------

def cmd(kind, payload):
    return struct.pack("<H", kind) + bytes(payload)


def test_parse_commands_finds_the_history():
    cmds = [cmd(20, [1]), cmd(8, [1, 2, 3]), cmd(35, [2, 0, 0, 0]), cmd(15, [1])]
    state = b"\x7b\x00\x00\x00" + b"\x09" * 37 + struct.pack("<H", len(cmds)) + b"".join(cmds) + b"\x00\x00" + b"\x00" * 5
    assert hr.parse_commands(state, 4) == cmds
    assert hr.parse_commands(state, 3) is None


# --- a fake engine for replay_real_game ----------------------------------------------------------------------------
# A two-player game: state (mover, k). Move i of the mover is command kind 8 [mover, i, k]; move 0 ends the turn.

def legal_commands(st):
    return [cmd(8, [st["mover"], i, st["k"] % 256]) for i in range(3)]


def apply(st, i):
    st = dict(st)
    st["k"] += 1
    if i == 0:
        st["mover"] = 3 - st["mover"]
    return st


class FakeBatch:
    def __init__(self, games=1, size=11):
        self.size, self.st = size, None

    def load(self, slot, data, account):
        self.st = json.loads(data.decode())
        return self.st["mover"], self.st["k"]

    def export_state(self, slot):
        return json.dumps(self.st)

    def import_state(self, slot, js):
        self.st = json.loads(js)

    def moves(self):
        rows = np.array([[i] for i in range(3)], np.int32)
        return np.array([0, 3]), rows

    def views(self):
        return (np.array([self.st["mover"], self.st["k"], self.st.get("tamper", 0)]),)

    def command(self, slot, i):
        return b"\x00\x00\x00\x00" + legal_commands(self.st)[i]

    def step(self, idx):
        self.st = apply(self.st, int(idx[0]))
        return np.array([1])


class FakeGame:
    def __init__(self, batch, ef):
        self.batch, self._turn, self._other, self.status = batch, None, None, 1

    def snapshot_ids(self):
        pass

    def playing(self):
        return True

    def winner(self):
        return 0

    def turn(self):
        st = self.batch.st
        return SimpleNamespace(scalars=[st["mover"], st["k"]], names={"scalar_fields": ["mover", "turn"]})


FAKE_EF = SimpleNamespace(Batch=FakeBatch)
FAKE_PE = SimpleNamespace(EngineGame=FakeGame, STATUS_PLAYING=1, make_batch=lambda ef, size: FakeBatch(1, size))


def fake_game(n_commands=40, seed=0):
    rng = np.random.default_rng(seed)
    st, states, cmds, choices = {"mover": 1, "k": 0}, [], [], []
    for _ in range(n_commands):
        states.append(st)
        i = int(rng.integers(0, 3))
        cmds.append(legal_commands(st)[i])
        choices.append(i)
        st = apply(st, i)
    states.append(st)
    return states, cmds, choices


def snap(states, cmds, n, tamper=0):
    st = dict(states[n], tamper=tamper)
    return hr.Snapshot(path=f"{n}.bin", n=n, size=11, bot_seat=1, mover_account="acct", status=1,
                       commands=cmds[:n], data=json.dumps(st).encode())


def test_replay_recovers_every_human_move_after_the_first_snapshot():
    states, cmds, choices = fake_game()
    snaps = [snap(states, cmds, n) for n in (1, 7, 20, 40)]
    stats = Counter()
    got = list(hr.replay_real_game(FAKE_EF, FAKE_PE, snaps, human_seat=2, stats=stats))
    want = [(k, choices[k]) for k in range(1, 40) if states[k]["mover"] == 2]
    assert [(d.cmd, d.index) for d in got] == want and want
    assert stats["snapshot_checks_ok"] == 2 and stats["snapshot_checks_failed"] == 0
    assert stats["commands_before_first_snapshot"] == 1 and stats["segments_to_end"] == 1


def test_failed_snapshot_check_restarts_from_that_snapshot():
    states, cmds, choices = fake_game(seed=3)
    snaps = [snap(states, cmds, 1), snap(states, cmds, 20, tamper=1), snap(states, cmds, 30)]
    stats = Counter()
    got = list(hr.replay_real_game(FAKE_EF, FAKE_PE, snaps, human_seat=2, stats=stats))
    assert stats["snapshot_checks_failed"] == 1 and stats["replay_segments"] == 2
    # the latest snapshot (30) holds the history: every human move from 1 to 29, none lost to the restart
    assert [d.cmd for d in got] == [k for k in range(1, 30) if states[k]["mover"] == 2]


def test_gap_in_replay_marks_the_next_human_decision_and_resets_memory():
    states, cmds, choices = fake_game(seed=5)
    bad = list(cmds)
    bad[10] = cmd(8, [states[10]["mover"], 9, 10])  # a command no legal move matches: the replay stops at 10
    snaps = [snap(states, bad, n) for n in (1, 20, 40)]
    stats = Counter()
    got = list(hr.replay_real_game(FAKE_EF, FAKE_PE, snaps, human_seat=2, stats=stats))
    assert stats["replay_segments"] == 2
    assert all(d.cmd < 10 or d.cmd >= 20 for d in got)
    gaps = [d.cmd for d in got if d.gap]
    assert gaps == [min(d.cmd for d in got if d.cmd >= 20)]  # only the first decision after the skipped stretch

    class MemLabeler:
        seen = []

        def label(self, d, memory):
            MemLabeler.seen.append(len(memory))
            memory[d.cmd] = 1
            return None, "not_translated:Build"
    rep = hr.GameReport("g", "real_game")
    hr._label_game(MemLabeler(), iter(got), rep, None, hr.SOURCE_REAL, lambda: True)
    first_after = next(i for i, d in enumerate(got) if d.gap)
    assert MemLabeler.seen[first_after] == 0 and rep.memory_resets == 1
    assert MemLabeler.seen[first_after - 1] == first_after - 1


# --- human_recover ---------------------------------------------------------------------------------------------------

GAME_IDS = ["aaaaaaaa-1111-4000-8000-000000000001", "bbbbbbbb-2222-4000-8000-000000000002"]


def make_states(root: Path):
    for j, g in enumerate(GAME_IDS):
        d = root / "states" / g
        d.mkdir(parents=True)
        for i in range(3):
            (d / f"{1700000000000 + 1000 * j + i}_{i:08x}.bin").write_bytes(b"x" * (i + 1))


def fake_recover_game(calls):
    """Stands in for human_replay.recover_real_game: len(files) + 1 decisions per game, labelled by RowLabeler."""
    def run(ef, pe, labeler, key, files, f, bot_account, writer, keep_passive=False, report_key=None):
        calls.append(report_key)
        rep = hr.GameReport(report_key, "real_game", size=11, human_seat=2, elo=1400.0, elo_source="test")
        n = len(files) + 1
        hr._label_game(labeler, iter(range(n)), rep, writer, hr.SOURCE_REAL, lambda: True)
        return rep, Counter(human_commands=n), [SimpleNamespace(n=n)]
    return run


class RowLabeler:
    """Decision 0 gets no label (as a road the action space cannot express); the others a 3-slot position."""
    environment_version = "v_test"
    catalog_fingerprint = "fp"
    horizon = 20

    def label(self, d, memory):
        if d == 0:
            return None, "not_translated:Build"
        return ({"obs": np.full(5, d, np.float32), "ids": np.arange(3, dtype=np.int32),
                 "feats": np.eye(3, 4, dtype=np.float32), "teacher": np.eye(3, dtype=np.float32)[d % 3],
                 "chosen": d % 3, "turn": d, "round": d, "seat": 2, "cmd": d, "kind": "Move", "multi_slot": 0}, None)


def recover_args(tmp_path, out, **kw):
    model = tmp_path / "m.cleanrl_model"
    if not model.exists():
        model.write_bytes(b"0")
        Path(str(model) + ".action_interface.json").write_text(json.dumps({"phase1_environment_version": "v_test"}))
    base = dict(out=out, model=model, states_dir=str(tmp_path / "states"), unreadable_dir="", log="",
                bot_account="bot", keep_passive_games=False, rebuild=False, max_games=0)
    base.update(kw)
    return SimpleNamespace(**base)


def test_recover_is_idempotent_resumable_and_private(tmp_path):
    make_states(tmp_path)
    out = tmp_path / "runs" / "human_bc" / "t"
    calls = []
    run = fake_recover_game(calls)
    m = hrec.recover(recover_args(tmp_path, out), labeler_factory=RowLabeler, engine=object(), recover_game=run,
                     log=lambda *a, **k: None)
    assert m["games"] == 2 and m["complete"] and len(calls) == 2
    assert m["labelled"] == 6 and m["human_decisions"] == 8 and m["labelled_fraction"] == 0.75
    assert m["unlabelled_reasons"] == {"not_translated:Build": 2}
    assert [g["index"] for g in m["per_game"]] == [0, 1] and all(g["won"] for g in m["per_game"])
    shards = sorted(out.glob("g_*.npz"))
    assert len(shards) == 2 and all(oct(p.stat().st_mode & 0o777) == "0o600" for p in shards)
    assert oct(out.stat().st_mode & 0o777) == "0o700"
    text = (out / "manifest.json").read_text() + "".join(str(np.load(p)["meta"]) for p in shards)
    assert not any(g in text or g[:8] in text for g in GAME_IDS)
    data = hb.load_shards([str(out)])
    assert data.n == 6 and len(np.unique(data.game_keys())) == 2

    calls.clear()
    m2 = hrec.recover(recover_args(tmp_path, out), labeler_factory=RowLabeler, engine=object(), recover_game=run,
                      log=lambda *a, **k: None)
    assert calls == [] and m2["labelled"] == 6

    newest = tmp_path / "states" / GAME_IDS[1] / "1700000009999_ffffffff.bin"
    newest.write_bytes(b"new")
    m3 = hrec.recover(recover_args(tmp_path, out), labeler_factory=RowLabeler, engine=object(), recover_game=run,
                      log=lambda *a, **k: None)
    assert calls == [hrec.game_hash(GAME_IDS[1])] and m3["labelled"] == 7

    calls.clear()
    hrec.recover(recover_args(tmp_path, out, rebuild=True), labeler_factory=RowLabeler, engine=object(),
                 recover_game=run, log=lambda *a, **k: None)
    assert len(calls) == 2


def test_recover_refuses_out_inside_repo_but_outside_runs():
    with pytest.raises(SystemExit):
        hrec.parse_args(["--out", str(REPO_ROOT / "outputs" / "human")])


# --- training --------------------------------------------------------------------------------------------------------

class ToyAgent(nn.Module):
    """Logits = a linear map of each legal slot's features (the planted signal is feature 0)."""

    def __init__(self, obs_dim, feat_dim):
        super().__init__()
        self.slot = nn.Linear(feat_dim, 1)
        self.obs = nn.Linear(obs_dim, 1)
        with torch.no_grad():
            self.slot.weight.zero_()
            self.slot.bias.zero_()

    def get_action_distribution(self, x, legal_global_ids=None, legal_action_valid_mask=None,
                                legal_action_features=None):
        logits = self.slot(legal_action_features).squeeze(-1) + 0.0 * self.obs(x)
        return torch.distributions.Categorical(logits=logits.masked_fill(~legal_action_valid_mask, -1e8))

    def get_action_and_value(self, x, legal_global_ids=None, legal_action_valid_mask=None,
                             legal_action_features=None, selected_slot=None, return_distribution=False):
        d = self.get_action_distribution(x, legal_global_ids, legal_action_valid_mask, legal_action_features)
        return None, None, d.log_prob(selected_slot), d.entropy(), torch.zeros(len(x)), d


def planted_shards(folder, n=60, obs_dim=6, feat_dim=4):
    rng = np.random.default_rng(7)
    write_shard(folder / "h0000.npz", rng, n=n, obs_dim=obs_dim, feat_dim=feat_dim, games=tuple(range(1, 11)))
    d = dict(np.load(folder / "h0000.npz"))
    d["feats"][:, 0] = d["teacher"] * 1.0 + rng.normal(scale=0.1, size=len(d["teacher"]))
    np.savez_compressed(folder / "h0000.npz", **d)


def toy_checkpoint(tmp_path, obs_dim=6, feat_dim=4):
    src = tmp_path / "src" / "model_checkpoint_5.cleanrl_model"
    src.parent.mkdir()
    torch.save(ToyAgent(obs_dim, feat_dim).state_dict(), src)
    Path(str(src) + ".action_interface.json").write_text(json.dumps({"phase1_environment_version": "v_test",
                                                                    "resumed_from": {"global_step": 5}}))
    Path(str(src) + ".privileged_critic.pt").write_bytes(b"critic-bytes")
    return src


def test_train_reduces_held_out_loss_and_round_trips(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    planted_shards(data_dir)
    src = toy_checkpoint(tmp_path)

    def load(model_path, data_meta, device="cpu"):
        a = ToyAgent(6, 4)
        a.load_state_dict(torch.load(model_path, weights_only=True))
        return a

    monkeypatch.setattr(hb, "load_checkpoint", load)
    out = tmp_path / "ft"
    rep = hb.main(["train", "--data", str(data_dir), "--model", str(src), "--out", str(out), "--lr", "0.05",
                   "--epochs", "8", "--batch-size", "16", "--held-out", "0.3", "--kl-coef", "0.01",
                   "--weighting", "none"])
    assert rep["best_epoch"] > 0 and rep["best"]["bc"] < rep["start"]["bc"] - 0.05
    assert rep["best"]["top1"] >= rep["start"]["top1"]
    assert rep["games"]["held_out"] > 0 and rep["positions"]["train"] + rep["positions"]["held_out"] == 60
    dst = out / src.name
    side = json.loads(Path(str(dst) + ".action_interface.json").read_text())
    assert side["training_human_bc"]["best_epoch"] == rep["best_epoch"]
    assert side["resumed_from"]["checkpoint"] == str(src)
    assert Path(str(dst) + ".privileged_critic.pt").read_bytes() == b"critic-bytes"
    reloaded = load(dst, {})
    data = hb.load_shards([str(data_dir)])
    w = hb.elo_weights(data.elo, data.won, "none")
    again = hb.evaluate_rows(reloaded.eval(), None, data, np.flatnonzero(hb.split_games(data.game_keys(), 0.3)), w, 0.0)
    assert again["bc"] == pytest.approx(rep["best"]["bc"], abs=1e-4)


def test_kl_term_is_zero_at_start_and_grows():
    agent, ref = ToyAgent(3, 2), ToyAgent(3, 2)
    ref.load_state_dict(agent.state_dict())
    tb = SimpleNamespace(obs=torch.zeros(2, 3), ids=torch.zeros(2, 3, dtype=torch.long),
                         valid=torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool),
                         feats=torch.randn(2, 3, 2), teacher=torch.tensor([[1.0, 0, 0], [0, 0, 1.0]]),
                         weight=torch.ones(2), n=2)
    _, _, kl0, _ = hb.bc_objective(agent, ref, tb, 1.0)
    assert float(kl0.detach()) == pytest.approx(0.0, abs=1e-6)
    with torch.no_grad():
        agent.slot.weight.add_(1.0)
    _, _, kl1, _ = hb.bc_objective(agent, ref, tb, 1.0)
    assert float(kl1.detach()) > 1e-4


@pytest.mark.skipif(not COACH.exists(), reason="local checkpoint runs/init/coach_s11_1500k not present")
def test_real_checkpoint_fine_tune_round_trip(tmp_path):
    meta = json.loads(Path(str(COACH) + ".action_interface.json").read_text())
    rng = np.random.default_rng(11)
    data_dir = tmp_path / "d"
    data_dir.mkdir()
    write_shard(data_dir / "h0000.npz", rng, n=6, obs_dim=int(meta["observation_dim"]),
                feat_dim=int(meta["legal_action_feature_dim"]), version=meta["phase1_environment_version"],
                games=(1, 2, 3, 4, 5, 6))
    d = dict(np.load(data_dir / "h0000.npz"))
    d["obs"][:] = 0.0
    d["ids"][:] = 0
    np.savez_compressed(data_dir / "h0000.npz", **d)
    out = tmp_path / "ft"
    rep = hb.main(["train", "--data", str(data_dir), "--model", str(COACH), "--out", str(out), "--epochs", "1",
                   "--max-steps", "1", "--batch-size", "4", "--held-out", "0.5", "--lr", "1e-3", "--patience", "1"])
    dst = out / COACH.name
    assert dst.exists() and Path(str(dst) + ".action_interface.json").exists()
    assert Path(str(dst) + ".privileged_critic.pt").read_bytes() == Path(str(COACH) + ".privileged_critic.pt").read_bytes()
    agent = hb.load_checkpoint(dst, json.loads(Path(str(dst) + ".action_interface.json").read_text()))
    saved = torch.load(dst, weights_only=True)
    assert all(torch.equal(v, saved[k]) for k, v in agent.state_dict().items())
    assert rep["environment_version"] == meta["phase1_environment_version"]


# --- PPO auxiliary loss ----------------------------------------------------------------------------------------------

def test_ppo_human_bc_is_off_by_default(tmp_path):
    from py_rl.cleanrl.cleanrl import human_bc_aux
    from py_rl.cleanrl.cleanrl.ppo import Args

    args = Args()
    assert args.human_bc_data is None
    assert human_bc_aux.from_args(args, "cpu", None) is None
    args.human_bc_data, args.human_bc_coef = str(tmp_path), 0.0  # coef 0: off, the folder is never read
    assert human_bc_aux.from_args(args, "cpu", None) is None
    src = (REPO_ROOT / "py_rl/cleanrl/cleanrl/ppo_update.py").read_text()
    assert "if human_bc_now > 0.0:" in src and "human_bc.coef_at(rollout_step) if human_bc is not None" in src
    assert "human_bc=human_bc" in (REPO_ROOT / "py_rl/cleanrl/cleanrl/ppo.py").read_text()
    assert "human_bc=human_bc" in (REPO_ROOT / "py_rl/cleanrl/cleanrl/ppo_ragged.py").read_text()


def test_human_bc_aux_schedule_interface_and_loss(tmp_path):
    from py_rl.cleanrl.cleanrl import human_bc_aux
    from py_rl.cleanrl.cleanrl.ppo import Args

    planted_shards(tmp_path)
    args = Args()
    args.human_bc_data, args.human_bc_coef, args.human_bc_decay_steps, args.human_bc_batch = str(tmp_path), 0.1, 1000, 8
    aux = human_bc_aux.from_args(args, "cpu", {"phase1_environment_version": "v_test+polybots_r124_v1",
                                               "observation_dim": 6, "legal_action_feature_dim": 4,
                                               "max_legal_actions": 64})
    assert aux.coef_at(0) == pytest.approx(0.1) and aux.coef_at(500) == pytest.approx(0.05) and aux.coef_at(5000) == 0
    agent = ToyAgent(6, 4)
    loss = aux.loss(agent)
    loss.backward()
    assert torch.isfinite(loss) and agent.slot.weight.grad is not None and float(agent.slot.weight.grad.abs().sum()) > 0
    held = hb.split_games(aux.data.game_keys(), 0.2)
    assert not held[aux.rows].any()
    assert aux.metadata()["loss"] == human_bc_aux.HUMAN_BC_LOSS_VERSION
    for bad in ({"phase1_environment_version": "other"}, {"observation_dim": 7}, {"legal_action_feature_dim": 5}):
        with pytest.raises(RuntimeError):
            human_bc_aux.from_args(args, "cpu", bad)
