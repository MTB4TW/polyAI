"""tools/league_backfill_elo.py (CHANGELOG 228): ratings for already-published pool snapshots from logged Elo."""
import json
import os

from py_rl.cleanrl.cleanrl.combat_metrics import read_snapshot_ratings, write_snapshot_rating
from tools import league_backfill_elo as B


def _snap(pool, stem, step=None):
    p = pool / f"{stem}.cleanrl_model"
    p.write_text("x")
    meta = {} if step is None else {"league_published": {"step": step}}
    (pool / f"{stem}.cleanrl_model.action_interface.json").write_text(json.dumps(meta))
    return str(p)


def _league(tmp_path):
    pool = tmp_path / "pool"
    pool.mkdir()
    _snap(pool, "main_250000")  # step from the name
    _snap(pool, "main_500000", 500000)
    _snap(pool, "main_900000", 900000)  # nothing logged near it
    _snap(pool, "mexp_c1", 300000)
    _snap(pool, "lexp_c1", 400000)  # no history for the league exploiter
    _snap(pool, "mexp_c2")  # no step
    (pool / "stray.cleanrl_model").write_text("x")  # not a role snapshot
    return pool


def test_nearest_within_tolerance():
    h = [(100, 1.0), (200, 2.0), (300, 3.0)]
    assert B.nearest(h, 240, 50) == (200, 2.0)
    assert B.nearest(h, 250, 50) == (200, 2.0)  # tie: the earlier
    assert B.nearest(h, 1000, 50) is None and B.nearest([], 5, 50) is None


def test_backfill_from_tensorboard_and_csv(tmp_path, capsys):
    from torch.utils.tensorboard import SummaryWriter

    pool = _league(tmp_path)
    run = tmp_path / "run_main"
    w = SummaryWriter(str(run))
    for step, v in [(240000, 1010.0), (260000, 1020.0), (495000, 1050.0)]:
        w.add_scalar("elo/estimate", v, step)
        w.add_scalar("elo/games_in_window", 1.0, step)
    w.close()
    w = SummaryWriter(str(run / "resumed"))  # a resume repeats a step: the later write wins
    w.add_scalar("elo/estimate", 1060.0, 495000)
    w.close()
    hist = tmp_path / "mexp.csv"
    hist.write_text("step,value\n290000,980\n310000,990\n")
    write_snapshot_rating(str(pool / "main_500000.cleanrl_model"), 1111.0)  # already rated: kept

    argv = ["--pool", str(pool), "--run", f"main={run}", "--history", f"main_exploiter={hist}", "--tolerance", "20000"]
    assert B.main(argv + ["--dry-run"]) == 0
    assert read_snapshot_ratings(str(pool)) == {"main_500000": 1111.0}  # dry run writes nothing
    assert "would main_250000" in capsys.readouterr().out
    assert B.main(argv) == 0
    r = read_snapshot_ratings(str(pool))
    assert r == {"main_250000": 1010.0, "main_500000": 1111.0, "mexp_c1": 980.0}
    rec = json.load(open(pool / "mexp_c1.elo.json"))
    assert rec["source"] == "backfill" and rec["step"] == 300000 and rec["logged_step"] == 290000
    assert B.main(argv + ["--overwrite"]) == 0
    assert read_snapshot_ratings(str(pool))["main_500000"] == 1060.0
    out = capsys.readouterr().out
    assert "main_900000" in out and "nothing logged within" in out and "no history for league_exploiter" in out
    assert "mexp_c2" in out and "no step" in out and "stray" not in out


def test_jsonl_history_and_bad_role(tmp_path):
    p = tmp_path / "h.jsonl"
    p.write_text('{"step": 10, "elo/estimate": 1001}\n{"global_step": 20, "value": 1002}\n\n')
    assert B.file_history(str(p), "elo/estimate") == [(10, 1001.0), (20, 1002.0)]
    import pytest
    with pytest.raises(SystemExit):
        B.main(["--pool", str(tmp_path), "--run", "nobody=/x"])
