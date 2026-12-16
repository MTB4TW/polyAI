"""The dashboard names the model that played each game: from each event's "model" field, or, for events logged
before that field existed, from the latest "bot_started" event at or before them. A game whose turns two models
played (a restart switched the checkpoint mid-game) is shown as "A → B" and has its own row in the record."""
import json

import pytest


def _write(tmp_path, events):
    log = tmp_path / "games.jsonl"
    log.write_text("".join(json.dumps(ev) + "\n" for ev in events))
    return log


def _game(gid, t0, opp, result=None, model=None, turns=2):
    evs = [{"time": f"{t0}:00", "game": gid, "event": "game_found", "opponent": opp, "opponent_tribe": "Bardur",
            "our_tribe": "Oumaji", "seat": 1}]
    evs += [{"time": f"{t0}:{10 + k:02d}", "game": gid, "event": "turn_done", "turn": k, "score": 100 * k,
             "opponent_score": 90 * k, "stars": 5, "cities": 1, "seconds": 1.0} for k in range(turns)]
    if result:
        evs.append({"time": f"{t0}:59", "game": gid, "event": "game_over", "result": result, "reason": "capital"})
    if model:
        for ev in evs:
            ev["model"] = model
    return evs


def test_model_timeline_attributes_legacy_events():
    rgb = pytest.importorskip("tools.real_game_bot")
    at = rgb._model_timeline([
        {"time": "2026-12-04T11:04:42", "event": "bot_started", "model": "s11 + f3"},
        {"time": "2026-12-03T22:20:04", "event": "bot_started", "model": "1m"},  # backfilled: out of file order
        {"time": "2026-12-03T23:44:00", "event": "bot_started", "model": "1m + f3"},
    ])
    assert at("2026-12-03T22:00:00") is None
    assert at("2026-12-03T22:20:04") == "1m"
    assert at("2026-12-04T05:00:00") == "1m + f3"
    assert at("2026-12-04T11:04:42") == "s11 + f3"
    assert at(None) is None


def test_dashboard_splits_games_by_model(tmp_path):
    rgb = pytest.importorskip("tools.real_game_bot")
    events = [{"time": "2026-12-03T22:20:04", "game": None, "event": "bot_started", "model": "allfeat_1m + f3"}]
    events += [{"time": "2026-12-03T22:20:04", "game": "eeeeeeee5", "event": "game_found", "opponent": "erin"},
               {"time": "2026-12-03T22:20:04", "game": "eeeeeeee5", "event": "game_over", "result": "loss"}]  # over before logging
    events += [{"time": "2026-12-03T22:30:00", "game": "ffffffff6", "event": "move", "label": "Move", "index": 3},
               {"time": "2026-12-03T22:40:00", "game": "ffffffff6", "event": "game_over", "result": "win"}]  # clocked: moves only
    events += _game("aaaaaaaa1", "2026-12-03T23:00", "alice", "win")             # legacy: no model field
    events += _game("bbbbbbbb2", "2026-12-03T23:10", "bob", "loss")
    mixed = _game("cccccccc3", "2026-12-04T10:00", "carol", None, turns=1)       # first turn on the old model
    events += mixed
    events.append({"time": "2026-12-04T11:04:42", "game": None, "event": "bot_started",
                   "model": "coach_s11_1500k + f3"})
    events.append({"time": "2026-12-04T11:05:10", "game": "cccccccc3", "event": "turn_done", "turn": 1,
                   "model": "coach_s11_1500k + f3", "score": 1, "opponent_score": 1})
    events += _game("dddddddd4", "2026-12-04T11:20", "dave", "win", model="coach_s11_1500k + f3")
    out = tmp_path / "dashboard.html"
    rgb.write_dashboard(_write(tmp_path, events), out)
    page = out.read_text()
    record = page.split("Record by model", 1)[1].split("</table>", 1)[0]
    rows = {r.split("</td>", 1)[0]: r for r in record.split("<tr>")[2:]}

    def row(model):
        hit = [r for k, r in rows.items()
               if k.split("</i>", 1)[-1].replace(" <span class=muted>(playing now)</span>", "") == model]
        assert len(hit) == 1, (model, list(rows))
        return [c.split(">", 1)[-1] for c in hit[0].split("<td")[2:]]

    old = row("allfeat_1m + f3")
    assert old[0].startswith("3") and old[1].startswith("2") and old[2].startswith("1")  # 3 games, 2 wins, 1 loss
    none = row("no bot moves logged")
    assert none[0].startswith("1") and none[2].startswith("1")
    assert 'var(--m0)"></i>no bot moves logged' in page  # gray, not a model's color
    new = row("coach_s11_1500k + f3")
    assert new[0].startswith("1") and new[1].startswith("1") and new[4].startswith("100%")
    both = row("allfeat_1m + f3 → coach_s11_1500k + f3")
    assert both[0].startswith("1") and both[3].startswith("1")  # one game, still in progress
    assert "(playing now)" in rows[[k for k in rows if "coach_s11_1500k + f3 <span" in k][0]]
    assert "model playing now" in page and page.count("coach_s11_1500k + f3") >= 4
    assert "<th>Model</th>" in page


def test_record_writes_the_model_on_every_event(tmp_path):
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = rgb.RealGameBot.__new__(rgb.RealGameBot)
    bot.log_path, bot.model_label = tmp_path / "games.jsonl", "coach_s11_1500k + f3"
    bot._record("g1", "client_status", {"status": "waiting"})
    ev = json.loads(bot.log_path.read_text())
    assert ev["model"] == "coach_s11_1500k + f3" and ev["game"] == "g1"
    assert rgb.model_label(rgb.Path("runs/play/allfeat_1m/model_checkpoint_1000000.cleanrl_model"), False) == "allfeat_1m"


def test_dry_run_start_and_events_credit_no_model(tmp_path):
    rgb = pytest.importorskip("tools.real_game_bot")
    events = [{"time": "2026-12-04T11:00:00", "game": None, "event": "bot_started", "model": "real + f3"}]
    events += _game("aaaaaaaa1", "2026-12-04T11:10", "alice", None, model="real + f3", turns=1)
    events.append({"time": "2026-12-04T11:20:00", "game": None, "event": "bot_started", "model": "new + f3",
                   "dry_run": True})
    events.append({"time": "2026-12-04T11:21:00", "game": "aaaaaaaa1", "event": "turn_done", "turn": 1,
                   "model": "new + f3", "dry_run": True})
    out = tmp_path / "dashboard.html"
    rgb.write_dashboard(_write(tmp_path, events), out)
    page = out.read_text()
    assert "new + f3" not in page
    assert rgb._model_timeline(events)("9999") == "real + f3"
    bot = rgb.RealGameBot.__new__(rgb.RealGameBot)
    bot.log_path, bot.model_label, bot.dry_run = tmp_path / "dry.jsonl", "new + f3", True
    bot._record("g", "turn_done", {"turn": 3})
    assert json.loads(bot.log_path.read_text())["dry_run"] is True


def test_elo_line_breaks_when_a_model_comes_back_and_labels_are_escaped():
    rgb = pytest.importorskip("tools.real_game_bot")
    svg = rgb._svg_lines({"a&b<i>": ("var(--m1)", [(0, 1000), (1, 1010), None, (3, 1030), (4, 1040)]),
                          "other": ("var(--m2)", [(1, 1010), (2, 1020), (3, 1030)])}, zero=False)
    assert svg.count("<polyline") == 3  # a's two runs are not bridged across the other model's games
    assert "a&b<i>" not in svg and "a&amp;b&lt;i&gt;" in svg
