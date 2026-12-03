import json

from tools import mission_health_diag as hd

W = {"type": "WARRIOR", "hp": 10, "maxHp": 10, "cost": 2}
K = {"type": "KNIGHT", "hp": 10, "maxHp": 10, "cost": 8}


def test_classify_attack_kill_and_losing_trade():
    c = hd.classify_attack(W, dict(W, hp=3), 4, 0, hd.PREVIEW_KILLS)
    assert c["kill"] and not c["losing"] and c["cw_dealt"] == 0.6
    # a knight scratches a warrior and takes heavy retaliation: losing in cost-weighted HP
    c = hd.classify_attack(K, W, 2, 5, hd.PREVIEW_RETALIATION)
    assert c["losing"] and c["cw_taken"] == 4.0 and c["cw_dealt"] == 0.4
    c = hd.classify_attack(W, K, 5, 9, hd.PREVIEW_RETALIATION | hd.PREVIEW_ATTACKER_DIES)
    assert c["dies"] and c["losing"] and c["cw_taken"] == 2.0
    # no retaliation flag: what the preview says it takes does not count
    assert hd.classify_attack(W, W, 4, 3, 0)["cw_taken"] == 0


def _game(seed, seat, outcome, take_kill):
    ev = [{"e": "army", "t": 6, "us": {"n": 2, "cost": 4, "hpv": 3.0}, "them": {"n": 1, "cost": 2, "hpv": 2.0}},
          {"e": "plan", "t": 6, "r": 0, "chosen_k": 0 if take_kill else 1,
           "cands": [[0, 0.5, 1, 1], [1, 0.6, 0, 0]]},
          {"e": "dec", "side": "us", "t": 6, "kind": "Move", "kt": [17, 20], "skt": [17]}]
    if take_kill:
        ev.append({"e": "dec", "side": "us", "t": 6, "kind": "Attack", "src": 16, "dst": 17,
                   "att": W, "def": dict(W, hp=2), "pv": [4, 0, hd.PREVIEW_KILLS]})
    ev += [{"e": "heur", "t": 6}, {"e": "dec", "side": "us", "t": 6, "kind": "EndTurn"},
           {"e": "dec", "side": "them", "t": 6, "kind": "Attack", "src": 30, "dst": 31,
            "att": K, "def": W, "pv": [10, 0, hd.PREVIEW_KILLS]},
           {"e": "end", "seed": seed, "seat": seat, "outcome": outcome}]
    return ev


def test_game_metrics_and_paired(tmp_path):
    m = hd.game_metrics(_game(1, 1, "win", True))
    assert m["kill_opps"] == 2 and m["kill_opps_taken"] == 1 and m["safe_kill_opps_taken"] == 1
    assert m["turns_kill_missed"] == 0 and m["kills_ours"] == 1 and m["units_lost"] == 1
    assert m["plan_chosen_kills"] == 1 and m["army_diff_t6"] == 1.0 and m["real_heuristic_moves"] == 1
    m = hd.game_metrics(_game(1, 1, "loss", False))
    assert m["turns_kill_missed"] == 1 and m["plan_score_problem"] == 1 and m["win"] == 0
    for name, take in (("a", True), ("b", False)):
        d = tmp_path / name
        d.mkdir()
        for seed in (1, 2):
            rows = _game(seed, 1, "win" if take else "loss", take)
            (d / f"health_s{seed}_seat1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    a, b = hd.load_traces(tmp_path / "a"), hd.load_traces(tmp_path / "b")
    s = hd.summarize(a)
    assert s["games"] == 2 and s["kill_opps_taken_rate"] == 0.5 and s["kill_ratio"] == 1.0
    p = hd.paired(a, b)
    assert p["pairs"] == 2 and p["win"]["diff"] == 1.0 and p["kills_ours"]["diff"] == 1.0
