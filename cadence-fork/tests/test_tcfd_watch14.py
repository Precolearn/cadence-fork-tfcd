"""The 20-board viewer projects immutable ledgers without running a player."""

import hashlib
import json

import pytest

pytest.importorskip("chess")
a = pytest.importorskip("benchmarks.tcfd.arena14")
w = pytest.importorskip("benchmarks.tcfd.watch14")


def finish(tmp_path):
    data, board = a.load(tmp_path / "game1")
    a._append(
        data,
        board,
        board.parse_san("Ba4"),
        "tcfd",
        1,
        123.0,
        seconds=0.3,
        leaves=400,
        depth=4,
        hits=7,
        cpu_s=0.26,
        private="omit",
    )
    data["resignation"] = True
    a._publish(tmp_path, data, board, "over")
    return data


def test_paired_games_and_focused_poll(tmp_path, monkeypatch):
    assert not w.snapshot(tmp_path)["games"]
    a.prepare(tmp_path)
    state = w.snapshot(tmp_path, focus=2)
    assert [g["id"] for g in state["games"]] == list(a.IDS)
    first, second = state["games"][:2]
    assert first["opening"] == second["opening"]
    assert first["white"] == second["black"] == "TCFD 14"
    assert "frames" not in first and "pgn" not in first
    assert all(f["actor"] == "opening" for f in second["frames"][1:])
    finish(tmp_path)
    read = w._read
    calls = []

    def count(path):
        calls.append(path)
        return read(path)

    monkeypatch.setattr(w, "_read", count)
    update = w.snapshot(tmp_path, focus=1)
    assert calls == [tmp_path / "game1"]
    first = update["games"][0]
    assert first["result"] == "1-0" and first["end"] == "resignation"
    assert first["ply"] == first["opening_plies"] + 1
    frame = first["frames"][-1]
    assert (frame["depth"], frame["hits"], frame["leaves"]) == (4, 7, 400)
    assert frame["cpu_s"] == 0.26 and frame["joules"] is None
    assert "private" not in frame


def test_optional_judge_only_on_matching_pgn(tmp_path):
    a.prepare(tmp_path)
    data = finish(tmp_path)
    first = w.snapshot(tmp_path)["games"][0]
    path = tmp_path / "game1" / "judge.json"
    rows = [dict(uci=row["uci"], alternative=None) for row in data["moves"]]
    rows[-1].update(alternative="Bxc6", actual_cp=10, alternative_cp=14, loss_cp=4)
    scores = dict(planning=[0, 0], memory=[0, 0], recovery=[0, 0], counterfactual=[1, 1])
    report = dict(
        pgn_sha256="stale", rows=rows, engine="test", summary=dict(white=scores, black=scores)
    )
    a._write(path, report)
    assert w.snapshot(tmp_path)["games"][0] == first
    report["pgn_sha256"] = hashlib.sha256(first["pgn"].encode()).hexdigest()
    a._write(path, report)
    reviewed = w.snapshot(tmp_path)["games"][0]
    assert reviewed["summary"]["white"]["counterfactual"] == [1, 1]
    assert "alt" not in reviewed["frames"][1]
    assert reviewed["frames"][-1]["alt"]["uci"] == "b5c6"
    assert reviewed["frames"][-1]["fen"] == first["frames"][-1]["fen"]
    rows[-1]["alternative"] = "invalid"
    a._write(path, report)
    assert w.snapshot(tmp_path)["games"][0] == first


def test_corrupt_board_isolated_but_not_exported(tmp_path):
    a.prepare(tmp_path)
    data, _ = a.load(tmp_path / "game18")
    data["moves"][0]["actor"] = "agent"
    a._write(tmp_path / "game18" / "match.json", data)
    state = w.snapshot(tmp_path)
    assert state["unavailable"] == [18] and len(state["games"]) == 19
    with pytest.raises(SystemExit):
        w.main(["--dir", str(tmp_path), "--export", str(tmp_path / "bad.html")])


def test_export_has_all_games_and_independent_mission(tmp_path):
    a.prepare(tmp_path)
    mission = tmp_path / "status-mission.json"
    row = dict(
        losses=1, at_risk=4, violations=2, decisions=12, reads=3, opportunities=12, secret="omitted"
    )
    mission.write_text(
        json.dumps(
            dict(
                format="tcfd12-dialogue-v1",
                clock="wall",
                state="running",
                minutes=12,
                gaps=[],
                updated_utc_s=1,
                current={k: row for k in ("auto", "recent", "anchored", "dense")},
            )
        )
    )
    assert w.snapshot(tmp_path, mission)["mission"]["views"]["auto"] == [[1, 4], [2, 12], [3, 12]]
    output = tmp_path / "offline.html"
    w.main(["--dir", str(tmp_path), "--mission", str(mission), "--export", str(output)])
    doc = output.read_text("utf-8")
    assert "const offline={" in doc and "{{" not in doc and "omitted" not in doc
    assert doc.count('"frames":') == 20 and '"id":20' in doc
    assert w.ROUTE.fullmatch("/state?game=20")
    assert not w.ROUTE.fullmatch("/state?game=21")
