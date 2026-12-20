"""Exercise the viewer only with a handcrafted mate in one, never the blind cases."""

import json
from pathlib import Path

import pytest

chess = pytest.importorskip("chess")


@pytest.fixture
def view(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import depthview15

    return depthview15


def fixture(view):
    table = {}
    report = dict(gate=dict(passed=True, deep_lower=0.125), scores={})
    white = chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
    for group, board in zip(view.SETS, (white, white.mirror()), strict=True):
        move = board.parse_san("Qg7#" if board.turn else "Qg2#")
        canonical = view.ladder14.canonical
        first = canonical(*view.ladder14.triple_for(board))
        child = board.copy()
        child.push(move)
        last = canonical(
            child.king(board.turn), chess.lsb(child.queens), child.king(not board.turn)
        )
        table[first, True] = 1
        table[last, False] = 0
        case = dict(id=1, fen=board.fen(), depth=1, uci=move.uci())
        scores = {}
        for key in view.ARMS:
            answer = move.uci() if key != "agent" else "</script>"
            grade = view.ladder14.grade([case], [answer])
            if key != "agent":
                grade["cost"] = dict(leaves=1, nodes=2, cpu_s=0.0)
            scores[key] = grade
        report["scores"][group] = scores
    return report, table


def test_replay_pairing_and_unavailable_cost(view):
    report, table = fixture(view)
    payload = view._payload(report, table)
    first, second = payload["cases"]
    assert first["line"][-1]["san"] == "Qg7#" and second["line"][-1]["san"] == "Qg2#"
    assert all(chess.Board(c["line"][-1]["fen"]).is_checkmate() for c in (first, second))
    assert list(first["arms"]) == ["v14", "matched", "v15", "agent"]
    assert not first["arms"]["agent"]["legal"] and first["arms"]["v15"]["ok"]
    assert payload["costs"]["ladder"]["agent"]["cpu_s"] is None
    assert payload["costs"]["ladder"]["matched"]["cpu_s"] == 0


@pytest.mark.parametrize(
    "field,value", [("id", 3), ("correct", False), ("legal", False), ("depth", 3)]
)
def test_reject_inconsistent_grade(view, field, value):
    report, table = fixture(view)
    report["scores"]["ladder"]["matched"]["cases"][0][field] = value
    with pytest.raises(ValueError):
        view._payload(report, table)


def test_cost_and_report_checks(view):
    report, table = fixture(view)
    report["scores"]["ladder"]["v14"]["cost"]["leaves"] = -1
    with pytest.raises(ValueError, match="cost"):
        view._payload(report, table)
    del report["scores"]["ladder"]
    with pytest.raises(ValueError, match="both"):
        view._payload(report, table)


def test_inline_and_self_contained(view, tmp_path, monkeypatch):
    report, table = fixture(view)
    (tmp_path / "depth.json").write_text(json.dumps(report))
    monkeypatch.setattr(view.ladder14, "solve", lambda: (table, None))
    html = view.render(tmp_path)
    assert html.count("</script>") == 1 and r"\u003c/script>" in html
    assert "{{payload}}" not in html
    assert 'id="chart"' in html and "1,619" in html and "3,239" in html
    assert "Codex 子代理" in html and "TCFD 15" in html
