"""Self-contained depth viewer with isolated fixtures, no real blind answers."""

from pathlib import Path

import pytest

chess = pytest.importorskip("chess")


@pytest.fixture
def view(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import depthview16

    return depthview16


def prepared(view):
    # The display test stubs the retrograde proof. Its only fixture is a mate in one.
    white = chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
    scores = {}
    for name, b in zip(view.SETS, [white, white.mirror()], strict=True):
        key = b.parse_san("Qg7#" if b.turn else "Qg2#").uci()
        question = dict(fen=b.fen(), id=1, depth=7, uci=key)
        branch = {}
        for arm in view.ARMS:
            move = "</script>" if arm == "agent" else key
            branch[arm] = view.ladder14.grade([question], [move])
            if arm != "agent":
                branch[arm]["cost"] = dict(leaves=8, nodes=10, cpu_s=0.1)
        scores[name] = branch
    entry = dict(n=2, gains=0, losses=0, delta=0, lower95=0, noninferior=True)
    gate = dict(passed=True, deep_lower=0.0, paired=dict(v14=dict(all=entry, deepest=entry.copy())))
    return dict(scores=scores, gate=gate)


def proof(fen, d, table):
    b = chess.Board(fen)
    m = b.parse_san("Qg7#" if b.turn else "Qg2#")
    b.push(m)
    return [dict(fen=fen), dict(fen=b.fen(), uci=m.uci())]


def test_validation_and_inline_data(view, monkeypatch, tmp_path):
    import json

    report = prepared(view)
    monkeypatch.setattr(view, "line", proof)
    monkeypatch.setattr(view.ladder14, "solve", lambda: ({}, None))
    out = view._payload(report, {})
    assert list(out["cases"][0]["arms"]) == ["v14", "v15", "v16", "agent"]
    assert out["costs"]["ladder"]["v15"]["nodes"] == 10
    assert out["costs"]["ladder2"]["agent"]["cpu_s"] is None
    (tmp_path / "depth.json").write_text(json.dumps(report))
    html = view.render(tmp_path)
    assert html.count("</script>") == 1 and r"\u003c/script>" in html
    assert "TCFD 16" in html and "1,619" in html and 'id="primary"' in html
    assert "{{payload}}" not in html


def test_reject_falsified_summary_and_wrong_order(view, monkeypatch):
    monkeypatch.setattr(view, "line", proof)
    report = prepared(view)
    report["gate"]["paired"]["v14"]["deepest"]["gains"] = 1
    with pytest.raises(ValueError, match="primary"):
        view._payload(report, {})
    report = prepared(view)
    report["scores"]["ladder"]["v16"]["cases"][0]["id"] = 7
    with pytest.raises(ValueError, match="unpaired"):
        view._payload(report, {})
