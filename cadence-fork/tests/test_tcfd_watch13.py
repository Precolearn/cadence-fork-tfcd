"""Offline editor and scoreboard checks for the TCFD 13 series viewer."""

import json

import pytest

chess = pytest.importorskip("chess")
w = pytest.importorskip("benchmarks.tcfd.watch13")


def ledger(folder, n, moves=("e2e3",), opponent="agent", white=None):
    path = folder / f"game{n}"
    path.mkdir(exist_ok=True)
    data = dict(
        version=1,
        opponent=opponent,
        white=white or w.SCHEDULE[n - 1],
        state="thinking",
        cap=0,
        model=None,
        requests=[],
        updated=1,
        reason=None,
        moves=[
            dict(uci=m, seconds=0.12, leaves=55, depth=4, hits=3, private="omit") for m in moves
        ],
    )
    w.arena12.write(path / "match.json", json.dumps(data))


def test_series_in_schedule_order_and_atomic_updates(tmp_path):
    assert w.snapshot(tmp_path)["games"] == []
    ledger(tmp_path, 2)
    ledger(tmp_path, 1, ("e2e3", "e7e5"))
    before = w.snapshot(tmp_path)
    assert [g["round"] for g in before["games"]] == [1, 2]
    assert [g["white"] for g in before["games"]] == ["TCFD 12", "TCFD 13"]
    assert '[White "TCFD 13"]' in before["games"][1]["pgn"]
    f = before["games"][1]["frames"][-1]
    assert (f["leaves"], f["depth"], f["hits"]) == (55, 4, 3)
    assert "private" not in f
    ledger(tmp_path, 2, ("e2e3", "a7a6"))
    after = w.snapshot(tmp_path)
    assert after["games"][0] == before["games"][0]
    assert after["games"][1]["frames"][-1]["san"] == "a6"


@pytest.mark.parametrize("options", [dict(opponent=None), dict(white="TCFD 12")])
def test_reject_wrong_players(tmp_path, options):
    ledger(tmp_path, 2, **options)
    with pytest.raises(ValueError):
        w.snapshot(tmp_path)


def test_series_export_uses_only_public_fields(tmp_path, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "secret-not-needed")
    for n in (1, 2, 3, 4):
        ledger(tmp_path, n)
    target = tmp_path / "export.html"
    w.main(["--dir", str(tmp_path), "--export", str(target)])
    doc = target.read_text("utf-8")
    assert "secret-not-needed" not in doc and "Grok" not in doc and "xAI" not in doc
    assert "const offline={" in doc and "{{" not in doc
    assert '"round":4' in doc and '"schedule":["TCFD 12","TCFD 13","TCFD 13","TCFD 12"]' in doc
