"""Spectator tests exercise the offline export and the live HTTP surface."""

import hashlib
import http.client
import json
import threading

import pytest

chess = pytest.importorskip("chess")
w = pytest.importorskip("benchmarks.tcfd.watch12")


@pytest.fixture(autouse=True)
def prevent_network(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("attempted API request from the viewer")

    monkeypatch.setattr(w.arena12.grok12, "_exchange", reject)
    monkeypatch.setattr(w, "first_move", lambda: ("e2e3", 400))
    monkeypatch.setenv("XAI_API_KEY", "secret-to-test")


def local(folder, moves=("e2e3",)):
    folder.mkdir(exist_ok=True)
    data = dict(
        version=1,
        state="thinking",
        cap=0,
        model=None,
        requests=[],
        updated=1.0,
        reason=None,
        moves=[dict(uci=m, seconds=0.4, leaves=45) for m in moves],
    )
    w.arena12.write(folder / "match.json", json.dumps(data))


def test_read_only_does_not_disclose_key_or_dispatch(tmp_path):
    with w.server(tmp_path, port=0) as listener:
        worker = threading.Thread(target=listener.serve_forever, daemon=True)
        worker.start()
        try:
            for method, path, expected in [
                ("GET", "/", 200),
                ("GET", "/state", 200),
                ("GET", "/match.json", 404),
                ("POST", "/state", 501),
                ("GET", "/../game.pgn", 404),
            ]:
                conn = http.client.HTTPConnection("127.0.0.1", listener.server_port, timeout=5)
                conn.request(method, path)
                response = conn.getresponse()
                raw = response.read()
                assert response.status == expected and b"secret-to-test" not in raw
                if expected == 200:
                    assert response.headers["Cache-Control"] == "no-store"
                    assert "connect-src 'self'" in response.headers["Content-Security-Policy"]
                    if path == "/state":
                        match = json.loads(raw)["match"]
                        assert match["calls"] == 0 and match["state"] == "waiting"
                        assert match["frames"][1]["san"] == "e3"
                conn.close()
        finally:
            listener.shutdown()
            worker.join()
    assert not list(tmp_path.iterdir())


def test_two_independent_games_and_atomic_updates(tmp_path):
    demo = tmp_path / "demo"
    local(demo)
    assert w.snapshot(demo)["match"] is None
    local(demo, ("e2e3", "e7e5"))
    both = w.snapshot(tmp_path, demo)
    assert both["match"]["frames"][-1]["san"] == "e3"
    assert both["demo"]["frames"][-1]["san"] == "e5"
    assert both["demo"]["model"] is None
    data = dict(
        version=1,
        state="paused",
        model="grok-test",
        reason="network",
        updated=123.0,
        moves=[dict(uci=m, seconds=1.0, leaves=None) for m in ["e2e3", "a7a6", "d1f3"]],
        cap=8,
        requests=[dict(ply=2, status="ok"), dict(ply=4, status="network")],
    )
    (tmp_path / "match.json").write_text(json.dumps(data))
    updated = w.snapshot(tmp_path, demo)
    assert updated["match"]["calls"] == 2
    assert updated["match"]["frames"][-1]["san"] == "Qf3"
    assert updated["demo"] == both["demo"]
    with pytest.raises(ValueError, match="local"):
        w.snapshot(tmp_path / "other", tmp_path)


def test_only_matched_review_is_presented_and_does_not_replace_history(tmp_path):
    local(tmp_path)
    before = w.game(tmp_path)
    row = dict(
        uci="e2e3",
        alternative="e4",
        actual_cp=-20,
        alternative_cp=5,
        loss_cp=25,
        branches={"actual": {"pv": ["e2e3", "d7d5"]}, "alternative": {"pv": ["e2e4", "e7e5"]}},
    )
    report = dict(pgn_sha256="wrong", summary={}, engine="test", rows=[row])
    w.arena12.write(tmp_path / "judge.json", json.dumps(report))
    assert w.game(tmp_path)["summary"] is None
    report["pgn_sha256"] = hashlib.sha256(before["pgn"].encode()).hexdigest()
    w.arena12.write(tmp_path / "judge.json", json.dumps(report))
    after = w.game(tmp_path)
    assert after["pgn"] == before["pgn"]
    frame = after["frames"][-1]
    assert frame["pv"] == ["d5"] and frame["alt"]["pv"] == ["e5"]
    assert frame["fen"] != frame["alt"]["fen"]


def test_offline_snapshot_and_mission_are_public_projections(tmp_path):
    target = tmp_path / "offline.html"
    demo = tmp_path / "demo"
    local(demo)
    status = tmp_path / "mission.json"
    data = dict(
        format="tcfd12-dialogue-v1",
        clock="wall",
        minutes=3,
        state="running",
        current={
            "auto": dict(
                losses=0,
                at_risk=2,
                violations=0,
                decisions=3,
                reads=1,
                opportunities=3,
                private="hide-me",
            )
        },
        updated_utc_s=1,
        gaps=[],
    )
    status.write_text(json.dumps(data))
    assert w.snapshot(tmp_path, demo, status)["mission"]["views"]["auto"] == [
        [0, 2],
        [0, 3],
        [1, 3],
    ]
    w.main(
        [
            "--dir",
            str(tmp_path),
            "--demo",
            str(demo),
            "--mission",
            str(status),
            "--export",
            str(target),
        ]
    )
    payload = target.read_text(encoding="utf-8")
    assert "hide-me" not in payload and "secret-to-test" not in payload
    assert "const offline={" in payload and "{{" not in payload
    assert "</script>" not in w._inline({"label": "</script>"})


def test_agent_is_a_separate_live_match_without_external_requests(tmp_path):
    demo = tmp_path / "demo"
    local(demo)
    local(tmp_path, ())
    path = tmp_path / "match.json"
    data = json.loads(path.read_text())
    data.update(opponent="agent", state="ready")
    w.arena12.write(path, json.dumps(data))
    first = w.snapshot(tmp_path, demo)
    assert first["match"]["opponent"] == "agent"
    assert first["match"]["state"] == "ready" and len(first["match"]["frames"]) == 1
    assert first["demo"]["opponent"] != "agent"
    data.update(state="thinking", moves=[dict(uci="e2e3", seconds=0.05, leaves=400)])
    w.arena12.write(path, json.dumps(data))
    after = w.snapshot(tmp_path, demo)
    assert after["match"]["calls"] == 0
    assert after["match"]["model"] is None
    assert after["match"]["frames"][-1]["san"] == "e3"
    assert after["demo"] == first["demo"]
    with pytest.raises(ValueError, match="local"):
        w.snapshot(tmp_path, tmp_path)
