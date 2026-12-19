"""The 11 UI shares the local transport, with an isolated private workspace per server."""

import json
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

import pytest


class Stub:
    def __init__(self):
        self.history = []

    def respond(self, text):
        self.history.append(text)
        return {
            "status": "ok",
            "reply": " ".join(self.history),
            "usage": {"calls": 0, "tokens": 34},
            "trace": [
                {"tool": "compose", "detail": text, "composed": True, "internal": "hidden"},
                {"tool": "simulate", "detail": "核對預期步驟", "plan": ["hidden"]},
            ],
            "sources": ["docs/demo.txt"],
        }

    def reset(self):
        self.history.clear()


@pytest.fixture
def web(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import serve11

    return serve11


@pytest.fixture
def server(web):
    with web.make_server(None, 0, factory=Stub, max_calls=1) as srv:
        assert srv.server_address[0] == "127.0.0.1"
        thread = Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield srv
        finally:
            srv.shutdown()
            thread.join(timeout=3)


def fetch(server, path, data=None, origin=None):
    conn = HTTPConnection(*server.server_address, timeout=5)
    try:
        if data is None:
            conn.request("GET", path)
        else:
            headers = {
                "Origin": origin or f"http://127.0.0.1:{server.server_port}",
                "Content-Type": "application/json",
            }
            conn.request("POST", path, json.dumps(data), headers)
        response = conn.getresponse()
        return response.status, response.headers, response.read().decode()
    finally:
        conn.close()


def test_one_client_and_only_static_demonstrations(server):
    code, headers, page = fetch(server, "/")
    assert code == 200 and headers["Cache-Control"] == "no-store"
    assert "TCFD 11" in page and "TCFD 10" not in page and "TCFD 09" not in page
    assert "{{" not in page and "innerHTML" not in page and "技能組合" in page
    assert page.count('id="welcome"') == page.count("function submit(reset)") == 1
    assert "平分給 3 人" in page and "列出技能" in page
    nonce = headers["Content-Security-Policy"].split("script-src 'nonce-")[1].split("'")[0]
    assert page.count(f'nonce="{nonce}"') == 2 and nonce not in fetch(server, "/")[2]
    info = json.loads(fetch(server, "/api/status")[2])
    assert not info["online"] and info["max_calls"] == 1
    assert not server.sessions


def test_public_composition_trace_and_fresh_dialogue(server):
    text = "<svg onload=alert(1)>"
    turn = json.loads(fetch(server, "/api/chat", {"text": text})[2])
    assert turn["trace"] == [
        {"tool": "compose", "detail": text},
        {"tool": "simulate", "detail": "核對預期步驟"},
    ]
    assert turn["usage"] == {"calls": 0} and "hidden" not in str(turn)
    key = dict(session=turn["session"])
    second = dict(text="查資料")
    assert json.loads(fetch(server, "/api/chat", second | key)[2])["reply"] == text + " 查資料"
    assert json.loads(fetch(server, "/api/chat", second)[2])["reply"] == "查資料"
    assert fetch(server, "/api/reset", key)[0] == 200
    assert fetch(server, "/api/chat", second | key)[0] == 410


def test_no_permission_overrides_or_file_routes(server):
    for path in ["/chat11.html", "/files/bill.txt", "/skills.sqlite3"]:
        assert fetch(server, path)[0] == 404
    for key in ("root", "online", "max_calls", "tool"):
        assert fetch(server, "/api/chat", {"text": "測試", key: True})[0] == 400
    assert fetch(server, "/api/chat", {"text": "測試"}, origin="https://other.invalid")[0] == 403
    assert not server.sessions


def test_server_uses_11_private_agent(web, tmp_path, monkeypatch):
    from benchmarks.tcfd import agent11

    calls = []

    def fake(model, root, **settings):
        calls.append((model, root, settings))
        return Stub()

    monkeypatch.setattr(agent11, "Agent11", fake)
    with web.make_server(None, 0, root=tmp_path, online=True, seed=32, max_calls=0) as app:
        assert not calls
        assert app.turn(dict(text="列出技能"))[0] == 200
    assert calls == [(None, tmp_path, dict(seed=32, online=True, max_calls=0))]
