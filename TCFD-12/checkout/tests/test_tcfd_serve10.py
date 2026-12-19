"""Regression tests for 10's bounded, single-user HTTP interface."""

import json
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

import pytest


class Stub:
    def __init__(self):
        self.turns = 0

    def respond(self, text):
        self.turns += 1
        return {
            "status": "ok",
            "reply": str(self.turns),
            "usage": {"calls": 0, "prompt": "hidden"},
            "trace": [
                {"tool": kind, "detail": text, "internal": "hidden"}
                for kind in ("memory", "skill", "reflect", "budget")
            ],
            "sources": ["docs/price.txt"],
        }

    def reset(self):
        self.turns = 0


@pytest.fixture
def web(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import serve10

    return serve10


@pytest.fixture
def local(web):
    with web.make_server(None, 0, factory=Stub, max_calls=1) as srv:
        assert srv.server_address[0] == "127.0.0.1"
        thread = Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield srv
        finally:
            srv.shutdown()
            thread.join(timeout=3)


def request(server, path, data=None, origin=None):
    connection = HTTPConnection(*server.server_address, timeout=5)
    headers = {"Content-Type": "application/json"}
    try:
        if data is None:
            connection.request("GET", path)
        else:
            headers["Origin"] = origin or f"http://127.0.0.1:{server.server_port}"
            connection.request("POST", path, json.dumps(data), headers)
        reply = connection.getresponse()
        body = reply.read().decode()
        return reply.status, reply.headers, body
    finally:
        connection.close()


def test_shell_is_self_contained_and_has_per_request_nonce(local):
    status, meta, html = request(local, "/")
    assert status == 200 and meta["Cache-Control"] == "no-store"
    assert "TCFD 10" in html and "TCFD 09" not in html
    assert "朝霧茶" in html and "列出技能" in html and "模型預算" in html
    assert "innerHTML" not in html and "document.createTextNode" in html
    assert "{{" not in html and html.count('id="text"') == 1
    assert html.count("function submit(reset)") == 1
    nonce = meta["Content-Security-Policy"].split("script-src 'nonce-")[1].split("'")[0]
    assert html.count(f'nonce="{nonce}"') == 2
    assert nonce not in request(local, "/")[2]
    assert json.loads(request(local, "/api/status")[2])["max_calls"] == 1
    for path in ["/chat10.html", "/files/bill.txt", "/experience.sqlite3"]:
        assert request(local, path)[0] == 404


def test_projection_and_reset(local):
    payload = dict(text="<script>alert(1)</script>")
    result = json.loads(request(local, "/api/chat", payload)[2])
    assert result["usage"] == {"calls": 0}
    assert result["trace"] == [
        dict(tool=kind, detail=payload["text"]) for kind in ("memory", "skill", "reflect", "budget")
    ]
    key = {"session": result["session"]}
    assert json.loads(request(local, "/api/chat", payload | key)[2])["reply"] == "2"
    assert json.loads(request(local, "/api/chat", payload)[2])["reply"] == "1"
    assert request(local, "/api/reset", key)[0] == 200
    assert request(local, "/api/chat", payload | key)[0] == 410


def test_browser_cannot_change_budget_or_permissions(local):
    payload = dict(text="查文件")
    for key in ("root", "online", "max_calls", "tool"):
        assert request(local, "/api/chat", payload | {key: 2})[0] == 400
    assert request(local, "/api/chat", payload, origin="http://example.com")[0] == 403
    assert not local.sessions


@pytest.mark.parametrize("value", [3, -1, 1.0, False, "1"])
def test_invalid_operator_budget(web, value):
    with pytest.raises(ValueError):
        web.make_server(None, 0, factory=Stub, max_calls=value)


def test_factory_receives_local_settings_only(web, monkeypatch, tmp_path):
    from benchmarks.tcfd import agent10

    calls = []

    def fake(model, root, **options):
        calls.append((model, root, options))
        return Stub()

    monkeypatch.setattr(agent10, "Agent10", fake)
    with web.make_server(None, 0, root=tmp_path, seed=32, online=True, max_calls=0) as srv:
        assert srv.turn(dict(text="列出技能"))[0] == 200
    assert calls == [(None, tmp_path, dict(seed=32, online=True, max_calls=0))]
