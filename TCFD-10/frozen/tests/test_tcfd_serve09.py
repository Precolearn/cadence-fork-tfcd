"""Private 09 chat and file sandbox share no browser-provided options or paths."""

import json
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import pytest


class Stub:
    def __init__(self):
        self.history = []

    def respond(self, text):
        self.history.append(text)
        return {
            "status": "ok",
            "reply": " ".join(self.history),
            "trace": [{"tool": "memory", "detail": "重用記錄", "private": 1}],
            "sources": ["docs/report.txt"],
            "usage": {"calls": 0, "prompt": "hidden"},
            "evidence": ["private"],
        }

    def reset(self):
        self.history.clear()


@pytest.fixture
def web(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import serve09

    return serve09


@pytest.fixture
def server(web):
    with web.make_server(SimpleNamespace(name="試用模型"), 0, factory=Stub) as app:
        assert app.server_address[0] == "127.0.0.1"
        thread = Thread(target=app.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield app
        finally:
            app.shutdown()
            thread.join(timeout=3)


def request(app, data=None, path="/api/chat", **headers):
    host = f"127.0.0.1:{app.server_port}"
    default = {"Host": host, "Origin": f"http://{host}", "Content-Type": "application/json"}
    headers = {k: v for k, v in (default | headers).items() if v is not None}
    conn = HTTPConnection(*app.server_address, timeout=5)
    try:
        body = json.dumps(data).encode() if data is not None else None
        conn.request("POST" if body else "GET", path, body, headers)
        reply = conn.getresponse()
        raw = reply.read().decode()
        if reply.headers.get_content_type() == "application/json":
            return reply.status, reply.headers, json.loads(raw)
        return reply.status, reply.headers, raw
    finally:
        conn.close()


def test_page_nonce_model_and_no_file_routes(server):
    code, _, status = request(server, path="/api/status")
    assert code == 200 and status["model"] == "試用模型" and status["online"] is False
    code, headers, page = request(server, path="/", Origin=None)
    assert code == 200 and "TCFD 09" in page and "LLM 喚醒" in page
    assert "innerHTML" not in page and ".textContent" in page
    assert headers["Cache-Control"] == "no-store"
    csp = headers["Content-Security-Policy"]
    assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp
    nonce = csp.split("script-src 'nonce-")[1].split("'")[0]
    assert page.count(f'nonce="{nonce}"') == 2
    assert nonce not in request(server, path="/")[2]
    for path in ["/files/private.txt", "/docs/test.md", "/experience.sqlite3", "/api/chat"]:
        assert request(server, path=path)[0] == 404


def test_session_state_redaction_reset_and_stale_turn(server):
    a = request(server, {"text": "甲"})[2]
    b = request(server, {"text": "乙"})[2]
    assert a == {
        "session": a["session"],
        "status": "ok",
        "reply": "甲",
        "trace": [{"tool": "memory", "detail": "重用記錄"}],
        "sources": ["docs/report.txt"],
        "usage": {"calls": 0},
    }
    assert a["session"] != b["session"]
    advance = dict(session=a["session"], text="追問")
    assert request(server, advance)[2]["reply"] == "甲 追問"
    with server.lock:
        assert request(server, advance)[0] == 429
    assert request(server, {"session": a["session"]}, "/api/reset")[2] == {"status": "reset"}
    assert request(server, advance)[0] == 410
    assert request(server, dict(session=b["session"], text="追問"))[2]["reply"] == "乙 追問"


@pytest.mark.parametrize(
    ("headers", "payload", "expected"),
    [
        ({"Origin": None}, {}, 403),
        ({"Host": "example.org"}, {}, 403),
        ({"Origin": "https://attacker.invalid"}, {}, 403),
        ({"Sec-Fetch-Site": "cross-site"}, {}, 403),
        ({"Content-Type": "text/plain"}, {}, 415),
        ({}, {"online": True}, 400),
        ({}, {"root": "/tmp"}, 400),
        ({}, {"text": "界" * 1025}, 400),
    ],
)
def test_no_cross_origin_requests_or_tool_settings(server, headers, payload, expected):
    code, meta, _ = request(server, {"text": "ok"} | payload, **headers)
    assert code == expected and "Access-Control-Allow-Origin" not in meta
    assert not server.sessions


def test_factory_shares_configured_workspace_not_conversation_state(web, tmp_path, monkeypatch):
    from benchmarks.tcfd import agent09

    calls = []

    def factory(model, root, **options):
        calls.append((model, root, options))
        return Stub()

    monkeypatch.setattr(agent09, "Agent09", factory)
    with web.make_server(None, 0, online=True, root=tmp_path, seed=32) as app:
        assert json.loads(app.info)["online"] is True
        assert app.turn({"text": "甲"})[0] == 200
        assert app.turn({"text": "乙"})[0] == 200
        assert calls == [(None, tmp_path, {"online": True, "seed": 32})] * 2


def test_invalid_metrics_fail_closed(web):
    result = Stub().respond("甲")
    result["usage"]["calls"] = True
    with pytest.raises(ValueError):
        web._display(result)
