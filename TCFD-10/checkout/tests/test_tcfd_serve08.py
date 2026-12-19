"""Bounded local HTTP conversations with one shared model and distinct agents."""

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
        if text == "fault":
            raise RuntimeError("sensitive internal path")
        return dict(
            status="ok",
            reply=" ".join(self.history),
            trace=[dict(tool="查詢", detail="已查詢種子", secret=True)],
            sources=["實驗紀錄"],
            hidden=True,
        )

    def reset(self):
        self.history.clear()


@pytest.fixture
def web(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import serve08

    return serve08


@pytest.fixture
def server(web):
    model = SimpleNamespace(name="本機模型")
    with web.make_server(model, 0, factory=Stub) as app:
        assert app.server_address[0] == "127.0.0.1"
        thread = Thread(target=app.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield app
        finally:
            app.shutdown()
            thread.join(timeout=3)


def request(app, data=None, path="/api/chat", method="POST", **headers):
    host = f"127.0.0.1:{app.server_port}"
    default = {"Host": host, "Origin": f"http://{host}", "Content-Type": "application/json"}
    headers = {k: v for k, v in (default | headers).items() if v is not None}
    body = data if isinstance(data, bytes) else json.dumps(data).encode()
    conn = HTTPConnection(*app.server_address, timeout=5)
    try:
        conn.request(method, path, body, headers)
        reply = conn.getresponse()
        raw = reply.read().decode()
        return (
            reply.status,
            reply.headers,
            json.loads(raw) if reply.headers.get_content_type() == "application/json" else raw,
        )
    finally:
        conn.close()


def ask(app, text, session=None):
    payload = dict(text=text)
    if session is not None:
        payload["session"] = session
    code, _, result = request(app, payload)
    assert code == 200
    return result


def test_status_and_page_headers(server, web):
    code, _, info = request(server, path="/api/status", method="GET", Origin=None)
    assert code == 200
    assert info == dict(model="本機模型", max_chars=web.MAX_CHARS, ttl=web.SESSION_TTL)
    code, headers, page = request(server, path="/", method="GET", Origin=None)
    assert code == 200
    assert "TCFD 08" in page and "未查證 · 模型回覆" in page
    assert "innerHTML" not in page and ".textContent" in page
    assert headers["Cache-Control"] == "no-store"
    assert headers["X-Content-Type-Options"] == "nosniff"
    csp = headers["Content-Security-Policy"]
    assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp
    nonce = csp.split("script-src 'nonce-")[1].split("'")[0]
    assert page.count(f'nonce="{nonce}"') == 2
    assert nonce not in request(server, path="/", method="GET")[2]
    for url in ["/api/chat", "/chat08.html", "/../serve08.py", "/api/status?text=secret"]:
        assert request(server, path=url, method="GET")[0] == 404
    assert request(server, path="/api/status")[0] == 404
    assert request(server, path="/api/status", method="GET", Host="example.org")[0] == 403


def test_isolated_turns_and_reset(server):
    first = ask(server, "種子 21")
    a, b = first["session"], ask(server, "種子 32")["session"]
    assert a != b and len(a) == 32
    assert first == dict(
        session=a,
        status="ok",
        reply="種子 21",
        trace=[dict(tool="查詢", detail="已查詢種子")],
        sources=["實驗紀錄"],
    )
    assert ask(server, "追問", a)["reply"] == "種子 21 追問"
    assert ask(server, "續問", b)["reply"] == "種子 32 續問"
    agent = server.sessions[a][1]
    assert request(server, dict(session=a), "/api/reset")[2] == dict(status="reset")
    assert not agent.history and a not in server.sessions
    assert request(server, dict(session=a, text="stale"))[0] == 410
    assert ask(server, "繼續", b)["reply"] == "種子 32 續問 繼續"


def test_cap_idle_expiry_and_busy(server, web):
    keys = [ask(server, str(x))["session"] for x in range(web.MAX_SESSIONS)]
    ask(server, "remember", keys[0])
    extra = ask(server, "new")["session"]
    assert len(server.sessions) == web.MAX_SESSIONS and keys[1] not in server.sessions
    assert keys[0] in server.sessions and extra in server.sessions
    with server.lock:
        assert request(server, dict(text="busy"))[0] == 429
        stamp, agent = server.sessions[extra]
        server.sessions[extra] = stamp - web.SESSION_TTL, agent
    assert request(server, dict(text="expired", session=extra))[0] == 410
    assert extra not in server.sessions
    assert request(server, dict(session="a" * 32), "/api/reset")[0] == 410


def test_fault_is_local_and_forgets_partial_update(server):
    a, b = ask(server, "first")["session"], ask(server, "second")["session"]
    code, _, error = request(server, dict(text="fault", session=a))
    assert code == 500 and "sensitive" not in str(error)
    assert a not in server.sessions
    assert ask(server, "next", b)["reply"] == "second next"


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"Origin": None}, 403),
        ({"Host": "example.org"}, 403),
        ({"Origin": "http://localhost"}, 403),
        ({"Sec-Fetch-Site": "cross-site"}, 403),
        ({"Content-Type": "text/plain"}, 415),
        ({"Content-Length": "-1"}, 400),
        ({"Transfer-Encoding": "chunked"}, 400),
        ({"Content-Encoding": "gzip"}, 400),
    ],
)
def test_bad_headers_rejected_before_dispatch(server, headers, expected):
    code, metadata, _ = request(server, dict(text="ok"), **headers)
    assert code == expected and "Access-Control-Allow-Origin" not in metadata
    assert not server.sessions


@pytest.mark.parametrize(
    "payload",
    [
        b'{"text":"a","text":"b"}',
        b'{"text":"\\ud800"}',
        b"\xff",
        [],
        {},
        dict(text=1),
        dict(text=" "),
        dict(text="ok", session=""),
        dict(text="ok", session=None),
        dict(text="ok", mode="llm"),
        dict(text="ok", tool="write"),
        dict(text="x" * 1025),
    ],
)
def test_invalid_body_rejected_before_dispatch(server, payload):
    assert request(server, payload)[0] == 400
    assert not server.sessions


def test_reset_does_not_accept_chat_commands(server, web):
    a = ask(server, "test")["session"]
    assert request(server, dict(text="a", session=a), "/api/reset")[0] == 400
    assert request(server, dict(), "/api/reset")[0] == 400
    assert request(server, b" " * (web.MAX_BYTES + 1))[0] == 413
    assert ask(server, "next", a)["reply"] == "test next"
