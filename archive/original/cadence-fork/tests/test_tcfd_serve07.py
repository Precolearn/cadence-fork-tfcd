"""Local-only chat transport. The demo has a single stateful tool session."""

import importlib
import json
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

import pytest


class FakeChat:
    def __init__(self):
        self.calls = []

    def respond(self, text):
        self.calls.append(text)
        if text == "fail":
            raise RuntimeError("sensitive test path")
        return dict(
            reply=text, tool="calculator", trace=dict(turn=len(self.calls)), private="hidden"
        )


@pytest.fixture(scope="module")
def server():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
        module = importlib.import_module("benchmarks.tcfd.serve07")
        with module.make_server(FakeChat(), 0) as instance:
            assert instance.server_address[0] == "127.0.0.1"
            thread = Thread(target=instance.serve_forever, args=(0.02,), daemon=True)
            thread.start()
            try:
                yield instance
            finally:
                instance.shutdown()
                thread.join(timeout=3)


def request(server, path="/api/chat", method="POST", body=b"{}", **headers):
    host = f"127.0.0.1:{server.server_port}"
    defaults = {"Host": host, "Origin": "http://" + host, "Content-Type": "application/json"}
    headers = {k: v for k, v in (defaults | headers).items() if v is not None}
    conn = HTTPConnection(*server.server_address, timeout=3)
    try:
        conn.request(method, path, body, headers)
        reply = conn.getresponse()
        return reply.status, reply.headers, reply.read().decode()
    finally:
        conn.close()


def test_only_the_chat_page_is_served(server):
    code, headers, html = request(server, "/", "GET", Origin=None)
    assert code == 200 and '<html lang="zh-Hant">' in html and "TCFD 07" in html
    assert "未使用 LLM" in html and "innerHTML" not in html and ".textContent" in html
    assert headers["Cache-Control"] == "no-store"
    policy = headers["Content-Security-Policy"]
    assert "default-src 'none'" in policy and "frame-ancestors 'none'" in policy
    nonce = policy.split("script-src 'nonce-")[1].split("'")[0]
    assert html.count(f'nonce="{nonce}"') == 2 and "'unsafe-inline'" not in policy
    assert nonce not in request(server, "/", "GET")[2]
    for path in ("/api/chat", "/chat07.html", "/simulation/simulation.json", "/../serve07.py"):
        assert request(server, path, "GET")[0] == 404
    assert request(server, "/")[0] == 404


def test_session_receives_only_authorized_json_and_returns_text(server):
    before = len(server.chat.calls)
    for i, text in enumerate(("計算 2 + 3", "<img src=x onerror=alert(1)>"), 1):
        code, headers, body = request(server, body=json.dumps({"text": text}).encode())
        assert code == 200 and headers.get_content_type() == "application/json"
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert json.loads(body) == dict(reply=text, tool="calculator", trace=dict(turn=before + i))
    assert server.chat.calls[-2:] == ["計算 2 + 3", "<img src=x onerror=alert(1)>"]
    code, _, error = request(server, body=b'{"text":"fail"}')
    assert code == 500 and "sensitive" not in error


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"Host": "example.org"}, 403),
        ({"Origin": "http://example.org"}, 403),
        ({"Origin": None}, 403),
        ({"Sec-Fetch-Site": "cross-site"}, 403),
        ({"Content-Type": "text/plain"}, 415),
        ({"Content-Length": "-1"}, 400),
        ({"Transfer-Encoding": "chunked"}, 400),
        ({"Content-Encoding": "gzip"}, 400),
    ],
)
def test_reject_untrusted_posts_before_execution(server, headers, expected):
    before = len(server.chat.calls)
    code, reply, _ = request(server, body=b'{"text":"123"}', **headers)
    assert code == expected and "Access-Control-Allow-Origin" not in reply
    assert len(server.chat.calls) == before


@pytest.mark.parametrize(
    "payload",
    [
        b"{}",
        b"[]",
        b"\xff",
        b'{"text":null}',
        b'{"text":123}',
        b'{"text":" "}',
        b'{"text":"ok","tool":"calculator"}',
        b'{"text":"\\ud800"}',
        json.dumps({"text": "a" * 257}).encode(),
        b" " * 4097,
    ],
)
def test_bad_input_cannot_change_chat_state(server, payload):
    before = len(server.chat.calls)
    assert request(server, body=payload)[0] == (413 if len(payload) > 4096 else 400)
    assert len(server.chat.calls) == before
