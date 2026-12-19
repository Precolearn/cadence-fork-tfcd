"""Loopback TCFD 08 demo. A single model, isolated short-lived conversation state."""

import argparse
import json
import re
import secrets
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from benchmarks.tcfd.serve07 import Handler as LocalHandler

PORT = 8766
MAX_BYTES = 8192
MAX_CHARS = 1024
MAX_SESSIONS = 4
SESSION_TTL = 30 * 60


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return fields


def _encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _request(raw, reset):
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError
    if "session" in data:
        key = data["session"]
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32}", key):
            raise ValueError
    if reset:
        if set(data) != {"session"}:
            raise ValueError
    else:
        if set(data) not in ({"text"}, {"text", "session"}):
            raise ValueError
        text = data["text"]
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_CHARS:
            raise ValueError
        data["text"] = text.strip()
        text.encode("utf-8")
    return data


def _public(answer):
    # Only expose the display contract. A backend may also retain internal diagnostics.
    public = {k: answer[k] for k in ("reply", "status", "sources", "trace")}
    if not (
        isinstance(public["reply"], str)
        and isinstance(public["status"], str)
        and isinstance(public["sources"], list)
        and all(isinstance(value, str) for value in public["sources"])
        and isinstance(public["trace"], list)
        and all(isinstance(step, dict) for step in public["trace"])
    ):
        raise ValueError
    public["trace"] = [
        {field: step[field] for field in ("tool", "detail") if field in step}
        for step in public["trace"]
    ]
    return public


class Server(ThreadingHTTPServer):
    def __init__(self, factory, name, port):
        self.page = Path(__file__).with_name("chat08.html").read_bytes()
        self.info = _encode(dict(model=name, max_chars=MAX_CHARS, ttl=SESSION_TTL))
        self.factory = factory
        self.sessions = {}
        self.lock = Lock()
        super().__init__(("127.0.0.1", port), Handler)

    def _expire(self):
        cutoff = time.monotonic() - SESSION_TTL
        for key, (touched, _) in list(self.sessions.items()):
            if touched <= cutoff:
                del self.sessions[key]

    def service_actions(self):
        if self.lock.acquire(blocking=False):
            try:
                self._expire()
            finally:
                self.lock.release()

    def turn(self, data):
        # Serialize shared model use. Do not queue an unlimited number of inference jobs.
        if not self.lock.acquire(blocking=False):
            return 429, None
        try:
            self._expire()
            key = data.get("session")
            if key is None:
                key = secrets.token_urlsafe(24)
                if len(self.sessions) >= MAX_SESSIONS:
                    del self.sessions[next(iter(self.sessions))]
                agent = self.factory()
            elif key in self.sessions:
                # A failed turn could leave a partial state. Only reinsert after success.
                _, agent = self.sessions.pop(key)
            else:
                return 410, None
            if "text" not in data:
                agent.reset()
                return 200, _encode(dict(status="reset"))
            answer = _public(agent.respond(data["text"]))
            if answer["status"] == "reset":
                return 200, _encode(answer)
            payload = _encode(dict(session=key, **answer))
            self.sessions[key] = (time.monotonic(), agent)
            return 200, payload
        finally:
            self.lock.release()


class Handler(LocalHandler):
    """Reuse 07's Host/Origin checks, nonce CSP, no-store policy and silent logging."""

    def do_GET(self):
        if self.path != "/api/status":
            return super().do_GET()
        if not self._local():
            return self.send_error(403)
        self._send(200, self.server.info)

    def do_POST(self):
        if not self._local():
            return self.send_error(403)
        if self.path not in ("/api/chat", "/api/reset"):
            return self.send_error(404)
        if "Transfer-Encoding" in self.headers or "Content-Encoding" in self.headers:
            return self.send_error(400)
        if len(self.headers.get_all("Content-Type", [])) != 1 or (
            self.headers.get_content_type() != "application/json"
        ):
            return self.send_error(415)
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            return self.send_error(400)
        if len(lengths[0]) > 6 or int(lengths[0]) > MAX_BYTES:
            return self.send_error(413)
        length = int(lengths[0])
        raw = self.rfile.read(length)
        if len(raw) != length:
            return self.send_error(400)
        try:
            data = _request(raw, self.path == "/api/reset")
        except (ValueError, RecursionError):
            return self.send_error(400)
        try:
            code, payload = self.server.turn(data)
        except Exception:
            return self.send_error(500)
        if code != 200:
            return self.send_error(code)
        self._send(200, payload)


def make_server(model=None, port=PORT, *, seed=21, factory=None):
    if factory is None:
        from functools import partial

        from benchmarks.tcfd.agent08 import Agent

        factory = partial(Agent, model, mode="hybrid", seed=seed)
    return Server(factory, model.name if model is not None else None, port)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    from benchmarks.tcfd.agent08 import load_model

    model = load_model(args.model)
    with make_server(model, args.port, seed=args.seed) as server:
        print(f"TCFD 08  http://127.0.0.1:{server.server_port}/   Ctrl+C 停止", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
