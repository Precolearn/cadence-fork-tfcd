"""Single-session local TCFD 07 demo. No static directory, remote bind or chat logs."""

import argparse
import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

MAX_BYTES = 4096
MAX_CHARS = 256
PORT = 8765


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *args):
        # A private local session should not record user-provided URLs or input.
        pass

    def _send(self, code, payload, nonce=None):
        self.send_response(code)
        kind = "text/html" if nonce else "application/json"
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        policy = "default-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
        if nonce:
            policy += (
                f"; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'"
                "; connect-src 'self'; img-src data:"
            )
        self.send_header("Content-Security-Policy", policy)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def send_error(self, code, message=None, explain=None):
        # The standard error page can echo parts of the request.
        self.close_connection = True
        self._send(code, json.dumps({"error": "請求無效。"}).encode())

    def _local(self):
        hosts = self.headers.get_all("Host", [])
        port = self.server.server_port
        suffix = "" if port == 80 else f":{port}"
        if len(hosts) != 1 or hosts[0] not in (f"127.0.0.1{suffix}", f"localhost{suffix}"):
            return False
        origins = self.headers.get_all("Origin", [])
        if self.command == "POST" or origins:
            if origins != ["http://" + hosts[0]]:
                return False
        return self.headers.get("Sec-Fetch-Site", "none") in ("none", "same-origin")

    def do_GET(self):
        if not self._local():
            return self.send_error(403)
        if self.path != "/":
            return self.send_error(404)
        nonce = secrets.token_urlsafe(24)
        self._send(200, self.server.page.replace(b"{{nonce}}", nonce.encode()), nonce)

    def do_POST(self):
        if not self._local():
            return self.send_error(403)
        if self.path != "/api/chat":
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
        body = self.rfile.read(length)
        if len(body) != length:
            return self.send_error(400)
        try:
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict) or set(data) != {"text"}:
                return self.send_error(400)
            text = data["text"]
            if not isinstance(text, str) or not text.strip() or len(text) > MAX_CHARS:
                return self.send_error(400)
            text.encode("utf-8")  # Reject invalid surrogate escapes before updating state.
        except (ValueError, RecursionError):
            return self.send_error(400)
        try:
            with self.server.session_lock:
                answer = self.server.chat.respond(text.strip())
                result = {k: answer[k] for k in ("tool", "reply", "trace")}
                payload = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
        except Exception:
            # Never return a stack trace or paths to local benchmark data.
            return self.send_error(500)
        self._send(200, payload)


def make_server(chat, port=PORT):
    page = Path(__file__).with_name("chat07.html").read_bytes()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.page = page
    server.chat = chat
    server.session_lock = Lock()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("demo07"))
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    from benchmarks.tcfd.chat07 import Chat

    print("正在初始化 TCFD 07，首次啟動可能需要一分鐘。", flush=True)
    with make_server(Chat(args.data, seed=args.seed), args.port) as server:
        print(f"TCFD 07  http://127.0.0.1:{server.server_port}/   Ctrl+C 停止", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
