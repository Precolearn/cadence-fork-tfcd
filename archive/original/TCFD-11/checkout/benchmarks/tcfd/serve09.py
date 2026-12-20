"""TCFD 09 local UI. Tabs isolate dialogue but share one user's files and experience."""

import argparse
import os
import secrets
import time
from functools import partial
from pathlib import Path

from benchmarks.tcfd import serve08

PORT = 8769


def _display(result):
    # Omit raw evidence, internal diagnostics, prompts and private plan metadata.
    answer = serve08._public(result)
    for step in answer["trace"]:
        if not all(isinstance(step.get(k), str) for k in ("tool", "detail")):
            raise ValueError("invalid display step")
    calls = result["usage"]["calls"]
    if type(calls) is not int or calls < 0:
        raise ValueError("invalid model call count")
    answer["usage"] = {"calls": calls}
    return answer


class Server(serve08.Server):
    """Reuse the 08 loopback handler, CSP, exact POST schema and session expiry."""

    def __init__(self, factory, name, port, online):
        page = Path(__file__).with_name("chat09.html").read_bytes()
        info = serve08._encode(
            dict(model=name, online=online, max_chars=serve08.MAX_CHARS, ttl=serve08.SESSION_TTL)
        )
        super().__init__(factory, name, port)
        self.page, self.info = page, info

    def turn(self, data):
        # Serialize both inference and file access, including across browser tabs.
        if not self.lock.acquire(blocking=False):
            return 429, None
        try:
            self._expire()
            key = data.get("session")
            if key is None:
                key = secrets.token_urlsafe(24)
                agent = self.factory()
            elif key in self.sessions:
                _, agent = self.sessions.pop(key)
            else:
                return 410, None
            if "text" not in data:
                agent.reset()
                return 200, serve08._encode(dict(status="reset"))
            answer = _display(agent.respond(data["text"]))
            if answer["status"] == "reset":
                return 200, serve08._encode(answer)
            payload = serve08._encode(dict(session=key, **answer))
            if len(self.sessions) >= serve08.MAX_SESSIONS:
                del self.sessions[next(iter(self.sessions))]
            self.sessions[key] = (time.monotonic(), agent)
            return 200, payload
        finally:
            self.lock.release()


def make_server(model=None, port=PORT, *, root=None, seed=21, online=False, factory=None):
    if factory is None:
        from benchmarks.tcfd.agent09 import DEFAULT_ROOT, Agent09

        workspace = DEFAULT_ROOT if root is None else Path(root)
        factory = partial(Agent09, model, workspace, seed=seed, online=online)
    return Server(factory, model.name if model is not None else None, port, online)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--root", type=Path, help="私人工作目錄，含文件、檔案及經驗資料庫")
    parser.add_argument("--online", action="store_true", help="允許對 GitHub 發送搜尋詞")
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    os.umask(0o077)
    from benchmarks.tcfd.model08 import load_model

    with make_server(
        load_model(args.model), args.port, root=args.root, seed=args.seed, online=args.online
    ) as server:
        print(f"TCFD 09  http://127.0.0.1:{server.server_port}/   Ctrl+C 停止", flush=True)
        print("限私人本機使用。各分頁共用同一組檔案與經驗。", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
