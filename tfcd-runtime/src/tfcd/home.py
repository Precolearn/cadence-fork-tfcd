"""Local lab entry point with a demonstration classroom sharing the live journal."""

from __future__ import annotations

import argparse
import contextlib
import json
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

from .journal import Journal, initialize, journal
from .lab import MIME, Lab, default_store, launch_address, server, show_local
from .scene_room import exchange

FILES = {"/scene.html": "text/html", "/scene.css": "text/css", "/scene.js": "text/javascript"}


class Home(Lab):
    def __init__(self, owner: Journal, seed: int, root: Path, model: Path | None = None):
        super().__init__(owner, seed, model)
        self.classroom_root = root / "classroom"

    def apply(self, request: dict[str, Any]) -> dict[str, Any]:
        if request.get("action") != "scene":
            data = super().apply(request)
            if request.get("action") in ("home", "inertial"):
                data["classroom"] = True
            return data
        with self.lock:
            if self.revoked or self.inlet or (self.monitor and self.monitor["active"]):
                raise RuntimeError("finish acquisition before inspecting scenes")
            self.cross_offer = self.circuit_offer = self.relay_plan = None
            self.utter_plan = self.recall_plan = None
            self.token = None
            return exchange(self, self.classroom_root, request)


@contextlib.contextmanager
def local(lab: Home, port: int) -> Iterator[ThreadingHTTPServer]:
    if set(FILES) & MIME.keys():
        raise RuntimeError("classroom already served")
    MIME.update(FILES)
    try:
        with server(lab, port) as app:
            yield app
    finally:
        for name in FILES:
            MIME.pop(name, None)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path)
    p.add_argument("--seed", type=int, default=200, choices=range(200, 220))
    p.add_argument("--model", type=Path)
    launch = p.add_mutually_exclusive_group()
    launch.add_argument("--home", action="store_true")
    launch.add_argument("--listen", action="store_true")
    launch.add_argument("--example", action="store_true")
    p.add_argument("--web", action="store_true")
    p.add_argument("--open", action="store_true")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--study", type=int, choices=(1, 8, 32), help="ask this many classroom questions")
    p.add_argument("--check", type=int, choices=range(1, 25), help="try one numbered exercise")
    args = p.parse_args()
    if not 0 <= args.port <= 65535 or (args.example and args.store):
        p.error("invalid port or public demonstration path")
    streaming = args.example or args.listen
    root = args.store or (
        default_store().with_name("example" if args.example else "inertial")
        if streaming
        else default_store()
    )
    if not root.exists():
        root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        initialize(root)
    with journal(root) as owner:
        lab = Home(owner, args.seed, root, args.model)
        lab.example = args.example
        if args.study or args.check or not (args.web or args.open):
            result = lab.apply(dict(action="scene", op="open"))
            if args.study:
                result = lab.apply(
                    dict(
                        action="scene",
                        op="study",
                        source=result["memory"]["source"],
                        version=result["version"],
                        index=0,
                        count=args.study,
                    )
                )
            if args.check:
                result = lab.apply(
                    dict(
                        action="scene",
                        op="check",
                        source=result["memory"]["source"],
                        version=result["version"],
                        index=args.check - 1,
                    )
                )
            # Never print the personal terms or recorded transitions by default.
            print(
                json.dumps(
                    dict(
                        learned=result["scene"]["learned"],
                        next=result["scene"]["proposed"],
                        practice=result["scene"]["practice"],
                        stored_bytes=result["stored_bytes"],
                        physical_authority=False,
                    ),
                    ensure_ascii=False,
                )
            )
        if args.web or args.open:
            with local(lab, args.port) as app:
                print("TFCD " + launch_address(app.server_port, not streaming, streaming), flush=True)
                if args.open:
                    Thread(
                        target=show_local, args=(app.server_port, not streaming, streaming), daemon=True
                    ).start()
                with contextlib.suppress(KeyboardInterrupt):
                    app.serve_forever(poll_interval=0.5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
