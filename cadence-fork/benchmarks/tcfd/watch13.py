"""Read-only TCFD 12/13 four-game series with an independent mission clock."""

import argparse
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import chess.svg

from benchmarks.tcfd import arena12, compare13, watch12

PORT = 8774
PAGE = Path(__file__).with_name("watch13.html")
SCHEDULE = ("TCFD 12", "TCFD 13", "TCFD 13", "TCFD 12")


@lru_cache(maxsize=2)
def _results(folder, stamps):
    """Cache the small public scorecard, recomputing after any input changes."""
    return compare13.compare(folder)["versions"]


def snapshot(folder, mission=None):
    games = []
    for n, white in enumerate(SCHEDULE, 1):
        path = folder / f"game{n}"
        if not (path / "match.json").is_file():
            continue
        game = watch12.game(path)
        if game.get("white", white) != white or game["opponent"] != "agent":
            raise ValueError("unexpected player for this round")
        games.append({**game, "round": n, "white": white})
    result = None
    if len(games) == len(SCHEDULE) and all(g["summary"] and g["end"] for g in games):
        sources = [folder / "prior", *(folder / f"game{i}" for i in range(1, 5))]
        if (folder / "comparison.json").exists():
            try:
                stamps = tuple(
                    watch12._stamp(path / name)
                    for path in sources
                    for name in ("match.json", "game.pgn", "judge.json", "memory.json")
                )
                result = _results(folder, stamps)
            except (ValueError, KeyError, OSError, TypeError):
                pass
    return dict(
        versions=result,
        schedule=SCHEDULE,
        games=games,
        mission=watch12._mission(mission),
        at=int(time.time()),
    )


def html(payload=None):
    pieces = {k: chess.svg.piece(chess.Piece.from_symbol(k)) for k in "KQRBNPkqrbnp"}
    return (
        PAGE.read_text("utf-8")
        .replace("{{pieces}}", watch12._inline(pieces))
        .replace("{{snapshot}}", watch12._inline(payload))
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/":
            content, kind = self.server.page, "text/html"
        elif self.path == "/state":
            try:
                content = watch12._inline(snapshot(*self.server.paths)).encode()
            except (OSError, ValueError, KeyError, IndexError, TypeError):
                return self.send_error(503)
            kind = "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
            "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'",
        )
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def server(folder, port=PORT, *, mission=None, host="127.0.0.1"):
    http = ThreadingHTTPServer((host, port), Handler)
    http.paths = folder, mission
    http.page = html().encode()
    return http


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--mission", type=Path)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--host", choices=("127.0.0.1", "0.0.0.0"), default="127.0.0.1")
    parser.add_argument("--export", type=Path, help="另存四局離線觀戰頁")
    args = parser.parse_args(argv)
    state = snapshot(args.dir, args.mission)
    if args.export:
        arena12.write(args.export, html(state))
        return
    with server(args.dir, args.port, mission=args.mission, host=args.host) as http:
        print(f"四局觀戰服務已就緒，埠號 {http.server_port}", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
