"""Read-only chess scoreboard, including rematches and playoffs."""

import argparse
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import chess.svg

from benchmarks.tcfd import arena12, watch12, watch14, watch15

PORT = 8774
PAGE = Path(__file__).with_name("watch16.html")
COUNT = 30
ROUTE = watch15.ROUTE


def _cost(row):
    """Extend the public meter fields with an allowlist of search telemetry."""
    detail = watch15._cost(row)
    if row["actor"] != "tcfd":
        return detail
    fields = watch15._values(
        row.get("search"), ("uncertainty", "dynamic", "reserve", "budget", "peak")
    )
    for key, value in fields.items():
        if key == "uncertainty":
            detail[key] = value if value is not None and value <= 1 else None
        else:
            detail[key] = value if type(value) is int else None
    # The last proposed split can be deeper than the last completed iteration.
    search = row.get("search")
    splits = search.get("allocations") if isinstance(search, dict) else None
    allocation = splits[-1] if isinstance(splits, list) and splits else None
    if isinstance(allocation, list) and len(allocation) == 5:
        horizon, _, left, full, width = allocation
        if (
            all(type(n) is int and n >= 0 for n in (horizon, left, full, width))
            and 0 < full <= width
        ):
            detail["allocation"] = dict(horizon=horizon, left=left, full=full, width=width)
    return detail


def _read(path):
    # No calls into a player. Only the same checked ledger and PGN as the tournament.
    from benchmarks.tcfd import arena16

    data, board = arena16.load(path)
    return data, board, arena16.pgn(data, board)


@lru_cache(maxsize=64)
def _project(path, number, stamp, judge_stamp):
    data, board, pgn = _read(path)
    color = data["tcfd_color"]
    version = data["tcfd_version"]
    if (
        data["id"] != number
        or color not in ("white", "black")
        or type(version) is not int
        or version not in (14, 15, 16)
        or data[color] != f"TCFD {version}"
        or data["phase"] not in ("regular", "rematch", "playoff")
        or type(data["slot"]) is not int
        or type(data["attempt"]) is not int
        or data["black" if color == "white" else "white"] != "Codex subagent"
    ):
        raise ValueError("inconsistent seats")
    result = data["result"]
    if result not in ("1-0", "0-1", "1/2-1/2", "*"):
        raise ValueError("unexpected result")
    summary = engine = None
    alternatives = {}
    if judge_stamp and result != "*":
        try:
            summary, engine, alternatives = watch14._review(path / "judge.json", pgn, board)
        except (ValueError, KeyError, OSError, TypeError):
            # An incomplete review must never invalidate a verified live record.
            pass
    cursor = chess.Board()
    frames = [watch12._frame(cursor)]
    for i, move in enumerate(board.move_stack):
        row = data["moves"][i]
        frame = dict(
            san=cursor.san(move),
            uci=move.uci(),
            actor=row["actor"],
            **_cost(row),
        )
        frame.update(alternatives.get(i, {}))
        cursor.push(move)
        frames.append(dict(**frame, **watch12._frame(cursor)))

    return dict(
        id=number,
        white=data["white"],
        black=data["black"],
        tcfd_color=color,
        tcfd_version=version,
        phase=data["phase"],
        slot=data["slot"],
        parent=data.get("parent"),
        attempt=data["attempt"],
        state=data["state"],
        opening=data["opening"],
        opening_plies=data["opening_plies"],
        result=result,
        end=data["termination"],
        updated=data["updated"],
        ply=board.ply(),
        frames=frames,
        pgn=pgn,
        summary=summary,
        engine=engine,
    )


def snapshot(folder, mission=None, focus=None, meter=None):
    """The live view needs one full ledger. An offline export keeps every game."""
    from benchmarks.tcfd import arena16

    folder = Path(folder)
    numbers = sorted(set(range(1, COUNT + 1)) | set(arena16.ids(folder)))
    games = []
    unavailable = []
    for number in numbers:
        path = folder / f"game{number}"
        stamp = watch12._stamp(path / "match.json")
        if stamp is None:
            continue
        try:
            game = _project(path, number, stamp, watch12._stamp(path / "judge.json"))
        except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError):
            unavailable.append(number)
            continue
        if focus and focus != number:
            game = {k: v for k, v in game.items() if k not in ("frames", "pgn", "summary")}
        games.append(game)
    return dict(
        games=games,
        unavailable=unavailable,
        count=len(numbers),
        numbers=numbers,
        mission=watch15._mission(Path(mission) if mission else None),
        meter=watch15._monitor(meter),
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
        elif match := ROUTE.fullmatch(self.path):
            try:
                selected = int(match[1]) if match[1] else None
                state = snapshot(*self.server.paths, focus=selected, meter=self.server.meter)
                content = watch12._inline(state).encode()
            except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError):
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
            "default-src 'none'; frame-ancestors 'none'; "
            "style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
            "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'",
        )
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def server(folder, port=PORT, *, mission=None, host="127.0.0.1", meter=None):
    http = ThreadingHTTPServer((host, port), Handler)
    http.paths = folder, mission
    http.meter = meter
    http.page = html().encode()
    return http


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--mission", type=Path)
    parser.add_argument("--meter", type=Path)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--host", choices=("127.0.0.1", "0.0.0.0"), default="127.0.0.1")
    parser.add_argument("--export", type=Path, help="另存全系列離線觀戰頁")
    args = parser.parse_args(argv)
    if args.export:
        state = snapshot(args.dir, args.mission, meter=args.meter)
        if state["unavailable"]:
            parser.error("有棋局尚未通過驗證，請檢查 match.json")
        arena12.write(args.export, html(state))
        return
    with server(
        args.dir, args.port, mission=args.mission, host=args.host, meter=args.meter
    ) as http:
        print(f"三十局觀戰服務已就緒，埠號 {http.server_port}", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
