"""Watch twenty simultaneous games. HTTP clients cannot play or trigger analysis."""

import argparse
import math
import re
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import chess.svg

from benchmarks.tcfd import arena12, watch12

PORT = 8774
PAGE = Path(__file__).with_name("watch14.html")
COUNT = 20
COST = ("seconds", "depth", "hits", "leaves", "cpu_s", "joules")
ROUTE = re.compile(r"/state(?:\?game=([1-9]|1[0-9]|20))?")


def _number(value):
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        return value
    return None


def _read(path):
    # No calls into a player. Only the same checked ledger and PGN as the tournament.
    from benchmarks.tcfd import arena14

    data, board = arena14.load(path)
    return data, board, arena14.pgn(data, board)


def _review(path, pgn, board):
    report = watch12._review(path, pgn)
    if not report or len(report["rows"]) != board.ply():
        return None, None, {}
    summary = {}
    for side in ("white", "black"):
        summary[side] = {}
        for key in ("planning", "memory", "counterfactual", "recovery"):
            count, total = report["summary"][side][key]
            if type(count) is not int or type(total) is not int or not 0 <= count <= total:
                raise ValueError("invalid review score")
            summary[side][key] = [count, total]
    cursor = chess.Board()
    alternatives = {}
    for i, (move, row) in enumerate(zip(board.move_stack, report["rows"], strict=True)):
        if row["uci"] != move.uci():
            raise ValueError("unmatched chess review")
        if row.get("alternative"):
            branch = cursor.copy(stack=False)
            alt = branch.push_san(row["alternative"])
            if not alt or alt == move:
                raise ValueError("invalid alternative")
            alternatives[i] = dict(
                loss=row["loss_cp"],
                actual=row["actual_cp"],
                other=row["alternative_cp"],
                alt=dict(san=row["alternative"], uci=alt.uci(), **watch12._frame(branch)),
            )
        cursor.push(move)
    return summary, report["engine"], alternatives


@lru_cache(maxsize=64)
def _project(path, number, stamp, judge_stamp):
    data, board, pgn = _read(path)
    color = data["tcfd_color"]
    if (
        data["id"] != number
        or color not in ("white", "black")
        or data[color] != "TCFD 14"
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
            summary, engine, alternatives = _review(path / "judge.json", pgn, board)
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
            **{k: _number(row.get(k)) for k in COST},
        )
        frame.update(alternatives.get(i, {}))
        cursor.push(move)
        frames.append(dict(**frame, **watch12._frame(cursor)))

    return dict(
        id=number,
        white=data["white"],
        black=data["black"],
        tcfd_color=color,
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


def snapshot(folder, mission=None, focus=None):
    """Return the whole replay on export, or just one board and 19 scorecards."""
    games = []
    unavailable = []
    for number in range(1, COUNT + 1):
        path = folder / f"game{number}"
        stamp = watch12._stamp(path / "match.json")
        if stamp is None:
            continue
        try:
            game = _project(path, number, stamp, watch12._stamp(path / "judge.json"))
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            unavailable.append(number)
            continue
        if focus and focus != number:
            game = {k: v for k, v in game.items() if k not in ("frames", "pgn", "summary")}
        games.append(game)
    return dict(
        games=games,
        unavailable=unavailable,
        count=COUNT,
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
        elif match := ROUTE.fullmatch(self.path):
            try:
                selected = int(match[1]) if match[1] else None
                state = snapshot(*self.server.paths, focus=selected)
                content = watch12._inline(state).encode()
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
    parser.add_argument("--export", type=Path, help="另存全系列離線觀戰頁")
    args = parser.parse_args(argv)
    if args.export:
        state = snapshot(args.dir, args.mission)
        if state["unavailable"]:
            parser.error("有棋局尚未通過驗證，請檢查 match.json")
        arena12.write(args.export, html(state))
        return
    with server(args.dir, args.port, mission=args.mission, host=args.host) as http:
        print(f"二十局觀戰服務已就緒，埠號 {http.server_port}", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
