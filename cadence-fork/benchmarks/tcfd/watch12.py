"""Read-only arena scoreboard. Render from local snapshots, never send a move."""

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import chess.svg

from benchmarks.tcfd import arena12, chess12

PORT = 8774
PAGE = Path(__file__).with_name("watch12.html")


def _mission(path):
    if path is None or not path.is_file():
        return None
    obj = json.loads(path.read_text("utf-8"))
    if obj["format"] != "tcfd12-dialogue-v1" or obj["clock"] != "wall":
        raise ValueError("invalid mission")
    views = {}
    for key, row in obj["current"].items():
        views[key] = [
            [row["losses"], row["at_risk"]],
            [row["violations"], row["decisions"]],
            [row["reads"], row["opportunities"]],
        ]
    return dict(
        views=views,
        minutes=obj["minutes"],
        updated=obj["updated_utc_s"],
        gaps=len(obj["gaps"]),
        state=obj["state"],
    )


@lru_cache(maxsize=1)
def first_move():
    player = chess12.Player(21)
    move = player.choose(chess.Board())
    return move.uci(), player.last["leaves"]


def _frame(board):
    return dict(
        fen=board.fen(),
        check=chess.square_name(board.king(board.turn)) if board.is_check() else None,
    )


def _continuation(board, pv):
    line = board.copy()
    san = []
    for uci in pv[:5]:
        move = line.parse_uci(uci)
        san.append(line.san(move))
        line.push(move)
        if chess12.outcome(line):
            break
    return san[1:]


def _review(path, pgn):
    if not path or not path.is_file():
        return None
    report = json.loads(path.read_text("utf-8"))
    if report["pgn_sha256"] != hashlib.sha256(pgn.encode()).hexdigest():
        return None
    return report


def _stamp(path):
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_ino
    except FileNotFoundError:
        return None


@lru_cache(maxsize=8)
def _game(path, ledger_stamp, review_stamp):
    if ledger_stamp:
        data, board = arena12.load(path / "match.json")
        black = arena12.label(data)
    else:
        uci, leaves = first_move()
        board = chess.Board()
        chess12.play(board, uci)
        data = dict(
            state="waiting",
            reason=None,
            model=None,
            cap=0,
            requests=[],
            moves=[dict(uci=uci, leaves=leaves, seconds=None)],
            updated=None,
        )
        black = "Awaiting Grok"
    white = data.get("white", "TCFD 12")
    pgn = chess12.pgn(board, white=white, black=black)
    report = _review(path / "judge.json", pgn) if review_stamp else None
    cursor = chess.Board()
    frames = [_frame(cursor)]
    for i, move in enumerate(board.move_stack):
        frame = dict(
            san=cursor.san(move),
            uci=move.uci(),
            seconds=data["moves"][i]["seconds"],
            leaves=data["moves"][i]["leaves"],
            depth=data["moves"][i].get("depth"),
            hits=data["moves"][i].get("hits"),
        )
        if report:
            row = report["rows"][i]
            if row["uci"] != move.uci():
                raise ValueError("review mismatch")
            if row["alternative"]:
                alt = cursor.parse_san(row["alternative"])
                lines = row["branches"]
                alt_line = _continuation(cursor, lines["alternative"]["pv"])
                frame["pv"] = _continuation(cursor, lines["actual"]["pv"])
                cursor.push(alt)
                frame.update(
                    alt=dict(san=row["alternative"], uci=alt.uci(), pv=alt_line, **_frame(cursor)),
                    loss=row["loss_cp"],
                    actual=row["actual_cp"],
                    other=row["alternative_cp"],
                )
                cursor.pop()
        cursor.push(move)
        frames.append(dict(**frame, **_frame(cursor)))
    end = chess12.outcome(board)
    return dict(
        opponent=data.get("opponent"),
        white=white,
        model=data["model"],
        state=data["state"],
        reason=arena12.ERRORS.get(data["reason"]),
        updated=data["updated"],
        cap=data["cap"],
        calls=len(data["requests"]),
        pgn=pgn,
        result=end.result() if end else "*",
        end=end.termination.name.lower() if end else None,
        frames=frames,
        engine=report["engine"] if report else None,
        summary=report["summary"] if report else None,
    )


def game(path):
    return _game(path, _stamp(path / "match.json"), _stamp(path / "judge.json"))


def snapshot(folder, demo=None, mission=None):
    active = game(folder)
    local = active["state"] != "waiting" and not active["model"] and active["opponent"] != "agent"
    if demo and (demo / "match.json").is_file() and not local:
        ref = game(demo)
        if ref["model"] or ref["opponent"] == "agent":
            raise ValueError("a demo must be a local game")
    else:
        ref = active if local else None
    return dict(
        match=None if local else active,
        demo=ref,
        mission=_mission(mission),
        at=int(time.time()),
    )


def _inline(obj):
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":")).replace("<", r"\u003c")


def html(payload=None):
    pieces = {k: chess.svg.piece(chess.Piece.from_symbol(k)) for k in "KQRBNPkqrbnp"}
    return (
        PAGE.read_text("utf-8")
        .replace("{{pieces}}", _inline(pieces))
        .replace("{{snapshot}}", _inline(payload))
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/":
            content, kind = self.server.page, "text/html"
        elif self.path == "/state":
            try:
                content = _inline(snapshot(*self.server.paths)).encode()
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


def server(folder, port=PORT, *, demo=None, mission=None, host="127.0.0.1"):
    http = ThreadingHTTPServer((host, port), Handler)
    http.paths = folder, demo, mission
    http.page = html().encode()
    return http


def launch(folder, port):
    http = server(folder, port)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{http.server_port}/"
    print(f"本機觀戰 {url}", flush=True)
    if (
        os.name == "nt"
        or sys.platform == "darwin"
        or os.environ.get("DISPLAY")
        or os.environ.get("WAYLAND_DISPLAY")
    ):
        key = os.environ.pop("XAI_API_KEY", None)
        try:
            webbrowser.open(url)
        finally:
            if key:
                os.environ["XAI_API_KEY"] = key
    return thread


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("match"))
    parser.add_argument("--demo", type=Path)
    parser.add_argument("--mission", type=Path)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--host", choices=("127.0.0.1", "0.0.0.0"), default="127.0.0.1")
    parser.add_argument("--export", type=Path, help="另存離線觀戰頁")
    args = parser.parse_args(argv)
    state = snapshot(args.dir, args.demo, args.mission)
    if args.export:
        arena12.write(args.export, html(state))
        return
    with server(args.dir, args.port, demo=args.demo, mission=args.mission, host=args.host) as http:
        print(f"觀戰服務已就緒，埠號 {http.server_port}", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
