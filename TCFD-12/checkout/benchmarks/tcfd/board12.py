"""Local chess relay. The user supplies Black's moves. Nothing is sent to another site."""

import argparse
import json
import re
import secrets
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import chess
import chess.pgn

from benchmarks.tcfd import chess12, serve07, serve08

PORT = 8772
PAGE = Path(__file__).with_name("board12.html")
MAX_GAMES = 16
LIFETIME = 24 * 3600


def position(board, *, opponent="Manual relay", seed=chess12.SEED):
    """Return a public board projection. Use full position history for castling and promotion."""
    data = chess12.state(board)
    cursor = board.root()
    frames = [cursor.fen(en_passant="fen")]
    for move in board.move_stack:
        cursor.push(move)
        frames.append(cursor.fen(en_passant="fen"))
    return dict(**data, frames=frames, pgn=chess12.pgn(board, black=opponent, seed=seed))


def _html(game=None):
    body = PAGE.read_text(encoding="utf-8")
    payload = json.dumps(game, ensure_ascii=True).replace("<", r"\u003c")
    return body.replace("{{offline}}", payload)


def export(replay, target):
    """Bundle a legal local PGN and an independent opening prompt, entirely offline."""
    with Path(replay).open(encoding="utf-8") as stream:
        game = chess.pgn.read_game(stream)
    if game is None or game.errors or not game.next() or game.board().fen() != chess.STARTING_FEN:
        raise ValueError("expected a local game from the standard starting position")
    board = game.board()
    for move in game.mainline_moves():
        chess12.play(board, move.uci())
    opening = game.next().board()
    seed = int(game.headers.get("TCFDSeed", chess12.SEED))
    package = dict(
        opening=position(opening, seed=seed),
        replay=position(board, opponent="Local random", seed=seed),
    )
    Path(target).write_text(_html(package).replace("{{nonce}}", "offline"), encoding="utf-8")


def request(raw):
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=serve08._unique)
    if not isinstance(data, dict):
        raise ValueError
    if not data:
        return {}
    token = data.get("token")
    if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32}", token):
        raise ValueError
    fields = set(data) - {"token"}
    if fields == {"move", "ply"}:
        uci = data["move"]
        if not isinstance(uci, str) or not re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?", uci):
            raise ValueError
        if type(data["ply"]) is not int or data["ply"] < 1:
            raise ValueError
    elif fields and not (fields == {"restart"} and data["restart"] is True):
        raise ValueError
    return data


class Handler(serve07.Handler):
    """Use the same strict loopback Host, Origin, nonce CSP and no-log policy as serve07."""

    def do_POST(self):
        if not self._local() or self.headers.get_all("X-TCFD-Board", []) != ["12"]:
            return self.send_error(403)
        if self.path != "/game":
            return self.send_error(404)
        if "Transfer-Encoding" in self.headers or "Content-Encoding" in self.headers:
            return self.send_error(400)
        if (
            len(self.headers.get_all("Content-Type", [])) != 1
            or self.headers.get_content_type() != "application/json"
        ):
            return self.send_error(415)
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,5}", lengths[0]):
            return self.send_error(400)
        size = int(lengths[0])
        if size > 256:
            return self.send_error(413)
        raw = self.rfile.read(size)
        if len(raw) != size:
            return self.send_error(400)
        try:
            body = request(raw)
        except (ValueError, RecursionError):
            return self.send_error(400)
        try:
            code, payload = self.server.turn(body)
        except Exception:
            return self.send_error(500)
        if code != 200:
            return self.send_error(code)
        self._send(200, payload)


class BoardServer(ThreadingHTTPServer):
    def __init__(self, player, port):
        self.page = _html().encode()
        self.player = player
        self.opening = chess.Board()
        self._white(self.opening)
        self.games = {}
        self.lock = Lock()
        super().__init__(("127.0.0.1", port), Handler)

    def _white(self, board):
        # Keep authoritative game state separate from the engine's working copy.
        choice = self.player.choose(board.copy())
        chess12.play(board, choice.uci())

    def _expire(self):
        cutoff = time.monotonic() - LIFETIME
        for key, (last, _) in list(self.games.items()):
            if last <= cutoff:
                self.games.pop(key)

    def service_actions(self):
        if self.lock.acquire(blocking=False):
            try:
                self._expire()
            finally:
                self.lock.release()

    def turn(self, body):
        if not self.lock.acquire(blocking=False):
            return 429, None
        try:
            self._expire()
            key = body.get("token")
            if key is not None and key not in self.games:
                return 410, None
            if key is None or body.get("restart"):
                token = secrets.token_urlsafe(24)
                board = self.opening.copy()
            else:
                token = key
                board = self.games[key][1].copy()
                if "move" in body:
                    if board.ply() != body["ply"] or board.is_game_over(claim_draw=True):
                        return 409, None
                    if board.turn != chess.BLACK:
                        return 409, None
                    try:
                        chess12.play(board, body["move"])
                    except ValueError:
                        return 422, None
                    if not board.is_game_over(claim_draw=True):
                        self._white(board)
            # Publish both plies atomically. On failure the previous board remains available.
            snapshot = position(board, seed=getattr(self.player, "seed", chess12.SEED))
            payload = serve08._encode(dict(token=token, **snapshot))
            self.games.pop(key, None)
            if len(self.games) >= MAX_GAMES:
                self.games.pop(next(iter(self.games)))
            self.games[token] = (time.monotonic(), board)
            return 200, payload
        finally:
            self.lock.release()


def make_server(port=PORT, *, seed=21, player=None):
    return BoardServer(chess12.Player(seed=seed) if player is None else player, port)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--replay", type=Path, help="本機示範對局的 PGN")
    parser.add_argument("--export", type=Path, help="另存離線回放 HTML")
    args = parser.parse_args()
    if args.replay or args.export:
        if not (args.replay and args.export):
            parser.error("請同時指定 --replay 與 --export")
        export(args.replay, args.export)
        return
    with make_server(args.port, seed=args.seed) as server:
        print(f"TCFD 12 西洋棋　http://127.0.0.1:{server.server_port}/　Ctrl+C 停止", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
