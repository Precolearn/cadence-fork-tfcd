"""TCFD 12 local chess experiment. Python-chess rules, Cadence value, two-ply search."""

import argparse
import copy
import http.client
import json
import os
import random
import re
import sys
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from cadence import Brain

SEED = 21
GAMES = 96
MAX_PLIES = 800
UCI = re.compile(r"[a-h][1-8][a-h][1-8][qrbn]?")


def _observations(board, side):
    """Side-relative counts by piece type and reachable square count, no piece values."""

    def senses(color):
        reachable = 0
        for square in chess.scan_forward(board.occupied_co[color]):
            reachable |= board.attacks_mask(square)
        counts = [board.pieces_mask(t, color).bit_count() for t in chess.PIECE_TYPES]
        return [*counts, reachable.bit_count() / 8]

    return senses(side) + senses(not side)


def _features(samples):
    values = np.asarray(samples, dtype=np.float64)
    halves = np.split(values, 2, axis=1)
    delta = np.tanh(halves[0] - halves[1])
    return np.hstack((np.maximum(delta, 0), np.maximum(-delta, 0)))


def _examples(seed):
    """Uniform legal self-play. Only recorded checkmates label earlier positions."""
    rng = random.Random(seed)
    samples, targets = [], []
    mates = 0
    for _ in range(GAMES):
        game = chess.Board()
        for _ in range(512):
            if game.outcome() is not None:
                break
            game.push(rng.choice(list(game.legal_moves)))
        result = game.outcome()
        if result is None or result.winner is None:
            continue
        mates += 1
        for prior in range(1, min(64, game.ply()) + 1):
            game.pop()
            if prior in (1, 2, 4, 8, 16, 32, 64):
                for side in chess.COLORS:
                    samples.append(_observations(game, side))
                    targets.append(int(result.winner == side))
    if not samples:
        raise RuntimeError("no decisive training games")
    return _features(samples), np.array(targets), mates


@lru_cache(maxsize=4)
def _acquire(seed):
    samples, labels, mates = _examples(seed)
    brain = Brain.compose(inputs=samples.shape[1], actions=2, modules=(16,), seed=seed)
    before = brain.accuracy(samples, labels)
    history = brain.fit(samples, labels, epochs=12, batch=64)
    return brain, dict(
        seed=seed,
        games=GAMES,
        mates=mates,
        rows=len(samples),
        epochs=len(history),
        before=before,
        training_accuracy=history[-1],
    )


def _score(brain, samples):
    """Read qualified, counterfactual Cadence motor activity without writing memory."""
    x = _features(samples)
    # Antisymmetric readout prevents an arbitrary color preference.
    (phase,) = brain.imagine([np.vstack([x, np.roll(x, x.shape[1] // 2, axis=1)])])
    if not phase.qualified.all():
        raise RuntimeError("Cadence declined one of the observations")
    responses = phase.state.activation[:, brain.motor_index]
    a, b = np.split(responses[:, 1] - responses[:, 0], 2)
    return np.tanh(a - b)


class Player:
    """Frozen public controller. Each call uses an isolated copy of the supplied board."""

    def __init__(self, seed=SEED):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("invalid seed")
        self.seed = seed
        acquired, receipt = _acquire(seed)
        self.brain = copy.deepcopy(acquired)
        self.training = receipt.copy()
        self.last = {}

    def choose(self, board):
        if outcome(board) is not None:
            raise ValueError("expected a live standard chess position")
        game = board.copy()
        root = game.turn
        rows, choices = [], []
        for move in game.legal_moves:
            game.push(move)
            result = outcome(game)
            if result is not None and result.winner == root:
                self.last = dict(move=move.uci(), reason="terminal", leaves=0)
                return move
            indices, ceiling = [], 1.0
            if result is not None:
                ceiling = 0.0
            else:
                for reply in game.legal_moves:
                    game.push(reply)
                    end = game.outcome()
                    if end is None and not game.is_repetition(3):
                        indices.append(len(rows))
                        rows.append(_observations(game, root))
                    else:
                        ceiling = min(ceiling, -1.0 if end and end.winner is not None else 0)
                    game.pop()
            choices.append((move, indices, ceiling))
            game.pop()
        values = _score(self.brain, rows) if rows else np.empty(0)
        best = max(
            choices,
            key=lambda item: min(item[2], values[item[1]].min()) if item[1] else item[2],
        )
        self.last = dict(move=best[0].uci(), reason="minimax", leaves=len(rows))
        return best[0]


def outcome(board):
    """For this experiment both sides claim an available draw at the earliest turn."""
    if type(board) is not chess.Board or board.chess960 or not board.is_valid():
        raise ValueError("expected a legal standard chess board")
    return board.outcome(claim_draw=True)


def _validate(board, uci):
    if outcome(board) is not None:
        raise ValueError("game already ended")
    if type(uci) is not str or UCI.fullmatch(uci.strip()) is None:
        raise ValueError("expected exactly one UCI move")
    move = board.parse_uci(uci.strip())
    if move.uci() != uci.strip():
        raise ValueError("expected standard UCI castling")
    return move


def play(board, uci):
    """Push a single legal UCI move after validation. Reject null moves and commentary."""
    move = _validate(board, uci)
    board.push(move)
    return move


def _prompt(fen, legal):
    return (
        "Standard chess. Reply with exactly one legal UCI move and no other text.\n"
        f"FEN: {fen}\nLegal UCI: {' '.join(legal)}"
    )


def relay_prompt(board):
    """Only the current board and legal moves may leave this process."""
    if outcome(board):
        return ""
    return _prompt(board.fen(en_passant="fen"), sorted(m.uci() for m in board.legal_moves))


def state(board):
    end = outcome(board)
    cursor = board.root()
    moves, san = [], []
    for move in board.move_stack:
        moves.append(move.uci())
        san.append(cursor.san(move))
        cursor.push(move)
    return dict(
        fen=board.fen(en_passant="fen"),
        legal=[] if end else sorted(move.uci() for move in board.legal_moves),
        moves=moves,
        san=san,
        turn="white" if board.turn else "black",
        last=moves[-1] if moves else None,
        check=board.is_check(),
        result=end.result() if end else "*",
        termination=end.termination.name.lower() if end else None,
        over=end is not None,
        ply=len(moves),
        prompt=relay_prompt(board),
    )


def pgn(board, white="TCFD 12", black="Local", *, seed=SEED):
    """Export the entire game including the initial position and the adjudicated result."""
    end = outcome(board)
    if any(not re.fullmatch(r"[\w .()+/-]{1,96}", name) for name in (white, black)):
        raise ValueError("invalid player name")
    record = chess.pgn.Game.from_board(board)
    record.headers.update(
        Event="TCFD 13" if white == "TCFD 13" else "TCFD 12",
        Site="Local",
        White=white,
        Black=black,
        Result=end.result() if end else "*",
        TCFDTermination=end.termination.name.lower() if end else "unfinished",
        TCFDSeed=str(seed),
    )
    return str(record) + "\n"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Only allow the configured HTTPS destination, including on HTTP errors."""

    def redirect_request(self, *args, **kwargs):
        return None


def _credentials(model):
    key = os.environ.get("XAI_API_KEY", "")
    if not model or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,74}", model):
        raise ValueError("請明確指定 --model 和有效的 xAI 模型名稱。")
    if not key or not re.fullmatch(r"[!-~]{1,4096}", key):
        raise ValueError("請在本機設定 XAI_API_KEY 環境變數。")
    return key


def grok_move(board, model):
    """One paid request. Never log credentials or replace an invalid move with a local guess."""
    key = _credentials(model)
    prompt = relay_prompt(board)
    if not prompt:
        raise ValueError("game already ended")
    body = dict(
        model=model,
        messages=[dict(role="user", content=prompt)],
        stream=False,
        max_tokens=256,
    )
    request = urllib.request.Request(
        "https://api.x.ai/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.build_opener(_NoRedirect()).open(request, timeout=20) as response:
            raw = response.read(65537)
            if response.status != 200 or len(raw) > 65536:
                raise ValueError
        choice = json.loads(raw)["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError
        return _validate(board, choice["message"]["content"])
    except (
        http.client.HTTPException,
        OSError,
        ValueError,
        KeyError,
        AttributeError,
        IndexError,
        TypeError,
        RecursionError,
    ):
        raise RuntimeError("xAI 連線或著法驗證失敗。已暫停，未代走或自動重試。") from None


def read_match(path):
    """Accept only this CLI's canonical records, with every move replayed and checked."""
    import io

    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("invalid checkpoint")
    raw = path.read_text(encoding="utf-8")
    record = chess.pgn.read_game(io.StringIO(raw))
    if record is None or record.errors or record.board().fen() != chess.STARTING_FEN:
        raise ValueError("invalid PGN")
    seed = int(record.headers.get("TCFDSeed", "-1"))
    black = record.headers["Black"]
    white = record.headers["White"]
    if white not in ("TCFD 12", "TCFD 13"):
        raise ValueError("invalid white player")
    board = chess.Board()
    for move in record.mainline_moves():
        play(board, move.uci())
    if not 0 <= seed < 2**32 or pgn(board, white=white, black=black, seed=seed) != raw:
        raise ValueError("inconsistent PGN")
    return board, seed, black, white


def resume(path, *, white="TCFD 12"):
    board, seed, black, saved = read_match(path)
    if white != saved:
        raise ValueError("wrong white player")
    return board, seed, black


def _checkpoint(path, content, previous):
    """A previous record remains resumable if updating it fails midway."""
    import tempfile

    if previous is None:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
        return
    if path.is_symlink() or path.read_text(encoding="utf-8") != previous:
        raise ValueError("存檔已被其他程序更改，請另存新檔。")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(content.encode())
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _manual(board, relay):
    if relay:
        print(relay_prompt(board))
    else:
        print(board)
        print("黑方合法著法", " ".join(sorted(m.uci() for m in board.legal_moves)))
    while True:
        try:
            line = input("請貼上一步 UCI，或輸入 pause 暫停 > ").strip()
        except EOFError:
            return None
        if line in ("pause", "quit", "暫停", "離開"):
            return None
        try:
            return _validate(board, line)
        except ValueError:
            print("未落子。只接受一個合法 UCI 著法。")


def run(args):
    if args.grok:
        _credentials(args.model)
        label = f"Grok {args.model}"
    else:
        label = {"local": "Local random", "human": "Human", "relay": "Manual relay"}[args.opponent]
    board, seed = chess.Board(), SEED if args.seed is None else args.seed
    output = args.out or args.resume or Path("tcfd12.pgn")
    previous = None
    if args.resume:
        board, supplied, prior = resume(args.resume)
        if args.seed is not None and supplied != seed:
            raise ValueError("續局請沿用原種子。")
        seed = supplied
        if prior != label and board.ply() >= 2:
            raise ValueError("黑方已落子，續局請指定相同的對手或模型。")
        if output == args.resume:
            previous = pgn(board, black=prior, seed=seed)
    if args.json and (args.json == output or args.json.exists() or args.json.is_symlink()):
        raise ValueError("請為 JSON 選一個未使用的檔名。")
    if not 0 <= seed < 2**32:
        raise ValueError("invalid seed")
    if previous is None:
        previous = pgn(board, black=label, seed=seed)
        _checkpoint(output, previous, None)
    # Replay the random player's prior draws so a resumed game matches the uninterrupted one.
    rng = random.Random(seed)
    if label == "Local random":
        cursor = chess.Board()
        for move in board.move_stack:
            if cursor.turn == chess.BLACK and move != rng.choice(list(cursor.legal_moves)):
                raise ValueError("局面不符合指定的本機隨機對手。")
            cursor.push(move)
    started = time.monotonic()
    player = Player(seed)
    setup = time.monotonic() - started
    start, requests = board.ply(), 0
    played = []
    while outcome(board) is None and len(played) < args.max_plies:
        began = time.monotonic()
        white = board.turn
        if white:
            move = player.choose(board)
        elif args.grok:
            if requests >= args.max_requests:
                break
            requests += 1
            move = grok_move(board, args.model)
        elif args.opponent == "local":
            move = rng.choice(list(board.legal_moves))
        else:
            move = _manual(board, args.opponent == "relay")
            if move is None:
                break
        duration = time.monotonic() - began
        san = board.san(move)
        play(board, move.uci())
        content = pgn(board, black=label, seed=seed)
        _checkpoint(output, content, previous)
        previous = content
        played.append(
            dict(
                ply=board.ply(),
                actor="TCFD 12" if white else label,
                uci=move.uci(),
                san=san,
                seconds=duration,
                search=player.last if white else None,
            )
        )
        print(f"{board.ply():3d}  {played[-1]['actor']}  {san}  {move.uci()}", flush=True)
    snapshot = state(board)
    receipt = dict(
        white="TCFD 12",
        black=label,
        seed=seed,
        resumed_after=start,
        requests=requests,
        training=player.training,
        setup_seconds=setup,
        turns=played,
        **snapshot,
    )
    if args.json:
        with args.json.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    print(snapshot["result"], snapshot["termination"] or "暫停", output)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    rivals = parser.add_mutually_exclusive_group()
    rivals.add_argument("--opponent", choices=("local", "human", "relay"), default="human")
    rivals.add_argument("--grok", action="store_true", help="向 xAI 傳送局面，可能產生費用")
    parser.add_argument("--model", help="明確指定 xAI 模型名稱")
    parser.add_argument("--max-requests", type=int, default=1, help="本次啟動最多幾件付費要求")
    parser.add_argument(
        "--max-plies", type=int, default=240, help="本次最多新增幾手，雙方各走算兩手"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", type=Path, help="本程式輸出的完整 PGN")
    parser.add_argument("--out", type=Path, help="新 PGN，續局時預設更新原 PGN")
    parser.add_argument("--json", type=Path, help="選填，另存本次執行紀錄")
    args = parser.parse_args(argv)
    if bool(args.model) != args.grok:
        parser.error("xAI 對局需同時指定 --grok 及 --model。")
    if not 1 <= args.max_requests <= 100 or not 1 <= args.max_plies <= MAX_PLIES:
        parser.error("請設定 1 到 100 次請求及 1 到 800 手。")
    try:
        run(args)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"已停止。{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("已停止。可從上一次寫入的 PGN 續局。", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
