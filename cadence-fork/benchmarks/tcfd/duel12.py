"""TCFD 12 vs a separate Codex subagent. Spectators have no move endpoint."""

import argparse
import json
import time
from pathlib import Path

import chess

from benchmarks.tcfd import arena12 as store
from benchmarks.tcfd import chess12 as rules


def _publish(folder, data, board, state, reason=None):
    data.update(state=state, reason=reason, updated=time.time())
    store.write(folder / "match.json", json.dumps(data, indent=2) + "\n")
    store.write(folder / "game.pgn", rules.pgn(board, black=store.AGENT))


def prepare(folder):
    with store.exclusive(folder):
        if any(p.name != "writer.lock" for p in folder.iterdir()):
            raise ValueError("use a new game directory")
        data = dict(version=1, opponent="agent", model=None, cap=0, moves=[], requests=[])
        _publish(folder, data, chess.Board(), "ready")


def _load(folder):
    data, board = store.load(folder / "match.json")
    if data.get("opponent") != "agent":
        raise ValueError("not an agent game")
    return data, board


def _reply_file(folder, ply):
    return folder / "replies" / f"{ply:04d}.uci"


def submit(folder, ply, uci):
    """Bind a single immutable agent response to one legal position."""
    with store.exclusive(folder / "replies"):
        data, board = _load(folder)
        if data["state"] != "thinking" or board.turn or board.ply() != ply:
            raise ValueError("not this turn")
        move = rules._validate(board, uci)
        path = _reply_file(folder, ply)
        if path.exists() or path.is_symlink():
            raise ValueError("already answered")
        store.write(path, move.uci() + "\n")


def read_turn(folder, after=-1, timeout=90):
    """Return only public game information to the black player."""
    deadline = time.monotonic() + timeout
    while True:
        data, board = _load(folder)
        if data["state"] in ("over", "paused") or (
            data["state"] == "thinking" and not board.turn and board.ply() > after
        ):
            print(data["state"], "ply", board.ply(), board.result(claim_draw=True))
            print(board)
            print(board.fen())
            print(board.root().variation_san(board.move_stack))
            if data["state"] == "thinking":
                print("legal:", " ".join(sorted(m.uci() for m in board.legal_moves)))
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("waiting for next turn")
        time.sleep(0.15)


def play(folder, delay=2.8):
    with store.exclusive(folder):
        data, board = _load(folder)
        if rules.outcome(board):
            _publish(folder, data, board, "over")
            return
        player = rules.Player(21)
        try:
            while not rules.outcome(board):
                _publish(folder, data, board, "thinking")
                start = time.monotonic()
                white = board.turn
                if white:
                    move = player.choose(board.copy())
                    elapsed = time.monotonic() - start
                    time.sleep(delay)
                else:
                    path = _reply_file(folder, board.ply())
                    while not path.is_file():
                        time.sleep(0.1)
                    move = rules._validate(board, path.read_text("utf-8").strip())
                    elapsed = time.monotonic() - start
                san = board.san(move)
                rules.play(board, move.uci())
                data["moves"].append(
                    dict(
                        uci=move.uci(),
                        seconds=round(elapsed, 5),
                        at=time.time(),
                        leaves=player.last["leaves"] if white else None,
                    )
                )
                _publish(folder, data, board, "over" if rules.outcome(board) else "moved")
                print(board.ply(), "TCFD" if white else "Codex", san, flush=True)
        except (KeyboardInterrupt, Exception):
            data, board = _load(folder)
            if data["state"] != "over":
                _publish(folder, data, board, "paused", "stopped")
            raise


def verify(folder):
    """Recompute White's choices and check Black's receipts against the final PGN."""
    data, board = _load(folder)
    saved, seed, black = rules.resume(folder / "game.pgn")
    if (
        data["state"] != "over"
        or not rules.outcome(board)
        or seed != 21
        or black != store.AGENT
        or board.move_stack != saved.move_stack
    ):
        raise ValueError("mismatched or unfinished game")
    player = rules.Player(seed)
    cursor = chess.Board()
    expected = set()
    for row, move in zip(data["moves"], board.move_stack, strict=True):
        if cursor.turn:
            witness = player.choose(cursor.copy())
            leaves = player.last["leaves"]
        else:
            path = _reply_file(folder, cursor.ply())
            expected.add(path)
            witness = rules._validate(cursor, path.read_text(encoding="utf-8"))
            leaves = None
        if move != witness or row["leaves"] != leaves:
            raise ValueError(f"move mismatch at ply {cursor.ply() + 1}")
        cursor.push(move)
    if expected != set((folder / "replies").glob("*.uci")):
        raise ValueError("extra reply")
    return dict(
        white=board.ply() - len(expected), black=len(expected), result=saved.result(claim_draw=True)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--play", action="store_true")
    mode.add_argument("--turn", action="store_true")
    mode.add_argument("--reply", nargs=2, metavar=("PLY", "UCI"))
    args = parser.parse_args()
    if args.prepare:
        prepare(args.dir)
    elif args.verify:
        print(json.dumps(verify(args.dir)))
    elif args.play:
        play(args.dir)
    else:
        after = -1
        if args.reply:
            after = int(args.reply[0])
            submit(args.dir, after, args.reply[1])
        read_turn(args.dir, after)


if __name__ == "__main__":
    main()
