"""Self-contained depth dashboard with independently validated optimal continuations."""

import argparse
from pathlib import Path

import chess
import chess.svg

from . import depth14, ladder14, watch12


def remaining(board, attacker, table):
    if not board.queens:
        return None
    coords = (board.king(attacker), chess.lsb(board.queens), board.king(not attacker))
    return table.get((ladder14.canonical(*coords), board.turn == attacker))


def line(fen, expected, table):
    board = chess.Board(fen)
    attacker = board.turn
    frames = [dict(fen=fen)]
    for distance in range(expected, 0, -1):
        if remaining(board, attacker, table) != distance:
            raise ValueError("distance mismatch")
        options = []
        for move in board.legal_moves:
            board.push(move)
            length = remaining(board, attacker, table)
            board.pop()
            if length == distance - 1:
                options.append(move)
        if (len(frames) == 1 and len(options) != 1) or not options:
            raise ValueError("ambiguous or missing first move")
        move = min(options, key=lambda m: m.uci())
        san = board.san(move)
        board.push(move)
        frames.append(dict(fen=board.fen(), san=san, uci=move.uci()))
    if not board.is_checkmate():
        raise ValueError("not a finished proof")
    return frames


def render(root):
    report = depth14.read(root / "depth.json")
    table, _ = ladder14.solve()
    cases = []
    for source, scores in report["scores"].items():
        for i, c in enumerate(scores["v14"]["cases"]):
            best = line(c["fen"], c["depth"], table)
            if best[1]["uci"] != c["uci"]:
                raise ValueError("answer mismatch")
            row = dict(set=source, id=c["id"], d=c["depth"], line=best, arms={})
            for k, grade in scores.items():
                answer = grade["cases"][i]
                if answer["fen"] != c["fen"]:
                    raise ValueError("unpaired result")
                b = chess.Board(c["fen"])
                san = answer["answer"]
                if answer["legal"]:
                    m = b.parse_uci(san)
                    san = b.san(m)
                    b.push(m)
                row["arms"][k] = dict(
                    ok=answer["correct"], legal=answer["legal"], move=san, fen=b.fen()
                )
            cases.append(row)
    pieces = {k: chess.svg.piece(chess.Piece.from_symbol(k)) for k in "KQkq"}
    html = Path(__file__).with_suffix(".html").read_text()
    return (
        html.replace("{{cases}}", watch12._inline(cases))
        .replace("{{pieces}}", watch12._inline(pieces))
        .replace("{{gate}}", watch12._inline(report["gate"]))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, type=Path)
    args = parser.parse_args()
    (args.dir / "depth.html").write_text(render(args.dir))
