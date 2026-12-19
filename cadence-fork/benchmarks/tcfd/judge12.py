"""Audit a TCFD 12 PGN after play with a separate, local Stockfish referee."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import chess
import chess.engine

from . import chess12

NODES = 10_000
MATE = 10_000
GOOD = 50
BLUNDER = 150
WINDOW = 4
REBOUND = 100

DEFINITIONS = {
    "planning": "己方連續 4 次選擇，累計損失 ≤150 cp 的視窗比例。",
    "memory": "局面重現時沿用上次佳著，或改掉上次劣著並達標（≤50 cp）的比例。",
    "counterfactual": "相對引擎挑選的另一合法著，損失 ≤50 cp 的比例。",
    "recovery": "單手損失 ≥150 cp 後，己方下 2 次選擇累計損失 ≤100 cp 的比例。",
}


def _count(values):
    eligible = [v for v in values if v is not None]
    return [sum(eligible), len(eligible)]


def summarize(rows):
    """Attach each verdict to the decision starting its window. Censor incomplete windows."""
    summary = {}
    for side in ("white", "black"):
        own = [row for row in rows if row["side"] == side and row["loss_cp"] is not None]
        prior = {}
        for i, row in enumerate(own):
            row["counterfactual"] = row["loss_cp"] <= GOOD
            window = own[i : i + WINDOW]
            row["planning"] = (
                sum(r["loss_cp"] for r in window) <= BLUNDER if len(window) == WINDOW else None
            )
            next_two = own[i + 1 : i + 3]
            row["recovery"] = (
                sum(r["loss_cp"] for r in next_two) <= REBOUND
                if row["loss_cp"] >= BLUNDER and len(next_two) == 2
                else None
            )
            # Legal en passant and castling rights matter. Clock fields are excluded.
            key = tuple(row["fen"].split()[:4])
            previous = prior.get(key)
            row["previous_ply"] = previous["ply"] if previous else None
            # Retain the previous good action, or correct a previously weak one.
            row["memory"] = None
            if previous:
                same = row["uci"] == previous["uci"]
                row["memory"] = row["counterfactual"] and same == previous["counterfactual"]
            prior[key] = row
        summary[side] = {k: _count(r[k] for r in own) for k in DEFINITIONS}
    return summary


def find_engine(engine=None):
    executable = engine or shutil.which("stockfish") or "/usr/games/stockfish"
    found = shutil.which(str(executable))
    if not found:
        raise FileNotFoundError("未找到 Stockfish，請用 --engine 指定本機執行檔。")
    return str(Path(found).resolve())


def _search(referee, board, moves, nodes):
    # A new UCI game clears the hash table before each search. Always use mover POV.
    # A node limit can interrupt iterative deepening mid-iteration. Discard score
    # bounds but charge the nodes, including any work after the last exact score.
    info = None
    searched = 0
    with referee.analysis(
        board, chess.engine.Limit(nodes=nodes), root_moves=moves, game=object()
    ) as stream:
        for entry in stream:
            searched = max(searched, entry.get("nodes", 0))
            if (
                entry.get("pv")
                and "score" in entry
                and not entry.get("lowerbound")
                and not entry.get("upperbound")
            ):
                info = entry
    if info is None:
        raise ValueError("未取得無上下界標記的棋力評估，請增加節點預算。")
    pv = info["pv"]
    if not pv or pv[0] not in moves:
        raise ValueError("引擎主變例與候選著不符。")
    score = info["score"].pov(board.turn)
    cp = score.score()
    if cp is None:
        cp = MATE if score > chess.engine.Cp(0) else -MATE
    else:
        cp = max(1 - MATE, min(cp, MATE - 1))
    return {
        "uci": pv[0].uci(),
        "cp": cp,
        "mate": score.mate(),
        "pv": [move.uci() for move in pv[:8]],
        "nodes": searched,
        "score_nodes": info.get("nodes"),
        "depth": info.get("depth"),
    }


def _probe(referee, board, move, nodes):
    child = board.copy()
    child.push(move)
    end = chess12.outcome(child)
    if end is None:
        return _search(referee, board, [move], nodes)
    return {
        "uci": move.uci(),
        "cp": MATE if end.winner == board.turn else 0,
        "mate": 1 if end.winner == board.turn else None,
        "pv": [move.uci()],
        "nodes": 0,
        "depth": 0,
        "score_nodes": 0,
        "terminal": end.termination.name.lower(),
    }


def _row(referee, board, move, nodes):
    others = [other for other in board.legal_moves if other != move]
    row = {
        "ply": board.ply() + 1,
        "side": "white" if board.turn else "black",
        "fen": board.fen(),
        "san": board.san(move),
        "uci": move.uci(),
        "legal_count": len(others) + 1,
        "alternative": None,
        "loss_cp": None,
        "actual_cp": None,
        "alternative_cp": None,
        **dict.fromkeys(DEFINITIONS),
    }
    if not others:
        return row
    # First nominate a different move, then give both candidates equal search budgets.
    nomination = _search(referee, board, others, nodes)
    alt_move = board.parse_uci(nomination["uci"])
    actual = _probe(referee, board, move, nodes)
    alternative = _probe(referee, board, alt_move, nodes)
    row.update(
        alternative=board.san(alt_move),
        actual_cp=actual["cp"],
        alternative_cp=alternative["cp"],
        loss_cp=max(0, alternative["cp"] - actual["cp"]),
        branches={"actual": actual, "alternative": alternative, "nomination": nomination},
    )
    return row


def evaluate(pgn_path, engine_path=None, *, nodes=NODES):
    """Read only a validated chess12 record. No API requests or changes to either player."""
    if type(nodes) is not int or not 1_000 <= nodes <= 1_000_000:
        raise ValueError("請設定每次搜尋 1,000 至 1,000,000 個節點。")
    game, seed, black, white = chess12.read_match(pgn_path)
    executable = find_engine(engine_path)
    pgn = chess12.pgn(game, white=white, black=black, seed=seed)
    rows = []
    board = chess.Board()
    # Analysis never needs network credentials. The PGN cannot choose the executable.
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot", "TEMP", "TMP") if k in os.environ}
    with chess.engine.SimpleEngine.popen_uci(executable, env=env, timeout=30) as referee:
        referee.configure({"Threads": 1, "Hash": 16})
        name = referee.id["name"]
        for move in game.move_stack:
            rows.append(_row(referee, board, move, nodes))
            board.push(move)
    end = chess12.outcome(board)
    return {
        "format": "tcfd12-chess-review-v1",
        "players": {"white": white, "black": black},
        "seed": seed,
        "pgn_sha256": hashlib.sha256(pgn.encode()).hexdigest(),
        "result": end.result() if end else "*",
        "engine": name,
        "engine_sha256": hashlib.sha256(Path(executable).read_bytes()).hexdigest(),
        "chess": chess.__version__,
        "nodes_per_search": nodes,
        "threads": 1,
        "hash_mib": 16,
        "definitions": DEFINITIONS,
        "note": "僅評估外顯棋步。分母為零代表缺測，無法推論內在思考或記憶機制。",
        "summary": summarize(rows),
        "rows": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", help="本機 Stockfish 執行檔")
    parser.add_argument("--nodes", type=int, default=NODES)
    args = parser.parse_args(argv)
    try:
        if args.out.exists() or args.out.is_symlink():
            raise ValueError("請指定未使用的報告檔名。")
        report = evaluate(args.game, args.engine, nodes=args.nodes)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except (ValueError, OSError, chess.engine.EngineError) as exc:
        parser.error(str(exc))
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
