"""Render scored TCFD 15 KQK cases and validated continuations, entirely offline."""

import argparse
import json
import math
from pathlib import Path

import chess
import chess.svg

from . import ladder14, watch12
from .depthview14 import line

ARMS = ("v14", "matched", "v15", "agent")
SETS = ("ladder", "ladder2")


def _cost(arm):
    values = arm.get("cost") or {}
    result = {}
    for key in ("leaves", "nodes", "cpu_s"):
        x = values.get(key)
        if x is not None and (
            type(x) not in (int, float)
            or x < 0
            or not math.isfinite(x)
            or (key != "cpu_s" and type(x) is not int)
        ):
            raise ValueError("invalid search cost")
        result[key] = x
    return result


def _answer(reference, item):
    if any(reference[field] != item[field] for field in ("id", "depth", "fen", "uci")):
        raise ValueError("unpaired result")
    board = chess.Board(reference["fen"])
    move = item["answer"]
    legal = {m.uci(): m for m in board.legal_moves}
    if item["legal"] is not (move in legal) or item["correct"] is not (move == reference["uci"]):
        raise ValueError("incorrect grade")
    san = move
    if move in legal:
        san = board.san(legal[move])
        board.push(legal[move])
    return dict(
        ok=item["correct"],
        legal=item["legal"],
        move=san,
        uci=move if move in legal else None,
        fen=board.fen(),
    )


def _payload(report, table):
    scores = report["scores"]
    if set(scores) != set(SETS):
        raise ValueError("expected both evaluation sets")
    cases, costs = [], {}
    for source in SETS:
        arms = scores[source]
        if set(arms) != set(ARMS):
            raise ValueError("expected four arms")
        costs[source] = {name: _cost(arms[name]) for name in ARMS}
        groups = [arms[name]["cases"] for name in ARMS]
        if not groups[0]:
            raise ValueError("empty evaluation set")
        for i, batch in enumerate(zip(*groups, strict=True), 1):
            case = batch[0]
            if case["id"] != i or case["depth"] not in ladder14.DEPTHS:
                raise ValueError("invalid case identity or distance")
            path = line(case["fen"], case["depth"], table)
            if path[1]["uci"] != case["uci"]:
                raise ValueError("first move disagrees with retrograde proof")
            answers = {name: _answer(case, row) for name, row in zip(ARMS, batch, strict=True)}
            cases.append(dict(set=source, id=i, d=case["depth"], line=path, arms=answers))
    gate = report["gate"]
    if type(gate["passed"]) is not bool or not -1 <= gate["deep_lower"] <= 1:
        raise ValueError("invalid gate")
    return dict(
        cases=cases,
        costs=costs,
        gate=dict(passed=gate["passed"], deep_lower=gate["deep_lower"]),
        pieces={k: chess.svg.piece(chess.Piece.from_symbol(k)) for k in "KQkq"},
    )


def render(root):
    """Consume the final depth report only. No access to answer or prediction files."""
    report = json.loads((root / "depth.json").read_bytes())
    table, _ = ladder14.solve()
    template = Path(__file__).with_suffix(".html").read_text("utf-8")
    return template.replace("{{payload}}", watch12._inline(_payload(report, table)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    args = parser.parse_args()
    (args.dir / "depth.html").write_text(render(args.dir), "utf-8")
