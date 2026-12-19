"""Render scored TCFD 16 KQK cases and validated continuations, entirely offline."""

import argparse
import json
import math
from pathlib import Path

import chess
import chess.svg

from . import ladder14, watch12
from .depthview14 import line
from .depthview15 import _answer, _cost

ARMS = ("v14", "v15", "v16", "agent")
SETS = ("ladder", "ladder2")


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
    primary = {}
    for key in ("all", "deepest"):
        selected = [c for c in cases if key == "all" or c["d"] == 7]
        entry = gate["paired"]["v14"][key]
        changes = [int(c["arms"]["v16"]["ok"]) - int(c["arms"]["v14"]["ok"]) for c in selected]
        if (
            len(changes) != entry["n"]
            or changes.count(1) != entry["gains"]
            or changes.count(-1) != entry["losses"]
            or not changes
            or not math.isclose(sum(changes) / len(changes), entry["delta"])
            or not -1 <= entry["lower95"] <= 1
            or entry["noninferior"] is not (entry["lower95"] > -0.05)
        ):
            raise ValueError("inconsistent primary comparison")
        primary[key] = entry
    return dict(
        cases=cases,
        costs=costs,
        gate=dict(passed=gate["passed"], deep_lower=gate["deep_lower"], primary=primary),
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
