"""Postgame sensitivity to concessions. Does not override an actual resignation."""

import argparse
from contextlib import ExitStack
from pathlib import Path

from . import arena14, depth14, judge12, review14


def examine(folder, engine=None, nodes=100000):
    games = review14._finished(folder, False)
    if set(games) != set(arena14.IDS):
        raise ValueError("expected complete series")
    rows = []
    executable = judge12.find_engine(engine)
    with ExitStack() as stack:
        referee = review14._engine(stack, executable)
        for number, (data, b) in games.items():
            if not data["resignation"]:
                continue
            if arena14._answer(folder, data, b) != data["resignation"]:
                raise ValueError("unverified concession")
            # Side to move is always the conceding agent. Report the opposite POV.
            probe = judge12._search(referee, b, list(b.legal_moves), nodes)
            rows.append(
                dict(
                    game=number,
                    fen=b.fen(),
                    tcfd_cp=-probe["cp"],
                    tcfd_mate=None if probe["mate"] is None else -probe["mate"],
                    best_defense=b.san(b.parse_uci(probe["uci"])),
                    raw=probe,
                )
            )
        return dict(
            rows=rows,
            engine=referee.id["name"],
            engine_sha256=depth14.digest(Path(executable)),
            limit=nodes,
            threads=1,
            hash_mib=16,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine")
    args = parser.parse_args()
    depth14.write(args.out, examine(args.dir, args.engine))
