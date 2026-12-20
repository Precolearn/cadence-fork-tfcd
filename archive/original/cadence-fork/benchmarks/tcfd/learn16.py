"""Train the allocation reader exclusively from earlier tournament traces."""

import argparse
import time
from pathlib import Path

import numpy as np

from cadence import Brain

from .budget16 import signals
from .depth14 import digest, read, write


def trajectories(root):
    # The original, archived referee scores belong to the earlier tournament.
    for game in read(root / "review.json")["games"]:
        steps = read(root / "arena" / f"game{game['id']}" / "match.json")["moves"]
        for item in game["rows"]:
            if item["actor"] != "tcfd" or item["loss_cp"] is None:
                continue
            action = steps[item["ply"] - 1]
            if action["uci"] != item["uci"]:
                raise ValueError("mismatched archived move")
            trace = []
            for d, m, v, n in action["search"]["iterations"]:
                trace.append([d, m, v / 100, n])
                # A path was unreliable if it changed its first choice or
                # the final decision lost >50 centipawns in the archived audit.
                yield dict(
                    game=game["id"],
                    ply=item["ply"],
                    depth=d,
                    x=signals(
                        trace, item["legal_count"], 3239 if game["tcfd_version"] == 14 else 1619
                    ),
                    unstable=m != item["uci"],
                    failed=item["loss_cp"] > 50,
                )


def fit(rows, model):
    x = np.array([r["x"] for r in rows])
    y = np.asarray([int(r["unstable"] or r["failed"]) for r in rows])
    rng = np.random.default_rng(1621)
    size = min(y.sum(), len(y) - y.sum())
    if not size:
        raise ValueError("need both successful and unsuccessful paths")
    order = np.concatenate([rng.choice(np.where(y == c)[0], size, replace=False) for c in [0, 1]])
    rng.shuffle(order)
    brain = Brain.compose(inputs=x.shape[1], actions=2, modules=(48,), seed=1621)
    start = time.process_time()
    history = brain.fit(x[order], y[order], epochs=48, batch=64)
    model.mkdir(parents=True, exist_ok=True)
    checkpoint = brain.save(model / "risk.npz")
    return dict(
        samples=len(rows),
        per_class=int(size),
        failed=sum(r["failed"] for r in rows),
        unstable=sum(r["unstable"] for r in rows),
        risk=int(y.sum()),
        training_accuracy=history[-1],
        cpu_s=time.process_time() - start,
        digest=digest(checkpoint),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--dir", type=Path, required=True)
    args = parser.parse_args()
    dest = args.dir / "arena/model"
    records = args.dir / "trajectories.json"
    if (dest / "risk.npz").exists():
        parser.error("choose a fresh model directory")
    if args.source:
        write(records, list(trajectories(args.source)))
    stats = fit(read(records), dest)
    stats["records"] = digest(records)
    write(dest / "risk.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
