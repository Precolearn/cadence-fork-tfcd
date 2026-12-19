"""Recompute every white choice and gate, and check receipts without a chess engine."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from . import chess12, compare13, duel12, duel13, meter, strategy13


def _read(path):
    return json.loads(path.read_bytes())


def _update(root, index, previous):
    source = root / ("prior" if index == 1 else f"game{index}") / "game.pgn"
    board, seed, _, _ = chess12.read_match(source)
    after, verdict = strategy13.learn(board, seed, previous)
    receipt = _read(root / f"learn{index}.json")
    pair = receipt["meter"]
    duration = receipt["cpu_s"]
    expected = dict(
        verdict,
        seed=seed,
        after=after,
        meter=pair,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        joules=meter.interval(pair["start"], pair["stop"]),
        cpu_s=duration,
    )
    if (
        receipt != expected
        or not math.isfinite(duration)
        or duration < 0
        or pair["start"]["monotonic_ns"] >= pair["stop"]["monotonic_ns"]
        or _read(root / f"memory{index}.json") != after
    ):
        raise ValueError(f"invalid training receipt {index}")
    if index < 3 and after != _read(root / f"game{index + 1}" / "memory.json"):
        raise ValueError("next game did not use the approved memory")
    return receipt


def _inclusive(root, cost, updates):
    """Charge preparation, both live games and all intervening gate evaluations."""
    pairs = []
    for index, update in enumerate(updates, 1):
        pairs.append(update["meter"])
        if index < 3:
            moves = _read(root / f"game{index + 1}" / "match.json")["moves"]
            pairs.extend(row["meter"] for row in moves[::2])
    if any(
        a["stop"]["monotonic_ns"] > b["start"]["monotonic_ns"]
        for a, b in zip(pairs[:-1], pairs[1:], strict=True)
    ):
        raise ValueError("training and game intervals out of order")
    energy = meter.pool((p["start"], p["stop"], 0) for p in pairs)
    successes = cost["successes"]
    total = {key: cost["total"][key] + sum(r[key] for r in updates) for key in ("cpu_s", "leaves")}
    total["joules"] = energy["package_joules"]
    return dict(
        total=total,
        successes=successes,
        per_success={
            k: v / successes if successes and v is not None else None for k, v in total.items()
        },
    )


def verify(root):
    comparison = compare13.compare(root)
    if _read(root / "comparison.json") != comparison:
        raise ValueError("inconsistent comparison")
    updates = []
    games = []
    replay = {version: [] for version in comparison["versions"]}
    memory = strategy13.empty()
    prior = duel12.verify(root / "prior")
    for i, version in enumerate(compare13.ORDER, 1):
        samples = []
        games.append(duel13.verify(root / f"game{i}", replay_samples=samples))
        replay[version].extend(samples)
        if i <= 3:
            update = _update(root, i, memory)
            updates.append(update)
            memory = update["after"]
    offline = {}
    for version, pairs in replay.items():
        count = comparison["versions"][version]["cost"]["successes"]
        totals = meter.pool(
            (p["start"], p["stop"], count if i == 0 else 0) for i, p in enumerate(pairs)
        )
        offline[version] = dict(samples=pairs, **totals)
    cost = comparison["versions"]["13"]["cost"]
    return dict(
        format="tcfd13-audit-v1",
        prior=prior,
        games=games,
        updates=[u["reason"] for u in updates],
        through_game3=_inclusive(root, cost, updates[:2]),
        including_final_update=_inclusive(root, cost, updates),
        offline_replay_only=offline,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a fresh output path")
    result = verify(args.dir)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")
    print(result["games"], result["updates"])


if __name__ == "__main__":
    main()
