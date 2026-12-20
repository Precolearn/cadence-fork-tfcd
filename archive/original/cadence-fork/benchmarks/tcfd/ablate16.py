"""Counterfactual fixed-risk control, using the very same frozen modules and charge."""

import argparse
import time
from pathlib import Path

from . import arena16, strategy16, transfer14, transfer16
from .budget16 import Allocator
from .depth14 import digest, read, write


class Neutral(Allocator):
    def risk(self, trace, width, cap):
        super().risk(trace, width, cap)
        return 0.5


def predict(root, follow):
    model = root / "arena/model"
    before = transfer16._identity(model)
    player = strategy16.Player(model=model)
    player.allocator = Neutral(model)
    rows = {}
    while True:
        done = 0
        for n in arena16.IDS:
            data, end = arena16.load(root / "arena" / f"game{n}")
            done += int(data["state"] == "over")
            for t, step, b in transfer16._cases(data, end):
                if (n, t) in rows or b.legal_moves.count() == 1:
                    continue
                m = player.choose(b)
                result = player.last
                rows[n, t] = dict(
                    game=n,
                    round=t,
                    ply=b.ply() + 1,
                    fen=b.fen(),
                    prefix=[a.uci() for a in b.move_stack],
                    choices=dict(
                        fixed=dict(uci=m.uci(), search=result), agent=dict(uci=step["uci"])
                    ),
                )
        if done == len(arena16.IDS):
            break
        if not follow:
            raise ValueError("incomplete tournament")
        time.sleep(12)
    if before != transfer16._identity(model):
        raise ValueError("controller changed during experiment")
    write(root / "neutral.json", dict(identity=before, rows=[rows[k] for k in sorted(rows)]))


def score(root):
    frozen = read(root / "neutral.json")
    primary = read(root / "transfer.json")
    if frozen["identity"] != primary["identity"]:
        raise ValueError("different models")
    original = primary["rows"]
    incomplete = []
    for other, case in zip(frozen["rows"], original, strict=True):
        if any(other[k] != case[k] for k in ("game", "round", "ply", "fen", "prefix")):
            raise ValueError("position mismatch")
        fixed = other["choices"]["fixed"]
        if fixed["search"]["leaves"] > strategy16.BUDGET:
            raise ValueError("budget overrun")
        matches = [a for a in case["choices"].values() if a["uci"] == fixed["uci"]]
        if matches:
            for key in ("loss_cp", "success", "major"):
                fixed[key] = matches[0][key]
        else:
            other["prefix"] = tuple(other["prefix"])
            incomplete.append(other)
    evaluations, _ = (
        transfer14._score(root / "arena", incomplete, None) if incomplete else ([], None)
    )

    def summary(sample):
        pairs = [
            (x["choices"]["16"], y["choices"]["fixed"])
            for x, y in zip(original, frozen["rows"], strict=True)
            if not sample or x["round"] in transfer16.ROUNDS
        ]
        return dict(
            n=len(pairs),
            active=sum(a["success"] for a, b in pairs),
            neutral=sum(b["success"] for a, b in pairs),
            changed=sum(a["uci"] != b["uci"] for a, b in pairs),
            better=sum(a["success"] and not b["success"] for a, b in pairs),
            worse=sum(b["success"] and not a["success"] for a, b in pairs),
            fixed_leaves=sum(b["search"]["leaves"] for a, b in pairs),
        )

    return dict(
        source=digest(root / "neutral.json"),
        all=summary(False),
        sample=summary(True),
        evaluations=evaluations,
        loss_cp=[x["choices"]["fixed"]["loss_cp"] for x in frozen["rows"]],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--follow", action="store_true")
    args = p.parse_args()
    if not (args.dir / "neutral.json").exists():
        predict(args.dir, args.follow)
    if args.follow:
        while not (args.dir / "transfer.json").exists():
            time.sleep(5)
        time.sleep(1)
    result = score(args.dir)
    write(args.dir / "ablation.json", result)
    print(result["all"], result["sample"])


if __name__ == "__main__":
    main()
