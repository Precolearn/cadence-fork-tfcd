"""Teach through simulator paths. By default this command only reads the current book."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .journal import initialize, journal
from .lab import Lab, default_store
from .utterance import CAP, LIMIT, direction, spelling
from .worlds import NAMES


def send(lab: Lab, op: str, **kw: Any) -> dict[str, Any]:
    req = dict(action="utter", op=op, **kw)
    if op not in ("open", "read", "minus"):
        req.setdefault("sha256", lab.owner.current.digest)
    return lab.apply(req)


def teach(lab: Lab, n: int) -> dict[str, Any]:
    if type(n) is not int or not 1 <= n <= CAP:
        raise ValueError("expected a bounded number of lessons")
    asked = []
    visits = 0
    for _ in range(3 * n + 2):
        event = send(lab, "study")
        if event["status"] == "calibrated":
            visits += 1
            if not event["book"]["ready"]:
                break
        elif event["status"] == "study":
            asked.append(event["record"]["sentence"])
            if len(asked) == n:
                break
        else:
            break
    return dict(**event, demonstrations=asked, explorations=visits)


def interact(lab: Lab, world: str, text: str, example: str | None = None) -> dict[str, Any]:
    q = spelling(text)
    if example is None:
        answer = send(lab, "read", text=q)
        if not answer["meaning"]["can_plan"]:
            return answer
        steps = len(answer["meaning"]["moves"])
    else:
        lab.mind.writing.eligible(q, example)
        steps = len(direction(example))
    if not 1 <= steps <= LIMIT:
        raise ValueError("utterance too long")
    if not lab.mind.ready(world) or lab.active != world or lab.mind.trial_budget < steps:
        event = send(lab, "explore", world=world)
        if not event["book"]["ready"]:
            return event
    if example is not None:
        preview = send(lab, "show", text=q, goals=example)
    else:
        preview = send(lab, "plan", text=q)
    return send(lab, "accept", token=preview["preview"]["token"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=default_store())
    p.add_argument("--seed", type=int, default=200)
    p.add_argument("--world", choices=NAMES, default="track")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--study", type=int, metavar="N")
    modes.add_argument("--teach", nargs=2, metavar=("TEXT", "DIRECTIONS"))
    modes.add_argument("--ask", metavar="TEXT")
    modes.add_argument("--try", dest="perform", metavar="TEXT")
    modes.add_argument("--reuse", nargs=2, metavar=("TEXT", "ROUTINE"))
    modes.add_argument("--remove", type=int, metavar="TICK")
    args = p.parse_args(argv)
    path = args.store
    if not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        initialize(path)
    with journal(path) as owner:
        lab = Lab(owner, args.seed)
        try:
            if args.study is not None:
                report = teach(lab, args.study)
            elif args.teach:
                report = interact(lab, args.world, *args.teach)
            elif args.perform is not None:
                report = interact(lab, args.world, args.perform)
            elif args.ask is not None:
                report = send(lab, "read", text=args.ask)
            elif args.reuse:
                report = send(lab, "reuse", text=args.reuse[0], label=args.reuse[1])
            elif args.remove is not None:
                report = send(lab, "remove", tick=args.remove)
            else:
                report = send(lab, "open")
        except ValueError as ex:
            p.error(str(ex))
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
