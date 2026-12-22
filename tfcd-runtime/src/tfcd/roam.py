"""Spend a bounded number of teaching or simulation turns in a local TFCD lab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .journal import initialize, journal
from .lab import Lab, default_store
from .pattern_action import COURSES, matchable
from .pattern_book import WORDS
from .worlds import NAMES


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=default_store())
    p.add_argument("--seed", type=int, choices=range(200, 220), default=200)
    take = p.add_mutually_exclusive_group()
    take.add_argument("--steps", type=int, help="autonomous course with a scripted teacher")
    take.add_argument("--learn", choices=tuple(COURSES), help="finish one scripted lesson")
    take.add_argument("--goal", help="try a learned word in a simulator")
    pair = p.add_mutually_exclusive_group()
    pair.add_argument("--also")
    pair.add_argument("--without")
    p.add_argument("--world", choices=["auto", *NAMES])
    p.add_argument(
        "--copy", type=int, choices=range(3, 8), help="require the latest personal order of this length"
    )
    p.add_argument("--avoid", nargs=2, type=int, choices=range(5))
    args = p.parse_args()
    if (
        any(k is not None for k in (args.also, args.without, args.world, args.copy, args.avoid))
        and not args.goal
    ):
        p.error("use --goal with modifiers")
    if args.steps is not None and not 1 <= args.steps <= 512:
        p.error("choose one to 512 turns")
    try:
        if not args.store.exists():
            args.store.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            initialize(args.store)
        with journal(args.store) as j:
            lab = Lab(j, args.seed)

            def request(op: str, **extra: Any) -> dict[str, Any]:
                v = lab.apply(dict(action="pattern", op=op, sha256=j.current.digest, **extra))
                event = v["event"]
                recent = v["recent"]
                result = dict(
                    event=event,
                    focus=v["focus"],
                    summary=v["summary"],
                    lessons=v["lessons"],
                    attempts=v["attempts"],
                    completed=v["completed"],
                    resolved=v["resolved"],
                    sha256=v["sha256"],
                    physical_authority=v["physical_authority"],
                )
                if not event:
                    result["words"] = v["words"]
                elif "tick" in event:
                    result["trial"] = recent[0]
                print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
                return v

            if args.steps:
                for _ in range(args.steps):
                    result = request("advance")
                    if result["event"]["kind"] not in ("example", "travel"):
                        return 1
            elif args.learn:
                v = lab.apply(dict(action="pattern", op="open"))
                if len(v["words"]) >= WORDS and not lab.mind.patterns.get(args.learn).labels:
                    raise ValueError("no word slots")
                if not matchable(lab.mind.patterns.get(args.learn), COURSES[args.learn]):
                    raise ValueError("this term has manual labels")
                if not lab.mind.patterns.get(args.learn).ask():
                    request("read", word=args.learn)
                while lab.mind.patterns.get(args.learn).ask():
                    request("example", word=args.learn)
            elif args.goal:
                out = request(
                    "travel",
                    word=args.goal,
                    world=args.world or "auto",
                    second=args.also or args.without or "",
                    negate=args.without is not None,
                    copy=args.copy or 0,
                    avoid=args.avoid,
                )
                if out["event"]["kind"] != "travel":
                    return 1
            else:
                book = lab.mind.patterns
                request("read", word=book.words[-1].word if book.words else "歸巢")
    except (OSError, ValueError, RuntimeError, TypeError, ArithmeticError, KeyError) as e:
        p.error(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
