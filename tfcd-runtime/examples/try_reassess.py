"""Revisit two events using a direction learned despite six false reports."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tfcd.door_review import inspect_order
from tfcd.home import Home
from tfcd.journal import initialize, journal
from tfcd.trace import ensure


def lookup(folder):
    with journal(folder) as db:
        app = Home(db, 200, folder)
        status = app.apply(dict(action="scene", op="open"))
        result = app.apply(
            dict(
                action="scene",
                op="reassess",
                source="sample",
                index=0,
                version=status["version"],
                example=True,
                link=0,
                queries=[],
            )
        )
        ensure(not result["physical_authority"] and not result["journey"]["learned"], "different lesson")
        return result


def run(folder):
    initialize(folder)
    first = lookup(folder)
    entry = first["series"]
    review = entry["inspection"]
    errors = [
        i + 1
        for i, s in enumerate(review["steps"])
        if s["reported"] is not None and s["actual"] != s["reported"]
    ]
    ensure(errors == [1, 2, 3, 6, 7, 8] and review["changed_at"] == 4, "wrong schedule")
    ensure(
        entry["times"] == (24, 40)
        and entry["extra"] == 12
        and review["direction"] is False
        and review["dwell"] == 0,
        "expected a forced change",
    )
    ensure(
        review["history"][-1] == dict(forward=2, backward=0, fixed=0, guess=None), "unexplained answer"
    )
    inspect_order.cache_clear()
    second = lookup(folder)
    ensure(
        second["version"] == first["version"]
        and second["series"]["extra"] == 0
        and second["series"]["inspection"] == review,
        "different after reopen",
    )
    print(
        json.dumps(
            dict(
                errors=errors,
                changed_after=review["changed_at"],
                rooms=entry["extra"],
                final=review["history"][-1],
                seconds=entry["times"],
                reopened=second["series"]["extra"],
            )
        )
    )


if __name__ == "__main__":
    with TemporaryDirectory(prefix="tfcd-reassess-") as tmp:
        run(Path(tmp) / "notebook")
