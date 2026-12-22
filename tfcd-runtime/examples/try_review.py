"""Show an apparently settled answer turning stale, acquire new evidence and reopen it."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tfcd.home import Home
from tfcd.journal import initialize, journal
from tfcd.trace import ensure


def scene(app, state, op, **params):
    return app.apply(
        dict(action="scene", op=op, source="sample", index=0, version=state["version"], **params)
    )


def demo(root):
    initialize(root)
    query = dict(link=0, example=True, queries=[])
    with journal(root) as db:
        app = Home(db, 200, root)
        start = app.apply(dict(action="scene", op="open"))
        state = scene(app, start, "pursue", **query)
        ensure(state["series"]["times"] == (24, 40), "did not acquire first direction")
        for _ in range(32 - state["journey"]["learned"]):
            state = scene(app, state, "journey", goal="one")
        old = scene(app, state, "journey_detail", **query)
        ensure(
            old["series"]["times"] == (24, 40) and old["journey"]["learned"] == 32,
            "missing outdated answer",
        )
        fresh = scene(app, old, "verify_order", **query)
        row = fresh["series"]
        details = row["inspection"]
        ensure(
            not fresh["physical_authority"]
            and details["prior"] is False
            and details["direction"] is True
            and row["times"] == (40, 24)
            and fresh["journey"]["learned"] == 32
            and row["extra"] == len(details["steps"]) == 8,
            "could not revise",
        )
        print(
            json.dumps(
                dict(
                    at=details["at"],
                    before=old["series"]["times"],
                    after=row["times"],
                    attempts=row["extra"],
                    remaining=details["steps"][-1]["remaining"],
                )
            )
        )
    with journal(root) as db:
        app = Home(db, 200, root)
        reopened = app.apply(dict(action="scene", op="open"))
        again = scene(app, reopened, "verify_order", **query)
        ensure(
            again["series"]["times"] == row["times"]
            and not again["series"]["extra"]
            and again["version"] == fresh["version"],
            "repeated a review",
        )
        later = scene(app, again, "journey", goal="one")
        checked = scene(app, later, "verify_order", **query)
        r = checked["series"]
        ensure(r["extra"] > 0 and r["inspection"]["at"] == 33, "reused an expired review")
        print(
            json.dumps(
                dict(
                    reopened=again["series"]["times"],
                    repeat=again["series"]["extra"],
                    next_attempts=r["extra"],
                    next_at=r["inspection"]["at"],
                )
            )
        )


if __name__ == "__main__":
    with TemporaryDirectory(prefix="tfcd-review-") as tmp:
        demo(Path(tmp) / "notebook")
