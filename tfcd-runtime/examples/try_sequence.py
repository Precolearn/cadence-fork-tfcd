"""Learn two link directions by acting, then recall events in the requested order."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tfcd.home import Home
from tfcd.journal import initialize, journal


def demo(path: Path) -> None:
    initialize(path)
    with journal(path) as db:
        world = Home(db, 200, path)
        state = world.apply(dict(action="scene", op="open"))
        for op in ("explore", "study"):
            state = world.apply(
                dict(action="scene", op=op, source="sample", index=0, version=state["version"], count=32)
            )
        r = state["rooms"]
        print(
            json.dumps(
                dict(
                    tried=r["learned"],
                    hits=r["hits"],
                    remaining=r["remaining"],
                    order_bytes=r["saved"],
                    from_examples=state["scene"]["learned"],
                )
            )
        )
        stamp = state["version"]

    with journal(path) as db:
        world = Home(db, 200, path)
        restored = world.apply(dict(action="scene", op="open"))
        if restored["version"] != stamp or restored["rooms"] != r:
            raise ValueError("unexpected memory after reopen")

        def query(op, **values):
            got = world.apply(
                dict(action="scene", op=op, index=0, source="sample", version=stamp, **values)
            )
            if got["version"] != stamp or got["memory"]["names"] or got["physical_authority"]:
                raise ValueError("demo must leave training and names unchanged")
            return got

        scores = [
            query("inspect", exercise=i)["rooms"]["trial"]["outcome"] == "hit" for i in range(r["count"])
        ]
        print(json.dumps(dict(frozen=sum(scores), rooms=len(scores), reopened=True)))
        for i, label in enumerate(r["links"]):
            pair = query("sequence", example=True, link=i, queries=[])["series"]
            print(
                json.dumps(
                    dict(link=label["text"], order=pair["times"], in_recorded_order=pair["chronological"])
                )
            )


if __name__ == "__main__":
    with TemporaryDirectory(prefix="tfcd-sequence-") as directory:
        demo(Path(directory) / "journal")
