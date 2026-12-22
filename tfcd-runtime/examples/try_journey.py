"""Receive a public sample, teach two names, seek missing skills and reuse them after reopening."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tfcd.home import Home
from tfcd.imu import HEADER
from tfcd.inlet import demo_data
from tfcd.journal import initialize, journal
from tfcd.monitor import Receiver
from tfcd.trace import ensure


def observe(app, state, op, **params):
    return app.apply(
        dict(action="scene", op=op, index=0, source="live", version=state["version"], **params)
    )


def emit(**record):
    print(json.dumps(record, ensure_ascii=False))


def demo(root):
    initialize(root)
    request = dict(
        example=False, link=0, queries=[dict(names=["海"], big=True), dict(names=["岸"], big=False)]
    )
    with journal(root) as db:
        app = Home(db, 200, root)
        replies = []
        Receiver(app, "packed", 0, 12, replies.append).run(io.BytesIO(HEADER + demo_data()[: 96 * 700]))
        before = db.current
        s = app.apply(dict(action="scene", op="open"))
        ensure(s["memory"]["source"] == "live" and replies[-1]["saved"] == 96, "unexpected source")
        # Explicit supervision. The four cells give two consistent pairs of examples.
        for word, cell in (("海", 19), ("海", 22), ("岸", 1), ("岸", 14)):
            s = observe(app, s, "point", word=word, cell=cell)
        cold = observe(app, s, "journey_detail", **request)
        ensure(not cold["series"]["times"], "unexpected answer without learning")
        emit(seconds=replies[-1]["saved"], before=cold["series"]["status"])
        learned = observe(app, s, "pursue", **request)
        r = learned["series"]
        ensure(
            r["times"] == (62, 38) and r["added"] and r["tried"] and not learned["physical_authority"],
            "failed to learn",
        )
        emit(
            lessons=r["added"],
            attempts=r["tried"],
            order=r["times"],
            consulted=r["parts"][0]["detail"]["reads"],
        )
        ensure(db.current == before, "exercise altered source")
    with journal(root) as db:
        app = Home(db, 200, root)
        s = app.apply(dict(action="scene", op="open"))
        again = observe(app, s, "pursue", **request)
        r = again["series"]
        ensure(
            again["version"] == s["version"] == learned["version"] and r["times"] == (62, 38),
            "reloaded state",
        )
        emit(reopened=True, order=r["times"], lessons=r["added"], attempts=r["tried"])
        state = observe(app, again, "journey", goal="forecast")
        line = state["journey"]
        latest = line["past"][-1]
        ensure(
            db.current == before and line["learned"] > again["journey"]["learned"],
            "source changed or no movement",
        )
        emit(
            attempts=line["learned"],
            hits=line["totals"]["hits"],
            used=line["totals"]["used"],
            checked=line["totals"]["checks"],
            last=latest["source"],
            recent=len(line["past"]),
        )


if __name__ == "__main__":
    with TemporaryDirectory(prefix="tfcd-journey-") as folder:
        demo(Path(folder) / "mind")
