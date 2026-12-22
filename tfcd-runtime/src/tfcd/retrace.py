"""Optional reverse demonstration before a simulated preview; never an identity test."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .viewpoint import SOURCES, Motion, motion
from .vision import describe, interpret

if TYPE_CHECKING:
    from .lab import Lab


def agree(first: Motion, back: Motion) -> bool:
    return bool(first.directions) and first.directions == tuple(-d for d in reversed(back.directions))


def exchange(app: Lab, message: dict[str, Any]) -> dict[str, Any]:
    if (
        set(message) != {"action", "source", "sha256", "line", "back"}
        or message["action"] != "retrace"
        or app.revoked
        or message["source"] not in SOURCES
        or message["sha256"] != app.owner.current.digest
    ):
        raise ValueError("invalid or stale paired observations")
    app.token = None
    app.dialogue.previous = None
    src = message["source"]
    first = motion(message["line"])
    back = motion(message["back"])
    if agree(first, back):
        record = interpret(app, src, first)
        record["retraced"] = True
    else:
        reason = first.reason or back.reason or "第二次沒有沿原路返回，請重新示範。"
        record = dict(
            kind="abstain", text=reason, keys=[], path=[], retraced=False, physical_authority=False
        )
    return dict(view=app.view(), alignment=describe(app, src), answer=record)
