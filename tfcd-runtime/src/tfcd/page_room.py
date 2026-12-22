"""Optional format conversion around the original chronology and its queries."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from . import chronicle_room
from .chronicle import Chronicle
from .living import LIVE, Life
from .pages import PackedPages, Pages, StorageFull, convert
from .rhythm import number

if TYPE_CHECKING:
    from .lab import Lab


def switch(lab: Lab, request: dict[str, Any]) -> None:
    before = lab.mind
    if (
        set(request) != {"action", "op", "sha256"}
        or request["sha256"] != lab.owner.current.digest
        or lab.revoked
        or before.clock != lab.owner.current.tick
    ):
        raise ValueError("stale storage request")
    compact = request["op"] in ("compact", "deflate")
    state = before.living
    if state is None and compact:
        state = Life.create(live=True)
    if state is None or state.study.kind != LIVE or (not compact and before.chronicle is None):
        raise ValueError("a private stream with retained history is required")
    source = before.chronicle or Chronicle.attach(state)
    updated = convert(source, compact=compact, deflate=request["op"] == "deflate")
    if updated is before.chronicle:
        return
    type(updated).read(updated.pack(), state)
    after = replace(before, clock=number(before.clock + 1), living=state, chronicle=updated)
    raw = after.pack()
    lab.revoked = True
    lab.owner.publish(after.clock, raw)
    lab.mind = after
    lab.diary_focus = lab.sense_focus = None
    lab.sampling = None
    lab.revoked = False


def other_size(source: Chronicle) -> int | None:
    try:
        return len(convert(source, compact=not isinstance(source, Pages)).data)
    except StorageFull:
        return None


def exchange(lab: Lab, request: dict[str, Any]) -> dict[str, Any]:
    sizes = request.get("format_sizes") is True
    if sizes:
        request = request.copy()
        del request["format_sizes"]
    if request.get("op") in ("compact", "deflate", "rows"):
        switch(lab, request)
        request = dict(action="chronicle", op="show", sha256=lab.owner.current.digest)
    response = chronicle_room.exchange(lab, request)
    if sizes and lab.mind.chronicle is not None:
        response["chronicle"]["other_bytes"] = other_size(lab.mind.chronicle)
    if isinstance(lab.mind.chronicle, Pages):
        info = response["chronicle"]
        info["compact"] = True
        info["format"] = "compact" if isinstance(lab.mind.chronicle, PackedPages) else "deflate"
        label = "自選編碼" if info["format"] == "compact" else "DEFLATE"
        info["text"] += f" 使用分頁壓縮（{label}）。滿了會整頁淘汰，每頁有 256 個確認狀態。"
        if not response["result"]:
            response["text"] = info["text"]
    return response
