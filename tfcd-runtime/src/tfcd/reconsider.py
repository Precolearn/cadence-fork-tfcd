"""Explain a retained refutation even if the rolling autobiography has moved on."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .confirm import confirm
from .recipes import ACCEPT, members
from .relations import recipe
from .stations import active, describe
from .stations import exchange as ordinary
from .stations import reply as answer
from .witness import parse
from .workrooms import ROOMS
from .workshop import Workshop

if TYPE_CHECKING:
    from .lab import Lab


def refutation(work: Workshop) -> str | None:
    recent = next((e for e in reversed(work.events) if e.conflict), None)
    if recent:
        return f"第 {recent.when} 步。" + describe(recent, work)
    # Switch.record clears superseded trials and starts the new list with the
    # counterexample. Ignore an older revocation if the most recent reason is lost.
    choices = [
        (s.evidence[0].tick, name, s)
        for name, page in work.pages.items()
        for s in page.book.switches.values()
        if s.epoch and s.evidence
    ]
    if not choices:
        return None
    tick, where, slot = max(choices, key=lambda row: row[0])
    event = slot.evidence[0]
    labels = work.pages[where].names
    inputs = "、".join(labels[i] for i in members(event.mask)) or "空白"
    target = slot.identity.name
    text = (
        f"第 {tick} 步，{ROOMS[where]}的 {slot.key + 1} 號站。"
        f"在「{inputs}」下，「{target}」" + ("亮起" if event.ok else "沒有亮") + "。"
    )
    retired = slot.retired
    if retired is not None and bool(ACCEPT[event.mask] >> retired & 1) != event.ok:
        text += f"舊條件「{recipe(1 << retired, labels)}」會預測相反的結果，已撤回。"
    else:
        text += "這次觀測推翻了當時的候選。目前沒有一條能單獨還原的舊規則。"
    return text + "依站點保留的反例重建。當時撤回幾套做法已無法核對。"


def reply(lab: Lab, q: str) -> dict[str, Any]:
    result = answer(lab, q)
    normalized = "".join(q.strip().rstrip("？?。").split()).removeprefix("工坊")
    w = active(lab)
    if normalized in ("為何改變", "為什麼改變", "上次失敗", "反例"):
        note = refutation(w)
        if note:
            result["text"] = note
    elif normalized in ("記憶", "上一次", "做過什麼", "剛才做了什麼") and w.events:
        latest = w.events[-1]
        if latest.kind == "local" and not latest.conflict and latest.before == latest.after:
            result["text"] = (
                f"我核對了{ROOMS[latest.place]}的「{w.pages[latest.place].names[latest.lamp]}」，結果與現有解釋相符。"
            )
    return result


def exchange(lab: Lab, r: dict[str, Any]) -> dict[str, Any]:
    if r.get("op") == "verify" and set(r) == {"action", "op", "q", "sha256"}:
        result = confirm(lab, r["q"], r["sha256"])
        flow = ordinary(lab, dict(action="workshop", op="open"))
        flow["answer"] = result
    elif r.get("op") == "ask" and set(r) == {"action", "op", "q"}:
        flow = ordinary(lab, dict(action="workshop", op="open"))
        flow["answer"] = reply(lab, r["q"])
    else:
        flow = ordinary(lab, r)
    flow["verifiable"] = bool(flow.get("answer") and parse(active(lab), r["q"]))
    flow["can_verify"] = flow["verifiable"] and not active(lab).plan
    for row in flow["workshop"]["history"]:
        if row["kind"] == "local" and not row["conflict"] and row["before"] == row["after"]:
            row["text"] = f"我核對了{ROOMS[row['room']]}的「{row['name']}」，結果與現有解釋相符。"
    return flow
