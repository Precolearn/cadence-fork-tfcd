"""Read-only evidence for a forecast of changes. Never decode a future label."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from .diary import reading
from .motion_data import DURATIONS
from .rhythm import Foresight, Trail, site_name

NEXT = ("接下來呢", "接下來會怎樣", "下一次呢", "下一次變化", "預測", "預測下一次", "接下來會發生什麼")
WHY = ("為什麼這樣預測", "為何這樣預測", "預測依據", "用哪條規則", "用什麼規則", "根據什麼預測")
PREVIOUS = ("上次預測", "上次預測對嗎", "上次猜中了嗎", "上一個預測", "預測對了嗎")


def activity(m: int | None) -> str:
    if m is None:
        return "沒有猜測"
    return site_name(m) + ("達門檻" if m else "")


def label(m: int) -> str:
    return site_name(m) if m else "都較小"


def statement(f: Foresight | None) -> str:
    if f is None:
        return "尚未連續兩秒觀察到相同組合。"
    if f.guess is None:
        return "還沒有足夠紀錄預測下一次變化。"
    return ("下次變化可能是" if f.supported is not None else "依據較少，暫猜") + activity(f.guess) + "。"


def rationale(f: Foresight | None) -> str:
    if f is None or f.guess is None:
        return "要等出現可比較的穩定變化。"
    if len(f.path) > 1:
        rule = (
            "依序看到「"
            + " → ".join(label(m) for m in f.path)
            + f"」。這條規則在最近可比的紀錄中，比表決多猜對 {f.credit} 次。"
        )
    else:
        votes = tuple(v for v in (f.simple, f.return_to, f.latest, f.last_three) if v is not None)
        rule = f"有 {len(votes)} 種方法提供猜測，{votes.count(f.guess)} 票認為會是「{label(f.guess)}」。"
    if not sum(f.votes):
        return rule + "以前從沒看過這個組合接著怎麼變，只能猜會回到上一種。"
    counts = f"同樣起點有 {sum(f.votes)} 次後續，其中 {len(f.matched)} 次出現這個結果。"
    when = f"這些例子的等待時間中位數為 {f.seconds} 秒。" if f.seconds is not None else ""
    return rule + counts + when


def view(t: Trail) -> dict[str, Any]:
    latest = t.forecast()
    return dict(
        seconds=t.elapsed,
        total=t.total,
        retained=len(t.events),
        current=t.now,
        current_text=activity(t.now) if t.now is not None else "等待確認",
        statement=statement(latest),
        reason=rationale(latest),
        forecast=latest._asdict() if latest else None,
        recent=[
            dict(second=e.second, mask=e.mask, name=label(e.mask), start=e.start) for e in t.events[-12:]
        ],
    )


@lru_cache(maxsize=32)
def prefix(person: int, stop: int) -> Trail:
    """Checkpoint whole minutes. The current request never reads beyond its selected second."""
    if not 1 <= person <= len(DURATIONS) or not 0 <= stop <= DURATIONS[person - 1]:
        raise ValueError("unknown recording position")
    if stop == 0:
        return Trail() if person == 1 else prefix(person - 1, DURATIONS[person - 2]).interrupt()
    earlier = (stop - 1) // 60 * 60
    before = prefix(person, earlier)
    for i in range(earlier, stop):
        vector = reading(person, i)
        state = sum(1 << j for j, v in enumerate(vector[::10]) if v >= 256)
        before = before.step(state)
    return before


def earlier_result(t: Trail, person: int) -> str:
    if not t.events or t.events[-1].start or t.now is None:
        return "在此人的紀錄中還沒有完整的變化。"
    offset = sum(DURATIONS[: person - 1])
    event = t.events[-1]
    end = event.second - offset
    at = t.events[-2].second - offset
    # Recover the full former window including the transition since evicted at this update.
    before = prefix(person, at).forecast()
    where = f"第 {person} 人第 {at} 秒"
    actual = f"第 {end} 秒確認{activity(event.mask)}。"
    if before is None or before.guess is None:
        return where + "還沒做出猜測。" + actual
    ok = "猜中了。" if before.guess == event.mask else "沒有猜中。"
    return where + "預測" + activity(before.guess) + "。" + actual + ok


def public(person: int, stop: int) -> dict[str, Any]:
    trace = prefix(person, stop)
    return dict(**view(trace), person=person, stop=stop, previous=earlier_result(trace, person))


def ask(person: int, stop: int, words: str) -> str:
    info = public(person, stop)
    if words in PREVIOUS:
        return str(info["previous"])
    prefix_text = f"只看到第 {person} 人第 {stop} 秒。"
    if words in WHY:
        return prefix_text + str(info["reason"])
    return prefix_text + str(info["statement"]) + "我預測的是下一次穩定的變化，沒有指定哪一秒。"
