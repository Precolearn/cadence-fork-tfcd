"""Scoped questions about retained changes. These actions never propose a device path."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .chronicle import CAPACITY, Chronicle
from .living import LIVE, Life
from .patterns import POSITIONS
from .recall import Index, interpret
from .recollection import ISSUE
from .rhythm import number
from .utterance import Workbook, spelling

if TYPE_CHECKING:
    from .lab import Lab

CLEAR = "清除延長記憶"


def describe(log: Chronicle, state: Life, active: bool) -> dict[str, Any]:
    cursor = state.study.cursor
    kept = log.size
    msg = "已開啟延長記憶。" if active else "延長記憶已關閉，只查近期紀錄。"
    msg += f"已收 {cursor:,} 個整秒，累計 {log.total:,} 個確認狀態。"
    if kept:
        msg += f"可查 {kept:,} 個，最早在第 {log.start:,} 秒，最近在第 {log.end:,} 秒。"
    if log.dropped:
        msg += f"更早的 {log.dropped:,} 個不在可查範圍。"
    return dict(
        enabled=active,
        seconds=cursor,
        total=log.total,
        kept=kept,
        dropped=log.dropped,
        first=log.start or None,
        last=log.end or None,
        used=len(log.data) if active else 0,
        capacity=CAPACITY,
        names=sorted(state.named),
        text=msg,
    )


def search(index: Index, words: tuple[str, ...]) -> dict[str, Any]:
    """Each hit has either a within-segment successor, a break, or an unknown suffix."""
    hits = index.locate(words)
    counts = [0] * 8
    gap = unknown = 0
    for _, j in index.instances(words):
        if j == len(index.events):
            unknown += 1
        elif index.events[j].first:
            gap += 1
        else:
            counts[index.events[j].state] += 1
    return dict(
        rules=words,
        events=len(index.events),
        total=hits.total,
        separate=hits.separate,
        first=hits.first._asdict() if hits.first else None,
        last=hits.last._asdict() if hits.last else None,
        following=counts,
        gap=gap,
        edge=unknown,
    )


def query(
    log: Chronicle,
    state: Life,
    book: Workbook,
    text: str,
    *,
    literal: bool,
    since: int | None,
    until: int | None,
) -> dict[str, Any]:
    cursor = state.study.cursor
    lo = number(since, cursor) if since is not None else 1
    hi = number(until, cursor) if until is not None else cursor
    if not lo or (lo > hi and (since is not None or until is not None)):
        raise ValueError("expected an inclusive range of received seconds")
    words: tuple[str, ...]
    if literal:
        if not isinstance(text, str) or text not in POSITIONS:
            raise ValueError("unknown order")
        words = (text,)
    else:
        text = spelling(text)
        answer = interpret(book, state, text)
        if not answer.output:
            return dict(status=answer.status, text=ISSUE.get(answer.status, ISSUE["unknown"]))
        words = answer.output
    result = search(Index.build(e for e in log.events() if lo <= e.at <= hi), words)
    partial = bool(log.dropped and lo < log.start)
    if not cursor:
        msg = "還沒收到完整一秒。"
    else:
        msg = f"查第 {lo:,} 到 {hi:,} 秒的「{text}」。"
        if partial:
            msg += f"第 {log.start:,} 秒之前的狀態沒有保留完整。"
        if result["first"]:
            msg += f"在保留範圍找到 {result['total']:,} 段，其中 {result['separate']:,} 段互不重疊。"
            for title, key in (("最早", "first"), ("最近", "last")):
                hit = result[key]
                if key == "last" and result["total"] == 1:
                    break
                msg += f"{title}一段在第 {hit['start']:,} 到 {hit['end']:,} 秒。"
            pairs = [f"狀態 {i} 有 {n:,} 次" for i, n in enumerate(result["following"]) if n]
            if pairs:
                msg += "同段內下一個確認結果為" + "、".join(pairs) + "。"
            if result["gap"]:
                msg += f"另有 {result['gap']:,} 次碰到分段。"
            if result["edge"]:
                msg += "有一段在查詢末端，範圍內沒有後續。"
        else:
            msg += "在保留範圍內沒有找到完整例子。"
    return dict(
        status="ok", text=msg, since=lo if cursor else None, until=hi or None, partial=partial, **result
    )


def change(lab: Lab, state: Life, log: Chronicle | None) -> None:
    prior = lab.mind
    if prior.clock != lab.owner.current.tick or lab.revoked:
        raise ValueError("stale memory")
    after = replace(prior, clock=number(prior.clock + 1), living=state, chronicle=log)
    if log:
        Chronicle.read(log.pack(), state)
    data = after.pack()
    lab.revoked = True
    lab.owner.publish(after.clock, data)
    lab.mind = after
    lab.diary_focus = lab.sense_focus = None
    lab.sampling = None
    lab.revoked = False


def exchange(lab: Lab, request: dict[str, Any]) -> dict[str, Any]:
    parent = lab.owner.current.digest
    op = request.get("op")
    base = {"action", "op", "sha256"}
    if not base.issubset(request) or request["sha256"] != parent:
        raise ValueError("stale memory")
    state = lab.mind.living
    if state is None and op == "enable":
        state = Life.create(live=True)
    if not state or state.study.kind != LIVE:
        raise ValueError("please use a separate live memory")
    log = lab.mind.chronicle
    result = None
    lab.token = None
    lab.dialogue.previous = None
    if op == "show" and set(request) == base:
        pass
    elif op == "enable" and set(request) == base:
        if log is None:
            log = Chronicle.attach(state)
            change(lab, state, log)
    elif op == "disable" and set(request) == base | {"confirm"} and request["confirm"] == CLEAR:
        if log is not None:
            change(lab, state, None)
            log = None
    elif op in ("ask", "rule") and set(request) == base | {"text", "since", "until"}:
        result = query(
            log or Chronicle.attach(state),
            state,
            lab.mind.writing,
            request["text"],
            literal=op == "rule",
            since=request["since"],
            until=request["until"],
        )
    else:
        raise ValueError("invalid chronology operation")
    info = describe(log or Chronicle.attach(state), state, log is not None)
    return dict(
        chronicle=info,
        result=result,
        text=result["text"] if result else info["text"],
        physical_authority=False,
        sha256=lab.owner.current.digest,
    )
