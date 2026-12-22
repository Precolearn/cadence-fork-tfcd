"""Reconstruct a personal five-second lesson, or report a change forecast without acting."""

from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING, Any

from . import outlook
from .attention import Match
from .observe import describe_page, evidence, summary
from .reminisce import describe
from .senses import Lesson, Senses, Visit, index

if TYPE_CHECKING:
    from .lab import Lab


def locate(page: Visit) -> str:
    return f"累計第 {page.second} 秒"


def how(examples: tuple[Lesson, ...], match: Match) -> str:
    if match.source is None:
        return "當時沒有示範。"
    e = examples[match.source]
    text = f"最像第 {e.second} 秒的「{e.word}」，距離 {match.distance}。"
    if match.opposite is not None:
        d = examples[match.opposite]
        text += f"最近異名例是第 {d.second} 秒的「{d.word}」，距離 {match.rival}。"
    return text


def choose(memory: Senses, tick: int | None) -> Visit | None:
    if tick is None:
        return memory.pages[-1] if memory.pages else None
    return next((p for p in memory.pages if p.tick == tick), None)


def response(v: Visit) -> str:
    if not v.closed:
        return "這一筆還在等你命名。"
    if v.word:
        return f"你教的是「{v.word}」。"
    return "這一筆已略過。"


def explain(memory: Senses, v: Visit) -> dict[str, Any]:
    then = v.match()
    now = index(memory.examples).match(v.code)
    used = any(x.tick == v.closed for x in memory.examples)
    return dict(
        **describe_page(memory, v),
        original=describe(then),
        why=how(v.prior, then),
        after=describe(index(v.replay()).match(v.code)) if v.word else None,
        today=describe(now),
        review=used,
        now=evidence(memory.examples, now),
        change=response(v),
        amplitudes=list(v.code[::10]),
    )


def exchange(memory: Senses | None, q: str, tick: int | None) -> tuple[str, Visit | None]:
    if not isinstance(q, str) or len(q) > 128 or not q.strip():
        raise ValueError("a short question is required")
    if not memory:
        return "目前還沒有個人觀測。可以從「我的觀測」選擇本機的三處加速度檔。", None
    s = re.sub(r"[，、。？?「」\s]", "", q.strip().removeprefix("感知"))
    page = choose(memory, tick)
    if tick is not None and not page:
        return "這一筆已不在觀測記憶中。", None
    if s in ("", "學了什麼", "你學了什麼", "有哪些詞", "詞典", "我教了什麼", "你記得什麼"):
        names = list(dict.fromkeys(e.word for e in memory.examples))
        text = f"共觀察 {memory.trail.elapsed} 個整秒，問過 {memory.spent} 次。"
        return text + (
            f"現在有 {len(memory.examples)} 筆示範，保留「" + "、".join(names) + "」。"
            if names
            else "尚未收到名稱。"
        ), page
    if s in (*outlook.NEXT, *outlook.WHY):
        f = memory.trail.forecast()
        if s in outlook.WHY:
            return outlook.rationale(f), page
        return f"截至累計第 {memory.trail.elapsed} 秒。" + outlook.statement(
            f
        ) + "這是下一次穩定變化的預測。", page
    if s in ("現在狀態", "看到什麼", "最近的動作", "最近的組合"):
        now = memory.trail.now
        return (
            "最近確認" + outlook.activity(now) + "。" if now is not None else "還沒有穩定組合。"
        ), page
    if not memory.pages:
        return "暫時沒有可回想的問題。", None
    picked = re.fullmatch(r"第?([0-9]{1,18})秒(.*)", s)
    name = re.fullmatch(r"(?:回想|什麼時候學的)([a-zA-Z0-9一-鿿]{1,24})", s)
    if picked:
        page = next((p for p in memory.pages if p.second == int(picked[1])), None)
        s = picked[2] or "當時"
    elif s == "最近一筆":
        page = memory.pages[-1]
        s = "當時"
    elif s in ("哪次猜錯", "你猜錯了嗎", "回想猜錯", "猜錯"):
        page = next(
            (
                p
                for p in reversed(memory.pages)
                if p.word and (m := p.match()).guess and p.word != m.guess
            ),
            None,
        )
        s = "當時"
    elif name:
        page = next((p for p in reversed(memory.pages) if p.word == name[1]), None)
        s = "當時"
    if page is None:
        return "保留的問題中找不到這一筆。", choose(memory, tick)
    at = locate(page) + "，"
    prior = page.match()
    if s in ("當時", "當時呢", "剛才呢", "當時怎麼猜", "那一次呢", "猜什麼", "最近一筆"):
        return at + describe(prior) + response(page), page
    if s in ("為什麼", "怎麼知道的", "為什麼這樣猜", "證據呢", "有什麼證據"):
        return at + how(page.prior, prior) + describe(prior), page
    if s in ("為什麼提問", "為什麼問我", "怎麼選的", "為什麼選這一秒"):
        request = memory.request(page)
        return (
            at
            + f"已經有提問機會。等了 {request.wait} 秒，分數 {request.score} 達到門檻 {request.price}。分數取決於幅度和差異，門檻還考慮短時間內的變化。",
            page,
        )
    if s in ("今天呢", "現在呢", "現在怎麼看", "現在還記得嗎", "再看一次"):
        r = explain(memory, page)
        return at + "用現在的示範重看。" + r["today"] + (
            "這一段已經教過，屬於複習。" if r["review"] else ""
        ), page
    if s in ("為什麼改口", "改了什麼", "教完呢", "你改了什麼"):
        return at + describe(prior) + response(page) + (
            "當場重看時" + describe(index(page.replay()).match(page.code)) if page.word else ""
        ), page
    if s in ("如果沒看過那一段呢", "沒有那筆呢", "如果拿掉最近的例子", "拿掉那一筆"):
        if prior.source is None:
            return "當時沒有示範可移除。", page
        old = page.prior[prior.source]
        subset = page.prior[: prior.source] + page.prior[prior.source + 1 :]
        return at + f"如果當時沒有第 {old.second} 秒的「{old.word}」，" + describe(
            index(subset).match(page.code)
        ) + "這次推演沒有改動記憶。", page
    return (
        "可問「我教了什麼」「當時怎麼猜」「為什麼」「如果沒看過那一段呢」「接下來呢」或「預測依據」。",
        page,
    )


def inspect(lab: Lab, tick: int | None = None, text: str | None = None) -> dict[str, Any]:
    memory = lab.mind.senses
    current = memory or Senses()
    v = choose(current, tick)
    if tick is not None and v is None:
        raise ValueError("expired selection")
    brief = summary(current)
    brief["through_ns"] = str(brief["through_ns"])
    visible = explain(current, v) if v else None
    for span in (brief["pending"], visible):
        if span:
            for stamp in ("from_ns", "through_ns"):
                span[stamp] = str(span[stamp])
    return dict(
        **brief,
        initialized=memory is not None,
        sha256=lab.owner.current.digest,
        entry=visible,
        answer=text,
        track=outlook.view(current.trail),
        counts=dict(Counter(e.word for e in current.examples)),
        history=[
            dict(tick=p.tick, second=p.second, session=p.source, word=p.word, open=not p.closed)
            for p in reversed(current.pages)
        ],
    )


def reply(lab: Lab, q: str) -> dict[str, Any]:
    token = lab.owner.current.digest
    ref = lab.sense_focus
    text, v = exchange(lab.mind.senses, q, ref[1] if ref and ref[0] == token else None)
    lab.sense_focus = (token, v.tick) if v else None
    return dict(
        kind="sense",
        source="本機感測觀測",
        text=text,
        tick=v.tick if v else None,
        sha256=token,
        physical_authority=False,
        keys=[],
        path=[],
    )
