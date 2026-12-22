"""Use observed movement evidence and yes/no lessons for limited questions about order."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from .pattern_book import Concept, Goal, PatternBook, Trial
from .pattern_samples import recent
from .pattern_search import search, suitable
from .worlds import NAMES

if TYPE_CHECKING:
    from .lab import Lab


def summary(v: Concept) -> str:
    review = v.review()
    rules = review.exact
    if not v.labels:
        return "還沒有教過「" + v.word + "」。"
    count = len(v.labels)
    yes = sum(r.yes for r in v.labels)
    part = f"「{v.word}」有 {yes} 筆正例、{count - yes} 筆反例。"
    if not rules.count:
        flags = "、".join(v.conflicts())
        choices = "、".join(v.alternatives())
        tip = f"拿掉以下任一筆可恢復一致，請先核對 {choices}。" if choices else "移除一筆仍無法解釋。"
        return part + f"在目前的條件內，{flags} 無法同時成立。{tip}暫停這個詞的試走。"
    if review.near.count == 1:
        note = "還缺少正例或反例，暫不採用。" if not v.mixed() else ""
        return part + f"允許一筆回答有誤，仍只剩一種解釋，即{rules.examples(1)[0].description}。" + note
    text = part + f"完全相符有 {rules.count} 種解釋，容許一筆錯誤則有 {review.near.count} 種。"
    if q := v.ask():
        if review.checking(q):
            return text + f"用 {q.key} 交叉核對，{q.yes} 種預期是，{q.no} 種預期否。"
        return text + f"下一題 {q.key} 若回答是，會留下 {q.yes} 種，若回答否，會留下 {q.no} 種。"
    return text + "現有題庫或額度還無法分辨。"


def check(v: Concept, key: str) -> str:
    review = v.review()
    m = review.near
    if not m.possible or not v.mixed():
        return "需要相容的正反例才能判斷。"
    answer = m.read(key)
    flag = (
        "曾用這一種順序教過。" if any(s.key == key for s in v.labels) else "這個詞的教學中沒有這種順序。"
    )
    if answer is None:
        return f"對 {key} 仍有不同解釋。" + flag
    action = "符合" if answer else "不符合"
    if not review.exact.possible:
        return f"回答有衝突，待核對。若只有一筆有誤，推測 {key} {action}「{v.word}」。暫停試走。" + flag
    return f"{key} {action}「{v.word}」。" + flag


def describe(t: Trial) -> str:
    name = NAMES[t.world]
    concept = t.goal.phrase()
    if not t.success:
        return f"在{name}試走{concept}，第 {len(t.seen) - 1} 步和預測不同，已停止。"
    steps = "、".join(f"({a}, {b})" for a, b in t.seen)
    return f"在{name}實際走過 {steps}。重複順序為 {t.key}，符合當時的{concept}。"


def retained(book: PatternBook, word: str) -> str:
    info = [v for v in book.totals().values() if word in v.goal.words()]
    n = sum(v.attempts for v in info)
    m = sum(v.missed for v in info)
    parts = [NAMES[k] for k in NAMES if any(v.world == k for v in info)]
    if not n:
        return "還沒有保留相關試走紀錄。"
    last = next((v for v in reversed(book.trials) if word in v.goal.words()), None)
    detail = describe(last) if last else "舊路徑只留統計。"
    return "、".join(parts) + f"合計試了 {n} 次，{m} 次中途停止。" + detail


def answer(lab: Lab, word: str, text: str) -> str:
    if not isinstance(text, str) or not text.strip() or len(text) > 128:
        raise ValueError("a short question required")
    book = lab.mind.patterns
    s = re.sub(r"[，、。？?「」\s]", "", text)
    if s in ("會哪些詞", "有哪些詞", "你學了什麼", "學了什麼", "會什麼", "詞典"):
        if not book.words:
            return "目前沒有順序詞。可以到「從觀察到行動」選一個詞來教。"
        return "目前保留" + "、".join(f"「{v.word}」{len(v.labels)} 筆" for v in book.words) + "。"
    v = book.get(word)
    if s in (
        "意思",
        "你學到什麼",
        "怎麼知道",
        "為什麼",
        "為什麼問這題",
        "你怎麼知道",
        "這是什麼意思",
        "規則",
    ):
        return summary(v)
    if s in ("試過嗎", "在哪裡試過", "上次呢", "怎麼走的", "在哪裡用過", "還記得嗎"):
        return retained(book, word)
    if s in ("現在呢", "我的觀測", "最近的訊號", "最近符合嗎", "我剛才呢"):
        senses = lab.mind.senses
        if senses is None or not (cards := recent(senses.trail)):
            return "需要本機同一段中至少三次確認的狀態。"
        return "只看最近的個人觀測。" + " ".join(check(v, c.key) for c in cards)
    if step := re.fullmatch(r"(?:如果|假如)?(?:拿掉|沒看過|沒有|少了)第?([0-9]{1,3})筆呢?", s):
        i = int(step[1])
        if not 1 <= i <= len(v.labels):
            return "這個詞沒有那一筆。"
        item = v.labels[i - 1]
        alternate = v.omit(item.key)
        old = v.theory()
        change = ""
        if alternate.read(item.key) is None and old.count:
            change = f"對 {item.key} 也不能再確定。"
        return (
            f"假設拿掉第 {i} 筆 {item.key}，完全相符的解釋由 {old.count} 種變為 {alternate.count} 種。"
            + change
            + "記憶沒有更動。"
        )
    if step := re.fullmatch(r"(?:第)?([0-9]{1,3})筆(?:呢|教了什麼)?", s):
        i = int(step[1])
        if not 1 <= i <= len(v.labels):
            return "沒有那個編號。"
        sample = v.labels[i - 1]
        positive = "符合" if sample.yes else "不符合"
        return f"第 {i} 筆為 {sample.key}，當時教的是{positive}「{word}」。"
    if re.fullmatch("[A-G]{3,7}", s):
        try:
            return check(v, s)
        except ValueError:
            return "從 A 開始，第一次出現的新狀態依次用 B、C 等字母，相鄰不能重複。"
    if s in ("能走嗎", "在這裡做得到嗎", "可以做到嗎", "可以走嗎") or s.startswith(
        ("加上", "且", "但不")
    ):
        goal = Goal(word)
        if s.startswith(("加上", "且", "但不")):
            second = s[1:] if s.startswith("且") else s[2:]
            if second == word or second not in {r.word for r in book.words}:
                return "請選兩個不同的已學詞。"
            goal = Goal(word, second, s.startswith("但不"))
        intent = book.intent(goal)
        if not intent.ready:
            return "需要每個詞都有相容的正反例。"
        count = len(suitable(intent))
        if not count:
            return "在三至七個狀態內，找不到所有解釋都同意的組合。"
        world = lab.active
        if not lab.mind.ready(world):
            return f"有 {count} 種符合的順序。這次尚未驗證環境，不能斷言走得到。"
        p = search(lab.mind.models[world], lab.mind.position[world], intent)
        if p.result:
            return f"推演{NAMES[world]}可以走 {p.result.key}，符合{goal.phrase()}。尚未試走。"
        return "從目前位置找不到可用的六步以內路徑。"
    return "可以問「意思」「第1筆」「拿掉第1筆呢」「在哪裡試過」「我的觀測」或輸入 ABA。"


def reply(lab: Lab, q: str) -> dict[str, Any]:
    parts = q.strip()[2:].strip().split(maxsplit=1)
    book = lab.mind.patterns
    word = book.words[-1].word if book.words else "歸巢"
    question = "會哪些詞"
    if parts:
        if parts[0] in {v.word for v in book.words}:
            word = parts[0]
            question = parts[1] if len(parts) == 2 else "意思"
        else:
            question = " ".join(parts)
    return dict(
        kind="pattern",
        word=word,
        source="順序與模擬試走",
        text=answer(lab, word, question),
        path=[],
        keys=[],
        sha256=lab.owner.current.digest,
        physical_authority=False,
    )
