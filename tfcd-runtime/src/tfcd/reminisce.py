"""Answer questions by replaying a small grounded memory, including counterfactuals."""

from __future__ import annotations

import re

from . import outlook
from .attention import Match
from .diary import Diary, Page, context, index
from .motion_book import Example, MotionBook
from .workshop import Workshop

STATUSES = {
    "open": "正在等你回答。",
    "passed": "這次跳過了。",
    "changed": "詞典在等待期間更新，舊問題已取消。",
    "absent": "這一秒沒有單一公開標記，沒有拿猜測來教自己。",
    "protected": "保留了你取的名字或原有詞彙，沒有自動改寫。",
}


def location(page: Page) -> str:
    return f"第 {page.at.person} 人第 {page.at.stop} 秒"


def status(page: Page) -> str:
    if page.result in STATUSES:
        return STATUSES[page.result]
    teacher = "你取的名字" if page.result == "custom" else "資料標記"
    return f"{teacher}是「{page.word}」。"


def describe(match: Match) -> str:
    if match.source is None:
        return "還沒有本地示範可比。"
    if match.guess is None:
        return "不同名稱的示範一樣近，我無法區分。"
    if match.accepted:
        return f"距離條件支持「{match.guess}」。"
    why = (
        "只有一種名字"
        if match.rival is None
        else "同名示範太遠"
        if match.distance is not None and match.distance >= 100
        else "兩個名字太接近"
    )
    return f"最像「{match.guess}」，但{why}，所以暫不命名。"


def witness(e: Example, d: int | None) -> str:
    return f"第 {e.person} 人第 {e.second + 1} 秒的「{e.word}」，距離 {d}"


def basis(records: tuple[Example, ...], match: Match) -> str:
    if match.source is None:
        return "當時詞典是空的。"
    near = records[match.source]
    text = "最接近的是" + witness(near, match.distance) + "。"
    if match.opposite is not None:
        text += "另一個候選是" + witness(records[match.opposite], match.rival) + "。"
    return text


def verdict(page: Page, records: tuple[Example, ...]) -> Match:
    return index(records).match(context(page.at.person, page.at.stop))


def explain(page: Page) -> str:
    req = page.evidence()
    text = f"這是第 {page.at.spent + 1} 次機會，等了 {req.wait} 秒才用。"
    if page.prior or page.at.spent:
        text += f"和示範或最近問題的最小距離為 {req.distance}。"
    else:
        text += "還沒有比較對象，所以從預設距離 100 開始。"
    return (
        text + f"我把活動幅度、差異和兩秒內的變化一起比較，當下的分數 {req.score} 達到門檻 {req.price}。"
    )


def contrast(records: tuple[Example, ...], a: str, b: str) -> str:
    """Describe one visible difference. Do not claim that the gap generalizes."""
    if a == b:
        return "請比較兩個不同名稱。"
    examples = [[context(r.person, r.second + 1) for r in records if r.word == name] for name in (a, b)]
    if min(map(len, examples)) < 2:
        return "兩個詞各要有至少兩次本地示範，我才比較幅度範圍。"

    def span(group: list[tuple[int, ...]], site: int) -> tuple[int, int]:
        data = [x[site * 10] for x in group]
        return min(data), max(data)

    def values(q: tuple[int, int]) -> str:
        return f"{q[0] / 512:.3f} 至 {q[1] / 512:.3f}"

    def gap(j: int) -> int:
        x, y = (span(g, j) for g in examples)
        return max(y[0] - x[1], x[0] - y[1])

    site = max(range(3), key=gap)
    x, y = (span(g, site) for g in examples)
    at = ("軀幹", "手臂", "腿部")[site]
    if gap(site) <= 0:
        return "兩組示範在三個部位的幅度範圍都重疊。沒有找到能用單一部位切開的界線。"
    return (
        f"目前{at}的範圍分得最開。以步行為 1，「{a}」{len(examples[0])} 例在 {values(x)}，"
        f"「{b}」{len(examples[1])} 例在 {values(y)}。這只描述已教的示範。"
    )


def find(diary: Diary, tick: int | None) -> Page | None:
    if tick is None:
        return diary.pages[-1] if diary.pages else None
    return next((p for p in diary.pages if p.tick == tick), None)


def question(
    diary: Diary, book: MotionBook, work: Workshop | None, q: str, tick: int | None
) -> tuple[str, Page | None]:
    if not isinstance(q, str) or len(q) > 128 or not q.strip():
        raise ValueError("short question required")
    s = re.sub(r"[\s，、。？?「」]", "", q.removeprefix("日誌"))
    page = find(diary, tick)
    if tick is not None and page is None:
        return "這段記憶已經不在日誌裡，請另選一次提問。", None
    if s in ("學了什麼", "你學了什麼", "今天學了什麼", "你記得什麼", "有哪些詞", "詞典", ""):
        words = list(dict.fromkeys(e.word for e in book.examples))
        return (
            f"我現在保留 {len(book.examples)} 筆本地示範，共 {len(words)} 個詞，含"
            + "、".join(words)
            + "。"
            if words
            else "現在還沒有本地示範。"
        ), page
    compare = re.fullmatch(
        r"(?:比較|怎麼分辨)([A-Za-z0-9一-鿿]{1,24})(?:和|跟|與)([A-Za-z0-9一-鿿]{1,24})", s
    )
    if compare:
        return contrast(book.examples, *compare.groups()), page
    if not diary.pages:
        return "還沒存下提問。先讓我觀察一段公開紀錄。", None
    last = list(reversed(diary.pages))
    choose = re.fullmatch(r"(?:第([1-3])人)?第?([0-9]{1,4})秒(.*)", s)
    topic = re.fullmatch(r"(?:回想|最近一次|何時學會|什麼時候學的)([A-Za-z0-9一-鿿]{1,24})", s)
    if choose:
        person, t, s = choose.groups()
        candidates = [
            p for p in last if p.at.stop == int(t) and (not person or p.at.person == int(person))
        ]
        if len({p.at.person for p in candidates}) > 1:
            return "不同人有同一個秒數。請指定第幾人。", page
        page = next(iter(candidates), None)
    elif topic and s != "回想猜錯":
        word = topic.group(1)
        page = next((p for p in last if p.word == word), None)
        s = "當時"
    elif s in ("最近學了什麼", "最後一次教學", "最近學會什麼"):
        page = next((p for p in last if p.word), None)
        s = "當時"
    elif s in ("猜錯了嗎", "你猜錯了嗎", "哪次猜錯", "回想猜錯", "上次猜錯", "猜錯"):
        page = next(
            (p for p in last if p.word and (m := verdict(p, p.prior)).guess and m.guess != p.word), None
        )
        s = "當時"
    elif s in ("上一筆", "上一次呢", "上一題", "下一題", "下一筆", "下一次呢"):
        if page is not None:
            direction = -1 if s.startswith("上") else 1
            position = diary.pages.index(page) + direction
            if not 0 <= position < len(diary.pages):
                return "已經到這份日誌的邊界了。", page
            page = diary.pages[position]
        s = "當時"
    if page is None:
        return "保留的提問中找不到符合的那一筆。", find(diary, tick)
    at = location(page)
    original = verdict(page, page.prior)
    if s in (*outlook.NEXT, *outlook.WHY, *outlook.PREVIOUS):
        return outlook.ask(page.at.person, page.at.stop, s), page
    if s in (
        "",
        "當時",
        "當時呢",
        "那時呢",
        "當時怎麼想",
        "你當時怎麼想",
        "你當時怎麼猜",
        "當時怎麼猜",
        "你說了什麼",
        "猜什麼",
        "怎麼了",
    ):
        return f"{at}，{describe(original)}{status(page)}", page
    if s in ("現在呢", "那現在呢", "現在", "再看一次", "現在怎麼看", "你現在怎麼看", "現在還認得嗎"):
        now = verdict(page, book.examples)
        repeat = any((e.person, e.second + 1) == (page.at.person, page.at.stop) for e in book.examples)
        return at + "，用現在的詞典重看。" + describe(now) + (
            "這一秒已經教過，是複習。" if repeat else ""
        ), page
    if s in (
        "為什麼",
        "你確定嗎",
        "為什麼這樣猜",
        "為什麼這麼猜",
        "為什麼這樣想",
        "有什麼證據",
        "根據呢",
        "證據呢",
        "怎麼知道的",
    ):
        return f"{at}，{basis(page.prior, original)}{describe(original)}", page
    if s in ("為什麼提問", "為何問我", "為什麼問我", "為什麼選這一秒", "為什麼挑這一秒", "為什麼問這題"):
        return at + "。" + explain(page), page
    if s in (
        "學會了嗎",
        "為什麼改口",
        "改了什麼",
        "教完呢",
        "你改了什麼",
        "改變了嗎",
        "當時和現在有什麼不同",
    ):
        now = verdict(page, book.examples)
        text = f"{at}，當時{describe(original)}{status(page)}"
        if page.word:
            text += "當場複習時" + describe(verdict(page, page.replay().examples))
        return text + "同一段用現在的詞典重看，" + describe(now), page
    challenge = re.fullmatch(
        r"(?:如果|要是)?(?:沒學過|沒教過|拿掉|沒有)([A-Za-z0-9一-鿿]{1,24}?)(?:呢|會怎樣|會如何)?", s
    )
    if s in (
        "如果沒看過那一段呢",
        "沒有那筆呢",
        "少一個例子呢",
        "拿掉最近的例子",
        "拿掉最近的例子呢",
        "沒有最像的呢",
        "如果沒有最像的示範呢",
        "拿掉那一筆",
    ):
        if original.source is None:
            return "這次在教學前沒有可拿掉的示範。", page
        near = page.prior[original.source]
        short = page.prior[: original.source] + page.prior[original.source + 1 :]
        return (
            f"{at}，假設當時拿掉第 {near.person} 人第 {near.second + 1} 秒那筆「{near.word}」。"
            + describe(verdict(page, short))
            + "這次推演沒有改動記憶。",
            page,
        )
    if challenge:
        name = challenge.group(1)
        keep = tuple(e for e in book.examples if e.word != name)
        if len(keep) == len(book.examples):
            return "現在的詞典中沒有這個名稱。", page
        return f"{at}，假設從現在的詞典移除所有「{name}」。" + describe(
            verdict(page, keep)
        ) + "原本的示範仍在。", page
    if s in ("用途", "這個詞有什麼用", "能做什麼", "工坊呢", "有什麼用途", "這讓你想到什麼"):
        from .motion_room import related

        word = page.word or original.accepted
        link = next((v for v in book.links if v.word == word), None)
        if not work or not link:
            return "這次還沒有對應到做過的成品。可以在動作詞典指定連結。", page
        given = related(work, link)
        valid = [r["room"] + "的「" + r["names"][0] + "」" for r in given["rows"] if len(r["names"]) == 1]
        if not valid:
            return "舊的成品連結目前缺少足夠證據。", page
        return f"你把「{word}」連到成品。現有記憶支持" + "、".join(
            valid
        ) + "。這次只查記憶，沒有製作。", page
    return (
        "我只能根據日誌回答。可以問「哪次猜錯」、「為什麼」、「現在呢」或「如果沒看過那一段呢」。",
        page,
    )
