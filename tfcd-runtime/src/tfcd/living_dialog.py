"""Small grounded grammar. A question has no path to device presses."""

from __future__ import annotations

import re
from typing import Any

from .blend import WEIGHT, first
from .living import HOUSE, ROOMS, Life, Proof, Trial
from .motifs import concrete
from .patterns import shape
from .play import Goal
from .play_space import INSTRUMENTS
from .rest import DEN
from .rhythm import site_name

NAMES = {"movement": "公開穿戴紀錄", "electric": "家庭分電表", "live": "本機觀測"}
WORD = r"[一-鿿a-zA-Z0-9]{1,12}"
ZONE = ("廚房", "洗衣區", "熱水與空調")
PURPOSES = {
    "new": "試試還沒驗證的順序",
    "compose": "把兩個已完成的動作接起來",
    "check": "重驗曾成功的路線",
}


def phrase(values: tuple[int, ...]) -> str:
    return " → ".join(map(str, values))


def scene(kind: str, x: int) -> str:
    if kind == HOUSE:
        return "、".join(name for j, name in enumerate(ZONE) if (1 << j) & x) or "三路皆未記到用電"
    return site_name(x)


def when(kind: str, t: int) -> str:
    return f"{NAMES[kind]}第 {t}" + (" 分鐘" if kind == HOUSE else " 秒")


def label(s: Life, rule: str) -> str:
    return next((k for k, p in s.named.items() if p.rule == rule), rule)


def intent(s: Life, text: str, room: str) -> tuple[str, Goal]:
    """[在 ROOM] [先] WORD [再 WORD] [避開 d]. Only meanings with a retained receipt."""
    if room not in ROOMS:
        raise ValueError("unknown instrument")
    for key, name in INSTRUMENTS.items():
        if text.startswith(("在" + name, name)):
            text = text.removeprefix("在").removeprefix(name)
            room = key
            break
    avoid = None
    if exclusion := re.search("避開([0-7])$", text):
        avoid = int(exclusion[1])
        text = text[: exclusion.start()]
    if not text or "避開" in text:
        raise ValueError("need an order and an available display")
    rest = text.removeprefix("先").replace("接著", "再").replace("然後", "再")
    words = rest.split("再")
    if len(words) > 2 or not all(re.fullmatch(WORD, w) for w in words):
        raise ValueError("expected one or two words")
    pages = [s.basis(w) for w in words]
    if None in pages:
        raise ValueError("unlearned meaning")
    return room, Goal(tuple(p.rule for p in pages if p is not None), avoid)


def meaning(s: Life, p: Proof) -> str:
    seq = tuple(concrete(v, len(p.rule)) for v in p.samples)
    right = sum(shape(q) == p.rule for q in seq)
    currently = p.rule in s.study.ideas.qualified()
    pending = "目前可用。" if currently else "這是舊紀錄。目前沒有用它預測，仍可按指定順序試走。"
    name = label(s, p.rule)
    intro = f"「{name}」指 {p.rule}。" if name != p.rule else f"順序為 {p.rule}，相同字母代表相同狀態。"
    return (
        intro + f"在{when(p.kind, p.at)}留下的 {len(seq)} 次後續檢查裡，有 {right} 次符合。"
        f"其中一次是 {phrase(seq[-1])}。" + pending
    )


def status(s: Life, t: Trial) -> str:
    name = INSTRUMENTS[t.room]
    a = t.attempt
    requested = "再".join("「" + label(s, v) + "」" for v in a.goal.words)
    moved = len(a.steps)
    if a.decision == "done" and a.begin is not None:
        return f"在{name}先用了 {a.begin} 步探索或就位，接著走出{requested}，實際順序為 {phrase(a.seen[a.begin :])}。"
    if a.decision == "changed":
        step = a.steps[-1]
        return f"{name}第 {moved} 步按鍵 {step.key + 1}，預計看到 {step.expected}，卻看到 {step.seen}。我停下來，只留這次觀察重學。"
    if a.decision == "impossible":
        if a.start == a.goal.avoid:
            return f"{name}目前就在需要避開的位置，沒有按鍵。"
        return f"{name}的 32 種按鍵結果都已看過。依當時的紀錄，找不到符合{requested}和限制的路。"
    if a.decision == "budget":
        return f"{name}找到一條路，可是用了 {moved} 步後額度不足，沒有開始演出。"
    return f"在{name}嘗試了 {moved} 步，現有證據還不能確定{requested}走不走得通。"


def preview(s: Life, room: str, goal: Goal) -> str:
    graph = s.rooms[room].graph
    name = INSTRUMENTS[room]
    if graph.here == goal.avoid:
        return f"{name}目前已有 {graph.here}，和避開條件衝突。沒有按鍵。"
    route = graph.route(goal)
    if route is None:
        if graph.known == 32:
            return f"{name}在已觀察的 32 種結果下沒有符合條件的路徑。沒有按鍵。"
        return f"{name}只見過 {graph.known}／32 種按鍵結果，還不能確定。沒有按鍵。"
    setup = len(route.keys) - goal.cost
    text = phrase(tuple(k + 1 for k in route.keys))
    return f"照目前記憶，{name}可按 {text}。其中 {setup} 步用來就位，預計演出 {phrase(route.states[setup:])}。只做推演，沒有按鍵。"


def proposal(s: Life) -> dict[str, Any] | None:
    x = s.study
    p = x.prediction()
    if not p:
        return None
    votes = sorted((i for i, q in enumerate(p.mass) if q), key=lambda i: (-p.mass[i], i))
    return dict(
        mask=p.tail[-1],
        guess=p.likely,
        original=first(p.original),
        active=p.using,
        rest=p.left,
        outer=p.outer / WEIGHT,
        inner=p.inner / WEIGHT,
        history=p.tail,
        expected=x.ideas.predict(),
        options=[dict(id=i, text=scene(x.kind, i), share=p.mass[i] / DEN) for i in votes],
    )


def claim(s: Life, x: str) -> str:
    entry = s.basis(x)
    if entry is None:
        return "還沒有保留這個詞或順序的例子。"
    return meaning(s, entry)


def cleaned(q: str) -> str:
    if not isinstance(q, str) or not q.strip() or len(q) > 128:
        raise ValueError("short question required")
    return re.sub(r"[\s、，,？?。『』「」]", "", q)


def answer(s: Life, text: str, room: str = "dial") -> str:
    q = cleaned(text)
    x = s.study
    a = x.stats
    p = proposal(s)
    if q in ("接下來呢", "下一步", "你接下來要做什麼", "要做什麼", "為什麼選這個", "下一步呢"):
        action = s.choose()
        if action:
            return (
                f"我會到{INSTRUMENTS[action.room]}{PURPOSES[action.motive]}，目標是"
                + "再".join(label(s, w) for w in action.goal.words)
                + f"。還有 {s.credit} 步額度。"
            )
        if x.ended:
            return (
                "已讀完兩份公開紀錄。"
                if x.kind == HOUSE
                else "接下來換分電表，帶過去的假說都要重新驗證。"
            )
        return "我會繼續觀察，等到有足夠證據和試驗額度才去按鍵。"
    if q in (
        "你學會了什麼",
        "你學了什麼",
        "會什麼",
        "有哪些規律",
        "規律",
        "詞典",
        "有什麼規律",
        "有哪些詞",
    ):
        names = "、".join(label(s, w) for w in x.ideas.qualified()) or "暫無"
        return (
            f"{NAMES[x.kind]}共確認 {x.ideas.total} 個狀態。主動提出 {a.proposed} 次、撤回 {a.withdrawn} 次。"
            f"目前可用的順序為{names}。保留的自訂名稱有 {len(s.named)} 個。"
        )
    if q in ("你猜什麼", "預測", "猜下一個", "下一個", "下一個變化", "接下來會怎樣", "你在預測什麼"):
        if p is None:
            return "要先連續兩次讀到同一組狀態。"
        top = p["options"][0]
        return f"目前是 {p['mask']}。下一次出現不同的穩定組合時，首選 {top['id']}（{top['text']}），分到 {100 * top['share']:.1f}%。沒有預測發生時間。"
    if q in (
        "為什麼",
        "為什麼這樣猜",
        "預測依據",
        "如果不用類比",
        "如果不借用",
        "類比有用嗎",
        "如果只看這裡",
    ):
        if p is None:
            return "沒有待驗證的下一個變化。"
        mode = (
            f"原八法占這次組合的 {(1 - p['outer']) * 100:.2f}%。"
            if p["active"]
            else f"額外的關係推理正在休息，最多還有 {p['rest']} 次變化。"
        )
        tip = "借來的部分只保留順序。" if x.engine.source.rows else "目前沒有外來計數。"
        if x.engine.source.rows and not p["active"]:
            tip = "這次只用當地的八法。"
        return (
            f"最近的順序是 {phrase(p['history'])}。{mode}{tip}只用八法會選 {p['original']}，目前選 {p['guess']}。"
            f"在 {a.scored} 次有後續的預測中，各猜對 {a.original} 和 {a.hits} 次。"
        )

    if q in ("你猜錯過嗎", "哪次猜錯", "最近猜錯", "哪裡猜錯了", "上次猜錯"):
        for row in reversed(x.history):
            if row.predicted is not None and row.predicted != row.value:
                return f"{when(x.kind, row.at)}確認的是 {row.value}（{scene(x.kind, row.value)}），在此之前我以為會是 {row.predicted}。已把這次結果納入下一次預測。"
        return "保留的最近一段沒有首選猜錯的紀錄。"
    if q in ("反例", "上次的反例", "最近的反例", "為什麼撤回", "撤回了什麼"):
        for note in reversed(x.events):
            u = note.change
            if u.event in ("suspended", "withdrawn"):
                event = "暫停" if u.event == "suspended" else "撤回"
                return (
                    f"在{when(x.kind, note.at)}{event}了 {u.name}。這次看到 {phrase(concrete(note.example, len(u.name)))}，順序為 {u.actual}。"
                    f"當時最近 {u.tested} 次後續確認裡，符合 {u.correct} 次。"
                )
        return "最近保留的紀錄中沒有暫停或撤回。"
    if q in ("試過嗎", "為什麼停", "上次怎麼做", "最近的試驗", "你做了什麼", "剛才發生什麼事"):
        return status(s, s.history[-1]) if s.history else "目前還沒試過按鍵。"
    if q in ("最近的規律", "怎麼知道", "為什麼用這條"):
        entry = s.pages[-1] if s.pages else None
        return meaning(s, entry) if entry else "還沒有通過後續檢查的順序。"
    if q in ("學習進度", "走到哪裡了", "進度"):
        return f"看到了{when(x.kind, x.cursor)}。目前有 {s.credit} 步自主額度，已自主按鍵 {s.spent} 次。"
    if q in ("你叫什麼", "你是誰"):
        return "我是 TFCD 本機研究程式。會從確認的變化學規律，按鍵只作用在軟體模擬器。"
    if q in ("幫助", "怎麼問"):
        return "可以問「下一個變化」「最近的反例」「上次怎麼做」，或用已學的詞問「如果在轉盤先甲再乙避開 3」。"
    if found := re.fullmatch("(" + WORD + ")(?:是什麼意思|是什麼|的例子|是怎麼學的|怎麼來的|的意思)", q):
        return claim(s, found[1])
    if found := re.fullmatch("(" + WORD + ")(?:在哪裡試過|試過嗎|有成功嗎)", q):
        page = s.basis(found[1])
        if page is None:
            return "找不到這個詞的例子。"
        matches = [trial for trial in s.history if page.rule in trial.attempt.goal.words]
        return status(s, matches[-1]) if matches else "最近保留的試驗中沒有這個順序。"
    if s.basis(q):
        return claim(s, q)
    short = (
        q.removeprefix("如果")
        .removeprefix("能不能")
        .removeprefix("可以")
        .removesuffix("嗎")
        .removesuffix("呢")
    )
    try:
        key, goal = intent(s, short, room)
    except ValueError:
        return "還沒學過這個詞或問法。請用已記住的名稱，或問「最近的規律」「哪次猜錯」「下一步」。"
    return preview(s, key, goal)
