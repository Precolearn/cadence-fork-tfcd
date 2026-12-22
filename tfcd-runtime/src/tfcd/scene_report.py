"""Explanations and visual replay of a grid prediction. Never drives a device."""

from __future__ import annotations

from typing import Any

from .motor_phrases import Phrase
from .scene_cards import Card, Course
from .scene_rules import LARGER, SMALLER, Guide, LessonBook, Meaning, Response, referents
from .tiles import BACK, FORWARD, LEFT, RIGHT, STEP, WAIT, Sight, neighbor

SHAPES = ("方塊", "圓柱", "圓盤")
HUES = ("黃色", "綠色", "紅色", "藍色")
PATHS = ("先橫後直", "先直後橫", "橫向起步、兩軸交替", "直向起步、兩軸交替")
VERBS = ("走到物件", "向前推", "往回拉")
ACTIONS = ("左轉", "右轉", "等待", "前進", "推", "拉")
EXPLANATIONS = {
    "unknown": "有詞還沒學過或還沒有唯一意思。",
    "ambiguous": "仍有多個物件符合描述，先不選。",
    "no_target": "找不到符合全部條件的物件。",
    "intent": "還不能確定該走、推或拉。",
    "route": "沿哪一條路走還有不同解釋。",
    "manner": "修飾動作的位置或順序仍不明確。",
    "turn": "轉身有兩種走法，需要方向示範。",
    "force": "施力次數沒有一致的示範。",
    "length": "這條路徑不在允許的長度內。",
    "plan": "已有一條可模擬的路線。",
}


def pattern(p: Phrase) -> str:
    parts = []
    for label, turns in (("轉向前", p.enter), ("轉向後", p.approach)):
        if turns:
            parts.append(label + "依序轉" + "".join("左" if a == LEFT else "右" for a in turns))
    if p.rest:
        parts.append(f"每次移動後等 {p.rest} 步")
    return "，".join(parts)


def explain(item: Meaning) -> list[str]:
    roles = []
    if item.form is not None:
        roles.append(SHAPES[item.form])
    if item.hue is not None:
        roles.append(HUES[item.hue])
    if item.relative == LARGER:
        roles.append("同組裡較大")
    elif item.relative == SMALLER:
        roles.append("同組裡較小")
    if item.contact is not None:
        roles.append(VERBS[item.contact])
    if item.path is not None:
        roles.append(PATHS[item.path])
    if len(item.phrases) == 1:
        roles.append(pattern(next(iter(item.phrases))))
    elif item.phrases:
        roles.append("動作位置待釐清")
    return roles


def dictionary(course: Course, book: LessonBook, guide: Guide) -> list[dict[str, Any]]:
    rows = []
    for k, word in enumerate(course.tokens):
        facts = book.clues.get(k)
        item = guide.lexicon.get(k)
        rows.append(
            dict(
                word=word,
                count=facts.seen if facts else 0,
                roles=explain(item) if item else [],
                ranks=facts.ranks if facts else [],
                low=facts.low if facts else 0,
                high=facts.high if facts else 0,
            )
        )
    return rows


def diagram(s: Sight, labels: tuple[str, ...]) -> dict[str, Any]:
    return dict(
        words=list(labels),
        tiles=[list(obj) for obj in s.tiles],
        origin=s.origin,
        facing=s.facing,
        side=s.side,
    )


def prompt(course: Course, c: Card) -> dict[str, Any]:
    return dict(number=c.number + 1, **diagram(c.view, tuple(course.tokens[k] for k in c.view.words)))


def replay(s: Sight, r: Response, g: Guide) -> list[list[int]]:
    """Render the candidate in a private grid, including learned repeat counts."""
    if r.actions is None or r.cell is None:
        return []
    pos = s.origin
    face = s.facing
    tile = s.at(r.cell)
    if tile is None:
        raise ValueError("absent goal")
    movable = r.cell
    count = 0
    history = []
    for step in r.actions:
        if step in (LEFT, RIGHT):
            face = (face + (1 if step == RIGHT else -1)) % 4
        elif step == STEP:
            next_cell = neighbor(pos, face, s.side)
            if next_cell is None:
                raise ValueError("off the board")
            pos = next_cell
        elif step in (BACK, FORWARD):
            if pos != movable:
                raise ValueError("out of reach")
            count += 1
            cost = g.force[tile.rank - 1]
            if cost is None:
                raise ValueError("unknown force")
            if count == cost:
                where = face if step == FORWARD else (face + 2) % 4
                next_cell = neighbor(pos, where, s.side)
                if next_cell is None or s.at(next_cell) is not None:
                    raise ValueError("obstacle")
                movable = pos = next_cell
                count = 0
        elif step != WAIT:
            raise ValueError("bad movement")
        history.append([pos, face, step, movable])
    if count or pos != movable:
        raise ValueError("unfinished action")
    return history


def forecast(view: Sight, g: Guide, expected: bytes | None = None) -> dict[str, Any]:
    # No reference trajectory enters the prediction or the replay.
    r = g.predict(view)
    sequence = replay(view, r, g)
    meanings = g.describe(view)
    choices = referents(view, meanings) if meanings else ()
    check = None
    if expected is not None and r.actions is not None:
        match = expected == r.actions
        common = 0
        for a, b in zip(expected, r.actions, strict=False):
            if a != b:
                break
            common += 1
        check = dict(
            exact=match,
            length=len(expected),
            correct=common,
            expected=ACTIONS[expected[common]] if common < len(expected) else "結束",
            actual=ACTIONS[r.actions[common]] if common < len(r.actions) else "結束",
        )
    return dict(
        status=r.status,
        reason=EXPLANATIONS[r.status],
        focus=r.cell,
        steps=sequence,
        choices=[t.cell for t in choices],
        check=check,
    )
