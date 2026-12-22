"""Separate occurrence, inferred meaning and readiness to reenact a learned sentence."""

from __future__ import annotations

import secrets
from copy import deepcopy
from typing import TYPE_CHECKING, Any, NamedTuple

from .itinerary import Itinerary, follow, plan
from .life_room import commit, describe, receipt
from .living import HOUSE, LIVE, Life
from .living_dialog import NAMES, phrase
from .play import BUDGET
from .play_space import INSTRUMENTS
from .recall import Index, interpret, observed
from .rhythm import number
from .utter_view import form
from .utterance import Workbook, spelling

if TYPE_CHECKING:
    from .lab import Lab


class Offer(NamedTuple):
    parent: str
    key: str
    text: str
    room: str
    route: Itinerary


ISSUE = {
    "collision": "兩份記憶裡有同名的詞。請先確認要用哪一個，並為它另取名字。",
    "overlap": "兩個名稱在這句話裡重疊，還不能確定詞界。",
    "conflict": "句子示範彼此矛盾。請先核對「從示範學語」的紀錄。",
    "ambiguous": "有幾種不同讀法。需要能分辨它們的示範。",
    "limit": "句子太長或解釋過多。請先拆成短句。",
    "unknown": "還讀不懂這個組合。先為一段觀測取名，再到「從示範學語」教句型。",
}
REASON = {
    "unknown": "目前的按鍵紀錄還找不到完整的連續路徑。",
    "budget": f"已知路徑需要超過 {BUDGET} 步，不能在一次額度內試走。",
    "impossible": "已知限制下無路可走。",
}


def inspect(
    book: Workbook, state: Life, text: str, room: str, avoid: int | None
) -> tuple[dict[str, Any], Itinerary | None]:
    if not isinstance(room, str) or room not in INSTRUMENTS:
        raise ValueError("unknown instrument")
    if avoid is not None:
        number(avoid, 7)
    query = spelling(text)
    a = interpret(book, state, query)
    doc: dict[str, Any] = dict(
        sentence=query,
        status=a.status,
        room=room,
        avoid=avoid,
        lessons=len(book.lessons),
        names=sorted(state.named),
    )
    labels = {p.rule: w for w, p in state.named.items()}
    if not a.output:
        doc.update(
            text=ISSUE.get(a.status, ISSUE["unknown"]),
            options=[[labels[x] for x in result] for result in a.options[:4]],
        )
        return doc, None
    path = plan(state.rooms[room].graph, a.output, avoid)
    source = book.taught()
    seen = {}
    for _, frame in a.trees[0].patterns():
        rule = source.rules[frame]
        if not rule.supported:
            raise ValueError("unsupported rule")
        examples = form(rule)
        examples["demonstrations"] = [
            {"sentence": p.text, "tick": p.tick} for p in book.lessons if p.text in examples["witness"]
        ]
        seen[frame] = examples
    words = [labels[x] for x in a.output]
    basis = [
        dict(
            name=w,
            rule=state.named[w].rule,
            kind=state.named[w].kind,
            at=state.named[w].at,
            active=state.named[w].rule in state.study.ideas.qualified(),
        )
        for w in dict.fromkeys(words)
    ]
    summary = [f"「{query}」的順序是" + "、".join(words) + "。"]
    traces = []
    for key, stream in state.streams.items():
        index = Index.build(observed(stream))
        hit = index.locate(a.output)
        unit = "分鐘" if key == HOUSE else "秒"
        where = f"最近 {len(index.events)} 個確認狀態" if key == LIVE else f"前 {stream.cursor:,} {unit}"
        duration = f"最近一次在第 {hit.last.start:,} 到 {hit.last.end:,} {unit}。" if hit.last else ""
        summary.append(
            f"{NAMES[key]}{where}找到 {hit.total:,} 段，其中 {hit.separate:,} 段互不重疊。" + duration
        )
        traces.append(
            dict(
                kind=key,
                title=NAMES[key],
                unit=unit,
                through=stream.cursor,
                events=len(index.events),
                limited=key == LIVE,
                total=hit.total,
                separate=hit.separate,
                first=hit.first._asdict() if hit.first else None,
                last=hit.last._asdict() if hit.last else None,
            )
        )
    simulation = dict(
        status=path.decision,
        room=room,
        title=INSTRUMENTS[room],
        cost=path.cost,
        approach=path.approach,
        avoid=avoid,
    )
    if path.path is not None:
        keys = [i + 1 for i in path.path.keys]
        simulation.update(keys=keys, states=list(path.path.states))
        message = (
            f"在{INSTRUMENTS[room]}預計先移動 {path.approach} 步，再用 {path.cost} 步完成。尚未試走。"
        )
    else:
        message = REASON[path.decision]
    simulation["text"] = message
    summary.append(message)
    doc.update(
        text="".join(summary),
        words=words,
        sequence=a.output,
        basis=basis,
        patterns=list(seen.values()),
        traces=traces,
        simulation=simulation,
    )
    return doc, path


def exchange(lab: Lab, request: dict[str, Any]) -> dict[str, Any]:
    pending = lab.recall_plan
    lab.recall_plan = None
    op = request["op"]
    fields = {"action", "op", "sha256"}
    parent = lab.owner.current.digest
    if request.get("sha256") != parent:
        raise ValueError("stale memory")
    state = lab.mind.living or Life.create()
    book = lab.mind.writing
    doc: dict[str, Any] = dict(physical_authority=False)
    if op in ("find", "without") and set(request) == fields | {"text", "room", "avoid"} | (
        {"tick"} if op == "without" else set()
    ):
        if op == "without":
            doc["removed"] = next((p.text for p in book.lessons if p.tick == request["tick"]), None)
            book = book.forget(request["tick"])
        info, path = inspect(book, state, request["text"], request["room"], request["avoid"])
        doc.update(recall=info, text=info["text"], hypothetical=op == "without")
        if op == "find" and path and path.path:
            token = secrets.token_urlsafe(18)
            lab.recall_plan = Offer(parent, token, info["sentence"], info["room"], path)
            doc.update(token=token)
    elif (
        op in ("accept", "cancel")
        and pending
        and set(request) == fields | {"token"}
        and pending.key == request.get("token")
        and parent == pending.parent
    ):
        if op == "cancel":
            return dict(
                **doc,
                life=describe(state),
                saved=True,
                sha256=parent,
                text="已取消，沒有按鍵或改寫記憶。",
            )
        final = interpret(book, state, pending.text)
        if final.output != pending.route.words or not lab.mind.living:
            raise ValueError("changed interpretation")
        later = deepcopy(state)
        trials = follow(later, pending.room, pending.route)
        # Validate every section, history boundary and count before publishing the aggregate.
        checked = Life.read(later.pack())
        actual = [receipt(checked, t) for t in trials]
        last = trials[-1].attempt
        observations = (trials[0].attempt.start, *(s.seen for t in trials for s in t.attempt.steps))
        if last.decision == "done":
            message = f"已在{INSTRUMENTS[pending.room]}按了 {len(observations) - 1} 次，完成「{pending.text}」。"
        else:
            step = last.steps[-1]
            message = f"第 {len(observations) - 1} 次按鍵預期 {step.expected}，實際看到 {step.seen}，已停下並撤回舊按鍵表。"
        commit(lab, checked)
        state = checked
        doc.update(
            text=message + "實際顯示為 " + phrase(observations) + "。",
            done=last.decision == "done",
            records=actual,
            observed=observations,
        )
    else:
        raise ValueError("expired preview or invalid operation")
    doc.update(life=describe(state), sha256=lab.owner.current.digest, saved=lab.mind.living is not None)
    return doc


def reply(lab: Lab, text: str) -> dict[str, Any]:
    query = text.strip()[2:].strip().rstrip("？?。")
    try:
        info, _ = inspect(lab.mind.writing, lab.mind.living or Life.create(), query, "dial", None)
    except ValueError:
        info = dict(text="可輸入「回想 交替兩次」，使用已取的名稱和學過的句型。")
    return dict(
        kind="recall",
        source="自主研習",
        text=info["text"],
        recall=info,
        word="",
        keys=[],
        path=[],
        physical_authority=False,
        sha256=lab.owner.current.digest,
    )
