"""Connect the forager to learned navigation and the durability boundary of one Lab."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from .camp import Camp, preview
from .comparisons import ANSWERS, Pair
from .habitat import RESERVE, Preference, choose, split
from .orchard import INTERVAL, Site, condition, reward, room, sample
from .worlds import NAMES, SIZE

if TYPE_CHECKING:
    from .lab import Lab


def route(lab: Lab, record: Camp) -> tuple[Site, Site]:
    name = room(record.turn)
    mind = lab.mind
    if not mind.ready(name):
        raise ValueError("unconfirmed map")
    rng = np.random.default_rng([9173, record.seed, record.turn])
    start = mind.position[name]
    found = []
    for slot in rng.permutation(SIZE**2):
        goal = divmod(int(slot), SIZE)
        if start == goal:
            continue
        keys = mind.route(name, goal)
        if not keys or len(keys) > 8:
            continue
        path = [start]
        for k in keys:
            path.append(mind.models[name].infer(path[-1], k))
        if path[-1] != goal:
            raise RuntimeError("planner did not reach the offered site")
        found.append(Site(goal, tuple(keys), tuple(path)))
        if len(found) == 2:
            return found[0], found[1]
    raise RuntimeError("missing reachable stations")


def save(lab: Lab, record: Camp) -> None:
    if lab.revoked or lab.mind.clock != lab.owner.current.tick:
        raise RuntimeError("stale foraging state")
    fresh = replace(lab.mind, clock=lab.mind.clock + 1, camp=record)
    payload = fresh.pack()
    lab.revoked = True
    lab.token = None
    lab.dialogue.previous = None
    lab.owner.publish(fresh.clock, payload)
    lab.mind = fresh
    lab.revoked = False


def advance(lab: Lab, *, policy: str = "active") -> dict[str, Any]:
    """At most one foraging visit, one rest or one reorientation per request."""
    if lab.revoked or lab.owner.current.tick != lab.mind.clock:
        raise RuntimeError("reopen after a failed commit")
    state = lab.mind.camp or Camp(lab.seed)
    if state.level < RESERVE:
        save(lab, state.rest())
        return dict(event="rest", text="暫停移動，日照補回 4 點。", oriented=0)
    name = room(state.turn)
    start = lab.mind.clock
    if not lab.mind.ready(name) or lab.mind.trial_budget < 8:
        lab.train(name, adaptive=True)
    observed = lab.mind.clock - start
    if not lab.mind.ready(name):
        return dict(
            event="study",
            text=f"觀察{NAMES[name]} {observed} 步。還沒有可靠的路線，先不試走。",
            oriented=observed,
        )
    lab.active = name
    routes = route(lab, state)
    pairs = sample(state.seed, state.turn, name)
    if policy == "local" and state.turn and state.turn % INTERVAL == 0:
        state = replace(state, preference=Preference())
    rng = np.random.default_rng([10873, state.seed, state.turn])
    choice = choose(
        state.preference,
        pairs,
        (len(routes[0].keys), len(routes[1].keys)),
        state.level,
        policy=policy,
        random=(int(rng.integers(0, 4)), int(rng.integers(1, 3))),
    )
    target = routes[choice.side - 1]
    # A movement, its feedback, and the resulting preference share one publish.
    # Interventions borrowed to validate the map were committed separately.
    lab.revoked = True
    lab.dialogue.previous = None
    lab.token = None
    success = lab.mind.demonstrate(
        lab.worlds[name], list(target.keys), list(target.path), "", lab.owner.current.digest
    )
    if success:
        pair = pairs[choice.option]
        observed_gain = reward(condition(state.seed, state.turn, state.shift), pair, choice.side)
        newer = state.finish(choice, pair, routes, lab.mind.clock, observed_gain, policy)
        lab.mind.camp = newer
        status = dict(
            event="fed",
            text=f"走到{'甲乙'[choice.side - 1]}站，得到 {observed_gain} 點。",
            oriented=observed,
        )
    else:
        status = dict(
            event="mismatch",
            text="路線與預測不符。已停止試走，沒有取得補給或改寫偏好。",
            oriented=observed,
        )
    lab.owner.publish(lab.mind.clock, lab.mind.pack())
    lab.revoked = False
    return status


def explain(state: Camp, request: str) -> str:
    q = request.strip().rstrip("？?").split()
    if not q or len(request) > 96:
        raise ValueError("expected a short habitat question")
    if q[0] in ("棲地", "棲地狀態") and len(q) == 1:
        return f"完成 {state.turn} 次補給。滿額 {state.hits} 次，同分 {state.ties} 次。模擬儲量 {state.level} 點，休息 {state.rests} 次。"
    if not state.visits:
        return "還沒到站過。先到「自主棲地」讓它試走。"
    if q[0] in ("棲地為什麼", "棲地回想") and len(q) <= 2:
        ordinal = state.turn if len(q) == 1 else int(q[1])
        event = next((e for e in state.visits if e.turn == ordinal), None)
        if event is None:
            return "找不到這次到站。只保留最近 12 次的完整紀錄。"
        row = event.show()
        return (
            f"第 {event.turn} 次，{row['source']}。{row['motive']}。"
            + f"{row['summary']}{row['decision']}{row['outcome']}"
        )
    if q[0] == "棲地記憶" and len(q) == 1:
        t = state.preference
        hint = preview(t.focus("active"))
        text = f"當前連續 {t.active.support} 次回饋，仍有 {t.active.mask.bit_count()} 種相容寫法。"
        if hint and t.active.support:
            text += "正在考慮「" + hint[0] + "」。"
        ids = "、".join(str(m.serial) for m in t.memories)
        return text + (f"保留的舊記憶編號為 {ids}。" if ids else "還沒有可回想的舊規則。")
    if q[0] == "棲地比較" and len(q) == 5:
        from .compare_lab import sources

        _, term, src, a, b = q
        site = {
            "電路": "voltage",
            "滑車": "cart",
            "軀幹": "chest",
            "右腿": "leg",
            "右臂": "arm",
            "手機": "phone",
        }[src]
        data = sources(state.seed)[site]
        i, j = int(a) - 1, int(b) - 1
        data.show(i, j)
        if term == "目前":
            idea = state.preference.active
        else:
            serial = int(term)
            old = next((m for m in state.preference.memories if m.serial == serial), None)
            if not old:
                return "找不到這筆舊記憶。"
            idea = old.idea
        votes = split(Pair(data.values[i], data.values[j]), idea.mask)
        choices = [a for a, v in enumerate(votes) if v]
        n = idea.mask.bit_count()
        if len(choices) != 1 or not idea.support:
            return f"{n} 種寫法還無法就這兩段達成共識，先不選。"
        return f"採用「{term}」的 {idea.support} 次回饋，{n} 種相容寫法都選「{ANSWERS[choices[0]]}」。"
    return "可問「棲地狀態」「棲地為什麼」「棲地回想 3」「棲地記憶」或「棲地比較 目前 電路 1 2」。"


def answer(lab: Lab, request: str) -> dict[str, Any]:
    lab.token = None
    lab.dialogue.previous = None
    try:
        text = explain(lab.mind.camp or Camp(lab.seed), request)
    except (ValueError, KeyError, IndexError):
        text = "請確認記憶編號、訊號來源和兩個不同的片段編號。"
    return dict(
        kind="forage",
        text=text,
        source="棲地回饋",
        keys=[],
        path=[],
        sha256=lab.owner.current.digest,
        physical_authority=False,
    )


def exchange(lab: Lab, request: dict[str, Any]) -> dict[str, Any]:
    fields = {"action", "op"}
    op = request["op"]
    camp = lab.mind.camp or Camp(lab.seed)
    detail: dict[str, Any] = {}
    if op == "open" and set(request) == fields:
        detail = dict(event="open", text="依據最近一次完成的到站顯示。")
    else:
        fields.add("sha256")
        if request.get("sha256") != lab.owner.current.digest:
            raise ValueError("changed session")
        if op == "advance" and set(request) == fields:
            detail = advance(lab)
        elif op == "change" and set(request) == fields:
            save(lab, replace(camp, shift=camp.shift + 1))
            detail = dict(event="change", text="模擬器已改變補給偏好。學習器還沒看到新的回饋。")
        elif op == "recall" and set(request) == fields | {"turn"}:
            index = request["turn"]
            entry = next((e for e in camp.visits if e.turn == index), None)
            if type(index) is not int or entry is None:
                raise ValueError("visit not retained")
            detail = dict(
                event="recall", selected=entry.show(), text=f"查看第 {index} 次到站。沒有移動。"
            )
        elif op == "relate" and set(request) == fields | {"word", "turn"}:
            index = request["turn"]
            entry = next((e for e in camp.visits if e.turn == index), None)
            if (
                type(index) is not int
                or entry is None
                or not isinstance(request["word"], str)
                or request["word"] not in lab.mind.comparisons.items
            ):
                raise ValueError("unknown visit or comparison")
            result = lab.mind.comparisons.compare([request["word"]], entry.pair)
            detail = dict(
                event="relate",
                selected=entry.show(),
                text=result["text"] + " 左側代表甲站，右側代表乙站。這是事後比較，沒有改變當時的選擇。",
            )
        else:
            raise ValueError("unexpected habitat operation")
    current = lab.mind.camp or Camp(lab.seed)
    return dict(
        **detail,
        **current.view(),
        words=sorted(lab.mind.comparisons.items),
        sha256=lab.owner.current.digest,
        physical_authority=False,
    )
