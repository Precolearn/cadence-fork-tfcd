"""Local, one-use control of simulated experiments sharing the questioner's vocabulary."""

from __future__ import annotations

import secrets
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

from .correspondence import LIMIT, translate
from .itinerary import Itinerary
from .play import BUDGET, CAPACITY
from .play_space import INSTRUMENTS
from .recall import interpret
from .relay import Choice, Contact, Search, decide
from .relay_book import STEPS, Library
from .rhythm import number
from .spotcheck import MAX_DRAW, challenge, miss_bound
from .utterance import spelling

if TYPE_CHECKING:
    from .lab import Lab

LABELS = {**INSTRUMENTS, "drum": "轉鼓", "elbow": "局部換鍵轉盤"}
END = {
    "budget": "這次的探查步數已用完。",
    "predicted": "每個格子都有一致的推測或實測值。尚未實測的格子仍可能出錯。",
    "observed": "這台裝置的 32 格都已經按過。",
    "no_frontier": "這次的額度不夠走到待查的按鍵。",
    "rejected": "這次看到的值排除了所有舊經驗。已停步，保留實際觀察。",
    "changed": "已知結果改變。已停步。",
    "done": "試走完成。",
    "inconclusive": "抽中的格子無法在額度內走完。這次沒有驗證結果。",
    "checked": "抽中各格及沿途的結果都符合推測。其餘推測仍可能出錯。",
}


class Ticket(NamedTuple):
    digest: str
    token: str
    text: str
    choice: Choice


def detail(c: Contact) -> dict[str, Any]:
    return dict(**c._asdict(), surprise=c.surprise)


def summary(lib: Library | None, lab: Lab) -> dict[str, Any]:
    life = lab.mind.living
    doc: dict[str, Any] = dict(
        used=lib.cost if lib else 0,
        names=sorted(life.named) if life else [],
        words=len(lab.mind.writing.lessons),
        labels=LABELS,
        capacity=LIMIT,
        examples=[],
        panel=None,
    )
    if lib is None:
        return doc
    doc["examples"] = [dict(title=LABELS[w.design], cost=len(w.contacts)) for w in lib.old]
    if not (w := lib.current):
        return doc
    state = w.graph
    b = translate(lib.bank, state)
    mixed = b.projection()
    left = STEPS - state.pressed
    candidate = b.probe(min(8, left), check=True)
    info = None
    if candidate:
        info = dict(keys=candidate.keys, eliminated=candidate.points if b.count else 0)
    doc["panel"] = dict(
        label=LABELS[w.design],
        seed=w.seed,
        at=state.here,
        count=b.count,
        families=b.families,
        known=state.known,
        extra=CAPACITY - mixed.count(None) - state.known,
        cost=state.pressed,
        remaining=left,
        observed=b.evidence,
        projection=mixed,
        available=bool(state.known == CAPACITY and not b.candidates and len(lib.old) < LIMIT),
        probe=info,
        recent=[detail(c) for c in w.contacts[-24:]],
    )
    return doc


def line(path: Itinerary) -> dict[str, Any]:
    return dict(
        status=path.decision,
        approach=path.approach,
        keys=path.path.keys if path.path else [],
        states=path.path.states if path.path else [],
    )


def route(lab: Lab, lib: Library, query: str, avoid: int | None) -> tuple[dict[str, Any], Choice | None]:
    if not lib.current:
        raise ValueError("open an instrument")
    if avoid is not None:
        number(avoid, 7)
    state = lab.mind.living
    if not state or not state.named:
        return dict(text="請先在自主研習替觀察到的順序取名。"), None
    answer = interpret(lab.mind.writing, state, query)
    if not answer.output:
        return dict(text="目前無法確定這個句意，請核對名稱和句型示範。", status=answer.status), None
    choice = decide(translate(lib.bank, lib.current.graph), answer.output, avoid)
    out: dict[str, Any] = dict(
        sentence=query,
        order=answer.output,
        avoid=avoid,
        measured=line(choice.measured),
        inferred=line(choice.conditional),
        borrowed=choice.borrowed,
    )
    text = "已觀察的按鍵就足夠，可以試走。"
    active = choice.active
    if not active or not active.path:
        if choice.conditional.path and avoid is not None:
            text = "避開顯示值時，只能使用真正按過的路線。"
        elif choice.measured.decision == "budget":
            text = "這條路線超出 24 步額度。"
        elif choice.measured.decision == "impossible":
            text = "在已知條件下不能完成。"
        else:
            text = "尚未找到能走完的路線。"
        return dict(**out, text=text), None
    if len(lib.current.contacts) + len(active.path.keys) > STEPS:
        return dict(**out, text="這台裝置的剩餘紀錄空間不夠，不能試走。"), None
    if active == choice.conditional and not choice.measured.path:
        text = "這條推測路線包含尚未按過的鍵。可能先走錯一步才停下。"
    return dict(**out, text=text, selected="observed" if choice.measured.path else "inferred"), choice


def persist(lab: Lab, lib: Library | None) -> None:
    before = lab.mind
    cost = lib.cost - (before.relay.cost if before.relay else 0) if lib else 0
    after = replace(before, relay=lib, clock=number(before.clock + max(1, cost)))
    if before.clock != lab.owner.current.tick or cost < 0:
        raise ValueError("invalid clock")
    if lib:
        Library.read(lib.pack(), after.clock)
    data = after.pack()
    lab.revoked = True
    lab.owner.publish(after.clock, data)
    lab.mind = after
    lab.diary_focus = lab.sense_focus = None
    lab.sampling = None
    lab.revoked = False


def exchange(lab: Lab, request: dict[str, Any]) -> dict[str, Any]:
    op = request.get("op")
    pending = lab.relay_plan
    lab.relay_plan = None
    lab.utter_plan = lab.recall_plan = None
    lab.token = None
    lab.dialogue.previous = None
    lib = lab.mind.relay
    parent = lab.owner.current.digest
    fields = {"op", "action", "sha256"}
    extra: dict[str, Any] = {}
    changed = False
    result: Search | None = None
    message = ""
    if op == "open" and set(request) == {"op", "action"}:
        pass
    elif request.get("sha256") != parent:
        raise ValueError("stale memory")
    elif op == "learn" and not lib and set(request) == fields:
        lib = Library.initialize(5101)
        message = f"在三台舊裝置上按了 {lib.cost} 次，記下每一格。"
        changed = True
    elif not lib:
        raise ValueError("learn the earlier devices first")
    elif op == "begin" and set(request) == fields | {"design", "seed"}:
        if not isinstance(request["design"], str) or request["design"] not in LABELS:
            raise ValueError("unknown instrument")
        lib = lib.begin(request["design"], number(request["seed"], 999999))
        message = "已接上另一台模擬器，尚未按鍵。"
        changed = True
    elif op == "adopt" and set(request) == fields:
        lib = lib.adopt()
        message = "已收下完整的新規則。下一台可以用這份經驗推演。"
        changed = True
    elif op in ("survey", "verify") and set(request) == fields | {"limit"}:
        lib, result = lib.check(number(request["limit"], BUDGET), verify=op == "verify")
        changed = bool(result.contacts)
    elif op == "sample" and set(request) == fields | {"size", "limit"} and lib.current:
        walk = lib.current
        budget = min(number(request["limit"], BUDGET), STEPS - len(walk.contacts))
        if not budget:
            raise ValueError("no steps available")
        bank = lib.bank
        test = challenge(
            translate(bank, walk.graph),
            walk.resume(bank).press,
            number(request["size"], MAX_DRAW),
            budget,
        )
        result = test.outcome
        if result.reason == "changed":
            raise ValueError("simulation changed, cannot save a static transcript")
        if result.contacts:
            lib = replace(lib, current=walk.extend(result))
            changed = True
        extra["sample"] = dict(
            available=test.available,
            selected=test.sample,
            visited=test.covered,
            checked=test.checked,
            needed=test.needed,
            miss_one=str(miss_bound(test.available, 1, len(test.sample))),
        )
    elif op == "plan" and set(request) == fields | {"query", "avoid"}:
        query = spelling(request["query"])
        info, choice = route(lab, lib, query, request["avoid"])
        extra["proposal"] = info
        message = info["text"]
        if choice:
            key = secrets.token_urlsafe(18)
            lab.relay_plan = Ticket(parent, key, query, choice)
            extra["token"] = key
    elif (
        op in ("accept", "cancel")
        and pending
        and set(request) == fields | {"token"}
        and parent == pending.digest
        and pending.token == request["token"]
    ):
        if op == "accept":
            _, now = route(lab, lib, pending.text, pending.choice.measured.avoid)
            if not now or now != pending.choice:
                raise ValueError("stale meaning")
            lib, result = lib.try_out(now)
            changed = True
        else:
            message = "已取消，沒有按鍵。"
    elif op == "erase" and set(request) == fields | {"words"} and request["words"] == "清除換機筆記":
        lib = None
        changed = True
        message = "已清除換機筆記。自主研習和語句示範仍保留。"
    else:
        raise ValueError("invalid relay request")
    if result is not None:
        extra["experiment"] = dict(reason=result.reason, steps=[detail(c) for c in result.contacts])
        message = f"這次按了 {len(result.contacts)} 次。" + END[result.reason]
    if changed:
        persist(lab, lib)
    return dict(
        relay=summary(lib, lab),
        sha256=lab.owner.current.digest,
        physical_authority=False,
        text=message,
        **extra,
    )
