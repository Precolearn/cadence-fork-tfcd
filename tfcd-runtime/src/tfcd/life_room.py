"""An explicit, revision-checked boundary between dialogue, learning and a virtual experiment."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any

from .experience import PUBLIC, Experience, tape
from .living import HOUSE, LIVE, ROOMS, Life, Proof, Trial
from .living_dialog import (
    NAMES,
    PURPOSES,
    answer,
    cleaned,
    intent,
    label,
    meaning,
    proposal,
    scene,
    status,
)
from .motifs import concrete
from .play import BUDGET
from .play_space import INSTRUMENTS

if TYPE_CHECKING:
    from .lab import Lab

CONFIRM = "清除自主研習"


def receipt(s: Life, t: Trial) -> dict[str, Any]:
    a = t.attempt
    return dict(
        tick=t.tick,
        kind=t.kind,
        at=t.at,
        room=t.room,
        auto=t.auto,
        words=a.goal.words,
        avoid=a.goal.avoid,
        seen=a.seen,
        keys=[k.key + 1 for k in a.steps],
        expected=[k.expected for k in a.steps],
        decision=a.decision,
        planned=a.planned,
        begin=a.begin,
        text=status(s, t),
    )


def learned(s: Life, p: Proof) -> dict[str, Any]:
    return dict(
        rule=p.rule,
        title=label(s, p.rule),
        kind=p.kind,
        at=p.at,
        active=p.rule in s.study.ideas.qualified(),
        samples=[concrete(v, len(p.rule)) for v in p.samples],
        text=meaning(s, p),
        tested={k: v.status(p.rule) for k, v in s.rooms.items()},
    )


def progress(x: Experience) -> dict[str, Any]:
    return dict(
        kind=x.kind,
        name=NAMES[x.kind],
        at=x.cursor,
        length=len(tape(x.kind)) if x.kind in PUBLIC else None,
        unit="分鐘" if x.kind == HOUSE else "秒",
        ended=x.ended,
        total=x.ideas.total,
        borrowed=len(x.ideas.imported),
        active=x.ideas.qualified(),
        stats=asdict(x.stats),
    )


def describe(s: Life) -> dict[str, Any]:
    x = s.study
    act = s.choose()
    pool = [*(s.named[k] for k in sorted(s.named)), *reversed(s.pages)]
    seen = {p.rule for p in pool}
    for source in reversed(tuple(s.streams.values())):
        for w in source.ideas.qualified():
            if w not in seen and (v := s.basis(w)):
                pool.append(v)
                seen.add(w)
    unique = {p.rule: p for p in reversed(pool)}
    return dict(
        clock=s.clock,
        live=x.kind == LIVE,
        through=s.through,
        done=x.kind == HOUSE and x.ended and not act,
        streams=[progress(y) for y in s.streams.values()],
        changes=s.changes,
        legend=[scene(x.kind, i) for i in range(8)],
        history=[row._asdict() for row in x.history],
        events=[
            dict(
                at=u.at,
                number=u.number,
                example=concrete(u.example, len(u.change.name)),
                **u.change._asdict(),
            )
            for u in x.events
        ],
        prediction=proposal(s),
        credit=s.credit,
        spent=s.spent,
        capacity=BUDGET,
        words=[learned(s, page) for page in reversed(tuple(unique.values()))],
        names=sorted(s.named),
        trials=[receipt(s, t) for t in reversed(s.history)],
        rooms={
            key: dict(
                name=INSTRUMENTS[key],
                here=v.graph.here,
                cells=list(v.graph.cells),
                known=v.graph.known,
                presses=v.graph.pressed,
                revisions=v.graph.revisions,
                total=v.attempts,
                done=v.done,
                refused=v.refused,
                incomplete=v.incomplete,
            )
            for key, v in s.rooms.items()
        },
        plan=dict(room=act.room, targets=act.goal.words, purpose=PURPOSES[act.motive]) if act else None,
        next=answer(s, "下一步"),
    )


def commit(lab: Lab, state: Life | None) -> None:
    if lab.revoked:
        raise RuntimeError("failed transaction")
    previous = lab.mind.living
    delta = state.clock - (previous.clock if previous else 0) if state else 1
    if delta <= 0 or lab.owner.current.tick != lab.mind.clock:
        raise ValueError("invalid learning clock")
    candidate = replace(lab.mind, living=state, clock=lab.mind.clock + delta)
    data = candidate.pack()
    lab.revoked = True
    lab.owner.publish(candidate.clock, data)
    lab.mind = candidate
    lab.token = None
    lab.dialogue.previous = None
    lab.diary_focus = lab.sense_focus = None
    lab.sampling = None
    lab.revoked = False


def advance(s: Life, steps: int) -> list[str]:
    if type(steps) is not int or not 1 <= steps <= 32:
        raise ValueError("expected 1 to 32 steps")
    events = []
    for _ in range(steps):
        reason = s.step()
        events.append(reason)
        if reason in ("finished", "wait") or (
            reason in PURPOSES and s.history[-1].attempt.decision == "changed"
        ):
            break
    return events


def exchange(lab: Lab, request: dict[str, Any]) -> dict[str, Any]:
    if lab.revoked:
        raise RuntimeError("failed transaction")
    op = request["op"]
    only = {"action", "op"}
    current = lab.mind.living
    state = current or Life.create()
    message = ""
    events = []
    if op == "open" and set(request) == only:
        pass
    elif op == "say" and set(request) == only | {"text", "room"} and request["room"] in ROOMS:
        message = answer(state, request["text"], request["room"])
    else:
        keys = only | {"sha256"}
        if request.get("sha256") != lab.owner.current.digest:
            raise ValueError("stale revision")
        later = deepcopy(state)
        if op == "advance" and set(request) == keys:
            events = advance(later, 1)
        elif op == "run" and set(request) == keys | {"steps"}:
            events = advance(later, request["steps"])
        elif op == "try" and set(request) == keys | {"text", "room"}:
            room, goal = intent(later, cleaned(request["text"]), request["room"])
            message = status(later, later.practice(room, goal))
        elif op == "remember" and set(request) == keys | {"word", "rule"}:
            later.remember(request["word"], request["rule"])
            message = meaning(later, later.named[request["word"]])
        elif op == "forget" and set(request) == keys | {"word"}:
            later.forget(request["word"])
            message = "已移除名稱，學過的按鍵與規律不變。"
        elif op == "shift" and set(request) == keys | {"room"} and request["room"] in ROOMS:
            later.shift(request["room"])
            message = "模擬器的按鍵接線已改變。學習程式要等到預測與觀察不同時，才能察覺。"
        elif op == "clear" and set(request) == keys | {"confirm"} and request["confirm"] == CONFIRM:
            if current:
                commit(lab, None)
            state = Life.create()
            message = "自主研習已清空。其他實驗保留。"
        else:
            raise ValueError("unsupported operation")
        if later.clock != state.clock and op != "clear":
            commit(lab, later)
            state = later
    return dict(
        life=describe(state),
        text=message,
        steps=events,
        physical_authority=False,
        sha256=lab.owner.current.digest,
        saved=lab.mind.living is not None,
    )


def reply(lab: Lab, text: str) -> dict[str, Any]:
    state = lab.mind.living or Life.create()
    return dict(
        kind="life",
        word="",
        source="自主研習",
        text=answer(state, text.strip()[2:].strip() or "學習進度"),
        path=[],
        keys=[],
        sha256=lab.owner.current.digest,
        physical_authority=False,
    )
