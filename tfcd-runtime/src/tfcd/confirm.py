"""A request for active evidence, separate from all passive language queries."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

from .recipes import Flash, members
from .seasons import season
from .stations import active, publish
from .witness import Finding, Goal, Reading, next_test, parse
from .workrooms import ROOMS
from .workshop import LOG_SIZE, Entry, Workshop

if TYPE_CHECKING:
    from .lab import Lab


def record_test(
    work: Workshop,
    goal: Goal,
    previous: tuple[Reading, ...],
    prediction: Reading,
    signal: Flash | None,
    step: int,
    receipt: str,
) -> Entry:
    """Append one independently chosen local trial and retire contradicted skills."""
    page = work.pages[goal.name]
    if work.plan or next_test(page.book, goal, previous) != prediction:
        raise ValueError("unrequested intervention or unfinished inventory")
    if work.events and step <= work.events[-1].when:
        raise ValueError("old intervention")
    slot = page.book.at(prediction.lamp)
    old = slot.choices.bit_count()
    lost = page.book.learn(slot.key, prediction.mask, signal, step)
    size = len(page.skills)
    if lost:
        page.skills = {k: v for k, v in page.skills.items() if v.valid(page.book)}
    removed = size - len(page.skills)
    page.questions += 1
    page.withdrawals += removed
    observed = Entry(
        step,
        goal.name,
        "local",
        slot.key,
        prediction.mask,
        slot.lamp,
        signal is not None,
        old,
        slot.choices.bit_count(),
        0,
        lost,
        removed,
        (),
        False,
        (),
        (),
        receipt,
    )
    Entry.read(observed.pack(), step, work.pages)
    work.events = [*work.events, observed][-LOG_SIZE:]
    work.turns += 1
    return observed


def explanation(work: Workshop, goal: Goal, outcome: Finding, probes: tuple[Reading, ...]) -> str:
    if not outcome.substantiated(goal, probes):
        raise ValueError("a claim without its observations")
    labels = work.pages[goal.name].names
    name = labels[goal.lamp]
    text = f"在{ROOMS[goal.name]}獨立測了 {len(probes)} 次。"
    if outcome.tag == "unknown":
        return text + "目前證據不足，我先保留判斷。"
    if outcome.tag == "yes":
        steps = " → ".join(labels[i] for i in outcome.steps)
        return text + f"各步條件都成立，可依序取得「{steps}」。還要實際走到各站才能完成。"
    if not outcome.excluded:
        return "限制已排除目標本身，無法取得。這個結論不需試驗。"
    inside = "、".join(labels[k] for k in members(outcome.excluded))
    return text + (
        f"即使給足其他允許的材料，「{inside}」仍沒有一項能先亮起。"
        f"依這次試驗和材料只會促成操作的假設，從空白開始無法取得「{name}」。"
    )


def confirm(lab: Lab, text: str, digest: str) -> dict[str, Any]:
    """The caller holds Lab.lock. Every sample is published before choosing the next."""
    w = active(lab)
    if lab.owner.current.digest != digest:
        raise ValueError("stale workshop")
    goal = parse(w, text)
    if goal is None or w.plan:
        raise ValueError("finish the active chain or name a known material")
    records: list[dict[str, Any]] = []
    probes: tuple[Reading, ...] = ()
    while True:
        w = active(lab)
        page = w.pages[goal.name]
        suggestion = next_test(page.book, goal, probes)
        if isinstance(suggestion, Finding):
            return dict(
                kind="workshop",
                source="當場試驗",
                keys=[],
                path=[],
                physical_authority=False,
                sha256=lab.owner.current.digest,
                generation=lab.owner.current.generation,
                text=explanation(w, goal, suggestion, probes),
                verdict=suggestion.tag,
                inputs=records,
                steps=[page.names[k] for k in suggestion.steps],
                cut=[page.names[k] for k in members(suggestion.excluded)],
            )
        # The private port cannot create materials, route an actuator or move the robot.
        site = season(w.seed, goal.name, w.shifts[goal.name])
        key = page.book.at(suggestion.lamp).key
        flash = site.sample(key, suggestion.mask)
        update = copy.deepcopy(w)
        event = record_test(
            update, goal, probes, suggestion, flash, lab.mind.clock + 1, lab.owner.current.digest
        )
        publish(lab, update)
        probes = (*probes, Reading(event.lamp, event.mask, event.success))
        records.append(
            dict(
                tick=event.when,
                room=ROOMS[goal.name],
                target=page.names[event.lamp],
                inputs=[page.names[i] for i in members(event.mask)],
                yes=event.success,
                changed=event.conflict,
                prior=event.receipt,
            )
        )
