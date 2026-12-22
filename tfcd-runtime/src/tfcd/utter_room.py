"""One-shot plans and verified demonstrations shared with the main sensorimotor journal."""

from __future__ import annotations

import secrets
from copy import deepcopy
from typing import TYPE_CHECKING, Any, NamedTuple

from . import utter_tutor as tutor
from .induction import State
from .life import Mind
from .utter_view import course, outcome, summary, translated, view
from .utterance import WORDS, Page, Workbook, direction, spelling
from .worlds import NAMES

if TYPE_CHECKING:
    from .lab import Lab

CONFIRM = "清除句子示範"


class Preview(NamedTuple):
    token: str
    role: str
    parent: str
    world: str
    sentence: str
    code: str
    keys: tuple[int, ...]
    path: tuple[State, ...]


def make(lab: Lab, role: str, sentence: str, code: str = "") -> Preview:
    a = lab.mind
    world = lab.active
    current = lab.owner.current
    if not a.ready(world) or current.data != a.pack() or a.clock != current.tick:
        raise ValueError("needs fresh exploration")
    q = spelling(sentence)
    if role == "trial":
        if code:
            raise ValueError("cannot supply an interpretation")
        code = "".join(outcome(a.writing.taught(), q).output)
    elif role in ("personal", "tutor"):
        a.writing.eligible(q, code)
    else:
        raise ValueError("unknown trial")
    steps = direction(code)
    path = a.imagine_effects(world, steps)
    if path is None or len(path[0]) > a.trial_budget:
        raise ValueError("not enough proved steps")
    return Preview(
        secrets.token_urlsafe(18), role, current.digest, world, q, code, tuple(path[0]), tuple(path[1])
    )


def save(lab: Lab, a: Mind) -> None:
    payload = a.pack()
    lab.revoked = True
    lab.token = None
    lab.utter_plan = None
    lab.dialogue.previous = None
    lab.owner.publish(a.clock, payload)
    lab.mind = a
    lab.revoked = False


def confirm(lab: Lab, p: Preview) -> Page:
    if p.parent != lab.owner.current.digest or p.world != lab.active:
        raise ValueError("stale observation")
    current = make(lab, p.role, p.sentence, "" if p.role == "trial" else p.code)
    if current[1:] != p[1:]:
        raise ValueError("trial changed")
    a = deepcopy(lab.mind)
    start = a.clock
    ok = a.demonstrate(lab.worlds[p.world], list(p.keys), list(p.path), "", p.parent)
    rows = a.history[-(a.clock - start) :]
    page = Page(
        a.clock,
        p.role if ok else "miss",
        p.world,
        p.sentence,
        p.code,
        tuple(row[3] for row in rows),
        (p.path[0], *(tuple(row[4]) for row in rows)),
        p.parent,
    )
    a.writing = a.writing.add(page)
    save(lab, a)
    return page


def bind(lab: Lab, sentence: str, name: str) -> Page:
    if not isinstance(name, str) or name not in lab.mind.routines:
        raise ValueError("no such experience")
    a = deepcopy(lab.mind)
    r = a.routines[name]
    a.clock += 1
    page = Page(
        a.clock,
        "memory",
        r.source,
        spelling(sentence),
        "".join(WORDS[m] for m in r.moves()),
        (),
        r.path,
        lab.owner.current.digest,
        name,
    )
    a.writing = a.writing.add(page)
    save(lab, a)
    return page


def step(lab: Lab) -> tuple[str, Page | None]:
    a = lab.mind
    sentence = course(a.writing, a.writing.taught())
    if not sentence:
        return "complete", None
    goal = tutor.demonstrate(sentence)
    if lab.active != "track" or not a.ready("track") or a.trial_budget < len(goal):
        lab.train("track", adaptive=True)
        return "calibrated", None
    plan = make(lab, "tutor", sentence, goal)
    return "study", confirm(lab, plan)


def exchange(lab: Lab, req: dict[str, Any]) -> dict[str, Any]:
    op = req.get("op")
    fields = {"action", "op"}
    doc: dict[str, Any] = dict(physical_authority=False)
    a = lab.mind
    status = "open"
    page = None
    if op == "open" and set(req) == fields:
        pass
    elif op == "read" and set(req) == fields | {"text"}:
        doc["meaning"] = translated(a.writing.taught(), req["text"])
        status = "read"
    elif op == "minus" and set(req) == fields | {"text", "tick"}:
        smaller = a.writing.forget(req["tick"])
        doc["meaning"] = translated(smaller.taught(), req["text"])
        status = "hypothetical"
    else:
        fields.add("sha256")
        if req.get("sha256") != lab.owner.current.digest:
            raise ValueError("refresh the page")
        pending = lab.utter_plan
        lab.utter_plan = None
        if op == "explore" and set(req) == fields | {"world"} and req["world"] in NAMES:
            lab.train(req["world"], adaptive=True)
            status = "calibrated"
        elif op == "study" and set(req) == fields:
            status, page = step(lab)
        elif (op == "show" and set(req) == fields | {"text", "goals"}) or (
            op == "plan" and set(req) == fields | {"text"}
        ):
            p = make(lab, "personal" if op == "show" else "trial", req["text"], req.get("goals", ""))
            lab.utter_plan = p
            doc["preview"] = dict(
                token=p.token,
                sentence=p.sentence,
                role=p.role,
                world=p.world,
                keys=[k + 1 for k in p.keys],
                moves=p.code,
                path=p.path,
            )
            status = "preview"
        elif (
            op == "accept"
            and set(req) == fields | {"token"}
            and pending
            and pending.token == req["token"]
        ):
            page = confirm(lab, pending)
            status = "confirmed"
        elif op == "reuse" and set(req) == fields | {"text", "label"}:
            page = bind(lab, req["text"], req["label"])
            status = "attached"
        elif op == "remove" and set(req) == fields | {"tick"}:
            later = deepcopy(a)
            later.writing = later.writing.forget(req["tick"])
            later.clock += 1
            save(lab, later)
            status = "removed"
        elif op == "clear" and set(req) == fields | {"confirm"} and req["confirm"] == CONFIRM:
            if a.writing.lessons or a.writing.recent:
                later = deepcopy(a)
                later.writing = Workbook()
                later.clock += 1
                save(lab, later)
            status = "cleared"
        else:
            raise ValueError("invalid language operation")
    if page:
        doc["record"] = summary(page)
        if page.role == "miss":
            status = "miss"
    doc.update(status=status, book=view(lab), sha256=lab.owner.current.digest)
    return doc
