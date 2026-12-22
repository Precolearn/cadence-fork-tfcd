"""One local classroom can refer to the lab's observed events, never to its future."""

from __future__ import annotations

import hashlib
from collections import deque
from contextlib import ExitStack
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import door_course
from .chronicle import event
from .detail import decide
from .door_words import Lexicon
from .experience import tape
from .intervals import changes
from .journal import initialize, journal
from .journey import LIMIT as JOURNEY_LIMIT
from .lesson_store import pack
from .living import HOUSE, LIVE, SOURCE
from .memory_scene import LAYOUT, ORIENTATION, START, Transition, board, extend, transitions
from .order_recall import Direction, recall
from .scene_book import MAX_POINTS, MAX_TAGS, Notebook
from .scene_cards import Course, classroom
from .scene_report import ACTIONS, EXPLANATIONS, dictionary, forecast, prompt, replay
from .scene_rules import LARGER, SMALLER

if TYPE_CHECKING:
    from .lab import Lab


SOURCES = {
    SOURCE: "已學習的穿戴紀錄",
    HOUSE: "已學習的分電表",
    LIVE: "這個接收器的記憶",
    "sample": "內建穿戴範例",
}
FIELDS = {
    "select": set(),
    "check": set(),
    "study": {"count"},
    "point": {"cell", "word"},
    "undo": {"word"},
    "find": {"names", "big"},
    "refine": {"names", "big"},
    "explore": {"count"},
    "inspect": {"exercise"},
    "sequence": {"example", "link", "queries"},
    "refine_sequence": {"example", "link", "queries"},
    "journey": {"goal"},
    "journey_sequence": {"example", "link", "queries"},
    "journey_detail": {"example", "link", "queries"},
    "pursue": {"example", "link", "queries"},
    "verify_order": {"example", "link", "queries"},
    "reassess": {"example", "link", "queries"},
}


@lru_cache(maxsize=1)
def sample() -> tuple[Transition, ...]:
    return tuple(islice(transitions(changes(tape(SOURCE))), 8))


def recent(lab: Lab) -> dict[str, tuple[Transition, ...]]:
    result = {}
    living = lab.mind.living
    if living:
        for key, stream in reversed(list(living.streams.items())):
            log = lab.mind.chronicle
            history = log.events() if key == LIVE and log else map(event, stream.history)
            items = tuple(deque(transitions(history), maxlen=8))
            if items:
                result[key] = items
    result["sample"] = sample()
    return result


def version(lab: Lab, other: str) -> str:
    return hashlib.sha256((lab.owner.current.digest + "/" + other).encode("ascii")).hexdigest()


def describe_notes(notes: Notebook, domain: str, items: tuple[Transition, ...]) -> dict[str, Any]:
    tiles = board(items)
    result = []
    for word, definition in notes.names(domain).items():
        cue = definition.clues
        # A second positive example is informative if it preserves exactly one
        # candidate meaning. The learner cannot decide which is a true positive.
        options = [t.cell for t in tiles if cue.status == "ambiguous" and cue.show(t).status == "known"]
        result.append(
            dict(
                word=word, count=cue.count, form=cue.form, hue=cue.hue, status=cue.status, choices=options
            )
        )
    history = [
        dict(
            before=t.before.at,
            after=t.after.at,
            previous=t.before.state,
            current=t.after.state,
            changed=t.axes[0] + 1,
            band=t.rank,
            duration=t.distance,
        )
        for t in items
    ]
    return dict(
        source=domain,
        unit="分鐘" if domain == HOUSE else "秒",
        events=history,
        names=result,
        remaining=MAX_POINTS - len(notes.points),
        available=MAX_TAGS
        - len({(p.source, p.word) for i, p in enumerate(notes.points) if i not in notes.void}),
        limit=MAX_TAGS,
        origin=START,
        facing=ORIENTATION,
        side=6,
        tiles=[list(t) for t in tiles],
    )


def snapshot(c: Course, notes: Notebook, index: int, graded: bool) -> dict[str, Any]:
    request = notes.ask(c)
    next_card = None
    if request:
        next_card = prompt(c, c.lessons[request.index])
        next_card["gain"] = round(request.points / request.outcomes, 2)
    last = None
    if notes.questions:
        taught = c.lessons[notes.questions[-1]]
        last = dict(**prompt(c, taught), demonstration=[ACTIONS[x] for x in taught.demonstration])
    guide = notes.book.compile()
    practice = c.exercises[index]
    predicted = forecast(practice.view, guide, practice.demonstration if graded else None)
    return dict(
        learned=notes.book.lessons,
        maximum=len(c.pool),
        saved=len(pack(notes.book)),
        words=dictionary(c, notes.book, guide),
        ready=len(guide.lexicon),
        proposed=next_card,
        last=last,
        action_names=ACTIONS,
        practice=dict(index=index, count=len(c.exercises), **prompt(c, practice), **predicted),
    )


def lookup(
    notes: Notebook,
    c: Course,
    domain: str,
    items: tuple[Transition, ...],
    req: dict[str, Any],
    *,
    exact: bool = False,
) -> dict[str, Any]:
    table = notes.names(domain)
    words = req["names"]
    big = req["big"]
    if (
        type(big) is not bool
        or type(words) is not list
        or len(words) not in (1, 2)
        or any(type(k) is not str or k not in table for k in words)
        or len(set(words)) != len(words)
    ):
        raise ValueError("unknown description")
    terms = tuple(table[k] for k in words)
    chosen = tuple(t.code for t in terms)
    guide = extend(notes.book.compile(), {t.code: t.clues for t in terms})
    view = c.words.query(board(items), chosen, big)
    relation = c.words.long if big else c.words.short
    learned = guide.lexicon.get(relation)
    meaning = learned.relative if learned else 0
    unresolved = [word for word in words if table[word].clues.status != "known"]
    matches = [
        t.cell
        for t in view.tiles
        if not unresolved
        and all(
            (term.clues.form is None or t.form == term.clues.form)
            and (term.clues.hue is None or t.hue == term.clues.hue)
            for term in terms
        )
    ]
    response = forecast(view, guide)
    # A unique item alone cannot prove that the comparison was learned.
    if not unresolved and meaning != (LARGER if big else SMALLER) and response["status"] != "unknown":
        response = dict(
            status="relation",
            reason="這個大小詞還沒有學會對應的比較方式。",
            focus=None,
            steps=[],
            choices=[],
            check=None,
        )
    detail = None
    if exact and not unresolved and response["status"] == "ambiguous":
        query = decide(guide, view, lambda cell: items[LAYOUT.index(cell)].distance)
        r = query.answer
        detail = dict(reason=query.reason, reads=list(query.evidence), coarse=response["choices"])
        response.update(
            status=r.status,
            reason=EXPLANATIONS[r.status],
            focus=r.cell,
            steps=replay(view, r, guide),
            choices=[r.cell] if r.cell is not None else response["choices"],
        )
    return dict(
        detail=detail,
        big=big,
        names=words,
        term=c.tokens[relation],
        relative=meaning,
        unresolved=unresolved,
        matches=matches,
        **response,
    )


def sequence(
    notes: Notebook, c: Course, name: str, items: tuple[Transition, ...], req: dict[str, Any]
) -> dict[str, Any]:
    """The illustrated names live only for this request. Never alter a user's vocabulary."""
    owner = notes
    example = req["example"]
    link = req["link"]
    if type(example) is not bool or type(link) is not int or not 0 <= link < len(door_course.LINKS):
        raise ValueError("invalid order query")
    query = req["queries"]
    if example:
        if (
            name != "sample"
            or type(query) is not list
            or len(query) not in (0, 2)
            or any(type(v) is not bool for v in query)
        ):
            raise ValueError("illustration is limited to the included example")
        notes = Notebook(book=notes.book, rooms=notes.rooms)
        tiles = board(items)
        large = query or [True, False]
        query = []
        for word, a, b, big in (("晨星", 0, 4, large[0]), ("晚風", 1, 5, large[1])):
            notes.name(name, word, tiles[a])
            notes.name(name, word, tiles[b])
            query.append(dict(names=[word], big=big))
    if (
        type(query) is not list
        or len(query) != 2
        or any(type(q) is not dict or set(q) != {"names", "big"} for q in query)
    ):
        raise ValueError("need exactly two queries")
    advanced = req["op"] == "reassess"
    checking = advanced or req["op"] == "verify_order"
    changing = checking or req["op"] in ("journey_sequence", "journey_detail", "pursue")
    pursue = req["op"] == "pursue"
    added = tried = extra = 0
    fresh = owner.review(link, advanced=advanced) if changing else None
    parts = [lookup(notes, c, name, items, q) for q in query]
    if (pursue or checking) and not any(p["unresolved"] for p in parts):
        targets = frozenset(c.words.long if q["big"] else c.words.short for q in query)
        added = owner.seek(c, targets)
        if added:
            parts = [lookup(notes, c, name, items, q) for q in query]
        if (
            all(p["status"] in ("plan", "ambiguous") and not p["unresolved"] for p in parts)
            and not (parts[0]["focus"] is not None and parts[0]["focus"] == parts[1]["focus"])
            and parts[0]["matches"]
            and parts[1]["matches"]
            and query[0] != query[1]
            and fresh is None
        ):
            if checking and owner.journey.current.totals.seen < JOURNEY_LIMIT:
                fresh = owner.check_order(link, advanced=advanced)
                extra = len(fresh.steps)
            elif pursue:
                tried = owner.journey.explore("learn", link=link, limit=24)
    model: Direction = owner.journey.current.model if changing else door_course.course(owner.rooms).model
    inspection = None
    if fresh is not None:
        inspection = fresh.describe(model.orientation(door_course.LINKS[link]))
        model = fresh
    elif checking:
        model = Lexicon()
    if (
        (checking or req["op"] in ("refine_sequence", "journey_detail", "pursue"))
        and model.orientation(door_course.LINKS[link]) is not None
        and all(p["status"] in ("plan", "ambiguous") and not p["unresolved"] for p in parts)
    ):
        parts = [
            lookup(notes, c, name, items, q, exact=True) if p["status"] == "ambiguous" else p
            for p, q in zip(parts, query, strict=True)
        ]
    ids = [x["focus"] if x["status"] == "plan" else None for x in parts]
    result = recall(model, door_course.LINKS[link], items, ids[0], ids[1])
    return dict(
        example=example,
        link=link,
        parts=parts,
        changing=changing,
        added=added,
        tried=tried,
        pursued=pursue,
        checking=checking,
        extra=extra,
        inspection=inspection,
        **result._asdict(),
    )


def exchange(lab: Lab, folder: Path, req: dict[str, Any]) -> dict[str, Any]:
    c = classroom()
    op = req.get("op")
    only = {"action", "op"}
    if type(op) is not str or not (
        (op == "open" and set(req) == only)
        or (op in FIELDS and set(req) == only | {"version", "index", "source"} | FIELDS[op])
    ):
        raise ValueError("unknown classroom request")
    index = req.get("index", 0)
    if type(index) is not int or not 0 <= index < len(c.exercises):
        raise ValueError("unknown exercise")
    with ExitStack() as guard:
        store = guard.enter_context(journal(folder)) if folder.exists() or folder.is_symlink() else None
        current = store.current.digest if store else "new"
        if op != "open" and req["version"] != version(lab, current):
            raise ValueError("stale observation")
        notes = Notebook.load(c, store.current.data) if store else Notebook()
        sources = recent(lab)
        name = req.get("source", next(iter(sources)))
        if type(name) is not str or name not in sources:
            raise ValueError("absent observations")
        items = sources[name]
        changed = False
        result = None
        series = None
        exercise = None
        if op == "study":
            n = req["count"]
            if type(n) is not int or n not in (1, 8, 32):
                raise ValueError("invalid request budget")
            changed = bool(notes.practice(c, n))
        elif op == "point":
            cell = req["cell"]
            t = next((v for v in board(items) if v.cell == cell), None)
            if type(cell) is not int or t is None:
                raise ValueError("unseen event")
            notes.name(name, req["word"], t)
            changed = True
        elif op == "undo":
            notes.retract(name, req["word"])
            changed = True
        elif op in ("find", "refine"):
            result = lookup(notes, c, name, items, req, exact=op == "refine")
        elif op == "explore":
            count = req["count"]
            if type(count) is not int or count not in (1, 8, 32):
                raise ValueError("invalid exploration budget")
            n = min(door_course.LESSONS, notes.rooms + count)
            changed = n != notes.rooms
            notes.rooms = n
        elif op == "inspect":
            exercise = req["exercise"]
            if type(exercise) is not int or not 0 <= exercise < door_course.PRACTICE:
                raise ValueError("invalid frozen exercise")
        elif op == "journey":
            changed = bool(notes.journey.explore(req["goal"]))
        elif op in (
            "sequence",
            "refine_sequence",
            "journey_sequence",
            "journey_detail",
            "pursue",
            "verify_order",
            "reassess",
        ):
            series = sequence(notes, c, name, items, req)
            changed = bool(series["added"] or series["tried"] or series["extra"])
        rooms = door_course.describe(notes.rooms, exercise)
        journey = notes.journey.describe()
        for k, field in enumerate(journey["links"]):
            if check := notes.review(k):
                field["checked"] = check.direction
                if check.changed_at is not None:
                    field["extended"] = True
        reply = snapshot(c, notes, index, op == "check")
        memory = describe_notes(notes, name, items)
        payload = notes.save(c)
        if changed:
            if store is None:
                initialize(folder)
                store = guard.enter_context(journal(folder))
            current = store.publish(store.current.tick + 1, payload).digest
        return dict(
            scene=reply,
            memory=memory,
            answer=result,
            rooms=rooms,
            journey=journey,
            series=series,
            stored_bytes=len(payload) if store else 0,
            sources={k: SOURCES[k] for k in sources},
            version=version(lab, current),
            sha256=lab.owner.current.digest,
            physical_authority=False,
        )
