"""A stronger review preserves the old record and never silently uses it as a fallback."""

import json

import pytest

from tfcd.door_course import LINKS
from tfcd.door_review import inspect_order
from tfcd.home import Home
from tfcd.journal import initialize, journal
from tfcd.journey import LIMIT, options
from tfcd.scene_book import Notebook
from tfcd.scene_room import classroom, sample, sequence


def ask(book, op="reassess", link=0):
    return sequence(
        book, classroom(), "sample", sample(), dict(op=op, example=True, queries=[], link=link)
    )


def test_original_record_loads_before_and_after_both_types():
    course = classroom()
    book = Notebook()
    assert ask(book, "verify_order")["times"] == (24, 40)
    old = book.save(course)
    pinned = "4f1ab154435327c5df6473123b37d93c518ebabe9bc5b924cf74722c9149853d"
    assert json.loads(old)["reviews"] == [[0, pinned]]
    book = Notebook.load(course, old)
    assert book.review(0, advanced=True) is None
    check = ask(book)
    assert check["times"] == (24, 40) and check["extra"] == 12 and check["added"] == 0
    item = check["inspection"]
    assert item["changed_at"] == 4 and item["dwell"] == 0
    assert item["history"][-1] == dict(forward=2, backward=0, fixed=0, guess=None)
    packed = book.save(course)
    assert json.loads(packed)["reviews"] == json.loads(old)["reviews"]
    inspect_order.cache_clear()
    book = Notebook.load(course, packed)
    assert book.save(course) == packed
    for method in ("reassess", "verify_order", "pursue", "journey_sequence", "journey_detail"):
        same = ask(book, method)
        assert same["inspection"] == item and same["extra"] == same["tried"] == same["added"] == 0
    assert ask(book, link=1)["times"] == (40, 24)
    assert book.review(0, advanced=True) == book.review(0)
    book.journey.explore("one")
    assert book.review(0) is book.review(1) is None
    assert {"reviews", "extended"}.isdisjoint(json.loads(book.save(course)))


def test_balances_are_current_possibilities_and_deadlines_are_conditional():
    for index in [
        0,
        1,
        5,
        8,
        16,
        24,
        31,
        32,
        33,
        50,
        56,
        80,
        91,
        191,
        196,
        217,
        261,
        300,
        360,
        LIMIT - 1,
    ]:
        for link in (0, 1):
            item = inspect_order(index, link, advanced=True)
            assert item.orientation(LINKS[1 - link]) is None and 9 <= len(item.steps) <= 24
            assert item.changed_at in (0, 1, 4, 8)
            wrong = []
            for i, (row, level) in enumerate(zip(item.steps, item.history, strict=True)):
                assert 0 <= level.fixed <= row.remaining == level.forward + level.backward
                if row.reported is not None and row.actual != row.reported:
                    wrong.append(i)
                if i < len(item.steps) - 1 and i >= 8:
                    assert level.forward and level.backward
            start = (7 * index + 3 * link) % 8
            assert set(wrong) <= {start + d for d in (0, 1, 2, 5, 6, 7)}
            truth = next(
                a.mode != b.mode for i in range(24) for a, b in options(index, review=i) if a.mode
            )
            if item.direction is not None:
                assert item.direction == bool(link) ^ truth
                assert (level.forward == 0) == item.direction
                assert 0 <= item.dwell <= len(item.steps) - 8
            else:
                assert item.dwell is None and len(item.steps) == 24


def test_advanced_record_cannot_be_forged_from_a_weak_one():
    book = Notebook()
    ask(book, "verify_order")
    ask(book)
    doc = json.loads(book.save(classroom()))
    for rows in (
        doc["reviews"],
        doc["extended"] * 2,
        [],
        None,
        [[0, "invented"]],
        [[True, ""]],
        [[2, ""]],
    ):
        raw = json.dumps(dict(doc, extended=rows), sort_keys=True, separators=(",", ":")).encode()
        with pytest.raises(ValueError):
            Notebook.load(classroom(), raw)
    with pytest.raises(ValueError):
        inspect_order(1, 0, advanced=1)


def test_api_must_obtain_evidence_before_responding(tmp_path):
    root = tmp_path / "q"
    initialize(root)
    with journal(root) as db:
        app = Home(db, 200, root)
        before = db.current
        state = app.apply(dict(action="scene", op="open"))
        spec = dict(
            action="scene",
            op="reassess",
            source="sample",
            index=0,
            version=state["version"],
            example=True,
            link=0,
            queries=[],
        )
        for extra in [dict(truth=True), dict(changed_at=4), dict(example=1), dict(link=False)]:
            with pytest.raises(ValueError):
                app.apply({**spec, **extra})
        assert not (root / "classroom").exists()
        first = app.apply(spec)
        assert first["journey"]["links"][0]["extended"] and not first["physical_authority"]
        with pytest.raises(ValueError, match="stale"):
            app.apply(spec)
        second = app.apply(dict(spec, version=first["version"]))
        assert first["version"] == second["version"] and second["series"]["extra"] == 0
        assert db.current == before
