"""A review cannot borrow the old label or outlive its local environment."""

import json

import pytest

from tfcd.door_course import LINKS
from tfcd.door_review import inspect_order
from tfcd.home import Home
from tfcd.journal import initialize, journal
from tfcd.journey import LIMIT, options
from tfcd.scene_book import Notebook
from tfcd.scene_room import classroom, sample, sequence


def query(notes, op="verify_order", link=0):
    return sequence(
        notes, classroom(), "sample", sample(), dict(op=op, example=True, queries=[], link=link)
    )


def test_old_order_is_stale_without_any_direct_warning():
    book = Notebook()
    assert query(book, "pursue")["times"] == (24, 40)
    while book.journey.current.totals.seen < 32:
        book.journey.explore("one")
    assert query(book, "pursue")["times"] == (24, 40)
    before = book.journey.save()
    stale = book.save(classroom())
    refreshed = query(book)
    assert refreshed["times"] == (40, 24)
    assert refreshed["inspection"]["prior"] is False and refreshed["inspection"]["direction"] is True
    assert refreshed["added"] == refreshed["tried"] == 0
    assert refreshed["extra"] == len(refreshed["inspection"]["steps"]) == 8
    assert refreshed["inspection"]["steps"][-1]["remaining"] == 7
    assert book.journey.save() == before and book.save(classroom()) != stale
    reload_saved = book.save(classroom())
    inspect_order.cache_clear()
    book = Notebook.load(classroom(), reload_saved)
    for op in ("verify_order", "journey_sequence", "journey_detail", "pursue"):
        reused = query(book, op)
        assert reused["times"] == (40, 24) and not reused["extra"] and not reused["tried"]
        assert book.save(classroom()) == reload_saved
    assert query(book, link=1)["times"] == (24, 40)
    assert not query(book)["extra"]
    assert len(Notebook.load(classroom(), book.save(classroom())).reviews) == 2
    book.journey.explore("one")
    assert book.review(0) is book.review(1) is None
    assert "reviews" not in json.loads(book.save(classroom()))
    assert query(book)["extra"] > 0


def test_multiple_boundaries_and_wrong_reports():
    total = faults = 0
    for n in [0, 1, 2, 3, 8, 15, 23, 31, 32, 33, 50, 55, 56, 81, 161, 195, 217, 223, 299, 359, LIMIT - 1]:
        for link in (0, 1):
            review = inspect_order(n, link)
            assert 1 <= len(review.steps) <= 24
            assert review.orientation(LINKS[1 - link]) is None
            actual = next(
                (a.mode != b.mode for i in range(24) for a, b in options(n, review=i) if a.mode), None
            )
            assert actual is not None
            if review.direction is not None:
                total += 1
                assert review.direction == (actual ^ bool(link))
            bad = [
                i for i, x in enumerate(review.steps) if x.reported is not None and x.reported != x.actual
            ]
            faults += len(bad)
            assert len(bad) <= 3 and (not bad or bad[-1] - bad[0] < 3)
    assert total >= 30 and faults >= 10


def test_cannot_invent_a_review_or_change_context():
    b = Notebook()
    data = query(b)
    assert data["times"] == (24, 40) and data["added"] == 6
    assert not b.journey.current.totals.seen and not b.points
    doc = json.loads(b.save(classroom()))
    item = doc["reviews"][0]
    for row in (
        [],
        None,
        [item] * 2,
        [[1, item[1]]],
        [[True, item[1]]],
        [[0, "a"]],
        [[0, None]],
        [["0", 0]],
        [[0]],
        [[10, 4]],
    ):
        with pytest.raises(ValueError):
            Notebook.load(
                classroom(),
                json.dumps(dict(doc, reviews=row), separators=(",", ":"), sort_keys=True).encode(),
            )
    for i in (0.0, True, -1, LIMIT):
        with pytest.raises(ValueError):
            inspect_order(i, 0)
    for x in (-1, 24, True):
        with pytest.raises(ValueError):
            options(1, review=x)


def test_review_does_not_learn_personal_names_or_touch_input(tmp_path):
    target = tmp_path / "mem"
    initialize(target)
    with journal(target) as db:
        lab = Home(db, 200, target)
        state = lab.apply(dict(action="scene", op="open"))
        old = db.current

        def act(s, op="verify_order", **kw):
            fields = dict(action="scene", op=op, index=0, source="sample", version=s["version"])
            if op == "verify_order":
                fields.update(example=True, queries=[], link=0)
            return lab.apply({**fields, **kw})

        with pytest.raises(ValueError, match="unknown description"):
            act(state, example=False, queries=[dict(names=[x], big=True) for x in ("忘", "記")])
        assert not (target / "classroom").exists()
        fresh = act(state)
        assert fresh["journey"]["links"][0]["checked"] is False
        assert "checked" not in fresh["journey"]["links"][1]
        assert fresh["series"]["extra"] and fresh["memory"]["names"] == []
        assert not fresh["physical_authority"] and db.current == old
        with pytest.raises(ValueError, match="stale"):
            act(state)
        again = act(fresh)
        assert again["version"] == fresh["version"] and again["series"]["extra"] == 0
        new = act(fresh, op="journey", goal="one")
        assert "checked" not in new["journey"]["links"][0]
        assert db.current == old
        for word, cell in (("忘", 1), ("記", 4)):
            new = act(new, op="point", word=word, cell=cell)
        bad = act(new, example=False, queries=[dict(names=[x], big=True) for x in ("忘", "記")])
        assert bad["version"] == new["version"] and not bad["series"]["extra"]
