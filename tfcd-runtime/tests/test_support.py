"""When should the system withhold a name even if its votes look strong?"""

from dataclasses import replace

import pytest

from tfcd.grove import Ballot
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.motion_book import MotionBook
from tfcd.motion_data import foundation, prompt
from tfcd.motion_room import check_support
from tfcd.scout import Choice, Reader, Teacher
from tfcd.support import Repetition, Witnesses, verdict


def signal(magnitude):
    return (magnitude,) * 30


def test_tie_cold_start_and_one_word_vigilance():
    x = signal(0)
    empty = Witnesses(Reader.build(Teacher()))
    assert empty.observe(x, 1)[1].reason == "no_vote"
    single = Witnesses(Reader.build(Teacher(), (("起身", x),)))
    proposal, proof = single.observe(x, 2)
    assert proposal.outcome.certain == 9
    assert proof.reason == "alone" and not proof.accepts
    # Even an exact prior-device example needs local support.
    cold = Reader.build(foundation())
    index = Witnesses(cold)
    for _, code in cold.teacher.donors:
        row = Choice(code, cold.forest.vote(code), 0)
        assert not index.inspect(row).accepts


def test_ties_in_attribution_and_contradictory_examples():
    x = signal(0)
    y = signal(2048)
    look = Witnesses(Reader.build(Teacher(), (("東", x), ("南", y), ("東", x))))
    c, s = look.observe(x, 0)
    assert c.outcome.label == "東" and s.accepts and s.nearest == s.lesson == 0
    assert s.rival > 100
    assert look.observe(signal(120), 1)[1].reason == "remote"
    with pytest.raises(ValueError, match="unmatched"):
        look.inspect(replace(c, outcome=Ballot(None, (), 0, 0)))
    conflict = Witnesses(Reader.build(Teacher(), (("東", x), ("東", x), ("南", x))))
    c, s = conflict.observe(x, 0)
    assert not s.accepts and s.nearest == s.rival == 0 and s.reason == "close"


@pytest.mark.parametrize(
    "n,d,r,expected",
    [
        (5, 1, 90, "split"),
        (6, 99, 124, "supported"),
        (9, 100, 400, "remote"),
        (9, 80, 100, "close"),
        (6, 79, 100, "supported"),
        (9, 0, 0, "close"),
        (9, None, 90, "unseen"),
        (9, 0, None, "alone"),
    ],
)
def test_strict_boundaries(n, d, r, expected):
    item = Choice(signal(0), Ballot("東", (n, 9 - n), n, 9 - n), 0)
    assert verdict(item, d, r) == expected


def test_repetition_breaks_after_veto_or_revision():
    stream = Repetition()
    assert [stream.next(w) for w in ("x", "y", "y", "y", None, "y", "y")] == [
        None,
        None,
        "y",
        "y",
        None,
        None,
        "y",
    ]
    stream.clear()
    assert stream.next("y") is None


def test_attribution_respects_renaming_and_forgetting():
    bank = MotionBook().taught(1, 1, 770, "探身")
    x, _ = prompt(1, 770)
    one = bank.reader.observe(x, 0)
    (evidence,) = check_support(bank, (one,))
    assert evidence["lesson"] == dict(person=1, second=770, tick=1)
    assert evidence["nearest"] == 0 and evidence["answer"] == "探身"
    corrected = bank.taught(2, 1, 770, "曲身")
    (newer,) = check_support(corrected, (corrected.reader.observe(x, 0),))
    assert newer["lesson"]["tick"] == 2 and newer["answer"] == "曲身"
    clean = corrected.forget("曲身")
    (final,) = check_support(clean, (clean.reader.observe(x, 0),))
    assert final["answer"] is None and final["lesson"] is None


def test_dictionary_discloses_guesses_and_support_without_peeking(tmp_path):
    path = tmp_path / "dictionary"
    initialize(path)
    with journal(path) as owner:
        lab = Lab(owner, 200)
        prev = owner.current.digest
        view = lab.apply(dict(action="motion", op="look", person=1, start=768))
        assert len(view["support"]) == len(view["series"]) == 20
        assert any(x["word"] for x in view["series"])
        assert all(not r["lesson"] and not r["answer"] for r in view["support"])
        assert "reference" not in str(view["support"])
        assert owner.current.digest == prev and not view["physical_authority"]
