"""Reproduce a teaching event from the memory. Do not derive a command from a guess."""

import json
from collections import Counter

import pytest

from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.motion_book import MotionBook
from tfcd.motion_data import prompt
from tfcd.motion_room import watch


def request(lab, op="look", **kwargs):
    values = dict(action="motion", op=op, person=1, start=768)
    if op != "look":
        values["sha256"] = lab.owner.current.digest
    return lab.apply({**values, **kwargs})


def test_chosen_second_only(tmp_path):
    folder = tmp_path / "demo"
    initialize(folder)
    with journal(folder) as owner:
        lab = Lab(owner, 200)
        record = owner.current
        view = request(lab)
        x = view["query"]["slot"]
        assert x == 2 and view["series"][x]["word"] is None
        assert "reference" not in view and view["latest"] is None
        assert not view["physical_authority"] and not view["products"]
        assert request(lab, "reveal", slot=x)["latest"]["reference"] == "彎腰"
        unlabeled = request(lab, start=0)
        outcome = request(lab, "teach", start=0, slot=unlabeled["query"]["slot"], word=None)
        assert outcome["latest"]["reference"] is None
        assert outcome["count"] == 0 and outcome["latest"]["op"] == "reveal"
        for kw in [
            dict(slot=x - 1, word=None),
            dict(slot=x, word=" "),
            dict(slot=x, word="a" * 25),
            dict(slot=True, word="走"),
            dict(slot=x, word="", physical_authority=True),
        ]:
            with pytest.raises(ValueError):
                request(lab, "teach", **kw)
        assert owner.current == record
        now = request(lab, "teach", slot=x, word=None)
        assert now["latest"]["before"] is None and now["latest"]["after"] == "彎腰"
        assert now["count"] == 1 and now["words"] == [dict(word="彎腰", n=1)]
        with pytest.raises(ValueError):
            request(lab, "teach", slot=x, word="偷換", sha256=record.digest)
        assert not lab.mind.motion.links
        with pytest.raises(ValueError):
            request(lab, "bind", word="彎腰", place="track", goal=3)
        assert lab.mind.pack() == owner.current.data
    with journal(folder) as owner:
        fresh = Lab(owner, 200)
        assert "771" in fresh.reply("動作詞 彎腰？")["text"]
        assert fresh.mind.motion.examples[0].teacher
        assert request(fresh) == {**now, "latest": None}
        assert request(fresh, "forget", word="彎腰")["count"] == 0
        assert Mind.recover(owner).motion is None


def test_empty_unknown_and_malformed_memory():
    book = MotionBook()
    with pytest.raises(ValueError):
        book.taught(1, 1, 0, None)
    for j in range(35):
        book = book.taught(j + 1, 1, j, "伸展")
    assert len(book.examples) == 16 and book.examples[0].second == 19
    book = book.taught(36, 1, 34, "折返")
    assert len(book.examples) == 16 and book.examples[-1].word == "折返"
    raw = json.loads(json.dumps(book.pack()))
    assert MotionBook.read(raw, 36, None) == book
    for bad in (
        dict(bank={}),
        dict(examples=raw["examples"] * 2),
        dict(links=[[37, "折返", "gear", 1]]),
        dict(examples=[[1, 1, 34, "折返", True]]),
        dict(examples=[[1, True, 34, "折返", False]]),
    ):
        with pytest.raises(ValueError):
            MotionBook.read({**raw, **bad}, 37, None)
    for j in range(15):
        book = book.taught(37 + j, 1, 70 + j, "名稱" + str(j))
    with pytest.raises(ValueError):
        book.taught(59, 1, 99, "過量")
    assert prompt(1, 0)[1] is None


def test_actual_decision_paths(tmp_path):
    folder = tmp_path / "events"
    initialize(folder)
    with journal(folder) as owner:
        lab = Lab(owner, 200)
        reader = MotionBook().reader
        for person in (1, 2, 3):
            for start in request(lab, person=person)["practice"]:
                response = request(lab, person=person, start=start)
                why = response["reason"]
                batch, ask = watch(reader, person, start)
                choice = batch[ask.slot]
                assert Counter(p["word"] for p in why["paths"]) == {
                    p["word"]: p["count"] for p in why["votes"]
                }
                assert len(why["paths"]) == 9 and ask._asdict() == response["query"]
                for path, tree in zip(why["paths"], reader.forest.trees, strict=True):
                    index, conditions = tree.walk(choice.code)
                    assert path["word"] == reader.forest.words[index]
                    for step, branch in zip(path["rules"], conditions, strict=True):
                        assert step["value"] == choice.code[branch.feature]
                        assert step["lower"] == (step["value"] <= branch.boundary)
                for omission in why["missing"]:
                    assert omission["word"] in (None, choice.outcome.label)
        assert owner.current.generation == 0


def test_failed_publish_disables_writes(tmp_path, monkeypatch):
    folder = tmp_path / "demo"
    initialize(folder)
    with journal(folder) as owner:
        lab = Lab(owner, 201)
        old = owner.current

        def fail(*args, **kw):
            raise OSError("disk full")

        monkeypatch.setattr(type(owner), "publish", fail)
        with pytest.raises(OSError):
            request(lab, "teach", slot=2, word="折返")
        assert lab.revoked and old == owner.current and lab.mind.motion is None
        with pytest.raises(RuntimeError):
            request(lab)
