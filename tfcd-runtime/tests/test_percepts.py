import json

import numpy as np
import pytest

from tfcd.activity import LABELS, PROFILES, Activity, WindowReader, demo, read_weights
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.percepts import Percepts


def record(i, k, stream=0, age=0):
    return dict(
        profile="waist",
        stream=stream,
        activity=LABELS[k],
        physical_authority=False,
        reused_windows=age,
        stamp_ns=1_280_000_000 * i,
    )


def test_replay_is_live_inference_and_separate_from_the_planner(tmp_path):
    root = tmp_path / "lab"
    initialize(root)
    with journal(root) as owner:
        lab = Lab(owner, 200)
        assert lab.reply("感測最近看到什麼")["sha256"] is None
        lab.train("track", steps=100)
        first = owner.current
        result = lab.apply({"action": "replay"})["replay"]
        assert result["correct"] == 20 and len(result["rows"]) == 24
        assert np.array(result["series"]).shape == (6, 320, 3)
        assert not result["physical_authority"]
        assert result["sha256"] == lab.reply("感測活動統計")["sha256"]
        assert "24 個窗" in lab.reply("感測活動統計")["text"]
        assert "有 0 個重用" in lab.reply("感測活動統計")["text"]
        assert "共 6 個窗" in lab.reply("感測活動統計")["text"]
        assert first == owner.current and not any(map(sum, lab.observations.predictions))


def test_small_sensor_book_records_changes_without_crossing_a_restart(tmp_path):
    root = tmp_path / "book"
    initialize(root)
    with journal(root) as owner:
        book = Percepts("waist", LABELS)
        t = 0
        for i in range(110):
            for _ in range(2):
                book.feed(record(t, i % 2))
                t += 1
        assert "步行" in book.answer("接著可能是什麼")
        assert len(book.history) == 48 and len(book.pack()) < 2048
        assert book.predictions[0][1] == 55 and book.predictions[1][0] == 54
        book.save(owner)
    with journal(root) as owner:
        book = Percepts.recover(owner, "waist", LABELS)
        for i in range(2):
            book.feed(record(i, 0))
        for i in range(2, 4):
            book.feed(record(i, 1, stream=1))
        assert book.predictions[0][1] == 55 and book.predictions[1][0] == 54
        book.save(owner)
        with pytest.raises(ValueError):
            Percepts.recover(owner, "pocket", PROFILES["pocket"])
        with pytest.raises(ValueError):
            list(demo(Activity(), book))
        data = json.loads(book.pack())
        data["count"][3] += 1
        data["predictions"][1][1] = 1
        owner.publish(book.windows + 1, json.dumps(data).encode())
        with pytest.raises(ValueError):
            Percepts.recover(owner, "waist", LABELS)


def test_cached_predictions_do_not_create_new_confirmations():
    book = Percepts("waist", LABELS)
    book.feed(record(1, 4))
    book.feed(record(2, 4, age=1))
    assert not book.history and book.reused == 1
    with pytest.raises(ValueError):
        book.feed(record(2, 4, age=2))
    book.feed(record(3, 4))
    assert book.history == [[3, 4]]
    assert "證據不足" in book.answer("下一種")
    assert "電表" in book.answer("能耗")


def test_bounded_cache_freshness_and_gap():
    w = np.zeros((80, 6))
    w[0, 3] = 1.0
    data = np.ones((128, 3))
    reader = WindowReader(w, True)
    for age in (0, 1, 2, 3, 0, 1):
        assert reader.classify(data) == 3 and reader.age == age
    reader.classify(data + 0.051)
    assert reader.age == 0
    reader.reset()
    assert reader.anchor is None
    assert read_weights("pocket").shape == read_weights("waist").shape
    with pytest.raises(ValueError):
        Activity("other")
    with pytest.raises(ValueError):
        list(demo(Activity("pocket"), Percepts("pocket", PROFILES["pocket"])))
    stream = Activity(adaptive=True)
    stream._reader = WindowReader(w, True)
    for i in range(192):
        a = stream.observe(data[0], i * 20_000_000)
    assert a["reused_windows"] == 1
    for i in range(193, 321):
        b = stream.observe(data[0], i * 20_000_000)
    assert b["stream"] == 1 and b["reused_windows"] == 0
