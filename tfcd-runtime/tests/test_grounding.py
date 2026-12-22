import hashlib

import numpy as np
import pytest

from tfcd.activity import WIDTH
from tfcd.grounding import (
    ANCHORS,
    LIMIT,
    NAMES,
    SENSORS,
    Grounded,
    Reference,
    Witness,
    clips,
    demonstrate,
    describe,
    packaged,
    teach,
    transfer,
)
from tfcd.journal import initialize, journal
from tfcd.lab import Lab


def test_named_concepts_have_no_fixed_column_semantics():
    rng = np.random.default_rng(304)
    z = rng.standard_normal((NAMES, WIDTH))
    z[:, 0] = 1
    labels = np.tile(np.arange(NAMES), 14)
    x = z[labels]
    tags = [f"動作{18 - j}" for j in labels]
    names, teacher = teach(x, tags)
    assert names[0] == "動作18"
    order = rng.permutation(len(x))
    y = x[:, [0, *rng.permutation(np.arange(1, WIDTH))]]
    learner = transfer(teacher, x[order], y[order])
    assert np.array_equal(learner.scores(y).argmax(1), labels)
    assert learner.basis.landmarks.shape == (ANCHORS, WIDTH)
    with pytest.raises(ValueError, match="pair"):
        transfer(teacher, x, y[:-1])
    with pytest.raises(ValueError):
        teach(x, tags[:-1])
    with pytest.raises(ValueError):
        Witness(Reference.capture(x)).consolidate()


def test_reject_missing_observations_and_bad_inputs():
    for bad in [np.ones((124, 3)), np.full((125, 3), np.inf), np.full((125, 3), 157)]:
        with pytest.raises(ValueError):
            describe(bad)
    for k in (-1, 0, 20, True, "1"):
        with pytest.raises(ValueError):
            demonstrate(k)
    with pytest.raises(ValueError):
        packaged().name("bad", np.ones((125, 3)))


def test_restore_all_sensors_and_threshold():
    a = packaged()
    raw = a.pack()
    with pytest.raises(ValueError):
        Grounded.restore(raw[1:])
    tampered = raw[:9] + b"\xff" + raw[10:-32]
    with pytest.raises(ValueError):
        Grounded.restore(tampered + hashlib.sha256(tampered).digest())
    reader = Grounded.restore(raw)
    x, y = clips()
    assert x.shape == (19, 3, 125, 3) and len(set(y)) == 19
    for j, label in enumerate(y):
        sample = demonstrate(j + 1)
        assert sample["reference"] == label
        assert sample["adaptive"] == reader.consult(x[j])
        assert sample["full"] == reader.consult(x[j], full=True)
        assert sample["full"]["used"] == list(SENSORS)
        if len(sample["adaptive"]["used"]) == 3:
            assert sample["adaptive"]["gap"] == sample["full"]["gap"]
        first = sample["rows"][0]
        if first["word"] is not None:
            assert sample["adaptive"]["used"] == ["torso"] and sample["adaptive"]["word"] == first["word"]
        else:
            assert len(sample["adaptive"]["used"]) >= 2
        for i, r in enumerate(sample["rows"]):
            assert r == reader.name(list(SENSORS)[i], x[j, i])
            assert r["word"] == (r["first"] if r["gap"] >= LIMIT else None)
            assert not r["physical_authority"]


def test_no_answer_without_receipt_or_sensor(tmp_path):
    root = tmp_path / "lab"
    initialize(root)
    with journal(root) as store:
        a = Lab(store, 200)
        a.train("track", steps=5)
        prior = a.mind.pack()
        assert "還沒有" in a.reply("三個感測器同意嗎")["text"]
        with pytest.raises(ValueError):
            a.apply(dict(action="ground", segment=1, file="file"))
        sample = a.apply(dict(action="ground", segment=7))["ground"]
        speech = a.reply("右臂看到了什麼？")
        assert speech["kind"] == "ground" and "右臂" in speech["text"]
        assert sample["reference"] in speech["text"] and "trial" not in speech
        assert sample["model"] == speech["sha256"]
        assert a.mind.pack() == prior == store.current.data
