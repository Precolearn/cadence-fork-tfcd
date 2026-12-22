import copy
import itertools
from dataclasses import replace

import pytest

from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.measurement import Sample, lesson, vocabulary
from tfcd.physics import TESTS, Notebook, next_lesson
from tfcd.probes import (
    CHALLENGE,
    CHECK,
    MENU,
    NOISE,
    PASSIVE,
    STEPS,
    Band,
    Reading,
    choose,
    identify,
    interpret,
    transfer,
)
from tfcd.rig import WORDS, Pair, Rig


def test_scaled_mechanisms_indistinguishable_until_independent_reference():
    for seed in (0, 17, 19, 703):
        x = Pair(seed).cart
        other = Rig(x.storage * 2, x.drive * 2, x.leak * 2, x.delay, False)
        a = x.observe(PASSIVE, seed, 1)
        assert a == other.observe(PASSIVE, seed, 1)
        passive = identify(a, x.observe(MENU[0], seed, 2))
        assert passive.status == "no_scale" and passive.estimate is None
        pos = choose(a)
        assert pos is not None and any(MENU[pos].known)
        primary = identify(a, x.observe(MENU[pos], seed, 2)).estimate
        doubled = identify(a, other.observe(MENU[pos], seed, 2)).estimate
        assert not primary.storage.overlaps(doubled.storage)
        assert primary.storage.covers(x.storage) and doubled.storage.covers(other.storage)
        assert interpret(primary, doubled) is None


def test_zero_missing_corrupt_and_rank_deficient_readings_not_concepts():
    silent = Reading(PASSIVE, (0.0,) * (STEPS + 1))
    assert identify(silent).estimate is None and choose(silent) is None
    with pytest.raises(ValueError):
        Reading(PASSIVE, (1.0,) * (STEPS + 1))
    with pytest.raises(ValueError):
        Reading(PASSIVE, (0.0,) * (STEPS - 1))
    with pytest.raises(ValueError):
        Sample.read([[0.0] * 41, 0, None])
    with pytest.raises(ValueError):
        Band(0.0, 1.0).ratio(Band(-1.0, 2.0))
    good = Pair(46).cart.observe(PASSIVE, 46, 0)
    bad = Reading(PASSIVE, (*good.x[:-1], 50.0))
    assert identify(bad).estimate is None
    with pytest.raises(ValueError):
        Sample(good, -1, good)


@pytest.mark.parametrize("seed", [97, 320, 512])
def test_learning_does_not_assume_permutation_or_fit_target_words(seed):
    device = Pair(seed)
    data = lesson(device, "active")
    learnt = vocabulary(data)
    assert learnt.predict(("陌",)) is None
    assert learnt.predict(("岫", "岫")) is None
    assert learnt.predict(()) is None
    assert transfer(None, (learnt.meaning("岫"),)) is None
    order = (0, 4, 3, 2, 1, 5)
    moved = vocabulary(tuple(data[i] for i in order))
    for w, q in zip(WORDS, reversed(WORDS), strict=True):
        assert learnt.meaning(w) == moved.meaning(q)
    for names in itertools.combinations(WORDS, 2):
        prediction = learnt.predict(names)
        trace = device.target(names, False).observe(CHALLENGE, seed, 0)
        assert prediction.first_dispute(trace.x) is None
        assert all(v.covers(p, NOISE) for p, v in zip(trace.x, prediction.bounds, strict=True))
        delayed = device.target(names, False).observe(CHALLENGE, seed, 0, disturb_after=CHECK)
        assert delayed.x[: CHECK + 1] == trace.x[: CHECK + 1]
        assert prediction.first_dispute(delayed.x[: CHECK + 1]) is None
        issue = prediction.first_dispute(delayed.x)
        assert issue is not None and issue > CHECK


def test_book_budget_and_reconstruction():
    n = None
    for j in range(3):
        n, k = next_lesson(n, 200)
        assert n.stage == j + 1 and k in (40, 400)
        assert Notebook.read(n.pack(), n.steps) == n
    with pytest.raises(ValueError):
        next_lesson(n, 200)
    answer = n.preview("霖 鈴")
    with pytest.raises(ValueError):
        n.test("岫汐", answer["ticket"], "same")
    for i in range(18):
        n = n.test("霖鈴", answer["ticket"], TESTS[i % 3])
    assert len(n.trials) == 12
    assert n.steps == 960 and n.details()["last"]["first_dispute"] == 13
    assert "第 13 步" in n.explain("物理 上次")
    malformed = copy.deepcopy(n.pack())
    malformed["samples"][0][0][3] = float("inf")
    with pytest.raises(ValueError):
        Notebook.read(malformed, 9000)
    with pytest.raises(ValueError):
        Notebook.read(n.pack(), n.steps - 1)
    with pytest.raises(ValueError):
        replace(n, seed=True)


def test_real_session_resume_stale_previews_and_persisted_evidence(tmp_path):
    root = tmp_path / "tfcd"
    initialize(root)
    with journal(root) as disk:
        app = Lab(disk, 200)
        app.train("track")
        digest = disk.current.digest
        fresh = app.apply(dict(action="physics", op="view"))
        assert fresh["physics"]["stage"] == 0 and not fresh["physical_authority"]
        assert "觀察" in app.reply("物理 岫")["text"]
        for _ in range(3):
            reply = app.apply(dict(action="physics", op="next", sha256=disk.current.digest))
        with pytest.raises(ValueError):
            app.apply(dict(action="physics", op="next", sha256=digest))
        assert reply["physics"]["stage"] == 3 and not app.revoked
        request = dict(action="physics", op="predict", words="霖 鈴", sha256=disk.current.digest)
        preview = app.apply(request)["preview"]
        assert not ({"observed", "setting"} & preview.keys())
        assert "電壓" in app.reply("物理 霖 鈴")["text"]
    with journal(root) as disk:
        app = Lab(disk, 200)
        assert app.apply(request)["preview"] == preview
        assert "質量" in app.reply("物理 霖")["text"]
        request.update(op="check", ticket=preview["ticket"], setting="late")
        with pytest.raises(ValueError):
            app.apply({**request, "ticket": ""})
        assert app.apply(request)["physics"]["last"]["first_dispute"] == 13
        with pytest.raises(ValueError):
            app.apply(request)
        assert not app.revoked and not app.mind.ready("track")
        app.train("gear")
    with journal(root) as disk:
        app = Lab(disk, 200)
        assert "撤回" in app.reply("物理 上次")["text"]
        assert app.mind.physics.stage == 3 and not app.mind.ready("gear")
