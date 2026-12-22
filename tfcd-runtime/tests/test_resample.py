import copy

import numpy as np
import pytest

from tfcd.field import CHANNELS
from tfcd.journal import initialize, journal
from tfcd.live import HundredHz, Live
from tfcd.resample import SKEW, TICK, Resample


def sample(j, xyz=None, offset=0):
    if xyz is None:
        xyz = np.full((3, 3), 0.001 * j)
    return {"at_ns": 12345 + j * TICK + offset, **dict(zip(CHANNELS, xyz.tolist(), strict=True))}


def test_correct_time_slots_across_omissions_reordering_and_missing_axes():
    rng = np.random.default_rng(515089)
    x = rng.normal(size=(20000, 3, 3))
    s = Resample()
    observed = []
    for j, row in enumerate(x):
        if j in (8, 9, 10, 11, 12, 25, 45, 154, 399, 998, 1047, 1820) or 15801 <= j < 18500:
            x[j] = np.nan
            continue
        item = sample(j, row, 0 if not j else int(rng.integers(-SKEW, SKEW + 1)))
        if j % 23 == 5:
            item["torso"][2] = None
            x[j, 0, 2] = np.nan
        if j % 29 == 23:
            item["arm"] = None
            x[j, 1] = np.nan
        step = s.push(item)
        assert not (step.gap and step.frame)
        if step.frame:
            assert j % 4 == 3 and step.frame["at_ns"] == item["at_ns"]
            observed.append((j, np.array([step.frame[k] for k in CHANNELS])))
    means = x.reshape(-1, 4, 3, 3).mean(axis=1)
    included = np.isfinite(means).all(axis=(1, 2))
    assert np.array_equal(np.flatnonzero(included) * 4 + 3, [j for j, v in observed])
    assert np.array_equal(means[included], [v for j, v in observed])


def test_reject_bad_clock_and_acceleration_without_advancing():
    s = Resample()
    s.push(sample(0))
    for bad in (
        sample(0),
        sample(1, offset=SKEW + 1),
        {"at_ns": 0},
        {"at_ns": 0, **{k: None for k in CHANNELS}},
        None,
    ):
        with pytest.raises(ValueError):
            s.push(bad)
    for field in (False, 157, 1e300, np.nan, np.inf, "None", {}, []):
        bad = copy.deepcopy(sample(1))
        bad["leg"][0] = field
        with pytest.raises(ValueError):
            s.push(bad)
    assert s.previous == 0
    s.push(sample(1))
    s.push(sample(2))
    assert s.push(sample(3)).frame["torso"][0] == pytest.approx(0.0015)


def test_immediate_gap_revokes_answer_and_clears_evidence_even_at_end_of_stream(tmp_path):
    path = tmp_path / "raw"
    initialize(path)
    with journal(path) as tape:
        r = Live(tape, learn=True)
        raw = HundredHz(r)
        for j in range(5000):
            msg = raw.accept(sample(j))
        token = msg["question"]["token"]
        assert r.clock == 50
        assert raw.accept({**sample(5000), "torso": None})["event"] == "gap"
        with pytest.raises(ValueError):
            raw.accept({"answer": token, "word": "錯"})
        events = [out for j in range(5001, 10004) if (out := raw.accept(sample(j)))]
        assert len(events) == 50 and all(v["event"] == "observation" for v in events)
        token = events[-1]["question"]["token"]
        assert raw.accept({"answer": token, "word": "走路"})["lessons"] == 1
        assert raw.accept({"ask": "記得什麼"})["source"] == tape.current.digest
        assert raw.accept(sample(10008))["event"] == "gap"
        assert not r.history
        assert len([v for j in range(10009, 10108) if (v := raw.accept(sample(j)))]) == 1
        assert r.clock == 101
