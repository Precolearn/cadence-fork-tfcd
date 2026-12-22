"""A failed action must not feed the same decision, and expiration must not be reversible."""

import sys
from pathlib import Path

import numpy as np
import pytest

from tfcd.artifacts import fixture
from tfcd.session import native

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import age_eval
    import age_trials as trial
finally:
    sys.path.pop(0)


@pytest.fixture(scope="module")
def episode(tmp_path_factory):
    lib = native(trial.build(tmp_path_factory.mktemp("age")))
    arrays = tuple(a[:1].copy() for a in fixture())
    return lib, arrays


def verify(rows, data, key):
    return age_eval.inspect(rows, data, key, False, 0, 60_000_000_000)


@pytest.mark.parametrize("key", tuple(trial.ALL))
def test_replay(episode, key):
    lib, data = episode
    rows = trial.trial(lib, data, key, False)
    report = verify(rows, data, key)
    assert report["base_fallback"] == report["base_verified"]
    assert report["shadow_fallback"] == report["shadow_verified"]
    if key.startswith("sensor"):
        assert report["live"] == 0 and report["used_ns"]["peak"] is None
    if key == "alert":
        assert report["live"] == 678
        assert report["teacher"]["commits"] >= 114
    if key == "edge":
        assert report["lost_at_seal"] == report["lost_at_check"] == 226
        assert report["used_ns"]["peak"] == 8_000_000


def test_no_label_leak(episode):
    lib, arrays = episode
    models, x, y = arrays
    left = trial.trial(lib, arrays, "alert", False)
    changed = y.copy()
    changed[:, 153:] = 1 - changed[:, 153:]
    right = trial.trial(lib, (models, x, changed), "alert", False)
    fields = trial.COLUMNS[:-4]
    for name in fields:
        assert np.array_equal(left[name][:154], right[name][:154])
    assert left["reward"][154] != right["reward"][154]
    assert left["issued"][153] == right["issued"][153]


@pytest.mark.parametrize(
    "column",
    [
        "stamp",
        "checked",
        "live",
        "margin",
        "reward",
        "depth",
        "changed",
        "fixed",
        "corrected",
        "checksum",
        "reason",
    ],
)
def test_corrupt(episode, column):
    lib, data = episode
    r = trial.trial(lib, data, "alert", False)
    r[column][150] += 1
    with pytest.raises(ValueError):
        verify(r, data, "alert")


def test_independent_repeats():
    a = [0] * 10 + [1] * 10
    assert age_eval.sign(a, [1] * 20) == dict(better=10, worse=0, tied=10, p=2 / 1024)
    assert age_eval.sign(a, a)["p"] == 1.0
    q = age_eval.quantiles(np.arange(1000))
    assert (q["p999"], q["tail_count"], q["tail_sum"]) == (998, 10, 9945)
