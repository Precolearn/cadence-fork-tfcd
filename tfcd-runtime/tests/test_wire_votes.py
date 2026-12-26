"""Binary votes must not depend on the wire integer type of a fixture."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_context_lock import votes
from check_live_proposal import comparators

from tfcd.artifacts import fixture


@pytest.mark.parametrize("dtype", [np.uint8, np.uint32, np.uint64, bool])
def test_negative_vote_survives_wire_format(dtype):
    _, x, y = fixture()
    for i in (0, 3, 15):
        ref = y[i].astype(np.int64)
        wire = ref.astype(dtype)
        a, b = [list(votes(x[i], labels, x[(i + 10) % 20, :2], lengths=(48,))) for labels in (wire, ref)]
        assert a == b
        local, score = comparators(x[i], wire)
        actual, expected = comparators(x[i], ref)
        assert score == expected
        assert np.array_equal(local, actual)
        assert np.array_equal(local, np.array(list(b[1][0]), int))
        assert score == int((np.array(list(b[0][0]), int)[60:] == ref[60:]).sum())


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_first_zero_label_is_a_negative_vote(dtype):
    x = np.repeat([[1.0, 0.0, 0.0, 0.0]], 680, axis=0)
    y = np.zeros(len(x), dtype=dtype)
    (knn, _), (fallback, _) = votes(x, y, x[:0], lengths=(48,))
    assert knn == fallback == "0" * 680
    local, score = comparators(x, y)
    assert not local.any() and score == 620
