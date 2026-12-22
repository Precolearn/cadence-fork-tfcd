import io
import json

import numpy as np
import pytest

from tfcd.dormant import Circuit
from tfcd.evolve import NAMES, parse
from tfcd.time_grid import BIN_NS, GAP_NS, ClockGrid


@pytest.mark.parametrize("stride", [20_112_000, 49_992_000, 50_000_000, GAP_NS])
def test_integrates_a_ramp_at_irregular_endpoints_without_lookahead(stride):
    clock = ClockGrid()
    start = 2**57
    for i in range(800):
        t = i * stride
        event = clock.push(np.array([1.0, t / 1e9, -t / 1e9]), start + t)
        if t < 128 * BIN_NS:
            assert event is None
        else:
            assert event is not None and event.stop_ns == start + 128 * BIN_NS
            assert event.available_ns == start + t < event.stop_ns + stride
            centers = (np.arange(128) + 0.5) * BIN_NS / 1e9
            assert np.allclose(event.frame[:, 0], 1.0, atol=1e-12, rtol=0.0)
            assert np.allclose(event.frame[:, 1], centers, atol=1e-12, rtol=0.0)
            assert np.allclose(event.frame[:, 2], -centers, atol=1e-12, rtol=0.0)
            break
    else:
        pytest.fail("no complete frame")


def test_discards_partial_bin_and_window_on_gap():
    q = ClockGrid()
    x = np.array([1.0, 2.0, 3.0])
    for i in range(128):
        assert q.push(x, i * BIN_NS) is None
    start = 127 * BIN_NS + GAP_NS + 1
    for i in range(129):
        ev = q.push(-x, start + i * BIN_NS)
        if i < 128:
            assert ev is None
    assert ev is not None and np.array_equal(ev.frame, np.tile(-x, (128, 1)))
    assert ev.stream == 1 and q.discarded == 127
    with pytest.raises(ValueError):
        q.push(x, start + 128 * BIN_NS)


def test_timed_teaching_resets_on_labels_and_has_unique_storage_identity():
    records = []
    for i, role in enumerate(("fit", "review")):
        for w in NAMES["watch-time"]:
            records.extend(
                json.dumps(dict(use=role, group=i, label=w, g=[0, 0, 1], stamp_ns=t * BIN_NS))
                for t in range(129)
            )
    a, b = parse(io.StringIO("\n".join(records)), "watch-time")
    assert a.x.shape == b.x.shape == (18, 80)
    m = Circuit(
        "watch-time",
        np.zeros(80),
        np.ones(80),
        np.zeros((80, 18)),
        0,
        np.zeros((64, 80)),
        np.zeros((18, 64)),
    )
    with pytest.raises(ValueError):
        Circuit.restore(m.pack(), "watch")
