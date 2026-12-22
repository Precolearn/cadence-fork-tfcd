"""Producer timing includes intentional holding and never releases before a durable reply."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture()
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import edge_clock_audit

    return edge_clock_audit


def test_release_clock_edges(audit):
    d = audit.distribution
    assert d([]) == {"n": 0}
    assert d([0, 40_000_000])["late"] == 0
    assert d([40_000_001])["late"] == 1
    assert d([52_000_000, 54_000_000, 1, 48_000_000])["longest"] == 2
    assert d(range(1, 1001))["p"] == [500, 950, 990, 999, 1000]
    with pytest.raises(ValueError):
        d([-1])
    v = np.array([1, 3])
    spans = np.zeros(51, dtype=audit.job.SPAN)
    t = np.r_[(v[:, None] * 10**9 + np.arange(25) * 40_000_000).ravel(), 5 * 10**9]
    for tag in ("due", "begin", "local", "written"):
        spans[tag] = t
    arrivals = np.array([5 * 10**9, 5 * 10**9 + 8])

    def check(s, arr=arrivals):
        return audit.timeline(s, arr, int(arrivals[-1]), v, 5, False)

    assert list(check(spans)["completion"]) == [0] * 50
    for col, place, delta in (("due", 1, 1), ("begin", 0, -1), ("local", 5, 1), ("written", 6, 1)):
        copy = spans.copy()
        copy[col][place] += delta
        with pytest.raises(ValueError):
            check(copy)
    with pytest.raises(ValueError):
        check(spans, arrivals[::-1])


def test_receipt_mapping_and_cross_segment_time(audit):
    # First two complete seconds in a segment, the third is only sent at EOF.
    # The fourth second is missing. An EOF carries no original sample.
    n = 3
    s = np.zeros(n * 25 + 1, dtype=audit.job.SPAN)
    s["due"][:-1] = np.arange(n * 25) * 40_000_000
    s["due"][-1] = 4_000_000_000
    s["local"] = s["due"] + 5
    order = [24, 49, 75]

    def row(n):
        return dict(
            kind="durable" if n != 3 else "seen",
            confirmed={} if n == 2 else None,
            segment=n == 1,
            saved=min(n, 2),
            second=n,
            frame=n * 25,
            at_ns=n * 10**9 - 40_000_000,
            mask=4,
            physical_authority=False,
        )

    log = [
        {},
        row(1),
        row(2),
        row(3),
        dict(kind="durable", physical_authority=False, saved=3, reason="eof"),
        dict(kind="end", saved=3, commits=3, steps=0, physical_authority=False),
    ]
    times = [960000010, 1960000010, 4000000010, 4000000011, 4000000012]

    def get(r=log, t=times, when=order):
        return audit.replies(r, t, s, when, 0, 0, [4, 4, 4], False)

    results = get()
    assert results["change"] == [10]
    assert results["held"] == [1040000010]
    assert results["durable"] == [10, 10, 1040000011]
    assert results["planned"] == [0, 0, 1040000000]
    with pytest.raises(ValueError):
        get(t=[0, *times[1:]])
    with pytest.raises(ValueError):
        get(when=[24, 75, 75])
    with pytest.raises(ValueError):
        get(r=log[:4] + log[5:], t=times[:4])
    with pytest.raises(ValueError):
        get(r=[*log[:4], dict(log[4], saved=2), log[-1]])


def test_raw_sensor_and_length_check(audit):
    from tfcd.imu import HEADER
    from tfcd.inlet import demo_data

    raw = demo_data()[:2800]
    seed = (-1, 0, 255, 255)
    dev = audit.job.Device(seed)
    packet = bytearray(b"TFCDE001")
    spans = np.zeros(101, dtype=audit.job.SPAN)
    for n in range(101):
        encoded = dev.next(raw[n * 28 : n * 28 + 28] if n < 100 else None)
        packet.extend(encoded)
        spans["size"][n] = len(encoded)
    assert audit.job.trial.call([audit.job.edge.executable()], HEADER + raw) == packet
    assert len(audit.groups(packet, spans)) == 4
    spans["size"][3] += 1
    with pytest.raises(ValueError):
        audit.groups(packet, spans)
