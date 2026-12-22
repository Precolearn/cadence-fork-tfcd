"""A notification authorizes a prefix. It never chooses a label or supplies a new sensor clock."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import wake_eval as analysis
    import wake_trials as w
finally:
    sys.path.pop(0)


@pytest.fixture(scope="module")
def short(tmp_path_factory):
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 2 or os.sched_getscheduler(0) != os.SCHED_OTHER:
        pytest.skip("requires two permitted ordinary Linux CPUs")
    dest = tmp_path_factory.mktemp("wake") / "pilot"
    w.collect(dest, "pilot", cpus[:2])
    report = analysis.save(dest)
    analysis.audit(report, "pilot", dest)
    assert cpus == sorted(os.sched_getaffinity(0))
    return dest, report


def test_notification_is_not_learning(short):
    dest, report = short
    scores = report["rows"]
    assert [scores[i]["queue"]["requests"] for i in (0, 1, 4)] == [178, 32, 8]
    for row in scores:
        assert row["queue"]["service_ns"]["n"] == 178
        assert row["count"] == 180
        assert row["local"] == row["local_ok"]
        assert row["late"] <= row["late_including_signal"]
    assert scores[-1]["local"] == 180 and scores[-1]["missing"] >= 2
    assert (dest / "0-lessons.bin").stat().st_size == 178 * 64


@pytest.mark.parametrize(
    ("foreground", "field"),
    [
        (True, k)
        for k in ("reward", "signalled", "target", "reason", "issued", "local", "checksum", "due", "safe")
    ]
    + [(False, k) for k in ("event", "serial", "digest", "updates", "changed", "seen", "began")],
)
def test_archive_corruption(short, foreground, field):
    dest, report = short
    meta = report["trace"]["runs"][1]
    r, u = analysis.read_raw(dest, meta)
    cols = r if foreground else u
    if field == "began":
        cols[field][40] = 1
    elif field == "signalled":
        cols[field][40] = np.iinfo("u8").max
    else:
        cols[field][40] ^= 1
    with pytest.raises(ValueError):
        analysis.score(r, u, meta, w.read_source("pilot"))


def test_refuse_double_ownership():
    with pytest.raises(ValueError, match="need two"):
        w.layout("pilot", (1, 1), w.read_source("pilot"), "none")
