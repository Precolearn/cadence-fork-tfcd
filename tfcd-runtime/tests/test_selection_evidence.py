"""Try to make a bad comparison look aligned or a failed admission look successful."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_local_selection import account, alignment, load, summarize
from detector_audit import detector_cost
from local_selection_scores import head_to_head, quantiles


@pytest.mark.parametrize("k", ["triggers", "pairs", "example", "leak"])
def test_mutated_detection_evidence(k):
    data = load("local-selection")
    row = data["events"][0]
    if k == "triggers":
        row["triggers"][0] = 4
    elif k == "pairs":
        row["pairs"]["Reset-Short"] += 1
    elif k == "example":
        row["example"]["success"].reverse()
    else:
        data["totals"]["leak_sensitive"] = 0
    with pytest.raises(ValueError):
        alignment(data)


@pytest.mark.parametrize("k", ["mode", "held", "deploy"])
def test_same_scores_do_not_authorize_promotion(k):
    data = load("local-selection")
    if k == "mode":
        data["modes"]["independent"]["pulse"] = "0" * 64
    elif k == "held":
        data["cells"]["fixed"]["arms"]["Short"]["prefix"][0] = 0
    else:
        data["verdict"]["release"] = True
    with pytest.raises(ValueError):
        summarize(data)


@pytest.mark.parametrize("k", ["shared", "calls", "ceiling", "queue", "peak", "zero"])
def test_reject_unfair_work_accounts(k):
    d = load("local-selection")
    c = load("local-clock")
    a = load("local-allocation")
    if k == "shared":
        c["independent"]["clock"]["service"] = c["fixed_signal"]["clock"]["service"]
    elif k == "calls":
        a["calls"]["Short"] = 0
    elif k == "ceiling":
        d["slots"]["Reset"]["detector_only"]["sum"] = 0
    elif k == "queue":
        d["work"]["Dual"]["peak"] = 500
    elif k == "peak":
        a["joint"]["Short"] += 100
    else:
        c["independent"]["clock"]["Dual"]["step"]["above8ms"] = 0
    with pytest.raises(ValueError):
        account(d, c, a)


def test_detector_cost_cannot_move_between_modes():
    events = dict(replay=100, distance=367)
    row = dict(queries=248, peak=5, replay=0, learn_dist=0, compressed=0, cleaned=0)
    fixed = detector_cost(row, "Reset", False, events)
    with pytest.raises(ValueError, match="replay cost"):
        detector_cost(row, "Reset", True, events)
    actual = dict(row, replay=100, learn_dist=367)
    assert detector_cost(actual, "Reset", True, events) == fixed
    with pytest.raises(ValueError, match="replay cost"):
        detector_cost(actual, "Reset", False, events)
    with pytest.raises(ValueError, match="service charge"):
        detector_cost(dict(row, service=events), "H24", True, events)


def test_percentile_ceil_and_strict_expiry():
    values = np.array([8_000_000] * 3 + [8_000_001])
    d = quantiles(values)
    assert d == dict(n=4, p50=8_000_000, p99=8_000_001, peak=8_000_001, above8ms=1)
    with pytest.raises(ValueError):
        quantiles(np.array([0]))
    assert quantiles(np.arange(1, 101))["p99"] == 99


def test_minor_gains_do_not_qualify_even_when_clear():
    baseline = np.zeros((20, 728), dtype=bool)
    better = baseline.copy()
    better[:, 60:63] = True
    q = head_to_head(better, baseline)
    assert q["clear"] and q["discordant"] == 60 and not q["material"]
    better[:2, 63] = True
    assert head_to_head(better, baseline)["material"]


def test_reconstructed_slot_and_charge_partition():
    # Invariants within the archived authoring interpreter. Do not impose its
    # object sizes as a performance target for a different machine.
    data = load("local-selection")
    charges = load("local-allocation")
    slots = data["slots"]
    assert slots["Short"]["total"] == slots["Reset"]["total"]
    assert slots["Short"]["read_short"] == slots["Dual"]["read_short"]
    assert slots["Reset"]["detector_only"]["nonzero"] == data["totals"]["reset_hidden"]
    assert (slots["Reset"]["detector_only"]["peak"], slots["Dual"]["long"]["peak"]) == (11, 19)
    assert charges["fixed_service"]["prebuilt_events"] == 248
    assert charges["fixed_service"]["tape"] > max(charges["joint"].values())
    # An empty selector still has a deque. Dual keeps at most 24 three-way credits.
    unit = charges["footprint"]["Short"]["short"] // 24
    assert unit == 72 + (72 + 4 * 24) + 3 * 28  # Point, vector with floats, three integer fields.
    ticket = 64 + 28 + (72 + 4 * 24) + (80 + 5 * 28)
    # A full queue can straddle a block boundary even at the same length.
    empty = charges["footprint"]["Short"]["selector"]
    stride = charges["footprint"]["Short"]["queue"] - empty
    assert (empty, stride) == (760, 528)
    for arm, values in slots.items():
        fields = charges["footprint"][arm]
        peak = charges["at_peak"][arm]["parts"]
        assert fields["in_flight"] == 5 * ticket
        assert fields["selector"] == empty + (stride + 24 * (64 + 3 * 28) if arm == "Dual" else 0)
        for key, entry in [("short", "read_short"), ("detector_only", "detector_only"), ("long", "long")]:
            assert fields[key] == values[entry]["peak"] * unit
        assert all(peak[key] > 0 for key in ("shell", "scalars", "queue", "selector", "bank_lists"))
        assert peak["short"] + peak["detector_only"] + peak["long"] <= 24 * unit
        assert sum(peak.values()) == charges["joint"][arm] <= sum(fields.values())
