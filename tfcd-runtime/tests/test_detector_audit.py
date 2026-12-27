"""Falsify signal equality, input exogeneity, independent computation and attribution."""

import hashlib
import io
import json
import sys
from copy import deepcopy
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import local_selection_eval as lab
from detector_audit import oracle, read_trace, same_event
from local_allocation import fields, own_detector
from local_selection import ADAPT, Memory, Proposal, Ticket

X = (1.0, 0.0, 0.0, 0.0)


def synthetic(n=40):
    return SimpleNamespace(
        name="fixed/4/00",
        track="fixed",
        i=0,
        x=np.tile(X, (n + 48, 1)),
        requested=np.arange(n) < n - 4,
        y=np.zeros(n + 48, dtype=np.uint8),
    )


def bit_stream(answers, misreport=False, correctness_as_target=False):
    model = Memory("Short")
    records = []
    for j, a in enumerate(answers):
        # True bit stays zero. A faulty channel calls the first answer a success even if wrong.
        failure = 0 if misreport and j == 0 else a
        proposed = 0 if correctness_as_target else a
        old = Ticket(j, X, Proposal(proposed, proposed, 0, proposed, 0))
        records.append(model.learn(j + 4, old, failure)[1])
    return records


def test_all_1024_issued_paths_have_same_signal_under_honest_feedback():
    ref = bit_stream([0] * 10)
    for act in product((0, 1), repeat=10):
        assert bit_stream(act) == ref


@pytest.mark.parametrize("change", ["misreport", "correctness_as_target"])
def test_detectable_divergence_when_reconstruction_is_invalid(change):
    left = bit_stream([0] * 10, **{change: True})
    right = bit_stream([1] + [0] * 9, **{change: True})
    assert left[0].label == 0 and right[0].label == 1
    assert not any(s.triggered for s in left)
    assert [(s.due, s.scores, s.keep) for s in right if s.triggered] == [(13, ((10, 2), (5, 0)), 5)]


def test_independent_production_loop_forbids_common_source_and_open():
    c = synthetic(680)
    c.requested[248:] = False
    old = {"cells": {"fixed/4": {"arms": {"H24": {"rows": [620], "hold": [48]}}}}}
    buf = io.BytesIO()
    timing = []
    service = []
    with own_detector() as counts:
        with pytest.raises(AssertionError, match="external input"):
            lab.fixed_service([], [], [])
        with pytest.raises(AssertionError, match="external input"):
            Path(__file__).read_text()
        lab.emit(buf, c, "independent", timing, service, old, hashlib.sha256())
        assert sorted(counts.values()) == [248, 248, 248]
    records = list(map(json.loads, buf.getvalue().splitlines()))
    assert not service and len(timing) == 2 * 680 * 6
    assert len(records) == 6 and "service" not in records[0][4]
    assert [r[4]["replay"] > 0 for r in records] == [False] * 3 + [True] * 3


def test_fixed_loop_fails_if_service_disabled():
    c = synthetic(680)
    c.requested[248:] = False
    old = {"cells": {"fixed/4": {"arms": {"H24": {"rows": [620], "hold": [48]}}}}}
    with own_detector(), pytest.raises(AssertionError, match="external input"):
        lab.emit(io.BytesIO(), c, "fixed_signal", [], [], old, hashlib.sha256())


@pytest.mark.parametrize("arm", ADAPT)
def test_future_truth_mutations_including_on_receipt_tick(arm):
    c = synthetic(35)
    c.y[:35] = np.arange(35) % 2
    xs = list(map(tuple, c.x.tolist()))

    def replay(y):
        return lab.run(arm, xs, y, c.requested, [])[0]

    old = replay(c.y.tolist())
    effective = 0
    for j in range(len(c.y)):
        other = c.y.copy()
        other[j] ^= 1
        now = replay(other.tolist())
        stop = j + 5 if j < 35 and c.requested[j] else len(old)
        assert [row[:8] for row in now[:stop]] == [row[:8] for row in old[:stop]]
        effective += any(a[0] != b[0] for a, b in zip(old, now, strict=True))
    assert effective > 0


@pytest.mark.parametrize("arm", ADAPT)
def test_mutating_only_a_shared_error_is_detected_by_sealed_inputs(arm):
    c = synthetic(680)
    c.requested[248:] = False
    xs = list(map(tuple, c.x.tolist()))
    sent, events, _, visits = lab.run(arm, xs, c.y.tolist(), c.requested, [])
    trace = np.array(sent, dtype="u1")
    signals = json.loads(json.dumps(events))
    independent = oracle(c)
    assert read_trace(c, arm, trace, signals, visits, independent) > 0
    # One higher loss in a losing suffix, same window, same trigger and same final totals.
    bad = deepcopy(signals)
    bad[9][4][-1][1] += 1
    with pytest.raises(ValueError, match="due 13"):
        read_trace(c, arm, trace, bad, visits, independent)
    shifted = deepcopy(signals)
    shifted[9][0] += 1
    with pytest.raises(ValueError, match="due 13"):
        same_event(shifted, independent[0], "shifted")
    trace[13, 10] ^= 1
    with pytest.raises(ValueError, match=r"trigger.*tick 13"):
        read_trace(c, arm, trace, signals, visits, independent)


def test_reset_storage_is_never_free():
    m = Memory("Reset")
    for j in range(10):
        m.learn(j + 4, Ticket(j, X, Proposal(0, 0, 0, 0, 0)), int(j == 0))
    assert (m.visible, len(m.short)) == (1, 5)
    parts = fields(m, [])
    assert parts["detector_only"] == 4 * parts["short"] > 0
    assert parts["bank_lists"] > 0 and parts["selector"] > 0


@pytest.mark.parametrize("arm", ADAPT)
def test_poisoned_future_tape_not_visible_until_after_answer(arm, monkeypatch):
    # The tape is physically buffered. Instrument the consumer to detect read-ahead.
    c = synthetic(30)
    xs = list(map(tuple, c.x.tolist()))
    truth = c.y.tolist()
    h = lab.run("H24", xs, truth, c.requested, [])[0]
    common = lab.fixed_service(h, xs, [])[0]
    original = Memory.answer
    observed = []

    def record(model, x):
        z = original(model, x)
        observed.append(z)
        return z

    monkeypatch.setattr(Memory, "answer", record)

    def gated():
        for s in common:
            assert len(observed) == s.due + 1
            yield s._replace(label=1) if s.due == 13 else s

    with pytest.raises(ValueError, match="first invalid receipt at t=13"):
        lab.run(arm, xs, truth, c.requested, [], gated())
    assert len(observed) == 14 and all(o.issued == 0 for o in observed)


def test_stationary_cold_start_alone_can_change_a_shrink():
    # The same ten points and same partition, with class IDs exchanged.
    from local_selection import Geometry, Point, detect

    points = [Point(j, X if j < 5 else (0.0, 1.0, 0.0, 0.0), int(j >= 5)) for j in range(10)]
    other = [p._replace(label=1 - p.label) for p in points]
    one = detect(Geometry(), points, 13)
    two = detect(Geometry(), other, 13)
    assert {one.keep, two.keep} == {5, 10}


def test_first_paid_split_not_first_pair_or_unqueried_disagreement():
    from check_detector_channel import first_split

    a = np.zeros((10, 11), dtype=np.uint8)
    b = a.copy()
    c = a.copy()
    b[[0, 6], 0] = 1
    c[3, 0] = 1
    assert first_split([a, b, c], [1, 2, 3, 6]) == 3
    assert first_split([a, b, c], [1, 2]) is None


def test_single_false_success_changes_detection_without_requesting_answers(monkeypatch):
    from check_detector_channel import corrupt

    case = synthetic(14)
    honest = oracle(case)[0]
    logs = np.zeros((3, 14, 11), dtype=np.uint8)
    logs[:, 4:, 8] = 1
    assert corrupt(case, logs, honest) is None
    logs[2, 0, 0] = 1
    logs[2, 4, 8] = 2
    snapshot = logs.copy()

    def reject(*args):
        raise AssertionError("new policy action")

    monkeypatch.setattr(Memory, "answer", reject)
    report = corrupt(case, logs, honest)
    assert report["source"] == 0 and report["loss"] == 4 and report["keep"] == 13
    assert report["triggers"] == [13] and report["witness"]["clean"] == [[[10, 0], [5, 0]], 10]
    assert np.array_equal(logs, snapshot)
    logs[2, 4, 8] = 1
    with pytest.raises(ValueError, match="fault origin"):
        corrupt(case, logs, honest)


def test_common_report_flip_changes_all_labels_equally():
    def report(first):
        m = Memory("Short")
        records = []
        for j, a in enumerate([first] + [0] * 9):
            wrong = a ^ int(j == 0)
            receipt = Ticket(j, X, Proposal(a, a, 0, a, 0))
            records.append(m.learn(j + 4, receipt, wrong)[1])
        return records

    common = report(0)
    assert common == report(1)
    assert common[0].label == 1 and common[-1].triggered
    assert not bit_stream([0] * 10)[-1].triggered


def test_channel_receipts_match_independent_fault_oracle():
    from check_detector_channel import compare
    from check_local_selection import load
    from local_selection_eval import BOOK

    original = load("local-selection")["events"]
    probes = json.loads((BOOK / "evidence/detector-channel.json").read_bytes())["rows"]
    changes, fingerprint = compare(original, probes)
    assert fingerprint == "b497bdd2c3c5ef42c380f0207ada85e0c8d4d14305cdb07258284a891647a379"
    assert all(r["source"] + 4 == r["loss"] for r in probes)
    assert len(changes) == 76 and sum(c[1] for c in changes) == 236
    assert sum(c[2] == 0 for c in changes) == 10 and max(c[2] for c in changes) == 52
    assert [sum(r["witness"] is not None for r in probes[k : k + 20]) for k in range(0, 100, 20)] == [
        16,
        16,
        16,
        13,
        15,
    ]
    probes[0]["witness"]["t"] += 1
    with pytest.raises(ValueError, match="time order"):
        compare(original, probes)


def test_swapping_names_on_the_same_bank_only():
    from check_detector_names import swapped

    c = synthetic(14)
    c.x[5:10] = (0, 1, 0, 0)
    c.y[5:10] = 1
    original = oracle(c)[0][-1]
    before = deepcopy(original)
    alt = swapped(c.x.tolist(), original)
    assert original == before and original[5:] == [10, False]
    assert alt.scores == ((10, 2), (5, 0)) and alt.keep == 5


def test_a_real_nonempty_tie_can_break_the_one_error_formula():
    from check_detector_names import swapped

    c = synthetic(7)
    c.y[1] = 1
    original = oracle(c)[0][-1]
    # Third label is 0; the tied 0 and 1 votes make its prediction 0 too.
    # Both the empty first vote and the tied third vote change correctness.
    with pytest.raises(ValueError, match="cold start alone"):
        swapped(c.x.tolist(), original)


def test_isolated_input_has_no_trace_fields_and_cannot_hide_one_different_receipt():
    from check_detector_isolation import independent, packets
    from detector_audit import canonical

    c = synthetic(14)
    rows = np.zeros((62, lab.WIDTH), dtype="u1")
    rows[4:14, 8] = 1
    allowed = packets(c, rows.tobytes(), lab.WIDTH)
    assert allowed == [[j, list(X), [0] * 5, 0] for j in range(10)]
    # Poison the entire state, decoded label and trigger fields. The payload cannot change.
    rows[:, 5:8] = 255
    rows[:, 9:] = 255
    c.y[:] = 1
    assert packets(c, rows.tobytes(), lab.WIDTH) == allowed
    c.y[:] = 0
    clean = oracle(c)[0]
    rows[4, 8] = 2
    different = packets(c, rows.tobytes(), lab.WIDTH)
    c.y[0] = 1
    changed = oracle(c)[0]
    assert not clean[-1][-1] and changed[-1][-1]
    for arm in ADAPT:
        reply = independent(arm, [allowed, different])
        assert reply == [[canonical(z), 10, 60] for z in [clean, changed]]
    rows[4, 8] = 0
    with pytest.raises(ValueError, match="missing feedback"):
        packets(c, rows.tobytes(), lab.WIDTH)
