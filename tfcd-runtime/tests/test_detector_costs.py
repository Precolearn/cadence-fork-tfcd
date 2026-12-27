"""Separate a sufficient input history from the provenance of a particular run."""

import json
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import local_selection_eval as lab
from check_detector_costs import charges, compare, partition, validate
from detector_audit import oracle, read_trace
from local_allocation import fields
from local_selection import ADAPT, Memory, Proposal, Ticket


def schedule():
    c = SimpleNamespace(
        name="fixed/4/00",
        x=np.tile((1.0, 0.0, 0.0, 0.0), (728, 1)),
        y=np.zeros(728, dtype="u1"),
        requested=np.arange(680) < 248,
    )
    xs = list(map(tuple, c.x.tolist()))
    rows = lab.run("H24", xs, c.y.tolist(), c.requested, [])[0]
    return c, xs, rows


def test_service_prefix_cannot_change_when_late_receipts_are_replaced():
    _, xs, rows = schedule()
    original, _ = lab.fixed_service(rows, xs, [])
    for due in (4, 13, 127, 251):
        changed = list(rows)
        a = rows[due]
        changed[due] = (*a[:8], 3 - a[8], 3 - a[9], a[10])
        new, _ = lab.fixed_service(changed, xs, [])
        assert new[: due - 4] == original[: due - 4]
        assert new[due - 4].label != original[due - 4].label


@pytest.mark.parametrize("arm", ADAPT)
def test_well_formed_scores_need_offline_recomputation(arm):
    c, xs, rows = schedule()
    tape, _ = lab.fixed_service(rows, xs, [])
    assert tape[9].scores == ((10, 0), (5, 0))
    # Keep the correct selection, labels and trigger while spoiling the scores.
    bad = (*tape[:9], tape[9]._replace(scores=((10, 1), (5, 1))), *tape[10:])
    sent, signals, _, visits = lab.run(arm, xs, c.y.tolist(), c.requested, [], bad)
    assert signals[9] == bad[9] and not signals[9].triggered
    with pytest.raises(ValueError, match="due 13"):
        read_trace(c, arm, np.array(sent, dtype="u1"), json.loads(json.dumps(signals)), visits, oracle(c))


@pytest.mark.parametrize("arm", ADAPT)
def test_consumption_counters_matter_but_are_not_independent_witnesses(arm):
    c, xs, rows = schedule()
    tape, producer = lab.fixed_service(rows, xs, [])
    private = lab.run(arm, xs, c.y.tolist(), c.requested, [])
    playback = lab.run(arm, xs, c.y.tolist(), c.requested, [], tape)
    assert playback[2]["replay"] == 0 < private[2]["replay"]
    assert private != playback
    # Synthetic negative control. Outputs cannot attest which path was executed.
    combined = dict(playback[2])
    combined["learn_dist"] += producer["distance"]
    combined["replay"] += producer["replay"]
    assert (playback[0], playback[1], combined, playback[3]) == private


def test_unneeded_fields_are_charged_to_actual_model_and_removed_only_in_projection():
    q = deque(Ticket(i, (0.0,) * 4, Proposal(0, 0, 0, 0, 0)) for i in range(5))
    for kind in ("Short", "Reset", "Dual"):
        model = Memory(kind)
        actual = fields(model, q)
        cost = charges(model, q)
        assert cost["no_shell"] == sum(actual.values()) - actual["shell"]
        extra = sum(sys.getsizeof(t.answer) - sys.getsizeof((0,)) + 4 * sys.getsizeof(0) for t in q)
        removed = 0 if kind == "Dual" else extra + actual["selector"] + sys.getsizeof(model.long)
        assert cost["no_shell"] - cost["projected"] == removed


def test_step_clock_is_split_by_receipt_not_the_request_or_shrink():
    steps = np.array([11, 3, 8_000_000, 8_000_001, 100])
    due = np.array([False, False, True, True, False])
    parts = partition(steps, due)
    assert parts["settled"] == dict(n=2, p50=8000000, p99=8000001, peak=8000001, above8ms=1)
    assert parts["other"] == dict(n=3, p50=11, p99=100, peak=100, above8ms=0)
    with pytest.raises(ValueError, match="receipt mask"):
        partition(steps, due.astype("u1"))


def evidence():
    archive = Path(__file__).resolve().parents[1] / "research/evidence/detector-costs.json"
    return json.loads(archive.read_bytes())


def test_never_remove_live_history_or_charge_empty_fields_twice():
    original = evidence()
    validate(original)
    for name in ("Short", "Dual"):
        doc = evidence()
        doc["fields"]["peaks"][name]["projected"]["bytes"] -= 1
        with pytest.raises(ValueError, match=r"unused fields|charged selector"):
            validate(doc)
    doc = evidence()
    doc["timing"]["independent"]["Reset"]["settled"]["above8ms"] -= 1
    with pytest.raises(ValueError, match="total late"):
        validate(doc)
    doc = evidence()
    doc["service"]["probe"]["warm"] += 1
    compare(doc, original)
    doc["service"]["probe"]["due"] += 1
    with pytest.raises(ValueError, match="sample identity"):
        compare(doc, original)
