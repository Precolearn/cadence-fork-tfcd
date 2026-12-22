"""Integrity and causality failures should be reproducible without another long experiment."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def example(name):
    return json.loads((ROOT / f"research/evidence/{name}.json").read_bytes())


def test_duet_does_not_use_future_or_labels_for_sensors(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import duet_eval

    x = np.ones((1, 128, 3))
    y = np.array([0])
    v, a = duet_eval.signals(x, y, 16)
    y[0] = 5
    x[0, 64:] = 2
    w, b = duet_eval.signals(x, y, 16)
    assert np.array_equal(v[0], w[0]) and not np.array_equal(v[1], w[1])
    assert a[0] != b[0]


@pytest.mark.parametrize("key", ["parent", "account", "period", "silent_drop", "conditions", "disabled"])
def test_duet_detects_invalid_receipt(monkeypatch, key):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import duet_eval

    a = example("duet-pilot")
    b = example("cues")
    duet_eval.audit(a, b)
    r = a["rows"][1]
    if key == "parent":
        r["saved"][-1]["previous"] = "0" * 64
    elif key == "account":
        r["blocks"][0]["late"] += 1
    elif key == "period":
        r["period"] *= 2
    elif key == "conditions":
        a["hardware_qualification"] = True
    elif key == "disabled":
        a["rows"][0]["saved"] = r["saved"]
    else:
        r["processed"] -= 1
    with pytest.raises(ValueError):
        duet_eval.audit(a, b)


def test_paced_rejects_a_missing_question_and_an_early_response(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import paced_eval

    report = example("paced-pilot")
    baseline = example("watch")
    paced_eval.recheck(report, baseline, pilot=True)
    report["rows"][0]["teach"]["history"].pop(0)
    with pytest.raises(ValueError):
        paced_eval.recheck(report, baseline, pilot=True)
    with pytest.raises(ValueError):
        paced_eval.summary(np.array([[0, 1], [5, 3]], dtype="<u8"), 100)
    with pytest.raises(ValueError):
        paced_eval.summary(np.array([[0, 101], [0, 1]], dtype="<u8"), 100)
