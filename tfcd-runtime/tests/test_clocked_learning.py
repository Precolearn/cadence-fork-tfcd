import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def stage(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import staged_eval

    return staged_eval


def test_a_fast_return_never_masks_a_late_commit(stage):
    # The handler ends in the next slot, while the producer already received a second input.
    clock = np.array([[1, 2, 4, 3, 5, 6, 43, 9], [1, 2, 3, 7, 9, 11, 15, 4]], dtype="<u8")
    report = stage.slices(clock, [], [[0, 12, 18]], "queued", 40, 0)
    assert report["stages"]["foreground"]["late"] == 0
    assert report["stages"]["finish"]["late"] == 1
    assert report["points"][0]["sample"] == 1 and report["points"][0]["gc_overlap"] == 1
    with pytest.raises(ValueError):
        stage.slices(clock, [], [], "inline", 40, 0)
    clock[1, 3] = 2
    with pytest.raises(ValueError):
        stage.slices(clock, [], [], "queued", 40, 0)


def test_no_skipped_barrier_or_backdated_commit(stage):
    data = np.tile(np.array([1, 2, 12, 3, 4, 5, 11, 3], dtype="<u8"), (1250, 1))
    stamps = [5, 6, 6, 7, 8, 9, 10, 11]
    report = stage.slices(data, [dict(times=stamps)], [], "inline", 40, 0)
    assert report["stages"]["store_total"]["maximum"] == 5
    assert report["stages"]["to_file_sync"]["maximum"] == 1
    for edited in [stamps[1:], [5, 6, 6, 7, 8, 9, 8, 11], [5, 6, 6, 7, 8, 9, 10, 15]]:
        with pytest.raises(ValueError):
            stage.slices(data, [dict(times=edited)], [], "inline", 40, 0)


def test_meter_faults_withhold_comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import habitat_energy

    doc = json.loads((ROOT / "research/evidence/habitat-batch.json").read_bytes())
    original = habitat_energy.audit(doc)
    assert doc["analysis"] == original
    doc["windows"][1]["samples"][0][4] = 0
    changed = habitat_energy.audit(doc)
    assert not changed["valid"] and changed["sum_ratio"] is None and changed["extreme_ratio"] is None
    assert "AC" in changed["windows"][1]["issues"]
    doc["windows"][1]["result"]["states"] = "corrupt"
    with pytest.raises(ValueError):
        habitat_energy.audit(doc)
