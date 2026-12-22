from pathlib import Path

import numpy as np
import pytest


def test_wrist_windows_clean_units_count_clock_and_do_not_cross_code_boundaries(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import wrist_data

    def raw(n, code, start):
        return "".join(f"1601,{code},{start + 50000000 * j},0.0,9.80665,0;\n" for j in range(n)).encode()

    frames = (
        raw(64, "A", 0) + raw(63, "A", 0) + raw(1, "A", 6500000000) + raw(120, "B", 0) + raw(120, "C", 0)
    )
    obs, labels, stats = wrist_data.segment(frames, 1601)
    assert labels == [0] and np.allclose(obs[0][1:4], [0, 1, 0])
    assert stats["discarded_tail"] == 240
    assert stats["nonincreasing"] == 1 and stats["over_100000000"] == 1
    assert len(wrist_data.CODES) == len(wrist_data.NAMES) == 18
    with pytest.raises(ValueError):
        wrist_data.segment(frames, 1600)
    with pytest.raises(ValueError):
        wrist_data.segment(raw(128, "N", 0), 1601)


def test_whole_window_outside_measuring_range_is_ineligible(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import wrist_data

    raw = b"1601,A,0,0.0,9000,0;\n" * 128
    x, y, stats = wrist_data.segment(raw, 1601)
    assert not x and not y and stats["rejected_windows"] == 1
