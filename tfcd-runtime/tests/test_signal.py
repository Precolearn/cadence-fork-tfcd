import ctypes as ct

import numpy as np
import pytest

from tfcd.activity import WindowReader, _reader, compiled, excerpts, features, read_weights
from tfcd.grounding import demonstrate


def test_fixed_window_channels_and_bad_inputs():
    rng = np.random.default_rng(123)
    for x in [
        np.zeros((128, 3)),
        np.full((128, 3), 16.0),
        rng.uniform(-16, 16, (128, 6))[:, ::2],
        rng.normal(size=(128, 3))[::-1],
    ]:
        np.testing.assert_allclose(compiled(x)[0], features(x), rtol=1e-10, atol=1e-10)
    for v in (float("nan"), float("inf"), -16.1):
        bad = np.zeros((128, 3))
        bad[-1, -1] = v
        with pytest.raises(ValueError):
            compiled(bad)
    with pytest.raises(ValueError):
        compiled(np.ones((127, 3)))
    sample = np.zeros((128, 3))
    sample[0, 0] = 1.0
    value, retried = compiled(sample)
    assert retried
    np.testing.assert_array_equal(value, features(sample))
    dest = (ct.c_double * 82)(*([-42.0] * 82))
    for size, width in ((127, 80), (128, 79), (128, 81), (0, 0)):
        assert _reader().tfcd_signal_128(sample.ctypes.data, size, dest, width) == -1
        assert set(dest) == {-42.0}
    assert _reader().tfcd_signal_128(None, 128, dest, 80) == -1
    assert _reader().tfcd_signal_128(sample.ctypes.data, 128, None, 80) == -1
    sample[:] = rng.normal(size=(128, 3))
    assert _reader().tfcd_signal_128(sample.ctypes.data, 128, ct.byref(dest, 8), 80) == 0
    assert dest[0] == dest[-1] == -42.0


def test_bad_engine_and_equivalent_packaged_demonstrations():
    with pytest.raises(ValueError):
        WindowReader(read_weights(), native=1)
    for clip in excerpts():
        a, b = WindowReader(read_weights(), True), WindowReader(read_weights(), True, native=True)
        for i in range(0, 193, 64):
            seg = clip[i : i + 128]
            assert a.classify(seg) == b.classify(seg)
            assert a.age == b.age and abs(a.margin - b.margin) < 1.0e-9
    for i in range(1, 20):
        a, b = demonstrate(i), demonstrate(i, native=True)
        for row, alt in zip(
            [*a["rows"], a["full"], a["adaptive"]], [*b["rows"], b["full"], b["adaptive"]], strict=True
        ):
            assert all(row.get(k) == alt.get(k) for k in ("word", "first", "second", "used"))
            assert abs(row["gap"] - alt["gap"]) < 1.0e-9


def test_sensor_batch_accounting_requires_equal_tasks_and_physical_counts(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import sensor_energy as m

    # Arithmetic fixture only. No power claim or report is exported.
    count = m.REPEATS * (m.N // 64) + 2
    doc = {
        "schema": "tfcd.sensor_energy.v1",
        "archive": m.pocket.SHA,
        "blockers": [],
        "limits": {"watts": 100, "lag_ns": 0, "quantum_uj": 1},
        "meter": {"modulus_uj": 10**12},
        "windows": [],
    }
    step = 1_000_000
    for i, engine in enumerate(m.ORDER):
        t = (1 + i * count) * step
        unit = 50_000 if engine == "numpy" else 30_000
        raw = [[t + j * step, t + j * step + 1, unit * j] for j in range(count)]
        doc["windows"].append(
            dict(
                engine=engine,
                readings=raw,
                start=t + 100,
                end=t + (count - 1) * step - 200,
                predictions=[m.FINGERPRINT] * m.REPEATS,
            )
        )
    result = m.audit(doc)
    assert 1.6 < result["conservative_ratio"] < 1.7 and result["positive_saving"]
    assert result["G3b"] is result["system_tenfold_claim"] is False
    row = doc["windows"][2]
    row["predictions"][1] = "incompatible"
    with pytest.raises(ValueError, match="unmatched"):
        m.audit(doc)
    row["predictions"][1] = m.FINGERPRINT
    row["readings"][1][2] = 10**10
    with pytest.raises(ValueError, match="implausible"):
        m.audit(doc)
