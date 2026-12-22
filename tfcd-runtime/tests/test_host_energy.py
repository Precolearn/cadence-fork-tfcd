"""Unit conversions and refusal without requiring a live Windows host."""

import importlib.util
import struct
from pathlib import Path

import pytest

where = Path(__file__).resolve().parents[1] / "tools/host_energy.py"
spec = importlib.util.spec_from_file_location("tfcd_host_energy", where)
meter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(meter)


def metadata(unit=0):
    text = (meter.CHANNEL + "\0").encode("utf-16le")
    return bytes(64) + struct.pack("<HHIH", 1, 1, unit, len(text)) + text


def samples():
    return [
        [
            i * 100_000_000,
            i * 100_000_000 + 10_000,
            i * 1_000_000_000,
            i * 1_000_000,
            1,
            0,
            i * 1000,
            i * 1000,
        ]
        for i in range(4)
    ]


def test_metadata_v2_and_unit():
    data = metadata()
    info = meter.parse_header(data)
    assert info["channels"] == [dict(name="RAPL_Package0_PKG", unit=0)]
    d = dict(guid=meter.GUID, raw=data.hex(), selected=0, version=2, **info)
    doc = dict(
        meter=d,
        schema=meter.SCHEMA,
        columns=meter.COLUMNS,
        protocol=meter.sha(meter.PROTOCOL),
        hardware_qualification=False,
        physical_authority=False,
    )
    meter.check_header(doc)
    for raw in (b"", data[:67], data[:-1], data + b"ab"):
        with pytest.raises(ValueError):
            meter.parse_header(raw)
    d.update(raw=metadata(1).hex(), **meter.parse_header(metadata(1)))
    with pytest.raises(ValueError):
        meter.check_header(doc)


def test_exact_energy_conversion_and_modes():
    trial = meter.energy(samples(), 300_000_000, 108)
    assert trial["issues"] == []
    assert trial["watts"] == 36.0 and trial["joules"] == 10.8 and trial["j_per_item"] == 0.1
    assert meter.order("control") == ["calm", "full", "full", "calm"]
    assert meter.order("pen") == [
        "dense",
        "sparse",
        "sparse",
        "dense",
        "sparse",
        "dense",
        "dense",
        "sparse",
    ]


@pytest.mark.parametrize(
    ("i", "j", "value", "flag"),
    [
        (2, 2, 0, "meter discontinuity"),
        (3, 2, 0, "no increase"),
        (1, 3, 0, "meter discontinuity"),
        (2, 4, 0, "AC"),
        (3, 3, 5_000_000, "meter clock"),
        (2, 1, 222_000_000, "read latency"),
    ],
)
def test_host_issues_are_preserved(i, j, value, flag):
    raw = samples()
    raw[i][j] = value
    assert flag in meter.energy(raw, 300_000_000, 108)["issues"]


def test_bad_clocks_and_missing_intervals():
    v = samples()
    assert "guest clock" in meter.energy(v, 1, 10)["issues"]
    v[-1][:2] = [1_000_000_000, 1_000_010_000]
    assert "sampling gap" in meter.energy(v, 1_000_000_000, 108)["issues"]
    v[1][0] = 1
    with pytest.raises(ValueError):
        meter.energy(v, 1_000_000_000, 108)
    with pytest.raises(ValueError):
        meter.energy([], 1, 42)
