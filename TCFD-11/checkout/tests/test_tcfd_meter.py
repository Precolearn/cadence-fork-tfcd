"""Raw microjoules, missing coverage and pooling on synthetic Linux powercap trees."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def meter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import meter

    return meter


def package(root, zone="intel-rapl:0", name="package-0"):
    folder = root / zone
    folder.mkdir()
    (folder / "name").write_text(name + "\n", encoding="ascii")
    (folder / "max_energy_range_uj").write_text("50000000\n", encoding="ascii")
    counter = folder / "energy_uj"
    counter.write_text("100\n", encoding="ascii")
    return counter


def test_packages_only_keep_original_values_and_ranges(meter, tmp_path):
    a = package(tmp_path)
    b = package(tmp_path, "intel-rapl:1", "package-1")
    package(tmp_path, "intel-rapl:0:0", "core")
    package(tmp_path, "intel-rapl:2", "psys")
    start = json.loads(json.dumps(meter.sample(tmp_path)))
    assert start["energy_uj"] == {"intel-rapl:0/package-0": 100, "intel-rapl:1/package-1": 100}
    assert set(start["max_energy_range_uj"].values()) == {50_000_000}
    a.write_text("1000100", encoding="ascii")
    b.write_text("250100", encoding="ascii")
    assert meter.interval(start, meter.sample(tmp_path)) == 1.25


def test_missing_and_partial_sources(meter, tmp_path):
    absent = meter.sample(tmp_path / "absent")
    assert absent["energy_uj"] is None and meter.interval(absent, absent) is None
    counter = package(tmp_path, "amd-rapl:0")
    a = meter.sample(tmp_path)
    counter.write_text("120", encoding="ascii")
    r = counter.parent / "max_energy_range_uj"
    for invalid in ("", "0", "100", "75000000", "-50", "error"):
        r.write_text(invalid, encoding="ascii")
        b = meter.sample(tmp_path)
        assert b["energy_uj"] == {"amd-rapl:0/package-0": 120}
        assert meter.interval(a, b) is None


def point(stamp, value, name="intel-rapl:0/package-0"):
    return dict(monotonic_ns=stamp, energy_uj={name: value}, max_energy_range_uj={name: 50_000_000})


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        point(2, 0),
        point(2, 10),
        point(2, True),
        point(2, 12, "intel-rapl:1/package-1"),
        point(0, 15),
    ],
)
def test_incomplete_stalled_wrapped_or_reordered_samples(meter, bad):
    a = point(1, 10)
    assert meter.interval(a, bad) is None
    assert meter.pool([(point(0, 0), a, 1), (a, bad, 2)]) == {
        "successes": 3,
        "package_joules": None,
        "joules_per_success": None,
    }


def test_pool_counts_all_attempts_and_excludes_gaps(meter):
    a, b, c, d = [point(i, n * 1_000_000) for i, n in enumerate((0, 1, 8, 10))]
    assert meter.pool([(a, b, 0), (c, d, 2)]) == {
        "successes": 2,
        "package_joules": 3.0,
        "joules_per_success": 1.5,
    }
    assert meter.pool([(a, b, 1), (b, c, 3)])["joules_per_success"] == 2.0
    assert meter.pool([(a, c, 2), (b, d, 2)])["package_joules"] is None
    assert meter.pool([(a, b, 0)])["joules_per_success"] is None
    assert meter.pool([])["package_joules"] is None
    with pytest.raises(ValueError):
        meter.pool([(a, b, -1)])


def test_package_set_cannot_change_even_across_a_gap(meter):
    runs = [
        (point(1, 1), point(2, 10), 1),
        (point(3, 1, "amd-rapl:0/package-1"), point(4, 3, "amd-rapl:0/package-1"), 1),
    ]
    assert meter.pool(runs)["package_joules"] is None
