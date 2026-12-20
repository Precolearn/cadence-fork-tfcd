"""Exercise powercap accounting without requiring a particular CPU or privileges."""

import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "benchmarks/tcfd/energy.py"
spec = importlib.util.spec_from_file_location("tcfd_energy", PATH)
assert spec and spec.loader
energy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(energy)


def zone(root, directory, name, reading):
    path = root / directory
    path.mkdir()
    (path / "name").write_text(name + "\n", encoding="ascii")
    counter = path / "energy_uj"
    if reading is not None:
        counter.write_text(reading + "\n", encoding="ascii")
    return counter


def test_only_top_level_packages_contribute(tmp_path):
    first = zone(tmp_path, "intel-rapl:0", "package-0", "10")
    second = zone(tmp_path, "intel-rapl:1", "package-1", "30")
    zone(tmp_path, "intel-rapl:0:0", "core", "20")
    zone(tmp_path, "intel-rapl:2", "psys", "100")
    before = energy.read_packages(tmp_path)
    assert before == {"intel-rapl:0/package-0": 10, "intel-rapl:1/package-1": 30}
    first.write_text("1000010", encoding="ascii")
    second.write_text("250030", encoding="ascii")
    assert energy.joules(before, energy.read_packages(tmp_path)) == 1.25


def test_unavailable_or_duplicate_packages(tmp_path):
    assert energy.read_packages(tmp_path / "missing") is None
    assert energy.read_packages(tmp_path) is None
    zone(tmp_path, "intel-rapl:0", "package-0", "10")
    zone(tmp_path, "intel-rapl-mmio:0", "package-0", "20")
    assert energy.read_packages(tmp_path) is None


@pytest.mark.parametrize("invalid", [None, "", "-1", "1.2", "x", str(2**64)])
def test_one_missing_or_invalid_counter_invalidates_the_sum(tmp_path, invalid):
    zone(tmp_path, "amd-rapl:0", "package-0", "300")
    zone(tmp_path, "amd-rapl:1", "package-1", invalid)
    assert energy.read_packages(tmp_path) is None


@pytest.mark.parametrize("other", [None, {}, {"b": 3}, {"a": 3, "b": 4}])
def test_require_the_same_nonempty_packages(other):
    assert energy.joules(other, {"a": 2}) is None
    assert energy.joules({"a": 1}, other) is None


@pytest.mark.parametrize("end", [0, 2, 3.5, 2**64])
def test_refuse_wrap_reset_stall_or_invalid_reading_even_when_the_sum_rises(end):
    assert energy.joules({"a": 2, "b": 2}, {"a": end, "b": 100}) is None
