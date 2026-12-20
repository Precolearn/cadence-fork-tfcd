"""No live hardware needed to test fail-closed preflight semantics."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def gauge(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module("benchmarks.tcfd.meter12")


def test_discharging_system_battery_only(gauge, tmp_path):
    assert gauge._battery(tmp_path) is None
    bat = tmp_path / "BAT0"
    bat.mkdir()
    for key, value in {
        "type": "Battery",
        "present": "1",
        "status": "Discharging",
        "scope": "System",
        "energy_now": "13000000",
    }.items():
        (bat / key).write_text(value)
    start = gauge._battery(tmp_path)
    (bat / "energy_now").write_text("12999000")
    stop = gauge._battery(tmp_path)
    assert gauge._battery_joules(start, stop) == pytest.approx(3.6)
    for a, b in ((start, start), (stop, start), (start, None), (stop, {"BAT1": 10})):
        assert gauge._battery_joules(a, b) is None
    (bat / "status").write_text("Charging")
    assert gauge._battery(tmp_path) is None
    (bat / "status").write_text("Discharging")
    (bat / "scope").write_text("Device")
    assert gauge._battery(tmp_path) is None
    (bat / "scope").write_text("System")
    ac = tmp_path / "AC"
    ac.mkdir()
    (ac / "type").write_text("Mains")
    (ac / "online").write_text("1")
    assert gauge._battery(tmp_path) is None


def test_perf_accepts_only_one_full_package_measurement(gauge):
    valid = "0.341;Joules;power/energy-pkg/;10000;100.00;;"
    assert gauge._perf_joules(valid) == pytest.approx(0.341)
    for text in (
        valid + "\n" + valid,
        "",
        valid.replace("100.00", "33.3"),
        valid.replace("0.341", "NaN"),
        valid.replace("0.341", "<not counted>"),
        valid.replace("pkg", "cores"),
        valid.replace("Joules", "watts"),
        valid.replace("0.341", "-1"),
        valid.replace("10000", "0"),
    ):
        assert gauge._perf_joules(text) is None


def test_perf_requires_exposure_and_clean_exit(gauge, tmp_path, monkeypatch):
    event = tmp_path / "event"
    monkeypatch.setattr(gauge, "EVENT", event)
    monkeypatch.setattr(gauge.shutil, "which", lambda name: "/usr/bin/perf")
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=1, stderr="1;Joules;power/energy-pkg/;10000;100.00;;")

    monkeypatch.setattr(gauge.subprocess, "run", run)
    assert not gauge._perf()["invoked"] and not calls
    event.touch()
    assert gauge._perf()["joules"] is None and len(calls) == 1


def test_no_physical_counter_means_no_joules(gauge, tmp_path, monkeypatch):
    monkeypatch.setattr(gauge, "SUPPLY", tmp_path)
    monkeypatch.setattr(gauge, "EVENT", tmp_path / "absent")
    gauge_sample = gauge.meter.sample
    monkeypatch.setattr(gauge.meter, "sample", lambda: gauge_sample(tmp_path))
    report = gauge.probe()
    assert report["checksum"] == 71999982000001000000
    assert report["joules"] is report["perf"]["joules"] is report["battery"]["joules"] is None
