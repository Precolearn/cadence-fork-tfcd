"""Synthetic powercap, NVML and procfs fixtures, without hardware permissions."""

import ctypes as ct
import json
from pathlib import Path

import pytest


@pytest.fixture
def gauge(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import meter15

    monkeypatch.setattr(meter15, "POWER", tmp_path / "rapl")
    monkeypatch.setattr(meter15, "PROC", tmp_path / "proc")
    monkeypatch.setattr(meter15, "_driver", lambda: None)
    return meter15


def zone(path, name):
    path.mkdir(parents=True)
    (path / "name").write_text(name + "\n")
    (path / "max_energy_range_uj").write_text("5000000\n")
    counter = path / "energy_uj"
    counter.write_text("100\n")
    return counter


def test_only_real_memory_and_no_energy_on_missing_devices(gauge):
    proc = gauge.PROC
    (proc / "321").mkdir(parents=True)
    (proc / "321/status").write_text("VmRSS:\t14 kB\nVmHWM:\t18 kB\n")
    (proc / "meminfo").write_text("MemTotal: 300 kB\nMemAvailable: 82 kB\nMemFree: 52 kB\n")
    start = json.loads(json.dumps(gauge.sample(321), allow_nan=False))
    assert start["rss_bytes"] == 14 * 1024 and start["peak_rss_bytes"] == 18 * 1024
    assert start["mem_used_bytes"] == 218 * 1024 and start["mem_free_bytes"] == 52 * 1024
    for field in (
        "cpu_uj",
        "dram_uj",
        "gpu_uj",
        "gpu_devices",
        "vram_used_bytes",
        "gpu_util_percent",
    ):
        assert start[field] is None
    (proc / "meminfo").write_text("MemTotal: 300 kB\n")
    stop = gauge.sample(100)
    assert stop["rss_bytes"] is None and stop["mem_used_bytes"] is None
    assert gauge.interval(start, stop) == dict(
        cpu_joules=None,
        dram_joules=None,
        gpu_joules=None,
        elapsed_s=(stop["monotonic_ns"] - start["monotonic_ns"]) / 1e9,
    )


def test_two_sockets_subzones_class_alias_and_independent_failures(gauge):
    root = gauge.POWER
    a = zone(root / "intel-rapl:0", "package-0")
    b = zone(root / "intel-rapl:1", "package-1")
    zone(root / "intel-rapl:0:0", "core")
    c = zone(a.parent / "intel-rapl:0:1", "dram")
    (root / "intel-rapl:0:1").symlink_to(c.parent, target_is_directory=True)
    assert gauge.sample()["dram_uj"] is None  # second socket missing
    d = zone(root / "intel-rapl:1:2", "dram")
    start = gauge.sample()
    assert len(start["dram_uj"]) == 2
    for file, value in ((a, 1_000_100), (b, 2_000_100), (c, 250_100), (d, 100_100)):
        file.write_text(str(value))
    delta = gauge.interval(start, gauge.sample())
    assert delta["cpu_joules"] == 3 and delta["dram_joules"] == 0.35
    for bad in ("100", "99", "5000001", "-1", "n/a"):
        d.write_text(bad)
        delta = gauge.interval(start, gauge.sample())
        assert delta["cpu_joules"] == 3 and delta["dram_joules"] is None
    d.write_text("100100")
    zone(root / "intel-rapl:1:3", "dram")
    assert gauge.sample()["dram_uj"] is None


class FakeNVML:
    def __init__(self):
        self.mj = 123
        self.partial = False

    def nvmlDeviceGetCount_v2(self, count):
        ct.cast(count, ct.POINTER(ct.c_uint))[0] = 2
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, index, handle):
        ct.cast(handle, ct.POINTER(ct.c_void_p))[0] = index + 1
        return 0

    def nvmlDeviceGetUUID(self, handle, uuid, length):
        uuid.value = f"GPU-{handle.value}".encode()
        return 0

    def nvmlDeviceGetMemoryInfo(self, handle, mem):
        mem._obj.used = handle.value * 121
        mem._obj.total = 500
        return 0

    def nvmlDeviceGetUtilizationRates(self, handle, util):
        util._obj.gpu = handle.value * 12
        return 0

    def nvmlDeviceGetTotalEnergyConsumption(self, handle, energy):
        energy._obj.value = self.mj * handle.value
        return int(self.partial and handle.value == 1)


def test_board_millijoules_uuid_per_device_and_partial_counter(gauge, monkeypatch):
    nvml = FakeNVML()
    monkeypatch.setattr(gauge, "_driver", lambda: nvml)
    start = gauge.sample()
    assert start["gpu_uj"] == {"GPU-1": 123000, "GPU-2": 246000}
    assert start["gpu_devices"][0]["gpu_util_percent"] == 12
    assert start["gpu_util_percent"] == 18
    assert start["vram_used_bytes"] == 363 and start["vram_total_bytes"] == 1000
    nvml.mj += 100
    end = gauge.sample()
    assert gauge.interval(start, end)["gpu_joules"] == 0.3
    assert gauge.interval(end, start)["gpu_joules"] is None
    for counters in ({"GPU-1": 200000}, {"GPU-1": 0, "GPU-2": 500000}, start["gpu_uj"]):
        assert gauge.interval(start, dict(end, gpu_uj=counters))["gpu_joules"] is None
    nvml.partial = True
    partial = gauge.sample()
    assert partial["gpu_uj"] is None
    assert partial["gpu_devices"][1]["energy_uj"] == 446000
    assert gauge.interval(start, partial)["gpu_joules"] is None


def test_monitor_stops_at_pid_reuse_and_preserves_log(gauge, monkeypatch, tmp_path):
    log = tmp_path / "live.jsonl"
    generations = iter((25, 25, 26))
    monkeypatch.setattr(gauge, "_identity", lambda pid: next(generations))
    gauge.monitor(log, 321, seconds=0)
    first, last = map(json.loads, log.read_text().splitlines())
    assert first["alive"] and first["interval"] is None
    assert not last["alive"] and last["interval"]["cpu_joules"] is None
    assert last["sample"]["rss_bytes"] is None
    monkeypatch.setattr(gauge, "_identity", lambda pid: None)
    with pytest.raises(FileExistsError):
        gauge.monitor(log, 321)
