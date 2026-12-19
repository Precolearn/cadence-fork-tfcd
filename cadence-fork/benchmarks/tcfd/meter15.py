"""Observe local CPU package, DRAM and NVIDIA board energy separately.

All energy counters are device-wide. They include other work and their scopes
may overlap. Never add these fields or assign them to a remote model. No power
or energy is inferred from capacity, utilization or time. Short intervals only:
two samples cannot exclude an unseen full counter cycle. RAM in use means Linux
MemTotal minus MemAvailable (host pressure), not the monitored process's RSS.
GPU utilization is the mean of simultaneous device percentages, not a sum.
"""

import argparse
import ctypes as ct
import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path

from benchmarks.tcfd import energy, meter

POWER = Path("/sys/class/powercap")
PROC = Path("/proc")


def _dram(root):
    """Accept exactly one DRAM counter per package, handling class symlinks."""
    data, limits, parents = {}, {}, set()
    try:
        paths = list(root.iterdir())
        for parent in paths:
            if not re.fullmatch(r"(?:intel-rapl(?:-mmio)?|amd-rapl):[0-9]+", parent.name):
                continue
            name = (parent / "name").read_text("ascii").strip()
            if name in ("psys", "platform"):
                continue
            if name in parents or not re.fullmatch(r"package-[0-9]+", name):
                return None, None
            parents.add(name)
            seen = set()
            for zone in paths + list(parent.iterdir()):
                if not re.fullmatch(re.escape(parent.name) + r":[0-9]+", zone.name):
                    continue
                if (zone / "name").read_text("ascii").strip().lower() != "dram":
                    continue
                if zone.resolve() in seen:
                    continue
                seen.add(zone.resolve())
                key = f"{zone.name}/{name}"
                for store, file in ((data, "energy_uj"), (limits, "max_energy_range_uj")):
                    raw = (zone / file).read_text("ascii").strip()
                    if not raw.isdecimal() or int(raw) >= 2**64:
                        return None, None
                    store[key] = int(raw)
            if len(seen) != 1:
                return None, None
    except (OSError, ValueError, RuntimeError):
        return None, None
    return data or None, limits or None


class _Memory(ct.Structure):
    _fields_ = [(key, ct.c_ulonglong) for key in ("total", "free", "used")]


class _Util(ct.Structure):
    _fields_ = [("gpu", ct.c_uint), ("memory", ct.c_uint)]


@lru_cache(maxsize=1)
def _driver():
    try:
        lib = ct.CDLL("libnvidia-ml.so.1")
        return lib if lib.nvmlInit_v2() == 0 else None
    except (OSError, AttributeError):
        return None


def _devices():
    """Use NVML's energy counter in millijoules, never instantaneous power."""
    lib = _driver()
    if lib is None:
        return None
    result = []
    count = ct.c_uint()
    try:
        if lib.nvmlDeviceGetCount_v2(ct.byref(count)):
            return None
        for index in range(count.value):
            handle = ct.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(index, ct.byref(handle)):
                return None
            uuid = ct.create_string_buffer(96)
            if lib.nvmlDeviceGetUUID(handle, uuid, len(uuid)):
                return None
            mem, util, mj = _Memory(), _Util(), ct.c_ulonglong()
            read = getattr(lib, "nvmlDeviceGetTotalEnergyConsumption", None)
            valid = read is not None and read(handle, ct.byref(mj)) == 0
            used = total = percent = None
            if not lib.nvmlDeviceGetMemoryInfo(handle, ct.byref(mem)) and mem.used <= mem.total:
                used, total = mem.used, mem.total
            if not lib.nvmlDeviceGetUtilizationRates(handle, ct.byref(util)) and util.gpu <= 100:
                percent = util.gpu
            result.append(
                dict(
                    uuid=uuid.value.decode("ascii"),
                    energy_uj=mj.value * 1000 if valid else None,
                    vram_total_bytes=total,
                    vram_used_bytes=used,
                    gpu_util_percent=percent,
                )
            )
    except (OSError, AttributeError, UnicodeError):
        return None
    return result or None


def _gpu():
    devices = _devices()

    def aggregate(key, divisor=1):
        if not devices or any(d[key] is None for d in devices):
            return None
        value = sum(d[key] for d in devices)
        return value if divisor == 1 else value / divisor

    counters = {d["uuid"]: d["energy_uj"] for d in devices or () if d["uuid"]}
    complete = devices and len(counters) == len(devices) and None not in counters.values()
    return dict(
        gpu_devices=devices,
        gpu_uj=counters if complete else None,
        gpu_util_percent=aggregate("gpu_util_percent", len(devices or ())),
        vram_used_bytes=aggregate("vram_used_bytes"),
        vram_total_bytes=aggregate("vram_total_bytes"),
    )


def _memory(path):
    try:
        text = path.read_text("ascii", errors="replace")
        return {k: int(v) * 1024 for k, v in re.findall(r"^(\w+):\s*(\d+) kB$", text, re.M)}
    except OSError:
        return {}


def sample(pid=None):
    """Read counters in microjoules, memory in bytes, timestamps in nanoseconds."""
    pid = os.getpid() if pid is None else pid
    if type(pid) is not int or pid < 1:
        raise ValueError("positive PID required")
    process = _memory(PROC / str(pid) / "status")
    ram = _memory(PROC / "meminfo")
    total, avail = ram.get("MemTotal"), ram.get("MemAvailable")
    used = total - avail if None not in (total, avail) and avail <= total else None
    gpu = _gpu()
    dram, limits = _dram(POWER)
    cpu = meter.sample(POWER)
    return dict(
        pid=pid,
        monotonic_ns=cpu["monotonic_ns"],
        unix_ns=time.time_ns(),
        rss_bytes=process.get("VmRSS"),
        peak_rss_bytes=process.get("VmHWM"),
        mem_total_bytes=total,
        mem_available_bytes=avail,
        mem_used_bytes=used,
        mem_free_bytes=ram.get("MemFree"),
        cpu_uj=cpu["energy_uj"],
        cpu_max_uj=cpu["max_energy_range_uj"],
        dram_uj=dram,
        dram_max_uj=limits,
        **gpu,
    )


def _delta(start, stop, kind):
    a, b = start.get(kind + "_uj"), stop.get(kind + "_uj")
    if not isinstance(a, dict) or not isinstance(b, dict):
        return None
    if kind == "dram":
        limits = start.get("dram_max_uj")
        if (
            not isinstance(limits, dict)
            or limits != stop.get("dram_max_uj")
            or limits.keys() != b.keys()
        ):
            return None
        packages = set()
        for key, n in b.items():
            if not isinstance(key, str) or not re.fullmatch(
                r"(?:intel-rapl(?:-mmio)?|amd-rapl):[0-9]+:[0-9]+/package-[0-9]+", key
            ):
                return None
            packages.add(key.split("/")[1])
            if (
                type(n) is not int
                or type(limits[key]) is not int
                or not 0 < n <= limits[key] < 2**64
            ):
                return None
        if len(packages) != len(b):
            return None
    elif any(not isinstance(k, str) or not k for k in b):
        return None
    return energy.joules(a, b)


def interval(start, stop):
    """A missing, partial, reset or stalled domain cannot provide joules."""
    out = dict(cpu_joules=None, dram_joules=None, gpu_joules=None, elapsed_s=None)
    if any(
        not isinstance(t, dict) or type(t.get("monotonic_ns")) is not int for t in (start, stop)
    ):
        return out
    ns = stop["monotonic_ns"] - start["monotonic_ns"]
    if ns <= 0:
        return out
    points = [
        dict(
            monotonic_ns=t["monotonic_ns"],
            energy_uj=t.get("cpu_uj"),
            max_energy_range_uj=t.get("cpu_max_uj"),
        )
        for t in (start, stop)
    ]
    out.update(
        cpu_joules=meter.interval(*points),
        dram_joules=_delta(start, stop, "dram"),
        gpu_joules=_delta(start, stop, "gpu"),
        elapsed_s=ns / 1e9,
    )
    return out


def _identity(pid):
    try:
        fields = (PROC / str(pid) / "stat").read_text(errors="replace").rsplit(")", 1)[1].split()
        return None if fields[0] in ("Z", "X") else int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def monitor(path, pid, seconds=60):
    """Write only real observations. End when the observed process exits or changes."""
    identity = _identity(pid)
    previous = None
    with path.open("x", encoding="utf8") as stream:
        while True:
            tick = time.monotonic()
            point = sample(pid)
            alive = identity is not None and identity == _identity(pid)
            if not alive:
                point.update(rss_bytes=None, peak_rss_bytes=None)
            row = dict(
                sample=point, interval=interval(previous, point) if previous else None, alive=alive
            )
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            if not alive:
                break
            previous = point
            time.sleep(max(0, seconds - (time.monotonic() - tick)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, default=os.getpid())
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--probe", action="store_true")
    group.add_argument("--monitor", type=Path)
    args = parser.parse_args()
    if args.probe:
        start = sample(args.pid)
        time.sleep(0.25)
        stop = sample(args.pid)
        print(
            json.dumps(
                dict(
                    start=start,
                    stop=stop,
                    interval=interval(start, stop),
                    alive=_identity(args.pid) is not None,
                ),
                allow_nan=False,
            )
        )
    else:
        monitor(args.monitor, args.pid)


if __name__ == "__main__":
    main()
