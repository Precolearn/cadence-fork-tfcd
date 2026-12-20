"""Linux physical energy preflight. No estimates from elapsed time or CPU ratings.

Run a short CPU workload between the exact powercap samples used by the panel.
Linux perf and a discharging system battery are separate diagnostic scopes.
None of the preflight readings are attributed to scored tasks.
"""

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.tcfd import meter

SUPPLY = Path("/sys/class/power_supply")
PMU = Path("/sys/bus/event_source/devices")
EVENT = PMU / "power/events/energy-pkg"
HWMON = Path("/sys/class/hwmon")
POWER = Path("/sys/class/powercap")
DEVICES = (
    POWER,
    Path("/sys/devices/virtual/powercap"),
    HWMON,
    SUPPLY,
    EVENT.parent,
    EVENT,
    Path("/sys/devices/power/events/energy-pkg"),
    Path("/dev/nvidia0"),
)


def _read(path):
    try:
        return path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None


def _battery(root):
    """System batteries only. Report no delta for charging or ambiguous supplies."""
    readings = {}
    try:
        for device in root.iterdir():
            if _read(device / "scope") == "Device":
                continue
            if _read(device / "type") != "Battery":
                if _read(device / "online") != "0":
                    return None
                continue
            if (
                _read(device / "scope") != "System"
                or _read(device / "status") != "Discharging"
                or _read(device / "present") != "1"
            ):
                return None
            raw = _read(device / "energy_now")
            if not raw or not raw.isdecimal():
                return None
            readings[device.name] = int(raw)
    except OSError:
        return None
    return readings or None


def _battery_joules(start, stop):
    if not start or not stop or start.keys() != stop.keys():
        return None
    if any(start[key] <= stop[key] for key in start):
        return None
    # Linux power_supply energy_now is expressed in micro-watt-hours.
    return sum(start[key] - stop[key] for key in start) * 0.0036


def _perf_joules(output):
    """Accept a single aggregate counter with full running time and explicit units."""
    rows = [line.split(";") for line in output.splitlines() if "power/energy-pkg/" in line]
    if len(rows) != 1 or len(rows[0]) < 5:
        return None
    value, unit, event, runtime, fraction = (s.strip() for s in rows[0][:5])
    if unit != "Joules" or event != "power/energy-pkg/":
        return None
    try:
        energy = float(value)
        if float(fraction) == 100 and int(runtime) > 0 and math.isfinite(energy) and energy > 0:
            return energy
    except ValueError:
        pass
    return None


def _perf():
    """A separate workload, never combined with the simultaneous powercap sample."""
    binary = shutil.which("perf")
    result = dict(binary=binary, event_exposed=EVENT.is_file(), joules=None, invoked=False)
    if not binary or not result["event_exposed"]:
        return result
    args = [
        binary,
        "stat",
        "-a",
        "--no-big-num",
        "-x",
        ";",
        "-e",
        "power/energy-pkg/",
        "--",
        sys.executable,
        "-c",
        "sum(i*i for i in range(6000000))",
    ]
    result.update(invoked=True, argv=args)
    try:
        child = subprocess.run(
            args,
            capture_output=True,
            text=True,
            env={**os.environ, "LC_ALL": "C"},
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        result.update(error=type(error).__name__)
    else:
        result.update(exit_code=child.returncode, output=child.stderr[:2000])
        if child.returncode == 0:
            result["joules"] = _perf_joules(child.stderr)
    return result


def probe():
    cpuinfo = _read(Path("/proc/cpuinfo")) or ""
    cpu = next(
        (s.partition(":")[2].strip() for s in cpuinfo.splitlines() if s.startswith("model name")),
        None,
    )
    hardware = dict(
        machine=platform.machine(),
        cpu=cpu,
        hypervisor_flag="hypervisor" in cpuinfo.split(),
        kernel=platform.release(),
        cpu_quota=_read(Path("/sys/fs/cgroup/cpu.max")),
        devices={str(p): p.exists() for p in DEVICES},
        pmus=sorted(p.name for p in PMU.glob("*")),
        hwmon_energy_inputs=sorted(str(p) for p in HWMON.glob("hwmon*/energy*_input")),
        battery_energy_inputs=sorted(str(p) for p in SUPPLY.glob("*/energy_now")),
        perf_event_paranoid=_read(Path("/proc/sys/kernel/perf_event_paranoid")),
    )
    stamp = datetime.now(UTC).isoformat()
    battery_start = _battery(SUPPLY)
    start = meter.sample()
    cpu_start = time.process_time()
    checksum = sum(i * i for i in range(6_000_000))
    cpu_s = time.process_time() - cpu_start
    stop = meter.sample()
    battery_stop = _battery(SUPPLY)
    measured = meter.interval(start, stop)
    return dict(
        format="tcfd12-energy-preflight-v1",
        asof_utc=stamp,
        **hardware,
        workload="sum(i*i for i in range(6000000))",
        checksum=checksum,
        cpu_s=cpu_s,
        wall_s=(stop["monotonic_ns"] - start["monotonic_ns"]) / 1e9,
        start=start,
        stop=stop,
        joules=measured,
        strict=(
            "advancing Linux RAPL CPU package readings"
            if measured is not None
            else "no valid advancing Linux RAPL CPU package readings"
        ),
        battery=dict(
            start_uwh=battery_start,
            stop_uwh=battery_stop,
            joules=_battery_joules(battery_start, battery_stop),
        ),
        perf=_perf(),
        scope="diagnostic only, no scored tasks",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new JSON receipt, defaults to stdout")
    args = parser.parse_args()
    content = json.dumps(probe(), indent=2, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x", encoding="utf-8") as out:
            out.write(content)
    else:
        print(content, end="")
