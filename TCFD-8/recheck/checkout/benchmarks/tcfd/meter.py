"""Short, disjoint Linux RAPL measurements for the exposed CPU packages.

Keep both raw samples for each interval. Sample faster than one counter cycle.
A reset and a visible wrap are indistinguishable, and two samples cannot detect
a full cycle. Package totals include unrelated work on the same sockets.
"""

import math
import re
import time
from pathlib import Path

from benchmarks.tcfd import energy


def sample(root: Path = Path("/sys/class/powercap")) -> dict:
    """Capture a JSON-compatible boundary, retaining counters even if ranges fail."""
    readings = energy.read_packages(root)
    stamp = time.monotonic_ns()
    limits = {}
    try:
        for zone in readings or ():
            path = root / zone.split("/")[0] / "max_energy_range_uj"
            raw = path.read_text(encoding="ascii").strip()
            if not raw.isdecimal() or not 0 < int(raw) < 2**64:
                raise ValueError("invalid RAPL range")
            limits[zone] = int(raw)
    except (OSError, ValueError):
        limits.clear()
    return dict(monotonic_ns=stamp, energy_uj=readings, max_energy_range_uj=limits or None)


def _valid(point):
    if not isinstance(point, dict) or type(point.get("monotonic_ns")) is not int:
        return False
    readings, limits = point.get("energy_uj"), point.get("max_energy_range_uj")
    if not readings or not isinstance(readings, dict) or not isinstance(limits, dict):
        return False
    if readings.keys() != limits.keys():
        return False
    packages = set()
    for zone, value in readings.items():
        if not isinstance(zone, str) or not re.fullmatch(
            r"(?:intel-rapl(?:-mmio)?|amd-rapl):[0-9]+/package-[0-9]+", zone
        ):
            return False
        limit = limits[zone]
        if type(value) is not int or type(limit) is not int or not 0 <= value <= limit < 2**64:
            return False
        packages.add(zone.split("/")[1])
    return len(packages) == len(readings)


def interval(start, stop) -> float | None:
    """Return joules only for matching, valid packages with advancing counters."""
    if not _valid(start) or not _valid(stop) or start["monotonic_ns"] >= stop["monotonic_ns"]:
        return None
    if start["max_energy_range_uj"] != stop["max_energy_range_uj"]:
        return None
    return energy.joules(start["energy_uj"], stop["energy_uj"])


def pool(runs):
    """Pool chronological (start, stop, successes) on one host, excluding gaps.

    Include all measured work, even when a run had no successes. Any missing
    interval, package change or overlap invalidates the whole energy estimate.
    """
    successes = 0
    previous = None
    costs = []
    valid = True
    for start, stop, count in runs:
        if type(count) is not int or count < 0:
            raise ValueError("successes must be a nonnegative integer")
        successes += count
        cost = interval(start, stop)
        if cost is None:
            valid = False
            continue
        if previous is not None and (
            previous["max_energy_range_uj"] != start["max_energy_range_uj"]
            or previous["monotonic_ns"] > start["monotonic_ns"]
            or previous["monotonic_ns"] == start["monotonic_ns"]
            and previous != start
        ):
            valid = False
        previous = stop
        costs.append(cost)
    total = math.fsum(costs) if valid and costs else None
    return dict(
        successes=successes,
        package_joules=total,
        joules_per_success=total / successes if total is not None and successes else None,
    )
