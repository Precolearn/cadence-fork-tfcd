"""Optional Linux RAPL measurements for all exposed CPU packages, including other jobs."""

import re
from pathlib import Path


def read_packages(root: Path = Path("/sys/class/powercap")) -> dict[str, int] | None:
    """Read top-level package energy in µJ. Reject partial or duplicate package readings."""
    readings = {}
    packages = set()
    try:
        for zone in root.iterdir():
            # The class also lists child domains (e.g. intel-rapl:0:0) and controllers.
            if not re.fullmatch(r"[^:]*rapl[^:]*:[0-9]+", zone.name):
                continue
            name = (zone / "name").read_text(encoding="ascii").strip()
            if name in {"psys", "platform", "dram"}:
                continue
            if not re.fullmatch(r"package-[0-9]+", name) or name in packages:
                return None
            packages.add(name)
            raw = (zone / "energy_uj").read_text(encoding="ascii").strip()
            if not raw.isdecimal() or int(raw) >= 2**64:
                return None
            readings[f"{zone.name}/{name}"] = int(raw)
    except (OSError, ValueError):
        return None
    return readings or None


def joules(before: dict[str, int] | None, after: dict[str, int] | None) -> float | None:
    """Sum package deltas for a short interval. A stall, reset or visible wrap invalidates it.

    Two samples cannot detect a whole counter cycle. Sample more often than the wrap time.
    """
    if not before or not after or before.keys() != after.keys():
        return None
    total = 0
    for zone, start in before.items():
        end = after[zone]
        if type(start) is not int or type(end) is not int or not 0 <= start < end < 2**64:
            return None
        total += end - start
    return total / 1_000_000
