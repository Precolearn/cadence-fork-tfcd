"""Linux host eligibility and read-only scheduling, PMU and IRQ observations."""

from __future__ import annotations

import ctypes as ct
import os
import platform
import re
import resource
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .energy import Counter, Limits
from .trace import ensure

SYS = Path("/sys/devices/system/cpu")


def ids(spec: str) -> set[int]:
    out: set[int] = set()
    if not spec.strip():
        return out
    for seq in spec.strip().split(","):
        if not re.fullmatch(r"\d+(-\d+)?", seq):
            raise ValueError("invalid cpu list")
        left, _, end = seq.partition("-")
        first, last = int(left), int(end or left)
        if not 0 <= first <= last < 65536:
            raise ValueError("invalid cpu range")
        out.update(range(first, last + 1))
    return out


def _read(path: str | Path) -> str:
    try:
        return Path(path).read_text(encoding="utf8").strip()
    except OSError:
        return ""


def _topology(cpu: int, name: str) -> str:
    return _read(SYS / f"cpu{cpu}" / "topology" / name)


def _capabilities() -> int:
    pattern = re.search(r"^CapEff:\s*([0-9a-fA-F]+)", _read("/proc/self/status"), re.M)
    return int(pattern.group(1), 16) if pattern else 0


def _counter_permission() -> int:
    """Attempt a disabled, user-mode cycles counter on the caller only."""
    number = {"x86_64": 298, "aarch64": 241}.get(platform.machine())
    if number is None or platform.system() != "Linux":
        return -1
    lib = ct.CDLL(None, use_errno=True)
    attr = ct.create_string_buffer(128)
    struct.pack_into("=IIQ", attr, 0, 0, len(attr), 0)
    struct.pack_into("=Q", attr, 40, 1 | 32 | 64)
    lib.syscall.restype = ct.c_long
    fd = lib.syscall(ct.c_long(number), attr, 0, -1, -1, 8)
    if fd < 0:
        return ct.get_errno()
    os.close(fd)
    return 0


def _virtual() -> list[str]:
    flags = _read("/proc/cpuinfo").lower()
    hints = []
    if "hypervisor" in flags:
        hints.append("hypervisor")
    for path in ("/.dockerenv", "/run/.containerenv", "/run/systemd/container", "/sys/hypervisor/type"):
        if Path(path).is_file():
            hints.append(path)
    dmi = " ".join(
        _read("/sys/class/dmi/id/" + k) for k in ("product_name", "sys_vendor", "board_vendor")
    )
    if re.search(r"virtual|vmware|qemu|kvm|bochs|xen|google compute engine", dmi, re.I):
        hints.append(dmi.strip())
    if b"linux,kvm" in _read("/proc/device-tree/hypervisor/compatible").encode():
        hints.append("kvm")
    return hints


def _rapl(package: int) -> Counter:
    root = Path("/sys/class/powercap")
    matches: dict[Path, Counter] = {}
    for sub in ("*/energy_uj", "*/*/energy_uj", "*/*/*/energy_uj"):
        for candidate in root.glob(sub):
            name = _read(candidate.parent / "name")
            if name != f"package-{package}":
                continue
            path = candidate.resolve(strict=True)
            limit = int((path.parent / "max_energy_range_uj").read_text())
            matches[path] = Counter(path, limit, name)
    if len(matches) != 1:
        raise ValueError(f"expected one independent package-{package} RAPL meter, found {len(matches)}")
    return next(iter(matches.values()))


def meter(package: int, external: Path | None, modulus: int | None) -> Counter:
    if external is None:
        ensure(modulus is None, "RAPL range comes from powercap")
        return _rapl(package)
    path = external.resolve(strict=True)
    if not path.is_relative_to("/sys/devices") or not re.fullmatch(r"energy\d+_input", path.name):
        raise ValueError("external meter must be a Linux hwmon cumulative microjoule sensor")
    if modulus is None or modulus <= 0:
        raise ValueError("external meter requires the real wrap modulus")
    return Counter(path, modulus, "external-hwmon")


def _interrupts(table: str, cpu: int) -> dict[str, int]:
    raw = _read(table).splitlines()
    ensure(raw and f"CPU{cpu}" in raw[0].split(), f"inaccessible {table}")
    head = raw[0].split()
    column = head.index(f"CPU{cpu}")
    values = {}
    for row in raw[1:]:
        label, sep, data = row.partition(":")
        parts = data.split()
        if not sep or len(parts) < len(head) or not all(v.isdigit() for v in parts[: len(head)]):
            continue
        name = label.strip()
        ensure(name not in values, "ambiguous IRQ labels")
        values[name] = int(parts[column])
    ensure(values, f"empty {table}")
    return values


def _cpu_ticks(cpu: int) -> dict[str, int]:
    rows = [r.split() for r in _read("/proc/stat").splitlines() if r.startswith(f"cpu{cpu} ")]
    ensure(len(rows) == 1, "CPU disappeared")
    return dict(
        zip(
            ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal"),
            map(int, rows[0][1:9]),
            strict=True,
        )
    )


@dataclass(frozen=True, slots=True)
class Activity:
    ticks: dict[str, int]
    interrupts: dict[str, int]
    deferred: dict[str, int]

    @classmethod
    def read(cls, cpu: int) -> Activity:
        return cls(
            _cpu_ticks(cpu), _interrupts("/proc/interrupts", cpu), _interrupts("/proc/softirqs", cpu)
        )

    def since(self, old: Activity) -> dict[str, Any]:
        def change(latest: dict[str, int], before: dict[str, int]) -> dict[str, int]:
            ensure(latest.keys() == before.keys(), "CPU or interrupt roster changed")
            diff = {k: v - before[k] for k, v in latest.items()}
            ensure(min(diff.values()) >= 0, "counter reset")
            return diff

        tick = change(self.ticks, old.ticks)
        hard = change(self.interrupts, old.interrupts)
        soft = change(self.deferred, old.deferred)
        return dict(
            ticks=tick,
            clock_ticks_per_s=os.sysconf("SC_CLK_TCK"),
            irq_counts={k: v for k, v in hard.items() if v},
            softirq_counts={k: v for k, v in soft.items() if v},
        )


@dataclass(frozen=True, slots=True)
class Host:
    report: dict[str, Any]
    failures: list[str]
    energy: Counter | None
    main: int
    background: int
    monitor: int


def _identity(counter: Counter) -> tuple[int, int]:
    stat = counter.file.stat()
    return stat.st_dev, stat.st_ino


def inspect(
    core: int | None,
    worker: int | None,
    priority: int,
    limits: Limits,
    external: Path | None,
    modulus: int | None,
) -> Host:
    failures: list[str] = []

    def expect(ok: object, reason: str) -> None:
        if not ok:
            failures.append(reason)

    architecture = platform.machine()
    version = _read("/proc/version")
    hints = _virtual()
    isolated = ids(_read(SYS / "isolated"))
    online = ids(_read(SYS / "online"))
    allowed = set(os.sched_getaffinity(0)) & online
    rt = _read("/sys/kernel/realtime") == "1" or bool(re.search(r"\bPREEMPT_RT\b", version))
    expect(
        platform.system() == "Linux" and architecture in ("x86_64", "aarch64"), "unsupported Linux target"
    )
    expect(not hints, "virtualization or container detected")
    expect(rt, "PREEMPT_RT required")
    polling = "idle=poll" in _read("/proc/cmdline").split()
    expect(not polling, "idle=poll invalidates the calm window")
    candidates = sorted(allowed & isolated)
    expect(len(candidates) >= 2, "two online isolated logical CPUs required")
    fg = core if core is not None else next(iter(candidates), -1)
    siblings = ids(_topology(fg, "thread_siblings_list")) & online
    pkg = _topology(fg, "physical_package_id")
    bg = (
        worker
        if worker is not None
        else next(
            (x for x in candidates if x not in siblings and _topology(x, "physical_package_id") == pkg),
            -1,
        )
    )
    other = ids(_topology(bg, "thread_siblings_list")) & online
    expect(
        fg in candidates and bg in candidates and 0 <= fg < 1024 and 0 <= bg < 1024,
        "both requested CPUs must be in isolated, allowed and online sets",
    )
    expect(
        fg in siblings and bg in other and siblings.isdisjoint(other),
        "independent physical core ownership required",
    )
    expect(siblings | other <= isolated, "unisolated SMT sibling")
    expect(pkg.isdecimal() and _topology(bg, "physical_package_id") == pkg, "must share one package")
    monitor = min(allowed - isolated, default=-1)
    expect(monitor >= 0, "no housekeeping CPU for measurements")
    flags = _capabilities()
    fifo = resource.getrlimit(resource.RLIMIT_RTPRIO)[0]
    mem = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    expect(
        flags & (1 << 23) or fifo == -1 or fifo >= priority,
        "SCHED_FIFO capability or priority limit missing",
    )
    expect(
        flags & (1 << 14) or mem == -1 or mem >= 64 * (1 << 20), "insufficient memory locking allowance"
    )
    errno = _counter_permission()
    expect(errno == 0, f"perf_event_open errno {errno}")
    stats = _read("/proc/sys/kernel/sched_schedstats")
    expect(
        stats == "1" and len(_read("/proc/thread-self/schedstat").split()) == 3,
        "enable scheduler statistics for queue accounting",
    )
    try:
        Activity.read(fg if fg >= 0 else min(allowed))
    except (ValueError, OSError) as exc:
        failures.append(str(exc))
    counter = None
    try:
        counter = meter(int(pkg) if pkg.isdecimal() else 0, external, modulus)
        counter.poll()
        ensure(limits.upper(50_000_000) < counter.modulus_uj, "insufficient meter range")
    except (OSError, ValueError) as exc:
        failures.append(str(exc))
        counter = None
    if architecture == "aarch64":
        features = _read("/proc/cpuinfo")
        expect("atomics" in features and "asimd" in features, "ARM LSE and Advanced SIMD required")
    report = dict(
        platform=architecture,
        version=version,
        virtualization=hints,
        preempt_rt=rt,
        idle_poll=polling,
        isolated=sorted(isolated),
        allowed=sorted(allowed),
        package=pkg,
        foreground=fg,
        background=bg,
        housekeeping=monitor,
        siblings=sorted((siblings | other) - {fg, bg}),
        memlock=mem,
        rtprio=fifo,
        cap_effective=hex(flags),
        perf_errno=errno,
        schedstats=stats,
        counter=asdict(counter) if counter else None,
        counter_identity=_identity(counter) if counter else None,
    )
    return Host(report, failures, counter, fg, bg, monitor)
