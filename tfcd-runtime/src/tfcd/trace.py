"""Validate fixed-width traces independently of the native writer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Words = NDArray[np.int64]


def ensure(value: object, reason: str) -> None:
    if not value:
        raise ValueError(reason)


def worker_budget(start: int, finish: int, before: int, after: int, cpu: int) -> dict[str, Any]:
    """Single thread. Charge all possible work outside the foreground window to the drain."""
    ensure(0 < start < finish and 0 < before < after and cpu >= 0, "invalid worker interval")
    window = finish - start
    overlap = max(0, min(finish, after) - max(start, before))
    outside = after - before - overlap
    valid = cpu <= after - before
    lower = max(0, cpu - outside) if valid else 0
    return dict(
        cpu_fraction=cpu / (after - before),
        cpu_clocks_consistent=valid,
        foreground_overlap_ns=overlap,
        in_window_cpu_lower_ns=lower,
        in_window_fraction_lower=lower / window,
        load_qualified=valid and lower * 10 >= 9 * window,
    )


def load_evidence(m: dict[str, int]) -> dict[str, Any]:
    """Keep MONOTONIC deadline measurements and unadjusted elapsed CPU accounting distinct.

    The CPU counter starts after activation. Include the entire 10 ms preparatory interval
    in the RAW denominator, and subtract all possible CPU time in the completion bracket
    and the drain. An implausible counter must not be silently clipped or rescaled.
    """
    adjusted = worker_budget(m["epoch"], m["end"], m["bg_start"], m["bg_end"], m["bg_cpu"])
    keys = {"bg_raw_start", "bg_raw_end", "raw_before", "raw_after", "raw_inner_end"}
    if not keys.intersection(m):
        return dict(**adjusted, load_clock="legacy_monotonic", raw_recorded=False)
    ensure(keys.issubset(m), "incomplete raw clock record")
    start, inner, end = m["raw_before"], m["raw_inner_end"], m["raw_after"]
    ensure(
        0 < start < inner <= end and m["bg_raw_start"] >= start and m["bg_start"] >= m["epoch"],
        "clock brackets",
    )
    raw = worker_budget(start, inner, m["bg_raw_start"], m["bg_raw_end"], m["bg_cpu"])
    lower = raw["in_window_cpu_lower_ns"]
    raw.update(
        in_window_fraction_lower=lower / (end - start),
        load_qualified=(10 * lower >= 9 * (end - start)),
        adjusted_clock=adjusted,
        load_clock="monotonic_raw",
        raw_recorded=True,
        window_upper_ns=end - start,
        finish_bracket_ns=end - inner,
    )
    return raw


def distribution(values: Words) -> dict[str, int]:
    ensure(len(values) > 0 and values.ndim == 1, "empty measurement")
    names = ("min", "p50", "p95", "p99", "p999", "max")
    quantiles = np.quantile(values, [0, 0.5, 0.95, 0.99, 0.999, 1], method="inverted_cdf")
    return {k: int(v) for k, v in zip(names, quantiles, strict=True)}


def rejections(log: Path) -> list[dict[str, Any]]:
    """List native failures without assigning a stale errno to a kernel result."""
    if not log.is_file():
        return []
    lines = log.read_text(encoding="ascii", errors="replace")
    return [
        dict(operation=name, code=int(code), tick=int(tick), completed=int(n))
        for name, code, tick, n in re.findall(
            r"native rejection op=([a-z_]+) rc=(-?\d+) tick=(\d+) completed=(\d+)", lines
        )
    ]


def counters(path: Path) -> dict[str, int]:
    result: dict[str, int] = {}
    for line in (path / "measured.tsv").read_text(encoding="ascii").splitlines():
        key, value = line.split("\t")
        ensure(key not in result and value.isdecimal(), "invalid counter")
        result[key] = int(value)
    return result


def load(path: Path, rows: int, cols: int) -> Words:
    ensure(path.stat().st_size == 8 * rows * cols, f"wrong size of {path.name}")
    return np.fromfile(path, dtype="<i8").reshape(rows, cols)


@dataclass(frozen=True, slots=True)
class Trace:
    directory: Path
    metrics: dict[str, int]
    frames: Words
    updates: Words

    @classmethod
    def read(cls, path: Path) -> Trace:
        m = counters(path)
        groups, each, n = m["groups"], m["each"], m["n"]
        ensure(1 <= groups <= 20 and 680 <= each <= 6800 and each % 680 == 0, "bad group size")
        ensure(groups * each == n and m["worker"] <= 1 and m["fault"] <= m["worker"], "bad count")
        ensure(m["stress"] <= 2 * m["worker"] and 10000 <= m["period"] <= 10**8, "bad period")
        ensure(100000 <= m["tau"] <= 10**9 and m["updates"] == (n - groups) * m["worker"], "feedback")
        a = load(path / "frames.bin", n, 21)
        u = load(path / "lessons.bin", m["updates"], 14) if m["worker"] else np.zeros((0, 14), "<i8")
        trace = cls(path, m, a, u)
        trace.validate()
        return trace

    def validate(self) -> None:
        m, a = self.metrics, self.frames
        n = len(a)
        tick = np.arange(n, dtype=np.int64)
        due = m["epoch"] + tick * m["period"]
        ensure(0 < m["start"] <= due[0] and a[-1, 2] <= m["end"] < 2**63, "bad window")
        if m.get("pull", 0):
            ensure(m["pull"] == 1 and not m["fifo"], "pull is ineligible for real-time certification")
            skipped = np.zeros_like(tick)
            skipped[1:] = np.cumsum((a[:-1, 2] - a[:-1, 0]) // m["period"])
            ensure(int(skipped[-1]) == m["skipped"], "missing time slots")
            due = due + skipped * m["period"]
        else:
            ensure(not m.get("skipped", 0), "dropped release")
        ensure(np.array_equal(due, a[:, 0]), "release sequence")
        ensure(np.all((due <= a[:, 1]) & (a[:, 1] <= a[:, 18]) & (a[:, 18] <= a[:, 2])), "clock")
        ensure(np.all(a[1:, 1] >= a[:-1, 2]), "overlapping decisions")
        ensure(np.all(a[:, 3:8] >= 0) and np.all(a[:, 9:18] >= 0), "negative field")
        if m["cpu_samples"]:
            ensure(np.all(a[:, 4] >= a[:, 3]) and np.all(a[1:, 3] >= a[:-1, 4]), "CPU clock")
        else:
            ensure(not np.any(a[:, 3:5]), "unexpected clock")
        ensure(np.all(a[:, 9] <= 1) and np.all(a[:, 10] < 8), "state")
        ensure(np.all(a[:, 11] <= 2) and np.all(a[:, 12] <= 18), "arousal")
        ensure(np.all((a[:, 13] > 0) & (a[:, 13] <= 80)), "iterations")
        ensure(np.all(a[:, 14:18] <= 1) and np.isfinite(a[:, 19:].view("<f8")).all(), "decision")
        error = a[:, 20].view("<f8")
        ensure(np.all((error >= 0) & (error <= 1e-20)), "unconverged motor")
        ensure(np.array_equal(a[:, 16], np.where(a[:, 17], a[:, 15], a[:, 14])), "selection")
        ensure(np.array_equal(a[:, 16], a[:, 19].view("<f8") > 0), "action margin")
        if not m["worker"]:
            ensure(not np.any(a[:, 5:10]) and not np.any(a[:, 17]), "background in calm trace")
            ensure(m["published"] == m["replayed"] == m["aborted"] == 0, "spurious worker")
            return
        self._writer()
        self._reader()

    def _writer(self) -> None:
        m, a, u = self.metrics, self.frames, self.updates
        tick = np.arange(len(a), dtype=np.int64)
        src = tick[(tick + 1) % m["each"] != 0]
        ensure(np.array_equal(u[:, 6], src) and np.array_equal(u[:, 8], a[src, 0]), "observation")
        ensure(np.all(a[src + 1, 1] <= u[:, 0]), "feedback from the future")
        ensure(np.all((u[:, 0] <= u[:, 1]) & (u[:, 1] <= u[:, 2])), "worker clock")
        ensure(np.all(u[1:, 0] >= u[:-1, 2]), "parallel teachers")
        ensure(m["bg_start"] <= u[0, 0] and u[-1, 2] <= m["bg_end"], "teacher window")
        ensure(np.all(u[:, :6] >= 0) and np.all(u[:, 10:12] >= 0), "worker counts")
        ensure(np.array_equal(u[:, 4], u[:, 1] - u[:, 0] < 2_000_000), "slow proposal")
        ensure(np.array_equal(u[:, 7], 1 + np.cumsum(u[:, 4]) - u[:, 4]), "version")
        ensure(u[:, 4].sum() == m["published"] == len(u) - m["aborted"], "publication count")
        ensure(np.all(u[:, 11] <= 1) and u[:, 5].sum() <= m["replayed"], "rehearsal count")
        ensure(np.array_equal(np.cumsum(u[:, 5] + u[:, 11]), u[:, 10]), "training watermark")
        stats = u[:, 12:].view("<f8")
        ensure(np.isfinite(stats).all() and np.all(stats >= 0), "non-finite training")
        for clock, size in (("cpu", len(u)), ("wall", len(u) + m["replayed"])):
            hist = load(self.directory / f"{clock}.hist", 1, 2001)[0]
            ensure(hist.sum() == size and np.all(hist >= 0), "incomplete histogram")
            ensure(hist[-1] == m["over_" + clock], "overrun count")
        ensure(m["max_cpu"] == u[:, 3].max(), "worker CPU maximum")

    def _reader(self) -> None:
        m, a, u = self.metrics, self.frames, self.updates
        versions = u[u[:, 4] == 1]
        has = a[:, 5] != 0
        ensure(np.any(has) and not np.any(a[~has, 5:10]), "invalid cold start")
        v = a[has, 5]
        ensure(np.all(v <= len(versions)) and np.all(np.diff(v) >= 0), "unpublished version")
        ensure(
            np.all(np.diff((a[:, 5] == 0).reshape(m["groups"], -1).astype(int), axis=1) <= 0),
            "version disappeared",
        )
        # At entry every same-stream publication whose exchange has already returned
        # must be visible, even if many further writes race the actual exchange.
        prior = np.searchsorted(versions[:, 2], a[:, 1], side="left")
        group = np.arange(len(a)) // m["each"]
        known = (prior > 0) & (versions[prior - 1, 6] // m["each"] == group)
        ensure(np.all(a[known, 5] >= prior[known]), "completed publication missed")
        wanted = versions[v - 1]
        ensure(np.array_equal(a[has, 5:9], wanted[:, [7, 6, 8, 9]]), "mixed snapshot")
        ensure(np.all(wanted[:, 1] <= a[has, 18]), "publication from the future")
        yet = np.flatnonzero(has)
        ensure(
            np.all(a[has, 6] + 1 < yet) and np.all(a[has, 6] // m["each"] == yet // m["each"]),
            "noncausal or cross-group snapshot",
        )
        changed = has & (a[:, 5] != np.roll(a[:, 5], 1))
        ensure(np.array_equal(changed, a[:, 9]), "exchange receipt")
        safe = (~has) | (a[:, 18] - a[:, 7] > m["tau"])
        ensure(np.array_equal(safe, a[:, 17]), "lease violation at seal")

    def summary(self) -> dict[str, Any]:
        m, a, u = self.metrics, self.frames, self.updates
        core = a[:, 2] - a[:, 1]
        response = a[:, 2] - a[:, 0]
        delay = a[:, 1] - a[:, 0]
        over = response > m["period"]
        data: dict[str, Any] = {
            "count": len(a),
            "x86_vector_bits": m.get("vector_bits"),
            "period_ns": m["period"],
            "skipped_slots": m.get("skipped", 0),
            "core_ns": distribution(core),
            "dispatch_ns": distribution(delay),
            "response_ns": distribution(response),
            "late": int(over.sum()),
            "late_at_entry": int(np.sum(delay > m["period"])),
            "late_inside": int(np.sum(over & (delay <= m["period"]))),
            "steps": distribution(a[:, 13]),
            "context_switches": {k: m[k] for k in ("voluntary", "involuntary")},
            "schedstat_wait_ns": m["schedule_wait_ns"],
            "events": {k: m[k] for k in ("allocations", "frees", "locks", "minor", "major")},
            "safe": int(a[:, 17].sum()),
        }
        if m["cpu_samples"]:
            cpu = a[:, 4] - a[:, 3]
            data["thread_cpu_ns"] = distribution(cpu)
            data["non_cpu_estimate_ns"] = distribution(np.maximum(0, core - cpu))
        if m["worker"]:
            has, live = a[:, 5] != 0, a[:, 17] == 0
            age = a[:, 2] - a[:, 7]
            index = np.flatnonzero(has)
            floor = a[index, 2] - a[index - 2, 0]
            excess = age[index] - floor
            ensure(np.all(excess >= 0), "impossible observation age")
            data["snapshots"] = {
                "causal_floor_ns": distribution(floor),
                "causal_floor_at_least_10ms": int(np.sum(floor >= 10_000_000)),
                "extra_age_ns": distribution(excess),
                "raw_at_least_10ms": int(np.sum(age[index] >= 10_000_000)),
                "age_ns": distribution(age[has]),
                "used_age_ns": distribution(age[live]) if live.any() else None,
                "age_ticks": distribution(np.flatnonzero(has) - a[has, 6]),
                "stale_fallbacks": int(np.sum(has & ~live)),
                "expired_at_return": int(np.sum(live & (age > m["tau"]))),
                "cold": int((~has).sum()),
                "acquired": int(a[:, 9].sum()),
                "mixed": 0,
                "missed_completed_before_entry": 0,
            }
            data["s2"] = {
                **load_evidence(m),
                "rehearsals": m["replayed"],
                "published": m["published"],
                "aborted": m["aborted"],
                "feedback_release_to_visible_ns": distribution(
                    u[u[:, 4] == 1, 2] - a[u[u[:, 4] == 1, 6] + 1, 0]
                ),
                "event_cpu_ns": distribution(u[:, 3]),
                "event_wall_ns": distribution(u[:, 2] - u[:, 0]),
                "handoff_ns": distribution(u[:, 2] - u[:, 1]),
                "all_microsteps_max_ns": m["max_wall"],
                "all_microsteps_at_least_2ms": m["over_wall"],
                "published_at_least_2ms": int(np.sum((u[:, 4] == 1) & (u[:, 2] - u[:, 0] >= 2_000_000))),
                "ready_events_at_least_2ms_cpu": m["over_cpu"],
                "max_weight_delta_logged": float(u[:, 12].view("<f8").max()),
            }
        return data
