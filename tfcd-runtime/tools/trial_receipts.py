"""Read timing receipts without coercing JSON types. Recount the retained part of a soak."""

import hashlib
import json
from collections import Counter

from fault_eval import demand

from tfcd import soak


def unique(pairs):
    out = {}
    for k, v in pairs:
        demand(k not in out, f"duplicate key {k}")
        out[k] = v
    return out


def canonical(obj):
    # Compare JSON types too. In Python, True == 1 == 1.0.
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def load(path, expected=None):
    demand(path.is_file() and not path.is_symlink(), f"missing window or document: {path.name}")
    payload = path.read_bytes()
    identity = hashlib.sha256(payload).hexdigest()
    demand(expected is None or expected == identity, f"changed reference {path.name}")
    data = json.loads(payload, object_pairs_hook=unique)
    canonical(data)
    return data, identity


def equal(actual, expected, name):
    demand(canonical(actual) == canonical(expected), f"mismatched {name}")


def natural(value):
    return type(value) is int and value >= 0


def check_tail(blob, tail, stats):
    """Cross-check the native ring against whole-run counters, including wrapped runs.

    Call after soak.audit_tail on the same bytes. No inference about events
    outside the ring except the number that could have occurred there.
    """
    first, n = tail["first"], tail["completed"]
    modern = "worst_tick" in stats
    high = stats["max_latency_ns"]
    demand(
        stats["max_core_ns"] <= high
        and (high > soak.PERIOD) == bool(stats["deadline_misses"])
        and (stats["max_micro_ns"] >= 2_000_000) == bool(stats["over_wall"])
        and stats["aborted"] <= stats["over_wall"],
        "impossible latency or worker maximum",
    )
    if modern:
        dispatch = stats["max_dispatch_ns"]
        demand(
            dispatch <= high <= dispatch + stats["max_core_ns"]
            and (dispatch > soak.PERIOD) == bool(stats["dispatch_late"]),
            "impossible dispatch maximum",
        )

    names = ("calm", "awake", "rest")
    counts = Counter(dict.fromkeys((*names, "fallback", "expired_at_return", "deadline_misses"), 0))
    if modern:
        counts.update(dispatch_late=0, late_in_core=0)
    bins = {"latency_us": Counter(), "core_us": Counter()}
    for tick in range(first, n):
        frame = soak.FRAME.unpack_from(blob, 4096 + tick % soak.RING * soak.FRAME.size)
        due, entered, issued = frame[:3]
        mode, safe, seal = frame[11], frame[17], frame[18]
        demand(safe in (0, 1), "detached frame in a completed trial")
        counts[names[mode]] += 1
        counts["fallback"] += safe
        if not safe:
            observed = frame[7]
            # actor.rs falls back at seal. soak.c samples again after return.
            demand(seal - observed <= 8_000_000, "expired snapshot at seal")
            counts["expired_at_return"] += issued - observed > 8_000_000
        waiting, core, latency = entered - due, issued - entered, issued - due
        counts["deadline_misses"] += latency > soak.PERIOD
        demand(latency <= high and core <= stats["max_core_ns"], "tail exceeds measured maximum")
        if modern:
            counts["dispatch_late"] += waiting > soak.PERIOD
            counts["late_in_core"] += waiting <= soak.PERIOD < latency
            demand(waiting <= stats["max_dispatch_ns"], "tail exceeds dispatch maximum")
            worst = stats["worst_tick"]
            if tick == worst:
                demand(
                    (waiting, core) == (stats["worst_dispatch_ns"], stats["worst_compute_ns"]),
                    "wrong worst tick",
                )
            if tick < worst:
                demand(latency < high, "earlier worst tick")
        bins["latency_us"][min(2000, latency // 1000)] += 1
        bins["core_us"][min(2000, core // 1000)] += 1

    for k, v in counts.items():
        demand(natural(stats[k]) and v <= stats[k] <= v + first, f"inconsistent {k} in tail")
    for key, seen in bins.items():
        totals = stats[key]
        demand(
            len(totals) == 2001
            and all(map(natural, totals))
            and sum(totals) == n
            and all(totals[k] >= v for k, v in seen.items()),
            f"tail inconsistent with {key} histogram",
        )


def check_soak_host(receipt):
    """Repeat the recorded checks that can still be falsified without the host."""
    host = receipt["host"]
    demand(
        host["preempt_rt"] is True
        and host["virtualization"] == []
        and host["idle_poll"] is False
        and host["platform"] in ("x86_64", "aarch64")
        and host["schedstats"] == "1"
        and type(host["perf_errno"]) is int
        and host["perf_errno"] == 0,
        "unqualified soak host",
    )
    foreground, background, spare = (host[k] for k in ("foreground", "background", "housekeeping"))
    isolated, allowed, siblings = (host[k] for k in ("isolated", "allowed", "siblings"))
    for items in ([foreground, background, spare], isolated, allowed, siblings):
        demand(
            type(items) is list and all(map(natural, items)) and len(set(items)) == len(items),
            "invalid CPU list",
        )
    pair = {foreground, background}
    demand(
        max(pair) < 1024
        and pair <= set(allowed) & set(isolated)
        and not pair.intersection(siblings)
        and set(siblings) <= set(isolated)
        and spare in set(allowed) - set(isolated),
        "unisolated or unavailable CPU",
    )
    usage = receipt["interrupts"]
    demand(set(usage) == {str(c) for c in pair.union(siblings)}, "missing CPU activity")
    for k, entry in usage.items():
        ticks = entry["ticks"]
        demand(natural(ticks["steal"]) and ticks["steal"] == 0, "CPU time stolen")
        if int(k) in siblings:
            equal([ticks[field] for field in ("system", "nice", "user")], [0] * 3, "SMT activity")


def check_resources(stream, receipt, stats, profile):
    """Check only what the monitor can observe. It timestamps before reading the epoch."""
    initial = receipt["initial_memory_bytes"]
    demand(len(initial) == 2 and all(map(natural, initial)) and min(initial) > 0, "invalid watermark")
    count = 0
    prev = None
    previous_tick = 0
    for line in stream:
        fields = json.loads(line)
        demand(
            isinstance(fields, list)
            and len(fields) == (7 if profile == 2 else 4)
            and all(map(natural, fields[:4])),
            "invalid resource row",
        )
        now, done, rss, locked = fields[:4]
        demand(
            now <= stats["finish_ns"] and previous_tick <= done <= receipt["requested"],
            "resource trace outside trial",
        )
        if prev is None:
            demand(now < stats["start_ns"] and [rss, locked] == initial, "initial resource sample")
        else:
            # For the first sample the start time may be published between
            # the two reads. Only subsequent samples have a known lower bound.
            demand(
                now >= prev + 1_000_000_000 and now >= stats["start_ns"] - 300_000_000, "resource cadence"
            )
        demand(rss <= initial[0] and locked == initial[1], "memory change")
        if profile == 2:
            temp, rate_a, rate_b = fields[4:]
            demand(
                type(temp) is int
                and -40000 <= temp <= 200000
                and all(natural(v) and v > 0 for v in (rate_a, rate_b)),
                "thermal telemetry",
            )
        count += 1
        prev, previous_tick = now, done
    demand(
        natural(receipt["samples"])
        and count == receipt["samples"]
        and count >= receipt["requested"] // 1000 * 9 // 10,
        "sampling",
    )
