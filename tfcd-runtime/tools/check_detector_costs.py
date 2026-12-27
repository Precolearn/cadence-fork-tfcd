"""Split archived wall times at receipt boundaries and reprice actual live fields."""

import argparse
import gc
import gzip
import json
import platform
import sys
import tracemalloc
from collections import deque
from pathlib import Path

import numpy as np
from check_local_selection import INDEX, load
from check_validity import require
from local_allocation import fields, tape_bytes
from local_selection import (
    ARMS,
    Geometry,
    Memory,
    Proposal,
    Reference,
    Ticket,
    candidate,
    detect,
    settle,
)
from local_selection_eval import BASE, BOOK, HOLD, MODES, WIDTH, inputs
from local_selection_scores import quantiles

from tfcd.artifacts import digest

RECEIPT = "e4df9b0951fd9b3414150e4e916f90f3f3f90b00804a708733f2e77e3c9dd8ee"


def partition(steps, received):
    require(steps.shape == received.shape and received.dtype == np.bool_, "receipt mask")
    return {"settled": quantiles(steps[received]), "other": quantiles(steps[~received])}


def clocks(folder, mode, cases, source):
    for name in ("timing.gz", "traces.gz"):
        require(digest(folder / name) == source["hashes"][name], "timing input")
    data = np.frombuffer(gzip.decompress((folder / "timing.gz").read_bytes()), "<u8")
    n = len(cases) * len(ARMS) * BASE * 2
    require(len(data) == n + (24800 if mode == "fixed_signal" else 0), "timing size")
    steps = data[:n].reshape(len(cases), len(ARMS), BASE, 2)
    mask = np.zeros((len(cases), BASE), dtype=bool)
    with gzip.open(folder / "traces.gz") as archive:
        for i, case in enumerate(cases):
            mask[i, 4:] = case.requested[:-4]
            for arm in ARMS:
                name, reader, payload, *_ = json.loads(archive.readline())
                require((name, reader) == (case.name, arm), "trace order")
                rows = np.frombuffer(bytes.fromhex(payload), dtype="u1").reshape(BASE + HOLD, WIDTH)
                require(np.array_equal(mask[i], rows[:BASE, 8] > 0), "receipt alignment")
        require(not archive.read(1), "extra traces")
    answer = {}
    for i, arm in enumerate(ARMS):
        ticks = steps[:, i, :, 1]
        require(quantiles(ticks) == source["clock"][arm]["step"], "original wall times")
        answer[arm] = partition(ticks, mask)
    return answer


def charges(model, queue):
    """Two projections. Neither is a minimal implementation nor the original charged total."""
    parts = fields(model, queue)
    net = sum(parts.values()) - parts["shell"]
    unused = 0
    if model.kind != "Dual":
        require(not model.long and not model.credit, "live data in projected fields")
        # Retain a tuple with the issued bit. Remove only the four redundant columns.
        unused = parts["selector"] + sys.getsizeof(model.long)
        for ticket in queue:
            proposal = ticket.answer
            unused += sys.getsizeof(proposal) - sys.getsizeof((proposal.issued,))
            unused += sum(map(sys.getsizeof, proposal[1:]))
    return {"no_shell": net, "projected": net - unused}


def observe(high, model, queue, name, tick, phase):
    for key, size in charges(model, queue).items():
        if key not in high or size > high[key]["bytes"]:
            high[key] = dict(bytes=size, name=name, tick=tick, phase=phase, pending=len(queue))


def record_rows(folder, cases):
    with gzip.open(folder / "traces.gz") as archive:
        for case in cases:
            xs = [tuple(v) for v in case.x.tolist()]
            for kind in ARMS:
                name, arm, packed, *_ = json.loads(archive.readline())
                require((name, arm) == (case.name, kind), "case and model")
                rows = np.frombuffer(bytes.fromhex(packed), dtype="u1").reshape(BASE + HOLD, WIDTH)
                yield case, arm, rows, xs
        require(not archive.read(1), "unconsumed records")


def reprice(folder, cases):
    peaks = {k: {} for k in ARMS}
    surplus = 0
    for case, arm, rows, xs in record_rows(folder, cases):
        queue = deque()
        model = Memory(arm)
        hidden = set()
        for t, asked in enumerate(case.requested):
            row = rows[t]
            size = (len(model.short), model.visible, len(model.long))
            require(size == tuple(row[5:8]), "pre-settlement inventory")
            if asked:
                queue.append(Ticket(t, xs[t], Proposal(*map(int, row[:5]))))
            if t == 0 or asked or row[8]:
                observe(peaks[arm], model, queue, case.name, t, "before")
            if not row[8]:
                continue
            old = queue.popleft()
            label, _ = model.learn(t, old, int(row[8]) - 1)
            require(label + 1 == row[9], "settlement")
            observe(peaks[arm], model, queue, case.name, t, "after")
            if arm == "Reset":
                split = len(model.short) - model.visible
                require(hidden.isdisjoint(p.j for p in model.short[split:]), "hidden row returned")
                hidden.update(p.j for p in model.short[:split])
            if arm == "Dual":
                surplus += len(model.credit) > len(model.short)
        require(not queue, "pending charges")
    return {"peaks": peaks, "credit_longer": surplus}


def probe(points, due):
    require(len(points) == 24 and not tracemalloc.is_tracing(), "probe conditions")
    reference = detect(Geometry(), points, due)

    def sample():
        geometry = Geometry()
        tracemalloc.start(1)
        try:
            actual = detect(geometry, points, due)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        require(reference == actual, "probe changed the signal")
        return peak

    warm = sample()
    gc.collect()
    fresh = sample()
    return dict(warm=warm, after_collection=fresh, due=due, slots=list(reference.slots))


def replay_service(folder, cases):
    # Reconstruct the separate producer from the fixed run's H24 ticket/feedback pairs.
    high = {"tape": 0, "short_payload": 0, "short_list": 0, "prebuilt_events": 0}
    example = None
    slots = calls = 0
    for case, arm, rows, xs in record_rows(folder, cases):
        if arm != "H24":
            continue
        service = Reference()
        signals = []
        for j in np.flatnonzero(case.requested).tolist():
            due = j + 4
            ticket = Ticket(j, xs[j], Proposal(*map(int, rows[j, :5])))
            point = settle(ticket, due, int(rows[due, 8]) - 1)
            if example is None and len(service.short) == 23:
                example = {"case": case.name, **probe(candidate(service.short, point), due)}
            signals.append(service.record(due, point))
            calls += 1
            slots = max(slots, len(service.short))
            payload = sum(
                sys.getsizeof(p) + sum(map(sys.getsizeof, p)) + sum(map(sys.getsizeof, p.x))
                for p in service.short
            )
            high["short_payload"] = max(high["short_payload"], payload)
            high["short_list"] = max(high["short_list"], sys.getsizeof(service.short))
        high["tape"] = max(high["tape"], tape_bytes(tuple(signals)))
        high["prebuilt_events"] = max(high["prebuilt_events"], len(signals))
    require(example is not None, "missing full window")
    return dict(high=high, slots=slots, calls=calls, probe=example)


def rebuild(har, trial):
    cases = inputs(har)
    clock = load("local-clock")
    timing = {m: clocks(trial / m, m, cases, clock[m]) for m in MODES}
    return {
        "sources": INDEX,
        "interpreter": [platform.python_implementation(), platform.python_version()],
        "timing": timing,
        "fields": reprice(trial / "independent", cases),
        "service": replay_service(trial / "fixed_signal", cases),
    }


def validate(doc):
    require(doc["sources"] == INDEX, "separate inputs")
    allocation = load("local-allocation")
    clock = load("local-clock")
    service = doc["service"]
    require(service["high"] == allocation["fixed_service"], "fixed tape charges")
    require(service["slots"] == 24 and service["calls"] == 24800, "service window")
    sample = service["probe"]
    require(
        len(sample["slots"]) == 24
        and sample["slots"][-1] // 2 == sample["due"] - 4
        and min(sample["warm"], sample["after_collection"]) > 0,
        "allocation sample",
    )
    require(0 <= doc["fields"]["credit_longer"] <= 24800, "credit history")
    for arm in ARMS:
        old = allocation["at_peak"][arm]["parts"]
        row = doc["fields"]["peaks"][arm]
        full, reduced = row["no_shell"], row["projected"]
        require(
            sum(old.values()) - old["shell"] <= full["bytes"] <= allocation["joint"][arm],
            "recompute peak time",
        )
        if arm == "Dual":
            require(full == reduced, "charged selector")
        else:
            # Both projections reach their maxima on the same five-ticket queue here.
            require(full["pending"] == reduced["pending"] == 5, "peak queue")
            require(full["bytes"] - reduced["bytes"] == 760 + 56 + 5 * 144, "unused fields")
        for mode in MODES:
            stats = doc["timing"][mode][arm]
            original = clock[mode]["clock"][arm]["step"]
            for part, count in (("settled", 24800), ("other", 43200)):
                t = stats[part]
                require(t["n"] == count and 0 < t["p50"] <= t["p99"] <= t["peak"], "split clocks")
                require(0 <= t["above8ms"] <= count, "late count")
                require((t["above8ms"] > 0) == (t["peak"] > 8000000), "late split")
            require(max(v["peak"] for v in stats.values()) == original["peak"], "maximum time")
            require(sum(v["above8ms"] for v in stats.values()) == original["above8ms"], "total late")


def compare(fresh, doc):
    require(fresh["timing"] == doc["timing"], "original clocks changed")
    require(fresh["fields"]["credit_longer"] == doc["fields"]["credit_longer"], "surplus rows")
    for key in ("slots", "calls"):
        require(fresh["service"][key] == doc["service"][key], "service history")
    for key in ("case", "due", "slots"):
        require(fresh["service"]["probe"][key] == doc["service"]["probe"][key], "sample identity")
    # On a different interpreter report byte counts separately. Allocation deltas can
    # differ even in the same interpreter and are never used as an acceptance bound.
    if fresh["interpreter"] == doc["interpreter"] and sys.maxsize == 2**63 - 1:
        require(fresh["fields"] == doc["fields"], "inventory changes")
        require(fresh["service"]["high"] == doc["service"]["high"], "producer costs")
    else:
        print("Other interpreter. Repriced states:", fresh["fields"], fresh["service"]["high"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", nargs=2, type=Path, metavar=("HAR", "TRIAL"))
    args = parser.parse_args()
    path = BOOK / "evidence/detector-costs.json"
    require(digest(path) == RECEIPT, "cost record")
    doc = json.loads(path.read_bytes())
    validate(doc)
    if args.verify:
        observed = rebuild(*args.verify)
        compare(observed, doc)
        probe_data = observed["service"]["probe"]
        print(
            "Allocator sample, warm and after collection:",
            probe_data["warm"],
            probe_data["after_collection"],
        )
    print("Checked 24,800 arrival and 43,200 other steps per mode and arm, with separate producer costs.")


if __name__ == "__main__":
    main()
