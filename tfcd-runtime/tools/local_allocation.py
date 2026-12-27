"""Read-only accounting of paid tickets. Never request a new action from a learner."""

import argparse
import gzip
import json
import platform
import sys
import tracemalloc
from collections import Counter, deque
from contextlib import contextmanager
from pathlib import Path
from time import process_time

import local_selection as policy
import local_selection_eval as lab
from check_validity import require
from core_ablation_eval import put
from local_selection import ADAPT, ARMS, Memory, Proposal, Ticket

from tfcd.artifacts import digest


@contextmanager
def own_detector():
    """No fixed tape, reference constructor, service, or file access while consuming inputs."""
    import builtins
    import io

    counts = Counter()
    original = policy.detect
    old_service = lab.fixed_service
    old_reference = lab.Reference

    def reject(*args, **kwargs):
        raise AssertionError("external input in isolated detector")

    def count(geometry, window, t):
        counts[geometry] += 1
        return original(geometry, window, t)

    op, other = builtins.open, io.open
    try:
        lab.fixed_service = lab.Reference = policy.Reference = reject
        builtins.open = io.open = reject
        policy.detect = count
        yield counts
    finally:
        policy.detect = original
        lab.fixed_service = old_service
        lab.Reference = policy.Reference = old_reference
        builtins.open, io.open = op, other


def header_bytes(obj):
    # A reachable-instance census, with interned identifiers and shared class code excluded.
    return sys.getsizeof(obj) + sys.getsizeof(vars(obj))


def fields(model, pending):
    # Count the physical lists before payload, including any unused pointer capacity.
    size = sys.getsizeof
    loc = dict(
        shell=header_bytes(model) + header_bytes(model.g),
        bank_lists=size(model.short) + size(model.long),
        queue=size(pending),
        selector=size(model.credit) + sum(size(z) + sum(size(v) for v in z) for z in model.credit),
        short=0,
        detector_only=0,
        long=0,
        in_flight=0,
        scalars=size(model.visible)
        + size(model.next_slot)
        + sum(size(x) for x in vars(model.g).values()),
    )

    def point(p):
        return (
            size(p) + size(p.x) + sum(size(x) for x in p.x) + size(p.j) + size(p.label) + size(p.issued)
        )

    for k, p in enumerate(model.short):
        loc["detector_only" if k < len(model.short) - model.visible else "short"] += point(p)
    loc["long"] = sum(point(p) for p in model.long)
    for z in pending:
        loc["in_flight"] += size(z) + size(z.j) + size(z.x) + sum(size(x) for x in z.x)
        loc["in_flight"] += size(z.answer) + sum(size(x) for x in z.answer)
    return loc


def tape_bytes(tape):
    """Same per-field convention as fields. This tape is offline service overhead."""
    size = sys.getsizeof
    total = size(tape)
    for s in tape:
        total += size(s) + sum(size(v) for v in s)
        total += sum(size(i) for i in s.slots)
        total += sum(size(z) + size(z[0]) + size(z[1]) for z in s.scores)
    return total


def bump(high, group, values):
    table = high.setdefault(group, {})
    for name, val in values.items():
        table[name] = max(table.get(name, 0), val)


def one(case, record, high, counts):
    name, kind, payload, stored, metrics, visits = record
    require(name == case.name, "wrong stream")
    raw = bytes.fromhex(payload)
    xs = case.x.tolist()
    history = deque()
    m = Memory(kind)
    signals = []
    high.setdefault("footprint", {})
    report = high["footprint"].setdefault(kind, {})
    profile = high.setdefault("learn_extra", {})
    by_tick = high.setdefault("joint", {})
    chosen = high.setdefault("at_peak", {})
    worst = 0

    def census(t, phase):
        parts = fields(m, history)
        for key, value in parts.items():
            report[key] = max(report.get(key, 0), value)
        size = sum(parts.values())
        if size > by_tick.get(kind, 0):
            by_tick[kind] = size
            chosen[kind] = dict(case=name, t=t, phase=phase, parts=parts)
        if kind == "Short":
            bump(
                high,
                "fixed_service",
                dict(short_payload=parts["short"], short_list=sys.getsizeof(m.short)),
            )

    for t, asked in enumerate(case.requested):
        offset = t * lab.WIDTH
        row = raw[offset : offset + lab.WIDTH]
        require((len(m.short), m.visible, len(m.long)) == tuple(row[5:8]), "state prefix")
        if str(t) in visits:
            require(visits[str(t)] == [p.j for p in m.long], "prototype age")
        if asked:
            history.append(Ticket(t, tuple(xs[t]), Proposal(*row[:5])))
        due = bool(history and history[0].j + 4 == t)
        require(due == bool(row[8]), "queue tick")
        # Include every change of the queue and each post-settlement holding.
        if t == 0 or asked or due:
            census(t, "before")
        if not due:
            continue
        ticket = history.popleft()
        require(ticket.j == t - 4, "source date")
        if t % 16 == 0 or row[10]:
            # Sample at fixed positions and at every trigger. Measure *increment*
            # during the update, including the newly retained result, not RSS.
            tracemalloc.start(1)
            label, s = m.learn(t, ticket, row[8] - 1)
            extra = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            worst = max(worst, extra)
            high["sampled"][kind] += 1
        else:
            label, s = m.learn(t, ticket, row[8] - 1)
        census(t, "after")
        require(label + 1 == row[9], "independently recovered label")
        if s is not None:
            signals.append(s)
    # Include the final settled bank even if the last payment arrived at 679.
    require(not history and len(m.short) + len(m.long) <= 24, "settlement")
    profile[kind] = max(profile.get(kind, 0), worst)
    if kind == "Short":
        # Only reconstruct a tape charge after all updates, from independently generated events.
        tape = tuple(signals)
        bump(high, "fixed_service", dict(tape=tape_bytes(tape), prebuilt_events=len(tape)))
    require(json.loads(json.dumps(signals)) == stored, "independent detection differs")
    require(m.g.replayed == metrics["replay"] and m.g.count == metrics["learn_dist"], "detection work")
    require(counts[m.g] == (248 if kind in ADAPT else 0), "detector calls")
    high["calls"][kind] += counts.pop(m.g, 0)
    if kind == "Dual":
        require(len(m.credit) == 24, "mature model scores")


def audit(folder, har):
    started = process_time()
    require(not tracemalloc.is_tracing(), "start in a clean process")
    cases = lab.inputs(har)
    closed = json.loads((folder / "closed.json").read_bytes())
    archive = folder / "traces.gz"
    require(
        closed["mode"] == "independent" and digest(archive) == closed["hashes"]["traces.gz"],
        "wrong raw run",
    )
    result = dict(
        platform=platform.python_implementation(),
        version=platform.python_version(),
        pointer=sys.getsizeof([None]) - sys.getsizeof([]),
        calls=Counter(),
        sampled=Counter(),
        scope="Field charges on recorded updates; transient increments at sampled arrivals only.",
        raw=digest(archive),
        checker=digest(Path(__file__)),
    )
    with gzip.open(archive, "rb") as f:
        for case in cases:
            records = [json.loads(f.readline()) for _ in ARMS]
            require(tuple(r[1] for r in records) == ARMS, "record order")
            with own_detector() as counters:
                for record in records:
                    one(case, record, result, counters)
                require(not counters, "unattributed detector calls")
        require(not f.read(1), "more records")
    result["seconds"] = round(process_time() - started, 3)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("independent", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = audit(args.independent, args.har)
    put(args.output, report)
    print(report["calls"], report["joint"], report["seconds"])
