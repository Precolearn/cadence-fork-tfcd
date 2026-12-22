"""Check every sample, batch, durable receipt and timer before summarizing."""

import argparse
import json
import lzma
from pathlib import Path

import agent_replay as replay
import edge_clock as job
import edge_reference
import numpy as np

from tfcd.artifacts import digest, write
from tfcd.journal import Record
from tfcd.trace import ensure

EACH = ("frame.xz", "received.xz", "output.xz", "edge.bin", "state.bin", "timing.json")
THRESHOLD = job.P


def load(p):
    return json.loads(p.read_bytes())


def dense(p, dtype):
    return np.frombuffer(lzma.decompress(p.read_bytes()), dtype=dtype)


def distribution(values):
    x = np.asarray(values, dtype="i8")
    if not len(x):
        return dict(n=0)
    h = np.sort(x)
    ensure(h[0] >= 0, "negative time")
    errors = x > THRESHOLD
    ends = np.flatnonzero(np.diff(np.r_[0, errors.astype("i1"), 0]))
    run = int(np.max(ends[1::2] - ends[::2], initial=0))
    return dict(
        n=len(x),
        total_ns=sum(map(int, x)),
        p=[int(h[(i * len(x) - 1) // 1000]) for i in (500, 950, 990, 999, 1000)],
        late=int(errors.sum()),
        longest=run,
    )


def delay_table(groups):
    return {k: distribution(v) for k, v in groups.items()}


def timeline(spans, arrivals, wall, valid, slots, quick):
    count = len(valid) * 25
    ensure(
        len(spans) == count + 1
        and len(arrivals) > 0
        and int(arrivals[-1]) <= wall
        and int(arrivals[0]) >= 0
        and np.all(np.diff(arrivals) >= 0),
        "invalid reply clock",
    )
    plan = (valid[:, None] * job.NS + np.arange(25) * job.P).ravel()
    plan = np.r_[plan, slots * job.NS]
    if quick:
        plan.fill(0)
    ensure(
        np.array_equal(spans["due"], plan)
        and np.all(spans["begin"] >= plan)
        and np.all(spans["local"] >= spans["begin"])
        and np.all(spans["written"] >= spans["local"])
        and np.all(spans["written"][:-1] <= spans["begin"][1:])
        and int(spans[-1]["written"]) <= wall
        and np.all((spans["size"] > 0) | (spans["local"] == spans["written"]))
        and (not quick or np.all(spans["waits"] == 0)),
        "invalid release timeline",
    )
    t = spans[:-1]
    return dict(
        release=t["begin"] - t["due"],
        frontend=t["local"] - t["begin"],
        completion=t["local"] - t["due"],
        return_time=t["written"] - t["due"],
        send=(spans["written"] - spans["local"])[spans["size"] > 0],
    )


def groups(payload, spans):
    # Decode lengths and positions directly from the reference, including
    # empty end packets, without using the host reader or its debounce state.
    ensure(payload[:8] == b"TFCDE001", "invalid magic")
    cursor = 8
    emitted = []
    records = 0
    sizes = np.zeros(len(spans), dtype="i8")
    while cursor < len(payload):
        cause, n = payload[cursor : cursor + 2]
        size = 40 + 13 * n
        records += n
        at = len(spans) - 1 if cause == 4 else records * 25 - 1
        ensure(0 <= at < len(spans) and not sizes[at], "release collision")
        sizes[at] = size
        emitted.extend([at] * n)
        cursor += size
    ensure(cursor == len(payload) and np.array_equal(sizes, spans["size"]), "wrong publication frame")
    return emitted


def replies(lines, arrivals, spans, emitted, offset, base, tags, quick):
    results = {
        k: []
        for k in (
            "all",
            "change",
            "first",
            "immediate",
            "held",
            "durable",
            "transport",
            "planned",
            "batch_processing",
            "practice",
        )
    }
    pending = []
    seconds = commits = 0
    expected_last = offset
    previous = None
    for row, ns in zip(lines[1:], arrivals, strict=True):
        ensure(row["physical_authority"] is False, "hardware is outside the trial")
        if "second" in row:
            index = seconds * 25 + 24
            send = emitted[seconds]
            seconds += 1
            due = int(spans[index]["due"])
            scheduled = int(spans[send]["due"])
            completed = int(spans[send]["local"])
            cursor = offset + seconds
            ensure(
                row["frame"] == index + 1
                and row["second"] == cursor
                and completed <= ns
                and index <= send
                and row["mask"] == int(tags[seconds - 1])
                and (quick or row["at_ns"] == base * job.NS + due),
                "observation linked to wrong release",
            )
            changed = row["confirmed"] is not None
            first = row["segment"]
            ensure(not (first and changed) and (index == send or not (first or changed)), "delayed event")
            delay = int(ns) - due
            pending.append((cursor, due))
            results["all"].append(delay)
            if changed:
                results["change"].append(delay)
            if first:
                results["first"].append(delay)
            results["immediate" if index == send else "held"].append(delay)
            results["planned"].append(scheduled - due)
            results["transport"].append(int(ns) - completed)
            if index == send or seconds == len(emitted):
                results["batch_processing"].append(int(ns) - scheduled)
            previous = scheduled
        if row["kind"] == "durable":
            ensure(
                pending and row["saved"] == pending[-1][0] and row["saved"] > expected_last,
                "wrong durable receipt",
            )
            results["durable"].extend(int(ns) - at for _, at in pending)
            expected_last = row["saved"]
            pending.clear()
            commits += 1
        if row["kind"] == "policy":
            ensure(
                previous is not None and row["saved"] == expected_last, "action before a durable update"
            )
            results["practice"].append(int(ns) - previous)
    ensure(
        not pending
        and seconds == len(emitted) == len(tags)
        and lines[-1]["kind"] == "end"
        and lines[-1]["saved"] == expected_last == offset + seconds
        and lines[-1]["commits"] == commits
        and lines[-1]["steps"] == len(results["practice"]),
        "missing final interval",
    )
    return results


def validate(stage, reference, folder, previous, seed, i, key, base, masks, values, total=None):
    timing = load(folder / "timing.json")
    begin, finish = timing["start"], timing["stop"]
    actual = finish[0] - begin[3]
    ensure(
        begin[0] <= begin[3] < finish[0] <= finish[3]
        and finish[1] >= begin[1]
        and all(
            isinstance(k, int) and k >= 0
            for k in (*begin, *finish, timing["host_cpu_ns"], timing["source_cpu_ns"])
        ),
        "invalid clocks",
    )
    quick = stage == "quick"
    valid = np.flatnonzero(masks != job.source.UNSEEN)
    expected, now, usage = edge_reference.generate(values, valid, base, seed)
    ensure(expected == (folder / "edge.bin").read_bytes(), "released frames differ")
    data = lzma.decompress((folder / "output.xz").read_bytes())
    rows = [json.loads(s) for s in data.splitlines()]
    current = Record.decode((folder / "state.bin").read_bytes())
    if step := job.trial.SWITCH.get(i):
        previous = replay._change(previous, step)
        ensure(previous.encode() == (folder / "changed.bin").read_bytes(), "wrong simulated change")
    else:
        ensure(not (folder / "changed.bin").exists(), "unexpected change")
    ensure(
        rows[0]["kind"] == "start"
        and rows[0]["sha256"] == previous.digest
        and rows[0]["saved"] == seed[1]
        and rows[-1]["sha256"] == current.digest
        and rows[-1]["frames"] == len(values) * 25
        and rows[-1]["saved"] == now[1],
        "different segment ends",
    )
    if stage != "pilot":
        base_folder = reference / key
        ensure(
            current.encode() == (base_folder / "state.bin").read_bytes()
            and data == lzma.decompress((base_folder / "output.xz").read_bytes()),
            "different answer or journal",
        )
        if step:
            ensure(previous.encode() == (base_folder / "changed.bin").read_bytes(), "different simulator")
    else:
        meta = {"valid": len(valid), "work": {"used": usage["additions"], "earlier": usage["early"]}}
        reconstructed, _ = replay.stream(
            previous, meta, base, masks, rows, "practice", [s for s in rows if "second" in s]
        )
        ensure(reconstructed == current, "different pilot")
    spans = dense(folder / "frame.xz", job.SPAN)
    arrivals = dense(folder / "received.xz", "<i8")
    source = timeline(spans, arrivals, actual, valid, len(masks), quick)
    emitted = groups(expected, spans)
    host = replies(rows, arrivals, spans, emitted, seed[1], base, masks[valid], quick)
    ensure(
        len(host["first"]) == usage["segments"]
        and len(host["change"]) == usage["changes"]
        and len(source["send"]) == usage["batches"],
        "different batch accounting",
    )
    if total is not None:
        for tag, valueset in {**source, **host}.items():
            total.setdefault(tag, []).append(valueset)
    return (
        current,
        now,
        dict(
            key=key,
            base=base,
            slots=len(masks),
            seconds=len(valid),
            frames=25 * len(valid),
            changes=usage["changes"],
            segments=usage["segments"],
            batches=usage["batches"],
            commits=rows[-1]["commits"],
            steps=rows[-1]["steps"],
            bytes=len(expected),
            start=previous.digest,
            end=current.digest,
            clock=timing,
            elapsed_ns=actual,
            waits=int(spans["waits"].sum()),
            files={k: digest(folder / k) for k in EACH},
            latency=delay_table({**source, **host}),
        ),
    )


def inspect(cache, out, stage, reference):
    plan = job.definition(cache, stage, reference)
    previous = job.initial(reference, stage)
    ensure(
        load(out / "plan.json") == plan and previous.encode() == (out / "initial.bin").read_bytes(),
        "different plan",
    )
    seed = (-1, 0, 255, 255)
    parts = []
    total = {}
    for i, key, base, tags, values in job.series(cache, stage):
        stamp = load(out / key / "accepted.json")
        index = stamp["attempt"]
        ensure(type(index) is int and index >= 1, "invalid trial index")
        path = out / key / f"run-{index}"
        previous, seed, s = validate(
            stage, reference, path, previous, seed, i, key, base, tags, values, total
        )
        ensure(stamp == dict(attempt=index, entry=s), "altered trial")
        parts.append(stamp)
    record = dict(plan=plan, parts=parts, end=previous.digest)
    ensure(record == load(out / "record.json"), "altered clock log")
    summary = delay_table({k: np.concatenate(parts) for k, parts in total.items()})
    for k, stat in summary.items():
        if stat["n"]:
            # Do not count consecutive late replies across process restarts.
            stat["longest"] = max(p["entry"]["latency"][k].get("longest", 0) for p in parts)
    return dict(**record, summary=summary)


def audit(doc, stage, prior, cache=None, out=None, reference=None):
    run = doc["plan"]
    parts = doc["parts"]
    metrics = doc["summary"]
    pilot = stage == "pilot"
    ensure(
        run["schema"] == job.FORMAT
        and run["stage"] == stage
        and run["files"] == job.files()
        and run["pace_ns"] == (0 if stage == "quick" else job.P)
        and [r["entry"]["key"] for r in parts] == run["sequence"] == list(job.CONFIG[stage])
        and doc["end"] == parts[-1]["entry"]["end"],
        "different clock study",
    )
    if not pilot:
        ensure(
            run["input"] == prior["input"]
            and run["prior"] == job.pages_eval.prediction.fingerprint(prior)
            and prior["method"] == "compact"
            and doc["end"] == prior["end"],
            "different storage reference",
        )
        for item, expected in zip(parts, prior["parts"], strict=True):
            s = item["entry"]
            ensure(
                s["end"] == expected["after"]
                and s["steps"] == expected["steps"]
                and s["commits"] == expected["commits"],
                "different learning path",
            )
    for k, v in metrics.items():
        detail = [part["entry"]["latency"][k] for part in parts]
        ensure(sum(x["n"] for x in detail) == v["n"], "wrong time count")
        if not v["n"]:
            continue
        ensure(
            v["n"] >= v["late"] >= v["longest"] >= 0
            and v["p"] == sorted(v["p"])
            and len(v["p"]) == 5
            and sum(x.get("late", 0) for x in detail) == v["late"]
            and sum(x.get("total_ns", 0) for x in detail) == v["total_ns"]
            and max(x.get("longest", 0) for x in detail) == v["longest"]
            and max(x.get("p", [0])[-1] for x in detail) == v["p"][-1],
            "inconsistent time totals",
        )
    n = 80 if pilot else 45464
    ensure(
        sum(p["entry"]["slots"] for p in parts) == (80 if pilot else 53032)
        and metrics["completion"]["n"] == metrics["release"]["n"] == 25 * n
        and metrics["all"]["n"] == metrics["durable"]["n"] == n
        and metrics["held"]["n"] + metrics["immediate"]["n"] == n
        and metrics["change"]["n"] == sum(r["entry"]["changes"] for r in parts)
        and metrics["practice"]["n"] == sum(r["entry"]["steps"] for r in parts)
        and metrics["all"]["total_ns"] <= metrics["durable"]["total_ns"]
        and (pilot or metrics["change"]["n"] == 4205),
        "missing measurements",
    )
    if out:
        ensure(inspect(cache, out, stage, reference) == doc, "raw event clock disagrees")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("stage", choices=tuple(job.CONFIG))
    p.add_argument("--reference", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    doc = inspect(a.cache, a.out, a.stage, a.reference)
    prior = load(a.reference / "report.json") if a.reference else None
    audit(doc, a.stage, prior)
    if a.output:
        write(a.output, doc)
    for name, row in doc["summary"].items():
        print(name, row)
