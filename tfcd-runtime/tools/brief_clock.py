"""Fixed schedule with external per-second receiver and independent wire audit."""

from __future__ import annotations

import argparse
import json
import lzma
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread

import agent_replay as replay
import brief_reference
import edge_clock as batch
import edge_clock_audit as measure
import numpy as np

from tfcd import brief, edge
from tfcd.artifacts import digest, write
from tfcd.intervals import Debounce
from tfcd.journal import Record
from tfcd.pacing import NS, raw, release
from tfcd.trace import ensure

SCHEMA = "tfcd.brief.clock.v1"
START = (-1, 0, 255, 255)
STAGES = ("pilot", "quick", "adapter", "full")
OUTPUTS = ("brief.bin", "state.bin", "output.xz")
TIMES = ("frame.xz", "received.xz", "timing.json")


def files():
    paths = (
        "research/BRIEF_PROTOCOL.md",
        "brief/Cargo.toml",
        "brief/shared/Cargo.toml",
        "brief/Cargo.lock",
        "brief/emit.c",
        "brief/tfcd_brief.h",
        "brief/src/lib.rs",
        "brief/src/device.rs",
        "brief/smoke.c",
        "tools/brief_clock.py",
        "tools/brief_reference.py",
        "tools/brief_offline.py",
        "tools/check_brief.sh",
        "tools/edge_clock_audit.py",
        "src/tfcd/brief.py",
        "src/tfcd/brief_cli.py",
        "src/tfcd/brief_receiver.py",
        "src/tfcd/home.py",
        "tests/test_brief.py",
    )
    return {**batch.files(), **{p: digest(batch.source.ROOT / p) for p in paths}}


def actual_stage(stage):
    return "quick" if stage == "adapter" else stage


def definition(sources, stage, ref):
    d = batch.definition(sources, actual_stage(stage), ref)
    d.update(schema=SCHEMA, stage=stage, files=files())
    return d


def origin(seed):
    t, n, a, b = seed
    return edge.Position(t, n, Debounce(None if a == 255 else a, None if b == 255 else b))


def receiver(home):
    return [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("brief_offline.py")),
        "receive",
        "--store",
        str(home),
        "--practice",
        str(batch.trial.PRACTICE),
    ]


def adapter(folder, home, buf, seed):
    """Exercise the standalone native sender without adding synthetic timings."""
    result = subprocess.run(
        [brief.executable(), origin(seed).token()],
        input=buf,
        stdout=subprocess.PIPE,
        timeout=100,
        check=True,
    )
    (folder / "brief.bin").write_bytes(result.stdout)
    host = subprocess.run(
        receiver(home), input=result.stdout, stdout=subprocess.PIPE, check=True, timeout=300
    )
    batch.save(folder, "output.xz", host.stdout)


def timed(folder, home, buf, seed, stage, key, tags, n):
    """Do not make the future input file available to the receiver via the pipe."""
    valid = np.flatnonzero(tags != batch.source.UNSEEN)
    ensure(len(valid) == n and len(buf) == n * 700 + 8, "source dimensions")
    device = brief.Encoder(origin(seed))
    frames = n * 25
    spans = np.zeros(frames + 1, dtype=batch.SPAN)
    measured = stage != "quick"
    if measured:
        spans["due"][:-1] = np.repeat(valid * NS, 25) + np.tile(np.arange(25) * batch.P, n)
        spans["due"][-1] = len(tags) * NS
    wire = bytearray(brief.MAGIC)
    received = []
    lines = []
    sleeps = []
    children = batch.children()
    cpu = time.process_time_ns()
    with subprocess.Popen(receiver(home), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as host:
        try:
            host.stdin.write(brief.MAGIC)
            host.stdin.flush()
            message = host.stdout.readline()
            ensure(json.loads(message)["kind"] == "start", "receiver handshake")
            lines.append(message)
            reader = Thread(target=batch.read_replies, args=(host.stdout, lines, received), daemon=True)
            reader.start()
            start = batch.stamps()
            when = start[3]
            offset = 8
            for i in range(frames + 1):
                due = int(spans["due"][i])
                sleeps.clear()
                if measured:
                    release(when + due, log=sleeps)
                pickup = raw()
                data = device.next(buf[offset : offset + 28] if i < frames else None)
                complete = raw()
                written = complete
                if data:
                    ensure(host.stdin.write(data) == len(data), "partial send")
                    host.stdin.flush()
                    if i == frames:
                        host.stdin.close()
                    written = raw()
                    wire.extend(data)
                spans[i] = (due, pickup - when, complete - when, written - when, len(data), len(sleeps))
                offset += 28
                if measured and ((i + 1) % 3000 == 0 or i == frames):
                    print(
                        "beat", key, min(i + 1, frames), frames, raw() - when, len(received), flush=True
                    )
            ensure(host.wait(timeout=90) == 0, "receiver stopped")
            reader.join(timeout=20)
            ensure(not reader.is_alive() and len(lines) == len(received) + 1, "incomplete receipts")
            stop = batch.stamps()
        except BaseException:
            if host.poll() is None:
                host.kill()
                host.wait(timeout=10)
            batch.save(folder, "interrupted.xz", spans.tobytes())
            raise
    stats = dict(
        start=start,
        stop=stop,
        source_cpu_ns=time.process_time_ns() - cpu,
        host_cpu_ns=batch.children() - children,
        state_bytes=device.bytes,
    )
    write(folder / "timing.json", stats)
    batch.save(folder, "frame.xz", spans.tobytes())
    batch.save(folder, "received.xz", (np.asarray(received, dtype="<i8") - when).tobytes())
    batch.save(folder, "output.xz", b"".join(lines))
    (folder / "brief.bin").write_bytes(wire)


def latency(folder, stage, tags, valid, rows, seed, base, total):
    stats = measure.load(folder / "timing.json")
    start, stop = stats["start"], stats["stop"]
    wall = stop[0] - start[3]
    ensure(
        start[0] <= start[3] < stop[0] <= stop[3]
        and stop[1] >= start[1]
        and 0 < stats["state_bytes"] <= 160
        and stats["host_cpu_ns"] >= 0
        and stats["source_cpu_ns"] >= 0,
        "clocks",
    )
    spans = measure.dense(folder / "frame.xz", batch.SPAN)
    arrivals = measure.dense(folder / "received.xz", "<i8")
    quick = stage == "quick"
    source = measure.timeline(spans, arrivals, wall, valid, len(tags), quick)
    indices = np.arange(24, len(valid) * 25, 25)
    sizes = np.zeros(len(spans), dtype="u2")
    first = np.diff(np.r_[seed[0], (base + valid) * NS + 960_000_000]) != NS
    if seed[0] == -1:
        first[0] = True
    sizes[indices] = np.where(first, 14, 6)
    sizes[-1] = 19
    ensure(np.array_equal(spans["size"], sizes), "late, omitted or premature delivery")
    host = measure.replies(rows, arrivals, spans, indices.tolist(), seed[1], base, tags[valid], quick)
    all_values = {**source, **host}
    for key, vector in all_values.items():
        total.setdefault(key, []).append(vector)
    return dict(
        clock=stats,
        elapsed_ns=wall,
        waits=int(spans["waits"].sum()),
        latency=measure.delay_table(all_values),
    )


def inspect(folder, stage, ref, previous, seed, part, total):
    i, key, base, tags, values = part
    if step := batch.trial.SWITCH.get(i):
        previous = replay._change(previous, step)
        ensure(previous.encode() == (folder / "changed.bin").read_bytes(), "unverified simulated change")
    else:
        ensure(not (folder / "changed.bin").exists(), "unexpected simulated change")
    valid = np.flatnonzero(tags != batch.source.UNSEEN)
    expected, final, counters = brief_reference.generate(values, valid, base, seed)
    ensure(expected == (folder / "brief.bin").read_bytes(), "brief encoding disagrees")
    current = Record.decode((folder / "state.bin").read_bytes())
    output = lzma.decompress((folder / "output.xz").read_bytes())
    rows = [json.loads(x) for x in output.splitlines()]
    sec = [x for x in rows if "second" in x]
    last = rows[-1]
    ensure(
        rows[0]["kind"] == "start"
        and rows[0]["sha256"] == previous.digest
        and rows[0]["saved"] == seed[1]
        and last["kind"] == "end"
        and last["sha256"] == current.digest
        and last["frames"] == len(valid) * 25
        and last["saved"] == final[1]
        and last["additions"] == counters["additions"]
        and last["early"] == counters["early"]
        and len(sec) == len(valid)
        and sum(x["confirmed"] is not None for x in sec) == counters["changes"]
        and sum(x["segment"] for x in sec) == counters["segments"],
        "different observations",
    )
    if stage == "pilot":
        meta = {
            "valid": len(valid),
            "work": {"used": counters["additions"], "earlier": counters["early"]},
        }
        actual, _ = replay.stream(previous, meta, base, tags, rows, "practice", sec)
        ensure(actual == current, "pilot state")
    else:
        old = ref / key
        ensure(
            (old / "state.bin").read_bytes() == current.encode()
            and lzma.decompress((old / "output.xz").read_bytes()) == output,
            "different prediction, policy or state",
        )
        if step:
            ensure((old / "changed.bin").read_bytes() == previous.encode(), "changed wiring")
    names = OUTPUTS
    timing = {}
    if stage != "adapter":
        names += TIMES
        timing = latency(folder, stage, tags, valid, rows, seed, base, total)
    return (
        current,
        final,
        dict(
            key=key,
            base=base,
            slots=len(tags),
            seconds=len(valid),
            frames=25 * len(valid),
            batches=len(valid) + 1,
            bytes=len(expected),
            steps=last["steps"],
            commits=last["commits"],
            start=previous.digest,
            end=current.digest,
            files={n: digest(folder / n) for n in names},
            **timing,
            **counters,
        ),
    )


def run(cache, out, stage, ref, *, resume=False, check=False):
    plan = definition(cache, stage, ref)
    prior = batch.initial(ref, actual_stage(stage))
    if check or resume:
        ensure(
            (check or not (out / "report.json").exists())
            and measure.load(out / "plan.json") == plan
            and (out / "initial.bin").read_bytes() == prior.encode(),
            "different run parameters",
        )
    else:
        out.mkdir(mode=0o700)
        write(out / "plan.json", plan)
        (out / "initial.bin").write_bytes(prior.encode())
    seed = START
    total = {}
    parts = []
    for part in batch.series(cache, actual_stage(stage)):
        i, key, base, tags, values = part
        person = out / key
        marker = person / "accepted.json"
        ready = marker.exists()
        if check or ready:
            record = measure.load(marker)
            attempt = record["attempt"]
            ensure(type(attempt) is int and attempt >= 1, "bad attempt")
            folder = person / f"run-{attempt}"
        else:
            person.mkdir(mode=0o700, exist_ok=resume)
            attempt = 1
            while (person / f"run-{attempt}").exists():
                attempt += 1
            folder = person / f"run-{attempt}"
            folder.mkdir(mode=0o700)
            home = batch.make_private(folder, prior)
            if op := batch.trial.SWITCH.get(i):
                (folder / "changed.bin").write_bytes(batch.trial.procedure(home, op).encode())
            ensure(batch.read_packet(home)[1] == seed, "different starting cursor")
            buf = batch.trial.independent(values, base, tags)
            print("start", key, attempt, len(tags), len(values), time.time_ns(), flush=True)
            if stage == "adapter":
                adapter(folder, home, buf, seed)
            else:
                timed(folder, home, buf, seed, stage, key, tags, len(values))
            saved, seen = batch.read_packet(home)
            (folder / "state.bin").write_bytes(saved.encode())
        prior, seed, entry = inspect(folder, stage, ref, prior, seed, part, total)
        item = dict(attempt=attempt, entry=entry)
        if check or ready:
            ensure(item == record, "altered measurement")
        else:
            ensure(saved == prior and seen == seed, "wrong ending cursor")
            write(marker, item)
            print("done", key, entry["bytes"], entry["end"], time.time_ns(), flush=True)
        parts.append(item)
    summary = measure.delay_table({k: np.concatenate(groups) for k, groups in total.items()})
    for k, v in summary.items():
        if v["n"]:
            v["longest"] = max(p["entry"]["latency"][k].get("longest", 0) for p in parts)
    return dict(plan=plan, parts=parts, end=prior.digest, summary=summary)


def audit(doc, stage, prior, cache=None, out=None, ref=None):
    spec = doc["plan"]
    pilot = stage == "pilot"
    entries = [item["entry"] for item in doc["parts"]]
    metrics = doc["summary"]
    ensure(
        stage in STAGES
        and spec["schema"] == SCHEMA
        and spec["stage"] == stage
        and spec["files"] == files()
        and spec["sequence"] == [e["key"] for e in entries] == list(batch.CONFIG[actual_stage(stage)])
        and spec["pace_ns"] == (0 if stage in ("quick", "adapter") else batch.P)
        and doc["end"] == entries[-1]["end"],
        "wrong brief record",
    )
    if not pilot:
        ensure(
            spec["input"] == prior["input"]
            and spec["prior"] == batch.pages_eval.prediction.fingerprint(prior)
            and prior["method"] == "compact"
            and prior["end"] == doc["end"],
            "wrong reference",
        )
        for e, p in zip(entries, prior["parts"], strict=True):
            ensure(
                e["end"] == p["after"] and e["steps"] == p["steps"] and e["commits"] == p["commits"],
                "learning state",
            )
    n = 80 if pilot else 45464
    ensure(
        sum(e["seconds"] for e in entries) == n
        and sum(e["slots"] for e in entries) == (80 if pilot else 53032)
        and sum(e["changes"] for e in entries) == (10 if pilot else 4205)
        and sum(e["segments"] for e in entries) == (2 if pilot else 3001),
        "wrong population",
    )
    for e in entries:
        ensure(
            e["frames"] == e["seconds"] * 25
            and e["batches"] == e["seconds"] + 1
            and e["segments"] == e["absolute"] == e["seconds"] - e["short"]
            and e["bytes"] == 27 + 6 * e["short"] + 14 * e["absolute"],
            "wire layout",
        )
    if stage == "adapter":
        ensure(not metrics and not any("latency" in e for e in entries), "unmeasured time")
    else:
        ensure(
            metrics["immediate"] == metrics["all"]
            and metrics["held"] == dict(n=0)
            and metrics["all"]["n"] == metrics["durable"]["n"] == n
            and metrics["planned"]["total_ns"] == 0
            and metrics["all"]["total_ns"] <= metrics["durable"]["total_ns"]
            and metrics["release"]["n"] == metrics["completion"]["n"] == 25 * n
            and metrics["send"]["n"] == n + len(entries)
            and metrics["batch_processing"] == metrics["all"]
            and metrics["first"]["n"] == sum(e["segments"] for e in entries)
            and metrics["change"]["n"] == sum(e["changes"] for e in entries)
            and metrics["practice"]["n"] == sum(e["steps"] for e in entries),
            "missing clock data",
        )
        for k, v in metrics.items():
            detail = [item["latency"][k] for item in entries]
            ensure(sum(e["n"] for e in detail) == v["n"], "wrong group size")
            if v["n"]:
                ensure(
                    sum(e.get("total_ns", 0) for e in detail) == v["total_ns"]
                    and sum(e.get("late", 0) for e in detail) == v["late"]
                    and max(e.get("longest", 0) for e in detail) == v["longest"]
                    and 0 <= v["longest"] <= v["late"] <= v["n"]
                    and v["p"] == sorted(v["p"])
                    and len(v["p"]) == 5
                    and max(e.get("p", [0])[-1] for e in detail) == v["p"][-1],
                    "inconsistent distributions",
                )
    if out is not None:
        ensure(
            measure.load(out / "report.json") == doc == run(cache, out, stage, ref, check=True),
            "clock replay disagrees",
        )


def agree(first, second):
    fields = (
        "key",
        "start",
        "end",
        "frames",
        "seconds",
        "changes",
        "segments",
        "batches",
        "steps",
        "bytes",
        "commits",
        "additions",
        "early",
    )
    for a, b in zip(first["parts"], second["parts"], strict=True):
        x, y = a["entry"], b["entry"]
        ensure(
            all(x[k] == y[k] for k in fields) and all(x["files"][k] == y["files"][k] for k in OUTPUTS),
            "different content on replay",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    folder = args.root / "input"
    reference = args.root / "pages-compact-1"
    record = run(folder, args.out, args.stage, reference, resume=args.resume)
    audit(record, args.stage, measure.load(reference / "report.json"))
    write(args.out / "report.json", record)
    print("verified", args.stage, record["end"], flush=True)
