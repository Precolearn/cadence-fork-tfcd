"""A paced virtual sensor between the archived raw samples and the ordinary host.

Only input submission is observed on non-emitting samples. We cannot time
individual guest instructions using the host's monotonic clock.
"""

import argparse
import json
import lzma
import subprocess
import time
from pathlib import Path
from threading import Thread

import agent_replay as replay
import brief_clock as bc
import brief_reference
import edge_clock as batch
import edge_clock_audit as measure
import numpy as np
import serial_m4 as board

from tfcd import brief
from tfcd.artifacts import digest, write
from tfcd.imu import HEADER
from tfcd.journal import Record
from tfcd.pacing import NS, raw, release
from tfcd.trace import ensure

SCHEMA = "tfcd.serial.clock.v1"
SPAN = np.dtype(
    [
        ("due", "<i8"),
        ("begin", "<i8"),
        ("posted", "<i8"),
        ("local", "<i8"),
        ("written", "<i8"),
        ("size", "<u2"),
        ("waits", "<u4"),
    ]
)
AUX = ("frame.xz", "received.xz", "timing.json", "diagnostic.bin")


def files():
    return {**board.files(), **bc.files(), "tools/serial_clock.py": digest(Path(__file__))}


def definition(cache, stage, reference, target):
    p = batch.definition(cache, stage, reference)
    p.update(schema=SCHEMA, files=files(), elf=target["elf"], qemu=target["qemu"])
    return p


def stream(folder, home, buf, seed, stage, key, tags, n, firmware):
    ensure(buf[:8] == HEADER and len(buf) == n * 700 + 8, "unexpected input")
    frames = n * 25
    spans = np.zeros(frames + 1, dtype=SPAN)
    paced = stage != "quick"
    if paced:
        seconds = np.flatnonzero(tags != batch.source.UNSEEN)
        spans["due"][:-1] = np.repeat(seconds * NS, 25) + np.tile(np.arange(25) * batch.P, n)
        spans["due"][-1] = len(tags) * NS
    joined = bytearray(brief.MAGIC)
    lines = []
    received = []
    waits = []
    children = batch.children()
    cpu = time.process_time_ns()
    with board.virtual(firmware, folder / "qemu.log") as link:
        link.open(frames, seed)
        with subprocess.Popen(bc.receiver(home), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as host:
            try:
                host.stdin.write(brief.MAGIC)
                host.stdin.flush()
                first = host.stdout.readline()
                ensure(json.loads(first)["kind"] == "start", "bad receiving program")
                lines.append(first)
                reader = Thread(
                    target=batch.read_replies, args=(host.stdout, lines, received), daemon=True
                )
                reader.start()
                start = batch.stamps()
                when = start[3]
                for i in range(frames + 1):
                    last = i == frames
                    due = int(spans["due"][i])
                    waits.clear()
                    if paced:
                        release(when + due, log=waits)
                    pickup = raw()
                    offset = 8 + i * 28
                    link.put(board.STOP if last else buf[offset : offset + 28])
                    posted = raw()
                    finished = written = 0
                    size = 0
                    if last or i % 25 == 24:
                        data = link.record()
                        finished = raw()
                        ensure((data[:2] == b"\xff\xff") == last, "unexpected end of virtual stream")
                        size = len(data)
                        ensure(host.stdin.write(data) == size, "incomplete delivery")
                        host.stdin.flush()
                        written = raw() - when
                        finished -= when
                        joined.extend(data)
                    spans[i] = (due, pickup - when, posted - when, finished, written, size, len(waits))
                    if paced and ((i + 1) % 3000 == 0 or last):
                        print(
                            "beat",
                            key,
                            min(i + 1, frames),
                            frames,
                            raw() - when,
                            len(received),
                            flush=True,
                        )
                diag = link.take(board.DIAGNOSTIC.size)
                board.diagnostic(diag, link.bytes)
                host.stdin.close()
                ensure(host.wait(timeout=90) == 0, "host rejected packets")
                reader.join(timeout=20)
                ensure(not reader.is_alive() and len(lines) == len(received) + 1, "missing answers")
                stop = batch.stamps()
            except BaseException:
                if host.poll() is None:
                    host.kill()
                    host.wait(timeout=10)
                batch.save(folder, "interrupted.xz", spans.tobytes())
                (folder / "partial.bin").write_bytes(joined)
                raise
        host_cpu = batch.children() - children
    emulator_cpu = batch.children() - children - host_cpu
    write(
        folder / "timing.json",
        dict(
            start=start,
            stop=stop,
            source_cpu_ns=time.process_time_ns() - cpu,
            host_cpu_ns=host_cpu,
            emulator_cpu_ns=emulator_cpu,
        ),
    )
    batch.save(folder, "frame.xz", spans.tobytes())
    batch.save(folder, "received.xz", (np.asarray(received, dtype="<i8") - when).tobytes())
    batch.save(folder, "output.xz", b"".join(lines))
    (folder / "brief.bin").write_bytes(joined)
    (folder / "diagnostic.bin").write_bytes(diag)


def timeline(spans, arrivals, wall, valid, slots, seed, base, quick):
    plan = (valid[:, None] * NS + np.arange(25) * batch.P).ravel()
    plan = np.r_[plan, slots * NS]
    if quick:
        plan.fill(0)
    indices = np.arange(24, len(valid) * 25, 25)
    sizes = np.zeros(len(plan), dtype="u2")
    first = np.diff(np.r_[seed[0], (base + valid) * NS + 960_000_000]) != NS
    if seed[0] == -1:
        first[0] = True
    sizes[indices] = np.where(first, 14, 6)
    sizes[-1] = 19
    ensure(
        len(spans) == len(plan)
        and np.array_equal(spans["size"], sizes)
        and np.array_equal(spans["due"], plan),
        "unexpected sample timing or UART emission",
    )
    emitted = spans[sizes > 0]
    silent = spans[sizes == 0]
    last = np.where(sizes > 0, spans["written"], spans["posted"])
    ensure(
        np.all(spans["begin"] >= plan)
        and np.all(spans["posted"] >= spans["begin"])
        and np.all(spans["begin"][1:] >= last[:-1])
        and (not quick or not spans["waits"].any()),
        "sample release order",
    )
    ensure(
        len(arrivals)
        and arrivals[0] >= 0
        and arrivals[-1] <= wall
        and np.all(np.diff(arrivals) >= 0)
        and last[-1] <= wall
        and not silent["local"].any()
        and not silent["written"].any()
        and np.all(emitted["local"] >= emitted["posted"])
        and np.all(emitted["written"] >= emitted["local"]),
        "unobservable or reordered replies",
    )
    check = spans[indices]
    return indices, dict(
        release=spans["begin"][:-1] - plan[:-1],
        post=spans["posted"][:-1] - plan[:-1],
        uart=check["local"] - check["due"],
        turnaround=check["local"] - check["posted"],
        send=emitted["written"] - emitted["local"],
    )


def inspect(folder, stage, prior, seed, part, total):
    i, key, base, tags, values = part
    if op := batch.trial.SWITCH.get(i):
        prior = replay._change(prior, op)
        ensure(prior.encode() == (folder / "changed.bin").read_bytes(), "unexpected rewire")
    else:
        ensure(not (folder / "changed.bin").exists(), "extra rewire")
    valid = np.flatnonzero(tags != batch.source.UNSEEN)
    packet, final, work = brief_reference.generate(values, valid, base, seed)
    ensure(packet == (folder / "brief.bin").read_bytes(), "different ARM output")
    frames = 25 * len(valid)
    evidence = board.diagnostic((folder / "diagnostic.bin").read_bytes(), frames * 28 + 38)
    state = Record.decode((folder / "state.bin").read_bytes())
    messages = lzma.decompress((folder / "output.xz").read_bytes())
    rows = [json.loads(line) for line in messages.splitlines()]
    last = rows[-1]
    ensure(
        rows[0]["kind"] == "start"
        and rows[0]["sha256"] == prior.digest
        and rows[0]["saved"] == seed[1]
        and last["kind"] == "end"
        and last["sha256"] == state.digest
        and last["saved"] == final[1]
        and last["frames"] == frames
        and last["additions"] == work["additions"]
        and last["early"] == work["early"],
        "different host session",
    )
    stats = measure.load(folder / "timing.json")
    start, stop = stats["start"], stats["stop"]
    wall = stop[0] - start[3]
    ensure(
        start[0] <= start[3] < stop[0] <= stop[3]
        and stop[1] >= start[1]
        and all(stats[k] > 0 for k in ("source_cpu_ns", "emulator_cpu_ns", "host_cpu_ns")),
        "wrong clocks",
    )
    spans = measure.dense(folder / "frame.xz", SPAN)
    arrivals = measure.dense(folder / "received.xz", "<i8")
    indices, metrics = timeline(spans, arrivals, wall, valid, len(tags), seed, base, stage == "quick")
    host = measure.replies(
        rows, arrivals, spans, indices.tolist(), seed[1], base, tags[valid], stage == "quick"
    )
    ensure(
        len(host["change"]) == work["changes"]
        and len(host["first"]) == work["segments"]
        and not host["held"],
        "wrong event classes",
    )
    metrics.update({k: host[k] for k in ("all", "durable", "first", "change", "transport", "practice")})
    for name, group in metrics.items():
        total.setdefault(name, []).append(group)
    names = bc.OUTPUTS + AUX
    entry = dict(
        key=key,
        base=base,
        slots=len(tags),
        seconds=len(valid),
        frames=frames,
        batches=len(valid) + 1,
        bytes=len(packet),
        steps=last["steps"],
        commits=last["commits"],
        start=prior.digest,
        end=state.digest,
        files={p: digest(folder / p) for p in names},
        clock=stats,
        device=evidence,
        elapsed_ns=wall,
        waits=int(spans["waits"].sum()),
        latency=measure.delay_table(metrics),
        **work,
    )
    return state, final, entry


def run(cache, out, stage, ref, target, *, firmware=None, resume=False, check=False):
    plan = definition(cache, stage, ref, target)
    prior = batch.initial(ref, stage)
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
    seed = board.START
    total = {}
    parts = []
    for part in batch.series(cache, stage):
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
            ensure(firmware is not None and digest(firmware) == target["elf"], "different firmware")
            stream(folder, home, buf, seed, stage, key, tags, len(values), firmware)
            saved, seen = batch.read_packet(home)
            (folder / "state.bin").write_bytes(saved.encode())
        prior, seed, entry = inspect(folder, stage, prior, seed, part, total)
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


def audit(doc, stage, target, reference, cache=None, out=None, ref=None):
    board.audit(target)
    plan = doc["plan"]
    entries = [item["entry"] for item in doc["parts"]]
    ensure(
        stage in batch.CONFIG
        and plan["schema"] == SCHEMA
        and plan["stage"] == stage
        and plan["files"] == files()
        and plan["elf"] == target["elf"]
        and plan["qemu"] == target["qemu"]
        and plan["sequence"] == [e["key"] for e in entries] == list(batch.CONFIG[stage])
        and plan["pace_ns"] == (0 if stage == "quick" else batch.P),
        "wrong firmware or schedule",
    )
    ensure(
        reference["plan"]["stage"] == ("pilot" if stage == "pilot" else "quick")
        and all(plan[k] == reference["plan"][k] for k in ("input", "sequence", "prior"))
        and doc["end"] == reference["end"] == entries[-1]["end"],
        "different native reference",
    )
    bc.agree(doc, reference)
    totals = doc["summary"]
    n = sum(e["seconds"] for e in entries)
    expected = dict(
        release=n * 25,
        post=n * 25,
        uart=n,
        turnaround=n,
        send=n + len(entries),
        all=n,
        durable=n,
        change=sum(e["changes"] for e in entries),
        first=sum(e["segments"] for e in entries),
        practice=sum(e["steps"] for e in entries),
        transport=n,
    )
    ensure(
        totals.keys() == expected.keys() and n == (80 if stage == "pilot" else 45464),
        "unexpected population",
    )
    for e in entries:
        d = e["device"]
        ensure(
            d["input"] == e["frames"] * 28 + 38
            and d["status"] == 0
            and d["requests"] > 0
            and d["device"] == target["checks"]["recording"]["device"]
            and 0 < d["device"] < d["stack"] < 16384
            and e["elapsed_ns"] > 0
            and (stage == "quick") == (e["waits"] == 0),
            "missing virtual serial data",
        )
        ensure(
            e["latency"]["uart"]["total_ns"]
            <= e["latency"]["all"]["total_ns"]
            <= e["latency"]["durable"]["total_ns"]
            and e["latency"]["all"]["total_ns"]
            == e["latency"]["uart"]["total_ns"] + e["latency"]["transport"]["total_ns"],
            "inconsistent response accounting",
        )
    for k, v in totals.items():
        groups = [e["latency"][k] for e in entries]
        ensure(v["n"] == expected[k] == sum(g["n"] for g in groups), "inconsistent sample count")
        if v["n"]:
            ensure(
                v["p"] == sorted(v["p"])
                and len(v["p"]) == 5
                and max(g.get("p", [0])[-1] for g in groups) == v["p"][-1]
                and sum(g.get("total_ns", 0) for g in groups) == v["total_ns"]
                and sum(g.get("late", 0) for g in groups) == v["late"]
                and max(g.get("longest", 0) for g in groups) == v["longest"]
                and 0 <= v["longest"] <= v["late"] <= v["n"],
                "inconsistent clock data",
            )
    if out:
        ensure(
            measure.load(out / "report.json") == doc == run(cache, out, stage, ref, target, check=True),
            "changed serial archive",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="folder containing input and pages-compact-1")
    p.add_argument("board", type=Path)
    p.add_argument("native", type=Path, help="native brief report (pilot for pilot, quick otherwise)")
    p.add_argument("out", type=Path)
    p.add_argument("stage", choices=tuple(batch.CONFIG))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    target = measure.load(args.board / "report.json")
    board.audit(target, args.board)
    ensure(
        subprocess.check_output(["qemu-system-arm", "--version"]).decode().splitlines()[0]
        == target["qemu"],
        "wrong emulator",
    )
    cache = args.root / "input"
    ref = args.root / "pages-compact-1"
    record = run(
        cache, args.out, args.stage, ref, target, firmware=args.board / "board.elf", resume=args.resume
    )
    audit(record, args.stage, target, measure.load(args.native))
    write(args.out / "report.json", record)
    print("verified", args.stage, record["end"], flush=True)


if __name__ == "__main__":
    main()
