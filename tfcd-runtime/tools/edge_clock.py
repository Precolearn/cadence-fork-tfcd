"""Paced local frontend with a separate, unmodified host command and a reply reader."""

import argparse
import ctypes as ct
import json
import lzma
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread

import agent_stream as trial
import listen_clock as clock
import listen_source as source
import numpy as np
import pages_eval

from tfcd import edge
from tfcd.artifacts import HOME, digest, write
from tfcd.journal import journal
from tfcd.lab import Lab
from tfcd.pacing import NS, raw, release
from tfcd.trace import ensure

FORMAT = "tfcd.edge.clock.v1"
CONFIG = {"pilot": clock.CONFIG["pilot"], "quick": source.ORDER, "full": source.ORDER}
P = 40_000_000
WIDTH = 28
SPAN = np.dtype(
    [
        ("due", "<i8"),
        ("begin", "<i8"),
        ("local", "<i8"),
        ("written", "<i8"),
        ("size", "<u2"),
        ("waits", "<u4"),
    ]
)


def files():
    names = (
        "research/EDGE_CLOCK_PROTOCOL.md",
        "tools/edge_clock.py",
        "tools/edge_clock_audit.py",
        "tools/edge_clock_run.sh",
        "tools/edge_offline.py",
        "tools/edge_reference.py",
        "src/tfcd/edge.py",
        "src/tfcd/pacing.py",
        "src/tfcd/monitor.py",
        "edge/tfcd_edge.h",
        "edge/src/device.rs",
        "edge/src/lib.rs",
    )
    return {**pages_eval.files(), **{path: digest(source.ROOT / path) for path in names}}


class Device:
    """Exactly the fixed C ABI, with RAM and output buffers allocated once."""

    def __init__(self, seed):
        edge.executable()
        lib = ct.CDLL(str(HOME / "libtfcd_edge.so"))
        lib.tfcd_edge_abi.restype = ct.c_uint64
        lib.tfcd_edge_size.restype = ct.c_size_t
        self.memory = (ct.c_uint64 * 48)()
        self.out = (ct.c_ubyte * 196)()
        self.push = lib.tfcd_edge_push
        self.push.restype = ct.c_int32
        self.push.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
        lib.tfcd_edge_init.restype = ct.c_int32
        lib.tfcd_edge_init.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.c_int64,
            ct.c_uint64,
            ct.c_uint8,
            ct.c_uint8,
        ]
        ensure(
            lib.tfcd_edge_abi() == 0x5446434445000001
            and 0 < lib.tfcd_edge_size() <= ct.sizeof(self.memory),
            "different sensor ABI",
        )
        ensure(lib.tfcd_edge_init(self.memory, ct.sizeof(self.memory), *seed) == 0, "sensor init")

    def next(self, data):
        size = self.push(self.memory, data, len(data) if data else 0, self.out, 196)
        if not 0 <= size <= 196:
            raise ValueError("sensor rejected the frame")
        return bytes(self.out[:size]) if size else b""


def stamps():
    return [raw(), time.monotonic_ns(), time.time_ns(), raw()]


def children():
    x = resource.getrusage(resource.RUSAGE_CHILDREN)
    return int((x.ru_utime + x.ru_stime) * NS)


def read_replies(pipe, lines, received):
    while packet := pipe.readline():
        received.append(raw())
        lines.append(packet)


def save(folder, name, data):
    with lzma.open(folder / name, "xb", preset=0) as f:
        f.write(data)


def segment(folder, home, base, masks, values, stage, seed, key):
    # The host is never given any future data. The two clocks below are the
    # same CLOCK_MONOTONIC_RAW of the producer, sampled in different threads.
    device = Device(seed)
    stream = trial.independent(values, base, masks)[8:]
    slots = len(masks)
    count = len(values) * 25
    spans = np.zeros(count + 1, dtype=SPAN)
    valid = np.flatnonzero(masks != source.UNSEEN)
    ensure(count > 0 and len(valid) == len(values), "wrong input block")
    spans["due"][:-1] = np.repeat(valid * NS, 25) + np.tile(np.arange(25) * P, len(values))
    spans["due"][-1] = slots * NS
    if stage == "quick":
        spans["due"] = 0
    output = bytearray(edge.MAGIC)
    lines = []
    received = []
    measured = stage != "quick"
    waits = []
    job = [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("edge_offline.py")),
        "--store",
        str(home),
        "--pipe",
        "edge",
        "--practice",
        str(trial.PRACTICE),
    ]
    old = children()
    start_cpu = time.process_time_ns()
    with subprocess.Popen(job, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as host:
        try:
            host.stdin.write(edge.MAGIC)
            host.stdin.flush()
            welcome = host.stdout.readline()
            ensure(json.loads(welcome)["kind"] == "start", "expected receiver")
            lines.append(welcome)
            reader = Thread(target=read_replies, args=(host.stdout, lines, received), daemon=True)
            reader.start()
            marker = stamps()
            origin = marker[-1]
            cursor = 0
            for frame in range(count + 1):
                due = int(spans["due"][frame])
                waits.clear()
                if measured:
                    release(origin + due, log=waits)
                seen = raw()
                packet = device.next(stream[cursor : cursor + WIDTH] if frame < count else None)
                local = raw()
                if packet:
                    ensure(host.stdin.write(packet) == len(packet), "short sensor write")
                    host.stdin.flush()
                    if frame == count:
                        host.stdin.close()
                    written = raw()
                    output.extend(packet)
                else:
                    written = local
                spans[frame] = (
                    due,
                    seen - origin,
                    local - origin,
                    written - origin,
                    len(packet),
                    len(waits),
                )
                cursor += WIDTH
                if measured and ((frame + 1) % 3000 == 0 or frame == count):
                    print(
                        "beat",
                        key,
                        min(frame + 1, count),
                        count,
                        raw() - origin,
                        len(received),
                        flush=True,
                    )
            ensure(host.wait(timeout=90) == 0, "nonzero receiver exit")
            reader.join(timeout=20)
            ensure(not reader.is_alive() and len(lines) == len(received) + 1, "incomplete replies")
            finish = stamps()
        except BaseException:
            if host.poll() is None:
                host.kill()
                host.wait(timeout=10)
            save(folder, "interrupted.xz", spans.tobytes())
            raise
    stats = dict(
        start=marker,
        stop=finish,
        host_cpu_ns=children() - old,
        source_cpu_ns=time.process_time_ns() - start_cpu,
    )
    save(folder, "frame.xz", spans.tobytes())
    save(folder, "received.xz", (np.asarray(received, dtype="<i8") - origin).tobytes())
    save(folder, "output.xz", b"".join(lines))
    (folder / "edge.bin").write_bytes(output)
    return stats


def series(cache, stage):
    catalog = source.source(cache)
    for i, key in enumerate(CONFIG[stage]):
        base, slots = clock.config_for("pilot" if stage == "pilot" else "first", catalog, key)
        tags, values = source.read(cache, key, catalog["people"][key], verify=True)
        subset = tags[:slots]
        yield i, key, base, subset, values[: np.count_nonzero(subset != source.UNSEEN)]


def definition(cache, stage, reference):
    return dict(
        schema=FORMAT,
        files=files(),
        stage=stage,
        sequence=list(CONFIG[stage]),
        pace_ns=0 if stage == "quick" else P,
        input=digest(cache / "input.json"),
        prior=pages_eval.prediction.fingerprint(json.loads((reference / "report.json").read_bytes()))
        if stage != "pilot"
        else None,
    )


def initial(reference, stage):
    start = pages_eval.begin("compact")
    if stage != "pilot":
        ensure(start.encode() == (reference / "initial.bin").read_bytes(), "different starting journal")
    return start


def read_packet(home):
    with journal(home) as owner:
        lab = Lab(owner, 200)
        ensure(lab.mind.pack() == owner.current.data, "noncanonical memory")
        return owner.current, tuple(map(int, edge.position(lab).token().split(":")))


def make_private(folder, previous):
    # A new isolated copy of the exact committed state for this subject.
    home = folder / "private"
    home.mkdir(mode=0o700)
    fd = os.open(home / "state", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(previous.encode())
        file.flush()
        os.fsync(file.fileno())
    return home


def run(cache, out, stage, reference, *, resume=False):
    from edge_clock_audit import validate

    plan = definition(cache, stage, reference)
    previous = initial(reference, stage)
    if resume:
        ensure(
            out.is_dir()
            and not (out / "record.json").exists()
            and plan == json.loads((out / "plan.json").read_bytes())
            and previous.encode() == (out / "initial.bin").read_bytes(),
            "unverified interrupted run",
        )
    else:
        out.mkdir(mode=0o700)
        write(out / "plan.json", plan)
        (out / "initial.bin").write_bytes(previous.encode())
    completed = []
    seed = (-1, 0, 255, 255)
    for i, key, base, tags, values in series(cache, stage):
        ndir = out / key
        ndir.mkdir(mode=0o700, exist_ok=resume)
        marker = ndir / "accepted.json"
        if not marker.exists():
            index = 1
            while (ndir / f"run-{index}").exists():
                index += 1
            folder = ndir / f"run-{index}"
            folder.mkdir(mode=0o700)
            home = make_private(folder, previous)
            if op := trial.SWITCH.get(i):
                opening = trial.procedure(home, op)
                (folder / "changed.bin").write_bytes(opening.encode())
            _, start = read_packet(home)
            ensure(start == seed, "wrong resume cursor")
            print("start", key, index, len(tags), len(values), time.time_ns(), flush=True)
            timing = segment(folder, home, base, tags, values, stage, seed, key)
            after, now = read_packet(home)
            (folder / "state.bin").write_bytes(after.encode())
            write(folder / "timing.json", timing)
            previous, seed, summary = validate(
                stage, reference, folder, previous, seed, i, key, base, tags, values
            )
            ensure(after == previous and seed == now, "different recovery position")
            stamp = dict(attempt=index, entry=summary)
            write(marker, stamp)
            print("done", key, now[1], summary["batches"], after.digest, time.time_ns(), flush=True)
        else:
            stamp = json.loads(marker.read_bytes())
            attempt = stamp["attempt"]
            ensure(type(attempt) is int and attempt > 0, "invalid attempt")
            folder = ndir / f"run-{attempt}"
            previous, seed, entry = validate(
                stage, reference, folder, previous, seed, i, key, base, tags, values
            )
            ensure(stamp["entry"] == entry, "earlier record changed")
            print("verified", key, attempt, flush=True)
        completed.append(stamp)
    write(out / "record.json", dict(plan=plan, parts=completed, end=previous.digest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("stage", choices=tuple(CONFIG))
    p.add_argument("--reference", type=Path)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if (a.stage == "pilot") != (a.reference is None):
        p.error("only full or quick requires the reference pages run")
    run(a.cache, a.out, a.stage, a.reference, resume=a.resume)
