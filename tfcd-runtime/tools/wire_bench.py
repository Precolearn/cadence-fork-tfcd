"""Linux worker for independent native grouping and paced host delivery."""

import contextlib
import io
import json
import lzma
import os
import resource
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import agent_bench as b
import edge_reference
import host_energy as host
import numpy as np
import paired_meter
from host_energy import check

from tfcd import edge
from tfcd.monitor import Receiver
from tfcd.pacing import release

WIDTH = 28
RATE = 25


def prepared(cache, pace=False, warm=False):
    blocks = b.selected(cache, pace=pace, warm=warm)
    seed = (-1, 0, 255, 255)
    corpus = []
    for _, packed, masks, work, base in blocks:
        check(packed[:8] == b.imu.HEADER, "unknown sensor packet")
        rows = np.frombuffer(packed[8:], dtype=[("t", "<i8"), ("axes", "<i2", 9), ("cut", "<u2")])
        ticks = np.arange(len(masks))
        check(
            not rows["cut"].any()
            and np.array_equal(rows["t"], base * 10**9 + np.arange(len(rows)) * b.D),
            "wrong frame clock",
        )
        wire, end, stats = edge_reference.generate(rows["axes"].reshape(-1, 25, 3, 3), ticks, base, seed)
        check(
            stats["additions"] == work["used"]
            and stats["early"] == work["earlier"]
            and stats["segments"] == 1,
            "wrong reference",
        )
        corpus.append((wire, ":".join(map(str, seed)), stats))
        seed = end
    return blocks, corpus


def layout(blocks, corpus):
    return dict(
        raw_bytes=sum(len(part[1]) for part in blocks),
        packet_bytes=sum(len(c[0]) for c in corpus),
        batches=sum(c[2]["batches"] for c in corpus),
        raw=[b.trial.sha(part[1]) for part in blocks],
        wire=[b.trial.sha(c[0]) for c in corpus],
        lengths=[len(part[2]) for part in blocks],
    )


class Gate:
    def __init__(self, pace):
        self.pace = pace
        self.origin = 0
        self.n = 0
        self.offered = 0
        self.history = []
        self.times = []
        self.out = io.BytesIO()
        self.actual = []

    def arrive(self, amount):
        if not self.pace:
            return
        self.n += amount
        due = self.origin + (self.n - 1) * b.D
        log = []
        self.offered = release(due, log=log)
        self.times.append([self.n, self.offered, log])

    def send(self, line):
        self.out.write(b.encoded(line))
        if self.pace and "second" in line:
            finished = b.timer.raw() - self.origin
            self.history.append(
                [
                    line["second"],
                    bool(line["segment"]),
                    bool(line["confirmed"]),
                    self.n,
                    self.offered,
                    finished,
                ]
            )


class Stream(io.BytesIO):
    def __init__(self, data, kind, gate):
        super().__init__(data)
        self.data = data
        self.kind = kind
        self.gate = gate

    def read(self, n=-1):
        offset = self.tell()
        if 0 < offset < len(self.data) and self.gate.pace:
            if self.kind == "frame":
                check(n == WIDTH, "unaligned frame read")
                self.gate.arrive(1)
            elif self.kind == "second":
                check(n == WIDTH * RATE, "unaligned complete second")
                self.gate.arrive(RATE)
            elif n == edge.HEADER.size and self.data[offset + 1]:
                self.gate.arrive(self.data[offset + 1] * RATE)
        return super().read(n)


@contextlib.contextmanager
def open_home(path):
    b.initialize(path)
    with b.journal(path) as owner, b.draws():
        lab = b.Lab(owner, 200)
        for action in ("chronicle", "timing"):
            lab.apply(dict(action=action, op="enable", sha256=owner.current.digest))
        yield owner


def execute(owner, kind, inputs, gate, program):
    blocks, corpus = inputs
    for (_, packed, *_), (wire, token, _) in zip(blocks, corpus, strict=True):
        lab = b.Lab(owner, 200)
        if kind == "second":
            b.agent.serve(
                lab, Stream(packed, kind, gate), packed=True, sink=gate.send, interval=12, practice=48
            )
        else:
            if kind == "local":
                wire = subprocess.check_output([program, token], input=packed)
                gate.actual.append(wire)
            mode = "packed" if kind == "frame" else "edge"
            source = packed if mode == "packed" else wire
            Receiver(lab, mode, 48, 12, gate.send).run(Stream(source, kind, gate))
    if gate.pace:
        release(gate.origin + gate.n * b.D)


def children():
    record = resource.getrusage(resource.RUSAGE_CHILDREN)
    return int((record.ru_utime + record.ru_stime) * 1e9)


def run(dst, i, kind, inputs, pace, program, compute):
    path = dst / str(i)
    path.mkdir(mode=0o700)
    private = path / "private"
    gate = Gate(pace)
    with open_home(private) as owner:
        old = children()
        begin = b.timer.boundary(i, kind)
        gate.origin = begin[1]
        execute(owner, kind, inputs, gate, program)
        cpu = time.thread_time_ns() - begin[2]
        b.timer.stop(begin)
        child = children() - old
        state = owner.current.encode()
    blocks, corpus = inputs
    check(state == (private / "state").read_bytes(), "disk state is not final")
    if kind == "local":
        check(gate.actual == [wire for wire, *_ in corpus], "wrong native packets")
    (path / "state.bin").write_bytes(state)
    raw = gate.out.getvalue()
    archive = path / "raw.xz"
    archive.write_bytes(lzma.compress(raw, preset=0))
    wait = path / "wait.json"
    wait.write_text(json.dumps(gate.times, separators=(",", ":")) + "\n", encoding="ascii")
    return dict(
        engine=kind,
        cpu_ns=cpu,
        child_ns=child,
        history=gate.history,
        archive=host.sha(archive),
        waits=host.sha(wait),
        native=[host.sha(p) for p in (b.HOME / "libtfcd_imu.so", program)],
        source=layout(blocks, corpus),
        timing=compute(kind, gate.history, gate.times) if pace else {},
        **b.calculation("study", blocks, state, raw),
    )


def worker(cache, out, mode, definition, plans, compute):
    cfg = definition(mode)
    check(
        host.sha(cache / "input.json") == cfg["catalog"] and 2 in os.sched_getaffinity(0),
        "unknown worker",
    )
    os.sched_setaffinity(0, {2})
    pace = bool(cfg["period"])
    out.mkdir(mode=0o700)
    trials = prepared(cache, pace=pace)
    warm = prepared(cache, warm=True)
    program = edge.executable()
    print(json.dumps(cfg), flush=True)
    for j, kind in enumerate(paired_meter.sequence(*plans[mode])):
        with TemporaryDirectory() as folder, open_home(Path(folder) / "seed") as owner:
            execute(owner, kind, warm, Gate(False), program)
        print(json.dumps(run(out, j, kind, trials, pace, program, compute)), flush=True)
    check(cfg == definition(mode) and os.sched_getaffinity(0) == {2}, "changed worker")
