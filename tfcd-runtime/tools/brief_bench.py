"""Reuse the existing paired energy schedule with a second-by-second compact input."""

import io
import json
import lzma
import os
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import agent_bench as b
import brief_energy as experiment
import brief_reference
import host_energy as host
import numpy as np
import paired_meter
import wire_bench as wire
from host_energy import check

from tfcd import brief
from tfcd.brief_receiver import Immediate
from tfcd.pacing import release


def prepared(cache, pace=False, warm=False):
    blocks, batches = wire.prepared(cache, pace=pace, warm=warm)
    seed = (-1, 0, 255, 255)
    packets = []
    for (_, buf, masks, work, base), (_, token, stats) in zip(blocks, batches, strict=True):
        check(":".join(map(str, seed)) == token, "different initial position")
        values = np.frombuffer(buf[8:], dtype="<i2").reshape(-1, 14)[:, 4:13].reshape(-1, 25, 3, 3)
        packet, seed, counters = brief_reference.generate(values, np.arange(len(masks)), base, seed)
        check(
            counters["additions"] == work["used"]
            and counters["early"] == work["earlier"]
            and counters["segments"] == 1
            and counters["changes"] == stats["changes"],
            "different reference",
        )
        packets.append((packet, token))
    return blocks, batches, packets


def layout(materials):
    blocks, batches, packets = materials
    return dict(
        **wire.layout(blocks, batches),
        brief=[b.trial.sha(p) for p, _ in packets],
        brief_bytes=sum(len(p) for p, _ in packets),
    )


class Stream(io.BytesIO):
    def __init__(self, data, gate):
        super().__init__(data)
        self.tail = len(data) - 19
        self.gate = gate

    def read(self, n=-1):
        if n == 2 and 8 <= self.tell() < self.tail:
            self.gate.arrive(25)
        return super().read(n)


def execute(owner, kind, materials, gate, program):
    blocks, batches, packets = materials
    if kind in ("second", "edge"):
        wire.execute(owner, kind, (blocks, batches), gate, program)
        return
    for (_, raw, *_), (packet, token) in zip(blocks, packets, strict=True):
        lab = b.Lab(owner, 200)
        if kind == "local":
            packet = subprocess.check_output([program, token], input=raw)
            gate.actual.append(packet)
        Immediate(lab, 48, 12, gate.send).run(Stream(packet, gate))
    if gate.pace:
        release(gate.origin + gate.n * b.D)


def window(path, index, kind, materials, pace, program):
    folder = path / str(index)
    folder.mkdir(mode=0o700)
    private = folder / "private"
    gate = wire.Gate(pace)
    with wire.open_home(private) as owner:
        before = wire.children()
        t = b.timer.boundary(index, kind)
        gate.origin = t[1]
        execute(owner, kind, materials, gate, program)
        cpu = time.thread_time_ns() - t[2]
        b.timer.stop(t)
        child = wire.children() - before
        state = owner.current.encode()
    check(state == (private / "state").read_bytes(), "different journal")
    if kind == "local":
        check(gate.actual == [packet for packet, _ in materials[2]], "different native record")
    (folder / "state.bin").write_bytes(state)
    raw = gate.out.getvalue()
    packed = folder / "raw.xz"
    packed.write_bytes(lzma.compress(raw, preset=0))
    waits = folder / "wait.json"
    waits.write_text(json.dumps(gate.times, separators=(",", ":")) + "\n", encoding="ascii")
    return dict(
        engine=kind,
        cpu_ns=cpu,
        child_ns=child,
        history=gate.history,
        archive=host.sha(packed),
        waits=host.sha(waits),
        source=layout(materials),
        native=[host.sha(p) for p in (b.HOME / "libtfcd_imu.so", program)],
        timing=experiment.wire.timing(experiment.base_kind(kind), gate.history, gate.times)
        if pace
        else {},
        **b.calculation("study", materials[0], state, raw),
    )


def worker(cache, out, mode):
    cfg = experiment.definition(mode)
    check(
        host.sha(cache / "input.json") == cfg["catalog"] and 2 in os.sched_getaffinity(0),
        "unknown worker",
    )
    os.sched_setaffinity(0, {2})
    pace = bool(cfg["period"])
    out.mkdir(mode=0o700)
    trials = prepared(cache, pace=pace)
    warm = prepared(cache, warm=True)
    program = brief.executable()
    print(json.dumps(cfg), flush=True)
    for j, kind in enumerate(paired_meter.sequence(*experiment.PLANS[mode])):
        with TemporaryDirectory() as folder, wire.open_home(Path(folder) / "seed") as owner:
            execute(owner, kind, warm, wire.Gate(False), program)
        print(json.dumps(window(out, j, kind, trials, pace, program)), flush=True)
    check(cfg == experiment.definition(mode) and os.sched_getaffinity(0) == {2}, "changed worker")
