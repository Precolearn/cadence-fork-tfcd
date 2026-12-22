"""Two independent single-outstanding input pipes share one raw clock and read loop."""

import argparse
import hashlib
import json
import lzma
import os
import select
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import listen_clock as trial
import listen_source as data

from tfcd.artifacts import digest, write
from tfcd.ingest import raw
from tfcd.journal import initialize, journal
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
P = 40_000_000
NS = 10**9
MODES = ("sync", "queued")
WARMUP = 12
SCHEMA = "tfcd.intake.pair.v1"


def sources():
    paths = ("src/tfcd/intake.py", "tools/intake_pair.py", "research/INTAKE_PAIR_PROTOCOL.md")
    return trial.sources() | {p: digest(ROOT / p) for p in paths}


def encode(v):
    return json.dumps(
        v, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def save(folder, log):
    with lzma.open(folder, "xb", preset=2) as f:
        f.write(encode(log))


def initial(place):
    with journal(place) as owner:
        return owner.current


class Lane:
    def __init__(self, stack, mode, place, n, before):
        self.mode = mode
        self.n = n
        self.place = place
        self.pos = 0
        self.pending = False
        self.sent = False
        self.closed = False
        self.ended = False
        self.last = 0
        self.buf = bytearray()
        self.table = []
        self.fast = []
        self.second = []
        self.tail = None
        self.queued = mode == "queued"
        cmd = ["-m", "tfcd.intake"] if self.queued else ["-m", "tfcd.life_feed", "--listen", "--receipts"]
        self.proc = stack.enter_context(
            subprocess.Popen(
                [sys.executable, *cmd, "--store", str(place)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                bufsize=0,
            )
        )
        stack.callback(self.stop)
        self.fd = self.proc.stdout.fileno()
        self.first = self.opener()
        self.before = before
        ensure(self.first["physical_authority"] is False, "invalid authority")
        if self.queued:
            ensure(self.first["kind"] == "start" and self.first["sha256"] == before, "different stream")
        else:
            ensure(self.first["pending"] == 0, "wrong initial response")

    def stop(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=10)

    def opener(self):
        if not self.queued:
            self.proc.stdin.write(b'{"segment":true}\n')
        ensure(select.select([self.fd], [], [], 20)[0], "no receiver")
        line = self.proc.stdout.readline(65537)
        ensure(line.endswith(b"\n") and len(line) <= 65536, "no opening line")
        return json.loads(line)

    def due(self):
        if not self.pending and self.pos < self.n:
            return self.pos * P
        return None

    def send(self, begin, lines):
        stamp = raw() - begin
        if self.due() is None or self.due() > stamp:
            return
        line = lines[self.pos]
        ensure(len(line) <= 2048 and os.write(self.proc.stdin.fileno(), line) == len(line), "short send")
        end = raw() - begin
        self.table.append([self.pos * P, stamp, end])
        self.pending = True
        self.last = end
        if self.pos + 1 == self.n:
            self.proc.stdin.close()
            self.sent = True

    def receive(self, begin):
        packet = os.read(self.fd, 65536)
        stamp = raw() - begin
        if not packet:
            ensure(
                not self.buf
                and self.pos == self.n
                and not self.pending
                and self.sent
                and (not self.queued or self.ended),
                "unexpected close",
            )
            self.closed = True
            return
        self.buf.extend(packet)
        while (end := self.buf.find(b"\n")) >= 0:
            item = json.loads(bytes(self.buf[:end]))
            del self.buf[: end + 1]
            ensure(item["physical_authority"] is False and not self.ended, "unexpected output")
            if self.queued:
                kind = item["kind"]
                if kind == "end":
                    ensure(self.pos == self.n, "early close")
                    self.tail = [stamp, item]
                    self.ended = True
                    continue
                if kind == "durable":
                    self.second.append([stamp, item])
                    continue
                ensure(kind == "volatile" and item["line"] == self.pos + 1, "wrong fast receipt")
            if self.queued or (self.pos + 1) % 25:
                self.fast.append(item)
            else:
                self.second.append([stamp, item])
            ensure(self.pending, "unsolicited reply")
            self.table[-1].append(stamp)
            self.pending = False
            self.pos += 1
        ensure(len(self.buf) <= 65536, "response too long")
        self.last = stamp

    def result(self, out):
        ensure(
            self.proc.wait(timeout=15) == 0 and self.closed and len(self.second) * 25 == self.n,
            "incomplete output",
        )
        end = initial(self.place)
        (out / (self.mode + ".bin")).write_bytes(end.encode())
        return dict(
            start=self.first,
            marks=self.table,
            volatile=self.fast,
            durable=self.second,
            end=self.tail,
            after=end.digest,
            before=self.before,
        )


def run_one(root, places, key, lines, pilot):
    folder = root / key
    folder.mkdir(mode=0o700)
    count = len(lines)
    beat = 3 if pilot else 60
    stamps = []
    with ExitStack() as stack:
        lanes = [Lane(stack, m, p, count, initial(p).digest) for m, p in zip(MODES, places, strict=True)]
        begin = raw() + 100_000_000
        release = beat
        order = 0
        try:
            while any(not lane.closed for lane in lanes):
                now = raw() - begin
                if now >= release * NS and release * 25 < count:
                    stamp = [release, now, *[q.pos for q in lanes]]
                    stamps.append(stamp)
                    print("beat", key, *stamp, flush=True)
                    release += beat
                ensure(
                    all(lane.closed or now - lane.last < 30 * NS for lane in lanes), "stalled receiver"
                )
                items = lanes if not order else lanes[::-1]
                for lane in items:
                    if not lane.closed:
                        lane.send(begin, lines)
                order = 1 - order
                nearest = min(
                    [raw() - begin + 2 * NS, *[t for lane in lanes if (t := lane.due()) is not None]]
                )
                ready, _, _ = select.select(
                    [lane.fd for lane in items if not lane.closed],
                    [],
                    [],
                    max(0, (nearest + begin - raw()) / NS),
                )
                for lane in items:
                    if lane.fd in ready:
                        lane.receive(begin)
            result = {lane.mode: lane.result(folder) for lane in lanes}
        except BaseException:
            for lane in lanes:
                lane.stop()
                save(
                    folder / (lane.mode + "-incomplete.xz"),
                    dict(marks=lane.table, volatile=lane.fast, durable=lane.second),
                )
            raise
    deadline = begin + count * P
    while (delay := deadline - raw()) > 0:
        time.sleep(delay / NS)
    end = raw() - begin
    print("end", key, count, end, *[lane.pos for lane in lanes], flush=True)
    ensure(
        result["sync"]["after"] == result["queued"]["after"]
        and (folder / "sync.bin").read_bytes() == (folder / "queued.bin").read_bytes(),
        "different records",
    )
    save(folder / "trace.xz", result)
    return dict(
        key=key,
        rows=count,
        elapsed=end,
        stamps=stamps,
        files={p.name: digest(p) for p in folder.iterdir()},
        before=lanes[0].before,
        after=result["sync"]["after"],
        frames=hashlib.sha256(b"".join(lines)).hexdigest(),
    )


def acquire(cache, root, pilot):
    root.mkdir(mode=0o700)
    snap = root / "source"
    snap.mkdir(mode=0o700)
    for p in (ROOT / "src/tfcd").glob("*.py"):
        shutil.copyfile(p, snap / p.name)
    source = {p.name: digest(p) for p in snap.iterdir()}
    places = [root / ("store-" + m) for m in MODES]
    for p in places:
        initialize(p)
    catalog = data.source(cache)
    rows = []
    seal = sources()
    for key, base, mask, x in trial.subjects("first", cache, catalog):
        if pilot:
            mask, x = mask[:WARMUP], x[:WARMUP]
        ensure(data.UNSEEN not in mask, "continuous input required")
        lines = list(trial.packets(x, base, mask))
        rows.append(run_one(root, places, key, lines, pilot))
    ensure(
        sources() == seal and source == {p.name: digest(p) for p in (ROOT / "src/tfcd").glob("*.py")},
        "code changed",
    )
    write(
        root / "record.json",
        dict(
            schema=SCHEMA,
            files=seal,
            snapshot=source,
            input=digest(cache / "input.json"),
            pilot=pilot,
            parts=rows,
        ),
    )
    print("complete", len(rows), sum(i["rows"] for i in rows), rows[-1]["after"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    acquire(args.cache, args.folder, args.pilot)
