"""Actual-clock pressure experiment. Only disposable test stores use delayed writes."""

import argparse
import json
import lzma
import os
import select
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import intake_recovery as recovery
import listen_audit as reference
import numpy as np

from tfcd import intake, journal
from tfcd.artifacts import digest, write
from tfcd.ingest import raw
from tfcd.lab import Lab
from tfcd.life_feed import Reader
from tfcd.motion_stream import MAX_LINE, emit
from tfcd.trace import ensure

ORDER = ("sync", "queued", "queued", "sync")
DELAY = {6: 60, 14: 220, 23: 1440, 36: 5200, 47: 1440}
SCHEMA = "tfcd.intake.pressure.v1"
P = 40_000_000
NS = 10**9


def sources():
    return recovery.sources() | {
        p: digest(recovery.ROOT / p)
        for p in (
            "tools/intake_pressure.py",
            "research/INTAKE_DELAY_PROTOCOL.md",
            "tools/listen_audit.py",
        )
    }


def child(root, mode):
    from unittest.mock import patch

    original = journal._write

    def delayed(fd, r, hook):
        if r.generation in DELAY:
            start = raw()
            while (n := DELAY[r.generation] * 10**6 - raw() + start) > 0:
                time.sleep(n / NS)
        original(fd, r, hook)

    journal.initialize(root)
    with journal.journal(root) as owner, patch.object(journal, "_write", delayed):
        lab = Lab(owner, 200)
        if mode == "queued":
            intake.serve(lab, sys.stdin.fileno())
        else:
            reader = Reader(lab)
            emit(
                dict(
                    kind="start",
                    revision=owner.current.generation,
                    through=-1,
                    sha256=owner.current.digest,
                    physical_authority=False,
                )
            )
            i = 0
            while row := sys.stdin.buffer.readline(MAX_LINE + 1):
                i += 1
                if (r := reader.append(row)) is not None:
                    r.pop("confirmed")
                    emit(dict(kind="durable", line=i, **r))
                else:
                    emit(
                        dict(
                            kind="volatile",
                            pending=reader.window.n,
                            at_ns=reader.window.last,
                            line=i,
                            physical_authority=False,
                        )
                    )
            emit(
                dict(
                    kind="end",
                    lines=i,
                    through=reader.window.last,
                    commits=i // 25,
                    physical_authority=False,
                )
            )


class Replies:
    def __init__(self, src):
        self.fd = src.fileno()
        self.buf = bytearray()
        self.rows = deque()
        self.done = False

    def get(self, deadline=None):
        while not self.rows:
            if self.done:
                raise EOFError("unexpected end of output")
            left = 10.0 if deadline is None else (deadline - raw()) / NS
            if left <= 0:
                return None
            avail, _, _ = select.select([self.fd], [], [], left)
            if not avail:
                if deadline is None:
                    raise TimeoutError("missing receipt")
                continue
            data = os.read(self.fd, 65536)
            now = raw()
            if not data:
                self.done = True
                continue
            self.buf.extend(data)
            while (i := self.buf.find(b"\n")) >= 0:
                row = bytes(self.buf[:i])
                del self.buf[: i + 1]
                self.rows.append((now, json.loads(row)))
            ensure(len(self.buf) <= 65536, "oversize line")
        return self.rows.popleft()

    def complete(self):
        ensure(not self.buf and not self.rows and not os.read(self.fd, 1), "extra receipts")


def clocked(proc, mode, lines, offsets, progress=None):
    receive = Replies(proc.stdout)
    _, start = receive.get()
    ensure(start["kind"] == "start", "unexpected opener")
    begin = raw() + 100_000_000
    emitted = []
    commits = []
    marks = []
    latest = -1

    def handle(packet):
        nonlocal latest
        instant, r = packet
        ensure(r["physical_authority"] is False, "unexpected authority")
        if r["kind"] == "durable":
            ensure(r["at_ns"] > latest, "commit order")
            latest = r["at_ns"]
            commits.append([instant - begin, r])
            if mode == "queued":
                return None
        return instant - begin, r

    for i, (payload, due) in enumerate(zip(lines, offsets, strict=True), 1):
        while (packet := receive.get(begin + due)) is not None:
            ensure(handle(packet) is None, "out of turn")
        sent = raw() - begin
        ensure(proc.stdin.write(payload) == len(payload), "short write")
        proc.stdin.flush()
        written = raw() - begin
        while (answer := handle(receive.get())) is None:
            pass
        end, ack = answer
        ensure(ack["line"] == i, "wrong line")
        if ack["kind"] == "volatile":
            emitted.append(ack)
            if mode == "queued":
                ensure(ack["through"] == latest, "wrong watermark")
        else:
            ensure(mode == "sync" and ack["kind"] == "durable", "unexpected early receipt")
        marks.append([due, sent, written, end])
        if progress:
            progress(i, raw() - begin, len(commits))
    proc.stdin.close()
    while (tail := handle(receive.get())) is None:
        pass
    stopped, final = tail
    ensure(final["kind"] == "end" and final["lines"] == len(lines), "missing trailer")
    ensure(proc.wait(timeout=10) == 0, "receiver failed")
    receive.complete()
    return dict(start=start, volatile=emitted, durable=commits, marks=marks, end=final, elapsed=stopped)


def acquire(mode):
    lines = recovery.batch(0).splitlines(keepends=True)
    offsets = [P * i for i in range(len(lines))]
    with TemporaryDirectory(prefix="tfcd-stream-lag-") as root:
        store = Path(root) / "box"
        cmd = [sys.executable, "-u", __file__, "--worker", mode, str(store)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            try:
                record = clocked(proc, mode, lines, offsets)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
        final = journal.Record.decode((store / "state").read_bytes()).digest
    return dict(mode=mode, final=final, **record)


def verify_run(row, ref):
    queued = row["mode"] == "queued"
    n = 25 * recovery.END
    a = row["start"]
    z = row["end"]
    ensure(
        a["through"] == -1
        and a["revision"] == 0
        and z["commits"] == recovery.END
        and z["through"] == n * P - P
        and row["final"] == ref["end"],
        "different end",
    )
    m = np.asarray(row["marks"], dtype=np.int64)
    ensure(
        m.shape == (n, 4)
        and (np.arange(n) * P == m[:, 0]).all()
        and (np.diff(m, axis=1) >= 0).all()
        and (m[:-1, 3] <= m[1:, 1]).all(),
        "disordered responses",
    )
    ensure(len(row["volatile"]) == n - (0 if queued else n // 25), "lost receipts")
    c = row["durable"]
    ensure(len(c) == n // 25 and c[-1][0] <= row["elapsed"] and m[-1, 3] <= row["elapsed"], "not drained")
    for j, (at, d) in enumerate(c, 1):
        pos = 25 * j
        ensure(
            d["revision"] == j
            and d["line"] == pos
            and d["sha256"] == ref["commits"][j - 1]
            and d["at_ns"] == P * (pos - 1)
            and d["physical_authority"] is False
            and (at >= m[pos - 1, 3] if queued else at == m[pos - 1, 3])
            and at - m[pos - 1, 0] >= DELAY.get(j, 0) * 10**6
            and (j == 1 or at >= c[j - 2][0]),
            "incorrect commit",
        )
    latest = -1
    peak = 0
    for i, r in zip((i for i in range(1, n + 1) if queued or i % 25), row["volatile"], strict=True):
        ensure(
            r["line"] == i and r["at_ns"] == P * (i - 1) and r["pending"] == i % 25 and "sha256" not in r,
            "bad receipt",
        )
        if queued:
            completed = i // 25 - r["queued"]
            ensure(
                0 <= completed <= i // 25
                and r["through"] == (P * (25 * completed - 1) if completed else -1),
                "different watermark",
            )
            ensure(
                r["through"] >= latest
                and 0 <= r["queued"] <= 4
                and r["complete"] == (i % 25 == 0)
                and (not r["complete"] or r["queued"] >= 1),
                "bad queue",
            )
            if completed:
                ensure(c[completed - 1][0] <= m[i - 1, 3], "premature commit")
            if completed < len(c):
                ensure(m[i - 1, 3] <= c[completed][0], "stale through")
            latest = r["through"]
            peak = max(peak, r["queued"])
    ensure(peak == z.get("peak", 0), "different peak")
    late = m[:, 3] - m[:, 0] > P
    groups = np.flatnonzero(np.diff(np.r_[False, late, False]))
    lag = np.array([t for t, _ in c]) - m[24::25, 0]
    return dict(
        mode=row["mode"],
        release=reference.stats(m[:, 3] - m[:, 0]),
        commit=reference.stats(lag),
        submitted=reference.stats(m[:, 1] - m[:, 0]),
        peak=peak,
        longest=int((groups[1::2] - groups[::2]).max(initial=0)),
        delays=[
            dict(
                second=k,
                release=int(m[k * 25 - 1, 3] - m[k * 25 - 1, 0]),
                commit=int(lag[k - 1]),
                miss_next_7=int(late[k * 25 : k * 25 + 175].sum()),
            )
            for k in DELAY
        ],
    )


def aggregate(raws, reference_result):
    ensure(tuple(v["mode"] for v in raws) == ORDER, "unexpected order")
    first = [d for _, d in raws[0]["durable"]]
    ensure(all(first == [d for _, d in row["durable"]] for row in raws), "commit details changed")
    return [verify_run(r, reference_result) for r in raws]


def audit(doc, ref, path=None):
    ensure(
        doc["schema"] == SCHEMA
        and doc["files"] == sources()
        and doc["reference"] == ref["results"]["end"]
        and tuple(i["mode"] for i in doc["runs"]) == ORDER,
        "unknown scenario",
    )
    for r in doc["runs"]:
        a, c = r["release"], r["commit"]
        ensure(
            c["n"] == 54
            and a["n"] == 1350
            and 0 <= a["second"] <= a["late"] <= a["n"]
            and 3 <= c["second"] <= c["late"] <= 54
            and (1 <= r["peak"] <= 4 if r["mode"] == "queued" else r["peak"] == 0)
            and r["longest"] <= a["late"],
            "bad accounting",
        )
    if path:
        log = path / "trace.xz"
        ensure(digest(log) == doc["trace"], "different times")
        with lzma.open(log) as f:
            ensure(doc["runs"] == aggregate(json.load(f), ref["results"]), "different timing")


def measure(ref, root):
    root.mkdir(mode=0o700)
    rows = []
    for mode in ORDER:
        print("start", mode, flush=True)
        row = acquire(mode)
        rows.append(row)
        write(root / f"timing-{len(rows)}.json", verify_run(row, ref["results"]))
        with lzma.open(root / f"part-{len(rows)}.xz", "xb", preset=2) as f:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode())
        print("end", mode, row["elapsed"], flush=True)
    log = root / "trace.xz"
    with lzma.open(log, "xb", preset=2) as f:
        f.write(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode())
    doc = dict(
        schema=SCHEMA,
        files=sources(),
        reference=ref["results"]["end"],
        trace=digest(log),
        runs=aggregate(rows, ref["results"]),
    )
    audit(doc, ref, root)
    write(root / "report.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=set(ORDER))
    p.add_argument("out", type=Path)
    p.add_argument("--reference", type=Path)
    a = p.parse_args()
    if a.worker:
        child(a.out, a.worker)
    else:
        measure(json.loads(a.reference.read_bytes()), a.out)
