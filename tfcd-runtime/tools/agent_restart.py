"""Interrupt only sacrificial receivers, then resume from the latest state returned by a new process."""

from __future__ import annotations

import argparse
import json
import signal
import struct
import subprocess
import sys
from pathlib import Path

from agent_stream import TOOL, call, sha
from observer_recovery import encoded, read

from tfcd import agent
from tfcd.artifacts import write
from tfcd.journal import Journal, Record
from tfcd.trace import ensure

STOPS = ("seen", "partial", "written", "file_sync", "rename", "directory_sync", "durable")
WIDTHS = (12, 60)


def frames(limit, start=0, end=None):
    # Two quiet confirmations and an entire idle interval, then
    # a transition, a cut and a return. The cut flag must survive retransmission.
    out = bytearray(b"TFCDI001")
    if end is None:
        end = limit + 11
    for j in range(start * 25, end * 25):
        k = j // 25
        a = int(k >= limit + 2 and k < limit + 9 and j % 2 == 0)
        b = int(j == (limit + 6) * 25)
        out.extend(struct.pack("<q9hH", j * 40_000_000, 0, a * 1024, *[0] * 7, b))
    return bytes(out)


def worker(folder, limit, stage):
    old = Journal._commit

    def halt():
        print(json.dumps({"at": stage}), flush=True)
        signal.pause()
        raise RuntimeError("continued kill point")

    def block(self, item, hook):
        def test(name):
            hook(name)
            if item.generation == 3 and name == stage:
                halt()

        return old(self, item, test)

    def send(d):
        agent.emit(d)
        if d["kind"] == stage and d.get("second") == limit + (1 if stage == "seen" else 2):
            halt()

    Journal._commit = block
    with agent.journal(folder) as owner:
        agent.serve(agent.Lab(owner, 200), sys.stdin.buffer, packed=True, interval=limit, sink=send)
    raise RuntimeError("missed kill point")


def packets(raw):
    return [json.loads(t) for t in raw.splitlines()]


def command(folder, limit):
    return [*TOOL, "--packed", "--store", str(folder), "--interval", str(limit)]


def capture(folder, limit, stage):
    folder.mkdir(mode=0o700)
    store = folder / "private"
    agent.initialize(store)
    argv = [sys.executable, __file__, str(store), "--child", stage, "--limit", str(limit)]
    receipts = []
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as child:
        try:
            # Avoid blocking on finite pipes. The child consumes 700 bytes and
            # replies to each complete second. Stop sending exactly at the chosen point.
            ensure(child.stdin.write(b"TFCDI001") == 8, "short header")
            receipts.append(read(child.stdout)[1])
            for j in range(limit + (1 if stage == "seen" else 2)):
                packet = frames(limit, j, j + 1)[8:]
                ensure(child.stdin.write(packet) == 700, "partial packet")
                reply = read(child.stdout)[1]
                if "at" in reply:
                    break
                receipts.append(reply)
            if "at" not in reply:
                reply = read(child.stdout)[1]
            ensure(reply == {"at": stage}, "unexpected stop")
            child.kill()
            ensure(child.wait(10) == -signal.SIGKILL, "receiver was not killed")
        finally:
            if child.poll() is None:
                child.kill()
    state = store / "state"
    (folder / "before.bin").write_bytes(state.read_bytes())
    query = call([*TOOL, "--store", str(store), "--status"])
    start = json.loads(query)["saved"]
    after = call(command(store, limit), frames(limit, start))
    (folder / "receipts.jsonl").write_bytes(b"".join(map(encoded, receipts)) + query + after)
    (folder / "after.bin").write_bytes(state.read_bytes())


def reference(root, limit, n):
    folder = root / ("baseline-" + str(n))
    folder.mkdir(mode=0o700)
    raw = call(command(folder / "private", limit), frames(limit, 0, n))
    (folder / "state.bin").write_bytes((folder / "private/state").read_bytes())
    (folder / "receipts.jsonl").write_bytes(raw)


def audit(root):
    rows = []
    for limit in WIDTHS:
        sub = root / str(limit)
        refs = {}
        for n in (2, limit + 2, limit + 11):
            base = sub / ("baseline-" + str(n))
            r = Record.decode((base / "state.bin").read_bytes())
            output = packets((base / "receipts.jsonl").read_bytes())
            last = output[-1]
            ensure(
                last["through"] == n * 10**9 - 40_000_000
                and last["sha256"] == r.digest
                and last["saved"] == n
                and output[-2]["kind"] == "durable",
                "baseline mismatch",
            )
            refs[n] = r, output
        final, full = refs[limit + 11]
        for stage in STOPS:
            folder = sub / stage
            prefix = Record.decode((folder / "before.bin").read_bytes())
            state = Record.decode((folder / "after.bin").read_bytes())
            raw = (folder / "receipts.jsonl").read_bytes()
            data = packets(raw)
            before = limit + (2 if stage == "durable" else 1)
            saved = limit + 2 if stage in ("durable", "rename", "directory_sync") else 2
            query = data[before + 1]
            ensure(
                data[: before + 1] == full[: before + 1] and prefix == refs[saved][0],
                "extra acknowledgement or wrong prefix",
            )
            ensure(
                query["kind"] == "status"
                and query["saved"] == saved
                and query["through"] == saved * 10**9 - 40_000_000
                and query["sha256"] == prefix.digest,
                "failed reopen",
            )
            suffix = data[before + 2 :]
            ensure(
                suffix[0]["kind"] == "start"
                and suffix[0]["sha256"] == prefix.digest
                and len(suffix) == len(full) - saved,
                "wrong replay size",
            )
            for ref, new in zip(full[saved + 1 : -1], suffix[1:-1], strict=True):
                expected = dict(ref)
                if "frame" in expected:
                    expected["frame"] -= 25 * saved
                ensure(expected == new, "wrong replay receipt")
            ensure(
                suffix[-1]["kind"] == "end"
                and suffix[-1]["sha256"] == final.digest
                and state == final
                and (folder / "private/state").read_bytes() == state.encode(),
                "restart diverged",
            )
            rows.append(
                dict(
                    period=limit,
                    stage=stage,
                    said=full[before]["saved"],
                    seen=before,
                    found=saved,
                    replayed=limit + 11 - saved,
                    final=final.digest,
                    journal=prefix.digest,
                    log=sha(raw),
                )
            )
    return rows


def run(root):
    root.mkdir(mode=0o700)
    for limit in WIDTHS:
        sub = root / str(limit)
        sub.mkdir(mode=0o700)
        for n in (2, limit + 2, limit + 11):
            reference(sub, limit, n)
        for stage in STOPS:
            capture(sub / stage, limit, stage)
            print(limit, stage, flush=True)
    write(root / "report.json", dict(schema="tfcd.agent-restart.v1", probes=audit(root)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--limit", type=int, choices=WIDTHS)
    p.add_argument("--child", choices=STOPS)
    a = p.parse_args()
    if a.child:
        worker(a.root, a.limit, a.child)
    else:
        run(a.root)
