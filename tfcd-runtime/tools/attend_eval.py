"""Drive the pair-only process over a duplex pipe and reconstruct all committed prefixes."""

import argparse
import hashlib
import json
import lzma
import subprocess
import sys
from pathlib import Path

import listen_clock as clock
import listen_source as data
import numpy as np
from observer_recovery import encoded, read
from selective_eval import ROW, canonical, mask

from tfcd.artifacts import digest, write
from tfcd.journal import Record
from tfcd.movement import CHANNELS
from tfcd.selective_stream import Listener, cue, detail
from tfcd.trace import ensure

SCHEMA = "tfcd.selective.pipes.v1"


def seal():
    return clock.sources() | {
        p: digest(data.ROOT / p)
        for p in (
            "research/SELECTIVE_PROTOCOL.md",
            "tools/selective_eval.py",
            "tools/attend_eval.py",
            "src/tfcd/selective.py",
            "src/tfcd/selective_stream.py",
        )
    }


def seconds(cache, key, catalog):
    stage = "first" if key in data.FIRST else "rest"
    origin, _ = clock.config_for(stage, catalog, key)
    masks, x = data.read(cache, key, catalog["people"][key])
    previous = -2
    for j, pos in enumerate(np.flatnonzero(masks != data.UNSEEN).tolist()):
        yield pos, (origin + pos) * clock.NS, pos != previous + 1, int(masks[pos]), x[j]
        previous = pos


def payload(start, block, channels):
    ensure(channels in [list(q for q in CHANNELS if q != k) for k in CHANNELS], "bad request")
    # The missing channel does not enter the pipe, even as a dummy vector.
    reduced = (block[:, [CHANNELS.index(k) for k in channels], :].astype(np.float64) / 128).tolist()
    return b"".join(
        encoded(dict(at_ns=start + i * clock.P, **dict(zip(channels, row, strict=True))))
        for i, row in enumerate(reduced)
    )


def capture(cache, out):
    catalog = data.source(cache)
    out.mkdir(mode=0o700)
    state = out / "private"
    records = []
    for key in data.ORDER:
        folder = out / key
        folder.mkdir(mode=0o700)
        stream = hashlib.sha256()
        total = n = 0
        replies = []
        args = [sys.executable, "-m", "tfcd.selective_stream", "--store", str(state)]
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            try:
                _, r = read(proc.stdout)
                replies.append(r)
                for _, start, _, _, block in seconds(cache, key, catalog):
                    line = payload(start, block, r["next"]["need"])
                    stream.update(line)
                    total += len(line)
                    n += 1
                    ensure(proc.stdin.write(line) == len(line), "short write")
                    proc.stdin.flush()
                    _, r = read(proc.stdout)
                    ensure(r["kind"] == "durable", "missing feedback")
                    replies.append(r)
                proc.stdin.close()
                _, end = read(proc.stdout)
                replies.append(end)
                ensure(proc.wait(timeout=60) == 0 and not proc.stdout.read(1), "extra output")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=30)
        raw = (state / "state").read_bytes()
        (folder / "state.bin").write_bytes(raw)
        reply = folder / "replies.xz"
        reply.write_bytes(lzma.compress(canonical(replies), preset=1))
        records.append(
            dict(
                key=key,
                bytes=total,
                seconds=n,
                input=stream.hexdigest(),
                output=digest(reply),
                after=Record.decode(raw).digest,
            )
        )
        print(key, n, len(raw), r["sha256"], flush=True)
    write(out / "capture.json", dict(files=seal(), input=digest(cache / "input.json"), parts=records))


def analyse(cache, folder, comparison):
    catalog = data.source(cache)
    source = json.loads((folder / "capture.json").read_bytes())
    ensure(
        source["files"] == seal()
        and source["input"] == digest(cache / "input.json")
        and len(source["parts"]) == len(data.ORDER),
        "different acquisition",
    )
    r = Record(0, 0, 0, bytes(32), b"")
    trace = hashlib.sha256()
    largest = 0
    for key, part in zip(data.ORDER, source["parts"], strict=True):
        d = folder / key
        path = d / "replies.xz"
        items = json.loads(lzma.decompress(path.read_bytes()))
        old = Listener.recover(r)
        request = old.model.request()
        start_doc = dict(
            kind="start",
            second=old.model.rounds,
            through=old.through,
            sha256=r.digest,
            next=cue(request),
            physical_authority=False,
        )
        ensure(canonical(start_doc) == canonical(items[0]), "did not resume committed request")
        stream = hashlib.sha256()
        total = 0
        for (pos, start, gap, actual, block), observed in zip(
            seconds(cache, key, catalog), items[1:-1], strict=True
        ):
            line = payload(start, block, cue(request)["need"])
            stream.update(line)
            total += len(line)
            known = mask(actual, request.missing)
            previous = old
            old, value = old.next(known, start + 24 * clock.P, gap=gap)
            ensure(
                value.request == request and old.model.rounds == previous.model.rounds + 1, "late request"
            )
            trace.update(
                ROW.pack(
                    pos,
                    actual,
                    request.missing,
                    value.measured,
                    value.previous,
                    value.guess,
                    255 if gap else value.changed,
                    value.prior,
                    value.likelihood,
                    *request.risk,
                )
            )
            request = old.model.request()
            r = Record(r.generation + 1, 0, r.tick + 1, bytes.fromhex(r.digest), old.pack())
            largest = max(largest, len(r.encode()))
            ref = dict(
                kind="durable",
                second=r.tick,
                through=old.through,
                segment=gap,
                discarded=0,
                **detail(value),
                next=cue(request),
                sha256=r.digest,
                physical_authority=False,
            )
            ensure(canonical(observed) == canonical(ref), "different observed pair or prediction")
        end = dict(
            kind="end",
            through=old.through,
            segment=False,
            discarded=0,
            pending=0,
            physical_authority=False,
        )
        ensure(
            canonical(items[-1]) == canonical(end)
            and (d / "state.bin").read_bytes() == r.encode()
            and part
            == dict(
                key=key,
                bytes=total,
                seconds=len(items) - 2,
                input=stream.hexdigest(),
                output=digest(path),
                after=r.digest,
            ),
            "different receipts",
        )
    ensure(
        (folder / "private" / "state").read_bytes() == r.encode()
        and trace.hexdigest() == comparison["methods"]["adaptive"]["trace"],
        "different answers or final state",
    )
    return dict(
        schema=SCHEMA,
        capture=source,
        seconds=r.tick,
        frames=r.tick * 25,
        vectors=r.tick * 50,
        submitted=sum(item["bytes"] for item in source["parts"]),
        peak=largest,
        final=r.digest,
        trace=trace.hexdigest(),
    )


def audit(doc, comparison, cache=None, folder=None):
    source = doc["capture"]
    ensure(
        doc["schema"] == SCHEMA
        and source["files"] == seal()
        and doc["trace"] == comparison["methods"]["adaptive"]["trace"]
        and source["input"] == comparison["input"]
        and doc["seconds"] == sum(item["seconds"] for item in source["parts"]) == 45464
        and doc["frames"] == 1136600
        and doc["vectors"] == 2273200
        and doc["submitted"] == sum(item["bytes"] for item in source["parts"])
        and doc["peak"] <= 2048
        and source["parts"][-1]["after"] == doc["final"],
        "different accounting",
    )
    for item, k in zip(source["parts"], data.ORDER, strict=True):
        ensure(
            item["key"] == k
            and item["bytes"] > 25 * item["seconds"] > 0
            and all(len(bytes.fromhex(item[field])) == 32 for field in ("input", "output", "after")),
            "invalid pipe transcript",
        )
    if folder:
        ensure(analyse(cache, folder, comparison) == doc, "different reconstruction")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("cache", "out", "study"):
        p.add_argument(arg, type=Path)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    reference = json.loads(a.study.read_bytes())
    if not a.replay:
        capture(a.cache, a.out)
    result = analyse(a.cache, a.out, reference)
    audit(result, reference)
    write(a.out / "report.json", result)
    print(result["final"], result["peak"], result["submitted"])
