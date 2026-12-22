"""Time the installed-style life stdin program, including fsync and complete stdout lines."""

import argparse
import hashlib
import json
import lzma
import os
import resource
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import listen_source as data
import numpy as np
import observer_recovery
from motion_trial import wait

from tfcd.artifacts import digest, write
from tfcd.ingest import raw
from tfcd.journal import Record, initialize, journal
from tfcd.life import Mind
from tfcd.trace import ensure

NS = 10**9
P = 40_000_000
CONFIG = {"pilot": ("m1", "p1"), "first": data.FIRST, "rest": data.NEXT + data.OTHER}
PIN = (
    "tools/listen_clock.py",
    "tools/listen_source.py",
    "tools/natural_source.py",
    "tools/motion_source.py",
    "tools/observer_recovery.py",
    "tools/motion_trial.py",
    "research/LISTEN_PROTOCOL.md",
)
TRACK = (
    "movement",
    "field",
    "journal",
    "ingest",
    "cutoff",
    "motion_stream",
    "life_feed",
    "living",
    "living_dialog",
    "life_room",
    "motifs",
    "experience",
    "play",
    "play_space",
    "blend",
    "rest",
    "intervals",
    "rhythm",
    "analogy",
    "patterns",
)
FILES = ("elapsed.xz", "replies.xz", "state.bin")


def sources():
    return {p: digest(data.ROOT / p) for p in (*PIN, *("src/tfcd/" + v + ".py" for v in TRACK))}


def settings(stage):
    return dict(
        stage=stage,
        people=list(CONFIG[stage]),
        pace_ns=P,
        beat=10 if stage == "pilot" else 60,
        limit=40 if stage == "pilot" else None,
    )


def config_for(stage, catalog, key):
    keys = CONFIG[stage]
    base = 0
    for k in data.ORDER if stage != "pilot" else keys:
        slots = catalog["people"][k]["slots"] if stage != "pilot" else 40
        if k == key:
            return base, slots
        base += slots + 1
    raise ValueError("unknown participant")


def subjects(stage, cache, catalog):
    for key in CONFIG[stage]:
        base, n = config_for(stage, catalog, key)
        masks, x = data.read(cache, key, catalog["people"][key])
        ok = masks[:n]
        yield key, base, ok, x[: np.count_nonzero(ok != data.UNSEEN)]


def packets(blocks, origin, tags):
    valid = np.flatnonzero(tags != data.UNSEEN)
    for j, y in enumerate(blocks):
        start = (origin + int(valid[j])) * NS
        for i, (a, b, c) in enumerate((y.astype(np.float64) / 128).tolist()):
            yield observer_recovery.encoded(dict(at_ns=start + i * P, torso=a, arm=b, leg=c))


def round_trip(proc, line):
    start = raw()
    ensure(proc.stdin.write(line) == len(line), "partial send")
    proc.stdin.flush()
    sent = raw()
    arrived, reply = observer_recovery.read(proc.stdout)
    ensure(reply["physical_authority"] is False, "unexpected command")
    return start, sent, arrived, reply


def usage():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return round(NS * (r.ru_stime + r.ru_utime))


def phase(root, store, cfg, tag, base, mask, x, record):
    folder = root / tag
    folder.mkdir(mode=0o700)
    n = len(mask)
    lines = list(packets(x, base, mask))
    rows = len(lines)
    ensure(0 < rows == len(x) * 25, "empty recording")
    times = np.full((rows, 4), -1, dtype="<i8")
    answers = []
    cursor = 0
    heard = 0
    latest = -1
    chain = hashlib.sha256()
    last = Mind.recover(SimpleNamespace(current=record)).living
    ready = last.through if last else -1
    first_cpu = usage()
    launch = raw()
    args = [sys.executable, "-m", "tfcd.life_feed", "--listen", "--receipts", "--store", str(store)]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            _, _, startup, reply = round_trip(proc, b'{"segment":true}\n')
            ensure(reply == dict(at_ns=ready, pending=0, physical_authority=False), "different opening")
            begin = raw() + 100_000_000
            for i, a in enumerate(mask):
                if a != data.UNSEEN:
                    for j in range(25):
                        offset = i * NS + j * P
                        wait(begin + offset)
                        seen, written, end, v = round_trip(proc, lines[cursor])
                        times[cursor] = offset, seen - begin, written - begin, end - begin
                        at = base * NS + offset
                        ensure(v["at_ns"] == at, "wrong acknowledgement")
                        if j < 24:
                            ensure(
                                v == dict(at_ns=at, pending=j + 1, physical_authority=False),
                                "premature commit",
                            )
                        else:
                            ensure(
                                v["mask"] == int(a)
                                and v["revision"] == record.generation + heard + 1
                                and v["segment"] == (latest < 0 or i - latest != 1)
                                and v["discarded"] == 0,
                                "wrong second",
                            )
                            heard += 1
                            latest = i
                            answers.append(v)
                        chain.update(observer_recovery.encoded(v))
                        cursor += 1
                wait(begin + (i + 1) * NS)
                if (i + 1) % cfg["beat"] == 0 or i + 1 == n:
                    print(
                        "beat",
                        tag,
                        i + 1,
                        n,
                        raw() - begin,
                        cursor,
                        heard,
                        answers[-1]["changes"] if answers else 0,
                        flush=True,
                    )
            elapsed = raw() - begin
            proc.stdin.close()
            ensure(
                proc.wait(timeout=20) == 0 and proc.stdout.read(1) == b"", "unexpected terminal response"
            )
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=12)
            np.save(folder / "interrupted.npy", times, allow_pickle=False)
            write(folder / "interrupted.json", dict(at=cursor, ack=answers))
            raise
    cost = usage() - first_cpu
    ensure(heard == len(x) and cursor == rows, "lost input")
    with journal(store) as writer:
        final = writer.current
        state = Mind.recover(writer)
        ensure(
            final.digest == answers[-1]["sha256"]
            and state.living.through == answers[-1]["at_ns"]
            and state.pack() == final.data
            and final.reserved == 0,
            "bad end of session",
        )
        (folder / "state.bin").write_bytes(final.encode())
    with lzma.open(folder / "elapsed.xz", "xb", preset=0) as fp:
        fp.write(times.tobytes())
    with lzma.open(folder / "replies.xz", "xb", preset=1) as fp:
        for a in answers:
            fp.write(observer_recovery.encoded(a))
    row = dict(
        key=tag,
        base=base,
        slots=n,
        rows=rows,
        opening=ready,
        elapsed=elapsed,
        resume=startup - launch,
        child_cpu=cost,
        input=hashlib.sha256(b"".join(lines)).hexdigest(),
        replies=chain.hexdigest(),
        before=record.digest,
        after=final.digest,
        files={k: digest(folder / k) for k in FILES},
    )
    write(folder / "part.json", row)
    return row, final


def acquire(cache, out, stage, prior):
    catalog = data.source(cache)
    cfg = settings(stage)
    before = sources()
    ensure((stage == "rest") == bool(prior), "only the second session needs the preceding journal")
    out.mkdir(mode=0o700)
    source = out / "source"
    source.mkdir(mode=0o700)
    for p in sorted((data.ROOT / "src" / "tfcd").glob("*.py")):
        shutil.copyfile(p, source / p.name)
    snapshot = {p.name: digest(p) for p in sorted(source.glob("*.py"))}
    store = out / "store"
    initialize(store)
    if prior:
        old = json.loads((prior / "record.json").read_bytes())
        ensure(
            old["settings"] == settings("first")
            and old["snapshot"] == snapshot
            and old["sources"] == before
            and old["input"] == digest(cache / "input.json"),
            "different source at continuation",
        )
        initial = (prior / data.FIRST[-1] / "state.bin").read_bytes()
        ensure(Record.decode(initial).digest == old["parts"][-1]["after"], "missing predecessor")
        # Only a freshly created, private test directory is populated here.
        with journal(store) as j:
            ensure(j.current.generation == 0, "nonempty store")
            with (store / "state").open("wb") as f:
                f.write(initial)
                f.flush()
                os.fsync(f.fileno())
    with journal(store) as writer:
        record = writer.current
    parts = []
    for key, base, mask, x in subjects(stage, cache, catalog):
        item, record = phase(out, store, cfg, key, base, mask, x, record)
        parts.append(item)
    ensure(before == sources(), "code changed during run")
    doc = dict(
        schema="tfcd.listen.clock.v1",
        settings=cfg,
        sources=before,
        snapshot=snapshot,
        input=digest(cache / "input.json"),
        parts=parts,
    )
    write(out / "record.json", doc)
    print(
        "complete",
        stage,
        sum(v["rows"] for v in parts),
        record.generation,
        record.tick,
        record.digest,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=CONFIG)
    parser.add_argument("--prior", type=Path)
    a = parser.parse_args()
    acquire(a.cache, a.output, a.stage, a.prior)
