"""Stop only the isolated Python children launched by this test on disposable journals."""

import argparse
import json
import lzma
import os
import signal
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import listen_clock

from tfcd import intake, journal
from tfcd.artifacts import digest, write
from tfcd.lab import Lab
from tfcd.life_feed import Reader
from tfcd.motion_stream import emit
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
OLD = 46
END = 54
CASES = ("volatile", "partial", "written", "file_sync", "rename", "directory_sync", "durable")
SCHEMA = "tfcd.intake.recovery.v1"


def sources():
    return listen_clock.sources() | {
        p: digest(ROOT / p)
        for p in ("tools/intake_recovery.py", "src/tfcd/intake.py", "research/INTAKE_PROTOCOL.md")
    }


def batch(first):
    return b"".join(
        json.dumps(
            dict(
                at_ns=n * 40_000_000,
                torso=[(-7 if n % 2 else 7) * ((n // 75) % 2), 0, 9],
                arm=[0, 0, 9],
                leg=[0, 0, 9],
            ),
            separators=(",", ":"),
        ).encode()
        + b"\n"
        for n in range(first * 25, END * 25)
    )


def child():
    from unittest.mock import patch

    key = sys.argv[2]
    ensure(key in CASES, "bad termination site")
    ready = Event()
    original_write = journal._write

    def halt():
        os.kill(os.getpid(), signal.SIGKILL)

    def wrapped(fd, record, hook):
        ensure(record.generation == OLD + 1 and ready.wait(10), "wrong checkpoint")

        def progress(point):
            hook(point)
            if point == key:
                halt()

        original_write(fd, record, progress)

    def post(d):
        emit(d)
        if d["kind"] == "volatile" and d["line"] == 100:
            ensure(d["queued"] == 4, "no backlog")
            if key == "volatile":
                halt()
            ready.set()
        if key == "durable" and d["kind"] == "durable":
            halt()

    with journal.journal(Path(sys.argv[1])) as owner, patch.object(journal, "_write", wrapped):
        intake.serve(Lab(owner, 200), sys.stdin.fileno(), post)
    raise RuntimeError("missed kill point")


def run_child(place, key, first):
    if key:
        command = [
            sys.executable,
            "-c",
            "import intake_recovery; intake_recovery.child()",
            str(place),
            key,
        ]
    else:
        command = [sys.executable, "-m", "tfcd.intake", "--store", str(place)]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        (str(ROOT / "src"), str(ROOT / "tools"), env.get("PYTHONPATH", ""))
    )
    proc = subprocess.run(command, input=batch(first), capture_output=True, timeout=40, env=env)
    ensure(
        proc.returncode == (-signal.SIGKILL if key else 0) and not proc.stderr,
        "bad termination " + str(proc.stderr[:220]),
    )
    return [json.loads(q) for q in proc.stdout.splitlines()]


def filtered(rows, start, stop, canonical, *, crashed=False):
    begin = rows[0]
    ensure(
        begin["kind"] == "start"
        and begin["revision"] == start
        and begin["sha256"] == canonical[start]["sha256"]
        and begin["through"] == canonical[start]["at_ns"],
        "did not resume",
    )
    queued = []
    target = start
    n = 0
    for row in rows[1:] if crashed else rows[1:-1]:
        ensure(row["physical_authority"] is False, "authority changed")
        if row["kind"] == "volatile":
            n += 1
            if n % 25 == 0:
                queued.append(n)
            ensure(
                row["line"] == n
                and row["queued"] == len(queued) <= 4
                and row["through"] == canonical[target]["at_ns"]
                and row["pending"] == n % 25
                and "sha256" not in row
                and row["at_ns"] == (25 * start + n - 1) * 40_000_000
                and row["complete"] == (n % 25 == 0),
                "unverified volatile receipt",
            )
        else:
            target += 1
            ensure(
                row["kind"] == "durable"
                and row["line"] == queued.pop(0)
                and {k: v for k, v in row.items() if k not in ("kind", "line")} == canonical[target],
                "wrong durable receipt",
            )
    ensure(n == (100 if crashed else (END - start) * 25) and target == stop, "unexpected reply count")
    if not crashed:
        ensure(
            not queued
            and rows[-1]["kind"] == "end"
            and rows[-1]["commits"] == END - start
            and rows[-1]["through"] == canonical[END]["at_ns"],
            "undrained receiver",
        )


def calculate():
    with TemporaryDirectory(prefix="tfcd-intake-check-") as folder:
        root = Path(folder)
        base = root / "sync"
        journal.initialize(base)
        reference = [None]
        with journal.journal(base) as owner:
            reader = Reader(Lab(owner, 200))
            for raw in batch(0).splitlines(keepends=True):
                response = reader.append(raw)
                if response is not None:
                    response.pop("confirmed")
                    reference.append(response)
                    if len(reference) == OLD + 1:
                        seed = owner.current.encode()
        raw = (base / "state").read_bytes()
        canonical = json.loads(json.dumps(reference))
        ensure(
            len(reference) == END + 1
            and reference[OLD + 1]["trial"]
            and sum(bool(x["trial"]) for x in reference[1 : OLD + 1]) == 0,
            "different autonomous trial",
        )

        def prepare(name):
            place = root / name
            place.mkdir(mode=0o700)
            with (place / "state").open("xb") as f:
                f.write(seed)
            (place / "state").chmod(0o600)
            return place

        control = prepare("normal")
        normal = run_child(control, None, OLD)
        filtered(normal, OLD, END, canonical)
        ensure(raw == (control / "state").read_bytes(), "uninterrupted mismatch")
        tests = {}
        for site in CASES:
            place = prepare(site)
            interrupted = run_child(place, site, OLD)
            ack = OLD + int(site == "durable")
            filtered(interrupted, OLD, ack, canonical, crashed=True)
            current = journal.Record.decode((place / "state").read_bytes())
            first = current.generation
            ensure(
                first == OLD + int(site in ("rename", "directory_sync", "durable"))
                and current.digest == canonical[first]["sha256"],
                "unexpected state on restart",
            )
            resumed = run_child(place, None, first)
            filtered(resumed, first, END, canonical)
            ensure(raw == (place / "state").read_bytes(), "retry changed terminal record")
            tests[site] = dict(before=interrupted, ack=ack, recovered=first, after=resumed)
        return dict(reference=canonical, control=normal, tests=tests)


def aggregate(trace):
    # Thread scheduling changes the interleaving of acknowledgments. Compare commits exactly.
    rows = trace["reference"]
    ensure(len(rows) == END + 1 and set(trace["tests"]) == set(CASES), "missing cases")
    filtered(trace["control"], OLD, END, rows)
    tests = {}
    for site in CASES:
        test = trace["tests"][site]
        filtered(test["before"], OLD, test["ack"], rows, crashed=True)
        filtered(test["after"], test["recovered"], END, rows)
        tests[site] = [test["ack"], test["recovered"], 25 * (END - test["recovered"])]
    return dict(
        sites=tests,
        trial=rows[OLD + 1]["trial"],
        commits=[row["sha256"] for row in rows[1:]],
        start=rows[OLD]["sha256"],
        end=rows[END]["sha256"],
    )


def audit(doc, path=None, *, replay=False):
    ensure(doc["schema"] == SCHEMA and doc["files"] == sources(), "different receiver")
    result = doc["results"]
    ensure(
        result["trial"]
        and len(result["commits"]) == END
        and result["commits"][OLD - 1] == result["start"]
        and result["commits"][-1] == result["end"]
        and set(result["sites"]) == set(CASES),
        "different starting point",
    )
    for name, (a, r, n) in result["sites"].items():
        ensure(
            a == OLD + int(name == "durable")
            and r == OLD + int(name in ("rename", "directory_sync", "durable"))
            and n == 25 * (END - r),
            "unverified recovery",
        )
    if path:
        log = path / "trace.xz"
        ensure(digest(log) == doc["trace"], "changed receipts")
        with lzma.open(log) as f:
            ensure(aggregate(json.load(f)) == result, "changed recovery")
    if replay:
        ensure(aggregate(calculate()) == result, "different recovery")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    a.folder.mkdir(mode=0o700)
    results = calculate()
    log = a.folder / "trace.xz"
    with lzma.open(log, "xb", preset=2) as f:
        f.write(
            json.dumps(
                results, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True
            ).encode()
        )
    doc = dict(schema=SCHEMA, files=sources(), results=aggregate(results), trace=digest(log))
    audit(doc, a.folder)
    write(a.folder / "report.json", doc)
    print(doc["results"]["trial"], doc["results"]["sites"], doc["results"]["end"])
