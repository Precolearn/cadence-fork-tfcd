"""Drive isolated tfcd.observe children at 25 Hz. Kill only these children at named acknowledgments."""

import argparse
import base64
import json
import lzma
import select
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from tfcd.artifacts import digest, write
from tfcd.ingest import raw
from tfcd.journal import Record
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
PERIOD = 40_000_000
SOURCES = (
    "observe",
    "life",
    "senses",
    "rhythm",
    "motion_stream",
    "movement",
    "attention",
    "scout",
    "ingest",
    "journal",
    "field",
)
BATCHES = ((0, 1500), (0, 0), (1500, 1675), (1500, 3750), (0, 0))
NAMES = ("起伏", "揮手")
PLAN = "research/OBSERVER_RECOVERY_PROTOCOL.md"


def same(a, b, why):
    ensure(json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), why)


def sample(i):
    mask = (0, 1, 2, 1)[i // 250 % 4]

    def xyz(bit):
        return [2 * (-1) ** i if mask & bit else 0, 0, 9.8]

    return dict(at_ns=i * PERIOD, torso=xyz(1), arm=xyz(2), leg=xyz(4))


def encoded(v):
    return (json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def stats(x, period):
    values = sorted(x)
    return dict(
        n=len(x),
        median_ns=values[(len(x) - 1) // 2],
        p99_ns=values[(99 * len(x) - 1) // 100],
        max_ns=max(x),
        over_period=sum(v > period for v in x),
    )


def read(pipe):
    ensure(select.select([pipe], [], [], 12)[0], "child failed to respond")
    body = pipe.readline(65537)
    when = raw()
    ensure(body.endswith(b"\n") and len(body) <= 65536, "invalid child reply")
    return when, json.loads(body)


def execute(path, n, start, stop, period):
    args = [sys.executable, "-m", "tfcd.observe", "--store", str(path), "--queued"]
    if n == 1:
        args.extend(["--new", "raw"])
    if n == 5:
        args.append("--status")
    samples = [encoded(sample(i)) for i in range(start, stop)]
    stamps = []
    received = []
    reply = None
    since = raw()
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as p:
        try:
            ready, header = read(p.stdout)
            begin = raw() + 80_000_000
            for j, line in enumerate(samples):
                when = begin + j * period
                while (left := when - raw()) > 0:
                    time.sleep(left / 1_000_000_000)
                sent = raw()
                ensure(p.stdin.write(line) == len(line), "short input")
                stamps.append([sent, raw()])
                if j % 25 == 24:
                    received.append(read(p.stdout))
            if n in (2, 4):
                q = header["pending"] if n == 2 else received[-1][1]["question"]
                lesson = encoded(dict(reply=q["id"], word=NAMES[int(n == 4)]))
                issued = raw()
                ensure(p.stdin.write(lesson) == len(lesson), "short answer")
                at, response = read(p.stdout)
                reply = [issued, at, response]
            if n <= 3:
                p.kill()
                ended = None
            else:
                p.stdin.close()
                ended = read(p.stdout) if n == 4 else None
            rc = p.wait(timeout=10)
            ensure(not p.stdout.read(1), "unaccounted tail")
        finally:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=5)
    body = (path / "state").read_bytes()
    return dict(
        start=since,
        ready=ready,
        header=header,
        begin=begin,
        stamps=stamps,
        received=received,
        reply=reply,
        ended=ended,
        rc=rc,
        record=base64.b64encode(body).decode(),
    )


def content(out):
    return {k: digest(out / "source" / (k + ".py")) for k in SOURCES}


def measure(directory, pilot):
    source = directory / "source"
    source.mkdir()
    for name in SOURCES:
        shutil.copyfile(ROOT / "src/tfcd" / (name + ".py"), source / (name + ".py"))
    period = 2_000_000 if pilot else PERIOD
    rows = []
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "closed"
        for i, (a, b) in enumerate(BATCHES, 1):
            row = execute(root, i, a, b, period)
            print(i, row["rc"], len(row["received"]), row["header"]["seconds"], flush=True)
            rows.append(row)
    with lzma.open(directory / "process.xz", "xb", preset=2) as f:
        f.write(encoded(rows))


def assert_safe(result):
    ensure(result["physical_authority"] is False and result["event"] != "invalid", "action or error")


def score(directory, pilot):
    with lzma.open(directory / "process.xz") as f:
        rows = json.load(f)
    period = 2_000_000 if pilot else PERIOD
    observed = []
    delay = []
    sent = []
    requests = []
    done = []
    outcomes = []
    lessons = []
    previous = None
    opened = []
    for n, ((lo, hi), r) in enumerate(zip(BATCHES, rows, strict=True), 1):
        ensure(r["rc"] == (-signal.SIGKILL if n <= 3 else 0), "unexpected termination")
        h = r["header"]
        assert_safe(h)
        ensure(h["event"] == ("status" if n == 5 else "ready"), "wrong launch")
        ensure(
            h["seconds"] == [0, 60, 60, 60, 150][n - 1]
            and h["words"] == list(NAMES[: (0, 0, 1, 1, 2)[n - 1]]),
            "bad recovery",
        )
        if previous:
            ensure(h["sha256"] == previous.digest, "committed state differs on reopening")
        opened.append(h["seconds"])
        if n == 2:
            same(h["pending"], rows[0]["received"][-1][1]["question"], "different open question")
        else:
            ensure(h["pending"] is None, "stale question")
        ensure(r["start"] < r["ready"] < r["begin"], "launch clock")
        stamps = r["stamps"]
        ensure(len(stamps) == hi - lo and len(r["received"]) * 25 == hi - lo, "wrong sample count")
        last = r["ready"]
        for j, (a, b) in enumerate(stamps):
            due = r["begin"] + j * period
            ensure(last <= a <= b and a >= due, "invalid send timing")
            sent.append(a - due)
            last = b
            if j % 25 != 24:
                continue
            at, out = r["received"][j // 25]
            assert_safe(out)
            sec = (lo + j + 1) // 25
            ensure(
                at >= b
                and out["second"] == sec
                and out["at_ns"] == (lo + j) * PERIOD
                and out["observed"] == (0, 1, 2, 1)[(sec - 1) // 10 % 4],
                "altered observation",
            )
            ensure(out["seconds_in_view"] == min(5, 1 + j // 25), "crossed a process boundary")
            ensure(
                out["saved_through_second"] == max(lo // 25, sec // 60 * 60, 150 if sec == 150 else 0),
                "wrong persisted prefix",
            )
            if "question" in out:
                ensure(out["question"]["second"] == sec, "wrong question")
                requests.append(sec)
            if out["event"] == "state":
                ensure(("outcome" in out) == (j >= 50), "cross-file forecast")
                if "outcome" in out:
                    outcomes.append(out["outcome"])
            else:
                ensure(out["event"] == "observation", "unexpected row")
            delay.append(at - a)
            observed.append(at - due)
            last = at
        latest = h["sha256"]
        if r["received"]:
            latest = r["received"][-1][1]["sha256"]
        if n in (2, 4):
            a, b, out = r["reply"]
            assert_safe(out)
            word = NAMES[int(n == 4)]
            answered = out["episode"]
            ensure(
                a >= last
                and b >= a
                and out["event"] == "learned"
                and answered["word"] == word
                and answered["second"] == requests[-1]
                and out["pending"] is None,
                "wrong teaching response",
            )
            ensure(out["replay"]["guess"] == word, "failed same-example recall")
            lessons.append([word, answered["second"]])
            done.append(b - a)
            latest = out["sha256"]
        else:
            ensure(r["reply"] is None, "unexpected answer")
        if n == 4:
            _, footer = r["ended"]
            assert_safe(footer)
            ensure(
                footer["event"] == "saved"
                and footer["sha256"] == latest
                and not footer["uncommitted_seconds"],
                "unconfirmed close",
            )
        else:
            ensure(r["ended"] is None, "unexpected clean shutdown")
        saved = Record.decode(base64.b64decode(r["record"], validate=True))
        ensure(saved.digest == latest, "state not durable through process death")
        state = json.loads(saved.data)["senses"]
        ensure(
            state["trail"][0] == (60 if n <= 3 else 150)
            and state["through"] == (1500 if n <= 3 else 3750) * PERIOD - PERIOD,
            "wrong disk time",
        )
        ensure(
            [q[2] for q in state["lessons"]] == [item[0] for item in lessons], "incorrect durable words"
        )
        ensure(bool(state["ticket"]) == (n == 1), "question survival mismatch")
        if n in (3, 5):
            ensure(saved == previous, "unexpected write")
        previous = saved
    same(requests, [60, 150], "unexpected questions")
    same(rows[2]["received"][-1][1], rows[3]["received"][6][1], "different replay without teaching")
    return dict(
        schema="tfcd.observation-recovery.v1",
        pilot=pilot,
        sources=content(directory),
        plan=digest(ROOT / PLAN),
        code=digest(Path(__file__)),
        archive=digest(directory / "process.xz"),
        period_ns=period,
        kills=3,
        power_cycles=0,
        opened=opened,
        requests=requests,
        lessons=lessons,
        replayed_seconds=7,
        states=outcomes,
        send=stats(sent, period),
        reply=stats(delay, period),
        deadline=stats(observed, period),
        teach_ns=done,
    )


def audit(doc, pilot=False, folder=None):
    ensure(
        doc["schema"] == "tfcd.observation-recovery.v1"
        and doc["pilot"] is pilot
        and doc["code"] == digest(Path(__file__))
        and doc["plan"] == digest(ROOT / PLAN),
        "different observer test",
    )
    ensure(
        doc["kills"] == 3
        and not doc["power_cycles"]
        and doc["opened"] == [0, 60, 60, 60, 150]
        and doc["period_ns"] == (2000000 if pilot else PERIOD),
        "process accounting",
    )
    ensure(
        doc["requests"] == [60, 150]
        and doc["replayed_seconds"] == 7
        and doc["lessons"] == [["起伏", 60], ["揮手", 150]],
        "lesson accounting",
    )
    for k in ("send", "reply", "deadline"):
        v = doc[k]
        ensure(
            v["n"] == (3925 if k == "send" else 157)
            and 0 <= v["median_ns"] <= v["p99_ns"] <= v["max_ns"]
            and 0 <= v["over_period"] <= v["n"],
            "incorrect timing",
        )
    if folder is not None:
        same(score(folder, pilot), doc, "inconsistent observation record")
        same(json.loads((folder / "report.json").read_bytes()), doc, "archived process report changed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    args.folder.mkdir(mode=0o700)
    measure(args.folder, args.pilot)
    result = score(args.folder, args.pilot)
    write(args.folder / "report.json", result)
    audit(result, args.pilot, args.folder)
    print(result["deadline"], result["teach_ns"])


if __name__ == "__main__":
    main()
