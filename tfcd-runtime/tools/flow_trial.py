"""A recorded 25 Hz source, an isolated command, and a teacher who answers later."""

import argparse
import hashlib
import lzma
import shutil
import subprocess
import sys
import time
from pathlib import Path

import motion_source as signals
import motion_trial
import observer_recovery as process
import scout_eval

from tfcd.artifacts import digest, write
from tfcd.ingest import raw
from tfcd.trace import ensure

NS = 10**9
FRAME = 40_000_000
ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "research/FLOW_PROTOCOL.md"
CODE = ("tools/flow_trial.py", "tools/motion_trial.py", "tools/observer_recovery.py", PROTOCOL)
NAMES = signals.NAMES
DELAY = 3


def files():
    return scout_eval.files() | {k: digest(ROOT / k) for k in CODE}


def archive(path):
    source = path / "source"
    source.mkdir(mode=0o700)
    names = sorted((ROOT / "src" / "tfcd").glob("*.py"))
    for f in names:
        shutil.copyfile(f, source / f.name)
    return {f.name: digest(source / f.name) for f in names}


def settings(pilot):
    return dict(
        pilot=pilot,
        rate=25,
        delay=DELAY,
        beat=15 if pilot else 60,
        people=[4, 5] if pilot else list(signals.HOLD),
    )


def short(x, y, pilot):
    if pilot:
        return x[80:170], y[80:170]
    return x, y


def post(child, row):
    t = raw()
    ensure(child.stdin.write(row) == len(row), "command did not receive the whole line")
    return [t, raw()]


def listen(child):
    t, response = process.read(child.stdout)
    ensure(response["physical_authority"] is False, "unexpected authority")
    ensure(response["event"] not in ("gap", "invalid"), "invalid observation")
    return [t, response]


def collect(folder, store, metadata, x, labels, config, prior, *, pace=True):
    folder.mkdir(mode=0o700)
    rows = list(motion_trial.encoded(x))
    n = len(rows)
    person = metadata["person"]
    ensure(len(labels) * 25 == n, "missing time")
    call = [sys.executable, "-m", "tfcd.observe", "--store", str(store), "--queued"]
    if prior is None:
        call += ["--new", "public"]
    sent = []
    visits = []
    replies = []
    next_lesson = None
    boundary = None
    start = raw()
    with subprocess.Popen(call, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as child:
        try:
            opened = listen(child)
            ensure(opened[1]["event"] == "ready" and opened[1]["pending"] is None, "unexpected init")
            if prior is not None:
                ensure(opened[1]["sha256"] == prior, "recovery differed")
                t = post(child, b'{"segment":true}' + b"\n")
                boundary = [*t, *listen(child)]
                ensure(boundary[3]["event"] == "segment", "no fresh recording")
            begin = raw() + int(pace) * 100_000_000
            for i, packet in enumerate(rows):
                if pace:
                    motion_trial.wait(begin + i * FRAME)
                sent.append(post(child, packet))
                if i % 25 != 24:
                    if not pace:
                        # A functional preflight is deliberately excluded from timing results.
                        time.sleep(0.002)
                    continue
                k = (i + 1) // 25
                t, out = listen(child)
                visits.append([t, out])
                ensure(
                    out["event"] in ("state", "observation") and out["at_ns"] == i * FRAME,
                    "wrong response order",
                )
                if q := out.get("question"):
                    ensure(next_lesson is None, "asked twice")
                    next_lesson = [k, q["id"]]
                if next_lesson and k == min(next_lesson[0] + DELAY, n // 25):
                    asked, key = next_lesson
                    cls = int(labels[asked - 1])
                    word = NAMES[cls] if cls > 0 else None
                    reply = process.encoded(dict(reply=key, word=word))
                    sent_answer = post(child, reply)
                    t, result = listen(child)
                    ensure(result["event"] == ("learned" if word else "skipped"), "no decision")
                    replies.append([asked, k, cls, *sent_answer, t, result])
                    next_lesson = None
                if k % config["beat"] == 0 or i + 1 == n:
                    print("beat", person, k, n // 25, t - begin, len(replies), out["second"], flush=True)
            ensure(next_lesson is None, "unanswered question")
            finish = raw()
            child.stdin.close()
            saved = listen(child)
            ensure(saved[1]["event"] == "saved" and not saved[1]["pending"], "incomplete save")
            rc = child.wait(timeout=10)
            end = raw()
            ensure(rc == 0 and not child.stdout.read(1), "abnormal exit or extra response")
        except BaseException:
            write(
                folder / "interrupted.json", dict(start=start, sent=sent, visits=visits, replies=replies)
            )
            raise
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
    body = dict(
        start=start,
        opened=opened,
        boundary=boundary,
        begin=begin,
        sent=sent,
        visits=visits,
        replies=replies,
        finish=finish,
        saved=saved,
        end=end,
    )
    with lzma.open(folder / "trace.xz", "xb", preset=1) as z:
        z.write(scout_eval.dump(body) + b"\n")
    shutil.copyfile(store / "state", folder / "record.bin")
    record = dict(
        meta=metadata,
        rows=n,
        source=hashlib.sha256(b"".join(rows)).hexdigest(),
        live=pace,
        seconds=len(visits),
        lessons=len(replies),
        digest=saved[1]["sha256"],
        files={k: digest(folder / k) for k in ("trace.xz", "record.bin")},
    )
    write(folder / "run.json", record)
    return record


def trial(data, folder, pilot, preflight):
    ensure(not preflight or pilot, "preflight only supports pilot data")
    config = settings(pilot)
    folder.mkdir(mode=0o700)
    sources = files()
    saved = archive(folder)
    prior = None
    parts = []
    for meta, x, _, labels in signals.study(data, config["people"]):
        x, y = short(x, labels, pilot)
        part = collect(
            folder / str(meta["person"]), folder / "local", meta, x, y, config, prior, pace=not preflight
        )
        parts.append(part)
        prior = part["digest"]
    ensure(
        files() == sources and all(digest(ROOT / "src" / "tfcd" / k) == v for k, v in saved.items()),
        "source edited",
    )
    write(
        folder / "record.json",
        dict(
            config=config,
            sources=sources,
            code=saved,
            parts=parts,
            dataset=signals.SHA,
            preflight=preflight,
        ),
    )
    print("complete", sum(v["rows"] for v in parts), sum(v["lessons"] for v in parts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    trial(args.data, args.folder, args.pilot, args.preflight)
