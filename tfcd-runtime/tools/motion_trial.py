"""Clocked transfer with a read-only public teacher and independent input and teaching lanes."""

import argparse
import hashlib
import lzma
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import motion_source
import numpy as np
import scout_eval

from tfcd.artifacts import digest, write
from tfcd.ingest import Ingress, raw
from tfcd.journal import journal
from tfcd.motion_data import foundation
from tfcd.motion_stream import Classroom, Stream, start
from tfcd.scout import Reader
from tfcd.trace import ensure

NS = 10**9
PERIOD = 40_000_000
ROOT = Path(__file__).resolve().parents[1]
PILOT_PEOPLE = (4, 5)


def files():
    extra = ["tools/motion_trial.py", "research/MOTION_STREAM_PROTOCOL.md"]
    extra.extend("src/tfcd/" + k + ".py" for k in ("motion_stream", "ingest", "journal", "field"))
    return scout_eval.files() | {k: digest(ROOT / k) for k in extra}


def settings(pilot, quick):
    ensure(not quick or pilot, "short period only for debugging")
    return dict(
        pilot=pilot,
        quick=quick,
        period=2_000_000 if quick else PERIOD,
        beat=125 if pilot else 1500,
        people=list(PILOT_PEOPLE if pilot else motion_source.HOLD),
    )


def wait(due):
    while (left := due - raw()) > 0:
        time.sleep(left / NS)


def encoded(samples):
    for index, (torso, arm, leg) in enumerate(
        (samples.reshape(-1, 3, 3).astype(np.float64) / 128).tolist()
    ):
        yield scout_eval.dump(dict(at_ns=index * PERIOD, torso=torso, arm=arm, leg=leg)) + b"\n"


def acquire(directory, store, config, tag, samples, reference):
    directory.mkdir(mode=0o700)
    rows = list(encoded(samples))
    n = len(rows)
    checkpoint = config["beat"]
    period = config["period"]
    person = tag["person"]
    responses = []
    submissions = []
    events = []
    pending = []
    timings = np.full((n, 4), -1, dtype="<i8")
    ensure(n == len(reference) * 25, "unexpected source length")

    def output(result):
        nonlocal asked
        t = raw() - t0
        kind = result["event"]
        ensure(result["physical_authority"] is False, "unexpected command")
        if kind == "observation":
            evt = dict(result)
            q = result.get("question")
            if q:
                ensure(not asked and not pending, "concurrent questions")
                asked = q
                evt["question"] = {k: v for k, v in q.items() if k != "id"}
            events.append([t, evt])
        else:
            ensure(kind in ("skipped", "learned") and pending, "unexpected answer")
            responses.append([t, pending.pop(), result])

    def consume(packet):
        nonlocal asked
        index = packet.index
        times = timings[index]
        times[0] = packet.ready - t0
        times[1] = raw() - t0
        room.accept(packet.payload)
        times[2] = raw() - t0
        if asked is not None:
            location = asked["from_ns"] // NS
            ensure((index + 1) % 25 == 0 and 0 <= location <= index // 25, "invalid question")
            value = int(reference[location])
            answer = dict(reply=asked["id"], word=motion_source.NAMES[value] if value > 0 else None)
            asked = None
            pending.append(location)
            submissions.append([index, location, value, raw() - t0])
            room.accept(scout_eval.dump(answer) + b"\n")
        times[3] = raw() - t0
        j = index + 1
        if j % checkpoint == 0 or j == n:
            print(
                "beat",
                person,
                j,
                n,
                int(times[3]),
                len(events),
                len(submissions),
                len(responses),
                flush=True,
            )

    asked = None
    ready = raw()
    with journal(store) as writer, ThreadPoolExecutor(max_workers=1) as pool:
        stream = Stream(writer)
        resumed = raw() - ready
        before = stream.receipt()
        initial = scout_eval.vote_digest(stream.reader)
        room = Classroom(stream, pool, output)
        cpu = time.process_time_ns()
        try:
            with Ingress(consume, limit=2048).running() as lane:
                t0 = raw() + 100_000_000
                for index, row in enumerate(rows):
                    wait(t0 + period * index)
                    lane.post(row)
            room.join()
        except BaseException:
            np.save(directory / "interrupted.npy", timings, allow_pickle=False)
            write(
                directory / "interrupted.json",
                dict(events=events, answers=responses, submissions=submissions),
            )
            raise
        duration = raw() - t0
        cpu = time.process_time_ns() - cpu
        ensure(
            not pending and asked is None and lane.completed == lane.accepted == n,
            "undrained observations",
        )
        after = stream.receipt()
        final = scout_eval.vote_digest(stream.reader)
        (directory / "memory.bin").write_bytes(writer.current.data)
    with journal(store) as owner:
        clean = Stream(owner)
        ensure(
            clean.receipt() == after and scout_eval.vote_digest(clean.reader) == final,
            "changed on restart",
        )
    with lzma.open(directory / "elapsed.xz", "xb", preset=0) as f:
        f.write(timings.tobytes())
    with lzma.open(directory / "events.xz", "xb", preset=0) as f:
        f.write(
            scout_eval.dump(
                dict(events=events, replies=responses, submissions=submissions, labels=reference.tolist())
            )
            + b"\n"
        )
    result = dict(
        person=person,
        tag=tag,
        rows=n,
        sha256=hashlib.sha256(b"".join(rows)).hexdigest(),
        resume_ns=resumed,
        before=before,
        after=after,
        from_tree=initial,
        to_tree=final,
        seconds=len(events),
        asks=len(submissions),
        cpu_ns=cpu,
        duration_ns=duration,
        peak=lane.peak,
        max_wait_ns=lane.max_wait_ns,
        files={k: digest(directory / k) for k in ("elapsed.xz", "events.xz", "memory.bin")},
    )
    write(directory / "run.json", result)
    return result


def trial(data, folder, pilot, quick):
    config = settings(pilot, quick)
    sources = files()
    folder.mkdir(mode=0o700)
    store = folder / "local"
    start(store, Reader.build(foundation()))
    parts = []
    for tag, x, _, y in motion_source.study(data, config["people"]):
        if pilot:
            x, y = x[80:120], y[80:120]
        parts.append(acquire(folder / str(tag["person"]), store, config, tag, x, y))
    ensure(files() == sources, "motion implementation changed during replay")
    write(
        folder / "record.json",
        dict(config=config, sources=sources, dataset=motion_source.SHA, parts=parts),
    )
    print("complete", sum(v["rows"] for v in parts), sum(v["asks"] for v in parts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--quick", action="store_true")
    opt = parser.parse_args()
    trial(opt.data, opt.folder, opt.pilot, opt.quick)
