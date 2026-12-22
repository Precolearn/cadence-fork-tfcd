"""Guest side of host_energy.py. No PMU, FIFO or Linux bare-metal approval is inferred."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import sensor_energy as sensor
import strokes_eval as corpus
from host_energy import POLICIES, order

from tfcd.activity import WindowReader, read_weights
from tfcd.artifacts import BIN, DATA, HOME, SOURCES, digest, fixture, programs
from tfcd.ink import trace
from tfcd.mesh import Mesh
from tfcd.trace import Trace, ensure


def raw():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def boundary(i, engine):
    print(json.dumps(dict(index=i, engine=engine)), flush=True)
    ensure(input().removesuffix("\r") == "start", "start handshake")
    return time.monotonic_ns(), raw(), time.thread_time_ns()


def stop(clocks):
    adjusted, start, _ = clocks
    duration = raw() - start
    elapsed = time.monotonic_ns() - adjusted
    print(json.dumps(dict(event="end", guest_ns=duration, adjusted_ns=elapsed)), flush=True)
    ensure(input().removesuffix("\r") == "audit", "end handshake")


def common():
    return [str(DATA / "models.bin"), str(DATA / "inputs.bin"), "20", "6800"]


def controller_report(loc, engine):
    busy = int(engine == "full")
    t = Trace.read(loc)
    m = t.metrics
    expected = dict(
        core=2,
        end_core=2,
        train_core=4,
        groups=20,
        each=6800,
        worker=busy,
        stress=busy,
        fifo=0,
        park=1,
        warm=20_000,
        period=1_000_000,
        deadline_ns=1_000_000,
        tau=8_000_000,
        n=136000,
        pull=0,
        skipped=0,
        fault=0,
    )
    for key, value in expected.items():
        ensure(m[key] == value, "workload change " + key)
    _, _, target = fixture()
    correct = int((t.frames[:, 16].reshape(20, 10, 680) == target[:, None, :]).sum())
    replay = subprocess.run(
        [str(BIN / "tfcd-replay"), *common(), "8000000", str(busy)],
        cwd=loc,
        check=True,
        stdout=subprocess.PIPE,
        timeout=360,
    )
    rec = json.loads(replay.stdout)
    ensure(
        rec["frames"] == 136000
        and rec["feedback"] == m["updates"]
        and rec["versions"] == m["published"]
        and rec["mismatches"] == 0,
        "control mismatch",
    )
    return dict(
        count=m["n"],
        correct=correct,
        settings=expected,
        summary=t.summary(),
        replay=rec,
        files={f.name: digest(f) for f in sorted(loc.iterdir()) if f.is_file()},
    )


def control(loc, i, engine):
    path = loc / str(i)
    path.mkdir(mode=0o700)
    active = "1" if engine == "full" else "0"
    args = [
        str(BIN / "tfcd-probe"),
        *common(),
        "2",
        "4",
        active,
        active,
        "0",
        "1000000",
        "8000000",
        "0",
        "20000",
        "0",
    ]
    with (path / "native.log").open("xb") as log:
        start = boundary(i, engine)
        result = subprocess.run(
            args, cwd=path, timeout=195, stdout=log, stderr=subprocess.STDOUT, check=False
        )
        stop(start)
    result.check_returncode()
    return controller_report(path, engine)


def sleep_until(target):
    delta = target - raw()
    if delta > 0:
        time.sleep(delta * 1e-9)


def timings(n, period, observed):
    if period == 0:
        return {}
    ensure(len(observed) == n, "missing response")
    v = sorted(observed)
    return dict(
        period_ns=period,
        late=sum(t > period for t in observed),
        p50_ns=v[(n - 1) // 2],
        p999_ns=v[(999 * n - 1) // 1000],
        maximum_ns=v[-1],
    )


def classify(frames, mode, i, engine):
    reader = WindowReader(read_weights("pocket"), native=engine == "native")
    for x in frames[:128]:
        reader.classify(x)
    paced = mode == "sensor-paced"
    period = 1_000_000 if paced else 0
    count = sensor.N * (1 if paced else 8)
    log = bytearray(3 * count)
    observed = []
    t = 0
    clocks = boundary(i, engine)
    _, start, stamp = clocks
    for _ in range(count // sensor.N):
        for x in frames:
            if paced:
                due = start + t * period
                sleep_until(due)
            log[3 * t] = reader.classify(x)
            log[3 * t + 1] = log[3 * t + 2] = 1
            t += 1
            if paced:
                observed.append(raw() - due)
    if paced:
        sleep_until(start + count * period)
    cpu = time.thread_time_ns() - stamp
    stop(clocks)
    hashes = [
        hashlib.sha256(log[k : k + 3 * sensor.N]).hexdigest() for k in range(0, len(log), 3 * sensor.N)
    ]
    ensure(t == count and all(h == sensor.FINGERPRINT for h in hashes), "different activity predictions")
    return dict(count=count, cpu_ns=cpu, hashes=hashes, timing=timings(count, period, observed))


def pen(paths, i, engine):
    period = 10_000_000
    count = sum(map(len, paths))
    ensure(count == 776, "pen coverage")
    grids = [Mesh(32, dense=engine == "dense") for _ in paths]
    warm = Mesh(32, dense=engine == "dense")
    for update in paths[0][:10]:
        warm.step(update)
    observed = []
    hashes = [hashlib.sha256() for _ in paths]
    rounds = calls = writes = 0
    t = 0
    clocks = boundary(i, engine)
    _, start, stamp = clocks
    for path, grid, h in zip(paths, grids, hashes, strict=True):
        for x in path:
            due = start + t * period
            sleep_until(due)
            work = grid.step(x)
            h.update(grid.motors().tobytes())
            calls += work.evaluations
            writes += work.writes
            rounds += work.rounds
            observed.append(raw() - due)
            t += 1
    sleep_until(start + t * period)
    cpu = time.thread_time_ns() - stamp
    stop(clocks)
    ensure(t == count, "sample count")
    return dict(
        count=count,
        rounds=rounds,
        evaluations=calls,
        writes=writes,
        cpu_ns=cpu,
        hashes=[h.hexdigest() for h in hashes],
        timing=timings(count, period, observed),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("mode", choices=list(POLICIES))
    args = p.parse_args()
    mode = args.mode
    ensure({2, 4} <= os.sched_getaffinity(0), "need guest CPUs 2 and 4")
    ensure(
        os.environ.get("OPENBLAS_NUM_THREADS") == "1" and os.environ.get("OMP_NUM_THREADS") == "1",
        "single threads",
    )
    targets = {2, 4} if mode == "control" else {2}
    os.sched_setaffinity(0, targets)
    ensure(targets == os.sched_getaffinity(0), "affinity")
    fixture()
    config = dict(
        mode=mode,
        clock="CLOCK_MONOTONIC_RAW",
        clock_protocol=digest(Path(__file__).resolve().parents[1] / "research/HOST_CLOCK.md"),
        guest=platform.release(),
        logical=sorted(targets),
        sources=SOURCES,
        programs=programs(),
        workload=digest(Path(__file__)),
    )
    if mode == "control":
        args.output.mkdir(mode=0o700, parents=True)
    elif mode == "pen":
        _, people = corpus.read(args.cache / "strokes.zip")
        paths = [[{k: v} for k, v in trace(people[n]["arrow"]["medium", 1], 32)] for n in corpus.PEOPLE]
        config.update(mesh=digest(HOME / "libtfcd_mesh.so"), source=corpus.SHA)
    else:
        rows = sensor.inputs(args.cache / "motion.zip")
        config.update(source=sensor.pocket.SHA, model=digest(DATA / "pocket.bin"))
    print(json.dumps(config), flush=True)
    for i, engine in enumerate(order(mode)):
        if mode == "control":
            report = control(args.output, i, engine)
        elif mode == "pen":
            report = pen(paths, i, engine)
        else:
            report = classify(rows, mode, i, engine)
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
