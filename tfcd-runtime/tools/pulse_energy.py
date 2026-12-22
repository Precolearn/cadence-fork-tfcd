"""Windows EMI paired with a frozen set of 22,760 one-second decisions per replay."""

import argparse
import base64
import ctypes as ct
import hashlib
import json
import platform
import queue
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from zipfile import ZipFile

import host_energy as host

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "research"
METHOD = FOLDER / "PULSE_ENERGY_PROTOCOL.md"
ORDER = ("dense", "early", "early", "dense", "early", "dense", "dense", "early")
ITEMS = 22760
PERIOD = 1000000
check = host.check


def evidence():
    return json.loads((FOLDER / "evidence/pulse.json").read_bytes())


def expected(source):
    raw = b"".join(base64.b64decode(r["tests"]["68591"]["raw"], validate=True) for r in source["rows"])
    check(len(raw) == ITEMS * 4 and not any(raw[1::2]), "invalid reference")
    return raw[::2]


def stats(data):
    raw = base64.b64decode(data, validate=True)
    values = sorted(struct.unpack(f"<{ITEMS}q", raw))
    check(values[0] >= 0, "early release")
    return dict(
        minimum=values[0],
        p50=values[(50 * ITEMS - 1) // 100],
        p95=values[(95 * ITEMS - 1) // 100],
        p99=values[(99 * ITEMS - 1) // 100],
        p999=values[(999 * ITEMS - 1) // 1000],
        peak=values[-1],
        missed=sum(v > PERIOD for v in values),
    )


def workload():
    return {
        file: host.sha(ROOT / file)
        for file in (
            "tools/pulse_energy.py",
            "tools/host_energy.py",
            "native/pulse_trial.c",
            "native/pulse.c",
            "native/tfcd_pulse.h",
            "src/tfcd/pulse.py",
        )
    }


def settings(source, mode):
    check(mode in ("pace", "batch"), "rate")
    return dict(
        dataset=source["dataset"],
        mode=mode,
        series=68591,
        clock="CLOCK_MONOTONIC_RAW",
        period_ns=PERIOD if mode == "pace" else 0,
        passes=1 if mode == "pace" else 128,
        expected=hashlib.sha256(expected(source)).hexdigest(),
        memories=[item["sensor"] for item in source["rows"]],
        setup=source["totals"]["68591"]["patient"]["setup"],
        workload=workload(),
    )


def audit(doc, source):
    host.check_header(doc)
    meta = settings(source, doc["mode"])
    check(
        doc["pulse_protocol"] == host.sha(METHOD)
        and doc["recorder"] == host.sha(Path(host.__file__))
        and not doc["hardware_qualification"],
        "changed procedure",
    )
    check(all(doc["worker"].get(k) == v for k, v in meta.items()), "wrong worker or input")
    check(
        all(len(bytes.fromhex(doc["worker"][k])) == 32 for k in ("library", "runner", "readings")),
        "binary signatures",
    )
    counts = source["totals"]["68591"]["patient"]
    passes = meta["passes"]
    detail = []
    prev = 0
    output = hashlib.sha256(expected(source) * passes).hexdigest()
    prices = {k: [] for k in ORDER}
    for i, (row, name) in enumerate(zip(doc["windows"], ORDER, strict=True)):
        check(
            i == row["index"] and row["engine"] == name and row["samples"][0][0] > prev,
            "wrong trial order",
        )
        prev = row["samples"][-1][1]
        result = row["result"]
        check(
            result["count"] == ITEMS * passes and result["sha256"] == output and result["cpu_ns"] > 0,
            "changed outcomes",
        )
        check(
            result["compared"] == passes * counts["full" if name == "dense" else "compared"]
            and result["early"] == (passes * counts["early"] if name == "early" else 0),
            "different effort",
        )
        if meta["period_ns"]:
            check(
                stats(result["latency_i64"]) == result["lateness"] and row["guest_ns"] >= ITEMS * PERIOD,
                "invalid release accounting",
            )
        else:
            check(not result["latency_i64"] and result["lateness"] is None, "unexpected deadline")
        observed = host.energy(row["samples"], row["guest_ns"], result["count"])
        detail.append(observed)
        prices[name].append(observed["joules"])
    dense, early = prices["dense"], prices["early"]
    valid = not any(x["issues"] for x in detail)
    return dict(
        valid=valid,
        windows=detail,
        sum_ratio=sum(dense) / sum(early) if valid else None,
        extreme_ratio=min(dense) / max(early) if valid else None,
    )


def calculate(args):
    import continuous_eval
    import host_trial
    import numpy as np
    from stream_eval import signals

    from tfcd.artifacts import HOME
    from tfcd.journal import Record
    from tfcd.pulse import Memory, Search

    source = evidence()
    setup = settings(source, args.mode)
    check(host.sha(args.data) == setup["dataset"], "different raw data")
    jobs = []
    raw_hash = hashlib.sha256()
    with ZipFile(args.data) as z:
        for i, row in enumerate(source["rows"]):
            record = Record.decode((args.archive / f"{i + 1}.rec").read_bytes())
            check(record.digest == row["sensor"], "different memory")
            lookup = Search(Memory.restore(record.data))
            raw = signals(z, i)
            start, _, ids, _ = continuous_eval.schedule(i, 68591)
            data = np.ascontiguousarray(raw[ids].reshape(-1, 9)[start : start + 71125], dtype=np.float64)
            check(data.shape == (71125, 9) and len(row["words"]) == len(lookup.names), "input stride")
            raw_hash.update(data.astype("<f8", copy=False).tobytes())
            jobs.append((lookup, data, np.array(row["words"], dtype=np.uint8)))
    check(len(jobs) == 8, "missing participants")
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / "kernel.so"
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                "-fno-fast-math",
                "-ffp-contract=off",
                str(ROOT / "native/pulse_trial.c"),
                "-L",
                str(HOME),
                "-Wl,-z,defs",
                f"-Wl,-rpath,{HOME}",
                "-l:libtfcd_pulse.so",
                "-o",
                str(obj),
            ],
            check=True,
        )
        lib = ct.CDLL(str(obj))
        ptr, j = ct.c_void_p, ct.c_int
        lib.tfcd_pulse_window.argtypes = [ptr, ptr, ptr, j, j, ct.c_int64, ptr, ptr, ptr]
        lib.tfcd_pulse_window.restype = j
        setup.update(
            library=host.sha(HOME / "libtfcd_pulse.so"),
            runner=host.sha(obj),
            readings=raw_hash.hexdigest(),
        )
    passes = setup["passes"]
    out = np.empty((passes, 8, 2845, 2), dtype=np.uint8)
    expense = np.zeros((passes, 8, 2), dtype=np.int64)
    latency = np.zeros((8, 2845), dtype=np.int64)
    inputs = expected(source)

    def execute(n, fast, stamp=0):
        for r in range(n):
            for index, (learner, data, mapping) in enumerate(jobs):
                release = stamp + index * 2845 * PERIOD if stamp else 0
                check(
                    lib.tfcd_pulse_window(
                        learner._bank,
                        data.ctypes.data,
                        mapping.ctypes.data,
                        len(mapping),
                        int(fast),
                        release,
                        out[r, index].ctypes.data,
                        latency[index].ctypes.data,
                        expense[r, index].ctypes.data,
                    )
                    == 0,
                    "native trial error",
                )
        if stamp:
            host_trial.sleep_until(stamp + ITEMS * PERIOD)

    for fast in (False, True):
        execute(1, fast)
        check(out[0].tobytes() == inputs, "incorrect warm-up")
    print(json.dumps(setup), flush=True)
    if args.warmup:
        return
    for index, name in enumerate(ORDER):
        out.fill(255)
        expense.fill(-1)
        latency.fill(-1)
        clocks = host_trial.boundary(index, name)
        execute(passes, name == "early", clocks[1] if args.mode == "pace" else 0)
        used = time.thread_time_ns() - clocks[2]
        host_trial.stop(clocks)
        result = out.tobytes()
        check(result == inputs * passes, "changed vote")
        timecode = (
            base64.b64encode(latency.astype("<i8").tobytes()).decode("ascii")
            if args.mode == "pace"
            else ""
        )
        print(
            json.dumps(
                dict(
                    count=ITEMS * passes,
                    sha256=hashlib.sha256(result).hexdigest(),
                    cpu_ns=used,
                    compared=int(expense[:, :, 0].sum()),
                    early=int(expense[:, :, 1].sum()),
                    latency_i64=timecode,
                    lateness=stats(timecode) if timecode else None,
                )
            ),
            flush=True,
        )


def measure(args):
    path = args.output
    check(
        not path.exists() and not path.with_suffix(".partial").exists() and args.command,
        "choose unused output",
    )
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    channel = host.Meter()
    child = None
    try:
        doc = dict(
            schema=host.SCHEMA,
            columns=host.COLUMNS,
            meter=channel.info,
            protocol=host.sha(host.PROTOCOL),
            recorder=host.sha(Path(host.__file__)),
            pulse_protocol=host.sha(METHOD),
            mode=args.mode,
            host=platform.platform(),
            hardware_qualification=False,
            physical_authority=False,
            windows=[],
        )
        host.check_header(doc)
        process = subprocess.Popen(
            [*args.command, args.mode],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=1,
            text=True,
            encoding="utf-8",
        )
        child = process
        messages = queue.Queue()

        def receive():
            for line in process.stdout:
                messages.put(line)
            messages.put(None)

        threading.Thread(target=receive, daemon=True).start()

        def get(t=420):
            value = messages.get(timeout=t)
            check(value, "guest process terminated")
            return json.loads(value)

        doc["worker"] = get()
        check(
            all(doc["worker"].get(k) == v for k, v in settings(evidence(), args.mode).items()),
            "paired worker mismatch",
        )
        with path.with_suffix(".partial").open("x", encoding="ascii") as f:
            print(json.dumps({k: v for k, v in doc.items() if k != "windows"}), file=f, flush=True)
            for i, kind in enumerate(ORDER):
                check(get() == dict(index=i, engine=kind), "process alignment lost")
                start = [channel.sample()]
                process.stdin.write("start\n")
                process.stdin.flush()
                while True:
                    try:
                        measured = get(0.1)
                        break
                    except queue.Empty:
                        start.append(channel.sample())
                        check(start[-1][1] - start[0][0] < 210 * 10**9, "workload timeout")
                start.append(channel.sample())
                check(measured.pop("event") == "end", "wrong meter boundary")
                process.stdin.write("audit\n")
                process.stdin.flush()
                result = get()
                row = dict(index=i, engine=kind, samples=start, result=result, **measured)
                print(json.dumps(row), file=f, flush=True)
                doc["windows"].append(row)
                reading = host.energy(start, row["guest_ns"], result["count"])
                print(
                    args.mode,
                    i,
                    kind,
                    round(reading["joules"] or 0, 4),
                    "J",
                    reading["issues"],
                    flush=True,
                )
        check(process.wait(timeout=45) == 0, "worker failed")
        doc["analysis"] = audit(doc, evidence())
        with path.open("x", encoding="ascii") as f:
            print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
        print("Ratio", doc["analysis"]["sum_ratio"])
    finally:
        if child and child.poll() is None:
            child.terminate()
            child.wait(timeout=30)
        channel.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    worker = commands.add_parser("worker")
    worker.add_argument("data", type=Path)
    worker.add_argument("archive", type=Path)
    worker.add_argument("--warmup", action="store_true")
    worker.add_argument("mode", choices=("pace", "batch"))
    worker.set_defaults(function=calculate)
    windows = commands.add_parser("measure")
    windows.add_argument("mode", choices=("pace", "batch"))
    windows.add_argument("output", type=Path)
    windows.add_argument("command", nargs=argparse.REMAINDER)
    windows.set_defaults(function=measure)
    args = parser.parse_args()
    args.function(args)
