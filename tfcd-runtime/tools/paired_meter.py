"""A paired CPU package experiment. The guest controls only the timed computation."""

import json
import platform
import queue
import subprocess
import threading
from pathlib import Path

import host_energy as host
from host_energy import check

TIMING = Path(__file__).resolve().parents[1] / "research/PAIRED_CLOCK.md"


def sequence(a, b):
    return a, b, b, a, b, a, a, b


def analyse(doc, expected, engines, validate):
    host.check_header(doc)
    check(
        doc["recorder"] == host.sha(Path(host.__file__)) and doc["bridge"] == host.sha(Path(__file__)),
        "different meter",
    )
    check(doc["worker"] == expected, "wrong worker or source")
    check(
        doc["timing"] == host.sha(TIMING) and expected["clock"] == "CLOCK_MONOTONIC_RAW",
        "wrong time reference",
    )
    seen = 0
    costs = {k: [] for k in engines}
    details = []
    for i, (row, kind) in enumerate(zip(doc["windows"], sequence(*engines), strict=True)):
        check(row["index"] == i and row["engine"] == kind and row["samples"][0][0] > seen, "out of order")
        seen = row["samples"][-1][1]
        elapsed = row["guest_ns"]
        check(type(row["adjusted_ns"]) is int and row["adjusted_ns"] > 0, "missing diagnostic clock")
        result = row["result"]
        check(0 < result["cpu_ns"] <= elapsed + 20_000_000, "invalid CPU time")
        validate(kind, result, elapsed)
        energy = host.energy(row["samples"], elapsed, result["count"])
        limit = 20_000_000 + elapsed // 100
        for clock in ("host_ns", "meter_ns"):
            if abs(energy[clock] - elapsed) >= limit:
                energy["issues"].append(clock + " differs from raw")
        energy["adjusted_delta_ns"] = row["adjusted_ns"] - elapsed
        energy["adjusted_agrees"] = abs(energy["adjusted_delta_ns"]) < limit
        costs[kind].append(energy["joules"])
        details.append(energy)
    clean = not any(x["issues"] for x in details)
    first, second = (costs[k] for k in engines)
    return dict(
        windows=details,
        adjusted_outside=sum(not x["adjusted_agrees"] for x in details),
        valid=clean,
        sum_ratio=sum(first) / sum(second) if clean else None,
        extreme_ratio=min(first) / max(second) if clean else None,
    )


def collect(path, mode, command, expected, engines, analyse_doc):
    partial = path.with_suffix(".partial")
    check(
        command and path != partial and not path.exists() and not partial.exists(),
        "fresh meter file required",
    )
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    meter = host.Meter()
    try:
        doc = dict(
            schema=host.SCHEMA,
            columns=host.COLUMNS,
            meter=meter.info,
            protocol=host.sha(host.PROTOCOL),
            timing=host.sha(TIMING),
            recorder=host.sha(Path(host.__file__)),
            bridge=host.sha(Path(__file__)),
            host=platform.platform(),
            mode=mode,
            physical_authority=False,
            hardware_qualification=False,
            windows=[],
        )
        host.check_header(doc)
        with subprocess.Popen(
            [*command, mode], stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", bufsize=1
        ) as task:
            inbox = queue.Queue()

            def read():
                for line in task.stdout:
                    inbox.put(line)
                inbox.put(None)

            threading.Thread(target=read, daemon=True).start()

            def receive(timeout=360):
                row = inbox.get(timeout=timeout)
                check(row, "interrupted paired measurement")
                return json.loads(row)

            def signal(word):
                task.stdin.write(word + "\n")
                task.stdin.flush()

            try:
                doc["worker"] = receive()
                check(doc["worker"] == expected, "mismatched calculation")
                with partial.open("x", encoding="ascii") as f:
                    print(
                        json.dumps({k: v for k, v in doc.items() if k != "windows"}), file=f, flush=True
                    )
                    for i, name in enumerate(sequence(*engines)):
                        check(receive() == dict(index=i, engine=name), "wrong measurement order")
                        samples = [meter.sample()]
                        signal("start")
                        while True:
                            try:
                                elapsed = receive(0.1)
                                break
                            except queue.Empty:
                                samples.append(meter.sample())
                                check(samples[-1][1] - samples[0][0] < 250 * 10**9, "measurement timeout")
                        samples.append(meter.sample())
                        check(elapsed.pop("event") == "end", "wrong response")
                        signal("audit")
                        result = receive()
                        window = dict(index=i, engine=name, samples=samples, result=result, **elapsed)
                        print(json.dumps(window), file=f, flush=True)
                        doc["windows"].append(window)
                        price = host.energy(samples, window["guest_ns"], result["count"])
                        print(
                            mode,
                            i,
                            name,
                            round(price["joules"] or 0, 4),
                            "J",
                            price["issues"],
                            flush=True,
                        )
                check(task.wait(timeout=50) == 0, "worker failed")
            finally:
                if task.poll() is None:
                    task.terminate()
                    task.wait(timeout=30)
        doc["analysis"] = analyse_doc(doc)
        with path.open("x", encoding="ascii") as f:
            print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
        print("Window sum ratio", doc["analysis"]["sum_ratio"], flush=True)
    finally:
        meter.close()


def check_archive(src, doc):
    check(json.loads(src.read_bytes()) == doc, "different meter document")
    h, *measurements = [json.loads(row) for row in src.with_suffix(".partial").read_bytes().splitlines()]
    check(
        h == {k: v for k, v in doc.items() if k not in ("windows", "analysis")}
        and measurements == doc["windows"],
        "changed raw sample file",
    )
