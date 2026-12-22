"""Simultaneous native S1/S2 and completed UCI HAR transitions. A diagnostic, never certification."""

import argparse
import ctypes as ct
import hashlib
import io
import json
import multiprocessing
import os
import resource
import subprocess
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import har_eval
import numpy as np
from cue_eval import transition

from tfcd.activity import features
from tfcd.artifacts import HOME, digest, fixture, programs
from tfcd.consolidation import Archive
from tfcd.journal import Record, initialize, journal
from tfcd.trace import ensure

BASE = Path(__file__).resolve().parents[1]
PROTOCOL = BASE / "research/DUET_PROTOCOL.md"
EXAMPLE = BASE / "research/evidence/cues.json"
SOURCE = BASE / "native/duet.c"
COUNT = 117632
BLOCK = 4096
ORDER = (False, True, True, False)
PERIOD = 1000000
FIELDS = [
    "decisions",
    "correct",
    "late",
    "at_entry",
    "local",
    "stale",
    "dispatch_ns",
    "core_ns",
    "response_ns",
    "upper",
    "consumed",
    "pending_upper",
    "depth",
    "micro_ns",
    "aborts",
    "over",
    "core_total",
    "micro_total",
    "raw_ns",
    "s1_cpu_ns",
    "s2_cpu_ns",
]
PEAKS = {"dispatch_ns", "core_ns", "response_ns", "upper", "pending_upper", "depth", "micro_ns"}


def consume_features(bank, x, y, t, training):
    i, off = divmod(t, 16)
    history, target = transition(x[i], 4 * off)
    training.update(history[::2].astype("<f8").tobytes())
    training.update(target.astype("<f8").tobytes())
    training.update(bytes([int(y[i])]))
    bank.insert(int(y[i]), features(history))


def read(path):
    ensure(digest(path) == har_eval.SHA, "bad HAR file")
    with ZipFile(path) as outer, ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
        train, y, people = har_eval.load(z, "train")
        test, v, others = har_eval.load(z, "test")
    ensure(not people & others and train.shape == (7352, 128, 3) and len(y) == 7352, "split")
    for w in train, y, test, v:
        w.setflags(write=False)
    return train, y, test, v


def signals(x, y, n):
    result = np.empty((len(x), 16, 4), dtype="<f8")
    for k in range(16):
        chunk = x[:, k * 4 : k * 4 + 64, :]
        result[:, k, :3] = np.mean(chunk, axis=1)
        result[:, k, 3] = np.linalg.norm(chunk, axis=2).mean(axis=1)
    values = result.reshape(-1, 4)[:n]
    targets = np.repeat((y < 3).astype("u1"), 16)[:n]
    ensure(
        values.flags.c_contiguous
        and values.shape == (n, 4)
        and np.all(np.abs(values) < 128)
        and targets.shape == (n,),
        "wrong inputs",
    )
    values.setflags(write=False)
    targets.setflags(write=False)
    return values, targets


def recall(book, test, labels, reference):
    h = hashlib.sha256(np.asarray(reference["query_indices"], dtype="<u2").tobytes())
    good = 0
    decisions = hashlib.sha256()
    for i, k in reference["query_indices"]:
        window, future = transition(test[i], k)
        h.update(window[::2].astype("<f8").tobytes())
        h.update(future.astype("<f8").tobytes())
        h.update(bytes([int(labels[i])]))
        chosen = book.choose(features(window))
        good += int(chosen == labels[i])
        decisions.update(bytes([chosen]))
    ensure(h.hexdigest() == reference["query_sha256"], "changed questions")
    return dict(n=len(reference["query_indices"]), correct=good, decisions=decisions.hexdigest())


def load_lib(dst):
    programs()
    so = dst / "libduet.so"
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-Wl,-z,now",
            "-Wl,-z,defs",
            "-shared",
            "-fPIC",
            "-pthread",
            str(SOURCE),
            "-L" + str(HOME),
            "-Wl,-rpath," + str(HOME),
            "-l:libtfcd_s1.so",
            "-lm",
            "-o",
            str(so),
        ],
        check=True,
    )
    lib = ct.CDLL(str(so))
    lib.duet_run.argtypes = [ct.c_void_p] * 7 + [ct.c_uint64] * 2 + [ct.c_uint] * 3 + [ct.c_uint64]
    lib.duet_run.restype = ct.c_int
    lib.duet_ready.argtypes = []
    lib.duet_ready.restype = ct.c_uint64
    lib.duet_ack.argtypes = [ct.c_uint64]
    lib.duet_ack.restype = ct.c_int
    lib.duet_cancel.argtypes = []
    lib.duet_cancel.restype = None
    lib.tfcd_size.argtypes = [ct.c_uint]
    lib.tfcd_size.restype = ct.c_size_t
    return lib


def arena(lib):
    sizes = [lib.tfcd_size(i) for i in range(3)]
    ensure(all(0 < n < 4 * 1024 * 1024 for n in sizes), "unexpected arena size")
    memory = [ct.create_string_buffer(n + 63) for n in sizes]
    address = [(ct.addressof(block) + 63) & ~63 for block in memory]
    return memory, address


def rss():
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGESIZE")


def combine(blocks):
    row = Counter()
    for values in blocks:
        for k, v in values.items():
            row[k] = max(row[k], v) if k in PEAKS else row[k] + v
    return dict(row)


def run(path, dest, cores, active, config):
    n, period, overload = config
    reference = json.loads(EXAMPLE.read_bytes())
    models, _, _ = fixture()
    training = hashlib.sha256()
    x, y, test, v = read(path)
    values, targets = signals(x, y, n)
    h = hashlib.sha256(values.tobytes() + targets.tobytes()).hexdigest()
    out = np.zeros(((n + BLOCK - 1) // BLOCK, len(FIELDS)), dtype=np.uint64)
    with tempfile.TemporaryDirectory() as loc:
        root = Path(loc)
        lib = load_lib(root)
        raw, addresses = arena(lib)
        ensure(lib.duet_ready() == 0 and lib.duet_ack(1) == -1, "early release")
        store = root / "memory"
        initialize(store)
        bank = Archive(6, 80)
        cpu, slow, cold = cores
        os.sched_setaffinity(0, {cold})
        ensure(os.sched_getaffinity(0) == {cold}, "cold owner placement")
        status = []

        def worker():
            status.append(
                lib.duet_run(
                    models.ctypes.data,
                    *addresses,
                    values.ctypes.data,
                    targets.ctypes.data,
                    out.ctypes.data,
                    n,
                    len(out),
                    cpu,
                    slow,
                    int(active),
                    period,
                )
            )

        leader = threading.Thread(target=worker, name="duet-s1")
        saved = []
        i = 0
        with journal(store) as disk:
            before = rss()
            start_cpu = time.thread_time_ns()
            leader.start()
            try:
                if overload or not active:
                    leader.join(timeout=300)
                    ensure(not leader.is_alive(), "timeout")
                while active and not overload and i < n:
                    ready = lib.duet_ready()
                    ensure(i <= ready <= n, "unordered frontier")
                    if ready == i:
                        if not leader.is_alive() and lib.duet_ready() == i:
                            raise ValueError(f"native controller stopped at {i}, {status}")
                        time.sleep(0.004)
                        continue
                    end = min(ready, i + 64, (i // BLOCK + 1) * BLOCK)
                    while i < end:
                        consume_features(bank, x, y, i, training)
                        i += 1
                    if i % BLOCK == 0 or i == n:
                        started = time.perf_counter_ns()
                        record = disk.publish(i, bank.pack())
                        restored = Record.decode((store / "state").read_bytes())
                        ensure(restored == record and restored.tick == i, "disk commit")
                        bank = Archive.unpack(restored.data)
                        elapsed = time.perf_counter_ns() - started
                        stat = (store / "state").stat()
                        saved.append(
                            dict(
                                i=i,
                                serial=record.generation,
                                previous=record.parent.hex(),
                                receipt=record.digest,
                                commit_ns=elapsed,
                                sizes=[bank.nbytes, len(record.data), stat.st_size],
                                blocks_512=stat.st_blocks,
                                rss=rss(),
                            )
                        )
                    ensure(lib.duet_ack(i) == 0, "bad commit acknowledgement")
                leader.join(timeout=3)
                ensure(not leader.is_alive(), "native thread did not stop")
            finally:
                if leader.is_alive():
                    lib.duet_cancel()
                    leader.join()
            elapsed = time.thread_time_ns() - start_cpu
            after = rss()
            high = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            if overload:
                ensure(
                    status == [5] and lib.duet_ready() == BLOCK and not saved, "did not stop on capacity"
                )
                encode(dest, dict(overload=True, ready=lib.duet_ready(), status=status[0]))
                return
            ensure(status == [0] and lib.duet_ready() == n, "native result")
            ensure(
                not active or (i == n and saved[-1]["receipt"] == disk.current.digest),
                "bad final archive",
            )
            ensure(lib.duet_ack(n + 1) == -1, "advance beyond end")
        rows = [dict(zip(FIELDS, a, strict=True)) for a in out.tolist()]
        result = dict(
            active=active,
            n=n,
            period=period,
            signals=h,
            processed=i,
            blocks=rows,
            totals=combine(rows),
            saved=saved,
            cold_cpu_ns=elapsed,
            rss_before=before,
            rss_after=after,
            high_bytes=high,
            arenas=[ct.sizeof(d) for d in raw],
            fixture_bytes=sum(t.nbytes for t in [x, y, test, v, values, targets, models]),
            controller_status=status[0],
            core=list(cores),
        )
        if active:
            with journal(store) as disk:
                loaded = Archive.unpack(disk.current.data)
                ensure(int(loaded.data["count"].sum()) == n, "missing observations")
                result.update(
                    training=training.hexdigest(),
                    archive=disk.current.digest,
                    recall=recall(loaded, test, v, reference),
                )
        encode(dest, result)


def encode(path, obj):
    with path.open("x", encoding="utf-8") as f:
        print(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)


def validate(row, ref, active, n, period):
    counts = row["totals"]
    ensure(
        row["active"] is active
        and row["n"] == n
        and row["controller_status"] == 0
        and row["period"] == period
        and row["processed"] == n * active,
        "invalid run",
    )
    ensure(
        len(row["blocks"]) == (n + BLOCK - 1) // BLOCK and counts == combine(row["blocks"]), "bad totals"
    )
    for index, b in enumerate(row["blocks"]):
        amount = min(BLOCK, n - index * BLOCK)
        ensure(
            set(b) == set(FIELDS) and all(type(v) is int and v >= 0 for v in b.values()), "invalid metric"
        )
        ensure(
            b["decisions"] == amount + int(index == len(row["blocks"]) - 1)
            and b["consumed"] == amount
            and b["at_entry"] <= b["late"] <= b["decisions"]
            and (b["response_ns"] > period) == bool(b["late"])
            and b["response_ns"] >= max(b["core_ns"], b["dispatch_ns"])
            and b["dispatch_ns"] <= b["response_ns"]
            and b["over"] <= amount
            and b["aborts"] <= b["over"]
            and b["stale"] + b["local"] <= b["decisions"]
            and b["pending_upper"] <= BLOCK * active,
            "block totals",
        )
    ensure(
        counts["decisions"] == n + 1
        and counts["correct"] <= n
        and counts["consumed"] == n
        and 0 < counts["depth"] <= counts["upper"] <= BLOCK
        and counts["raw_ns"] > 0,
        "event totals",
    )
    ensure(
        row["rss_before"] > 0
        and row["rss_after"] > 0
        and row["high_bytes"] > 0
        and row["cold_cpu_ns"] > 0,
        "RSS",
    )
    if not active:
        ensure(not row["saved"] and "archive" not in row and "recall" not in row, "control wrote")
        return
    ensure(len(row["saved"]) == len(row["blocks"]), "commits missing")
    prev = Record(0, 0, 0, bytes(32), b"").digest
    for j, r in enumerate(row["saved"], 1):
        ensure(
            r["serial"] == j
            and r["i"] == min(j * BLOCK, n)
            and r["previous"] == prev
            and r["sizes"] == ref["storage_array_payload_file"]
            and r["blocks_512"] > 0
            and r["commit_ns"] > 0
            and r["rss"] > 0,
            "changed receipt",
        )
        prev = r["receipt"]
    ensure(prev == row["archive"] and row["recall"]["n"] == ref["queries"], "last snapshot")
    if n == COUNT:
        ensure(
            prev == ref["archive_sha256"]
            and row["recall"]["correct"] == ref["archive"]
            and row["training"] == ref["training_sha256"],
            "different memory or data",
        )


def audit(doc, ref):
    pilot = doc["pilot"]
    ensure(
        type(pilot) is bool and doc["schema"] == "tfcd.duet.v1" and len(set(doc["core"])) == 3,
        "wrong mode",
    )
    n, period = (8208, 500000) if pilot else (COUNT, PERIOD)
    order = ORDER[:2] if pilot else ORDER
    ensure(
        doc["protocol"] == digest(PROTOCOL)
        and doc["source"] == digest(SOURCE)
        and doc["dataset"] == har_eval.SHA
        and not doc["hardware_qualification"]
        and doc["reference"] == digest(EXAMPLE),
        "bad conditions",
    )
    examples = doc["rows"]
    if pilot:
        ensure(doc["overload"] == dict(overload=True, ready=BLOCK, status=5), "missing overload result")
    for row, active in zip(examples, order, strict=True):
        validate(row, ref, active, n, period)
        ensure(
            row["core"] == doc["core"]
            and row["signals"] == examples[0]["signals"]
            and row["arenas"] == examples[0]["arenas"],
            "changed trial",
        )
    ensure(len({r["recall"]["decisions"] for r in examples if r["active"]}) == 1, "changed labels")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("--cores", type=int, nargs=3, default=[2, 4, 6])
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    ensure(
        len(set(args.cores)) == 3 and set(args.cores) <= os.sched_getaffinity(0),
        "choose available distinct cores",
    )
    ensure(not args.output.exists(), "new path required")
    rows = []
    reference = json.loads(EXAMPLE.read_bytes())
    doc = dict(
        schema="tfcd.duet.v1",
        protocol=digest(PROTOCOL),
        source=digest(SOURCE),
        dataset=har_eval.SHA,
        reference=digest(EXAMPLE),
        hardware_qualification=False,
        core=args.cores,
        pilot=args.pilot,
        rows=rows,
    )
    n, period = (8208, 500000) if args.pilot else (COUNT, PERIOD)
    trials = [(flag, (n, period, False)) for flag in (ORDER[:2] if args.pilot else ORDER)]
    if args.pilot:
        trials.append((True, (BLOCK + 100, 100000, True)))
    for j, (active, config) in enumerate(trials):
        target = args.output.with_suffix(f".window-{j}")
        child = multiprocessing.get_context("spawn").Process(
            target=run, args=(args.har, target, args.cores, active, config)
        )
        print("window", j, "enabled", active, "mode", config, flush=True)
        child.start()
        child.join(360)
        if child.is_alive():
            child.terminate()
            child.join()
            raise TimeoutError("test worker")
        ensure(child.exitcode == 0, "trial failed")
        row = json.loads(target.read_bytes())
        if config[2]:
            doc["overload"] = row
            print("blocked", row)
        else:
            validate(row, reference, active, n, period)
            print("checked", row["totals"], flush=True)
            rows.append(row)
    audit(doc, reference)
    encode(args.output, doc)


if __name__ == "__main__":
    main()
