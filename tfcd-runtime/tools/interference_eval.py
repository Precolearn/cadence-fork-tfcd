"""Background compression versus 1 ms control. Frozen by research/INTERFERENCE_PROTOCOL.md."""

import argparse
import ctypes as ct
import hashlib
import json
import multiprocessing
import os
import random
import resource
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
from duet_eval import (
    BLOCK,
    COUNT,
    EXAMPLE,
    FIELDS,
    SOURCE,
    arena,
    combine,
    consume_features,
    encode,
    load_lib,
    read,
    recall,
    rss,
    signals,
)
from fault_eval import demand, save
from feedback_eval import bootstrap_ci, holm, signflip_p

from tfcd.artifacts import digest, fixture
from tfcd.consolidation import Archive
from tfcd.journal import Record, initialize, journal

BASE = Path(__file__).resolve().parents[1]
PROTOCOL = BASE / "research/INTERFERENCE_PROTOCOL.md"
SENTINEL_SRC = BASE / "native/sentinel.c"
ARMS = ("off", "sham", "cpu", "disk", "full", "hog")
ACTIVE = {"off": 0, "hog": 0, "sham": 1, "cpu": 1, "disk": 1, "full": 1}
WORKER_ARMS = {"sham", "cpu", "disk", "full"}
DISK_ARMS = {"disk", "full"}
FEATURE_ARMS = {"cpu", "full"}
PERIOD = 1_000_000
POLL = 0.004
ACK_SPAN = 64
ORDER_SEED = 20261222
HOG_BUSY = 0.003
HOG_PERIOD = 0.050
RING_MAX = 2048
CONTRASTS = (("full", "off"), ("sham", "off"), ("cpu", "sham"), ("disk", "sham"))
FIXED = bytes(len(Archive(6, 80).pack()))
WARM_EVENTS = 64
JOIN_S = 300


@contextmanager
def monitored(binary, cores, arm, root):
    """Hog (positive control) and host jitter monitor around the timed part only."""
    result = {}
    stopfile = root / "sentinel.stop"
    hog = start_hog(cores[0]) if arm == "hog" else None
    try:
        sentinel = start_sentinel(binary, cores[3], stopfile)
        try:
            yield result
        finally:
            result.update(stop_sentinel(sentinel, stopfile))
    finally:
        if hog is not None:
            stop_hog(*hog)


def exact_rss():
    """Resident bytes. /proc/self/statm lags by whole per-CPU batches, so it hides small growth."""
    for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
        if line.startswith("Rss:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("no Rss in smaps_rollup")


def compile_sentinel(dst):
    binary = dst / "sentinel"
    subprocess.run(
        [
            "gcc",
            "-O2",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(SENTINEL_SRC),
            "-o",
            str(binary),
        ],
        check=True,
    )
    return binary


def pin(core):
    os.sched_setaffinity(0, {core})
    demand(os.sched_getaffinity(0) == {core}, "placement")


def hog_loop(core, ready, stop):
    pin(core)
    parent = os.getppid()
    ready.set()
    # Also stop when the window process dies, or the hog would spin forever.
    while not stop.is_set() and os.getppid() == parent:
        start = time.perf_counter()
        while time.perf_counter() - start < HOG_BUSY:
            pass
        remain = HOG_PERIOD - (time.perf_counter() - start)
        if remain > 0:
            stop.wait(remain)


def start_hog(core):
    ctx = multiprocessing.get_context("spawn")
    ready, stop = ctx.Event(), ctx.Event()
    proc = ctx.Process(target=hog_loop, args=(core, ready, stop))
    proc.start()
    demand(ready.wait(10), "hog ready")
    return proc, stop


def stop_hog(proc, stop):
    stop.set()
    proc.join(5)
    if proc.is_alive():
        proc.terminate()
        proc.join()


def start_sentinel(binary, core, stopfile):
    proc = subprocess.Popen(
        [str(binary), str(core), str(stopfile)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    demand(proc.stdout.readline().strip() == "ready", "sentinel ready")
    return proc


def stop_sentinel(proc, stopfile):
    Path(stopfile).write_text("stop", encoding="ascii")
    out, err = proc.communicate(timeout=10)
    demand(proc.returncode == 0, f"sentinel exit {err}")
    return json.loads(out.strip().splitlines()[-1])


def offline_archive(x, y, n):
    bank = Archive(6, 80)
    training = hashlib.sha256()
    for i in range(n):
        consume_features(bank, x, y, i, training)
    return bank.pack(), training.hexdigest()


def warmup(root, x, y):
    store = root / "warm"
    initialize(store)
    bank = Archive(6, 80)
    training = hashlib.sha256()
    for i in range(WARM_EVENTS):
        consume_features(bank, x, y, i, training)
    with journal(store) as disk:
        record = disk.publish(WARM_EVENTS, bank.pack())
        restored = Record.decode((store / "state").read_bytes())
        demand(restored == record, "warmup commit")
        Archive.unpack(restored.data)


def memory_commit(bank, tick, generation, parent):
    record = Record(generation, 0, tick, parent, bank.pack())
    restored = Record.decode(record.encode())
    demand(restored == record and restored.tick == tick, "cpu record")
    return restored, Archive.unpack(restored.data)


def file_commit(store, disk, payload, tick):
    started = time.perf_counter_ns()
    record = disk.publish(tick, payload)
    restored = Record.decode((store / "state").read_bytes())
    demand(restored == record and restored.tick == tick, "disk commit")
    stat = (store / "state").stat()
    return record, restored, time.perf_counter_ns() - started, stat


def note_commit(saved, tick, record, payload, elapsed, file_size, blocks, long=False):
    array = len(payload) - 4
    saved.append(
        dict(
            i=tick,
            serial=record.generation,
            previous=record.parent.hex(),
            receipt=record.digest,
            commit_ns=elapsed,
            sizes=[array, len(payload), file_size],
            blocks_512=blocks,
            rss=rss(),
            # Costs about 0.2 ms, so only the long window pays for it.
            exact_rss=exact_rss() if long and not saved else None,
        )
    )


def drain_ready(lib, leader, i, n, status):
    ready = lib.duet_ready()
    demand(i <= ready <= n, "unordered frontier")
    if ready == i:
        if not leader.is_alive() and lib.duet_ready() == i:
            raise ValueError(f"native controller stopped at {i}, {status}")
        time.sleep(POLL)
        return None
    return min(ready, i + ACK_SPAN, (i // BLOCK + 1) * BLOCK)


def start_native(lib, models, addresses, values, targets, out, n, cores, active, status):
    s1, s2 = cores[0], cores[1]

    def native():
        status.append(
            lib.duet_run(
                models.ctypes.data,
                *addresses,
                values.ctypes.data,
                targets.ctypes.data,
                out.ctypes.data,
                n,
                len(out),
                s1,
                s2,
                int(active),
                PERIOD,
            )
        )

    leader = threading.Thread(target=native, name="duet-s1")
    leader.start()
    return leader


def stop_native(lib, leader):
    if leader.is_alive():
        lib.duet_cancel()
        leader.join()


def boundary(arm, store, disk, bank, tick, chain, saved, long):
    generation, parent = chain
    started = time.perf_counter_ns()
    if arm == "cpu":
        record, bank = memory_commit(bank, tick, generation + 1, parent)
        note_commit(saved, tick, record, record.data, time.perf_counter_ns() - started, 0, 0)
        return bank, (record.generation, bytes.fromhex(record.digest))
    if arm == "disk":
        record, restored, elapsed, stat = file_commit(store, disk, FIXED, tick)
        note_commit(saved, tick, record, restored.data, elapsed, stat.st_size, stat.st_blocks)
        return bank, chain
    if arm == "full":
        payload = bank.pack()
        record, restored, elapsed, stat = file_commit(store, disk, payload, tick)
        note_commit(saved, tick, record, restored.data, elapsed, stat.st_size, stat.st_blocks, long)
        return Archive.unpack(restored.data), chain
    return bank, chain


def pump(lib, leader, arm, store, disk, bank, x, y, n, status):
    training = hashlib.sha256()
    saved = []
    chain = (0, bytes(32))
    i = 0
    while i < n:
        end = drain_ready(lib, leader, i, n, status)
        if end is None:
            continue
        while i < end:
            if arm in FEATURE_ARMS:
                consume_features(bank, x, y, i, training)
            i += 1
        if i % BLOCK == 0 or i == n:
            bank, chain = boundary(arm, store, disk, bank, i, chain, saved, n == COUNT)
        demand(lib.duet_ack(i) == 0, "bad commit acknowledgement")
    return i, bank, saved


def check_features(arm, store, bank, x, y, n, test, labels, reference):
    packed, train_hex = offline_archive(x, y, n)
    extra = dict(training=train_hex, archive_bytes=len(packed))
    if arm == "cpu":
        demand(bank.pack() == packed, "archive differs from offline prefix")
        return extra
    with journal(store) as live:
        demand(live.current.data == packed, "archive differs from offline prefix")
        loaded = Archive.unpack(live.current.data)
        extra["archive"] = live.current.digest
        extra["training"] = train_hex
        if n == COUNT:
            demand(int(loaded.data["count"].sum()) == n, "missing observations")
            extra["recall"] = recall(loaded, test, labels, reference)
    return extra


def finish_arm(lib, status, out, n, saved, before, after, start_cpu, raw, processed):
    demand(status == [0] and lib.duet_ready() == n, f"native result {status}")
    demand(lib.duet_ack(n + 1) == -1, "advance beyond end")
    rows = [dict(zip(FIELDS, row, strict=True)) for row in out.tolist()]
    totals = combine(rows)
    demand(totals["consumed"] == n and totals["upper"] < RING_MAX, "events or ring")
    return dict(
        totals=totals,
        blocks=rows,
        saved=saved,
        rss_before=before,
        rss_after=after,
        high_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        controller_status=status[0],
        processed=processed,
        cold_cpu_ns=time.thread_time_ns() - start_cpu,
        arenas=[ct.sizeof(buf) for buf in raw],
    )


def execute_arm(
    root, models, x, y, test, labels, values, targets, out, cores, arm, n, active, reference, binary
):
    lib = load_lib(root)
    raw, addresses = arena(lib)
    demand(lib.duet_ready() == 0 and lib.duet_ack(1) == -1, "early release")
    pin(cores[2])
    if arm in WORKER_ARMS:
        warmup(root, x, y)
    store = root / "memory"
    if arm in DISK_ARMS:
        initialize(store)
    bank = Archive(6, 80)
    before = exact_rss()
    status = []
    saved, processed = [], 0
    owner = journal(store) if arm in DISK_ARMS else nullcontext()
    # Only the timed part is monitored, so that every arm has the same exposure.
    with owner as disk, monitored(binary, cores, arm, root) as watch:
        start_cpu = time.thread_time_ns()
        leader = start_native(lib, models, addresses, values, targets, out, n, cores, active, status)
        try:
            if active:
                processed, bank, saved = pump(lib, leader, arm, store, disk, bank, x, y, n, status)
            leader.join(timeout=3 if active else JOIN_S)
            demand(not leader.is_alive(), "native thread did not stop")
        finally:
            stop_native(lib, leader)
    after = exact_rss()
    result = finish_arm(lib, status, out, n, saved, before, after, start_cpu, raw, processed)
    result["sentinel"] = watch
    if arm in FEATURE_ARMS:
        result.update(check_features(arm, store, bank, x, y, n, test, labels, reference))
    return result


def run_window(job):
    path, dest, cores, arm, n, binary, block, position = job
    models, _, _ = fixture()
    x, y, test, labels = read(Path(path))
    values, targets = signals(x, y, n)
    reference = json.loads(EXAMPLE.read_bytes())
    out = np.zeros(((n + BLOCK - 1) // BLOCK, len(FIELDS)), dtype=np.uint64)
    with tempfile.TemporaryDirectory() as loc:
        try:
            result = execute_arm(
                Path(loc),
                models,
                x,
                y,
                test,
                labels,
                values,
                targets,
                out,
                cores,
                arm,
                n,
                ACTIVE[arm],
                reference,
                binary,
            )
        except Exception as error:
            failed = dict(arm=arm, block=block, position=position, n=n, error=repr(error))
            encode(Path(dest + ".failed"), dict(failed, blocks=out.tolist()))
            raise
        result.update(
            arm=arm,
            block=block,
            position=position,
            n=n,
            core=list(cores),
            active=ACTIVE[arm],
        )
        encode(Path(dest), result)


def window_order(blocks):
    rng = random.Random(ORDER_SEED)
    plan = []
    for block in range(blocks):
        arms = list(ARMS)
        rng.shuffle(arms)
        for position, arm in enumerate(arms):
            plan.append((block, position, arm))
    return plan


def validate_window(row, arm, n):
    demand(row["arm"] == arm and row["n"] == n and row["controller_status"] == 0, "window header")
    demand(len(row["blocks"]) == (n + BLOCK - 1) // BLOCK, "block count")
    demand(row["totals"] == combine(row["blocks"]), "totals")
    for block in row["blocks"]:
        ok = set(block) == set(FIELDS) and all(type(v) is int and v >= 0 for v in block.values())
        demand(ok, "fields")
    demand(row["totals"]["consumed"] == n and row["totals"]["upper"] < RING_MAX, "consume")
    demand(row["rss_before"] > 0 and row["rss_after"] > 0 and row["high_bytes"] > 0, "rss")
    demand({"wakes", "late", "max_ns"} <= set(row["sentinel"]), "sentinel")
    if arm in DISK_ARMS or arm == "cpu":
        demand(len(row["saved"]) == len(row["blocks"]), "commits")
    if arm in {"off", "hog", "sham"}:
        demand(row["saved"] == [], "unexpected commits")


def metric_late(row):
    return 10_000 * row["totals"]["late"] / row["totals"]["decisions"]


def metric_core(row):
    return row["totals"]["core_total"] / row["totals"]["decisions"]


def metric_entry(row):
    return 10_000 * row["totals"]["at_entry"] / row["totals"]["decisions"]


def block_metric(rows, arm, blocks, fn):
    by = {(r["block"], r["arm"]): r for r in rows}
    return [fn(by[(b, arm)]) for b in range(blocks)]


def contrast(rows, left, right, blocks, fn, seed):
    left_v = block_metric(rows, left, blocks, fn)
    right_v = block_metric(rows, right, blocks, fn)
    diffs = [a - b for a, b in zip(left_v, right_v, strict=True)]
    mean, lo, hi = bootstrap_ci(diffs, seed, 51)
    return dict(mean=mean, ci95=[lo, hi], p=signflip_p(diffs), diffs=diffs)


def verdict_rule2(full_off, hog_sensitive):
    lo, hi = full_off["ci95"]
    if hi <= 1.0:
        return "no substantial" if hog_sensitive else "insensitive"
    if lo > 0.0:
        return "interference"
    return "inconclusive"


def analyze(rows):
    demand(rows, "no windows")
    blocks = 1 + max(r["block"] for r in rows)
    arms = sorted({r["arm"] for r in rows})
    metrics = {}
    for arm in arms:
        metrics[arm] = dict(
            late_per_10k=block_metric(rows, arm, blocks, metric_late),
            core_ns=block_metric(rows, arm, blocks, metric_core),
            entry_per_10k=block_metric(rows, arm, blocks, metric_entry),
        )
    primary, secondary = {}, {name: {} for name in ("core_ns", "entry_per_10k")}
    pvalues = []
    for left, right in CONTRASTS:
        key = f"{left}-{right}"
        primary[key] = contrast(rows, left, right, blocks, metric_late, 1)
        secondary["core_ns"][key] = contrast(rows, left, right, blocks, metric_core, 2)
        secondary["entry_per_10k"][key] = contrast(rows, left, right, blocks, metric_entry, 3)
        pvalues.append(primary[key]["p"])
    for key, adj in zip(primary, holm(pvalues), strict=True):
        primary[key]["p_holm"] = adj
    hog = contrast(rows, "hog", "off", blocks, metric_late, 4)
    hog_sensitive = hog["ci95"][0] > 0.0
    full_late = sum(r["totals"]["late"] for r in rows if r["arm"] == "full")
    return dict(
        metrics=metrics,
        primary=primary,
        secondary=secondary,
        hog_off=hog,
        hog_sensitive=hog_sensitive,
        rule2=verdict_rule2(primary["full-off"], hog_sensitive),
        rule2_detectable=primary["full-off"]["ci95"][0] > 0.0,
        rule3_pass=full_late == 0,
        full_late=full_late,
        blocks=blocks,
    )


def conclude(grid, long):
    """Both parts together. A late event in the long full window also blocks a pass."""
    current = digest(PROTOCOL)
    demand(grid["protocol"] == current and long["protocol"] == current, "protocol changed")
    demand((grid["blocks"], grid["n"]) == (16, 16384), "not the full grid")
    demand(len(grid["rows"]) == 96 and long["window"]["n"] == COUNT, "incomplete evidence")
    result = analyze(grid["rows"])
    long_late = long["window"]["totals"]["late"]
    return dict(
        analysis=result,
        long_late=long_late,
        rule3_pass=result["rule3_pass"] and long_late == 0,
    )


def spawn_window(har, dest, cores, arm, n, binary, block, position):
    job = (str(har), str(dest), tuple(cores), arm, n, str(binary), block, position)
    child = multiprocessing.get_context("spawn").Process(target=run_window, args=(job,))
    child.start()
    child.join(360)
    if child.is_alive():
        child.terminate()
        child.join()
        raise TimeoutError("window")
    demand(child.exitcode == 0, "window failed")
    return json.loads(Path(dest).read_bytes())


def run_long(har, output, cores, binary):
    dest = output.with_name(output.name + ".window-long")
    try:
        row = spawn_window(har, dest, cores, "full", COUNT, binary, 0, 0)
        validate_window(row, "full", COUNT)
    except Exception as error:
        save(output.with_name(output.name + ".failed"), dict(arm="full", n=COUNT, error=repr(error)))
        raise
    reference = json.loads(EXAMPLE.read_bytes())
    sizes = {tuple(item["sizes"]) for item in row["saved"]}
    demand(sizes == {tuple(reference["storage_array_payload_file"])}, "file length")
    demand(row.get("archive") == reference["archive_sha256"], "archive hash")
    demand(row["recall"]["n"] == reference["queries"], "recall n")
    demand(row["recall"]["correct"] == reference["archive"], "recall hits")
    demand(len(row["saved"]) == 29, "commits")
    return dict(
        window=row,
        late=row["totals"]["late"],
        rule3_pass=row["totals"]["late"] == 0,
        rss_growth=row["rss_after"] - row["rss_before"],
        rss_growth_after_first=row["rss_after"] - row["saved"][0]["exact_rss"],
        file_sizes=[item["sizes"][2] for item in row["saved"]],
        protocol=digest(PROTOCOL),
    )


def run_grid(har, output, cores, blocks, n, binary):
    rows = []
    for index, (block, position, arm) in enumerate(window_order(blocks)):
        dest = output.with_name(output.name + f".window-{index}")
        print("window", index, "block", block, "arm", arm, flush=True)
        try:
            row = spawn_window(har, dest, cores, arm, n, binary, block, position)
            validate_window(row, arm, n)
        except Exception as error:
            stopped = dict(index=index, block=block, arm=arm, error=repr(error))
            save(output.with_name(output.name + ".failed"), dict(stopped=stopped, rows=rows))
            raise
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--n", type=int, default=16384)
    parser.add_argument("--cores", type=int, nargs=4, default=[2, 4, 6, 8])
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--conclude", type=Path, nargs=2, metavar=("GRID", "LONG"))
    args = parser.parse_args()
    if args.conclude:
        grid, long = (json.loads(path.read_bytes()) for path in args.conclude)
        inputs = [digest(path) for path in args.conclude]
        save(args.output, dict(protocol=digest(PROTOCOL), inputs=inputs, **conclude(grid, long)))
        return
    demand(args.har is not None, "HAR.zip required")
    demand(len(set(args.cores)) == 4 and set(args.cores) <= os.sched_getaffinity(0), "cores")
    demand(not args.output.exists(), "new path required")
    with tempfile.TemporaryDirectory() as loc:
        binary = compile_sentinel(Path(loc))
        if args.long:
            doc = run_long(args.har, args.output, args.cores, binary)
            doc.update(schema="tfcd.interference.v1", source=digest(SOURCE), long=True)
            save(args.output, doc)
            return
        rows = run_grid(args.har, args.output, args.cores, args.blocks, args.n, binary)
        save(
            args.output,
            dict(
                schema="tfcd.interference.v1",
                protocol=digest(PROTOCOL),
                source=digest(SOURCE),
                cores=args.cores,
                n=args.n,
                blocks=args.blocks,
                rows=rows,
                analysis=analyze(rows),
                hardware_qualification=False,
            ),
        )


if __name__ == "__main__":
    main()
