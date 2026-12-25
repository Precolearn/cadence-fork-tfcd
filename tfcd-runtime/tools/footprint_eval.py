"""Measure a private child after each background commit. These intrusive probes never certify timing."""

import argparse
import json
import multiprocessing
import tempfile
from itertools import pairwise
from pathlib import Path

import interference_eval as bench
from check_validity import ROOT, require, sha
from duet_eval import BLOCK, COUNT, EXAMPLE, encode
from fault_eval import save

PLAN = "7bc4faaebb012f10f83b39713ab6773d2ac7d6847665c400417d417a2e4b1478"
PROTOCOL = ROOT / "research/FOOTPRINT_PROTOCOL.md"
CORES = (2, 4, 6, 8)
ORDER = ("all", "last", "last", "all", "all", "last")
LOCKS = {
    "tools/interference_eval.py": "1a569d1d6710ec0348515e931cbdda2bf0467530ee2be92064090adc91f19dfb",
    "tools/duet_eval.py": "53dff5d009e22b4a73846a66e9611bc03820986f924f87bf4cb1530db7b1fb4f",
    "native/duet.c": "67b39c9b3fad57bc2e091403208b4d3b5c2314b1a348c92d42a67cd7a279c36c",
    "research/evidence/cues.json": "921848fb9c00bc593345984134d7aff05b58c597d93e10da3c3f7c26f9cdc04d",
}


def resident(pid):
    fields = {}
    for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in ("Rss", "Private_Dirty", "Anonymous", "Swap"):
            size, unit = rest.split()
            require(unit == "kB" and key not in fields, "ambiguous page counter")
            fields[key] = int(size) * 1024
    require(len(fields) == 4 and fields["Rss"] > 0 and min(fields.values()) >= 0, "missing counter")
    return fields


def instrumented(job, keep, link):
    original = bench.note_commit

    def observe(saved, *args):
        original(saved, *args)
        if keep == "last":
            saved[:] = saved[-1:]
        link.send((len(saved), saved[-1]))
        require(link.poll(30) and link.recv() is True, "missing observation")

    bench.note_commit = observe
    try:
        bench.run_window(job)
    finally:
        bench.note_commit = original
        link.close()


def window(har, folder, index, mode, n, monitor):
    childfile = folder / f"window-{index}.json"
    job = (str(har), str(childfile), CORES, "full", n, str(monitor), index // 2, index % 2)
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=instrumented, args=(job, mode, child))
    samples = []
    with parent, (folder / f"samples-{index}.jsonl").open("x") as log:
        process.start()
        child.close()
        try:
            while len(samples) < (n + BLOCK - 1) // BLOCK:
                require(parent.poll(60), "missing commit")
                retained, item = parent.recv()
                metrics = resident(process.pid)
                parent.send(True)
                sample = dict(retained=retained, item=item, metrics=metrics)
                print(json.dumps(sample, sort_keys=True), file=log, flush=True)
                samples.append(sample)
            process.join(120)
            require(process.exitcode == 0, "child failed")
        finally:
            if process.is_alive():
                process.terminate()
                process.join()
    row = json.loads(childfile.read_bytes())
    saved = [s["item"] for s in samples]
    require(row["saved"] == (saved if mode == "all" else saved[-1:]), "child report mismatch")
    row.update(
        saved=saved,
        profile=[dict(retained=v["retained"], **v["metrics"]) for v in samples],
        retention=mode,
    )
    bench.validate_window(row, "full", n)
    if n == COUNT:
        expected = json.loads(EXAMPLE.read_bytes())
        require(
            row["archive"] == expected["archive_sha256"]
            and row["training"] == expected["training_sha256"]
            and row["recall"]["n"] == expected["queries"]
            and row["recall"]["correct"] == expected["archive"],
            "reference",
        )
    return row


def differences(row):
    readings = row["profile"]
    result = {}
    for k in ("Rss", "Private_Dirty", "Anonymous", "Swap"):
        values = [v[k] for v in readings]
        start = values[0]
        middle = values[len(values) // 2]
        result[k] = dict(
            first=start,
            middle=middle,
            last=values[-1],
            peak=max(values),
            growth=values[-1] - start,
            early=middle - start,
            late=values[-1] - middle,
            increments=[b - a for a, b in pairwise(values)],
        )
    return result


def assess(rows, n):
    changes = []
    for i, r in enumerate(rows):
        require(r["retention"] == ORDER[i] and r["processed"] == n, "execution order")
        for j, (commit, page) in enumerate(zip(r["saved"], r["profile"], strict=True), 1):
            require(page["retained"] == (j if ORDER[i] == "all" else 1), "log size")
            require(
                commit["serial"] == j
                and commit["i"] == min(j * BLOCK, n)
                and commit["sizes"] == [2472, 2476, 2576],
                "state size",
            )
        require(
            [c["receipt"] for c in r["saved"]] == [c["receipt"] for c in rows[0]["saved"]]
            and r.get("recall") == rows[0].get("recall"),
            "changed decision or archive",
        )
        changes.append(differences(r))
    gaps = []
    for i in range(0, len(rows), 2):
        first, second = changes[i]["Rss"], changes[i + 1]["Rss"]
        gap = first["growth"] - second["growth"]
        gaps.append(gap if ORDER[i] == "all" else -gap)
    return dict(changes=changes, paired_bytes=gaps, consistent=n == COUNT and all(v > 0 for v in gaps))


def run(har, out, smoke):
    require(sha(PROTOCOL) == PLAN and all(sha(ROOT / k) == v for k, v in LOCKS.items()), "frozen inputs")
    n = 2 * BLOCK if smoke else COUNT
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            monitor = bench.compile_sentinel(Path(tmp))
            for i, mode in enumerate(ORDER[:2] if smoke else ORDER):
                row = window(har, out, i, mode, n, monitor)
                rows.append(row)
                print(
                    "Window",
                    i + 1,
                    mode,
                    row["totals"]["late"],
                    differences(row)["Rss"]["growth"],
                    flush=True,
                )
        summary = assess(rows, n)
        report = dict(
            protocol=PLAN,
            sources=LOCKS,
            har=sha(har),
            diagnostic=True,
            physical=False,
            smoke=smoke,
            rows=rows,
            summary=summary,
        )
        encode(out / "footprint.json", report)
        print("Paired RSS differences in bytes", summary["paired_bytes"])
    except Exception as exc:
        save(out / "failure.json", dict(completed=len(rows), error=repr(exc)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.har, args.out, args.smoke)
