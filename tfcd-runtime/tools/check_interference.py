"""Accept 0.5-B summaries only after checking the 96+1 measured windows.

interference_eval.py is a sealed measurement dependency of the footprint study.
Its descriptive comparison alone is not an acceptance test.
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import interference_eval as bench
from duet_eval import BLOCK, COUNT, EXAMPLE, FIELDS, SOURCE, combine, validate
from fault_eval import demand, save
from trial_receipts import equal, load, natural

from tfcd.artifacts import digest

EVIDENCE = bench.BASE / "research/evidence"
GRID = "a6d5dd874955d62f39a0efa7508883966c40a9f6dc6843504ec6564aed068711"
LONG = "611ea30aafb30b9ca07ff27b84718a90ec5c6838bbf16174f17f2afad4ac683b"
PROTOCOL = "641628a970e9913b78ecb645692abf21ca2bb5abf2b1552b046b09b073ad6ab7"
N = 16_384
PAIRS = 16


def anchors():
    old, _ = load(EVIDENCE / "interference.json", GRID)
    long, _ = load(EVIDENCE / "interference-long.json", LONG)
    ref, _ = load(EXAMPLE, "921848fb9c00bc593345984134d7aff05b58c597d93e10da3c3f7c26f9cdc04d")
    demand(digest(bench.PROTOCOL) == PROTOCOL, "changed protocol")
    demand(old["source"] == long["source"] == digest(SOURCE), "changed acquisition source")
    expected = {r["arm"]: r for r in old["rows"][:6]}
    return expected, long["window"], ref, set(old), set(long)


def feasible_deadlines(blocks, period=bench.PERIOD):
    """Necessary conditions for a single non-overlapping controller."""
    spill = 0
    for b in blocks:
        delay, elapsed = b["dispatch_ns"], b["response_ns"]
        at_entry, late = b["at_entry"], b["late"]
        # An inherited overrun starts at the first tick of this block.
        outstanding = max(0, (spill - 1) // period)
        demand(delay >= spill and at_entry >= min(b["decisions"], outstanding), "missing carry-over")
        # On-time entries that finish late each need this much execution.
        # One execution also has to account for the measured maximum.
        count = late - at_entry
        minimum = period - min(period, delay) + 1
        peak = b["core_ns"]
        demand(
            (count == 0 or peak >= minimum) and b["core_total"] >= peak + max(0, count - 1) * minimum,
            "insufficient core time for misses",
        )
        # Subsequent releases stay late until the peak is absorbed. A response
        # peak may itself have entered on time. A dispatch peak cannot.
        delay_left = delay - at_entry * period
        response_left = elapsed - min(late, at_entry + 1) * period
        spill = max(delay_left, response_left)
        if spill <= period:
            spill = 0
    # The recording ends at the final decision. There is no required next tick.


def metrics(row, arm, n):
    # Read every block before using a summary. Workers may straddle a block
    # boundary, so depth vs upper is only a whole-window condition.
    active = bench.ACTIVE[arm]
    demand(len(row["blocks"]) == (n + BLOCK - 1) // BLOCK, "wrong number of blocks")
    for i, b in enumerate(row["blocks"]):
        demand(set(b) == set(FIELDS) and all(map(natural, b.values())), "block fields")
        amount = min(BLOCK, n - i * BLOCK)
        count = amount + int((i + 1) * BLOCK >= n)
        demand(b["decisions"] == count and b["consumed"] == amount, "incomplete block")
        demand(
            b["at_entry"] <= b["late"] <= count
            and (b["response_ns"] > bench.PERIOD) == (b["late"] != 0)
            and (b["dispatch_ns"] > bench.PERIOD) == (b["at_entry"] != 0)
            and max(b["dispatch_ns"], b["core_ns"]) <= b["response_ns"] <= b["dispatch_ns"] + b["core_ns"]
            and b["core_ns"] <= b["core_total"] <= count * b["core_ns"],
            "inconsistent response or deadline count",
        )
        demand(
            b["correct"] <= count - int(i == 0)
            and b["local"] + b["stale"] <= count
            and 1 <= b["depth"] <= BLOCK
            and active <= b["pending_upper"] <= BLOCK * active
            and b["aborts"] <= b["over"] <= amount
            and (b["micro_ns"] >= 2_000_000) == (b["over"] != 0)
            and b["micro_ns"] <= b["micro_total"] <= amount * b["micro_ns"]
            and b["raw_ns"] > 0,
            "impossible worker counters",
        )
    feasible_deadlines(row["blocks"])
    total = combine(row["blocks"])
    equal(row["totals"], total, "block totals")
    demand(total["decisions"] == n + 1 and 0 < total["depth"] <= total["upper"] < bench.RING_MAX, "ring")
    sentinel = row["sentinel"]
    demand(
        set(sentinel) == {"max_ns", "late", "skipped", "wakes"}
        and all(map(natural, sentinel.values()))
        and sentinel["wakes"] > 0
        and sentinel["wakes"] % 100 == 0
        and sentinel["late"] <= sentinel["wakes"]
        and bool(sentinel["late"]) == (sentinel["max_ns"] > bench.PERIOD),
        "invalid sentinel",
    )


def memory(row, anchor, long, historic):
    # With fixed features, order and seed, the archive receipts are deterministic.
    # Timing and resident memory are observations, and must not be pinned to WSL.
    demand(set(row) == set(anchor), "unexpected or missing window fields")
    for key in ("arenas", "archive", "training", "archive_bytes", "recall"):
        if key in anchor:
            equal(row[key], anchor[key], key)
    keys = ("i", "serial", "previous", "receipt", "sizes")
    for j, (measured, known) in enumerate(zip(row["saved"], anchor["saved"], strict=True)):
        fields = set(known) if historic else set(known) | {"exact_rss"}
        demand(set(measured) == fields, "commit fields")
        equal([measured[k] for k in keys], [known[k] for k in keys], "commit chain")
        demand(
            all(natural(measured[k]) for k in ("rss", "commit_ns", "blocks_512"))
            and measured["rss"] > 0
            and measured["commit_ns"] > 0,
            "commit metrics",
        )
        demand(row["arm"] != "cpu" or measured["blocks_512"] == 0, "unexpected CPU write")
        first = measured.get("exact_rss")
        if long and j == 0:
            demand(natural(first) and first > 0, "missing first RSS")
        else:
            demand(first is None, "unexpected exact RSS")


def check_window(row, shape, cores, anchor, historic, long=False):
    n = COUNT if long else N
    block, position, arm = shape
    equal(
        [
            row[k]
            for k in ("block", "position", "arm", "n", "core", "active", "processed", "controller_status")
        ],
        [block, position, arm, n, cores, bench.ACTIVE[arm], n * bench.ACTIVE[arm], 0],
        "window identity",
    )
    demand(
        all(
            natural(row[k]) and row[k] > 0
            for k in ("rss_before", "rss_after", "high_bytes", "cold_cpu_ns")
        ),
        "resource counters",
    )
    metrics(row, arm, n)
    bench.validate_window(row, arm, n)
    memory(row, anchor, long, historic)


def verify(grid, long, cores, *, historic=False):
    expected, anchor, ref, grid_fields, long_fields = anchors()
    demand(set(grid) == grid_fields and set(long) == long_fields, "study fields")
    demand(len(cores) == 4 and all(map(natural, cores)) and len(set(cores)) == 4, "four distinct CPUs")
    for doc in (grid, long):
        demand(
            doc["schema"] == "tfcd.interference.v1"
            and doc["protocol"] == PROTOCOL
            and doc["source"] == digest(SOURCE),
            "protocol or source",
        )
    equal(
        [grid["blocks"], grid["n"], grid["cores"], grid["hardware_qualification"], long["long"]],
        [PAIRS, N, cores, False, True],
        "study identity",
    )
    for row, planned in zip(grid["rows"], bench.window_order(PAIRS), strict=True):
        check_window(row, planned, cores, expected[planned[2]], historic)
    full = long["window"]
    check_window(full, (0, 0, "full"), cores, anchor, historic, True)
    validate(dict(full, period=bench.PERIOD, active=True), ref, True, COUNT, bench.PERIOD)
    late = full["totals"]["late"]
    for key, value in {
        "late": late,
        "rule3_pass": late == 0,
        "rss_growth": full["rss_after"] - full["rss_before"],
        "rss_growth_after_first": full["rss_after"] - full["saved"][0]["exact_rss"],
        "file_sizes": [c["sizes"][2] for c in full["saved"]],
    }.items():
        equal(long[key], value, key)
    result = bench.conclude(grid, long)
    expected_analysis = result["analysis"].copy()
    if historic:
        # Only the byte-pinned historical grid predates this derived field.
        expected_analysis.pop("rule2_detectable")
    equal(grid["analysis"], expected_analysis, "grid statistics")
    return result


def recorded():
    grid, _ = load(EVIDENCE / "interference.json", GRID)
    long, _ = load(EVIDENCE / "interference-long.json", LONG)
    published, _ = load(EVIDENCE / "interference-verdict.json")
    verdict = verify(grid, long, [2, 4, 6, 8], historic=True)
    equal(published, dict(protocol=PROTOCOL, inputs=[GRID, LONG], **verdict), "published verdict")
    return verdict


STORAGE = "interference-storage.json"


def validate_storage(doc):
    fs = doc["filesystem"]
    demand(
        set(doc) == {"schema", "temp_in_output", "filesystem", "device"}
        and doc["schema"] == "tfcd.interference-storage.v1"
        and doc["temp_in_output"] is True
        and natural(doc["device"])
        and type(fs) is str
        and fs.strip() == fs
        and bool(fs),
        "invalid filesystem receipt",
    )
    demand(fs.casefold() not in {"ramfs", "tmpfs", "devtmpfs", "hugetlbfs"}, "memory filesystem")


def prepare(path):
    """Record where the unmodified measurement worker will put its journal."""
    demand(not any(path.glob("interference*")), "storage must be checked before measurement")
    demand(path.samefile(tempfile.gettempdir()), "set TMPDIR to the trial output directory")
    fs = subprocess.check_output(["stat", "-f", "-c", "%T", "--", path], text=True).strip()
    doc = dict(
        schema="tfcd.interference-storage.v1",
        temp_in_output=True,
        filesystem=fs,
        device=path.stat().st_dev,
    )
    validate_storage(doc)
    save(path / STORAGE, doc)
    return doc


def review(path, cores, *, replay=False):
    media, stamp = load(path / STORAGE)
    validate_storage(media)
    names = ("interference.json", "interference-long.json")
    grid, long = (path / key for key in names)
    a, ha = load(grid)
    b, hb = load(long)
    windows = [path / f"{names[0]}.window-{i}" for i in range(96)] + [path / f"{names[1]}.window-long"]
    demand(not list(path.glob("interference*.failed")), "failed window recorded")
    demand(set(path.glob("interference*.window-*")) == set(windows), "incomplete or extra windows")
    rows = [*a["rows"], b["window"]]
    originals = []
    for report, r in zip(windows, rows, strict=True):
        raw, snapshot = load(report)
        equal(r, raw, report.name)
        originals.append(snapshot)
    verdict = verify(a, b, cores)
    result = dict(
        protocol=PROTOCOL,
        inputs=[ha, hb],
        originals=originals,
        storage=stamp,
        hardware_qualification=False,
        **verdict,
    )
    target = path / "interference-verdict.json"
    if replay:
        published, _ = load(target)
        equal(published, result, "recorded verdict")
    else:
        save(target, result)
    return result


def passes(result):
    a = result["analysis"]
    return result["rule3_pass"] is True and a["hog_sensitive"] is True and a["rule2"] == "no substantial"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--prepare", type=Path, help="check the output filesystem before measurement")
    mode.add_argument(
        "--trial", type=Path, help="fresh trial directory with both summaries and all raw windows"
    )
    mode.add_argument("--verify", type=Path, help="recheck a recorded trial without writing any files")
    cli.add_argument("--cores", type=int, nargs=4)
    args = cli.parse_args()
    path = args.trial or args.verify
    if (path is None) != (args.cores is None):
        cli.error("supply --cores together with --trial or --verify")
    if args.prepare is not None:
        print("Trial filesystem:", prepare(args.prepare)["filesystem"])
        return
    verdict = recorded() if path is None else review(path, args.cores, replay=args.verify is not None)
    print(
        "Verified 96+1 windows. Late events in full grid and long window:",
        verdict["analysis"]["full_late"],
        verdict["long_late"],
    )
    if path is None:
        print("Reproduced the archived verdict. No new timing claim.")
    elif not passes(verdict):
        raise SystemExit(
            f"FAILED 0.5-B: {verdict['analysis']['rule2']}, zero misses {verdict['rule3_pass']}, "
            f"sensitive {verdict['analysis']['hog_sensitive']}"
        )


if __name__ == "__main__":
    main()
