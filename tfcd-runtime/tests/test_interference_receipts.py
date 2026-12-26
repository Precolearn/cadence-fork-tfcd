"""A broken, incomplete or unpaired 0.5-B measurement can never certify its own summary."""

import copy
import json
import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_interference as receipt
import interference_eval as bench
from duet_eval import combine, encode

CORES = [2, 4, 6, 8]


@pytest.fixture(scope="module")
def archive():
    grid, _ = receipt.load(receipt.EVIDENCE / "interference.json", receipt.GRID)
    long, _ = receipt.load(receipt.EVIDENCE / "interference-long.json", receipt.LONG)
    return grid, long


@pytest.fixture
def pair(archive):
    return copy.deepcopy(archive)


def current_format(grid):
    # The current writer always includes this key, null for all short windows.
    for row in grid["rows"]:
        for commit in row["saved"]:
            commit["exact_rss"] = None


def test_wsl_state_is_still_a_failed_timing_result():
    a = receipt.recorded()
    assert (a["analysis"]["full_late"], a["long_late"]) == (62, 120)
    assert a["analysis"]["hog_sensitive"] is True
    assert a["analysis"]["rule2"] == "inconclusive"
    assert not receipt.passes(a)


def test_regression_unchecked_totals_hide_real_timeouts(pair):
    grid, long = pair
    current_format(grid)
    for r in [*grid["rows"], long["window"]]:
        if r["arm"] == "full":
            r["totals"]["late"] = 0
    assert sum(b["late"] for r in grid["rows"] if r["arm"] == "full" for b in r["blocks"]) == 62
    assert sum(b["late"] for b in long["window"]["blocks"]) == 120
    # The old arithmetic helper is a locked dependency of a separate study.
    assert receipt.passes(bench.conclude(grid, long))
    with pytest.raises(RuntimeError, match="block totals"):
        receipt.verify(grid, long, CORES)


@pytest.mark.parametrize("where", ["grid", "long"])
def test_missed_deadline_with_no_summary_or_block_count(pair, where):
    grid, long = pair
    current_format(grid)
    row = (
        next(r for r in grid["rows"] if r["arm"] == "full" and r["totals"]["late"])
        if where == "grid"
        else long["window"]
    )
    b = next(b for b in row["blocks"] if b["late"])
    b.update(late=0, at_entry=0, dispatch_ns=0)
    row["totals"] = combine(row["blocks"])
    with pytest.raises(RuntimeError, match="deadline"):
        receipt.verify(grid, long, CORES)


@pytest.mark.parametrize(
    "key,value",
    [
        ("arm", "off"),
        ("block", True),
        ("position", False),
        ("n", 16384),
        ("core", [2, 4, 6, 7]),
        ("controller_status", 1),
        ("active", True),
        ("processed", 117631),
        ("archive", "not the chain"),
        ("arenas", []),
        ("recall", {"n": 2880, "correct": 2336, "decisions": "wrong"}),
        ("training", "unknown"),
    ],
)
def test_wrong_long_partner_or_memory(pair, key, value):
    grid, long = pair
    current_format(grid)
    long["window"][key] = value
    with pytest.raises(RuntimeError):
        receipt.verify(grid, long, CORES)


@pytest.mark.parametrize(
    "field,value",
    [
        ("late", False),
        ("late", -1),
        ("decisions", 4095),
        ("consumed", 4097),
        ("dispatch_ns", 2_000_000),
        ("response_ns", 1_000_001),
        ("at_entry", 1),
        ("core_total", 0),
        ("aborts", 1),
        ("depth", False),
        ("over", 1),
        ("upper", 2048),
        ("local", 4097),
        ("correct", 4096),
        ("pending_upper", 4097),
    ],
)
def test_invalid_block_rejected_even_after_reaggregation(pair, field, value):
    grid, long = pair
    r = grid["rows"][0]
    r["blocks"][0][field] = value
    r["totals"] = combine(r["blocks"])
    with pytest.raises(RuntimeError):
        receipt.verify(grid, long, CORES)


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "duplicate",
        "permuted",
        "extra",
        "cores",
        "locked",
        "stamp",
        "schema",
        "source",
        "column",
        "summary",
        "rejected",
        "sentinel",
        "long-rss",
        "long-chain",
        "wrong-size",
        "stale-grid",
        "cpu-file",
        "claim",
        "no-trial",
        "decision-count",
        "secret-pass",
        "partial-watch",
    ],
)
def test_partial_or_contradictory_pair(pair, case):
    grid, long = pair
    rows = grid["rows"]
    w = long["window"]
    if case == "missing":
        rows.pop()
    elif case == "duplicate":
        rows[-1] = rows[0]
    elif case == "permuted":
        rows.reverse()
    elif case == "extra":
        rows.append(rows[-1])
    elif case == "cores":
        grid["cores"] = [2, 4, 6, 7]
    elif case == "locked":
        grid["protocol"] = "changed"
    elif case == "stamp":
        grid["rows"][0]["blocks"][0].pop("late")
    elif case == "schema":
        long["schema"] = "wrong"
    elif case == "source":
        long["source"] = "wrong-source"
    elif case == "column":
        grid["analysis"]["full_late"] = 0
    elif case == "summary":
        long["late"] = 0
    elif case == "rejected":
        long["rule3_pass"] = True
    elif case == "sentinel":
        rows[0]["sentinel"]["wakes"] = 0
    elif case == "long-rss":
        long["rss_growth_after_first"] += 1
    elif case == "long-chain":
        w["saved"][10]["previous"] = "detached"
    elif case == "wrong-size":
        long["file_sizes"][-1] += 1
    elif case == "stale-grid":
        rows[0]["saved"][0]["receipt"] = "bad"
    elif case == "cpu-file":
        next(r for r in rows if r["arm"] == "cpu")["saved"][0]["blocks_512"] = 1
    elif case == "claim":
        grid["hardware_qualification"] = True
    elif case == "no-trial":
        long["long"] = False
    elif case == "secret-pass":
        long["hardware_qualification"] = True
    elif case == "partial-watch":
        rows[0]["sentinel"]["wakes"] += 1
    elif case == "decision-count":
        w["blocks"][-1]["decisions"] -= 1
        w["totals"] = combine(w["blocks"])
    with pytest.raises((ValueError, RuntimeError)):
        receipt.verify(grid, long, CORES, historic=True)


def test_only_pinned_replay_can_use_old_analysis(pair):
    grid, long = pair
    current_format(grid)
    with pytest.raises(RuntimeError, match="grid statistics"):
        receipt.verify(grid, long, CORES)


def test_invalid_cli_keys_are_not_coerced(tmp_path):
    path = tmp_path / "in.json"
    path.write_text('{"late":1,"late":0}')
    with pytest.raises(RuntimeError, match="duplicate key"):
        receipt.load(path)
    path.write_text('{"late":NaN}')
    with pytest.raises(ValueError):
        receipt.load(path)


def materialize(folder, pair):
    # Test temporary directory only. Preserve every measured deadline miss.
    grid, long = pair
    current_format(grid)
    grid["analysis"] = bench.analyze(grid["rows"])
    encode(
        folder / receipt.STORAGE,
        dict(
            schema="tfcd.interference-storage.v1", temp_in_output=True, filesystem="ext2/ext3", device=1
        ),
    )
    encode(folder / "interference.json", grid)
    encode(folder / "interference-long.json", long)
    for i, row in enumerate(grid["rows"]):
        encode(folder / f"interference.json.window-{i}", row)
    encode(folder / "interference-long.json.window-long", long["window"])


def test_review_reads_originals_and_keeps_an_unfavorable_result(tmp_path, pair):
    materialize(tmp_path, pair)
    verdict = receipt.review(tmp_path, CORES)
    assert len(verdict["originals"]) == 97 and not receipt.passes(verdict)
    assert verdict["hardware_qualification"] is False
    output = tmp_path / "interference-verdict.json"
    recorded = output.read_bytes()
    assert json.loads(recorded) == verdict
    assert receipt.review(tmp_path, CORES, replay=True) == verdict
    assert output.read_bytes() == recorded
    with pytest.raises(FileExistsError):
        receipt.review(tmp_path, CORES)


@pytest.mark.parametrize("reason", ["wrong original", "incomplete", "prior failure", "extra"])
def test_aggregate_cannot_replace_missing_originals(tmp_path, pair, reason):
    materialize(tmp_path, pair)
    target = tmp_path / "interference.json.window-8"
    if reason == "wrong original":
        target.write_text("{}")
    elif reason == "incomplete":
        target.rename(tmp_path / "different-file")
    elif reason == "prior failure":
        (tmp_path / "interference-long.json.failed").write_text("{}")
    else:
        (tmp_path / "interference.json.window-96").write_text("{}")
    with pytest.raises(RuntimeError):
        receipt.review(tmp_path, CORES)
    assert not (tmp_path / "interference-verdict.json").exists()


def test_clean_synthetic_control_and_an_insensitive_host(pair):
    # Exercise a positive boundary only in memory. Never write a synthetic pass.
    grid, long = pair
    current_format(grid)
    for row in [*grid["rows"], long["window"]]:
        for b in row["blocks"]:
            if row["arm"] in ("full", "off", "hog"):
                slow = row["arm"] == "hog"
                b.update(
                    late=int(slow),
                    at_entry=0,
                    dispatch_ns=bench.PERIOD if slow else 0,
                    response_ns=bench.PERIOD + b["core_ns"] if slow else b["core_ns"],
                )
        row["totals"] = combine(row["blocks"])
    long.update(late=0, rule3_pass=True)
    grid["analysis"] = bench.analyze(grid["rows"])
    assert receipt.passes(receipt.verify(grid, long, CORES))
    for row in grid["rows"]:
        if row["arm"] == "hog":
            for b in row["blocks"]:
                b.update(late=0, dispatch_ns=0, response_ns=b["core_ns"])
            row["totals"] = combine(row["blocks"])
    grid["analysis"] = bench.analyze(grid["rows"])
    assert not receipt.passes(receipt.verify(grid, long, CORES))


@pytest.mark.parametrize(
    "target", ["interference.json.window-2", "interference-long.json", "interference-verdict.json"]
)
def test_recheck_requires_original_bytes_and_a_matching_verdict(tmp_path, pair, target):
    materialize(tmp_path, pair)
    receipt.review(tmp_path, CORES)
    source = tmp_path / target
    if target.endswith("verdict.json"):
        doc = json.loads(source.read_bytes())
        doc["rule3_pass"] = True
        source.write_text(json.dumps(doc))
    else:
        # Even a formatting-only change modifies the original file digest.
        source.write_bytes(source.read_bytes() + b"\n")
    original = (tmp_path / "interference-verdict.json").read_bytes()
    with pytest.raises(RuntimeError, match="recorded verdict"):
        receipt.review(tmp_path, CORES, replay=True)
    assert (tmp_path / "interference-verdict.json").read_bytes() == original


def test_read_only_mode_does_not_create_a_verdict(tmp_path, pair):
    materialize(tmp_path, pair)
    with pytest.raises(RuntimeError, match="missing window or document"):
        receipt.review(tmp_path, CORES, replay=True)
    assert not (tmp_path / "interference-verdict.json").exists()


def test_carry_conditions_hold_for_every_partition_of_small_serial_traces():
    period = 2
    events = [(0, 1), (0, 3), (0, 8), (1, 2), (2, 0), (3, 1), (8, 0)]

    def summarize(part):
        return dict(
            decisions=len(part),
            at_entry=sum(d > period for d, c in part),
            late=sum(d + c > period for d, c in part),
            dispatch_ns=max(d for d, c in part),
            response_ns=max(d + c for d, c in part),
            core_ns=max(c for d, c in part),
            core_total=sum(c for d, c in part),
        )

    for sequence in product(events, repeat=4):
        end = 0
        trace = []
        for j, (lag, cost) in enumerate(sequence):
            due = j * period
            start = max(end, due + lag)
            end = start + cost
            trace.append((start - due, cost))
        for mask in range(8):
            blocks = []
            first = 0
            for j in range(4):
                if j == 3 or mask & (1 << j):
                    blocks.append(summarize(trace[first : j + 1]))
                    first = j + 1
            receipt.feasible_deadlines(blocks, period)


@pytest.mark.parametrize("reason", ["core", "spill"])
def test_positive_control_cannot_invent_sensitivity(pair, reason):
    grid, long = pair
    current_format(grid)
    for row in [*grid["rows"], long["window"]]:
        if row["arm"] not in ("full", "off", "hog"):
            continue
        for b in row["blocks"]:
            b.update(
                late=0,
                at_entry=0,
                dispatch_ns=100,
                core_ns=1000,
                response_ns=1100,
                core_total=1000 * b["decisions"],
            )
            if reason == "core" and row["arm"] == "hog":
                b.update(late=4096, core_ns=999950, response_ns=1000050, core_total=999950 + 4095 * 100)
        if row["arm"] == "hog" and reason == "spill":
            row["blocks"][0].update(late=1, at_entry=1, dispatch_ns=50_000_000, response_ns=50_001_000)
        row["totals"] = combine(row["blocks"])
    long.update(late=0, rule3_pass=True)
    grid["analysis"] = bench.analyze(grid["rows"])
    assert receipt.passes(bench.conclude(grid, long))
    with pytest.raises(
        RuntimeError, match="insufficient core time" if reason == "core" else "carry-over"
    ):
        receipt.verify(grid, long, CORES)


def test_carry_can_span_several_blocks_and_the_final_drain():
    def one(delay):
        return dict(
            dispatch_ns=delay, response_ns=delay, core_ns=0, core_total=0, at_entry=1, late=1, decisions=1
        )

    receipt.feasible_deadlines([one(12), one(10), one(8)], 2)
    with pytest.raises(RuntimeError, match="carry-over"):
        receipt.feasible_deadlines([one(12), one(10), one(7)], 2)


@pytest.mark.parametrize("fs", ["tmpfs", "ramfs", "devtmpfs", "hugetlbfs"])
def test_short_trial_requires_a_disk_path_before_acquisition(tmp_path, fs, monkeypatch):
    monkeypatch.setattr(receipt.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(receipt.subprocess, "check_output", lambda *args, **kwargs: fs + "\n")
    with pytest.raises(RuntimeError, match="memory filesystem"):
        receipt.prepare(tmp_path)
    assert not list(tmp_path.iterdir())


def test_exact_directory_and_preflight_order(tmp_path, monkeypatch):
    monkeypatch.setattr(receipt.tempfile, "gettempdir", lambda: str(tmp_path.parent))
    with pytest.raises(RuntimeError, match="TMPDIR"):
        receipt.prepare(tmp_path)
    monkeypatch.setattr(receipt.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(receipt.subprocess, "check_output", lambda *args, **kwargs: "xfs\n")
    assert receipt.prepare(tmp_path)["filesystem"] == "xfs"
    with pytest.raises(RuntimeError, match="before measurement"):
        receipt.prepare(tmp_path)


def test_completed_trial_must_have_its_storage_receipt(tmp_path, pair):
    materialize(tmp_path, pair)
    original = tmp_path / receipt.STORAGE
    original.rename(tmp_path / "misplaced.json")
    with pytest.raises(RuntimeError, match="missing window or document"):
        receipt.review(tmp_path, CORES)
