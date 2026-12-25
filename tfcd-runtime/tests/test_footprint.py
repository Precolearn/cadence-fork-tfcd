"""Audited receipt, memory and mapping records are separate from physical approval."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import check_footprint as audit
import mapping_eval as mapping
from duet_eval import combine


def report(name="footprint"):
    return json.loads((audit.ROOT / f"research/evidence/{name}.json").read_bytes())


def test_expired_update_consumes_input_but_disconnection_is_rejected():
    data = report()
    assert audit.verify(data) == [8192, 4096, 4096]
    row = data["rows"][0]
    assert row["totals"]["aborts"] == 2 and row["totals"]["consumed"] == 117632
    row["controller_status"] = 1
    with pytest.raises(RuntimeError, match="window header"):
        audit.verify(data)


@pytest.mark.parametrize("field", ["aborts", "consumed", "late", "pending_upper", "upper"])
def test_impossible_block_fails_even_after_totals_recomputed(field):
    data = report()
    row = data["rows"][0]
    block = row["blocks"][0]
    block[field] = {
        "aborts": block["over"] + 1,
        "consumed": 4095,
        "late": 4097,
        "pending_upper": 4097,
        "upper": 2048,
    }[field]
    row["totals"] = combine(row["blocks"])
    with pytest.raises((ValueError, RuntimeError)):
        audit.verify(data)


@pytest.mark.parametrize(
    "error", ["receipt", "retained", "retention", "peak", "paired", "increment", "units", "physical"]
)
def test_no_reordered_changed_or_overstated_window(error):
    data = report()
    row = data["rows"][2]
    summary = data["summary"]
    if error == "receipt":
        row["saved"][3]["receipt"] = "0" * 64
    elif error == "retained":
        row["profile"][3]["retained"] = 4
    elif error == "retention":
        row["retention"] = "all"
    elif error == "peak":
        summary["changes"][2]["Rss"]["peak"] += 4096
    elif error == "paired":
        summary["paired_bytes"][1] *= -1
    elif error == "increment":
        summary["changes"][2]["Anonymous"]["increments"][0] += 4096
    elif error == "units":
        row["profile"][15]["Rss"] += 1
    else:
        data["physical"] = True
    with pytest.raises(ValueError):
        audit.verify(data)


def entry(name, rss, anon):
    return f"""1000-2000 r--p 00000000 00:01 1 {name}
Rss: {rss} kB
Anonymous: {anon} kB
Private_Dirty: 0 kB
Swap: 0 kB
"""


def test_classification_retains_only_totals_and_uses_an_exact_basename():
    lines = entry("/lib/libc.so.6", 12, 4) + entry("/lib/libc.so.6.old", 24, 8) + entry("", 4, 4)
    assert mapping.classify(lines.splitlines()) == {
        "Rss": 40 * 1024,
        "Anonymous": 16 * 1024,
        "Private_Dirty": 0,
        "Swap": 0,
        "libc_file": 8 * 1024,
        "libc_anon": 4 * 1024,
        "other_file": 16 * 1024,
        "other_anon": 12 * 1024,
    }


@pytest.mark.parametrize("bad", ["", "Anonymous: 4 kB", "Swap: 0 kB", "Rss: 7 MB", "Rss: -1 kB"])
def test_reject_empty_duplicate_partial_or_invalid_readings(bad):
    libc = entry("/lib/libc.so.6", 8, 0)
    if not bad:
        lines = ""
    elif bad.startswith("Rss"):
        lines = libc + entry("", 4, 0).replace("Rss: 4 kB", bad)
    elif bad.startswith("Swap"):
        lines = libc + entry("", 4, 0).replace("Anonymous: 0 kB", "")
    else:
        lines = libc + entry("", 4, 0) + bad
    with pytest.raises(ValueError):
        mapping.classify(lines.splitlines())


@pytest.mark.parametrize(
    ("libc", "other", "expected"),
    [(4, 4, True), (4, 8, False), (4, -4, False), (0, 4, False), (8, -4, True)],
)
def test_last_step_requires_positive_net_and_at_least_half(libc, other, expected):
    def snap(a, b):
        return mapping.classify((entry("/lib/libc.so.6", a, 0) + entry("", b, 0)).splitlines())

    seq = [snap(20, 8), snap(8, 8), snap(8 + libc, 8 + other)]
    delta = mapping.summarize(seq)
    assert delta["last"]["remaining"] == 1024 * other
    assert delta["supported"] is expected


@pytest.mark.parametrize("error", ["accounting", "claim", "remaining", "late", "order"])
def test_mapping_requires_reconciled_counters_and_both_windows(error):
    data = report("mapping")
    assert mapping.verify(data) == data["supported"]
    if error == "accounting":
        data["rows"][1]["profile"][10]["other_file"] += 4096
    elif error == "claim":
        data["supported"] = not data["supported"]
    elif error == "remaining":
        data["changes"][1]["total"]["remaining"] += 4096
    elif error == "late":
        data["changes"][0]["last"]["Rss"] += 4096
    else:
        data["rows"].reverse()
    with pytest.raises(ValueError):
        mapping.verify(data)
