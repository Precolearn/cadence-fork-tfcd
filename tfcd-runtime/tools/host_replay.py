"""Recompute the Windows package-energy ledger; optionally re-execute archived controller traces."""

import argparse
import json
from pathlib import Path

import host_energy
import host_trial
import sensor_energy
import strokes_eval

from tfcd.artifacts import DATA, SOURCES, digest
from tfcd.trace import ensure

BASE = Path(__file__).resolve().parents[1] / "research/evidence"


def identity(worker, mode):
    ensure(worker["mode"] == mode and worker["sources"] == SOURCES, "different guest")
    if "clock" in worker:
        ensure(
            worker["clock"] == "CLOCK_MONOTONIC_RAW"
            and worker["clock_protocol"] == digest(BASE.parent / "HOST_CLOCK.md"),
            "clock protocol",
        )
    else:
        ensure(
            mode == "control"
            and worker["workload"] == "d78db58fb7e9e7e69754610d671e25bb8e7d9d0a8bbe26388bf50f30ceb10ed3",
            "unknown clock",
        )
    ensure(worker["logical"] == ([2, 4] if mode == "control" else [2]), "placement")
    if mode == "pen":
        ensure(worker["source"] == strokes_eval.SHA, "pen source")
    elif mode != "control":
        ensure(
            worker["source"] == sensor_energy.pocket.SHA
            and worker["model"] == digest(DATA / "pocket.bin"),
            "activity source",
        )


def task(mode, row, pen, archive):
    rec = row["result"]
    count = rec["count"]
    if mode == "control":
        s = rec["summary"]
        busy = int(row["engine"] == "full")
        ensure(
            count == s["count"] == rec["replay"]["frames"] == 136000
            and s["late_at_entry"] + s["late_inside"] == s["late"]
            and s["skipped_slots"] == 0
            and s["period_ns"] == 1_000_000
            and rec["settings"]["fifo"] == 0
            and rec["settings"]["worker"] == busy
            and rec["settings"]["stress"] == busy
            and rec["replay"]["feedback"] == busy * (count - 20)
            and rec["replay"]["mismatches"] == 0
            and 0 <= rec["correct"] <= count,
            "invalid control comparison",
        )
        if archive is not None:
            folder = archive / str(row["index"])
            ensure(folder.is_dir() and not folder.is_symlink(), "missing trace")
            files = sorted(folder.iterdir())
            ensure(all(f.is_file() and not f.is_symlink() for f in files), "unexpected trace files")
            ensure({f.name: digest(f) for f in files} == rec["files"], "control archive mismatch")
            actual = host_trial.controller_report(folder, row["engine"])
            ensure(actual == rec, "changed control replay")
        return
    ensure(rec["cpu_ns"] > 0 and row["guest_ns"] > 0, "missing cpu measurement")
    if mode == "pen":
        ensure(count == 776 and len(pen) == 10, "pen frame count")
        index = 0 if row["engine"] == "dense" else 1
        runs = [a["runs"][index] for a in pen]
        ensure(rec["hashes"] == [a["values_sha256"] for a in runs], "pen output mismatch")
        for k in ("rounds", "writes", "evaluations"):
            ensure(rec[k] == sum(a[k] for a in runs), "changed pen work")
    else:
        rounds = 8 if mode == "sensor" else 1
        ensure(
            count == rounds * sensor_energy.N and rec["hashes"] == [sensor_energy.FINGERPRINT] * rounds,
            "different sensor predictions",
        )
    if mode == "sensor":
        ensure(rec["timing"] == {}, "unexpected clock")
        return
    stats = rec["timing"]
    period = 10_000_000 if mode == "pen" else 1_000_000
    ensure(
        stats["period_ns"] == period
        and 0 <= stats["late"] <= count
        and 0 < stats["p50_ns"] <= stats["p999_ns"] <= stats["maximum_ns"]
        and (stats["maximum_ns"] > period) == bool(stats["late"])
        and row["guest_ns"] >= count * period,
        "incorrect clock schedule",
    )


def verify(doc, source, archive=None):
    mode = doc["mode"]
    identity(doc["worker"], mode)
    if "clock" in doc["worker"]:
        ensure(
            doc["recorder"] == digest(Path(host_energy.__file__))
            and doc["worker"]["workload"] == digest(Path(host_trial.__file__)),
            "unexpected measurement program",
        )
    else:
        ensure(
            doc["recorder"] == "b8e9edfbc9b0d46312022e4b6511db3dd531198eb37a82598f86bc8e1acb4986",
            "unknown initial recorder",
        )
    ensure(host_energy.audit(doc) == doc["analysis"], "package energy recomputation")
    pen = next(s for s in source["grid"] if s["side"] == 32)["people"]
    for row in doc["windows"]:
        if "clock" in doc["worker"]:
            ensure(type(row["adjusted_ns"]) is int and row["adjusted_ns"] > 0, "missing secondary clock")
        task(mode, row, pen, archive)
    return doc["analysis"]


def check_all(folder=BASE, archive=None):
    source = json.loads((folder / "mesh.json").read_bytes())
    result = {}
    for mode in host_energy.POLICIES:
        d = json.loads((folder / f"host-{mode}.json").read_bytes())
        ensure(d["mode"] == mode, "wrong energy test")
        result[mode] = verify(d, source, archive)["valid"]
    previous = json.loads((folder / "host-control-initial.json").read_bytes())
    ensure("clock" not in previous["worker"] and previous["mode"] == "control", "expected adjusted clock")
    first = verify(previous, source)
    ensure(not first["valid"] and first["sum_ratio"] is None, "changed initial diagnosis")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, default=BASE)
    p.add_argument("--archive", type=Path, help="parent of controller 0/ to 3/")
    p.add_argument("--one", type=Path, help="check a fresh single recording")
    a = p.parse_args()
    if a.one:
        info = verify(
            json.loads(a.one.read_bytes()), json.loads((a.evidence / "mesh.json").read_bytes()), a.archive
        )
        print("measurement quality", info["valid"], "ratio", info["sum_ratio"])
    else:
        print("Windows EMI diagnostics, never G3b", check_all(a.evidence, a.archive))
