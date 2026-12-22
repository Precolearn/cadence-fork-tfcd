"""Post hoc sensitivity analysis of repeated windows and uneven WISDM participation."""

import argparse
import hashlib
import io
import json
from collections import Counter
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

import dormant_eval
import numpy as np
import wrist_data

from tfcd.artifacts import digest
from tfcd.trace import ensure


def measure(path, doc):
    ensure(digest(path) == wrist_data.SHA, "different source")
    periods = []
    info = []
    seen = {}
    own = other = across = 0
    hashes = hashlib.sha256()
    test_people = []
    labels = []
    with ZipFile(path) as outer, ZipFile(io.BytesIO(outer.read("wisdm-dataset.zip"))) as z:
        for fold, ids in enumerate(wrist_data.RANGES):
            for p in ids:
                b = z.read(f"wisdm-dataset/raw/watch/accel/data_{p}_accel_watch.txt")
                table = np.loadtxt(
                    io.BytesIO(b.replace(b";", b"")), dtype=wrist_data.TYPE, delimiter=",", ndmin=1
                )
                ix = np.flatnonzero(table["code"][1:] != table["code"][:-1]) + 1
                cells = []
                good = 0
                for a, end in pairwise(np.r_[0, ix, len(table)]):
                    k = wrist_data.CODES.index(table["code"][a].decode("ascii"))
                    periods.append(np.diff(table["time"][a:end]))
                    w = table["axis"][a : a + ((end - a) // 128) * 128].reshape(-1, 128, 3)
                    for j, window in enumerate(w):
                        if not np.all(np.abs(window / 9.80665) <= 16):
                            continue
                        key = hashlib.sha256(window.astype("<f8").tobytes()).digest()
                        hashes.update(key)
                        if key in seen:
                            old, group = seen[key]
                            if old == p:
                                own += 1
                            elif group == fold:
                                other += 1
                            else:
                                across += 1
                        else:
                            seen[key] = (p, fold)
                        cells.append(k)
                        dt = np.diff(table["time"][a + j * 128 : a + j * 128 + 128])
                        good += int(np.all((dt >= 37500000) & (dt <= 62500000)))
                        if fold == 2:
                            test_people.append(p)
                            labels.append(k)
                expect = doc["watch_sources"][p - 1600]["support"]
                ensure(np.bincount(cells, minlength=18).tolist() == expect, "replay changed")
                info.append(dict(person=p, regular=good))
    delay = np.concatenate(periods)
    check = doc["profiles"]["watch"]
    ensure(dormant_eval.codes(np.array(labels)) == check["labels"], "different order")
    return dict(
        schema="tfcd.wrist.audit.v1",
        dataset=wrist_data.SHA,
        windows=hashes.hexdigest(),
        subjects=info,
        intervals=len(delay),
        median_ticks=int(np.median(delay)),
        maximum_ticks=int(delay.max()),
        repeated=[own, other, across],
        test=dormant_eval.codes(np.array(test_people) - 1600),
        balance=balance(check, np.array(test_people)),
    )


def balance(check, persons):
    n = len(persons)
    labels = dormant_eval.read_codes(check["labels"], n, 18)
    selected = []
    counts = Counter()
    for i, p in enumerate(persons):
        key = p, labels[i]
        if counts[key] < 20:
            selected.append(i)
        counts[key] += 1
    out = {}
    for name, entry in (
        ("base", check["base"]),
        ("random", check["arms"]["random"]["loaded"]),
        ("selected", check["arms"]["residual"]["loaded"]),
        ("full", check["arms"]["residual"]["trials"][-1]),
    ):
        ok = labels == dormant_eval.read_codes(entry["predictions"], n, 18)
        rows = []
        for p in range(1640, 1651):
            v = ok[persons == p]
            rows.append([int(v.sum()), len(v)])
        out[name] = dict(
            people=rows,
            equal_people=str(sum(Fraction(a, b) for a, b in rows) / len(rows)),
            trimmed=[int(ok[selected].sum()), len(selected)],
        )
    return out


def audit(summary, doc):
    persons = 1600 + dormant_eval.read_codes(summary["test"], doc["profiles"]["watch"]["size"][2], 51)
    expected = np.array([sum(r["support"]) for r in doc["watch_sources"][-11:]])
    ensure(np.array_equal(persons, np.repeat(np.arange(1640, 1651), expected)), "removed people")
    ensure(
        summary["dataset"] == wrist_data.SHA
        and summary["schema"] == "tfcd.wrist.audit.v1"
        and summary["balance"] == balance(doc["profiles"]["watch"], persons)
        and summary["intervals"] == sum(row["samples"] - row["runs"] for row in doc["watch_sources"])
        and 0 < summary["median_ticks"] <= summary["maximum_ticks"]
        and len(summary["repeated"]) == 3
        and min(summary["repeated"]) >= 0,
        "damaged report",
    )
    for a, b in zip(summary["subjects"], doc["watch_sources"], strict=True):
        ensure(a["person"] == b["person"] and 0 <= a["regular"] <= sum(b["support"]), "bad sampling")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prior", type=Path, default=dormant_eval.PROTOCOL.parent / "evidence/dormant.json")
    args = p.parse_args()
    ref = json.loads(args.prior.read_bytes())
    result = measure(args.source, ref)
    audit(result, ref)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(result, sort_keys=True, separators=(",", ":")), file=f)
    print(
        "Repeated windows",
        result["repeated"],
        "regular",
        sum(z["regular"] for z in result["subjects"]),
        result["median_ticks"],
        result["maximum_ticks"],
    )
    for name, v in result["balance"].items():
        print(name, round(float(Fraction(v["equal_people"])), 4), v["trimmed"])
