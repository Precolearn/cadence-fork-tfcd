"""Separate recordings for evaluating notices after learning. No optional labels are taught."""

import argparse
import json
from pathlib import Path

import natural_eval as chronology
import natural_source as ns
import numpy as np

from tfcd.artifacts import digest
from tfcd.trace import ensure

PROTOCOL = Path(__file__).resolve().parents[1] / "research/NOTICE_PROTOCOL.md"
MODES = ("transfer_frozen", "transfer_active")
PEOPLE = (1, 5, 6, 8, 9)


def read(path):
    with ns.protocol(path) as stream:
        members = sorted(k for k in stream.namelist() if "/Optional/" in k and k.endswith(".dat"))
        ensure(len(members) == len(PEOPLE), "unexpected optional recordings")
        for name, p in zip(members, PEOPLE, strict=True):
            ensure(name.endswith(f"/subject10{p}.dat"), "unexpected optional person")
            with stream.open(name) as src:
                rows = np.loadtxt(src, dtype=np.float64, usecols=ns.COLS, encoding="bytes", ndmin=2)
            yield ns.recording(p, rows, optional=True)


def header():
    return dict(
        schema="tfcd.optional.v1",
        dataset=ns.SHA,
        protocol=digest(PROTOCOL),
        physical_authority=False,
        real_time=False,
    )


def audit(doc, training):
    ensure(header() == doc["header"] and len(doc["people"]) == len(PEOPLE), "different optional task")
    for p, part in zip(PEOPLE, doc["people"], strict=True):
        info = part["info"]
        ensure(p == info["person"] and set(part["modes"]) == set(MODES), "changed participant")
        _, mask = ns.recover(info, optional=True)
        seconds, _ = ns.valid_seconds(mask)
        for mode, row in part["modes"].items():
            memory = training["modes"][mode]["rows"][p - 1]
            ensure(
                not row["questions"]
                and row["initial"] == row["final"] == memory["final"]
                and row["groups"] == memory["groups"]
                and row["bytes"] == memory["bytes"]
                and row["person"] == memory["person"] == p,
                "recording not strictly held out",
            )
            known = {k: n for k, n in row["groups"]}
            cost = sum(known.values())
            previous = older = latched = -1
            power = 0
            last = -1
            for end, (word, level, stable, visits, early) in zip(
                seconds, chronology.rows(row["windows"], len(seconds)), strict=True
            ):
                if end != last + 25:
                    previous = older = latched = -1
                    power = 0
                last = end
                ensure((word == -1 and not level) or (word in known and level in (1, 2)), "unknown code")
                ensure(
                    (not early and visits == cost)
                    or (early == 1 and word == previous and level == 2 and 0 < visits <= known[word]),
                    "bad search",
                )
                predicted = (
                    word
                    if word >= 0
                    and word == previous
                    and word != latched
                    and (power == 2 or word == older)
                    else -1
                )
                ensure(predicted == stable, "changed underlying detector")
                if stable >= 0:
                    latched = stable
                previous, older, power = word, previous, level


def run(source, training, archive):
    ensure(digest(source) == ns.SHA, "different archive")
    observations = []
    for rec in read(source):
        p = rec.info["person"]
        decisions = {}
        for mode in MODES:
            store = archive / str(p) / mode
            # Arguments choose the existing memory. Always disable teaching.
            decisions[mode] = chronology.run(rec, store, "transfer_frozen")
        observations.append(dict(info=rec.info, modes=decisions))
        print(p, rec.info["ticks"], rec.info["seconds"], flush=True)
    doc = dict(header=header(), people=observations)
    audit(doc, training)
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.memory / "natural.json").read_bytes())
    doc = run(args.source, data, args.memory)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
