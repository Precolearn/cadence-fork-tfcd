"""Rebuild the vote-offset controls and verify action, recovery and order effects."""

import argparse
import gzip
import json
from math import factorial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import build, sources
from check_capacity import recover
from check_context_lock import ROOT, bank, check, sample, validate
from check_switch_cause import replay

from tfcd.artifacts import digest, fixture
from tfcd.session import native

DRAW = {
    "real": 20000,
    "margin": 20000,
    "repeat": 25122508,
    "fresh1": 25122678,
    "fresh2": 25122679,
    "check1": 25122731,
    "check2": 25122732,
}
MASKS = (
    "base",
    "C",
    "A",
    "W",
    "U",
    "CA",
    "CW",
    "CU",
    "AW",
    "AU",
    "WU",
    "CAW",
    "CAU",
    "CWU",
    "AWU",
    "CAWU",
)
SLOTS = {"native": 8, "original64": 3, "dual24": 8, "dual64": 3}
SIZES = {k + "-" + m: v for k, v in SLOTS.items() for m in MASKS}
CONTROL = {k + "-base": k for k in SLOTS}
CONTROL.update(knn48="knn48", knn64="knn64")


def regenerate(variant):
    family, mask = variant.split("-")
    actor, control = sources(family)
    expected = {"C": 2, "A": 1, "W": 1, "U": 1}
    counts = dict.fromkeys(expected, 0)
    body = []
    for line in actor.splitlines():
        if "C" in mask and line.strip().startswith("self.last_votes[a]"):
            line = line.replace(
                "self.last_votes[a]", "(0.5 * (self.last_votes[a] - self.last_votes[1 - a]))"
            )
            counts["C"] += 1
        if "W" in mask and line.strip().startswith("if wrong || self.ans.mode == 1 ||"):
            body.extend(
                [
                    "        if wrong || self.ans.mode == 1 || {",
                    "            let votes = self.votes(self.context, &self.last_key, enabled);",
                    "            0.5 * (votes[a] - votes[1 - a]) < 0.2",
                ]
            )
            line = "        }"
            counts["W"] += 1
        if "U" in mask and "let unsure =" in line:
            line = line.replace("value[0].max(value[1])", "0.5 * (value[0] - value[1]).abs()")
            counts["U"] += 1
        if "A" in mask and "let rating =" in line:
            body.extend(
                [
                    "                    let half = 0.5 * (v[0] - v[1]);",
                    "                    let v = [half, -half];",
                ]
            )
            counts["A"] += 1
        body.append(line)
    check(all(counts[k] == v * int(k in mask) for k, v in expected.items()), "consumer edits")
    return "\n".join(body) + "\n", control


def edges(traces):
    out = {}

    def diff(a, b):
        hits = np.flatnonzero(
            np.frombuffer(a.encode(), dtype="u1") != np.frombuffer(b.encode(), dtype="u1")
        )
        return int(hits[0]) if hits.size else -1

    for new in SIZES:
        scheme, mask = new.split("-")
        if mask == "base":
            continue
        for site in mask:
            old = scheme + "-" + (mask.replace(site, "") or "base")
            a, b = traces[old], traces[new]
            c = diff(a["context"], b["context"])
            if c < 0 and a["final"] != b["final"]:
                c = 680
            m = diff(a["action"], b["action"])
            check(site != "A" or m < 0 or 0 <= c <= m, "first difference")
            out[old + ">" + new] = [c, m]
    return out


def allocate(result, k):
    data = {mask.replace("base", ""): result[k + "-" + mask][0] for mask in MASKS}
    impacts = dict.fromkeys("CAWU", 0)
    for mask, total in data.items():
        for letter in mask:
            factor = factorial(len(mask) - 1) * factorial(4 - len(mask))
            impacts[letter] += factor * (total - data[mask.replace(letter, "")])
    check(sum(impacts.values()) == 24 * (data["CAWU"] - data[""]), "effects")
    return impacts


def verify_row(row, samples, saved, libs, model, delays):
    tag = row["track"] + "/" + row["world"]
    i = row["index"]
    counts = validate(row, samples, {}, capacities=SIZES)
    traces = row["paths"]
    if tag in saved["cells"]:
        old = saved["cells"][tag]["scores"][i]
        for arm, past in CONTROL.items():
            check(
                all(counts[arm][k] == old[past][k] for k in counts[arm] if k != "f1"), "baseline scores"
            )
    y = row["truth"]
    result = {}
    for name, c in counts.items():
        v = traces[name]
        wins = 0
        if name in SIZES:
            replay(
                libs[name],
                model,
                (samples[0][0], samples[1][0]),
                y,
                v,
                i == 0 or (name == "dual64-base" and tag in saved["cells"]),
            )
            moves = [t for t in range(679) if v["context"][t] != v["context"][t + 1]]
            wins = sum(v["action"][t] == y[t] for t in moves)
        if row["track"] == "founders":
            for a, b in ((160, 300), (300, 420), (420, 560), (560, 680)):
                delays[name].append(recover(v["action"][a:b], y[a:b]))
        result[name] = [
            c["correct"],
            c["first20"],
            c["rest"],
            c["holdout"],
            wins,
            c.get("switches", 0) - wins,
        ]
    return result, edges(traces)


def verify(har, folder, report):
    proof = json.loads(report.read_bytes())
    prior = ROOT / "research/evidence/capacity.json"
    saved = json.loads(prior.read_bytes())
    plan = digest(ROOT / "research/VOTE_OFFSET_PROTOCOL.md")
    check(
        digest(har) == saved["har"] and proof["protocol"] == plan and proof["prior"] == digest(prior),
        "sources",
    )
    metadata = json.loads((folder / "variants.json").read_bytes())
    trace = folder / "offsets.gz"
    pool = bank(har)
    models, raw, _ = fixture()
    delays = {k: [] for k in (*SIZES, "knn48", "knn64")}
    cells = {}
    with TemporaryDirectory() as tmp, gzip.open(trace, "rt") as stream:
        libs = {}
        stamps = {}
        for name in SIZES:
            here = Path(tmp) / name
            libs[name] = native(build(here, *regenerate(name)))
            stamps[name] = {k: digest(here / "src" / (k + ".rs")) for k in ("actor", "control")}
        check(
            metadata
            == dict(
                protocol=plan,
                prior=digest(prior),
                source=stamps,
                ledger=digest(trace),
                extra_restarts=133,
                har=saved["har"],
                draws={k: v for k, v in DRAW.items() if k.startswith(("fresh", "check"))},
            ),
            "trace",
        )
        for task in ("real", "repeat", "fresh1", "fresh2", "check1", "check2", "margin", "founders"):
            for w in ("reversing", "fixed"):
                if task == "founders" and w == "fixed":
                    continue
                tag = task + "/" + w
                print(tag, flush=True)
                series = []
                moves = {}
                for i in range(20):
                    r = json.loads(next(stream))
                    check((r["track"], r["world"], r["index"]) == (task, w, i), "coverage")
                    if task == "founders":
                        pairs = [
                            (z, (z[:, 1] > z[:, 0]).astype(int)) for z in (raw[i], raw[(i + 10) % 20])
                        ]
                    else:
                        pairs = sample(pool, raw, i, task != "margin", draw=DRAW[task])
                    scores, logs = verify_row(r, pairs, saved, libs, models[i], delays)
                    series.append(scores)
                    for name, t in logs.items():
                        moves.setdefault(name, []).append(t)
                totals = {a: np.sum([trial[a] for trial in series], axis=0).tolist() for a in delays}
                cells[tag] = dict(
                    rows=series,
                    moves=moves,
                    totals=totals,
                    units24={s: allocate(totals, s) for s in SLOTS},
                )
        check(stream.read() == "", "tail")
    tests = {}
    passed = []
    for name in SIZES:
        h = b = m = 0
        for key, data in cells.items():
            scores = data["totals"]
            if key.startswith("margin/"):
                m += scores[name][0] >= scores["native-base"][0]
            elif key.startswith("check"):
                b += scores[name][0] >= scores["knn48"][0]
            elif not key.startswith("founders/"):
                h += scores[name][0] >= scores["knn48"][0]
        n = cells["founders/reversing"]["totals"][name][0]
        speed = sum((t or 681) <= 42 for t in delays[name])
        tests[name] = [h, b, m, n, speed]
        if h + b + m == 14 and n * 100 >= 98 * 12400 and speed == 80:
            passed.append(name)
    check(
        proof
        == dict(
            schema="tfcd.vote-offset.v1",
            protocol=plan,
            prior=digest(prior),
            primary="native-CAWU",
            trace=metadata,
            fields=["correct", "first20", "rest", "holdout", "after_win", "after_loss"],
            cells=cells,
            times=delays,
            checks=tests,
            passed=sorted(passed),
        ),
        "aggregates",
    )
    print("Verified 19,200 native histories, 38,400 pairs, gates and four offset roles.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for item in ("har", "folder", "report"):
        cli.add_argument(item, type=Path)
    verify(**vars(cli.parse_args()))
