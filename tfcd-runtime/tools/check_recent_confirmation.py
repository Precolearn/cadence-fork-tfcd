"""Independent rolling counts, history enumeration and conditional benefit check."""

import argparse
import hashlib
import json
import tempfile
from collections import deque
from pathlib import Path

from capacity_build import compile_variant
from check_disjoint import parse
from check_switch_direction import independent_paths
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

PLAN = "1d2423c15a1b5adb2fc3ed13ed854489c1478d9ca284b0e6a44d411b11101058"
PREVIOUS = "1c8f9b539c7c0dd88648c6f36eb13abeca3e307dbbe1e3d3f5762a774c0c4c28"
BASES = ("fixed", "fault", "lasting", "return")
RULES = ("CH", "close", "now", "past", "three", "simple", "absolute", "relative", "CA", "MH", "MA", "M3")


def exhaustive():
    valid = 0
    for left in range(256):
        for right in range(256):
            answers = [
                ((left ^ j).bit_count(), (right ^ j).bit_count())
                for j in (0, 1, 2, 4, 8, 16, 32, 64, 128)
            ]
            confirmed = all(score >= 5 and score > other for score, other in answers)
            q, h = answers[0]
            require(confirmed == (q > 5 and q > h + 2), "eight-position rule")
            valid += int(confirmed)
    return [256 * 256, 9 * 256 * 256, valid]


def checklist(events, received):
    outcome = deque(maxlen=8)
    switch = None
    for t, (event, y) in enumerate(zip(events, received, strict=True)):
        _, jump, old, paired, a, h, c, m = event[:8]
        if jump:
            switch = t
        near = switch is not None and switch >= 42 and t <= switch + 19
        recent = list(outcome)
        cw, hw, aw, mw = [sum(row[k] for row in recent) for k in range(4)]
        complete = t >= 10
        good = complete and cw - 1 > 4 and cw - 1 > hw + 1
        ca = complete and cw - 1 > 4 and cw - 1 > aw + 1
        mh = complete and mw - 1 > 4 and mw - 1 > hw + 1
        ma = complete and mw - 1 > 4 and mw - 1 > aw + 1

        def prior_wins(k, recent=recent):
            return sum(int(r[k]) - int(r[1]) for r in recent[-3:]) > 0

        permit = (
            good and old,
            good and near,
            good,
            old,
            prior_wins(0),
            complete and cw > 4 and cw > hw,
            complete and cw >= 6,
            complete and cw >= hw + 3,
            ca and old,
            mh and paired,
            ma and paired,
            prior_wins(3),
        )
        yield bytes(permit), cw, hw
        outcome.append((c == y, h == y, a == y, m == y))


def empty():
    return {
        key: {"n": 0, "H": 0, "A": 0, **{r: [0] * 6 for r in RULES}}
        for key in (*BASES, "aligned", "away")
    }


def add(totals, allowed, events, truth):
    a, h, c, m = [int(v == truth) for v in events[4:8]]
    totals["n"] += 1
    totals["A"] += a
    totals["H"] += h
    for name, flag in zip(RULES, allowed, strict=True):
        row = totals[name]
        baseline = a if name in ("MA", "CA") else h
        source = m if name.startswith("M") else c
        row[0] += source if flag else baseline
        if flag:
            row[1] += 1
            row[2 + source * 2 + baseline] += 1


def score(table):
    ok = {}
    for key in RULES:
        b = "A" if key.endswith("A") else "H"
        deltas = []
        for w, totals in table.items():
            result, number, bad, lose, win, both = totals[key]
            require(result - totals[b] == win - lose and bad + lose + win + both == number, "handoffs")
            require(totals["n"] == (37200 if w in BASES else 1200), "support")
            if w in BASES:
                deltas.append(win - lose)
        ok[key] = min(deltas) >= 0 and table["aligned"][key][4] > table["aligned"][key][3]
    ok["specific"] = ok["CH"] and not any(
        table[w][k][0] > table[w]["CH"][0] for w in BASES for k in ("three", "MH")
    )
    return ok


def check_batch(source, models, lib, side, start, expected=None):
    tables = [empty(), empty()]
    logs = [[], []]
    bad = [None, None]
    for rep, i, r, trials, _, c, d, mark in independent_paths(
        source, models, lib, side, range(start, start + 3)
    ):
        if expected:
            require(mark == expected[str(r)]["traces"][len(logs[r])], "original sequence changed")
        h = hashlib.sha256(bytes.fromhex(mark))
        for world in BASES:
            records, truth, shown = trials[world]
            for j, (allowed, q, u) in enumerate(checklist(records, shown)):
                h.update(allowed)
                if j < 60:
                    continue
                row = records[j]
                add(tables[r][world], allowed, row, truth[j])
                if world == "return" and (c < j <= c + 20 or d < j <= d + 20):
                    aligned = bool(r) == (j <= c + 20)
                    add(tables[r]["aligned" if aligned else "away"], allowed, row, truth[j])
                if bad[r] is None and allowed[0] and row[6] != truth[j] and row[5] == truth[j]:
                    bad[r] = [rep, i, world, j, q, u, truth[j], row[6]]
        logs[r].append(h.hexdigest())
    return {
        str(j): dict(worlds=t, traces=logs[j], passed=score(t), example=bad[j])
        for j, t in enumerate(tables)
    }


def verify(har, report):
    root = ROOT / "research"
    prior = root / "evidence/switch-direction.json"
    require(sha(prior) == PREVIOUS and sha(root / "RECENT_CONFIRMATION_PROTOCOL.md") == PLAN, "protocol")
    reference = json.loads(prior.read_bytes())
    require(sha(har) == reference["har"], "data")
    model_set = fixture()[0]
    data = list(parse(har))
    report_data = json.loads(report.read_bytes())
    tested = exhaustive()
    layouts = json.loads((root / "evidence/capacity.json").read_bytes())["source"]
    all_runs = {"known": {}, "fresh": {}}
    with tempfile.TemporaryDirectory() as temp:
        for arm in ("native", "dual64"):
            library = compile_variant(Path(temp), arm)
            require(
                {k: sha(Path(temp) / arm / "src" / (k + ".rs")) for k in ("actor", "control")}
                == layouts[arm],
                "layouts",
            )
            for side in (0, 1):
                key = arm + "/" + str(side)
                for name, rep in (("known", 3), ("fresh", 6)):
                    old = reference["cells"][key] if name == "known" else None
                    actual = check_batch(data, model_set, library, side, rep, old)
                    sealed = report_data["batches"][name][key]
                    for j in ("0", "1"):
                        for part in ("traces", "worlds", "passed", "example"):
                            require(
                                actual[j][part] == sealed[j][part],
                                name + " " + key + " " + j + " " + part,
                            )
                    all_runs[name][key] = actual
                    print("Verified", name, key, flush=True)
    expected = dict(
        schema="tfcd.recent-confirmation.v1",
        protocol=PLAN,
        parent=PREVIOUS,
        har=sha(har),
        streams=2 * 4 * 2 * 4 * 60,
        ticks=680 * 2 * 4 * 2 * 4 * 60,
        histories=tested,
        methods=list(RULES),
        batches=all_runs,
    )
    require(report_data == expected, "confirmation report")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    verify(args.har, args.report)
