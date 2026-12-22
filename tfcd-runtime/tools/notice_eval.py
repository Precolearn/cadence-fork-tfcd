"""Replay the exact same raw votes, with no feedback from the scoring labels."""

import argparse
import json
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import continuous_eval
import natural_eval as ne
import natural_source as ns
import optional_eval
import pulse_eval
from field_eval import LABELS

from tfcd.artifacts import digest
from tfcd.live import Evidence
from tfcd.notices import POLICIES, Notices
from tfcd.trace import ensure


@dataclass(frozen=True)
class Sample:
    ms: int
    raw: int
    power: int
    memory: str
    gap: bool = False


def independent(samples, mode):
    # A second implementation uses array positions and runs of equal names
    # in the raw predictions. It never sees a runtime notification.
    lo = 0
    previous = {}
    posted = set()
    name = -1
    notices = []
    for i, x in enumerate(samples):
        if x.gap:
            name = -1
        if x.gap or (i and x.memory != samples[i - 1].memory):
            lo = i
        w = x.raw
        if w < 0:
            continue
        if w in previous and x.ms - previous[w] >= 30000:
            posted.discard(w)
        previous[w] = x.ms
        if i - lo < 1 or samples[i - 1].raw != w or w == name:
            continue
        if samples[i - 1].power < 2 and (i - lo < 2 or samples[i - 2].raw != w):
            continue
        if mode in ("quorum", "cautious"):
            eligible = [a.power for a in samples[max(i - 6, lo) : i + 1] if a.raw == w]
            if len(eligible) < 4 or 2 not in eligible:
                continue
        name = w
        if w == 0 or (mode in ("quiet", "cautious") and w in posted):
            continue
        notices.append([x.ms, w])
        posted.add(w)
    return notices


def decisions(samples, names):
    words = {code: key for code, key in names.items() if code >= 0}
    inverse = {name: k for k, name in words.items()}
    policies = {p: Notices(p) for p in POLICIES}
    traces = {p: [] for p in POLICIES}
    votes = Evidence()
    for j, s in enumerate(samples):
        if s.gap or (j and s.memory != samples[j - 1].memory):
            votes.reset(gap=s.gap)
            for f in policies.values():
                f.apply(dict(event="gap" if s.gap else "taught"))
        word = words[s.raw] if s.raw >= 0 else None
        ok, stable = votes.push(word, s.power == 2)
        observation = dict(
            event="observation",
            clip=j + 1,
            sha256=s.memory,
            at_ns=s.ms * 1_000_000,
            observed=word,
            agreement=ok,
            strength=s.power,
            stable=stable,
            physical_authority=False,
        )
        for p, f in policies.items():
            response = f.apply(observation)
            label = response["notice"]
            if label:
                traces[p].append([s.ms, inverse[label]])
            if p == "usual":
                ensure(label == (None if stable == "其他" else stable), "ordinary timing disagrees")
            ensure(
                response["physical_authority"] is False and response["sha256"] == s.memory,
                "changed observation",
            )
    for p, events in traces.items():
        ensure(events == independent(samples, p), "notification mismatch")
    return traces


def classify(times, truth, allowed):
    ends = [b for _, b, _ in truth]
    correct = set()
    blocked = set()
    delays = []
    counts = Counter(
        {
            k: 0
            for k in (
                "hits",
                "duplicates",
                "wrong_activity",
                "wrong_transition",
                "unseen",
                "unseen_intervals",
                "events",
                "other_intervals",
                "interrupted",
                "rejected",
                "issued",
            )
        }
    )
    counts.update(
        events=sum(w in allowed for _, _, w in truth),
        unseen_intervals=sum(w > 0 and w not in allowed for _, _, w in truth),
        other_intervals=sum(w == 0 for _, _, w in truth),
    )
    for t, w in times:
        if w not in allowed:
            counts["rejected"] += 1
            continue
        counts["issued"] += 1
        j = bisect_left(ends, t)
        start, stop, k = truth[j]
        ensure(start < t <= stop and k >= 0, "outside time range")
        if k == 0:
            counts["wrong_transition"] += 1
        elif k not in allowed:
            counts["unseen"] += 1
            blocked.add(j)
        elif w != k:
            counts["wrong_activity"] += 1
        elif j in correct:
            counts["duplicates"] += 1
        else:
            correct.add(j)
            delays.append(t - start)
    counts.update(hits=len(correct), missed=counts["events"] - len(correct), interrupted=len(blocked))
    counts["wrong"] = counts["wrong_activity"] + counts["wrong_transition"] + counts["unseen"]
    ensure(
        counts["issued"] == counts["hits"] + counts["wrong"] + counts["duplicates"], "unaccounted notices"
    )
    return counts, delays


def natural(person, row, optional):
    y, mask = ns.recover(person, optional=optional)
    seconds, _ = ns.valid_seconds(mask)
    updates = {t: receipt for t, _, _, receipt in row["questions"]}
    before = row["initial"]
    previous = -1
    samples = []
    usual = []
    for t, (w, v, stable, _, _) in zip(seconds, ne.rows(row["windows"], len(seconds)), strict=True):
        elapsed = (t + 1) * 40
        samples.append(Sample(elapsed, w, v, before, t != previous + 25))
        if stable > 0:
            usual.append([elapsed, stable])
        before = updates.get(t, before)
        previous = t
    ensure(before == row["final"], "changed memory")
    traces = decisions(samples, ns.NAMES)
    ensure(traces["usual"] == usual, "original recording changed")
    truth = [(a * 10, b * 10, k) for a, b, k in ns.intervals(y)]
    return person["person"], samples, traces, truth, set(ns.NAMES) - {0}


def synthetic(item, reference, seed):
    p = item["person"]
    offset, order, _, starts = continuous_eval.schedule(p - 1, seed)
    known = {LABELS.index(name) + 1 for name in reference["paths"]}
    votes = pulse_eval.unpack(item["tests"][str(seed)]["raw"]).tolist()
    samples = [
        Sample(offset * 40 + i * 1000, w if w else -1, v, item["sensor"])
        for i, (w, v) in enumerate(votes, 1)
    ]
    names = dict(enumerate(LABELS, 1))
    traces = decisions(samples, names)
    truth = [
        (a * 40, b * 40, k + 1) for a, b, k in zip(starts, [*starts[1:], 570 * 125], order, strict=True)
    ]
    return p, samples, traces, truth, known


def group(streams):
    people = []
    totals = {k: Counter() for k in POLICIES}
    timing = {k: [] for k in POLICIES}
    for p, samples, traces, truth, allowed in streams:
        values = {}
        for k, times in traces.items():
            result, waits = classify(times, truth, allowed)
            totals[k].update(result)
            timing[k].extend(waits)
            values[k] = dict(result, **ne.delay(waits))
        people.append(dict(person=p, seconds=len(samples), traces=traces, values=values))
    return dict(people=people, totals={k: dict(totals[k], **ne.delay(timing[k])) for k in POLICIES})


def solve(train, quality, optional, pulse, watch):
    optional_eval.audit(optional, train)
    result = dict(
        protocol=digest(optional_eval.PROTOCOL),
        schema="tfcd.notice.v1",
        physical_authority=False,
        real_time=False,
    )
    result["natural"] = {}
    for mode in ne.MODES:
        data = train["modes"][mode]
        counts = group(
            natural(info, row, False) for info, row in zip(quality["people"], data["rows"], strict=True)
        )
        ref = data["summary"]["totals"]
        row = counts["totals"]["usual"]
        ensure(
            all(
                row[key] == ref[key]
                for key in (
                    "hits",
                    "missed",
                    "duplicates",
                    "wrong_transition",
                    "wrong_activity",
                    "median_ms",
                    "p95_ms",
                )
            ),
            "baseline discrepancy",
        )
        result["natural"][mode] = counts
    result["optional"] = {
        k: group(natural(part["info"], part["modes"][k], True) for part in optional["people"])
        for k in optional_eval.MODES
    }
    result["short"] = {}
    for seed in pulse_eval.SEEDS:
        sets = group(
            synthetic(item, ref, seed)
            for item, ref in zip(pulse["rows"], watch["groups"][0]["rows"], strict=True)
        )
        check = sets["totals"]["usual"]
        ensure(check["events"] == 640 and check["unseen_intervals"] == 880, "different duration group")
        result["short"][str(seed)] = sets
    return result


def study(paths):
    return solve(*[json.loads(p.read_bytes()) for p in paths])


def audit(doc, *args):
    ensure(doc == solve(*args), "unexpected notice response")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "evidence", nargs=5, type=Path, help="natural, quality, optional, pulse and watch json"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    doc = study(args.evidence)
    for key in ("natural", "optional", "short"):
        for mode, stats in doc[key].items():
            print(key, mode, flush=True)
            for k, measure in stats["totals"].items():
                print(
                    k,
                    *[
                        measure[f]
                        for f in (
                            "hits",
                            "missed",
                            "duplicates",
                            "wrong_activity",
                            "wrong_transition",
                            "unseen",
                            "interrupted",
                            "wrong",
                            "median_ms",
                            "p95_ms",
                        )
                    ],
                    flush=True,
                )
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")), file=f)
