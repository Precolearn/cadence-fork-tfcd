"""Match alerts at equal time and rotate intact alarm trains by founder."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from live_context_eval import ROOT
from shared_alert_scores import blocks, read_history, recent
from switch_outage_eval import shifted

from tfcd.artifacts import digest, fixture

PLAN = "98ff498f910edeb03c4ad80181734ee9df3fbb2a4055fd6d20d86b5da3912a39"
PROTOCOL = ROOT / "research/ALERT_CLOCK_PROTOCOL.md"
PREVIOUS = ROOT / "research/evidence/shared-alert.json"
PARENT = "2433a586a4a6e8adfc2b69d51d589d858b5e560f11aa2d44be04ce82c46354be"
COLUMNS = ["alerts", "errors", "saved_L", "lost_L", "saved_H", "lost_H"]
BINS = [(-20, -1), (0, 4), (5, 11), (12, 19), (20, 41), (42, 61)]
NAMES = ("reported", "accepted", "all_labels")


def tape(folder):
    demand(digest(PROTOCOL) == PLAN and digest(PREVIOUS) == PARENT, "scope")
    book = json.loads(PREVIOUS.read_bytes())
    rows = []
    signals = []
    for key, idx, header, ledger, flags in blocks(folder, book["tape"]):
        if key != "m7":
            continue
        i = header[1]
        gold = (shifted() if idx == 80 else fixture())[2][i]
        wrong, arrived, admitted = read_history(ledger, flags, gold, header[2] - 1)
        j, no_read, home = flags[:3]
        rows.append(
            [
                np.ones(680, bool),
                wrong,
                (j != no_read) & wrong,
                (j != no_read) & ~wrong,
                (j != home) & wrong,
                (j != home) & ~wrong,
            ]
        )
        signals.append([recent(r) >= 2 for r in (wrong & arrived, wrong & admitted, wrong)])
    demand(len(rows) == 82, "all trials")
    return np.array(rows), dict(zip(NAMES, np.array(signals).transpose(1, 0, 2), strict=True))


def controls(raw, alerts):
    groups = alerts[:80].reshape(4, 20, 680)
    results = []
    for phase in range(4):
        for person in range(20):
            switched = np.roll(groups, (phase, person), axis=(0, 1)).reshape(80, 1, 680)
            results.append((raw[:80] & switched).sum((0, 2)).tolist())
    gains = [r[2] - r[3] for r in results]
    return dict(scores=results, personal=gains[0] > max(gains[1:20]))


def reduced(a, b):
    f = Fraction(int(a), int(b))
    return [f.numerator, f.denominator]


def distribution(counts, limit):
    n = sum(counts.values())
    return dict(
        counts=sorted([[int(v), int(n0)] for v, n0 in counts.items()]),
        total=n,
        mean=reduced(sum(int(v) * n0 for v, n0 in counts.items()), n),
        tail=reduced(sum(n0 for v, n0 in counts.items() if v >= limit), n),
    )


def rotate(raw, alerts):
    rows = np.zeros((20, 680), int)
    expected = 0
    diff = raw[:, 2].astype(int) - raw[:, 3]
    for i, t in zip(*np.nonzero(diff), strict=True):
        j = i % 20 if i < 80 else 17
        rows[j] += diff[i, t] * alerts[i, (t - np.arange(680)) % 680]
        expected += int(diff[i, t]) * int(alerts[i].sum())
    joint = Counter({0: 1})
    for record in rows:
        new = Counter()
        for value, n in Counter(record.tolist()).items():
            for x, q in joint.items():
                new[x + value] += q * n
        joint = new
    actual = int(rows[:, 0].sum())
    independent = distribution(joint, actual)
    together = distribution(Counter(rows.sum(0).tolist()), actual)
    demand(independent["mean"] == together["mean"] == reduced(expected, 680), "uniform expectation")
    return dict(
        observed=actual,
        grouped=independent,
        common=together,
        lower=reduced(expected, 680 * int(raw[:, 2].sum()))
        if not raw[:, 3].any() and raw[:, 2].any()
        else None,
    )


def temporal(raw, alerts, cuts):
    clock = np.arange(680)
    bands = []
    occupied = np.zeros(680, bool)
    for a, b in BINS:
        sel = np.logical_or.reduce([(clock >= c + a) & (clock <= c + b) for c in cuts])
        demand(not (sel & occupied).any(), "cuts")
        occupied |= sel
        bands.append(sel)
    strata = []
    for mask in [*bands, ~occupied]:
        count = (raw[:, :, mask] & alerts[:, None, mask]).sum((0, 2)).tolist()
        strata.append([int(mask.sum()) * len(raw), int(raw[:, 1, mask].sum()), *count])
    first = []
    for c in cuts:
        pair = []
        for s, v in zip(alerts, raw, strict=True):
            found = np.flatnonzero(s[c : c + 62])
            if len(found):
                t = c + int(found[0])
                pair.append([t - c + 1, int(v[1, t : min(c + 62, t + 13)].sum()), min(13, c + 62 - t)])
            else:
                pair.append([0, 0, 0])
        first.append(pair)
    who, at = np.nonzero(alerts & ~np.pad(alerts[:, :-1], ((0, 0), (1, 0))))
    event = []
    for h in range(-12, 13):
        valid = (at + h >= 0) & (at + h < 680)
        event.append([int(valid.sum()), int(raw[who[valid], 1, at[valid] + h].sum())])
    return dict(windows=strata, first=first, onset=event)


def score(folder):
    raw, signals = tape(folder)
    panels = {}
    for name, alerts in signals.items():
        panels[name] = dict(
            pairing=controls(raw, alerts),
            eighty=rotate(raw[:80], alerts[:80]),
            all_normal=rotate(raw[:81], alerts[:81]),
            baseline=temporal(raw[:80], alerts[:80], [160, 300, 420, 560]),
            shifted=temporal(raw[80:81], alerts[80:81], [160, 296, 416, 560]),
            missing=temporal(raw[81:], alerts[81:], [160, 296, 416, 560]),
        )
    return dict(
        schema="tfcd.alert-clock.v1",
        protocol=PLAN,
        parent=PARENT,
        fields=COLUMNS,
        bins=[list(v) for v in BINS],
        panels=panels,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder))
