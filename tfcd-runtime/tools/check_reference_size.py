"""Hold the clock fixed, refit via augmented least squares, settle at the first overdraft."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_anchor_return import shifts
from check_cohort_alarm import original, packet, read
from check_context_lock import ROOT, check
from check_route_balance import KEYS, assess

from tfcd.artifacts import digest, fixture
from tfcd.session import native

NAMES = ["pair", "other48", "other24", "local", "average", "other96", "other384", "pair96"]
TEST = [2027010401, 2027010501, 2027010601]
COUNT = ["armed", "alarms", "announced", "multiple"]
EXTRA = ["all_in", "armed_in", "offered", "first_win", "first_loss", "late_lock", "missed", "avoided"]


def refits(a, b):
    query = b[0][24:]

    def fit(m, n):
        train = np.concatenate([b[0][:n], a[0][:m]])
        left = np.column_stack([train, np.ones(m + n)])
        matrix = np.vstack((np.eye(5)[:4], left))
        targets = np.r_[np.zeros(4), b[1][:n], a[1][:m]]
        beta = np.linalg.lstsq(matrix, targets, rcond=None)[0]
        return query @ beta[:4] + beta[4]

    own = fit(0, 24)
    their = fit(24, 0)
    values = [
        fit(24, 24),
        fit(48, 0),
        their,
        own,
        (own + their) / 2,
        fit(96, 0),
        fit(384, 0),
        fit(96, 24),
    ]
    return dict(zip(NAMES, [(x >= 0.5).astype(int) for x in values], strict=True))


def proposal(guess, y, home, who, bells):
    owners = np.searchsorted(np.unique(who), who)
    indices = np.arange(36, len(y))
    votes = 2 * (guess != y).astype(int) - 1
    points = np.zeros((int(owners.max()) + 1, len(y) + 1), dtype=int)
    points[owners, np.arange(1, len(y) + 1)] = votes
    running = points.cumsum(axis=1)
    counts = np.r_[0, votes.cumsum()]
    since = np.searchsorted(bells, indices + 24, side="right")
    edge = np.maximum(indices - 64, np.array([0, *[t - 24 for t in bells]])[since])
    own = running[owners[36:], indices] - running[owners[36:], edge]
    global_net = counts[indices] - counts[indices - 24]
    flip = (own >= 2) | ((abs(own) < 2) & (global_net >= 8))
    keep = (own <= -2) | ((abs(own) < 2) & (global_net <= -8))
    return np.where(flip, 1 - guess[36:], np.where(keep, guess[36:], home[36:]))


def budget(offer, truth, who, h, a, on):
    baseline = (h == truth).astype(int)
    use = (offer == truth).astype(int) - baseline if on else np.zeros(len(offer), int)
    paid = use.copy()
    raw = int(((a == truth).astype(int) - baseline).sum())
    win = loss = late = 0
    for v in np.unique(who):
        positions = np.flatnonzero((who == v) & (use != 0))
        if len(positions) == 0:
            continue
        steps = use[positions]
        hits = np.flatnonzero(steps.cumsum() == -1)
        if hits.size:
            paid[positions[hits[0] + 1 :]] = 0
            late += int(hits[0] != 0)
        loss += int(steps[0] < 0)
        win += int(steps[0] > 0)
    return paid, [
        raw,
        raw * int(on),
        int(use.sum()),
        win,
        loss,
        late,
        int(np.sum(use > paid)),
        int(np.sum(use < paid)),
    ]


def panel(lib, models, draws, side, w):
    mark = hashlib.sha256()
    values = {name: [] for name in NAMES}
    home = near = 0
    extra = {name: [] for name in NAMES}
    counts = COUNT + EXTRA if w == "fixed" else COUNT
    for model, (cuts, streams) in zip(models, draws, strict=True):
        x, base, who, order = streams[side]
        n = {"fixed": 0, "one": 1, "minor": len(order) // 2, "all": len(order)}[w]
        in_set = np.isin(who, order[:n])
        changed = in_set & (np.searchsorted(cuts, np.arange(len(x)), side="right") % 2 == 1)
        y = base ^ changed
        _, h, k = original(lib, model, x, y)
        home += int(np.sum(h[60:] == y[60:]))
        near += int(np.sum(k[60:] == y[60:]))
        for trace in (who, y, h, k, changed[60:]):
            mark.update(trace.astype("u1").tobytes())
        answers = refits(streams[1 - side], streams[side])
        for name in NAMES:
            guess = answers[name]
            armed, _, ticks, _ = shifts(guess, y[24:], 8)
            issued = proposal(guess, y[24:], h[24:], who[24:], ticks)
            gains, stats = budget(issued, y[60:], who[60:], h[60:], guess[36:], armed)
            for vector in (guess, issued, abs(gains)):
                mark.update(vector.astype("u1").tobytes())
            extra[name].append(
                [int(armed), len(ticks), int(bool(ticks)), int(len(ticks) > 1)]
                + (stats if w == "fixed" else [])
            )
            values[name].append(
                assess(gains, guess[36:], h[60:], y[60:], who[60:], in_set[60:], changed[60:], cuts)
            )
    records = {}
    for name, a in values.items():
        totals = np.sum(a, axis=0)
        totals[9:11] = np.max(a, axis=0)[9:11]
        ok = bool(home + totals[1] >= max(home, near))
        records[name] = dict(
            zip(KEYS, map(int, totals), strict=True),
            scores_ok=ok,
            passed=bool(ok and totals[0] and totals[9] <= 1 and min(totals[2:6]) >= 0),
        )
    return dict(
        trace=mark.hexdigest(),
        account={
            n: dict(zip(counts, map(int, np.sum(t, axis=0)), strict=True)) for n, t in extra.items()
        },
        home=home,
        knn=near,
        methods=records,
        primary=values["pair"],
    )


def verify(har, report):
    groups = read(har)
    models, _, _ = fixture()
    cells = {}
    with TemporaryDirectory() as folder:
        lib = native(compile_variant(Path(folder), "native"))
        for start in (2026123001, 2026123101, 2027010101, *TEST):
            draws = [packet(groups, start + i) for i in range(20)]
            for side, tag in enumerate(("train", "test")):
                for w in ("fixed", "all", "one", "minor"):
                    key = f"{start}/{tag}/{w}"
                    out = panel(lib, models, draws, side, w)
                    for k in out:
                        check(out[k] == report["cells"][key][k], key + "/" + k)
                    cells[key] = out
                    print(key, flush=True)
    check(
        report
        == dict(
            schema="tfcd.reference-size.v1",
            test=TEST,
            protocol=digest(ROOT / "research/REFERENCE_SIZE_PROTOCOL.md"),
            parent=digest(ROOT / "research/evidence/recent-scope.json"),
            har=digest(har),
            fields=KEYS,
            cells=cells,
        ),
        "all fields",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    verify(args.har, json.loads(args.result.read_bytes()))
    print(
        "Verified reference origins, native baselines, every candidate choice, and censored gains and losses."
    )
