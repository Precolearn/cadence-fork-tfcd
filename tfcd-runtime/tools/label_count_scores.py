"""Certify past binary gains from class totals, then score transfer on a different half."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from file_order_scores import DRAWS_ALL, ROOT, hard, matrices, orders, source

from tfcd.artifacts import digest

PLAN = "bc52fb421337acd4ec618fe7f1c1114f070343f6a3ced53b430965ae437f2c5c"
PARENT = "a92ad19cce66269f2b6956c57294f8df034a93b0eb14b3eeabd713e8cdb697b7"
CLOCKS = ("draw", "file", "back")
SIZES = (20, 10, 5, 2, 1)
NAMES = (*map(str, SIZES), "default", "pair", "disagree")
COLUMNS = (
    "groups",
    "labels",
    "wins",
    "losses",
    "exact_plus",
    "exact_minus",
    "safe_plus",
    "safe_minus",
    "forced_plus",
    "forced_minus",
    "ideal_picks",
    "ideal_score",
    "review_picks",
    "review_score",
    "review_low",
    "review_guaranteed",
    "advance_picks",
    "advance_score",
    "advance_low",
    "advance_hurt",
    "advance_risk",
    "upper_score",
)


def floor(n, p, q, r):
    """Tight lower gain. p counts A=1,D=0 and q counts A=0,D=1."""
    return -(p + q) + 2 * np.maximum(0, np.maximum(q - r, r - (n - p)))


def mask_table(forecasts):
    d, h = np.asarray(forecasts[:2], dtype=np.int16)
    k = np.arange(20)
    return [*(k // n for n in SIZES), d, 2 * d + h, np.where(d == h, -1, d)]


def group_map(answers):
    arrays = []
    groups = []
    for scheme in mask_table(answers):
        keys = np.unique(scheme[scheme >= 0])
        lines = (scheme[None, :] == keys[:, None]).astype(np.int16)
        groups.append(len(lines))
        arrays.append(lines)
    matrix = np.concatenate(arrays)
    return matrix, np.cumsum([0, *groups])


def estimate(prefix, truth):
    """Exact and single-correction ranges using only totals per prespecified partition."""
    demand(len(truth) == 20 and prefix.shape[1] == 20 and len(prefix) >= 2, "binary block")
    words, ix = group_map(prefix)
    d = prefix[0]
    sizes = words.sum(1)
    p = ((prefix[1:] == 1) & (d == 0)).astype(int) @ words.T
    q = ((prefix[1:] == 0) & (d == 1)).astype(int) @ words.T
    y = truth.astype(int)
    reports = np.column_stack([y, y[:, None] + (1 - 2 * y[:, None]) * np.eye(20, dtype=int)])
    r = words @ reports
    bounds = []
    for first, second in ((p, q), (q, p)):
        value = floor(sizes[:, None], first[:, :, None], second[:, :, None], r)
        # One global report error can move the optimum by at most two.
        # A split above the minimum admits a one-count move toward it.
        sums = np.concatenate([np.zeros((len(p), 1, 21), int), np.cumsum(value, axis=1)], axis=1)
        bounds.append(np.diff(sums[:, ix, :], axis=1).transpose(1, 0, 2))
    lo, hi = bounds[0], -bounds[1]
    diff = np.count_nonzero(prefix[1:] != d, axis=1)
    # Only H is compared when counts cover just the two disagreement groups.
    lo[-1, 1:] = 0
    hi[-1, 1:] = 0
    safe = np.maximum(-diff[None, :, None], lo - 2)
    upper = np.minimum(diff[None, :, None], hi + 2)
    if len(diff) > 1:
        safe[-1, 1:] = upper[-1, 1:] = 0
    return np.diff(ix), np.diff(np.r_[0, np.cumsum(sizes)][ix]), lo[:, :, 0], hi[:, :, 0], safe, upper


def select(bound):
    return np.where(bound.max(axis=1) > 0, bound.argmax(axis=1) + 1, 0)


def check_range(votes, truth, result):
    _, _, lo, hi, safe, upper = result
    truth_score = (votes == truth).sum(1)
    delta = truth_score[1:] - truth_score[0]
    observed = np.broadcast_to(delta, lo.shape).copy()
    observed[-1, 1:] = 0
    demand(
        (lo <= observed).all()
        and (hi >= observed).all()
        and (safe <= observed[:, :, None]).all()
        and (upper >= observed[:, :, None]).all(),
        "winner outside interval",
    )
    demand(np.array_equal(lo[4], delta) and np.array_equal(hi[4], delta), "label readout")
    demand(np.all(lo[6:, 0] == delta[0]) and np.all(hi[6:, 0] == delta[0]), "recovered local margin")
    return truth_score


def audit(answers, truth):
    votes = answers[:-2]
    prev = estimate(votes[:, :20], truth[:20])
    check_range(votes[:, :20], truth[:20], prev)
    post = estimate(votes[:, 20:], truth[20:])
    score = check_range(votes[:, 20:], truth[20:], post)
    refs = (answers[:, 20:] == truth[20:]).sum(1)[[0, 1, -2, -1]]
    totals = {}
    trace = hashlib.sha256()
    for block in (prev, post):
        for a in block:
            trace.update(a.astype("<i2").tobytes())
    for arm, m in (("local", 1), ("all", len(votes) - 1)):
        ng, nt, a, b, c, e = post
        count = 8 if arm == "local" else 7
        exact = select(a[:count, :m])
        last = select(c[:count, :m])
        early = select(prev[4][:count, :m])
        for pick in (exact, last, early):
            trace.update(pick.astype("u1").tobytes())
        value = score[last]
        ref = score[early]
        baseline = score[0]
        demand(np.all(value >= baseline) and np.all(score[exact] >= baseline), "false certificate")
        good = score[1 : m + 1]
        row = np.column_stack(
            (
                ng[:count],
                nt[:count],
                np.full(count, np.any(good > baseline)),
                np.full(count, np.any(good < baseline)),
                (a[:count, :m] > 0).any(1),
                (b[:count, :m] < 0).any(1),
                (c[:count, :m, 0] > 0).any(1),
                (e[:count, :m, 0] < 0).any(1),
                (c[:count, :m, :] > 0).any(1).all(1),
                (e[:count, :m, :] < 0).any(1).all(1),
                exact != 0,
                score[exact],
                last[:, 0] != 0,
                value[:, 0],
                value.min(1),
                (last != 0).all(1),
                early[:, 0] != 0,
                ref[:, 0],
                ref.min(1),
                ref[:, 0] < baseline,
                ref.min(1) < baseline,
                np.full(count, score[: m + 1].max()),
            )
        )
        totals[arm] = row
    return totals, refs, trace.digest()


def evaluate(har, folder):
    parent = ROOT / "research/evidence/file-order.json"
    data = folder / "contexts.gz"
    demand(
        digest(ROOT / "research/LABEL_COUNT_PROTOCOL.md") == PLAN and digest(parent) == PARENT,
        "prior study",
    )
    prior = json.loads(parent.read_bytes())
    demand(digest(data) == prior["ledger"], "frozen archive")
    members, y, windows = source(har)
    results = {}
    with gzip.open(data, "rt") as f:
        for task, seed in DRAWS_ALL.items():
            for world, _ in hard.WORLDS:
                key = task + "/" + world
                tape = hashlib.sha256()
                values = defaultdict(lambda: np.zeros((8, len(COLUMNS)), int))
                compared = defaultdict(lambda: np.zeros(4, int))
                for i in range(20):
                    row = json.loads(next(f))
                    demand((row["track"], row["world"], row["index"]) == (task, world, i), "history")
                    idx = hard.draw_balanced(windows, y, np.random.default_rng([200 + seed + i, 56]))[2]
                    labels = y[idx]
                    demand(
                        members[idx].tolist() == row["person"]
                        and "".join(map(str, labels)) == row["truth"],
                        "subjects",
                    )
                    answers = {family: matrices(row, family) for family in ("native", "dual64")}
                    for person in np.unique(members):
                        ix = np.flatnonzero(members[idx] == person)
                        for tag, seq in orders(ix, idx, windows[idx]):
                            if not tag.startswith("same/"):
                                continue
                            clock = tag.split("/")[1]
                            for family, model in answers.items():
                                scored, ref, stamp = audit(model[:, seq], labels[seq])
                                tape.update(stamp)
                                compared[family, clock] += ref
                                for arm, stats in scored.items():
                                    values[family, clock, arm][: len(stats)] += stats
                panels = {}
                for (family, clock), ref in compared.items():
                    before = prior["cells"][key]["cells"][family]["same/" + clock]
                    demand(before["references"] == ref.tolist(), "reference questions")
                    item = dict(ref=ref.tolist())
                    for arm, length in (("local", 8), ("all", 7)):
                        scores = values[family, clock, arm][:length]
                        demand(
                            scores[4, 16:21].tolist() == [before[arm][0][k] for k in (0, 2, 3, 5, 6)],
                            "prior lead rule",
                        )
                        item[arm] = scores.tolist()
                    panels.setdefault(family, {})[clock] = item
                results[key] = dict(trace=tape.hexdigest(), panels=panels)
                print(key, panels["dual64"]["file"]["local"][0], flush=True)
        demand(not f.read(), "tail")
    return dict(
        schema="tfcd.label-count.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        archive=digest(data),
        fields=list(COLUMNS),
        groups=list(NAMES),
        primary=["dual64", "file", "local"],
        cells=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "out"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    save(args.out, evaluate(args.har, args.folder))
