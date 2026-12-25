"""Rebuild historical comparisons and validate every request for corroboration."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from check_single_fault import first_hit, get_path
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

PLAN = "81e3a40b797e8b41a7dd6bb167f096a1b5ea756fae170caa05462a6d255aa3f4"
SOURCE = "d688fc6c2a90a048ea3d40ef51ee2cfbeb6aa1d06ffe4d3e60115d5cfbbae9e4"


def majority_check():
    count = 0
    for answers in product((0, 1), repeat=3):
        target = int(sum(answers) >= 2)
        for ask in (False, True):
            cost = 1
            if ask:
                cost += 1 + (answers[0] != answers[1])
            result = answers[cost - 1]
            require((result != target) == (not ask and answers[0] != target), "vote resolution")
            require(cost == (1 if not ask else 2 + int(answers[0] != answers[1])), "vote cost")
            count += 1
    return count


def compare(x, y, a, q, lag):
    issued = np.flatnonzero(q)
    due = issued[issued + lag < 680]
    known = np.searchsorted(issued + lag, due)
    index = known[:, None] - np.arange(1, 49)
    rows = issued[np.maximum(0, index)]
    dist = np.sum((x[rows] - x[due, None]) ** 2, axis=2)
    dist[index < 0] = np.inf
    top = np.argsort(dist, axis=1, kind="stable")[:, :5]
    rr = np.arange(len(due))[:, None]
    valid = index[rr, top] >= 0
    neighbors = rows[rr, top]
    balance = np.where(valid, 2 * y[neighbors].astype(int) - 1, 0).sum(axis=1)
    latest = np.where(valid, neighbors, -1).max(axis=1)
    near = (balance > 0) | ((balance == 0) & (latest >= 0) & y[latest])
    # The local vote was fixed at issue. History below is visible only at receipt.
    history = np.r_[np.ones(3, bool), a[due] == y[due]]
    states = np.lib.stride_tricks.sliding_window_view(history, 4) @ np.array([8, 4, 2, 1])
    return (states + 16 * (near != a[due])).astype("u1")


def collect(f, h, x, y, goal, lag):
    root = get_path(f, h)
    size = int(root[1].sum())
    paths = np.stack([root] + [get_path(f, h) for _ in range(size)])
    actions, paid, holds = paths.transpose(1, 0, 2)
    codes = compare(x, y, actions[0], paid[0], lag)
    delays = first_hit(actions == y)
    require(np.all((delays[0] >= 20) & (delays[0] <= 42)), "original control")
    late = ((delays[1:] > 42) | (delays[1:] == 0)).any(axis=1)
    errors = (holds != goal).sum(axis=1)
    decline = errors[1:] > errors[0]
    m = len(codes)
    require(not (late[m:].any() or decline[m:].any()), "late item changed outcome")
    ballots = int(np.max(paid.sum(axis=1))) * 2 + 1
    trace = bytes(codes.tolist() + late.tolist() + decline.tolist())
    pairs = [(int(v), bool(s), bool(d)) for v, s, d in zip(codes, late[:m], decline[:m], strict=True)]
    return pairs, size, ballots, trace


def summarize(block):
    view = {name: [0] * 32 for name in ("clean", "late", "hold", "either")}
    for (code, loss, drop), n in block.items():
        view["clean"][code] += n
        wrong = code - 1 if code % 2 else code + 1
        view["late"][wrong] += n * loss
        view["hold"][wrong] += n * drop
        view["either"][wrong] += n * (loss or drop)
    return view


def fit_classes(block, width):
    bad = set()
    for code, loss, drop in block:
        if loss or drop:
            bad.add((code ^ 1) & (width - 1))
    return sorted(bad)


def simulate(block, choose):
    extra = late = hold = either = 0
    for (key, b, d), n in block.items():
        # Resolve each placement using actual ballots, not the clean code's guard.
        right = key & 1
        ballots = [1 - right, right, right]
        extra += n * choose(key)
        paid = 1
        if choose((key // 2) * 2 + ballots[0]):
            paid = 2 + int(ballots[0] != ballots[1])
        if ballots[paid - 1] != right:
            late += n * b
            hold += n * d
            either += n * (b or d)
    return dict(extra=extra, late=late, hold=hold, either=either)


def tabulate(block, other):
    choices = {
        "single": lambda _: False,
        "repeat": lambda _: True,
        "success": lambda k: k % 2 == 1,
        "failure": lambda k: k % 2 == 0,
        "conflict": lambda k: bool(k & 16) != (not bool(k & 1)),
    }
    policies = {k: simulate(block, fn) for k, fn in choices.items()}
    layouts = {}
    for width in (2, 16, 32):
        layouts[str(width)] = fit_classes(other, width)
        for family, donor in (("all", block + other), ("swap", other)):
            flagged = fit_classes(donor, width)
            policies[f"{family}{width}"] = simulate(
                block, lambda code, flagged=flagged, width=width: code % width in flagged
            )
            if family == "all":
                require(policies[f"all{width}"]["either"] == 0, "coverage")
                for key in flagged:
                    left = set(flagged) - {key}
                    miss = simulate(donor, lambda code, left=left, width=width: code % width in left)
                    require(miss["either"] > 0, "unnecessary class")
    return layouts, policies


def verify(ledger, report):
    require(sha(ROOT / "research/SECOND_VOTE_PROTOCOL.md") == PLAN, "protocol")
    original = json.loads(report.read_bytes())
    _, raw, _ = fixture()
    base = raw[:, :, 1] > raw[:, :, 0]
    y = base.copy()
    y[:, 160:300] ^= True
    y[:, 420:560] ^= True
    h = hashlib.sha256()
    groups = {}
    with gzip.open(ledger, "rb") as f:
        for key in ("instant/native", "delayed/native", "delayed/dual64"):
            lag = 4 if key.startswith("delayed") else 0
            blocks = [Counter(), Counter()]
            counts = [Counter(), Counter()]
            traces = [hashlib.sha256(), hashlib.sha256()]
            for _ in range(4 if lag else 21):
                for i in range(20):
                    b = i % 2
                    events, size, worst, data = collect(f, h, raw[i], y[i], base[(i + 10) % 20], lag)
                    blocks[b].update(events)
                    traces[b].update(data)
                    counts[b].update(streams=1, paid=size, pending=size - len(events))
                    counts[b]["max_votes"] = max(worst, counts[b]["max_votes"])
            passed = True
            receivers = {}
            for i, who in enumerate(("even", "odd")):
                layouts, policies = tabulate(blocks[i], blocks[1 - i])
                receivers[who] = dict(
                    trace=traces[i].hexdigest(),
                    counts=dict(counts[i]),
                    layouts=layouts,
                    policies=policies,
                    observations=summarize(blocks[i]),
                )
                s = policies["swap32"]
                if s["either"] or s["extra"] >= sum(blocks[i].values()):
                    passed = False
            groups[key] = dict(receivers=receivers, passed=passed)
            require(groups[key] == original["groups"][key], key)
            print("Verified request costs and held-out losses", key, flush=True)
        require(not f.read(1) and h.hexdigest() == SOURCE, "source record")
    require(
        original == dict(protocol=PLAN, source=SOURCE, patterns=majority_check(), groups=groups), "result"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ledger", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    verify(args.ledger, args.report)
