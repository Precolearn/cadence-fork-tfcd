"""Decompose the UCI phone result into history, repeated clips and current signal."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import duet_eval
import har_eval
import numpy as np

from tfcd.artifacts import digest, fixture, write
from tfcd.session import AuditSession
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "research/HISTORY_PROTOCOL.md",
    "tools/history_eval.py",
    "tools/duet_eval.py",
    "tools/har_eval.py",
    "src/tfcd/session.py",
)
COUNT = 2947
START = 5023101
CASES = ((16, 0), (16, START), (1, 0), *((1, n) for n in range(START, START + 10)))
NAMES = ("zero", "one", "previous", "constant", "raw", "median", "median_s1", "fitted", "fitted_s1")


def inputs(src, dest):
    ensure(digest(src) == har_eval.SHA, "original ZIP changed")
    x, y, test, v = duet_eval.read(src)
    with ZipFile(src) as outer, ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:

        def ids(part):
            with z.open(f"UCI HAR Dataset/{part}/subject_{part}.txt") as p:
                return np.loadtxt(p, dtype=int)

        people = ids("test")
        ensure(
            len(set(people)) == 9
            and len(set(ids("train"))) == 21
            and not set(people) & set(ids("train")),
            "split",
        )
    train, _ = duet_eval.signals(x, y, len(x) * 16)
    more, t = duet_eval.signals(test, v, COUNT * 16)
    for label, array in (
        ("train", np.column_stack((train[::16], y < 3))),
        ("test", np.column_stack((more, t, np.repeat(people, 16)))),
    ):
        with (dest / f"{label}.bin").open("xb") as f:
            array.astype("<f8").tofile(f)


def signal(x):
    return np.maximum(x[:, 3] - np.sqrt((x[:, :3] ** 2).sum(1)), 0.0)


def calibrate(x, y):
    obs = signal(x)
    idx = np.argsort(obs, kind="stable")
    values = obs[idx]
    truth = y[idx].astype(int)
    # Candidate zero-positive side before the minimum, then after each distinct value.
    ends = np.flatnonzero(np.r_[values[1:] != values[:-1], True]) + 1
    stop = np.r_[0, ends]
    thresholds = np.r_[np.nextafter(values[0], -np.inf), values[ends - 1]]
    loss = int((truth == 0).sum()) + np.r_[0, np.cumsum(2 * truth - 1)][stop]
    best = int(loss.argmin())
    p = float(thresholds[best])
    ensure(int(loss[best]) == int(((obs > p) != y).sum()), "threshold selection")
    return dict(
        median=float(np.median(obs)), fitted=p, loss=int(loss[best]), n=len(x), mean=x.mean(0).tolist()
    )


def motor(model, x, y):
    actor = AuditSession(model)
    action = np.empty(len(y), dtype="u1")
    reward = None
    for j, obs in enumerate(x):
        due = (j + 1) * 1_000_000
        choice = actor.observe(obs, reward, release_ns=due, entered_ns=due, stamp_ns=due + 5000)
        ensure(not choice.detached and choice.local == (j < 2), "unexpected fallback")
        updated = actor.update()
        ensure((updated is None) == (j == 0), "update count")
        action[j] = choice.action
        reward = bool(action[j] == y[j])
    ensure(actor.pending == 0, "backlog")
    return action


def solve(m, x, y, thresholds):
    jumps = signal(x)
    values = {"zero": np.zeros_like(y), "one": np.ones_like(y), "previous": np.r_[np.uint8(0), y[:-1]]}
    center = np.asarray(thresholds["mean"], float)
    values["constant"] = motor(m, np.broadcast_to(center, x.shape), y)
    values["raw"] = motor(m, x, y)
    for kind in ("median", "fitted"):
        bit = jumps > thresholds[kind]
        values[kind] = bit.astype("u1")
        z = np.zeros_like(x)
        z[np.arange(len(x)), bit.astype(int)] = 1.0
        values[kind + "_s1"] = motor(m, z, y)
    return values


def counts(correct, groups):
    return {k: int(correct[v].sum()) for k, v in groups.items()}


def case(m, arr, width, seed, thresholds):
    order = np.random.default_rng(seed).permutation(COUNT) if seed else np.arange(COUNT)
    data = arr.reshape(COUNT, 16, 6)[order, :width].reshape(-1, 6)
    x = data[:, :4].copy()
    y = data[:, 4].astype("u1")
    ids = data[:, 5].astype(int)
    change = np.r_[False, y[1:] != y[:-1]]
    masks = dict(
        all=np.ones(len(y), bool),
        first=np.arange(len(y)) % width == 0,
        transition=change,
        same=(~change) & (np.arange(len(y)) > 0),
        initial=np.arange(len(y)) == 0,
        active=y == 1,
        still=y == 0,
    )
    masks.update({f"p{p}": ids == p for p in np.unique(ids)})
    result = {}
    for name, actions in solve(m, x, y, thresholds).items():
        result[name] = dict(
            correct=counts(actions == y, masks), actions=hashlib.sha256(actions.tobytes()).hexdigest()
        )
    return dict(
        width=width,
        seed=seed,
        order=hashlib.sha256(order.astype("<u4").tobytes()).hexdigest(),
        counts=counts(np.ones(len(y), bool), masks),
        results=result,
    )


def evaluate(dest):
    files = {k: digest(dest / f"{k}.bin") for k in ("train", "test")}
    train = np.fromfile(dest / "train.bin", "<f8").reshape(7352, 5)
    test = np.fromfile(dest / "test.bin", "<f8").reshape(COUNT * 16, 6)
    ensure(
        np.isfinite(train).all()
        and np.isfinite(test).all()
        and np.isin(train[:, 4], [0, 1]).all()
        and np.isin(test[:, 4], [0, 1]).all()
        and len(set(test[:, 5])) == 9,
        "invalid inputs",
    )
    model = fixture()[0][0]
    thresholds = calibrate(train[:, :4], train[:, 4])
    rows = [case(model, test, width, seed, thresholds) for width, seed in CASES]
    return dict(
        schema="tfcd.history.v1",
        origin=har_eval.SHA,
        files=files,
        wake={
            k: hashlib.sha256(
                test[:, :4].astype("<f8").tobytes() if k == "x" else test[:, 4].astype("<u8").tobytes()
            ).hexdigest()
            for k in ("x", "y")
        },
        source={k: digest(ROOT / k) for k in FILES},
        constants=thresholds,
        rows=rows,
    )


def check(report, reference, raw=None):
    ensure(
        report["origin"] == har_eval.SHA
        and report["schema"] == "tfcd.history.v1"
        and report["source"] == {k: digest(ROOT / k) for k in FILES}
        and all(reference["trace"]["input"]["data"][k] == v for k, v in report["wake"].items()),
        "HAR source",
    )
    ensure([(r["width"], r["seed"]) for r in report["rows"]] == list(CASES), "orders")
    for row in report["rows"]:
        n = row["counts"]
        ensure(
            set(row["results"]) == set(NAMES)
            and n["all"] == row["width"] * COUNT
            and n["first"] == COUNT
            and len([k for k in n if k.startswith("p")]) == 9,
            "coverage",
        )
        for scores in row["results"].values():
            c = scores["correct"]
            ensure(
                set(c) == set(n)
                and all(0 <= c[k] <= n[k] for k in c)
                and c["transition"] + c["same"] + c["initial"]
                == c["all"]
                == c["still"] + c["active"]
                == sum(v for k, v in c.items() if k.startswith("p")),
                "incomplete scores",
            )
        ensure(row["results"]["previous"]["correct"]["transition"] == 0, "leaked target")
    ensure(
        report["rows"][0]["results"]["raw"]["actions"] == reference["rows"][0]["actions"],
        "changed replay",
    )
    if raw:
        ensure(
            json.loads((raw / "report.json").read_bytes()) == report == evaluate(raw),
            "changed history results",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("zip", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--wake", type=Path, default=ROOT / "research/evidence/wake-har.json")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    inputs(args.zip, args.out)
    report = evaluate(args.out)
    check(report, json.loads(args.wake.read_bytes()))
    write(args.out / "report.json", report)
    print("method", *NAMES)
    for row in report["rows"]:
        print(row["width"], row["seed"], *(row["results"][k]["correct"]["all"] for k in NAMES))
