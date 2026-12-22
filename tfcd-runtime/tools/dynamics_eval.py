"""Cold identification on two physical recordings. No device control or future output API."""

import argparse
import hashlib
import json
import math
import tempfile
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np

from tfcd.artifacts import digest
from tfcd.dynamics import (
    HISTORY,
    HORIZONS,
    ORDERS,
    RIDGES,
    Predictor,
    Statistics,
    learn,
    rollout,
    windows,
)
from tfcd.journal import initialize, journal
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "research/DYNAMICS_PROTOCOL.md"
FILES = {
    "CascadedTanksFiles.zip": "eb0fa05851e8a7136846c2e3b61fbef87def78d0852c86ab91b02ac5db541b51",
    "EMPS.zip": "f0e575c2aba2cb1e236516eefb17674b7e1e4a28de6bfcdc5b5ad68193ef9f59",
}
DATA = {"tanks": (1024, 50, "V", 4.0), "position": (24841, 20, "m", 0.001)}
COLUMNS = ("output", "live", "given")


def read(directory):
    from scipy.io import loadmat

    for f, sha in FILES.items():
        ensure(digest(directory / f) == sha, "unexpected dataset bytes")
    with zipfile.ZipFile(directory / "CascadedTanksFiles.zip") as z:
        tank = loadmat(BytesIO(z.read("CascadedTanksFiles/dataBenchmark.mat")))
        ensure(tank["Ts"].item() == 4.0, "unexpected frequency")
        a, b = [np.hstack((tank["u" + part], tank["y" + part])) for part in ("Est", "Val")]
    axes = []
    with zipfile.ZipFile(directory / "EMPS.zip") as z:
        for f in ("DATA_EMPS.mat", "DATA_EMPS_PULSES.mat"):
            drive = loadmat(BytesIO(z.read(f)))
            ensure(
                np.max(np.abs(np.diff(drive["t"][:, 0]) - 0.001)) < 5e-8, "unexpected position sampling"
            )
            axes.append(np.hstack((drive["vir"], drive["qm"])))
    return {"tanks": (a, b), "position": tuple(axes)}


def fingerprint(a):
    return hashlib.sha256(np.asarray(a, dtype="<f8").tobytes()).hexdigest()


def metrics(error):
    def segment(v):
        return dict(
            n=len(v),
            s=float(v.sum()),
            a=float(np.abs(v).sum()),
            q=float(v @ v),
            maximum=float(np.abs(v).max()),
        )

    return dict(
        n=len(error),
        rmse=float(np.sqrt(np.mean(error**2))),
        mae=float(np.mean(np.abs(error))),
        bias=float(np.mean(error)),
        maximum=float(np.max(np.abs(error))),
        segments=[segment(chunk) for chunk in np.array_split(error, 4)],
    )


def load_again(p):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "memory"
        initialize(root)
        with journal(root) as disk:
            key = disk.publish(p.count, p.pack())
        with journal(root, min_generation=1) as disk:
            ensure(key == disk.current, "changed receipt")
            copy = Predictor.unpack(disk.current.data)
        ensure(copy.pack() == p.pack(), "changed model")
        return copy, dict(
            kind=p.kind,
            ridge=p.ridge,
            pairs=p.count,
            parameters=len(p.weights) + int(p.kind != "hold"),
            payload=len(p.pack()),
            disk=len(key.encode()),
            receipt=key.digest,
        )


def direct(training, test, warm, h, choice):
    past, plan, target = windows(test, h, start=warm - 1)
    baseline = past[:, -1, 1]
    guesses = {"hold": baseline, "velocity": baseline + h * (baseline - past[:, -9, 1]) / 8.0}
    restored = {}
    labels = {}
    for label, p in choice.models.items():
        new, labels[label] = load_again(p)
        available = plan if p.kind == "plan" else None
        a, b = (m.predict(past, available) for m in (p, new))
        ensure(np.array_equal(a, b), "restart changed predictions")
        guesses[label] = b
        restored[label] = new
    stats = Statistics(h)
    stats.record(*windows(training, h))
    for label, m in restored.items():
        ensure(stats.count == m.count, "pair count")
        refit = stats.fit(m.kind, m.ridge)
        given = plan if m.kind == "plan" else None
        ensure(
            np.allclose(guesses[label], refit.predict(past, given), rtol=1e-6, atol=1e-8),
            "large chunk-order effect",
        )
    return dict(
        h=h,
        trained=choice.prefix,
        validation=choice.validation,
        candidates=choice.scores,
        selected=labels,
        stats_bytes=stats.mean.nbytes + stats.scatter.nbytes,
        scores={
            label: dict(**metrics(pred - target), digest=fingerprint(pred))
            for label, pred in guesses.items()
        },
    ), restored


def recursive(train, test, warm, models):
    lo, hi = float(train[:, 1].min()), float(train[:, 1].max())
    limits = (2 * lo - hi, 2 * hi - lo)
    answer = {}
    for label in ("live", "output"):
        predictions = rollout(models[label], test[:warm], test[warm:, 0], limits)
        count = len(predictions)
        complete = count == len(test) - warm
        answer[label] = dict(
            steps=count,
            first_outside=None if complete else warm + count,
            scores=metrics(predictions - test[warm:, 1]) if complete else None,
            digest=fingerprint(predictions),
        )
    return dict(limits=limits, forecasts=answer, hold=metrics(test[warm - 1, 1] - test[warm:, 1]))


def evaluate(directory):
    raw = read(directory)
    # No identity, timestamps or test channel reaches model selection.
    fitted = [[learn(pair[0], h) for h in HORIZONS] for pair in raw.values()]
    alternate = [[learn(pair[0], h) for h in HORIZONS] for pair in reversed(raw.values())]
    results = {}
    for (name, (train, test)), fwd, rev in zip(raw.items(), fitted, reversed(alternate), strict=True):
        n, warm, unit, dt = DATA[name]
        ensure(train.shape == test.shape == (n, 2), "changed shapes")
        trials = []
        for h, choice, reversed_choice in zip(HORIZONS, fwd, rev, strict=True):
            for col in COLUMNS:
                ensure(choice.models[col].pack() == reversed_choice.models[col].pack(), "order leak")
            info, models = direct(train, test, warm, h, choice)
            trials.append(info)
            if h == 1:
                recursive_info = recursive(train, test, warm, models)
        results[name] = dict(
            train=fingerprint(train),
            test=fingerprint(test),
            warm=warm,
            dt=dt,
            unit=unit,
            horizons=trials,
            recursive=recursive_info,
        )
    return dict(
        schema="tfcd.dynamics.v1",
        protocol=digest(PROTOCOL),
        sources=FILES,
        results=results,
        matching_restarts=True,
        reversed_same=True,
    )


def check_scores(v, n):
    blocks = v["segments"]
    ensure(v["n"] == n and len(blocks) == 4, "number of predictions")
    for k, s in enumerate(blocks):
        ensure(
            s["n"] == n // 4 + int(k < n % 4)
            and 0 <= abs(s["s"]) <= s["a"] + 1e-9
            and s["q"] >= 0
            and 0 <= s["maximum"] <= s["a"] + 1e-9
            and s["a"] ** 2 <= s["n"] * s["q"] + 1e-8,
            "bad segment",
        )
    for key, expected in (
        ("bias", sum(s["s"] for s in blocks) / n),
        ("mae", sum(s["a"] for s in blocks) / n),
        ("maximum", max(s["maximum"] for s in blocks)),
        ("rmse", math.sqrt(sum(s["q"] for s in blocks) / n)),
    ):
        ensure(
            math.isfinite(v[key]) and math.isclose(v[key], expected, abs_tol=1e-12, rel_tol=1e-10),
            "mismatched score",
        )


def audit(doc):
    ensure(
        doc["schema"] == "tfcd.dynamics.v1"
        and doc["protocol"] == digest(PROTOCOL)
        and doc["sources"] == FILES
        and doc["matching_restarts"] is True
        and doc["reversed_same"] is True
        and set(doc["results"]) == set(DATA),
        "wrong physical protocol",
    )
    for name, r in doc["results"].items():
        n, w, unit, dt = DATA[name]
        ensure(
            (r["warm"], r["unit"], r["dt"]) == (w, unit, dt) and r["train"] != r["test"], "wrong source"
        )
        for h, t in zip(HORIZONS, r["horizons"], strict=True):
            cut = n * 3 // 4
            width = 24 if h == 1 else 29
            ensure(
                t["h"] == h
                and t["trained"] == cut - HISTORY - h + 1
                and t["validation"] == n - cut - h + 1
                and t["stats_bytes"] == 8 * (width + 1) * (width + 2),
                "invalid chronological split",
            )
            offered = t["candidates"]
            available = [k for k, v in ORDERS.items() if v <= width]
            ensure(
                set(offered) == set(available)
                and all(math.isfinite(e) and e >= 0 and a in RIDGES for e, a in offered.values()),
                "wrong trial options",
            )
            for label in COLUMNS:
                subset = [
                    k
                    for k in available
                    if label == "given" or (label == "live" and k != "plan") or k == "output"
                ]
                best = min(subset, key=lambda k: offered[k][0])
                model = t["selected"][label]
                ensure(
                    model["kind"] == best
                    and model["ridge"] == offered[best][1]
                    and model["pairs"] == n - HISTORY - h + 1
                    and model["parameters"] == ORDERS[best] + int(best != "hold")
                    and model["payload"] == 38 + 8 * ORDERS[best]
                    and model["disk"] == model["payload"] + 100,
                    "wrong restored model",
                )
                if best == "hold":
                    ensure(t["scores"][label] == t["scores"]["hold"], "changed hold")
            if t["selected"]["given"]["kind"] != "plan":
                ensure(t["scores"]["live"] == t["scores"]["given"], "unnecessary future input")
            ensure(set(t["scores"]) == set(COLUMNS) | {"hold", "velocity"}, "missing comparator")
            for score in t["scores"].values():
                check_scores(score, n - w - h + 1)
        rr = r["recursive"]
        check_scores(rr["hold"], n - w)
        ensure(
            set(rr["forecasts"]) == {"live", "output"} and rr["limits"][0] < rr["limits"][1],
            "rollout bounds",
        )
        for branch in rr["forecasts"].values():
            k = branch["steps"]
            if k == n - w:
                ensure(branch["first_outside"] is None, "wrong stopping point")
                check_scores(branch["scores"], k)
            else:
                ensure(
                    0 <= k < n - w and branch["first_outside"] == k + w and branch["scores"] is None,
                    "prefix reported as full",
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    doc = evaluate(args.data)
    audit(doc)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(doc, separators=(",", ":"), sort_keys=True, allow_nan=False), file=f)
    for name, result in doc["results"].items():
        for t in result["horizons"]:
            print(
                name,
                t["h"],
                [m["kind"] for m in t["selected"].values()],
                {k: float(f"{s['rmse']:.5g}") for k, s in t["scores"].items()},
            )
        print(
            "open",
            [
                (c, f["steps"], f["scores"]["rmse"] if f["scores"] else None)
                for c, f in result["recursive"]["forecasts"].items()
            ],
        )


if __name__ == "__main__":
    main()
