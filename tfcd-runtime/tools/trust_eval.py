"""Blind temporal forecasts. The evaluator alone knows the train/test arrangement and future outcomes."""

import argparse
import json
import math
import tempfile
import zipfile
from io import BytesIO
from pathlib import Path

import dynamics_eval
import numpy as np

from tfcd.artifacts import digest
from tfcd.dynamics import HORIZONS, learn, windows
from tfcd.journal import initialize, journal
from tfcd.trace import ensure
from tfcd.trust import DECAY, Trust

PROTOCOL = dynamics_eval.ROOT / "research/TRUST_PROTOCOL.md"
CIRCUITS = {
    "SilverboxFiles.zip": "2398dda503ac4c30f46c7a1ba09d8a8864d001cc71bbeb59f207a054cc592d8c",
    "WienerHammerBenchMark.mat": "096e6128687efb664d146d28fc17db4c5a94f247c4b3a2e451319be1efb25ae2",
}
SHAPES = {
    "tanks": (1024, 1024, 50),
    "position": (24841, 24841, 20),
    "multisine": (65062, 21688, 50),
    "arrow": (65062, 40475, 50),
    "wh": (100000, 78800, 50),
}
LABELS = {"live", "output", "half", "revised", "permanent", "oracle"}


def datasets(directory):
    from scipy.io import loadmat

    for name, key in CIRCUITS.items():
        ensure(digest(directory / name) == key, "unexpected circuit")
    with zipfile.ZipFile(directory / "SilverboxFiles.zip") as z:
        data = loadmat(BytesIO(z.read("SilverboxFiles/SNLS80mV.mat")))
        a = np.column_stack((data["V1"][0], data["V2"][0]))
    pool = a[40650:127400]
    cut = len(pool) * 3 // 4
    recorded = loadmat(directory / "WienerHammerBenchMark.mat")
    wh = np.hstack([recorded["uBenchMark"], recorded["yBenchMark"]])[5200:184000]
    return {
        **dynamics_eval.read(directory),
        "multisine": (pool[:cut], pool[cut:]),
        "arrow": (pool[:cut], a[100:40575]),
        "wh": (wh[:100000], wh[100000:]),
    }


def restored(model):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "machine"
        initialize(root)
        with journal(root) as disk:
            key = disk.publish(model.tick + 1, model.pack())
        with journal(root, min_generation=1) as disk:
            ensure(disk.current == key, "changed checkpoint")
            reopened = Trust.unpack(disk.current.data)
        ensure(reopened.pack() == model.pack(), "changed forecasts")
        return reopened, dict(
            tick=model.tick,
            settled=model.settled,
            digest=key.digest,
            state=len(key.data),
            disk=len(key.encode()),
        )


def replay(y, base, live, h, decay):
    # At forecast j, j-h is the newest settled pair. Feed future measurements only at that point.
    weights = np.ones(len(base))
    cross = variance = 0.0
    for j, (b, later) in enumerate(zip(base[:-h], live[:-h], strict=True)):
        d = later - b
        variance = variance * decay + d * d
        cross = cross * decay + d * (y[j] - b)
        if variance > 0:
            weights[j + h] = min(1.0, max(0.0, cross / variance))
    return weights


def evaluate(train, test, warm, h):
    models = learn(train, h).models
    leader = Trust(models["output"], models["live"], warm=warm)
    new = None
    values = []
    for t, (u, y) in enumerate(test):
        if t == len(test) // 2:
            new, proof = restored(leader)
        row = leader.observe(t, u, y)
        if new is not None:
            ensure(row == new.observe(t, u, y), "changed forecast after restart")
        if row is not None:
            ensure(
                row.target == t + h and row.settled == max(0, len(values) + 1 - h), "missing pending pair"
            )
            values.append((row.output_only, row.live, row.estimate, row.weight))
    ensure(leader.pack() == new.pack() and leader.settled == len(values) - h, "mismatched suffix")
    b, later, z, a = np.asarray(values[:-h]).T
    history, _, target = windows(test, h, start=warm - 1)
    for label, actual in (("live", later), ("output", b)):
        expected = models[label].predict(history)
        ensure(np.allclose(actual, expected, atol=1e-9, rtol=1e-7), "batch discrepancy")
    ensure(np.array_equal(a, replay(target, b, later, h, DECAY)), "future feedback used")
    old = replay(target, b, later, h, 1.0)
    d = later - b
    ensure(np.array_equal(z, b + a * d), "forecast changed")
    best = min(1.0, max(0.0, float(d @ (target - b) / (d @ d)))) if d @ d else 1.0
    estimates = {
        "live": later,
        "output": b,
        "revised": z,
        "permanent": b + old * d,
        "half": b + 0.5 * d,
        "oracle": b + best * d,
    }
    return dict(
        h=h,
        checkpoint=proof,
        order=models["live"].kind,
        scores={k: dynamics_eval.metrics(v - target) for k, v in estimates.items()},
        weight=[float(v.mean()) for v in np.array_split(a, 4)],
        oracle=best,
        trace=dynamics_eval.fingerprint(np.column_stack([b, later, z, a, target])),
        restart_verified=len(test) - proof["tick"],
        settled=leader.settled,
    )


def summarise(results):
    def diff(row):
        first = row["scores"]["live"]["rmse"]
        now = row["scores"]["revised"]["rmse"]
        if not first:
            ensure(not now, "bad denominator")
            return 0.0
        return (now / first) ** 2 - 1.0

    group = {k: sum(diff(row) for row in rows) / len(HORIZONS) for k, rows in results.items()}
    sb = (group["multisine"] + group["arrow"]) / 2
    wh = group["wh"]
    return dict(relative=group, silver=sb, wh=wh, mean=(sb + wh) / 2, within_limit=max(sb, wh) <= 0.05)


def audit(doc):
    ensure(
        doc["schema"] == "tfcd.trust.v1"
        and doc["protocol"] == digest(PROTOCOL)
        and doc["sources"] == CIRCUITS | dynamics_eval.FILES
        and doc["decay"] == DECAY
        and set(doc["results"]) == set(SHAPES),
        "wrong test configuration",
    )
    for name, rows in doc["results"].items():
        _, n, w = SHAPES[name]
        for r, h in zip(rows, HORIZONS, strict=True):
            count = n - w - h + 1
            p = r["checkpoint"]
            ensure(
                r["h"] == h
                and r["settled"] == count
                and p["tick"] == n // 2
                and p["settled"] == n // 2 - w - h + 1
                and r["restart_verified"] == n - n // 2
                and 0 < p["state"] <= 2048
                and p["disk"] == 100 + p["state"]
                and len(p["digest"]) == 64,
                "missing restart or wrong counts",
            )
            ensure(
                len(r["weight"]) == 4
                and all(0 <= v <= 1 for v in [*r["weight"], r["oracle"]])
                and len(r["trace"]) == 64
                and set(r["scores"]) == LABELS,
                "bad forecast",
            )
            for scores in r["scores"].values():
                dynamics_eval.check_scores(scores, count)
            emp = r["scores"]
            ensure(
                emp["oracle"]["rmse"] <= min(emp[k]["rmse"] for k in ("live", "output", "half")) + 1e-12,
                "implausible oracle",
            )
            if r["order"] == "output":
                ensure(emp["live"] == emp["output"] == emp["revised"], "identical experts disagree")
            ensure(math.isfinite(emp["revised"]["rmse"]), "nonfinite result")
    ensure(doc["aggregate"] == summarise(doc["results"]), "wrong comparison")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for name, (train, test) in datasets(args.data).items():
        original, n, w = SHAPES[name]
        ensure(train.shape == (original, 2) and test.shape == (n, 2), "wrong data bounds")
        results[name] = []
        for h in HORIZONS:
            trial = evaluate(train, test, w, h)
            results[name].append(trial)
            print(
                name,
                h,
                trial["order"],
                {k: float(f"{v['rmse']:.6g}") for k, v in trial["scores"].items()},
                flush=True,
            )
    item = dict(
        schema="tfcd.trust.v1",
        protocol=digest(PROTOCOL),
        sources=CIRCUITS | dynamics_eval.FILES,
        decay=DECAY,
        results=results,
        aggregate=summarise(results),
    )
    audit(item)
    print(item["aggregate"])
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(item, allow_nan=False, separators=(",", ":"), sort_keys=True), file=f)


if __name__ == "__main__":
    main()
