"""Reconstruct the cue experiment from the raw accelerometer files and logged native decisions."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import har_eval
import numpy as np

from tfcd.artifacts import digest, fixture

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"native", "cue", "cue_all", "cue_hot", "cue_all_hot", "local", "knn24", "knn48"}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def bank(path):
    with ZipFile(path) as z, ZipFile(io.BytesIO(z.read("UCI HAR Dataset.zip"))) as data:
        tr, a, who = har_eval.load(data, "train")
        te, b, others = har_eval.load(data, "test")
    check(len(who) == 21 and len(others) == 9 and not who & others, "subject split")

    def vectors(w):
        return np.column_stack((w.mean(1), np.sqrt(np.sum(w * w, axis=2)).std(1)))

    features = vectors(tr)
    mu, sd = features.mean(0), features.std(0)
    return [((x - mu) / sd, bits) for x, bits in ((features, a), (vectors(te), b))]


def sample(pool, raw, i, real, *, draw=20000):
    def synth(data, rng, n):
        a = data[data[:, 0] >= data[:, 1]]
        b = data[data[:, 0] < data[:, 1]]
        left = a[rng.integers(len(a), size=n)]
        right = b[rng.integers(len(b), size=n)]
        mix = rng.uniform(0.2, 0.8, size=(n, 1))
        return left * mix + (1.0 - mix) * right

    pairs = []
    for holdout in range(2):
        rng = np.random.default_rng([200 + draw + i, (55 if real else 51) + holdout])
        if real:
            z, bits = pool[holdout]
            mask = np.flatnonzero(np.isin(bits, [3, 4]))
            y = bits[mask] - 3
            choose = np.hstack(
                [rng.choice(np.flatnonzero(y == v), size=340, replace=False) for v in (0, 1)]
            )
            rng.shuffle(choose)
            pairs.append((z[mask[choose]], y[choose]))
        else:
            src = raw[(i + 10 * holdout) % 20].copy()
            if holdout:
                src = synth(src, rng, 680)
            else:
                pos = rng.choice(len(src), 340, replace=False)
                src[pos] = synth(src, rng, 340)
            pairs.append((src, (src[:, 1] > src[:, 0]).astype(int)))
    return pairs


def as_bits(v):
    return "".join("1" if t else "0" for t in v)


def votes(x, y, q, *, lengths=(24, 48)):
    # Wire labels may be unsigned. Zero must vote -1 in 2*y-1.
    y = np.asarray(y, dtype=np.int64)
    # Rows contain the newest observation first, so stable ties break towards recency.
    ix = np.minimum(np.arange(len(x) + len(q)), len(x))[:, None] - 1 - np.arange(max(lengths))
    data = np.vstack((x, q))
    diff = x[ix] - data[:, None, :]
    dist = np.where(ix < 0, np.inf, np.sum(diff**2, axis=2))
    row = np.arange(len(data))[:, None]
    for k in lengths:
        selected = np.argsort(dist[:, :k], kind="stable", axis=1)[:, :5]
        chosen = ix[row, selected]
        net = np.where(chosen >= 0, y[chosen] * 2 - 1, 0).sum(1)
        newest = chosen.max(1)
        result = np.where(net == 0, (newest >= 0) & (y[newest] == 1), net > 0)
        yield as_bits(result[: len(x)]), as_bits(result[len(x) :])

    units = x / np.sqrt(np.sum(x * x, axis=1))[:, None]
    order = np.argsort(ix[: len(x), :24] % 24, kind="stable", axis=1)
    ring = ix[np.arange(len(x))[:, None], order]
    sim = np.where(ring >= 0, (units[ring] * units[:, None, :]).sum(2), 0)
    best = np.argsort(-sim, kind="stable", axis=1)[:, :3]
    score = (np.maximum(sim - 0.7, 0) * (2 * y[ring] - 1))[np.arange(len(x))[:, None], best]
    yield as_bits(score.sum(1) > 0), None


def validate(row, samples, sealed, *, capacities=None):
    (x, y), (q, target) = samples
    check(len(x) == len(q) == 680, "length")
    check(
        hashlib.sha256(np.vstack((x, q)).astype("<f8").tobytes()).hexdigest() == row["input_sha256"],
        "features",
    )
    flip = row["world"] == "reversing"
    regime = "0" * 160 + "1" * 140 + "0" * 120 + "1" * 140 + "0" * 120 if flip else "0" * 680
    y = np.bitwise_xor(y, np.array(list(regime), dtype=int))
    check(as_bits(y) == row["truth"] and as_bits(target) == row["target"], "truth")
    policy = row["paths"]
    if capacities is None:
        check(set(policy) == ARMS, "arms")
        lengths = (24, 48)
    else:
        check(set(policy) == set(capacities) | {"knn48", "knn64"}, "capacity arms")
        lengths = (48, 64)
    for k, (action, hold) in zip((*lengths, None), votes(x, y, q, lengths=lengths), strict=True):
        if k is None:
            local = action
            if capacities is None:
                check(policy["local"] == dict(action=local), "fallback ledger")
        else:
            check(policy[f"knn{k}"] == dict(action=action, hold=hold), "neighbor ledger")
    counts = {}
    for name, v in policy.items():
        check(set(v["action"]) <= {"0", "1"}, "decision")
        hit = [a == b for a, b in zip(v["action"], row["truth"], strict=True)]
        early = sum(sum(hit[i : i + 20]) for i in [160, 300, 420, 560]) if flip else 0
        data = dict(correct=sum(hit[60:]), first20=early, rest=sum(hit[60:]) - early)
        if name != "local":
            check(set(v["hold"]) <= {"0", "1"}, "holdout action")
            data["holdout"] = sum(a == b for a, b in zip(v["hold"], row["target"], strict=True))
        refname = {"native": "native_on", "knn48": "knn"}.get(name)
        if refname in sealed:
            ref = sealed[refname][row["index"]]
            check(ref["correct_60"] == data["correct"] and ref["holdout"] == data["holdout"], "reference")
        if name not in ("local", "knn24", "knn48", "knn64"):
            ctx = v["context"]
            check(
                v["safe"] == "11" + "0" * 678
                and v["local"] == local
                and v["action"][:2] == v["local"][:2],
                "local fallback",
            )
            check(len(ctx) == 680 and set(ctx) <= set("01234567"), "contexts")
            if capacities is not None:
                cap = capacities[name]
                check(max(map(int, ctx)) < cap and 0 <= v["final"] < cap, "bank overflow")
                expected = 553 if name == "dual64" or row["index"] == 0 else 0
                check(v["checked_after_restart"] == expected, "restart check missing")
            elif name != "native":
                check(ctx == regime and v["final"] == 0, "cue time")
            if name == "native" and "native_on" in sealed:
                check(v["final"] == sealed["native_on"][row["index"]]["final_context"], "frozen cue")
            joint = Counter(zip(regime[60:], ctx[60:], strict=True))
            labels, slots = Counter(regime[60:]), Counter(ctx[60:])
            data["f1"] = sum(
                max(2 * joint[r, c] / (labels[r] + slots[c]) for c in slots) for r in sorted(labels)
            ) / len(labels)
            data["contexts"] = len(set(ctx))
            data["switches"] = sum(ctx[t] != ctx[t - 1] for t in range(1, len(ctx)))
        counts[name] = data
    return counts


def verify_series(series, part, main, others, seed):
    check(set(part["totals"]) == set(series[0]) and set(part["contrasts"]) == set(others), "report keys")
    check(len(series) == 20 and series == part["scores"], "per-founder scores")
    for arm in series[0]:
        sums = {k: sum(s[arm][k] for s in series) for k in series[0][arm]}
        if "f1" in sums:
            sums["f1"] /= 20
        check(sums == part["totals"][arm], "totals")
    for other in others:
        diff = np.array([s[main]["correct"] - s[other]["correct"] for s in series])
        boot = np.random.default_rng(seed).choice(diff, size=(10000, 20)).sum(1)
        contrast = dict(
            delta=int(sum(diff)) / 12400,
            ci95=(np.quantile(boot, [0.025, 0.975]) / 12400).tolist(),
            wins=int(sum(diff > 0)),
            losses=int(sum(diff < 0)),
            ties=int(sum(diff == 0)),
        )
        check(contrast == part["contrasts"][other], "contrasts")


def verify(har, folder):
    report = json.loads((folder / "context-lock.json").read_bytes())
    ledger = folder / "events.jsonl"
    hard = ROOT / "research/evidence/hard.json"
    check(
        report["protocol"] == digest(ROOT / "research/CONTEXT_LOCK_PROTOCOL.md")
        and report["hard"] == digest(hard)
        and report["har"] == digest(har) == har_eval.SHA
        and report["ledger"] == digest(ledger),
        "fingerprints",
    )
    base = json.loads(hard.read_bytes())["tracks"]
    pool = bank(har)
    _, raw, _ = fixture()
    seen = {}
    with ledger.open() as stream:
        for line in stream:
            row = json.loads(line)
            task, w, i = row["track"], row["world"], row["index"]
            key = task + "/" + w
            series = seen.setdefault(key, [])
            check(i == len(series) and i < 20, "founder order")
            scores = validate(row, sample(pool, raw, i, task == "real"), base[task][w]["rows"])
            series.append(scores)
    check(
        set(seen)
        == set(report["cells"])
        == {"real/fixed", "real/reversing", "margin/fixed", "margin/reversing"},
        "grid",
    )
    met = True
    for key, series in seen.items():
        part = report["cells"][key]
        verify_series(series, part, "cue", ("knn48", "native"), 25122503)
        if key.startswith("real/"):
            met &= part["totals"]["cue"]["correct"] >= part["totals"]["knn48"]["correct"]
    check(bool(met) == report["oracle_reaches_knn"], "diagnosis")
    print(
        "80 streams, 54,400 questions and 54,400 holdouts independently recounted per arm with holdouts"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    verify(args.har, args.folder)
