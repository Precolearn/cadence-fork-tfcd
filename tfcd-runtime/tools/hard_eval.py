"""Harder honest-feedback benchmark with headroom. Unit of analysis is the founder."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import har_eval
import numpy as np
from fault_eval import demand, save
from feedback_eval import (
    HOLD,
    TICKS,
    WARM,
    Majority,
    Native,
    contrast_block,
    holm,
    interpolate,
)
from learning_eval import SWITCHES

from tfcd.artifacts import digest, fixture

BASE = Path(__file__).resolve().parents[1]
PROTOCOL = BASE / "research/HARD_PROTOCOL.md"
LEVELS = (0.25, 0.5, 1.0)
LEARNERS = ("native_off", "native_on", "majority", "knn", "scrambled", "ceiling")
NATIVE = ("native_off", "native_on")
WORLDS = (("reversing", True), ("fixed", False))
METRICS = (("stream", "stream"), ("holdout", "holdout_rate"))
PAIRS = (
    ("native_on-native_off", "native_on", "native_off"),
    ("native_on-knn", "native_on", "knn"),
    ("native_on-majority", "native_on", "majority"),
    ("native_on-scrambled", "native_on", "scrambled"),
    ("ceiling-native_on", "ceiling", "native_on"),
)
SIT, STAND = 3, 4
HALF = 64
KNN_K, KNN_MEM = 5, 48
RIDGE = 1.0
PILOT_SEED = 10_000
FORMAL_SEED = 20_000
SEEDS = dict(
    mix=51,
    half=52,
    noise_tr=53,
    noise_te=54,
    real_tr=55,
    real_te=56,
    scramble=57,
    boot=58,
)


def founder_inputs(x, pilot):
    if not pilot:
        return x
    return np.stack([np.asarray(x[(i + 7) % 20][::-1], dtype=np.float64) for i in range(len(x))])


def rule_at(tick, reverse):
    return (sum(tick >= s for s in SWITCHES) % 2) if reverse else 0


def labels_from(clean, reverse):
    bits = np.argmax(np.asarray(clean)[:, :2], axis=-1)
    return np.array([int(b) ^ rule_at(t, reverse) for t, b in enumerate(bits)], dtype=np.int64)


def load_har(path):
    demand(hashlib.sha256(path.read_bytes()).hexdigest() == har_eval.SHA, "source digest")
    with ZipFile(path) as outer, ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
        train, ytr, people = har_eval.load(z, "train")
        test, yte, others = har_eval.load(z, "test")
    demand(not people & others, "subject leakage")
    return train, ytr, people, test, yte, others


def window_noise(windows):
    half = np.asarray(windows, dtype=np.float64)[:, :HALF, :]
    stacked = np.concatenate([half, np.linalg.norm(half, axis=2, keepdims=True)], axis=2)
    centered = stacked - stacked.mean(axis=1, keepdims=True)
    return centered.reshape(-1, 4)


def unit_scale(train, test):
    std = np.asarray(train, dtype=np.float64).std(axis=0)
    demand(np.all(std > 0) and np.all(np.isfinite(std)), "noise scale")
    return train / std, test / std, std


def stretch(series, rng, n=TICKS):
    demand(len(series) >= n, "noise series")
    start = int(rng.integers(0, len(series) - n + 1))
    return np.asarray(series[start : start + n], dtype=np.float64), start


def har_features(windows):
    values = np.asarray(windows, dtype=np.float64)
    mean = values.mean(axis=1)
    spread = np.linalg.norm(values, axis=2).std(axis=1, keepdims=True)
    return np.concatenate([mean, spread], axis=1)


def zscore(train, test):
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    demand(np.all(std > 0), "feature scale")
    return (train - mean) / std, (test - mean) / std, mean, std


def ridge_fit(x, y, lam=RIDGE):
    xb = np.concatenate([x, np.ones((len(x), 1))], axis=1)
    gram = xb.T @ xb
    gram.flat[:: gram.shape[0] + 1] += lam
    gram[-1, -1] -= lam
    return np.linalg.solve(gram, xb.T @ np.asarray(y, dtype=np.float64))


def ridge_pred(weights, x):
    values = np.asarray(x, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    xb = np.concatenate([values, np.ones((len(values), 1))], axis=1)
    return (xb @ weights >= 0.5).astype(np.int64)


def sit_stand(windows, labels):
    mask = (labels == SIT) | (labels == STAND)
    bits = (labels[mask] == STAND).astype(np.int64)
    return windows[mask], bits


def draw_balanced(feat, bits, rng, n=TICKS):
    half = n // 2
    left = np.flatnonzero(bits == 0)
    right = np.flatnonzero(bits == 1)
    demand(len(left) >= half and len(right) >= half, "class count")
    pick = np.concatenate(
        [rng.choice(left, size=half, replace=False), rng.choice(right, size=half, replace=False)]
    )
    rng.shuffle(pick)
    return feat[pick], bits[pick], pick


def finite_inputs(values):
    arr = np.asarray(values, dtype=np.float64)
    demand(arr.ndim == 2 and arr.shape[1] == 4, "input shape")
    demand(np.all(np.isfinite(arr)) and np.all(np.abs(arr) < 128), "input range")
    return arr


class Knn:
    def __init__(self):
        self.mem = []
        self.pending = None

    def _vote(self, q):
        if not self.mem:
            return 0
        query = np.asarray(q, dtype=np.float64)
        dist = [float(np.sum((query - point) ** 2)) for point, _ in self.mem]
        order = sorted(range(len(self.mem)), key=lambda i: (dist[i], -i))
        pick = order[: min(KNN_K, len(order))]
        votes = [self.mem[i][1] for i in pick]
        ones = sum(votes)
        zeros = len(votes) - ones
        if ones == zeros:
            return int(self.mem[max(pick)][1])
        return int(ones > zeros)

    def act(self, q):
        action = self._vote(q)
        self.pending = (np.asarray(q, dtype=np.float64).copy(), action)
        return action, 0

    def learn(self, feedback):
        point, action = self.pending
        inferred = action if feedback else 1 - action
        self.mem.append((point, inferred))
        self.mem = self.mem[-KNN_MEM:]

    def freeze(self, q):
        return 0

    def recall(self, q, context):
        demand(context == 0, "knn context")
        return self._vote(q)

    def checkpoint(self):
        payload = [(point.tolist(), int(label)) for point, label in self.mem]
        return json.dumps(payload, separators=(",", ":"))

    def contexts(self):
        return 1


def make_hard_learner(kind, model):
    if kind == "knn":
        return Knn()
    if kind == "majority":
        return Majority()
    guarded = kind in ("native_on", "scrambled")
    return Native(model, guarded=guarded)


def ceiling_actions(track, seen, reverse, weights):
    out = []
    for tick, obs in enumerate(seen):
        flip = rule_at(tick, reverse)
        if track in ("margin", "noise"):
            bit = int(np.argmax(obs[:2]))
        else:
            bit = int(ridge_pred(weights, obs)[0])
        out.append(bit ^ flip)
    return out


def ceiling_holdout(track, queries, reverse, weights):
    flip = rule_at(TICKS - 1, reverse)
    if track == "real":
        return np.bitwise_xor(ridge_pred(weights, queries), flip)
    bits = np.argmax(np.asarray(queries)[:, :2], axis=-1)
    return np.bitwise_xor(bits, flip)


def walk_honest(learner, stream, labels, coin=None):
    correct, contexts = [], []
    for tick, q in enumerate(stream):
        action, ctx = learner.act(q)
        right = int(action) == int(labels[tick])
        bit = right if coin is None else bool(coin.integers(2))
        learner.learn(bit)
        correct.append(right)
        contexts.append(ctx)
    final = learner.freeze(stream[0])
    return dict(correct=correct, contexts=contexts, final=int(final))


def query_hits(learner, samples, labels, context):
    before = learner.checkpoint()
    hits = [int(learner.recall(q, context) == int(y)) for q, y in zip(samples, labels, strict=True)]
    demand(learner.checkpoint() == before, "query changed learner")
    return hits


def best_holdout(learner, samples, labels):
    opened = sorted(learner.seen) if learner.seen else [0]
    scores = []
    for ctx in opened:
        hits = query_hits(learner, samples, labels, ctx)
        scores.append(sum(hits) / HOLD)
    return max(scores) if scores else 0.0


def margin_bins(queries, hits):
    gap = np.abs(np.asarray(queries)[:, 0] - np.asarray(queries)[:, 1])
    order = np.argsort(gap, kind="mergesort")
    demand(len(order) % 4 == 0, "bin count")
    size = len(order) // 4
    rows = []
    for b in range(4):
        idx = order[b * size : (b + 1) * size]
        chosen = gap[idx]
        acc = float(np.mean([hits[i] for i in idx])) if len(idx) else 0.0
        rows.append(dict(lo=float(chosen.min()), hi=float(chosen.max()), count=len(idx), accuracy=acc))
    demand(all(row["count"] == size for row in rows), "unequal bins")
    return rows


def usable(ceiling_mean, headroom, learnable, sensitivity):
    half = 0.5 * (sensitivity["ci95"][1] - sensitivity["ci95"][0])
    checks = dict(
        ceiling=bool(ceiling_mean >= 0.80),
        headroom=bool(headroom["ci95"][0] >= 0.05),
        learnable=bool(learnable["ci95"][0] >= 0.10),
        sensitivity=bool(half <= 0.025),
    )
    checks["half_width"] = float(half)
    checks["ceiling_mean"] = float(ceiling_mean)
    checks["pass"] = bool(
        checks["ceiling"] and checks["headroom"] and checks["learnable"] and checks["sensitivity"]
    )
    return checks


def mix_margin(own, rng):
    mixed = np.array(own, dtype=np.float64, copy=True)
    chosen = rng.choice(TICKS, size=TICKS // 2, replace=False)
    mixed[chosen] = interpolate(rng, own, len(chosen))
    return mixed, chosen


def noise_bank(train_w, test_w):
    train = window_noise(train_w)
    test = window_noise(test_w)
    return unit_scale(train, test)


def real_bank(train_w, ytr, test_w, yte):
    tr_feat, te_feat, mean, std = zscore(har_features(train_w), har_features(test_w))
    tr_ss, tr_bits = sit_stand(tr_feat, ytr)
    te_ss, te_bits = sit_stand(te_feat, yte)
    finite_inputs(tr_ss)
    finite_inputs(te_ss)
    weights = ridge_fit(tr_ss, tr_bits)
    return tr_ss, tr_bits, te_ss, te_bits, weights, mean, std


def founder_pack(track, i, x, seed, banks, reverse, sigma):
    hold_i = (i + 10) % 20
    if track == "margin":
        rng = np.random.default_rng([seed, SEEDS["mix"]])
        stream, _ = mix_margin(x[i], rng)
        queries = interpolate(np.random.default_rng([seed, SEEDS["half"]]), x[hold_i], HOLD)
        clean_s, clean_q = stream, queries
    elif track == "noise":
        train_n, test_n, _ = banks["noise"]
        ns, _ = stretch(train_n, np.random.default_rng([seed, SEEDS["noise_tr"]]))
        nq, _ = stretch(test_n, np.random.default_rng([seed, SEEDS["noise_te"]]))
        clean_s, clean_q = x[i], x[hold_i]
        stream, queries = clean_s + sigma * ns, clean_q + sigma * nq
    else:
        tr_ss, tr_bits, te_ss, te_bits, _, _, _ = banks["real"]
        rng_tr = np.random.default_rng([seed, SEEDS["real_tr"]])
        rng_te = np.random.default_rng([seed, SEEDS["real_te"]])
        stream, y_s, _ = draw_balanced(tr_ss, tr_bits, rng_tr)
        queries, y_q, _ = draw_balanced(te_ss, te_bits, rng_te)
        flip_s = np.array([rule_at(t, reverse) for t in range(TICKS)])
        labels = np.bitwise_xor(y_s, flip_s)
        q_labels = np.bitwise_xor(y_q, rule_at(TICKS - 1, reverse))
        return finite_inputs(stream), labels, finite_inputs(queries), q_labels, stream, queries
    labels = labels_from(clean_s, reverse)
    q_labels = np.array(
        [int(np.argmax(q[:2])) ^ rule_at(TICKS - 1, reverse) for q in clean_q], dtype=np.int64
    )
    return finite_inputs(stream), labels, finite_inputs(queries), q_labels, clean_s, clean_q


def score_row(kind, learner, trace, queries, q_labels, track):
    stream_hits = int(sum(trace["correct"][WARM:]))
    hold = query_hits(learner, queries, q_labels, trace["final"])
    row = dict(
        stream=stream_hits / (TICKS - WARM),
        holdout=int(sum(hold)),
        holdout_rate=sum(hold) / HOLD,
        final_context=int(trace["final"]),
        contexts=int(learner.contexts()),
        correct_60=stream_hits,
    )
    if kind in NATIVE:
        row["best_context"] = best_holdout(learner, queries, q_labels)
    if track == "margin":
        row["bins"] = margin_bins(queries, hold)
    return row


def run_ceiling(track, stream, labels, queries, q_labels, reverse, weights):
    actions = ceiling_actions(track, stream, reverse, weights)
    correct = [int(a) == int(y) for a, y in zip(actions, labels, strict=True)]
    pred = ceiling_holdout(track, queries, reverse, weights)
    hold = [int(p) == int(y) for p, y in zip(pred, q_labels, strict=True)]
    stream_hits = int(sum(correct[WARM:]))
    row = dict(
        stream=stream_hits / (TICKS - WARM),
        holdout=int(sum(hold)),
        holdout_rate=sum(hold) / HOLD,
        final_context=0,
        contexts=0,
        correct_60=stream_hits,
    )
    if track == "margin":
        row["bins"] = margin_bins(queries, hold)
    return row


def run_one(kind, model, pack, track, reverse, seed, weights):
    stream, labels, queries, q_labels, _, _ = pack
    if kind == "ceiling":
        return run_ceiling(track, stream, labels, queries, q_labels, reverse, weights)
    learner = make_hard_learner(kind, model)
    coin = np.random.default_rng([seed, SEEDS["scramble"]]) if kind == "scrambled" else None
    trace = walk_honest(learner, stream, labels, coin)
    return score_row(kind, learner, trace, queries, q_labels, track)


def run_block(kind, models, x, n, track, reverse, banks, sigma, weights, draw):
    rows = []
    for i in range(n):
        seed = 200 + i
        pack = founder_pack(track, i, x, seed + draw, banks, reverse, sigma)
        row = run_one(kind, models[i], pack, track, reverse, seed, weights)
        row.update(seed=seed, learner=kind)
        rows.append(row)
    return rows


def contrasts_for(part, world, track, level):
    table, families = {}, {}
    for metric, key in METRICS:
        family = []
        table[metric] = {}
        for name, left, right in PAIRS:
            row = contrast_block(part[left], part[right], key, 0, SEEDS["boot"], True)
            table[metric][name] = row
            family.append(row)
        if metric == "holdout":
            table[metric]["best_context-final"] = contrast_best(part["native_on"])
            family.append(table[metric]["best_context-final"])
        adjusted = holm([row["p"] for row in family])
        for row, value in zip(family, adjusted, strict=True):
            row["p_holm"] = value
        families[metric] = dict(world=world, track=track, level=level, metric=metric, n=len(family))
    return table, families


def contrast_best(rows):
    left = [dict(v=r["best_context"]) for r in rows]
    right = [dict(v=r["holdout_rate"]) for r in rows]
    return contrast_block(left, right, "v", 0, SEEDS["boot"], True)


def usable_for(part, table, metric):
    key = "stream" if metric == "stream" else "holdout_rate"
    ceiling_mean = float(np.mean([r[key] for r in part["ceiling"]]))
    return usable(
        ceiling_mean,
        table[metric]["ceiling-native_on"],
        table[metric]["native_on-scrambled"],
        table[metric]["native_on-native_off"],
    )


def evaluate_cell(models, x, n, track, reverse, banks, sigma, weights, draw):
    part = {
        kind: run_block(kind, models, x, n, track, reverse, banks, sigma, weights, draw)
        for kind in LEARNERS
    }
    world = "reversing" if reverse else "fixed"
    table, families = contrasts_for(part, world, track, sigma)
    verdict = {metric: usable_for(part, table, metric) for metric, _ in METRICS}
    return dict(rows=part, contrasts=table, usable=verdict, holm=families)


def evaluate(har, n, pilot):
    demand(1 <= n <= 20, "founders")
    models, raw, _ = fixture()
    x = founder_inputs(raw, pilot)
    train_w, ytr, train_p, test_w, yte, test_p = load_har(har)
    demand(not train_p & test_p, "volunteer overlap")
    noise = noise_bank(train_w, test_w)
    real = real_bank(train_w, ytr, test_w, yte)
    banks = dict(noise=noise, real=real)
    weights = real[4]
    draw = PILOT_SEED if pilot else FORMAL_SEED  # Development and formal runs never share a draw.
    tracks = {}
    holm_note = "one Holm family per world x track x level x metric"
    for world, reverse in WORLDS:
        tracks.setdefault("margin", {})[world] = evaluate_cell(
            models, x, n, "margin", reverse, banks, None, weights, draw
        )
        tracks.setdefault("real", {})[world] = evaluate_cell(
            models, x, n, "real", reverse, banks, None, weights, draw
        )
        noise_out = {}
        for sigma in LEVELS:
            noise_out[str(sigma)] = evaluate_cell(
                models, x, n, "noise", reverse, banks, sigma, weights, draw
            )
        tracks.setdefault("noise", {})[world] = noise_out
    out = dict(
        pilot=bool(pilot),
        founders=n,
        seeds=list(range(200, 200 + n)),
        har_sha256=har_eval.SHA,
        noise_std=noise[2].tolist(),
        train_subjects=sorted(train_p),
        test_subjects=sorted(test_p),
        holm_family=holm_note,
        tracks=tracks,
    )
    if not pilot:
        out["protocol"] = digest(PROTOCOL)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--founders", type=int, default=20)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    save(args.output, evaluate(args.har, args.founders, args.pilot))


if __name__ == "__main__":
    main()
