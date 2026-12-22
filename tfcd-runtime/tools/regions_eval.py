"""Predeclared subject splits, exact network checks, independent simultaneous solve."""

import argparse
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import har_eval
import numpy as np
import pocket_eval

from tfcd.activity import PROFILES, features, read_weights
from tfcd.artifacts import digest
from tfcd.regions import Encoder, Readout, fit, grow
from tfcd.trace import ensure


def waist(path):
    ensure(digest(path) == har_eval.SHA, "wrong UCI archive")
    out = []
    with ZipFile(path) as outer, ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
        for part in ("train", "test"):
            x, y, people = har_eval.load(z, part)
            with z.open(f"UCI HAR Dataset/{part}/subject_{part}.txt") as f:
                who = np.loadtxt(f, dtype=int)
            design = np.stack([features(window) for window in x])
            groups = [sorted(people)[:16], sorted(people)[16:]] if part == "train" else [sorted(people)]
            for g in groups:
                selected = np.isin(who, g)
                out.append((design[selected], y[selected], g))
    return out


def pocket(path):
    ensure(digest(path) == pocket_eval.SHA, "wrong MotionSense archive")
    groups = [(1, 12), (13, 16), (17, 24)]
    out = []
    with ZipFile(path) as z:
        files = pocket_eval.files(z)
        for a, b in groups:
            design = []
            labels = []
            for (i, k, _), name in files.items():
                if a <= i <= b:
                    for window in pocket_eval.windows(pocket_eval.accel(z, name)):
                        design.append(features(window))
                        labels.append(k)
            out.append((np.stack(design), np.array(labels), list(range(a, b + 1))))
    return out


def dense(model, x):
    """Independent non-Schur Jacobi update of one assembled 66n x 66n voltage map."""
    e = model.encoder
    if not e.links:
        return None
    n = len(e.links)
    z = e.normalize(x)
    w = np.zeros((66 * n, 66 * n))
    base = np.zeros((len(x), 66 * n))

    def phi(a):
        return np.tanh(a * 0.5) * np.where(a < 0, 0.1, 1.0)

    for i, (s, p, linked) in enumerate(zip(e.solvers, e.projection, e.links, strict=True)):
        g = s.graph
        j = 66 * i
        h = slice(j, j + 64)
        m = slice(j + 64, j + 66)
        w[h, m] = g.r
        w[m, h] = g.w
        if linked:
            w[h, j - 2 : j] = g.source[:, 4:]
        base[:, h] = phi(z @ p) @ g.source[:, :4].T + g.association_bias
        base[:, m] = g.motor_bias
    a = np.zeros_like(base)
    t = time.perf_counter_ns()
    iterations = 0
    while iterations < 256:
        iterations += 1
        b = phi(a) @ w.T + base
        change = float(np.max(abs(b - a)))
        a = b
        if change < 1e-13:
            break
    elapsed = time.perf_counter_ns() - t
    ensure(change < 1e-13, "reference did not settle")
    t = time.perf_counter_ns()
    codes, volts, steps = e.solve(x)
    sparse = time.perf_counter_ns() - t
    diff = float(np.max(abs(volts - a)))
    discrepancy = int(
        np.sum(
            (codes @ model.weights).argmax(1) != (np.column_stack((z, phi(a))) @ model.weights).argmax(1)
        )
    )
    ensure(diff < 1e-7 and not discrepancy, "disagreeing voltage or class")
    return dict(
        checked=len(x),
        global_jacobi_iterations=iterations,
        local_block_steps=steps,
        dense_ns=elapsed,
        native_pass_ns=sparse,
        dense_matrix_bytes=w.nbytes,
        max_abs_voltage_difference=diff,
        decision_mismatch=discrepancy,
    )


def evaluate(model, x, y):
    raw = model.pack()
    decoded = Readout.restore(raw, model.profile)
    t = time.perf_counter_ns()
    z, _, steps = decoded.encoder.solve(x)
    logits = z @ decoded.weights
    dt = time.perf_counter_ns() - t
    pred = logits.argmax(1)
    conf = np.zeros((6, 6), int)
    np.add.at(conf, (y, pred), 1)
    b = decoded.encoder.bounds
    return dict(
        correct=int((pred == y).sum()),
        queries=len(y),
        classes=conf.tolist(),
        batch_ns=dt,
        solves=len(x) * len(model.encoder.links),
        steps=steps,
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        founders=[200 + i for i in decoded.encoder.founders],
        links=list(decoded.encoder.links),
        q_upper=str(b.q),
        c_upper=str(b.c),
        c=float(b.c),
        contacts=b.contacts,
        weights=b.weights,
        simultaneous=dense(decoded, x[np.linspace(0, len(x) - 1, 128, dtype=int)]),
    )


def train(domain, data, output):
    (x, y, who), (v, b, val), (t, u, test) = data
    ensure(len(set(who + val + test)) == len(who + val + test), "leakage")
    tree = grow(domain, x, y, v, b)
    # Freeze the selected model *before* inspecting any final evaluation scores.
    chosen = tree.model.pack()
    with (output / f"{domain}.reg").open("xb") as f:
        f.write(chosen)
    rows = []
    for item in tree.history:
        rec = evaluate(item.model, t, u)
        rec.update(
            validation=list(item.hits),
            round=item.round,
            eligible=item.eligible,
            adopted=item.model.pack() in tree.revisions,
        )
        rows.append(rec)
    selected = evaluate(Readout.restore(chosen, domain), t, u)
    # Capacity control. Use the same first training projection, same four founders,
    # no additional label information, changing only whether neighboring regions interact.
    first = tree.history[1].model.encoder
    probes = []
    for linked in (False, True):
        compare = Encoder(first.mean, first.scale, first.projection * 4, (False, linked, linked, linked))
        probes.append(evaluate(fit(domain, compare, x, np.eye(6)[y]), t, u))
    report = dict(
        profile=domain,
        labels=PROFILES[domain],
        subjects=[who, val, test],
        counts=[len(y), len(b), len(u)],
        old_linear_correct=int(((t @ read_weights(domain)).argmax(1) == u).sum()),
        validation_counts=np.bincount(b).tolist(),
        selected=selected,
        candidates=rows,
        capacity_control=probes,
        rollback_checks=4,
        revisions=len(tree.revisions),
    )
    return report, chosen, tree.model.scores(t)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("uci", type=Path)
    p.add_argument("motion", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    data = waist(a.uci)
    report, old, scores = train("waist", data, a.output)
    out = {"waist": report}
    out["pocket"] = train("pocket", pocket(a.motion), a.output)[0]
    confirm = Readout.restore((a.output / "waist.reg").read_bytes(), "waist")
    ensure(
        old == confirm.pack() and np.array_equal(scores, confirm.scores(data[-1][0])),
        "previous task changed",
    )
    result = dict(
        schema="tfcd.regions.v1",
        protocol="research/REGIONS_PROTOCOL.md",
        previous_scores_unchanged=True,
        uci=har_eval.SHA,
        motion=pocket_eval.SHA,
        profiles=out,
    )
    with (a.output / "regions.json").open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2)
        f.write("\n")
    for k, d in out.items():
        print(k, d["counts"], d["selected"]["correct"], d["selected"]["founders"], d["selected"]["links"])
        print([(sum(e["validation"]), e["correct"], e["adopted"]) for e in d["candidates"]])


if __name__ == "__main__":
    main()
