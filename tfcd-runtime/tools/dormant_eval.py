"""Train with disjoint people. Freeze both selectors before evaluating either on the test subjects."""

import argparse
import base64
import hashlib
import json
import time
from pathlib import Path

import har_eval
import numpy as np
import pocket_eval
import regions_eval
import wrist_data

from tfcd.artifacts import digest
from tfcd.dormant import GRID, Circuit, allocate, groups, permitted
from tfcd.journal import initialize, journal
from tfcd.trace import ensure

PROTOCOL = Path(__file__).resolve().parents[1] / "research/DORMANT_PROTOCOL.md"
METHODS = ("residual", "random")
PROFILES = ("waist", "pocket", "watch")


def dense(model, data):
    """Independent simultaneous iteration, without the Schur reduction or the Rust activations."""
    z = model.normalize(data[:128])

    def fire(x):
        return np.tanh(0.5 * x) * np.where(x < 0.0, 0.1, 1.0)

    sources = np.column_stack((z, -z))
    ref = []
    native = []
    worst = 0.0
    steps = 0
    for s in model.solvers:
        g = s.graph
        recurrent = np.zeros((66, 66))
        recurrent[:64, 64:] = g.r
        recurrent[64:, :64] = g.w
        constant = np.column_stack(
            (fire(sources) @ g.source.T + g.association_bias, np.tile(g.motor_bias, (len(z), 1)))
        )
        values = np.zeros_like(constant)
        for _j in range(256):
            after = fire(values) @ recurrent.T + constant
            change = np.max(np.abs(after - values))
            values = after
            if change < 1e-13:
                break
        ensure(change < 1e-13, "reference solver did not converge")
        actual = s.solve(sources).voltage
        worst = max(worst, float(np.abs(actual - values).max()))
        steps = max(steps, _j + 1)
        ref.append(values[:, -2:])
        native.append(actual[:, -2:])
    a = z @ model.linear + np.column_stack(ref)
    b = z @ model.linear + np.column_stack(native)
    ensure(np.array_equal(a.argmax(1), b.argmax(1)) and worst < 1e-7, "different reaction")
    return dict(rows=len(z), steps=steps, max_difference=worst, mismatches=0)


def evidence(model):
    return dict(
        active=model.slots,
        sha256=hashlib.sha256(model.pack()).hexdigest(),
        program=base64.b64encode(model.pack()).decode("ascii"),
        bytes=len(model.pack()),
        q=str(max(s.weighted.q_upper for s in model.solvers)),
        c=str(max(s.motor.c_upper for s in model.solvers)),
    )


def codes(v):
    return base64.b64encode(v.astype("u1").tobytes()).decode("ascii")


def read_codes(v, n, k):
    a = np.frombuffer(base64.b64decode(v, validate=True), dtype="u1")
    ensure(len(a) == n and a.max() < k, "bad prediction")
    return a.astype(np.int64)


def matrix(labels, guesses, k):
    return np.bincount(k * labels + guesses, minlength=k * k).reshape(k, k)


def assess(model, x, y, feedback=True):
    guesses = model.scores(x, feedback=feedback).argmax(axis=1)
    table = matrix(y, guesses, groups(model.profile))
    return dict(predictions=codes(guesses), confusion=table.tolist(), hits=int(table.trace()))


def save(directory, model, name):
    payload = model.pack()
    with (directory / f"{name}.net").open("xb") as f:
        f.write(payload)
    return Circuit.restore(payload, model.profile)


def survey(which, split, root):
    directory = root / which
    directory.mkdir(mode=0o700)
    (x, y, train), (v, a, val), (t, b, test) = split
    ensure(len(set(train + val + test)) == len(train + val + test), "subject leakage")
    models = {m: allocate(which, x, y, v, a, shuffled=(m == "random")) for m in METHODS}
    baseline = models["residual"].base
    ensure(baseline.model.pack() == models["random"].base.model.pack(), "different starting point")
    base = save(directory, baseline.model, "base")
    selected = {k: allocation.selected.model for k, allocation in models.items()}
    snapshots = directory / "journal"
    initialize(snapshots)
    with journal(snapshots) as owner:
        record = owner.publish(1, base.pack())
        check = owner.publish(2, selected["residual"].pack())
    with journal(snapshots, min_generation=2) as owner:
        ensure(owner.current == check, "published different circuit")
        loaded = Circuit.restore(owner.current.data, which)
        revised = owner.publish(3, record.data)
    with journal(snapshots, min_generation=3) as owner:
        ensure(owner.current == revised, "rollback discrepancy")
        restored = Circuit.restore(owner.current.data, which)
    ensure(
        restored.pack() == base.pack() and loaded.pack() == selected["residual"].pack(),
        "saved circuit mismatch",
    )
    # Test labels are first scored after both model choices and the journal round trip.
    result = assess(base, t, b)
    ensure(result == assess(restored, t, b), "rollback changed behavior")
    base_result = dict(**evidence(base), validation=list(baseline.hits), **result)
    arms = {}
    for name, tree in models.items():
        trials = []
        for node in tree.entries:
            model = save(directory, node.model, f"{name}-{node.model.slots}")
            trials.append(
                dict(
                    **evidence(model),
                    validation=list(node.hits),
                    permitted=node.eligible,
                    **assess(model, t, b),
                )
            )
        chosen = selected[name]
        arms[name] = dict(
            slots=chosen.slots,
            trials=trials,
            dense=dense(chosen, t),
            no_feedback=assess(chosen, t, b, False),
            loaded=assess(loaded if name == "residual" else chosen, t, b),
        )
    return dict(
        subjects=[train, val, test],
        size=[len(y), len(a), len(b)],
        population=list(models["residual"].support),
        labels=codes(b),
        base=base_result,
        arms=arms,
        checkpoints=[record.digest, check.digest, revised.digest],
        prepared_per_step=min(128, len(v)),
    )


def check_score(row, y, k):
    pred = read_codes(row["predictions"], len(y), k)
    expected = matrix(y, pred, k)
    ensure(
        row["confusion"] == expected.tolist() and row["hits"] == int(expected.trace()),
        "incorrect confusion matrix",
    )


def check_candidate(entry, profile, slots, root, name):
    from fractions import Fraction

    restored = Circuit.restore(base64.b64decode(entry["program"], validate=True), profile)
    ensure(all(entry[a] == v for a, v in evidence(restored).items()), "invalid model or certificate")
    ensure(
        entry["active"] == slots
        and len(bytes.fromhex(entry["sha256"])) == 32
        and 0 < entry["bytes"] <= 65536
        and 0 <= Fraction(entry["q"]) < 1
        and 0 <= Fraction(entry["c"]) <= Fraction(66, 100),
        "bad model or certificate",
    )
    if root is not None:
        model = Circuit.restore((root / profile / f"{name}.net").read_bytes(), profile)
        ensure(all(entry[a] == v for a, v in evidence(model).items()), "altered solver")


def audit_profile(profile, row, root=None):
    k = groups(profile)
    a, b, c = row["subjects"]
    ensure(all((a, b, c)) and len(set(a + b + c)) == len(a + b + c), "overlapping people")
    n, v, t = row["size"]
    ensure(
        n >= k
        and v >= k
        and t >= k
        and row["prepared_per_step"] == min(128, v)
        and len(row["checkpoints"]) == 3,
        "bad counts",
    )
    if profile == "watch":
        ensure(
            (a, b, c) == (list(range(1600, 1630)), list(range(1630, 1640)), list(range(1640, 1651))),
            "changed watch splits",
        )
    y = read_codes(row["labels"], t, k)
    base = row["base"]
    totals = tuple(row["population"])
    ensure(len(totals) == k and sum(totals) == v and len(base["validation"]) == k, "bad validation")
    check_score(base, y, k)
    check_candidate(base, profile, 0, root, "base")
    ensure(set(row["arms"]) == set(METHODS), "missing ablation")
    for name, arm in row["arms"].items():
        best = base
        for slots, trial in zip(GRID, arm["trials"], strict=True):
            check_candidate(trial, profile, slots, root, f"{name}-{slots}")
            check_score(trial, y, k)
            ok = permitted(tuple(trial["validation"]), tuple(base["validation"]), totals)
            ensure(ok is trial["permitted"], "gate changed")
            if ok and sum(best["validation"]) < sum(trial["validation"]):
                best = trial
        ensure(
            best["active"] == arm["slots"] and arm["loaded"]["predictions"] == best["predictions"],
            "changed winner",
        )
        check_score(arm["loaded"], y, k)
        check_score(arm["no_feedback"], y, k)
        dense_check = arm["dense"]
        ensure(
            dense_check["rows"] == min(128, t)
            and dense_check["mismatches"] == 0
            and 0 <= dense_check["max_difference"] < 1e-7
            and 0 < dense_check["steps"] <= 256,
            "dense check",
        )
        if arm["slots"] == 0:
            ensure(arm["no_feedback"] == arm["loaded"], "feedback in dormant model")
    if root is not None:
        past = (root / profile / "base.net").read_bytes()
        slots = row["arms"]["residual"]["slots"]
        new = (root / profile / f"residual-{slots}.net").read_bytes() if slots else past
        from tfcd.journal import Record

        parent = Record(0, 0, 0, bytes(32), b"")
        for i, (raw, expected) in enumerate(
            zip([past, new, past], row["checkpoints"], strict=True), start=1
        ):
            parent = Record(i, 0, i, bytes.fromhex(parent.digest), raw)
            ensure(parent.digest == expected, "journal digest")
        ensure(
            (root / profile / "journal/state").read_bytes() == parent.encode(), "different final state"
        )


def all_networks(doc, timed=None):
    rows = [(key, doc["profiles"][key]) for key in PROFILES]
    if timed is not None:
        rows.append(("watch-time", timed["trained"]))
    for key, row in rows:
        for candidate in [
            row["base"],
            *(entry for name in METHODS for entry in row["arms"][name]["trials"]),
        ]:
            yield key, Circuit.restore(base64.b64decode(candidate["program"], validate=True), key)


def audit(doc, root=None):
    ensure(
        doc["schema"] == "tfcd.dormant.v1"
        and doc["protocol"] == digest(PROTOCOL)
        and set(doc["profiles"]) == set(PROFILES)
        and doc["sources"] == [har_eval.SHA, pocket_eval.SHA, wrist_data.SHA],
        "wrong experiment",
    )
    for key in PROFILES:
        audit_profile(key, doc["profiles"][key], root)
    wrist_data.audit(doc["watch_sources"], doc["profiles"]["watch"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path, help="folder with har.zip, motion.zip and wisdm-uci.zip")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root = args.output
    root.mkdir(mode=0o700)
    doc = dict(
        schema="tfcd.dormant.v1",
        protocol=digest(PROTOCOL),
        profiles={},
        sources=[har_eval.SHA, pocket_eval.SHA, wrist_data.SHA],
    )
    previous = {}
    for unit in PROFILES:
        start = time.monotonic()
        if unit == "waist":
            split = regions_eval.waist(args.data / "har.zip")
        elif unit == "pocket":
            split = regions_eval.pocket(args.data / "motion.zip")
        else:
            split, doc["watch_sources"] = wrist_data.watch(args.data / "wisdm-uci.zip")
        print(unit, "loaded", [len(g[0]) for g in split], flush=True)
        row = survey(unit, split, root)
        audit_profile(unit, row, root)
        doc["profiles"][unit] = row
        best = row["arms"]["residual"]["slots"]
        chosen = root / unit / (f"residual-{best}.net" if best else "base.net")
        previous[unit] = (chosen, split[-1][0])
        for profile, (saved, t) in previous.items():
            old = Circuit.restore(saved.read_bytes(), profile)
            ensure(
                codes(old.scores(t).argmax(1))
                == doc["profiles"][profile]["arms"]["residual"]["loaded"]["predictions"],
                "earlier device changed",
            )
        print(
            unit,
            "slots",
            best,
            "base",
            row["base"]["hits"],
            "selected",
            row["arms"]["residual"]["loaded"]["hits"],
            "seconds",
            round(time.monotonic() - start, 2),
            flush=True,
        )
    audit(doc, root)
    with (root / "dormant.json").open("x", encoding="ascii") as f:
        print(json.dumps(doc, separators=(",", ":"), sort_keys=True, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
