"""Independent schedule, expiry and vector audit. Replay every unmodified 128-byte decision."""

import argparse
import json
import math
from pathlib import Path

import age_trials as a
import numpy as np

from tfcd.artifacts import HOME, SOURCES, digest, fixture, write
from tfcd.session import native
from tfcd.trace import ensure

PERIOD = a.LEASE
OPTS = ("original", "zero", "fixed", "corrected", "local")


def quantiles(x):
    m = np.sort(x)
    if not len(m):
        return dict(n=0, p50=None, p999=None, peak=None, tail_count=0, tail_sum=0)
    n = len(m)
    size = (n + 99) // 100
    return dict(
        n=n,
        p50=int(m[(n - 1) // 2]),
        p999=int(m[n - 1 - n // 1000]),
        peak=int(m[-1]),
        tail_count=size,
        tail_sum=sum(map(int, m[-size:])),
    )


def sign(errors, base):
    win = sum(i < j for i, j in zip(errors, base, strict=True))
    loss = sum(i > j for i, j in zip(errors, base, strict=True))
    n = win + loss
    den = 2**n
    num = 2 * sum(math.comb(n, k) for k in range(min(win, loss) + 1))
    return dict(better=win, worse=loss, tied=len(base) - n, p=min(1.0, num / den))


def classification(y, z, zero):
    truth = y.reshape(-1, a.EACH)
    picks = z.reshape(truth.shape)
    wrong = (picks != truth).sum(1).tolist()
    flips = picks[:, :-1] != picks[:, 1:]
    returns = flips[:, :-1] & flips[:, 1:]
    stable = (truth[:, 2:] == truth[:, :-2]) & (truth[:, 1:-1] == truth[:, :-2])
    needless = returns & stable & (picks[:, :-2] == truth[:, :-2])
    return dict(
        by_model=wrong,
        errors=sum(wrong),
        switch=int(flips.sum()),
        returns=int(returns.sum()),
        needless=int(needless.sum()),
        rescued=int(((z == y) & (zero != y)).sum()),
        cost=int(((z != y) & (zero == y)).sum()),
    )


def times(r, key, paced, launch, end):
    period = a.ALL[key][0]
    first = int(r["due"][0])
    due = first + np.arange(len(r), dtype="u8") * period
    ensure(np.array_equal(due, r["due"]), "release calendar")
    for earlier, later in (
        ("due", "entered"),
        ("entered", "stamp"),
        ("stamp", "checked"),
        ("checked", "returned"),
    ):
        ensure(np.all(r[earlier] <= r[later]), "clocks reversed")
    ensure(np.all(r["returned"][:-1] <= r["entered"][1:]), "overlap")
    ensure(
        np.all(r["core_ns"] >= r["begin_ns"] + r["observer_ns"])
        and int(r["core_ns"].max()) <= end - launch
        and int(r["teacher_ns"].max()) <= end - launch,
        "timers",
    )
    if paced:
        ensure(
            launch + 100_000_000 <= first
            and int(r["returned"][-1]) <= end
            and np.array_equal(r["returned"] - r["entered"], r["core_ns"])
            and np.array_equal(r["stamp"] - r["entered"], r["begin_ns"] + r["observer_ns"])
            and np.all(r["entered"][1:] - r["returned"][:-1] >= r["teacher_ns"][:-1]),
            "elapsed time",
        )
    else:
        j = np.arange(len(r), dtype="u8") % a.EACH
        seal = due + (99 + j % 3 if key == "edge" else 5000)
        check = seal + (j // 3 % 3 if key == "edge" else 500)
        ensure(
            first == 100_000_000
            and np.array_equal(r["entered"], due)
            and np.array_equal(r["stamp"], seal)
            and np.array_equal(r["returned"], check)
            and np.array_equal(r["checked"], check),
            "virtual trace",
        )


def schedule(r, key):
    period, cap, early = a.ALL[key]
    pub, source, pending = 0, None, 0
    for i, vals in enumerate(
        zip(
            *(
                r[k].tolist()
                for k in (
                    "reward",
                    "depth",
                    "drained",
                    "reason",
                    "stamp",
                    "serial",
                    "observed",
                    "observed_ns",
                    "changed",
                )
            ),
            strict=True,
        )
    ):
        reward, depth, drained, reason, seal, serial, t, snap, changed = vals
        j = i % a.EACH
        if not j:
            ensure(not pending, "straddling S2")
            source = None
        if source is None:
            ensure((serial, t, snap) == (0, 0, 0), "invented observation")
        else:
            ensure(
                (serial, t, snap) == (pub, source, int(r["due"][source])) and source <= i - 2,
                "older provenance",
            )
        ensure(changed == int(j > 0 and r["reason"][i - 1] != 0), "snapshot swap")
        pending += int(j > 0)
        bits = 0
        if pending:
            bits = int(pending == cap) + 2 * int(j + 1 == a.EACH)
            if early:
                if source is None:
                    bits += 4
                elif snap + a.LEASE <= seal + period:
                    bits += 8
                if not reward:
                    bits += 16
        ensure((pending, bits, pending if bits else 0) == (depth, reason, drained), "teacher cadence")
        if bits:
            source = i - 1
            pub += 1
            pending = 0
    ensure(not pending and int(r["drained"].sum()) == len(r) - len(r) // a.EACH, "undrained")


def replay(r, arrays):
    models, x, y = (np.ascontiguousarray(v) for v in arrays)
    lib = native(HOME / "libtfcd_s1.so")
    arenas = a.storage(lib)
    lane, actor, teacher = (v.ctypes.data for v in arenas)
    ensure(lib.tfcd_initialize(lane, actor, teacher) == 0, "initialization")
    d = np.zeros(16, "<u8")
    u = np.zeros(8, "<u8")
    truth = y.ravel().tolist()
    last = None
    for i, (due, entered, seal, count) in enumerate(
        zip(*(r[k].tolist() for k in ("due", "entered", "stamp", "drained")), strict=True)
    ):
        group, part = divmod(i, a.EACH)
        reward = 2 if not part else int(last == truth[i - 1])
        rc = lib.tfcd_begin(
            lane,
            actor,
            models.ctypes.data + group * models.strides[0],
            x.ctypes.data + i * 32,
            i,
            a.EACH,
            due,
            entered,
            reward,
            a.LEASE,
            1,
            d.ctypes.data,
        )
        ensure(rc == 0 and lib.tfcd_seal(actor, seal, a.LEASE, 1, d.ctypes.data) == 0, "native failure")
        ensure(d.tobytes() == r[i].tobytes()[:128], f"decision divergence {i}")
        last = int(d[11])
        for j in range(count):
            ensure(
                lib.tfcd_microstep(
                    lane, teacher, models.ctypes.data, len(models), a.EACH, 0, u.ctypes.data
                )
                == 1
                and int(u[0]) == i - count + j
                and lib.tfcd_submit(lane, teacher, int(j + 1 == count)) == 0,
                "update",
            )
    ensure(lib.tfcd_queue_depth(lane) == 0, "open queue")


def inspect(r, arrays, kind, pace, start, end, *, rebuild=True):
    y = arrays[2].ravel()
    period, _, _ = a.ALL[kind]
    n = len(r)
    ensure(n == len(y) and n % a.EACH == 0 and r.dtype == a.DTYPE, "trace length")
    binary = ("proposed", "local", "issued", "changed", "safe", "live", "fixed", "corrected")
    ensure(all(np.all(r[k] <= 1) for k in binary), "non-binary")
    times(r, kind, pace, start, end)
    rewards = np.empty_like(y)
    rewards[1:] = y[:-1] == r["issued"][:-1]
    rewards[:: a.EACH] = 2
    ensure(np.array_equal(rewards, r["reward"]), "feedback alignment")
    schedule(r, kind)
    if rebuild:
        replay(r, arrays)
    available = r["serial"] > 0
    seal_age = r["stamp"] - r["observed_ns"]
    fresh = available & (seal_age <= a.LEASE)
    live = fresh & (r["checked"] <= r["observed_ns"] + a.LEASE)
    at_entry = available & (r["entered"] <= r["observed_ns"] + a.LEASE)
    ensure(np.array_equal(r["safe"], ~fresh) and np.array_equal(r["live"], live), "expiry")
    ensure(np.array_equal(r["issued"], np.where(fresh, r["proposed"], r["local"])), "base fallback")
    ensure(np.all(np.isfinite(r["margin"])) and np.all((r["margin"] > 0) == r["issued"]), "margin")
    z = np.where(live, r["issued"], r["local"])
    # Independent vectorization. The outcome of i is only used at strictly positive
    # lags, with empty padding at cold starts. No ring state is copied from C.
    x = arrays[1]
    q = x / np.maximum(1.0, np.linalg.norm(x, axis=2, keepdims=True))
    diff = 2.0 * y - 1.0 - np.clip(r["margin"], -1.0, 1.0)
    innovations = diff.reshape(-1, a.EACH, 1) * q
    history = np.zeros_like(q)
    for lag in range(1, 5):
        history[:, lag:] += innovations[:, :-lag]
    signal = np.sum(q * history, axis=2) / np.clip(np.arange(a.EACH), 1, 4)
    signal = signal.ravel() * live
    w = np.where(live, r["entered"] - r["observed_ns"], 0) / a.LEASE
    for field, coefficient, out in (("blind", 0.5, "fixed"), ("residual", w, "corrected")):
        ref = np.clip(coefficient * signal, -1.0, 1.0)
        ensure(
            np.all(np.abs(r[field]) <= 1.0)
            and np.all(r[field][~live] == 0.0)
            and np.allclose(ref, r[field], atol=2e-15, rtol=0.0),
            "incorrect residual",
        )
        ensure(
            np.array_equal(r[out], np.where(live, r["margin"] + ref > 0.0, r["local"])), "shadow output"
        )
    scores = {
        label: classification(y, k, z)
        for label, k in zip(OPTS, (r["issued"], z, r["fixed"], r["corrected"], r["local"]), strict=True)
    }
    flips = int((r["fixed"] != r["corrected"]).sum())
    used = seal_age[fresh]
    no_source = int((~available).sum())
    forced = ~live
    post = live & (r["returned"] > r["observed_ns"] + a.LEASE)
    released = r["drained"] > 0
    return dict(
        n=n,
        period=period,
        missing=no_source,
        accepted=len(used),
        expired=int((available & ~fresh).sum()),
        lost_at_seal=int((at_entry & ~fresh).sum()),
        lost_at_check=int((fresh & ~live).sum()),
        lost_after_check=int(post.sum()),
        live=int(live.sum()),
        changed_by_gain=flips,
        raw_ns=quantiles(seal_age[available]),
        used_ns=quantiles(used),
        lag=quantiles((np.arange(n, dtype="u8") - r["observed"])[available]),
        checked_ns=quantiles((r["checked"] - r["observed_ns"])[live]),
        scores=scores,
        base_fallback=int((~fresh).sum()),
        base_verified=int(((r["issued"] == r["local"]) & ~fresh).sum()),
        shadow_fallback=int(forced.sum()),
        shadow_verified=int(((r["corrected"] == r["local"]) & forced).sum()),
        compare={
            name: sign(scores["corrected"]["by_model"], scores[name]["by_model"])
            for name in ("zero", "fixed")
        },
        teacher=dict(
            commits=int(released.sum()),
            lessons=int(r["drained"].sum()),
            peak=int(r["depth"].max()),
            reasons=np.bincount(r["reason"].astype(int), minlength=32).tolist(),
            draining_ns=quantiles(r["teacher_ns"][released]),
        ),
        time=dict(
            core_ns=quantiles(r["core_ns"]),
            observer_ns=quantiles(r["observer_ns"]),
            late=int((r["returned"] - r["due"] > period).sum()) if pace else None,
            already_late=int((r["entered"] - r["due"] > period).sum()) if pace else None,
            complete_ns=quantiles(r["returned"] - r["due"]) if pace else None,
        ),
    )


def validate(report, pace):
    raw = report["trace"]
    ensure(
        report["schema"] == "tfcd.age.audit.v1"
        and raw["schema"] == "tfcd.age.raw.v1"
        and raw["paced"] is pace
        and raw["source"] == a.sources()
        and raw["inputs"] == SOURCES
        and raw["columns"] == a.COLUMNS
        and raw["flags"] == a.FLAGS
        and raw["samples"] == a.N,
        "age contract",
    )
    ensure(
        [(v["key"], v["kind"]) for v in raw["runs"]] == a.layout(pace)
        and set(report["rows"]) == {k for k, _ in a.layout(pace)},
        "age runs",
    )
    last = 0
    for task in raw["runs"]:
        row = report["rows"][task["key"]]
        n = a.N
        ensure(last < task["start"] < task["end"] and task["cpu"] > 0, "job clocks")
        last = task["end"]
        ensure(
            row["n"] == n
            and row["period"] == a.ALL[task["kind"]][0]
            and row["accepted"] + row["expired"] + row["missing"] == n
            and row["base_fallback"] == row["base_verified"] == n - row["accepted"]
            and row["shadow_fallback"] == row["shadow_verified"] == n - row["live"]
            and row["live"] + row["lost_at_check"] == row["accepted"]
            and row["teacher"]["lessons"] == n - a.GROUPS
            and row["teacher"]["commits"] == n - row["teacher"]["reasons"][0],
            "coverage",
        )
        for value, size in [
            (row["raw_ns"], n - row["missing"]),
            (row["used_ns"], row["accepted"]),
            (row["checked_ns"], row["live"]),
            (row["time"]["core_ns"], n),
        ]:
            ensure(value["n"] == size, "quantile size")
            if size:
                ensure(
                    0 <= value["p50"] <= value["p999"] <= value["peak"]
                    and value["tail_count"] == (size + 99) // 100
                    and value["peak"] <= value["tail_sum"],
                    "tail order",
                )
            else:
                ensure(value == quantiles([]), "unknown quantile")
        for key in ("used_ns", "checked_ns"):
            ensure((row[key]["peak"] or 0) <= a.LEASE, "lease")
        ensure((row["time"]["late"] is not None) == pace, "late flag")
        scores = row["scores"]
        for name in OPTS:
            v = scores[name]
            ensure(
                len(v["by_model"]) == a.GROUPS
                and all(0 <= k <= a.EACH for k in v["by_model"])
                and sum(v["by_model"])
                == v["errors"]
                == scores["zero"]["errors"] + v["cost"] - v["rescued"],
                "scoring",
            )
        for name in ("zero", "fixed"):
            ensure(
                sign(scores["corrected"]["by_model"], scores[name]["by_model"]) == row["compare"][name],
                "paired test",
            )
        if row["period"] * 2 > a.LEASE:
            ensure(
                row["accepted"] == 0 and scores["zero"] == scores["corrected"] == scores["local"],
                "slow source",
            )
        if task["kind"] == "edge":
            ensure(
                row["lost_at_seal"] and row["lost_at_check"] and row["used_ns"]["peak"] == a.LEASE,
                "expiry coverage",
            )


def evaluate(folder):
    raw = json.loads((folder / "trace.json").read_bytes())
    expected = {**raw, "runs": []}
    ensure(json.loads((folder / "setup.json").read_bytes()) == expected, "settings changed")
    pace = raw["paced"]
    ensure(
        type(pace) is bool and [(v["key"], v["kind"]) for v in raw["runs"]] == a.layout(pace), "run order"
    )
    arrays = fixture()
    result = {}
    for task in raw["runs"]:
        key = task["key"]
        trace = folder / (key + ".bin")
        ensure(
            trace.stat().st_size == a.N * a.DTYPE.itemsize and digest(trace) == task["sha256"],
            "trace digest",
        )
        result[key] = inspect(
            np.fromfile(trace, dtype=a.DTYPE), arrays, task["kind"], pace, task["start"], task["end"]
        )
    report = dict(schema="tfcd.age.audit.v1", trace=raw, rows=result)
    validate(report, pace)
    return report


def audit(report, pace, folder=None):
    validate(report, pace)
    if folder:
        ensure(
            json.loads((folder / "report.json").read_bytes()) == report == evaluate(folder),
            "raw age audit",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    out = args.path / "report.json"
    ensure(not out.exists(), "report already present")
    result = evaluate(args.path)
    write(out, result)
    for label, entry in result["rows"].items():
        print(
            label,
            entry["accepted"],
            entry["teacher"]["commits"],
            [entry["scores"][o]["errors"] for o in OPTS],
            entry["time"]["core_ns"]["p999"],
            entry["time"]["late"],
        )
