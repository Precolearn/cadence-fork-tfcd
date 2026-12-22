"""Sequence-aware check of all wake signals and estimates of the cost of serving a batch."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import wake_trials as w
from age_eval import quantiles

from tfcd.artifacts import HOME, digest, write
from tfcd.session import native
from tfcd.trace import ensure


def replay(r, u, arrays):
    m, x, y = arrays
    groups, each = y.shape
    lib = native(HOME / "libtfcd_s1.so")
    arenas = w.age.storage(lib)
    lane, actor, teacher = (a.ctypes.data for a in arenas)
    ensure(lib.tfcd_initialize(lane, actor, teacher) == 0, "init")
    update = np.empty(8, "<u8")
    result = np.empty(16, "<u8")
    made = 0

    def serve(goal):
        nonlocal made
        while made < goal:
            ensure(
                lib.tfcd_microstep(lane, teacher, m.ctypes.data, groups, each, 0, update.ctypes.data)
                == 1,
                "early update",
            )
            v = u[made]
            ensure(
                (
                    int(update[0]),
                    int(update[1]),
                    int(update[2]),
                    int(update[3]),
                    int(update[4]),
                    int(update[5]),
                )
                == (
                    v["event"],
                    v["serial"],
                    r["due"][int(v["event"])],
                    v["digest"],
                    v["updates"],
                    v["changed"],
                ),
                f"S2 diverged at {made}",
            )
            ensure(lib.tfcd_submit(lane, teacher, 1) == 0, "commit")
            made += 1

    truth = y.ravel().tolist()
    last = None
    for i, (serial, due, entered, stamp) in enumerate(
        zip(*(r[k].tolist() for k in ("serial", "due", "entered", "stamp")), strict=True)
    ):
        group, t = divmod(i, each)
        if serial:
            serve(serial)
        reward = 2 if not t else int(last == truth[i - 1])
        rc = lib.tfcd_begin(
            lane,
            actor,
            m.ctypes.data + m.strides[0] * group,
            x.ctypes.data + i * 32,
            i,
            each,
            due,
            entered,
            reward,
            w.age.LEASE,
            1,
            result.ctypes.data,
        )
        ensure(rc == 0 and lib.tfcd_seal(actor, stamp, w.age.LEASE, 1, result.ctypes.data) == 0, "kernel")
        ensure(result.tobytes() == r[i].tobytes()[:128], f"foreground changed at {i}")
        last = int(result[11])
    serve(len(u))
    ensure(lib.tfcd_queue_depth(lane) == 0, "feedback remaining")


def scheduling(r, u, meta, each):
    rule = meta["rule"]
    period = meta["period"]
    n = len(r)
    steps = np.arange(n, dtype="<u8")
    j = steps % each
    sent = steps - steps // each
    origin = int(r["due"][0])
    ensure(
        meta["start"] + 20_000_000 <= origin
        and meta["end"] >= origin + period * n
        and np.array_equal(r["due"], origin + steps * period),
        "wake calendar",
    )
    for k, next_key in (
        ("due", "entered"),
        ("entered", "stamp"),
        ("stamp", "returned"),
        ("returned", "finished"),
    ):
        ensure(np.all(r[k] <= r[next_key]), "order")
    ensure(
        np.all(r["finished"][:-1] <= r["entered"][1:]) and int(r["finished"][-1]) <= meta["end"],
        "overlap",
    )
    ensure(np.array_equal(sent, r["sent"]) and np.all(r["woke"] <= 1), "sent")
    last = 0
    reasons = []
    targets = []
    for i, (reward, version, snap, stamp) in enumerate(
        zip(*(r[k].tolist() for k in ("reward", "serial", "observed_ns", "stamp")), strict=True)
    ):
        offset = i % each
        total = i - i // each
        bits = set()
        if offset:
            if offset == each - 1:
                bits.add(1)
            if (
                rule == "every"
                or (rule == "six" and offset % 6 == 1)
                or (rule == "block" and total - last >= 24)
            ):
                bits.add(2)
            if rule in ("age", "alert"):
                if not version:
                    bits.add(4)
                elif stamp >= snap + 7_000_000:
                    bits.add(8)
                if rule == "alert" and reward == 0:
                    bits.add(16)
                if total >= last + 10:
                    bits.add(32)
        if bits:
            last = total
        reasons.append(sum(bits))
        targets.append(last)
    ensure(
        np.array_equal(r["target"], targets) and np.array_equal(r["reason"], reasons),
        "wrong notification",
    )
    request = r["reason"] != 0
    ensure(
        np.all(r["woke"] <= request)
        and np.all(r["signalled"][~request] == 0)
        and np.all(r["signalled"][request] >= r["returned"][request])
        and np.all(r["signalled"][request] <= r["finished"][request]),
        "notification time",
    )
    count = len(u)
    order = np.arange(1, count + 1, dtype="<u8")
    ensure(
        np.array_equal(u["serial"], order) and np.array_equal(u["event"], steps[j != 0] - 1),
        "lesson order",
    )
    goals = u["seen"]
    requested = r["target"][request]
    ensure(
        requested[-1] == count
        and np.all(goals[1:] >= goals[:-1])
        and np.all((goals >= order) & (goals <= count))
        and np.all((goals[1:] != goals[:-1]) == (goals[:-1] == order[:-1])),
        "service batch",
    )
    q = np.searchsorted(requested, goals)
    ready = r["signalled"][request][q]
    ensure(
        np.all(goals == requested[q])
        and np.all(u["began"] >= ready)
        and np.all(u["began"] <= u["committed"])
        and np.all(u["committed"][:-1] <= u["began"][1:])
        and int(u["committed"][-1]) <= meta["end"],
        "early learning",
    )
    prior = np.r_[np.uint64(0), r["target"][:-1]]
    version = r["serial"]
    valid = version > 0
    shown = version[valid].astype(np.int64) - 1
    floor = steps // each * (each - 1)
    ensure(
        np.all(r["prior"] <= prior)
        and np.all(r["prior"][1:] >= r["prior"][:-1])
        and np.all(version <= prior)
        and np.all((version >= r["prior"]) | (r["prior"] <= floor))
        and np.all(version[valid] > floor[valid])
        and np.all(version[valid][1:] >= version[valid][:-1]),
        "missing or impossible teacher version",
    )
    ensure(
        np.all(u["began"][shown] <= r["stamp"][valid])
        and np.array_equal(r["checksum"][valid], u["digest"][shown])
        and np.array_equal(r["observed"][valid], u["event"][shown])
        and np.all(r["observed"][valid] + 2 <= steps[valid])
        and np.array_equal(r["observed_ns"][valid], r["due"][u["event"][shown]]),
        "provenance",
    )
    p = meta["account"]
    ensure(
        p["last"] == count
        and p["sleeps"] == sum(p[k] for k in ("resumes", "timed_out", "raced", "interrupted"))
        and p["batches"] == int(np.sum(goals == order))
        and p["elapsed"] >= n * period
        and p["elapsed"] <= meta["end"] - origin
        and min(p["s1_cpu"], p["s2_cpu"]) > 0
        and max(p["s1_cpu"], p["s2_cpu"]) <= meta["end"] - meta["start"],
        "thread counters",
    )
    return dict(
        requests=int(request.sum()),
        awoken=int(r["woke"].sum()),
        peak=int(np.max(sent - r["prior"])),
        reasons=np.bincount(r["reason"].astype(int), minlength=64).tolist(),
        batch=quantiles(np.diff(np.r_[np.uint64(0), goals[goals == order]])),
        service_ns=quantiles(u["committed"] - u["began"]),
        wait_ns=quantiles(u["began"] - ready),
        span_ns=quantiles(u["committed"] - r["due"][u["event"]]),
    )


def score(r, u, meta, arrays, first=None):
    truth = arrays[2].ravel()
    groups, each = arrays[2].shape
    period = meta["period"]
    ensure(
        r.dtype == w.STEP
        and u.dtype == w.WORK
        and len(r) == groups * each
        and len(u) == groups * (each - 1),
        "length",
    )
    ensure(
        all(np.all(r[k] <= 1) for k in ("proposed", "issued", "local", "safe", "changed")),
        "invalid decision",
    )
    reward = np.full_like(truth, 2)
    reward[1:] = truth[:-1] == r["issued"][:-1]
    reward[::each] = 2
    ensure(np.array_equal(reward, r["reward"]), "wrong previous feedback")
    queue = scheduling(r, u, meta, each)
    replay(r, u, arrays)
    valid = r["serial"] > 0
    age = r["stamp"] - r["observed_ns"]
    fresh = valid & (age <= w.age.LEASE)
    local = ~fresh
    ensure(
        np.array_equal(r["safe"], local)
        and np.array_equal(r["issued"], np.where(fresh, r["proposed"], r["local"])),
        "expired",
    )
    actions = r["issued"].astype("u1")
    ensure(first is None or first.shape == truth.shape, "baseline")
    return dict(
        count=len(r),
        queue=queue,
        missing=int((~valid).sum()),
        expired=int((valid & local).sum()),
        local=int(local.sum()),
        local_ok=int((local & (r["issued"] == r["local"])).sum()),
        returned_expired=int((fresh & (r["returned"] > r["observed_ns"] + w.age.LEASE)).sum()),
        changed=int(r["changed"].sum()),
        raw_ns=quantiles(age[valid]),
        used_ns=quantiles(age[fresh]),
        correct=int((actions == truth).sum()),
        correct_groups=(actions == truth).reshape(groups, each).sum(1).tolist(),
        correct_unconditional_local=int((r["local"] == truth).sum()),
        actions=hashlib.sha256(actions.tobytes()).hexdigest(),
        packed=base64.b64encode(np.packbits(actions).tobytes()).decode("ascii"),
        different=0 if first is None else int((actions != first).sum()),
        positive=int(u["changed"].sum()),
        updates=int(u["updates"][-1]),
        late_entry=int((r["entered"] - r["due"] > period).sum()),
        late=int((r["returned"] - r["due"] > period).sum()),
        late_including_signal=int((r["finished"] - r["due"] > period).sum()),
        core_ns=quantiles(r["returned"] - r["entered"]),
        end_ns=quantiles(r["finished"] - r["due"]),
        emit_ns=quantiles((r["finished"] - r["returned"])[r["reason"] != 0]),
    )


def read_raw(folder, meta):
    data = []
    for k, dtype in (("steps", w.STEP), ("lessons", w.WORK)):
        f = folder / f"{meta['index']}-{k}.bin"
        ensure(
            f.stat().st_size <= 65536 * dtype.itemsize
            and f.stat().st_size % dtype.itemsize == 0
            and digest(f) == meta[k],
            "wake digest",
        )
        data.append(np.fromfile(f, dtype=dtype))
    return data


def evaluate(folder):
    info = json.loads((folder / "trace.json").read_bytes())
    group = info["group"]
    ensure(
        group in w.PERIODS and json.loads((folder / "setup.json").read_bytes()) == {**info, "runs": []},
        "different setup",
    )
    arrays = w.read_source(group, archive=folder)
    ensure(info["input"] == w.inputs(arrays, group), "different data")
    rows = []
    first = None
    for index, meta in enumerate(info["runs"]):
        ensure(meta["index"] == index, "window index")
        r, u = read_raw(folder, meta)
        rows.append(score(r, u, meta, arrays, first))
        if first is None:
            first = r["issued"].copy()
    report = dict(schema="tfcd.wake.audit.v1", trace=info, rows=rows)
    validate(report, group)
    return report


def validate(report, group):
    info = report["trace"]
    ensure(
        report["schema"] == "tfcd.wake.audit.v1"
        and info["schema"] == "tfcd.wake.v1"
        and info["source"] == w.source()
        and info["group"] == group
        and info["step"] == list(w.STEP.names)
        and info["work"] == list(w.WORK.names)
        and tuple(r["rule"] for r in info["runs"]) == w.order(group),
        "wake experiment",
    )
    if group != "har":
        ensure(info["input"] == w.inputs(w.read_source(group), group), "wake model")
    else:
        ensure((info["input"]["groups"], info["input"]["each"]) == (1, w.COUNT), "HAR size")
    groups = info["input"]["groups"]
    n = groups * info["input"]["each"]
    first = None
    last = 0
    for i, (meta, row) in enumerate(zip(info["runs"], report["rows"], strict=True)):
        p = meta["account"]
        q = row["queue"]
        ensure(
            meta["index"] == i
            and meta["period"] == w.period(group, meta["rule"])
            and last < meta["start"] < meta["end"]
            and meta["end"] - meta["start"] >= n * meta["period"],
            "ordering",
        )
        last = meta["end"]
        ensure(
            p["last"] == q["service_ns"]["n"] == n - groups
            and q["requests"] == n - q["reasons"][0]
            and sum(q["reasons"]) == n
            and 0 < p["batches"] <= q["requests"] <= n - groups
            and 0 <= q["awoken"] <= q["requests"]
            and 0 < q["peak"] <= 4096,
            "lost feedback",
        )
        ensure(
            row["count"] == n == row["core_ns"]["n"]
            and sum(row["correct_groups"]) == row["correct"] <= n
            and row["positive"] == row["updates"] <= p["last"]
            and row["missing"] + row["expired"]
            == row["local"]
            == row["local_ok"]
            == n - row["used_ns"]["n"]
            and row["missing"] + row["raw_ns"]["n"] == n
            and (row["used_ns"]["peak"] or 0) <= w.age.LEASE
            and 0 <= row["late_entry"] <= row["late"] <= row["late_including_signal"] <= n,
            "outcomes",
        )
        bits = base64.b64decode(row["packed"], validate=True)
        actions = np.unpackbits(np.frombuffer(bits, "u1"))[:n]
        ensure(
            np.packbits(actions).tobytes() == bits
            and len(actions) == n
            and hashlib.sha256(actions.tobytes()).hexdigest() == row["actions"],
            "actions",
        )
        if first is None:
            first = actions
        ensure(int((first != actions).sum()) == row["different"], "paired actions")
        if meta["period"] >= 5 * w.TICK:
            ensure(row["local"] == n, "stale action")


def audit(report, group, folder=None):
    validate(report, group)
    if folder:
        ensure(
            json.loads((folder / "report.json").read_bytes()) == report == evaluate(folder),
            "changed wake trial",
        )


def save(folder):
    ensure(not (folder / "report.json").exists(), "choose fresh output")
    result = evaluate(folder)
    write(folder / "report.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    args = p.parse_args()
    report = save(args.path)
    for m, r in zip(report["trace"]["runs"], report["rows"], strict=True):
        print(
            m["rule"],
            r["correct"],
            r["different"],
            r["queue"]["awoken"],
            r["local"],
            r["late"],
            r["late_including_signal"],
            r["core_ns"]["p999"],
        )
