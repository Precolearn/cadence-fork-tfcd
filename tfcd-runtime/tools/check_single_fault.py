"""Independent scoring, single-error probability bounds and selective native trajectory replay."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_confirmed import direct
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

LOCK = "71c26130e2c6497585eaa207b9fe9af1acb5c68c293cad8744214bdf1c1bf87f"
PREVIOUS = "4688aa9abc38c1b3049cdd033871ea403db6bf053df543cf1ce53d975961471f"
CAPACITY = "624bc56ed3d30d7a4d73b39c1a698302758a7b805d8b105514330e9ff6eb7349"
BREAKS = (160, 300, 420, 560, 680)
RATES = {
    "0": 0,
    "0.0000098506": 985060,
    "0.0001": 10000000,
    "0.000298": 29800000,
    "0.001": 100000000,
    "0.00200788048": 200788048,
    "0.01": 1000000000,
}
DEN = 10**11
SCALE = 10**12


def bound(intervals):
    """Use a common integer denominator per founder. Multiply bounds before rounding."""
    output = {}
    for text, num in RATES.items():
        hi = lo = total = 1
        for lengths, miss in intervals:
            q = int(lengths[0])
            require(len(lengths) == q + 1 == len(miss), "unique first faults")
            top = int(max(lengths))
            a = DEN - num
            den = DEN**top
            weights = [0, 0]
            weights[int(miss[0])] = a**q * DEN ** (top - q)
            for (n, bad), count in Counter(zip(lengths[1:], miss[1:], strict=True)).items():
                n = int(n)
                require(1 <= n <= top, "missing check")
                weights[int(bad)] += count * num * a ** (n - 1) * DEN ** (top - n)
            require(0 <= sum(weights) <= den, "probability overlap")
            lo *= weights[0]
            hi *= den - weights[1]
            total *= den
        output[text] = [(total - hi) * SCALE // total, ((total - lo) * SCALE + total - 1) // total]
    return output


def base_mask(repeat, i, delay):
    if delay:
        return (np.arange(680) < 64) | (np.arange(680) % 4 == repeat)
    rng = np.random.default_rng([i + 200, 1000157 if repeat == 0 else 1010060 + repeat])
    mask = np.zeros(680, bool)
    mask[np.arange(0, 680, 8) + rng.integers(0, 8, size=85)] = True
    return mask


def validate_times(asked, right, planned, delay):
    sites = np.flatnonzero(asked[0])
    require(len(asked) == len(sites) + 1 == len(right), "case count")
    judge = right.copy()
    judge[np.arange(1, len(asked)), sites] ^= True
    # A failed verdict affects the next 16 (or 2) decisions after its arrival.
    signals = np.cumsum(asked & ~judge, axis=1)
    high = np.maximum(0, np.arange(680) - delay)
    low = np.maximum(0, high - (2 if delay else 16))
    padded = np.pad(signals, ((0, 0), (1, 0)))
    expected = planned | (padded[:, high] > padded[:, low])
    require(np.array_equal(expected, asked), "unexpected check")
    prefix = np.arange(680)[None, :] < sites[:, None] + delay + 1
    require(np.all(((asked[1:] == asked[0]) & (right[1:] == right[0])) | ~prefix), "pre-reply difference")
    return sites, judge


def first_hit(hits):
    lengths = []
    for a, b in pairwise(BREAKS):
        segment = hits[:, a:b]
        counts = np.lib.stride_tricks.sliding_window_view(segment, 20, axis=1).sum(axis=-1)
        ends = np.arange(20, b - a + 1)
        best = np.min(np.where(counts >= 19, ends, 999), axis=1)
        lengths.append(np.where(best == 999, 0, best))
    return np.stack(lengths, axis=1)


def honest_override(right, q, observed):
    # The informed reporter never lies at a checked time.
    actual = observed.astype(int)
    allowed = 0
    for t, ok in enumerate(right):
        if ok:
            allowed += 3
        elif not q[t] and allowed >= 7:
            actual[t] = 1
            allowed -= 7
    return actual


def replay(job):
    lib, model, x, hold, mode, a, q, z, right, answer = job
    v = z.astype(int) if mode else honest_override(right, q, z)
    row = dict(
        case="lag4" if mode else "full",
        actions=np.packbits(a).tobytes().hex(),
        hold=np.packbits(answer).tobytes().hex(),
        accepted=int(q[:676].sum()),
    )
    direct(model, lib, x, hold, row, q, v)
    return 1


def get_path(f, h):
    blob = f.read(255)
    require(len(blob) == 255, "short record")
    h.update(blob)
    return np.unpackbits(np.frombuffer(blob, dtype="u1").reshape(3, 85)[:, ::-1], axis=1)[:, ::-1].astype(
        bool
    )


def check_original(source, i, audits, score, hold, when):
    ref = source["arms"]["k8_e16_aware"][i]
    require(
        (audits, score, hold) == (ref["audits"], ref["correct_60"], ref["holdout"]), "original founder"
    )
    require([s["absolute"] for s in ref["switches"]] == when.tolist(), "original switches")


def check_repeat(source, rep, total, clean):
    baseline = source["primary_repeats"][rep - 1]
    require(
        total["clean_ok"] == baseline["recovered"] == 80 and clean == baseline["slowest"],
        "original recovery",
    )
    require(abs(total["clean_score"] / 12400 - baseline["stream"]) < 1e-12, "original stream")
    require(abs(total["clean_checks"] / 13600 - baseline["audit_fraction"]) < 1e-12, "original queries")
    ref = sum(r["holdout"] for r in source["arms"]["none"])
    require(
        abs((ref - total["clean_hold"]) / 13600 - baseline["holdout_drop"]) < 1e-12, "original holdout"
    )


def recount(f, h, source, inputs, mode, lib, rep, executor):
    models, x, y, base = inputs
    delay = 4 if mode else 0
    total = Counter()
    clean = slow = drop_one = 0
    all_flips = []
    example = None
    intervals = []
    jobs = []
    for i in range(20):
        root = get_path(f, h)
        size = int(root[1].sum())
        require(size > 0, "empty plan")
        decisions, asked, frozen = np.stack([root] + [get_path(f, h) for _ in range(size)]).transpose(
            1, 0, 2
        )
        right = decisions == y[i]
        when = first_hit(right)
        ok = (when != 0) & (when < 43)
        sites, observed = validate_times(asked, right, base_mask(rep, i, delay), delay)
        q = (i + 10) % 20
        holds = np.sum(frozen == base[q], axis=1)
        loss = int(holds[0] - min(holds))
        clean = max(clean, int(max(when[0])))
        slow = max(slow, int(np.max(when[1:])))
        drop_one = max(drop_one, loss)
        if not rep and not delay:
            check_original(source, i, size, right[0, 60:].sum(), holds[0], when[0])
        counts = asked[:, : 597 if delay else 601].sum(axis=1)
        used = 1 + int(counts[0])
        failures = ~ok.all(axis=1)
        require(not np.any(ok[used:] != ok[0]), "late fault affected past")
        intervals.append((counts[:used].tolist(), failures[:used].tolist()))
        total.update(
            founders=1,
            clean_ok=int(ok[0].sum()),
            clean_score=int(right[0, 60:].sum()),
            clean_checks=size,
            clean_hold=int(holds[0]),
            fault_ok=int(ok[1:].sum()),
            fault_no_recovery=int((when[1:] == 0).sum()),
            fault_checks=int(asked[1:].sum()),
            safe_cuts=int(np.all(ok, axis=0).sum()),
            vulnerable=int((ok[0] & ~np.all(ok, axis=0)).sum()),
            drop_all=loss,
        )
        selected = {0, 1, size, int(np.argmin(holds))}
        victim = None
        for k, t in enumerate(sites, 1):
            damaged = False
            for c, start in enumerate(BREAKS[:-1]):
                if ok[k, c] and not ok[0, c]:
                    total["gained"] += 1
                if not ok[0, c] or ok[k, c]:
                    continue
                all_flips.append(int(t))
                damaged = True
                total["lost"] += 1
                total["false_failure" if right[0, t] else "false_success"] += 1
                age = int(t) + delay + 1 - start
                require(age < 42, "cause after loss")
                band = "before" if age < 0 else "early" if age < 10 else "middle" if age < 20 else "late"
                total[band] += 1
                if victim is None:
                    victim = k
                    selected.add(k)
                if example is None:
                    example = dict(
                        founder=i + 200,
                        flip=int(t),
                        cut=start,
                        correct=bool(right[0, t]),
                        clean=when[0].tolist(),
                        after=when[k].tolist(),
                        clean_checks=size,
                        after_checks=int(asked[k].sum()),
                    )
            total["bad_sites"] += int(damaged)
        for k in sorted(selected):
            job = (
                lib,
                models[i],
                x[i],
                x[q],
                mode,
                decisions[k],
                asked[k],
                observed[k],
                right[k],
                frozen[k],
            )
            jobs.append(executor.submit(replay, job))
    for key in (
        "bad_sites",
        "gained",
        "lost",
        "false_success",
        "false_failure",
        "before",
        "early",
        "middle",
        "late",
    ):
        total.setdefault(key, 0)
    if not delay and rep:
        check_repeat(source, rep, total, clean)
    result = dict(
        rep=rep,
        totals=dict(total),
        drop_one=drop_one,
        clean_slowest=clean,
        fault_slowest=slow,
        example=example,
        earliest=min(all_flips, default=None),
        latest=max(all_flips, default=None),
        risk=bound(intervals),
    )
    return result, sum(job.result() for job in jobs)


def verify(ledger, report, workers):
    evidence = ROOT / "research/evidence"
    source = evidence / "audit.json"
    capacity = evidence / "capacity.json"
    require(
        sha(ROOT / "research/SINGLE_FAULT_PROTOCOL.md") == LOCK
        and sha(source) == PREVIOUS
        and sha(capacity) == CAPACITY,
        "inputs",
    )
    old = json.loads(source.read_bytes())
    canonical = json.loads(capacity.read_bytes())["source"]
    submitted = json.loads(report.read_bytes())
    digest = hashlib.sha256()
    models, x, labels = fixture()
    original = x[:, :, 1] > x[:, :, 0]
    truth = original.copy()
    truth[:, 160:300] ^= True
    truth[:, 420:560] ^= True
    require(np.array_equal(labels, truth), "fixture labels")
    inputs = models, x, truth, original
    paths = reviewed = 0
    groups = {}
    with (
        TemporaryDirectory() as tmp,
        gzip.open(ledger, "rb") as f,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        libs = {}
        for name in ("native", "dual64"):
            libs[name] = compile_variant(Path(tmp), name)
            require(
                canonical[name]
                == {k: sha(Path(tmp) / name / "src" / (k + ".rs")) for k in ("control", "actor")},
                "source",
            )
        for key in ("instant/native", "delayed/native", "delayed/dual64"):
            clock, name = key.split("/")
            late = clock == "delayed"
            schedules = []
            group = Counter()
            safe = True
            for rep in range(4 if late else 21):
                result, n = recount(f, digest, old, inputs, late, libs[name], rep, pool)
                require(result == submitted["groups"][key]["schedules"][rep], f"result {key} {rep}")
                schedules.append(result)
                group.update(result["totals"])
                safe &= result["totals"]["clean_ok"] == 80 and result["totals"]["lost"] == 0
                reviewed += n
                print("Verified", key, rep, n, flush=True)
            paths += group["founders"] + group["clean_checks"]
            groups[key] = dict(schedules=schedules, totals=dict(group), robust=safe)
        require(not f.read(1), "unexpected tail")
    expected = dict(
        protocol=LOCK,
        groups=groups,
        trace=digest.hexdigest(),
        paths=paths,
        steps=680 * paths,
        scale=SCALE,
    )
    require(submitted == expected, "incomplete or modified summary")
    print("Reconstructed", paths, "schedules and scores,", reviewed, "independent native replays")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ledger", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    verify(args.ledger, args.report, args.workers)
