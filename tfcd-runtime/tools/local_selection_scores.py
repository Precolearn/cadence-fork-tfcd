"""Read the two recorded modes without generating another decision."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_validity import require
from core_ablation_eval import put
from core_ablation_plan import TRACKS
from core_ablation_scores import paired, recovery
from detector_audit import canonical, describe, detector_cost, oracle, read_trace
from local_selection import ARMS
from local_selection_eval import (
    ANSWERS,
    BASE,
    BOOK,
    HOLD,
    MAX_BYTES,
    MAX_CPU,
    MAX_ISSUED,
    MODES,
    WIDTH,
    inputs,
    recipe,
)

from tfcd.artifacts import digest

HERE = Path(__file__).resolve().parent
PEER_ACTIONS = "eb3b9a56556cc443e4a14dbf198b104f19a41886035bd72fe3dc6916979b8228"
PEER_TRIGGERS = "5108d1063b8d4fba71046cd92237e502dfb8707a83445996d40873b6f44e023e"
PAIRS = (("Short", "Fixed5"), ("Short", "Reset"), ("Dual", "Short"), *((n, "H24") for n in ARMS[1:]))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def quantiles(block):
    v = np.sort(block.ravel())
    n = len(v)
    require(n and v[0] > 0, "empty timing")
    return dict(
        n=n,
        p50=int(v[(n - 1) // 2]),
        p99=int(v[(99 * n - 1) // 100]),
        peak=int(v[-1]),
        above8ms=int((v > 8000000).sum()),
    )


def timings(path, shared):
    raw = np.frombuffer(gzip.decompress(path.read_bytes()), "<u8")
    used = 100 * len(ARMS) * BASE * 2
    require(len(raw) == used + 24800 * int(shared), "incomplete timing")
    v = raw[:used].reshape(100, len(ARMS), BASE, 2)
    require((v[:, :, :, 0] <= v[:, :, :, 1]).all(), "prediction longer than step")
    data = {
        k: dict(answer=quantiles(v[:, i, :, 0]), step=quantiles(v[:, i, :, 1]))
        for i, k in enumerate(ARMS)
    }
    if shared:
        data["service"] = quantiles(raw[used:])
    return data


def seal(path, mode):
    m = json.loads((path / "closed.json").read_bytes())
    names = ("reserved.json", "traces.gz", "timing.gz")
    require(sorted(p.name for p in path.iterdir()) == sorted((*names, "closed.json")), "run file set")
    size = sum(p.stat().st_size for p in path.iterdir())
    require(
        m["mode"] == mode
        and 0 < m["seconds"] <= MAX_CPU
        and 0 < m["wall_ns"] <= 86400 * 10**9
        and size <= MAX_BYTES,
        "budget",
    )
    require(m["hashes"] == {n: digest(path / n) for n in names}, "modified archive")
    require(
        json.loads((path / "reserved.json").read_bytes())
        == dict(**recipe(), mode=mode, decisions=MAX_ISSUED),
        "reservation",
    )
    return dict(**m, bytes=size, clock=timings(path / "timing.gz", mode == MODES[0]))


def array_digest(logs):
    require(logs.shape == (100, 6, 728, 11), "shape")
    actions = logs[:, :, :, 0]
    pulse = logs[:, 3, :680, 10]
    require(sha(actions[:, 0].tobytes()) == ANSWERS, "archived H24")
    require(
        sha(actions.tobytes()) == PEER_ACTIONS and sha(pulse.tobytes()) == PEER_TRIGGERS,
        "independent answers",
    )
    return dict(steps=sha(logs.tobytes()), answers=PEER_ACTIONS, pulse=PEER_TRIGGERS)


def group(kind, hit, log, base, ref):
    overall = hit[:, 60:BASE]
    seq = overall.sum(axis=1)
    delta = hit[:, :BASE].astype(int) - base[:, :BASE]
    cumulative = delta.cumsum(axis=1)
    worst = np.minimum(0, cumulative.min(axis=1))
    i, t = map(int, np.unravel_index(cumulative.argmin(), cumulative.shape))
    witness = [] if cumulative[i, t] >= 0 else [i, t, int(cumulative[i, t])]
    stream = log[:, :BASE].astype(int)
    long = stream[:, :, 7]
    eligible = {str(k): int((long[:, k] >= 5).sum()) for k in (300, 560)}
    return dict(
        correct=int(overall.sum()),
        all680=int(hit[:, :BASE].sum()),
        positions=seq.tolist(),
        holds=hit[:, BASE:].sum(axis=1).tolist(),
        hold=int(hit[:, BASE:].sum()),
        tail=int(hit[:, 620:680].sum()),
        prefix=worst.tolist(),
        witness=witness,
        min_prefix=int(worst.min()),
        breaches=int((worst < -1).sum()),
        gains=int((overall & ~ref[:, 60:BASE]).sum()),
        harms=int((~overall & ref[:, 60:BASE]).sum()),
        triggers=int(stream[:, :, 10].sum()),
        recovery=recovery(hit) if kind != "fixed" else None,
        eligible=eligible,
        modes=np.bincount(stream[:, :, 4].ravel(), minlength=3).tolist(),
    )


def head_to_head(a, b):
    x = a[:, 60:BASE]
    y = b[:, 60:BASE]
    net = x.sum(axis=1) - y.sum(axis=1)
    info = paired(net)
    up = int((x & ~y).sum())
    down = int((~x & y).sum())
    require(up - down == info["total"], "pair mismatch")
    return dict(
        **info,
        better=up,
        worse=down,
        discordant=up + down,
        pairable=up + down >= 62,
        material=up - down >= 62 and info["clear"],
    )


def decision(cells):
    short = {k: v["pairs"]["Short-Fixed5"] for k, v in cells.items()}
    primary = short["flip"]["material"] and min(short[k]["total"] for k in ("fixed", "partial")) >= -62
    old = json.loads((BOOK / "evidence/core-ablation.json").read_bytes())["cells"]
    k48 = {k: old[k + "/4"]["arms"]["K48"]["correct"] for k in ("fixed", "flip")}
    rule = {}
    for a in ARMS:
        groups = {k: v["arms"][a] for k, v in cells.items()}
        rule[a] = dict(
            noninferior=all(groups[k]["correct"] >= lim for k, lim in k48.items()),
            recovery=groups["founders"]["recovery"]["maintained"] == 80,
            safe_prefix=all(v["min_prefix"] >= -1 for v in groups.values()),
        )
    coverage = cells["founders"]["arms"]["Dual"]["eligible"]
    return dict(
        primary=primary,
        baseline=k48,
        screens=rule,
        eligible=[a for a, v in rule.items() if all(v.values())],
        long_support=min(coverage.values()) >= 15,
        exposure=coverage,
        release=False,
    )


def storage(log):
    readings = log[:, :BASE].astype(int)
    fields = {
        "read_short": readings[:, :, 6],
        "detector_only": readings[:, :, 5] - readings[:, :, 6],
        "long": readings[:, :, 7],
        "total": readings[:, :, 5] + readings[:, :, 7],
    }
    return {
        k: dict(
            peak=int(v.max()),
            sum=int(v.sum()),
            nonzero=int((v > 0).sum()),
            average=round(float(v.mean()), 6),
        )
        for k, v in fields.items()
    }


def performance(cases, logs):
    cells = {}
    for j, k in enumerate(TRACKS):
        size = slice(j * 20, (j + 1) * 20)
        stream = logs[size]
        y = np.array([c.y for c in cases[size]])
        match = {a: stream[:, i, :, 0] == y for i, a in enumerate(ARMS)}
        groups = {
            a: group(k, match[a], stream[:, i], match["H24"], match["Fixed5"]) for i, a in enumerate(ARMS)
        }
        pairs = {f"{a}-{b}": head_to_head(match[a], match[b]) for a, b in PAIRS}
        cells[k] = dict(arms=groups, pairs=pairs)
    return cells


def parse(stream, case, expected, independent):
    by_arm = {}
    charges = {}
    metadata = {}
    for a in ARMS:
        key, arm, h, signals, cost, visits = json.loads(stream.readline())
        require((key, arm) == (case.name, a), "stream order")
        rows = np.frombuffer(bytes.fromhex(h), "u1").reshape(BASE + HOLD, WIDTH)
        measured = read_trace(case, a, rows, signals, visits, expected)
        require(cost["read_dist"] == measured, "distance ledger")
        by_arm[a] = rows
        charges[a] = cost
        metadata[a] = visits
    event = describe(case, by_arm, expected)
    cost = {k: detector_cost(charges[k], k, independent, event) for k in ARMS}
    data = np.array(list(by_arm.values()))
    event.update(rows=sha(data.tobytes()), origins=metadata["Dual"], work=canonical(cost))
    return data, event, cost


def analyze(har, base):
    cases = inputs(har)
    paths = [base / k for k in MODES]
    receipts = {m: seal(p, m) for m, p in zip(MODES, paths, strict=True)}
    bodies = [[], []]
    by_sequence = []
    resources = {k: Counter() for k in ARMS}
    with (
        gzip.open(paths[0] / "traces.gz", "rb") as left,
        gzip.open(paths[1] / "traces.gz", "rb") as right,
    ):
        for case in cases:
            expected = oracle(case)
            a, b = [parse(stream, case, expected, i == 1) for i, stream in enumerate((left, right))]
            require(a[1:] == b[1:], f"{case.name} event or adjusted cost mismatch")
            for j, z in enumerate((a, b)):
                bodies[j].append(z[0])
            gap = np.argwhere(a[0] != b[0])
            if gap.size:
                kind, t, field = map(int, gap[np.argmin(gap[:, 1])])
                raise ValueError(f"{case.name} {ARMS[kind]} diverges at step {t}, field {field}")
            by_sequence.append(a[1])
            for k in ARMS:
                per_case = a[2][k].copy()
                peak = per_case.pop("peak")
                resources[k]["peak"] = max(peak, resources[k]["peak"])
                resources[k].update(per_case)
        require(not left.read(1) and not right.read(1), "trailing data")
    contrasts = {}
    for m, block in zip(MODES, bodies, strict=True):
        logs = np.stack(block)
        part = performance(cases, logs)
        contrasts[m] = dict(
            **array_digest(logs),
            cells=canonical(part),
            score={k: [cell["arms"][a]["correct"] for a in ARMS] for k, cell in part.items()},
        )
    require(contrasts[MODES[0]] == contrasts[MODES[1]], "paired results")
    require(len(by_sequence) == 100, "incomplete panel")
    totals = {
        k: sum(r[k] for r in by_sequence)
        for k in (
            "steps",
            "settled",
            "comparisons",
            "distance",
            "replay",
            "reset_hidden",
            "leak_sensitive",
            "discordant",
        )
    }
    totals.update(
        triggers=sum(len(r["triggers"]) for r in by_sequence),
        actions=MAX_ISSUED,
        disagreements={k: sum(r["pairs"][k] for r in by_sequence) for k in by_sequence[0]["pairs"]},
    )
    exact = dict(
        schema="tfcd.local-selection.1",
        recipe=recipe(),
        arms=list(ARMS),
        modes=contrasts,
        events=by_sequence,
        totals=totals,
        work={k: dict(v) for k, v in resources.items()},
        slots={k: storage(logs[:, i]) for i, k in enumerate(ARMS)},
        cells=part,
        verdict=decision(part),
    )
    return exact, receipts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    d, cost = analyze(args.har, args.study)
    args.output.mkdir()
    put(args.output / "local-selection.json", d)
    put(args.output / "local-clock.json", cost)
    print(d["totals"], d["verdict"])
