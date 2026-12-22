"""Hide before reading, then score only after the estimate. Public data, no physical authority."""

import argparse
import hashlib
import json
import lzma
import struct
from collections import Counter
from itertools import permutations
from pathlib import Path
from random import Random

import listen_source as data

from tfcd.artifacts import digest, write
from tfcd.movement import CHANNELS
from tfcd.selective import SITES, UNIT, Attention
from tfcd.trace import ensure

CYCLES = {"adaptive": None, **{"".join(str(i) for i in p): p for p in permutations(SITES)}}
SETS = {"first": data.FIRST, "next": data.NEXT, "other": data.OTHER, "all": data.ORDER}
SCHEMA = "tfcd.selective.v1"
ROW = struct.Struct("<IBBBBBBHHHHH")
FIELDS = (
    "position",
    "actual",
    "omitted",
    "measured",
    "last",
    "estimate",
    "different",
    "prior",
    "posterior",
    "torso_risk",
    "arm_risk",
    "leg_risk",
)


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    ).encode()


def seal():
    return {
        p: digest(data.ROOT / p)
        for p in (
            "research/SELECTIVE_PROTOCOL.md",
            "tools/selective_eval.py",
            "tools/listen_source.py",
            "src/tfcd/selective.py",
            "src/tfcd/rhythm.py",
            "src/tfcd/movement.py",
        )
    }


def mask(y, i):
    return tuple(None if k == i else y >> k & 1 for k in SITES)


def parity():
    # Construct the two possible completions only after a request has been chosen.
    rng = Random(10700009)
    models = [Attention(), Attention()]
    correct = [0, 0]
    stream = hashlib.sha256()
    for t in range(4096):
        req = models[0].request()
        i = req.missing
        pair = rng.randrange(8) & req.visible
        y = pair | ((pair.bit_count() % 2) << i)
        replies = []
        for j, m in enumerate(models):
            truth = y ^ (j << i)
            ensure(truth.bit_count() % 2 == j and m.request() == req, "different request")
            a = m.receive(mask(truth, i), gap=t == 0)
            replies.append(a)
            correct[j] += int(a.guess == truth)
        ensure(replies[0] == replies[1], "invisible completion affected the result")
        stream.update(canonical(replies[0]))
    ensure(sum(correct) == 4096 and models[0].pack() == models[1].pack(), "parity contradiction")
    return dict(rounds=4096, correct=correct, seed=10700009, visible=stream.hexdigest())


def score(stats, est, y, prev, previous_request, gap):
    i = est.request.missing
    flag = 1 << i
    truth = y >> i & 1
    prior = int(est.prior > UNIT // 2 or (est.prior == UNIT // 2 and est.previous))
    last_error = int(est.previous != truth)
    before = int(prior != truth)
    after = int(est.hidden != truth)
    ensure(
        y in est.options
        and (est.guess & ~flag) == (y & ~flag)
        and after == int(est.guess != y)
        and 0 < est.likelihood < UNIT
        and 0 < est.prior < UNIT,
        "observed bit was changed",
    )
    stats.update(
        dict(
            seconds=1,
            gaps=int(gap),
            positive=truth,
            errors=after,
            fp=after * (1 - truth),
            fn=after * truth,
            last=last_error,
            base=before,
            gained=before * (1 - after),
            lost=(1 - before) * after,
            vs_last_gained=last_error * (1 - after),
            vs_last_lost=(1 - last_error) * after,
            prior_square=(truth * UNIT - est.prior) ** 2,
            square=(truth * UNIT - est.likelihood) ** 2,
            **{name: int(i == k) for k, name in enumerate(CHANNELS)},
            **{"error_" + name: int(i == k) * after for k, name in enumerate(CHANNELS)},
        )
    )
    if gap:
        ensure(est.changed is None, "claimed change after break")
    else:
        overlap = est.request.visible & previous_request.visible
        ensure(est.changed == ((prev ^ y) & overlap), "incorrect direct evidence")
        stats.update(
            dict(
                changes=int(prev != y),
                proven=int(bool(est.changed)),
                missed=int(prev != y and est.changed == 0),
            )
        )


def aggregate(rows):
    result = {}
    for label, people in SETS.items():
        stats = Counter()
        for who in people:
            stats.update(rows[who]["stats"])
        result[label] = dict(stats)
    return result


def simulate(inputs, mode):
    cycle = CYCLES[mode]
    machine = Attention()
    mirror = Attention()
    trace = bytearray()
    memo = {}
    previous_request = prev = None
    quota = []
    last_known = [0, 0, 0]
    for who in data.ORDER:
        signals = inputs[who]
        machine = Attention.read(machine.pack())
        mirror = Attention.read(mirror.pack())
        stats = Counter()
        last = -2
        for t, y in enumerate(signals):
            if y == data.UNSEEN:
                continue
            gap = t != last + 1
            last = t
            # Scheduling precedes construction of both partial observations.
            req = machine.request(cycle=cycle)
            ensure(req == mirror.request(cycle=cycle), "different counterfactual schedule")
            i = req.missing
            if gap:
                last_known = [0, 0, 0]
            if cycle is None:
                possible = [j for j in SITES if j not in quota]
                ensure(req.risk[i] == min(req.risk[j] for j in possible), "nonminimal risk")
            else:
                ensure(i == cycle[machine.rounds % 3], "changed rotation")
            quota.append(i)
            ensure(len(set(quota)) == len(quota), "unequal sensor cost")
            if len(quota) == 3:
                quota = []
            result = machine.receive(mask(y, i), gap=gap, cycle=cycle)
            flipped = mirror.receive(mask(y ^ (1 << i), i), gap=gap, cycle=cycle)
            ensure(
                result == flipped and result.request == req and result.previous == last_known[i],
                "different forecast with identical information",
            )
            for j in SITES:
                if i != j:
                    last_known[j] = y >> j & 1
            score(stats, result, y, prev, previous_request, gap)
            trace.extend(
                ROW.pack(
                    t,
                    y,
                    i,
                    result.measured,
                    result.previous,
                    result.guess,
                    255 if gap else result.changed,
                    result.prior,
                    result.likelihood,
                    *req.risk,
                )
            )
            previous_request, prev = req, y
        state = canonical(machine.pack())
        ensure(machine.pack() == mirror.pack(), "counterfactual memory")
        memo[who] = dict(stats=dict(stats), bytes=len(state), state=hashlib.sha256(state).hexdigest())
    block = lzma.compress(trace, preset=1)
    return dict(
        groups=memo,
        totals=aggregate(memo),
        archive=hashlib.sha256(block).hexdigest(),
        trace=hashlib.sha256(trace).hexdigest(),
    ), block


def signals(cache):
    catalog = data.source(cache)
    return {k: data.read(cache, k, catalog["people"][k], verify=True)[0].tolist() for k in data.ORDER}


def audit(doc, archive=None, cache=None):
    ensure(
        doc["schema"] == SCHEMA
        and doc["sources"] == seal()
        and doc["unit"] == UNIT
        and doc["fields"] == list(FIELDS)
        and doc["parity"] == parity()
        and set(doc["methods"]) == set(CYCLES)
        and len(bytes.fromhex(doc["input"])) == 32,
        "incompatible selective protocol",
    )
    if cache:
        ensure(digest(cache / "input.json") == doc["input"], "changed public data")
        inputs = signals(cache)
    for name, r in doc["methods"].items():
        rows = r["groups"]
        ensure(set(rows) == set(data.ORDER) and r["totals"] == aggregate(rows), "incorrect aggregate")
        for label, n in zip(SETS, (*data.VALID, sum(data.VALID)), strict=True):
            a = r["totals"][label]
            ensure(a["seconds"] == n == sum(a[s] for s in CHANNELS), "time or budget")
            ensure(
                max(a[s] for s in CHANNELS) - min(a[s] for s in CHANNELS) <= (1 if label == "all" else 2),
                "allocation changed",
            )
        for group in rows.values():
            a = group["stats"]
            n = a["seconds"]
            ensure(
                0 < n == sum(a[s] for s in CHANNELS)
                and min(a.values()) >= 0
                and 1 <= a["gaps"] <= n
                and a["positive"] <= n
                and a["errors"]
                == a["fn"] + a["fp"]
                == sum(a["error_" + s] for s in CHANNELS)
                == a["base"] - a["gained"] + a["lost"]
                == a["last"] - a["vs_last_gained"] + a["vs_last_lost"]
                <= n
                and a["fn"] <= a["positive"]
                and a["fp"] <= n - a["positive"]
                and max(a["square"], a["prior_square"]) < n * UNIT**2
                and a["changes"] == a["proven"] + a["missed"] <= n - a["gaps"]
                and 0 < group["bytes"] <= 2048
                and len(bytes.fromhex(group["state"])) == 32,
                "bad count",
            )
        if archive:
            path = archive / (name + ".xz")
            raw = lzma.decompress(path.read_bytes())
            ensure(
                digest(path) == r["archive"]
                and hashlib.sha256(raw).hexdigest() == r["trace"]
                and len(raw) == ROW.size * sum(data.VALID),
                "different trace",
            )
        if cache:
            calc, block = simulate(inputs, name)
            ensure(calc == r and (not archive or block == path.read_bytes()), "failed masked replay")


def study(cache, out, reverse):
    out.mkdir(mode=0o700)
    seq = list(CYCLES)
    if reverse:
        seq.reverse()
    inputs = signals(cache)
    results = {}
    for mode in seq:
        report, raw = simulate(inputs, mode)
        (out / (mode + ".xz")).write_bytes(raw)
        results[mode] = report
        print(mode, report["totals"]["all"]["errors"], flush=True)
    doc = dict(
        schema=SCHEMA,
        sources=seal(),
        input=digest(cache / "input.json"),
        unit=UNIT,
        fields=list(FIELDS),
        methods=results,
        parity=parity(),
    )
    audit(doc, out)
    write(out / "report.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    study(a.cache, a.out, a.reverse)
