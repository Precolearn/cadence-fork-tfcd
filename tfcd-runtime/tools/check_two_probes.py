"""Check the two-probe records against raw donor rows and the frozen single-question control."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_disjoint import parse
from check_personal import unpack
from check_requery import observations, signal
from check_validity import ROOT, require, sha
from personal_eval import subjects

PLAN = "4a54eef809e140df2c0f174620f3bc46422999d59fd811df595040e2bc488adc"
PARENT = "3835407bbabc538308eb9268fb5e3bfb2bc082ab4556236386f4d4761703dcd8"
METHODS = [
    "C",
    "M",
    "L",
    "G",
    "Lr",
    "P",
    "B2",
    "M2",
    "B1",
    "M1",
    "any2",
    "D1",
    "D2",
    "D1_M",
    "D2_M",
    "oracle",
]
WORLDS = [
    "fixed",
    "whole",
    "same",
    "other",
    "return",
    "masked",
    "stale",
    "bad_first",
    "sender",
    "receiver",
    "bad_probe",
]
SAMPLE = np.random.default_rng(25122609).integers(0, 15, (10000, 15))


def recover(har, donor):
    groups = list(parse(har))
    results = {}
    with donor.open() as f:
        for line in f:
            r = json.loads(line)
            if r["variant"] != "dual64":
                continue
            actions, status, paid = [unpack(r[k], 680) for k in ("actions", "judgments", "queries")]
            tick = []
            for b in (0, 1):
                tick.append(
                    next(j for j in range(64) if paid[j] and bool(actions[j] == b) == bool(status[j]))
                )
            s, k, i = r["side"], r["rep"], r["i"]
            y = groups[s][1]
            rng = np.random.default_rng([25122594, k, i, s])
            by_class = [rng.choice(np.where(y == b)[0], size=340, replace=False) for b in (0, 1)]
            where = rng.permutation(np.concatenate(by_class))[tick]
            key = f"{1 - s}/{k}/{i}/" + r["world"]
            require(key not in results, "repeated donor")
            results[key] = dict(ticks=tick, rows=where.tolist(), answers=y[where].tolist())
    require(len(results) == 240, "provider count")
    return results


def decisions(q):
    n = len(q)
    views = np.zeros((2, 2, n), dtype=int)
    for b in (0, 1):
        times = np.arange(7 + 4 * b, n, 8)
        values = q[times].astype(int) ^ b
        for r in (0, 1):
            idx = np.arange(len(times)) if r == 0 else np.flatnonzero(values[1:] == values[:-1]) + 1
            known = np.searchsorted(times[idx] + 5, np.arange(n), side="right")
            views[r, b] = np.r_[0, values[idx]][known]
    return views


def expected_states(fixed, case):
    n = len(fixed)
    change = np.zeros((2, n), dtype=int)
    for t in range(n // 2, n):
        if case in ("whole", "receiver", "stale", "masked") or (case == "return" and t < 3 * n // 4):
            change[:, t] = 1
        elif case in ("same", "other"):
            change[int(fixed[1]) ^ int(case == "other"), t] = 1
    return change


def compare_arms(previous, current, history):
    c, m, local, g, h, p = previous

    def correct(v, r):
        flipped = np.where(v == 1, history[r, 1], history[r, 0])
        return v ^ flipped

    def retreat(v, r):
        return np.where(correct(v, r) == v, v, h)

    return np.stack(
        (
            c,
            m,
            local,
            g,
            h,
            p,
            retreat(c, 1),
            retreat(m, 1),
            retreat(c, 0),
            retreat(m, 0),
            np.where(np.max(history[1], axis=0) == 0, c, h),
            correct(c, 0),
            correct(c, 1),
            correct(m, 0),
            correct(m, 1),
            np.where(h == current, h, c),
        )
    )


def check_trial(record, key, past, case, old, anchors, truth, fixed, errors, cost, one, change):
    n = len(fixed)
    require(
        record[:9] == [*key, past, case, n, cost] and len(record) == 12 and cost == old["paid"],
        "identity",
    )
    require(np.array_equal(one, unpack(old["reply"], n)), "single recheck")
    base = unpack(old["actions"], 11 * n).reshape(11, n)[:6].astype(int)
    q = one.copy()
    if case == "bad_probe":
        q[7] ^= 1
        base[5] = np.where(signal(q) & (q[1] == base[0, 1]), base[4], base[0])
    for j, t in enumerate(range(7, n, 4)):
        original = anchors[j % 2]
        state = int(change[original, t])
        if case == "sender":
            state = int(t >= n // 2)
        if case in ("masked", "stale", "receiver"):
            state = 0
        q[t] = (
            original ^ state ^ int(sum(errors[t // 2].tolist()) > 2) ^ int(case == "bad_probe" and t == 7)
        )
    flags = decisions(q)
    outputs = compare_arms(base, truth, flags)
    for data, value in zip(record[9:], (q, flags, outputs), strict=True):
        require(np.array_equal(unpack(data, value.size), value.ravel()), "receipt, flag or decision")
    return flags, outputs


def score(group, p, world, y, state, flags, outputs, bill):
    n = len(y)
    first = n // 2
    last = 3 * n // 4 if world == "return" else n
    q = np.arange(7, n, 4)
    group.setdefault("audit", Counter()).update(
        streams=1,
        queries=n // 2,
        repeated=len(q),
        votes=bill,
        late=int(np.count_nonzero(q + 4 >= n - 1)),
        ticks=n,
        after=n - first,
    )
    for j, k in enumerate(("state1", "state2")):
        encoded = flags[j, 0] + 2 * flags[j, 1]
        goal = state[0] + state[1] * 2
        wrong = encoded != goal
        active = goal[first] != 0
        passed = bool(
            active and not encoded[first - 1] and not wrong[first : min(first + 24, last)].all()
        )
        cleared = bool(
            world == "return" and passed and not wrong[last - 1] and not wrong[last : last + 24].all()
        )
        group.setdefault(k, Counter()).update(
            flagged=int(np.count_nonzero(encoded)),
            misplaced=int(wrong.sum()),
            ever=int(np.any(encoded)),
            timely=int(passed),
            released=int(cleared),
        )
    good = outputs == y
    totals = good.sum(axis=1)
    after = totals - good[:, :first].sum(axis=1)
    group.setdefault("all", np.zeros(16, dtype=int))[:] += totals
    group.setdefault("post", np.zeros(16, dtype=int))[:] += after
    group.setdefault("by_person", {}).setdefault(p, np.zeros(17, dtype=int))[:] += np.r_[after, n - first]
    for tag, v, d in (("extra1", 8, 11), ("extra2", 6, 12)):
        better = good[d].astype(int) - good[v]
        require(not ((better != 0) & (outputs[0] != outputs[4])).any(), "counterfactual")
        group.setdefault(tag, Counter()).update(
            wins=int((better[first:] > 0).sum()), losses=int((better[first:] < 0).sum())
        )


def summarize(cell):
    ids = cell.pop("by_person")
    require(len(ids) == 15, "people")
    for k in ("post", "all"):
        cell[k] = cell[k].tolist()
    table = {}
    for j in (0, 3, 5, 7):
        ratios = [(ids[p][6] - ids[p][j]) / ids[p][-1] for p in sorted(ids)]
        ci = np.quantile(np.asarray(ratios)[SAMPLE].mean(1), [0.025, 0.975])
        table[METHODS[j]] = dict(
            net=cell["post"][6] - cell["post"][j],
            mean=round(float(np.mean(ratios)), 12),
            ci95=ci.round(12).tolist(),
        )
    cell["tests"] = table


def verdict(cells):
    verdicts = {}
    for name, first in cells.items():
        if not name.endswith("/fixed"):
            continue
        root = name.rsplit("/", 1)[0]
        other = [cells[root + "/" + w] for w in ("whole", "same", "other")]
        ok = first["tests"]["C"]["ci95"][0] > -0.02 and all(
            r["tests"][test]["ci95"][0] > 0 for r in other for test in ("P", "G")
        )
        more = (
            ok
            and first["tests"]["M2"]["ci95"][0] > -0.02
            and all(r["tests"]["M2"]["ci95"][0] > 0 for r in other)
        )
        results = dict(relative=ok, specific=more)
        for k in ("state1", "state2"):
            results[k] = first[k]["flagged"] * 100 <= first["audit"]["ticks"] and all(
                100 * r[k]["timely"] >= 98 * r["audit"]["streams"] for r in other
            )
        verdicts[root] = results
    return verdicts


def verify(har, donor, ledger, folder):
    report = json.loads((folder / "two-probes.json").read_bytes())
    path = folder / "events.jsonl.gz"
    base = ROOT / "research/evidence/requery.json"
    require(
        sha(base) == PARENT == report["parent"]
        and sha(ROOT / "research/TWO_PROBES_PROTOCOL.md") == PLAN == report["protocol"],
        "design",
    )
    origin = json.loads(base.read_bytes())
    require(
        origin["inputs"]["har"] == sha(har)
        and origin["inputs"]["donor"] == sha(donor)
        and sha(ledger) == origin["trace"],
        "source",
    )
    require(report["trace"] == sha(path) and report["methods"] == METHODS, "output")
    pairs = recover(har, donor)
    require(pairs == report["anchors"], "inputs to repeated questions")
    groups = {}
    streams = ticks = 0
    with ledger.open(encoding="ascii") as previous, gzip.open(path, "rt", encoding="ascii") as f:
        for key, _, fixed, frozen in subjects(har, donor):
            side, rep, i, p, order = key
            n = len(fixed)
            errors = (
                np.random.default_rng([25122606, p, rep, i]).uniform(size=n * 5).reshape(n, 5)[1::2]
                < 0.01
            )
            stored = {}
            for world in WORLDS:
                if world not in ("sender", "receiver", "bad_probe"):
                    for past in ("fixed", "reversing"):
                        row = json.loads(next(previous))
                        require(
                            row["past"] == past and row["case"] == world and key == tuple(row["key"]),
                            "previous records",
                        )
                        stored[world, past] = row
                old_case = {"receiver": "whole", "sender": "fixed", "bad_probe": "fixed"}.get(
                    world, world
                )
                truth, _, q, bill = observations(fixed, old_case, errors)
                change = expected_states(fixed, world)
                require(np.array_equal(fixed ^ change[fixed, np.arange(n)], truth), "goal")
                for past in ("fixed", "reversing"):
                    anchors = pairs[f"{side}/{rep}/{i}/{past}"]["answers"]
                    flags, outputs = check_trial(
                        json.loads(next(f)),
                        key,
                        past,
                        world,
                        stored[old_case, past],
                        anchors,
                        truth,
                        fixed,
                        errors,
                        bill,
                        q,
                        change,
                    )
                    require(
                        np.array_equal(outputs[0], frozen[past]["dual"])
                        and np.array_equal(outputs[1], frozen[past]["matched"]),
                        "provider",
                    )
                    score(
                        groups.setdefault(f"{order}/{side}/{past}/{world}", {}),
                        p,
                        world,
                        truth,
                        change,
                        flags,
                        outputs,
                        bill,
                    )
                    streams += 1
                    ticks += n
            if not streams % 26400:
                print("Checked", streams, ticks, flush=True)
        require(
            not previous.read()
            and not f.read()
            and streams == report["streams"] == 79200
            and ticks == report["ticks"] == 3590400,
            "coverage",
        )
    for k, cell in groups.items():
        summarize(cell)
        require(cell == report["groups"][k], "cell " + k)
    require(
        groups == report["groups"] and len(groups) == 88 and verdict(groups) == report["verdicts"],
        "summary",
    )
    print("Verified 240 donor pairs, all decisions and 88 cells")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "donor", "ledger", "folder"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    verify(args.har, args.donor, args.ledger, args.folder)
