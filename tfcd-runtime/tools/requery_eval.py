"""Equal-cost test of old-input rechecks. Neither frozen provider nor the local learners see a cut."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_personal import examples, unpack
from check_substitution import retrieve, route
from check_validity import ROOT, require, sha
from personal_eval import ballot
from quorum_eval import pack

PLAN = "ddea660deddff8c67f5723cd98fbe28d100e8f0afaf3d80517854d438c75cd58"
PARENT = "bc23ffcc4c1c1a460cf2193c2f636b0482274f6b1e22992d66bbb6c841d06b37"
PROTOCOL = ROOT / "research/REQUERY_PROTOCOL.md"
SOURCE = ROOT / "research/evidence/personal.json"
CASES = ("fixed", "whole", "same", "other", "return", "masked", "stale", "bad_first")
METHODS = ("C", "M", "L", "G", "Lr", "P", "M_back", "any_back", "scope", "flip_C", "flip_M")
PERIODS = ("all", "post", "changed", "unchanged", "matched", "unmatched")
# subject indices, never timesteps, are resampled
RESAMPLE = np.random.default_rng(25122609).integers(0, 15, (10000, 15))


def sources(har, donor, personal):
    require(sha(PROTOCOL) == PLAN and sha(SOURCE) == PARENT, "unregistered inputs")
    original = json.loads(SOURCE.read_bytes())
    parent = ROOT / "research/evidence/disjoint.json"
    require(sha(parent) == original["source"] and sha(personal) == original["trace"], "personal lineage")
    prior = json.loads(parent.read_bytes())
    require(sha(har) == prior["har"] and sha(donor) == prior["trace"], "data lineage")
    return dict(har=prior["har"], donor=prior["trace"], personal=original["trace"])


def questions(n):
    i = np.arange(n)
    paid = i % 2 == 1
    repeats = (i >= 7) & (i % 4 == 3)
    return paid, repeats


def simulation(fixed, case, noise):
    n = len(fixed)
    paid, repeats = questions(n)
    i = np.arange(n)
    phase = i >= n // 2
    if case == "return":
        phase &= i < 3 * n // 4
    if case in ("fixed", "bad_first"):
        phase[:] = False
    same = fixed == fixed[1]
    change = phase & (same if case == "same" else ~same if case == "other" else True)
    target = fixed ^ change
    old_now = fixed[1] ^ (phase & (case != "other"))
    current = fixed if case == "masked" else target
    original = np.full(n, fixed[1]) if case in ("masked", "stale") else old_now
    mask, usual, bill = ballot(current, noise)
    other, reply, cost = ballot(np.where(repeats, original, current), noise)
    if case == "bad_first":
        usual[1] ^= 1
        reply[1] ^= 1
    require(np.array_equal(mask, paid) and np.array_equal(other, paid) and bill == cost, "charges")
    require(np.array_equal(usual[~repeats], reply[~repeats]), "unmatched ordinary reports")
    return target, usual, reply, bill


def monitor(reply):
    """Only delivered reports are examined. Step one can first be read at step six."""
    _, repeats = questions(len(reply))
    initial = None
    previous = None
    alert = False
    flags = np.zeros(len(reply), dtype=bool)
    for t in range(len(reply)):
        j = t - 5
        if j == 1:
            initial = reply[j]
        if j >= 0 and repeats[j]:
            if previous == reply[j]:
                alert = reply[j] != initial
            previous = reply[j]
        flags[t] = alert
    return flags


def neighbors(x, mask, answers):
    # Unavailable distances use positive infinity, including in integer fixtures.
    x = np.asarray(x, dtype=float)
    long = retrieve(x, mask, answers, 4, 64, False)
    short = retrieve(x, mask, answers, 4, 16, False)
    return route(short, long, mask, answers, 4)


def strategies(c, m, local, limited, usual, reply, flags):
    n = len(c)
    t = np.arange(n)
    paid, _ = questions(n)
    recent = np.where(t < 14, c, route(c, local, paid, usual, 4))
    # Do not access either provider's first answer until its check has arrived.
    valid = flags & (t >= 6)
    back = np.zeros(n, dtype=bool)
    peer = back.copy()
    scope = back.copy()
    if valid.any():
        back[valid] = c[1] == reply[1]
        peer[valid] = m[1] == reply[1]
        scope[valid] = back[valid] & (c[valid] == c[1])
    actions = np.stack(
        (
            c,
            m,
            local,
            recent,
            limited,
            np.where(back, limited, c),
            np.where(peer, limited, m),
            np.where(valid, limited, c),
            np.where(scope, limited, c),
            c ^ valid,
            m ^ valid,
        )
    )
    return actions, back


def check_prior(f, key, past, case, answers, actions, bill):
    item = json.loads(next(f))
    n = len(answers)
    original = {"fixed": "fixed", "whole": "reversing", "masked": "masked"}[case]
    require(
        (tuple(item["key"]), item["past"], item["world"], item["steps"], item["votes"])
        == (key, past, original, n, bill),
        "prior identity",
    )
    require(np.array_equal(unpack(item["answers"], n), answers), "prior answers")
    issued = unpack(item["decisions"], 11 * n).reshape(11, n)
    require(np.array_equal(issued[[3, 4, 2, 7]], actions[:4]), "prior output")


def summarize(row, person, fixed, y, reply, charge, flags, actions, back):
    n = len(y)
    t = np.arange(n)
    cut = n // 2
    end = 3 * n // 4 if row["case"] == "return" else n
    post = t >= cut
    change = y != fixed
    known = reply[1] == actions[0, 1]
    keep = np.stack(
        (np.ones(n, dtype=bool), post, change, post & ~change, post & known, post & (not known))
    )
    hits = actions == y
    moved = actions != actions[0]
    score = np.stack((hits, moved, hits & moved)).astype(np.int64) @ keep.T.astype(np.int64)
    require(np.array_equal(score[0] - score[0, 0], 2 * score[2] - score[1]), "gain identity")
    row.setdefault("n", np.zeros(len(PERIODS), dtype=int))[:] += keep.sum(axis=1)
    row.setdefault("score", np.zeros_like(score))[:] += score
    row.setdefault("people", {}).setdefault(person, np.zeros(len(METHODS) + 1, dtype=int))[:] += np.r_[
        n - cut, score[0, :, 1]
    ]
    first = np.flatnonzero(flags[cut:end])
    timely = bool(not flags[cut - 1] and len(first) and first[0] < 24)
    cleared = bool(end < n and timely and flags[end - 1] and not np.all(flags[end : end + 24]))
    active = post & back
    true_c = hits[0]
    true_l = hits[4]
    row.setdefault("audit", Counter()).update(
        streams=1,
        queries=n // 2,
        repeated=int(questions(n)[1].sum()),
        votes=charge,
        matched=int(known),
        changed_stream=int(change.any()),
        flagged=int(flags.sum()),
        any_flag=int(flags.any()),
        already=int(flags[cut - 1]),
        timely=int(timely),
        released=int(cleared),
        with_change=int(timely and change.any()),
        assigned=int(active.sum()),
        both_correct=int((active & true_c & true_l).sum()),
        both_wrong=int((active & ~true_c & ~true_l).sum()),
        local_only=int((active & ~true_c & true_l).sum()),
        donor_only=int((active & true_c & ~true_l).sum()),
    )
    if timely:
        row.setdefault("delays", Counter()).update([str(int(first[0]) + 1)])


def finalize(group):
    ids = group.pop("people")
    people = np.stack([ids[p] for p in sorted(ids)])
    counts = group.pop("n")
    sums = group.pop("score")
    stats = group["audit"]
    require(len(ids) == 15 and stats["streams"] == 900 and counts[0] == 40800, "coverage")
    require(np.array_equal(people.sum(axis=0), np.r_[counts[1], sums[0, :, 1]]), "people counts")
    require(
        stats["assigned"]
        == sum(stats[x] for x in ("both_correct", "both_wrong", "local_only", "donor_only"))
        and stats["local_only"] - stats["donor_only"] == sums[0, 5, 1] - sums[0, 0, 1],
        "post fallback",
    )
    group["periods"] = {
        tag: dict(
            n=int(counts[j]),
            **{
                label: values[:, j].tolist()
                for label, values in zip(("hits", "changes", "wins"), sums, strict=True)
            },
        )
        for j, tag in enumerate(PERIODS)
    }
    intervals = {}
    for left, right in (("P", "C"), ("P", "G"), ("P", "M_back"), ("P", "L"), ("Lr", "L")):
        delta = people[:, 1 + METHODS.index(left)] - people[:, 1 + METHODS.index(right)]
        ratios = delta / people[:, 0]
        ci = np.quantile(ratios[RESAMPLE].mean(axis=1), [0.025, 0.975])
        intervals[left + "-" + right] = dict(
            net=int(delta.sum()), mean=round(float(ratios.mean()), 12), ci95=ci.round(12).tolist()
        )
    group["tests"] = intervals
    group.setdefault("delays", {})


def results(groups):
    flags = {}
    for key, fixed in groups.items():
        if not key.endswith("/fixed"):
            continue
        prefix = key.rsplit("/", 1)[0]
        whole = groups[prefix + "/whole"]
        test = fixed["tests"]
        other = whole["tests"]
        relative = (
            test["P-C"]["ci95"][0] > -0.02 and min(other["P-C"]["ci95"][0], other["P-G"]["ci95"][0]) > 0
        )
        flags[prefix] = dict(
            monitor=100 * fixed["audit"]["flagged"] <= fixed["periods"]["all"]["n"]
            and 100 * whole["audit"]["timely"] >= 98 * whole["audit"]["streams"],
            relative=relative,
            specific=relative
            and test["P-M_back"]["ci95"][0] > -0.02
            and other["P-M_back"]["ci95"][0] > 0,
        )
    require(len(flags) == 8, "design cells")
    return flags


def evaluate(har, donor, personal, folder):
    origin = sources(har, donor, personal)
    folder.mkdir(parents=True, exist_ok=False)
    ledger = folder / "events.jsonl"
    groups = {}
    runs = ticks = 0
    with (
        personal.open(encoding="ascii") as prior,
        ledger.open("x", encoding="ascii", newline="\n") as stream,
    ):
        for key, fixed, frozen, x in examples(har, donor):
            side, rep, index, p, order = key
            n = len(fixed)
            require(n >= 16 and p % 2 == side, "subject")
            noise = np.random.default_rng([25122606, p, rep, index]).random((n, 5))
            paid, repeats = questions(n)
            anchors = {}
            baselines = {}
            for case in CASES:
                y, usual, reply, charge = simulation(fixed, case, noise)
                flags = monitor(reply)
                local = neighbors(x, paid, usual)
                limited = neighbors(x, paid & ~repeats, reply)
                if case in ("same", "masked", "other", "stale"):
                    base = "whole" if case == "same" else "fixed"
                    old, seen = anchors[base]
                    require(
                        np.array_equal(old, flags) and np.array_equal(seen[repeats], reply[repeats]),
                        "unobservable difference",
                    )
                if case in ("fixed", "whole"):
                    anchors[case] = flags, reply
                for past, (c, m) in frozen.items():
                    actions, back = strategies(c, m, local, limited, usual, reply, flags)
                    if case in ("fixed", "whole", "masked"):
                        check_prior(prior, key, past, case, usual, actions, charge)
                    if case == "fixed":
                        baselines[past] = actions, usual, reply, charge
                    orig, earlier, baseline, cost = baselines[past]
                    require(charge == cost, "unmatched votes")
                    diff = np.flatnonzero((usual != earlier) | (reply != baseline))
                    until = int(diff[0]) + 5 if len(diff) else n
                    require(
                        np.array_equal(orig[:, :until], actions[:, :until])
                        and (case != "masked" or not diff.size),
                        "lookahead",
                    )
                    cell = groups.setdefault(f"{order}/{side}/{past}/{case}", dict(case=case))
                    summarize(cell, p, fixed, y, reply, charge, flags, actions, back)
                    record = dict(
                        key=key,
                        past=past,
                        case=case,
                        n=n,
                        paid=charge,
                        usual=pack(usual),
                        reply=pack(reply),
                        flags=pack(flags),
                        back=pack(back),
                        actions=pack(actions),
                    )
                    print(json.dumps(record, sort_keys=True, separators=(",", ":")), file=stream)
                    ticks += n
                    runs += 1
            if runs % 9600 == 0:
                print("Rechecked", runs, ticks, flush=True)
        require(not prior.read() and runs == 57600 and ticks == 2611200 and len(groups) == 64, "coverage")
    for row in groups.values():
        finalize(row)
    verdicts = results(groups)
    require(origin == sources(har, donor, personal), "inputs changed")
    report = dict(
        protocol=PLAN,
        source=PARENT,
        inputs=origin,
        trace=sha(ledger),
        streams=runs,
        ticks=ticks,
        methods=list(METHODS),
        groups=groups,
        verdicts=verdicts,
    )
    with (folder / "requery.json").open("x", encoding="ascii", newline="\n") as f:
        print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
    print(
        "Cells passed out of eight",
        {k: sum(int(v[k]) for v in verdicts.values()) for k in ("monitor", "relative", "specific")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "donor", "personal", "folder"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    evaluate(args.har, args.donor, args.personal, args.folder)
