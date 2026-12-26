"""Independently reconstruct all corruptions from prefix ranks and a return-time queue."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from check_first_risk import blocks, individuals
from check_validity import ROOT, require, sha

LIMITS = {
    "first": 1,
    "line": 1,
    "safe": 1,
    "two": 2,
    "review": 1,
    "positive": 1,
    "pre": 0,
    "mixed": 1,
    "pair": 0,
    "naive": 0,
}


def rebuild(n, y, opts):
    """One bad report contributes +/- one to each of the available mistake counts."""
    errors = [y ^ model for model in opts]
    keys = [tuple(-1 if e >> i & 1 else 1 for e in errors) for i in range(n)]
    variants = [0] * (n + 1)
    for t in range(20, n):
        mask = (1 << (t - 4)) - 1
        base = [(e & mask).bit_count() for e in errors]

        def choose(values, opts=opts, t=t):
            best = min(values)
            return (opts[0 if best + 2 >= values[0] else values.index(best)] >> t & 1) << (t - 20)

        original = choose(base)
        variants[0] |= original
        altered = {}
        for j, key in enumerate(keys):
            if j >= t - 4:
                value = original
            else:
                if key not in altered:
                    altered[key] = choose([a + b for a, b in zip(base, key, strict=True)])
                value = altered[key]
            variants[j + 1] |= value
    return variants


def replay(n, offer, truth, reported, rule):
    """Words identify steps where H loses, or where the alternate disagrees."""
    trusted = rule in ("first", "line", "naive")
    allowance = LIMITS[rule]
    queries = changed = after = unverified = 0
    score = lowest = 0
    held = False
    start = offer & -offer
    for t in range(n):
        bit = 1 << t
        j = bit >> 5
        if j & (queries | unverified):
            if j & queries:
                if j & (truth ^ reported):
                    trusted = True
                    allowance += 2 * held
                    held = False
            elif j == start and (rule == "review" or (rule == "positive" and j & reported)):
                after = j
                allowance += 2 * bool(truth & j)
                trusted = bool((truth ^ reported) & j)
            elif j & reported:
                if rule == "first" and j == start:
                    allowance += 1
                elif trusted or held:
                    allowance += 2
                else:
                    held = True
        if not bit & offer:
            continue
        if (bit == start and rule in ("mixed", "naive", "pre")) or (
            rule == "pair" and not allowance and queries.bit_count() < 2
        ):
            queries |= bit
            if truth & bit:
                changed |= bit
                score += 1
                allowance += 1
        elif allowance > 0:
            changed |= bit
            score += 1 if truth & bit else -1
            lowest = min(score, lowest)
            unverified |= bit
            allowance -= 1
    require(score == (changed & truth).bit_count() - (changed & ~truth).bit_count(), "true score")
    return changed, queries, after, lowest, score


def item(i, who, n, y, opts, k, mark):
    offered = rebuild(n, y, opts)
    total = n - 20
    fallback = opts[1] >> 20
    lost = (y >> 20) ^ fallback
    home = total - lost.bit_count()
    mark.update(bytes([i, who, total]))

    def add(bits):
        mark.update(bits.to_bytes((total + 7) // 8, "little"))

    values = Counter(size=total, home=home, knn48=total - ((k ^ y) >> 20).bit_count(), cases=n + 1)
    data = {r: [] for r in LIMITS}
    for j, c in enumerate(offered, start=-1):
        values["changed"] += c != offered[0]
        values["altered"] += (c ^ offered[0]).bit_count()
        reply = lost if j < 20 else lost ^ (1 << (j - 20))
        add(c)
        for name in LIMITS:
            action, pre, post, floor, gain = replay(total, c ^ fallback, lost, reply, name)
            for bits in (action, pre, post):
                add(bits)
            data[name].append(
                (home + gain, floor, pre.bit_count() + post.bit_count(), action.bit_count(), action)
            )
    output = {}
    examples = {}
    for name, rows in data.items():
        scores, floors, asks, changes, tape = zip(*rows, strict=True)
        clean = scores[0]
        worst = min(scores)
        least = min(floors)
        unused = min((s, j - 1) for j, s in enumerate(scores) if j <= 20 or not (tape[0] >> (j - 21)) & 1)
        if name in ("safe", "first") and clean > unused[0]:
            if name == "safe":
                pos = next(
                    j
                    for j, s in enumerate(scores)
                    if s < clean and (j <= 20 or not (tape[0] >> (j - 21)) & 1)
                )
                examples[name] = [i, who, pos - 1, clean, scores[pos]]
            else:
                examples[name] = [i, who, unused[1], clean, unused[0]]
        output[name] = [
            clean,
            worst,
            int(least < 0),
            int(least < -LIMITS[name]),
            least,
            asks[0],
            max(asks),
            changes[0],
            min(changes),
            clean - worst,
            clean - unused[0],
        ]
    return output, values, examples


def panel(group, paired, model):
    buckets = {}
    signs = {}
    for key, i, who, n, y, opts, k in individuals(group, paired, model):
        if key not in ("full/draw", "full/file"):
            continue
        name = model + "/" + key.split("/")[1]
        if name not in buckets:
            signs[name] = hashlib.sha256()
            buckets[name] = dict(methods={r: [0] * 11 for r in LIMITS}, info=Counter(), examples={})
        results, info, examples = item(i, who, n, y, opts, k, signs[name])
        current = buckets[name]
        current["info"].update(info)
        for label, record in examples.items():
            old = current["examples"].get(label)
            if not old or old[3] - old[4] < record[3] - record[4]:
                current["examples"][label] = record
        for method, record in results.items():
            prev = current["methods"][method]
            merged = [a + b for a, b in zip(prev, record, strict=True)]
            merged[4] = min(prev[4], record[4])
            merged[9:] = [max(a, b) for a, b in zip(prev[9:], record[9:], strict=True)]
            current["methods"][method] = merged
    for name, row in buckets.items():
        row["trace"] = signs[name].hexdigest()
    return buckets


def verify(har, folder, path):
    got = json.loads(path.read_bytes())
    checked = {}
    for title, group, paired in blocks(har, folder):
        data = panel(group, paired, "native") | panel(group, paired, "dual64")
        require(got["cells"][title] == data, title)
        checked[title] = data
        print(title, flush=True)
    require(
        got
        == dict(
            schema="tfcd.false-return.v1",
            protocol=sha(ROOT / "research/FALSE_RETURN_PROTOCOL.md"),
            parent=sha(ROOT / "research/evidence/first-risk.json"),
            har=sha(har),
            ledger=sha(folder / "contexts.gz"),
            primary="safe",
            fields=[
                "clean",
                "worst",
                "below",
                "beyond",
                "floor",
                "clean_checks",
                "max_checks",
                "clean_changes",
                "min_changes",
                "max_drop",
                "unused_drop",
            ],
            allowances=LIMITS,
            cells=checked,
        ),
        "ledger",
    )
    print(
        "Verified every flipped ordinary report, selected proposal, issued action, prior and retrospective check."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "path"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    verify(args.har, args.folder, args.path)
