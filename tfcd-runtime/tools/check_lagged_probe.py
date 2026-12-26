"""Check the delay experiment by building pairs of physical change histories."""

import argparse
import hashlib
import json
from functools import cache
from itertools import combinations, product
from pathlib import Path

from check_validity import ROOT, require, sha

PLAN = "92dace97965f092f0bf7b9a584497f84409d00c18fde0d537411df5f9d8ca445"
PARENT = "78cb2b99f13aaa39946c09ba837c3fbf3c8b3e8134dfa236ba983f9364e8d891"


def modes(n, lag, tag, begin):
    # An earlier onset may already have changed one or both reference answers.
    for bits in (1, 2, 3):
        for u, v in product(range(lag + 1), repeat=2):
            if tag == "same" and u != v:
                continue
            seq = tuple(
                (bits & 1 if i - u >= begin else 0) + (bits & 2 if i - v >= begin else 0)
                for i in range(n)
            )
            yield bits, seq


@cache
def models(n, lag, tag):
    actual = set(modes(n, lag, tag, 0))
    possible = {(0, (0,) * n)}
    if tag != "alarm":
        for shift in range(-lag, n + 1):
            possible.update(modes(n, lag, tag, shift))
    return actual, possible


@cache
def needed(n, lag, tag):
    true, others = models(n, lag, tag)
    # Removing a coordinatewise superset cannot lower the minimum distance.
    patterns = {
        tuple(x ^ y for x, y in zip(a, b, strict=True)) for i, a in true for j, b in others if i != j
    }
    minimal = []
    for row in sorted(patterns, key=lambda v: sum(x.bit_count() for x in v)):
        if all(any(x & ~y for x, y in zip(p, row, strict=True)) for p in minimal):
            minimal.append(row)
    return minimal


def gap(word, lag, tag):
    return min(
        len(word) - sum((x & y) == 0 for x, y in zip(word, v, strict=True))
        for v in needed(len(word), lag, tag)
    )


def check_collision(data, word, lag, tag):
    a, b = models(len(word), lag, tag)
    u, v = tuple(data["single"]), tuple(data["other"])
    require(any(i != j for i, w in a if u == w for j, z in b if v == z), "same class or impossible")
    got = data["received"]
    require(
        data["asked"] == list(word)
        and len(got) == len(word)
        and all(y & ~x == 0 for x, y in zip(word, got, strict=True)),
        "unasked",
    )
    for seq in (u, v):
        require(sum((m & x) != r for m, x, r in zip(word, seq, got, strict=True)) <= 1, "fault budget")
    require(set(data) == {"asked", "single", "other", "received"}, "fields")


def warm():
    for old in range(4):
        # Any different old code already contradicts three fully observed clocks.
        for alt in range(4):
            if alt != old:
                require(sum((old ^ alt) & m != 0 for m in [1, 2] * 3) >= 3, "initial separation")
        for fault in range(-1, 4):
            first = [((old >> bit) & 1) ^ (i == fault) for i, bit in enumerate((0, 0, 1, 1))]
            diff = [b for b in (0, 1) if first[2 * b] != first[2 * b + 1]]
            if diff:
                require(len(diff) == 1 and fault // 2 == diff[0], "one fault exhausted")
                first[2 * diff[0]] = (old >> diff[0]) & 1
            require(first[0] + 2 * first[2] == old, "wrong starting pattern")


def order_count():
    # The 23 missing queries of one zone are 4 apart. Subtract its minimum gaps.
    skips = [{v + 3 * i for i, v in enumerate(choice)} for choice in combinations(range(25), 23)]
    return len(skips), sum(a.isdisjoint(b) for a in skips for b in skips)


def check_window(data, tag, lag):
    all_words = list(product(range(4), repeat=5))
    ok = [w for w in all_words if gap(w, lag, tag) > 2]
    stamp = hashlib.sha256(bytes(x for w in ok for x in w)).hexdigest()
    answer = dict(count=len(ok), stamp=stamp, distance=gap((3,) * 5, lag, tag), best=None)
    for w in all_words:
        tail = w[lag:]
        if tag == "alarm":
            usable = min(sum(bool(x & m) for x in tail) for m in (1, 2)) >= 3
        elif tag == "same":
            usable = tail.count(3) >= 3
        else:
            usable = lag == 1 and tail.count(3) == 4
        require((w in ok) == usable, "structural rule")
    if ok:
        together, apart = order_count()
        if lag == 2:
            best = [186, 90, 1]
        elif tag == "same":
            best = [142, 68, together]
        elif tag == "apart":
            best = [188, 91, 1]
        else:
            best = [142, 45, apart]
        word = tuple(map(int, data["word"]))
        require(len(word) == 92 and all(word[i : i + 5] in ok for i in range(88)), "timing")
        require([98 - word.count(0) + word.count(3), word.count(3)] == best[:2], "price")
        require(all(gap(w, lag, tag) >= 1 for w in ((1, 2, 1, 2, 1), (2, 1, 2, 1, 2))), "dispute")
        answer.update(word=data["word"], best=best, adaptive_start=[best[0] - 2, best[1]])
    else:
        check_collision(data["overlap"], (3,) * 5, lag, tag)
        answer.update(overlap=data["overlap"])
    require(data == answer, "eight-step summary")


def check_deadline(data, lag, tag):
    width = 3 + lag * (2 if tag == "apart" else 1)
    check_collision(data["earlier"], [3] * (width - 1), lag, tag)
    seq = [0] * lag + [3] * (87 + width - lag)
    require(
        all(
            gap(seq[k : k + width], lag, tag) >= 3 and gap(seq[k : k + lag + 3], lag, "alarm") >= 3
            for k in range(88)
        ),
        "simultaneous deadlines",
    )
    n = len(seq) - lag
    # Rebuild the earliest affected onset by testing all possible omissions in each window.
    bad = {}
    for k in range(88):
        w = seq[k : k + width]
        for pos in range(width):
            for b in (1, 2):
                if not w[pos] & b:
                    continue
                v = w.copy()
                v[pos] ^= b
                if gap(v, lag, tag) < 3:
                    bad.setdefault((k + pos, b), k)
    require(len(bad) == 2 * n, "redundant question")
    digest = hashlib.sha256(bytes(bad[i] for i in sorted(bad))).hexdigest()
    seq[lag] = 2
    check_collision(data["first"], seq[:width], lag, tag)
    require(
        data
        == dict(
            deadline=width + 3,
            cost=[2 * n + 6, n],
            blocked=len(bad),
            cuts=digest,
            earlier=data["earlier"],
            first=data["first"],
        ),
        "deadline summary",
    )


def verify(report):
    base = ROOT / "research"
    require(
        sha(base / "LAGGED_PROBE_PROTOCOL.md") == PLAN
        and sha(base / "evidence/probe-timing.json") == PARENT,
        "inputs",
    )
    j = json.loads(report.read_bytes())
    warm()
    required = set()
    for tag in ("alarm", "same", "apart"):
        for lag in range(5):
            name = f"{tag}-{lag}"
            required.add(name)
            check_deadline(j["tight"][name], lag, tag)
            if 0 < lag < 4:
                check_window(j["windows"][name], tag, lag)
    check_collision(j["missing"], [0, 2, 3, 3, 3], 1, "apart")
    require(
        required == set(j["tight"])
        and len(j["windows"]) == 9
        and j
        == dict(
            schema="tfcd.lagged-probe.v1",
            parent=PARENT,
            protocol=PLAN,
            windows=j["windows"],
            tight=j["tight"],
            missing=j["missing"],
        ),
        "report",
    )
    print("Verified all window rules, 15 deadline bounds, alarm timing, deletion witnesses and warm-up.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    verify(p.parse_args().report)
