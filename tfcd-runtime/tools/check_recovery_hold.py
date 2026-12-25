"""Independent bit-word replay for the endpoint and continuous recovery checks."""

import argparse
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

DESIGN = "2a178b113b2277f105d5f637c732dcdf76bfaab825ddcf9de6c81b9a0009df06"
PREVIOUS = "fe0705964bb8a4e15f4b083a7ec63ce778a74256859af865f7801690aad46fc1"
NAMES = ["prior", "no_hit", "end42", "end62", "dip42", "dip62", "new_end42"]
MASK = (1 << 20) - 1


@lru_cache(maxsize=8192)
def status(errors):
    """LSB first. A window fails exactly when a second error is present."""
    prior = (errors & MASK).bit_count() >= 2
    first = 0
    dip = early = False
    for stop in range(20, 63):
        misses = (errors >> stop) & MASK
        bad = bool(misses & (misses - 1))
        if first and bad:
            dip = True
            if stop <= 42:
                early = True
        if stop <= 42 and not first and not bad:
            first = stop
        if stop == 42:
            end = bad
    return first, (prior, not first, end, bad, early, dip)


def leaks(asked, wrong):
    require(asked.bit_count() >= 85, "check count")
    recent = 0
    out = []
    while asked:
        low = asked & (-asked)
        asked -= low
        if low & wrong:
            if not recent:
                out.append(low.bit_length() - 1)
            recent = 3
        elif recent:
            recent -= 1
    return out


def take(stream, hasher):
    row = stream.read(255)
    require(len(row) == 255, "short record")
    hasher.update(row)
    return int.from_bytes(row[:85], "little"), int.from_bytes(row[85:170], "little")


def audit(f, h, bases):
    first = [[0] * 43 for _ in range(2)]
    fails = [[0] * 7 for _ in range(2)]
    again = [[0] * 7 for _ in range(2)]
    groups = [[set() for _ in NAMES] for _ in range(2)]
    examples = [{}, {}]
    for i, seed in enumerate(bases):
        for n in range(4096):
            cuts = [160 + n // 512, 296 + n // 64 % 8, 416 + n // 8 % 8, 560 + n % 8]
            y = seed ^ ((1 << cuts[1]) - (1 << cuts[0])) ^ ((1 << cuts[3]) - (1 << cuts[2]))
            clean, asked = take(f, h)
            before = []
            for b, site in enumerate([-1, *leaks(asked, clean ^ y)]):
                kind = int(b != 0)
                wrong = (take(f, h)[0] if b else clean) ^ y
                for j, t in enumerate(cuts):
                    hit, bits = status((wrong >> (t - 20)) & ((1 << 82) - 1))
                    first[kind][hit] += 1
                    if not b:
                        before.append(bits[2])
                    for col, failed in enumerate((*bits, bits[2] and not before[j])):
                        if failed:
                            groups[kind][col].add(n)
                            fails[kind][col] += 1
                            again[kind][col] += bits[0]
                            examples[kind].setdefault(NAMES[col], [200 + i, n, b, j, site, hit])
    out = {}
    for k, label in enumerate(["clean", "exposed"]):
        out[label] = dict(
            switches=sum(first[k]),
            first=first[k],
            failures=fails[k],
            when_prior_failed=again[k],
            cases=list(map(len, groups[k])),
            examples=examples[k],
        )
    out["joint_cases"] = [len(a | b) for a, b in zip(*groups, strict=True)]
    return out


def verify(paths, report):
    folder = ROOT / "research"
    older = folder / "evidence/independent-cuts.json"
    require(sha(folder / "RECOVERY_HOLD_PROTOCOL.md") == DESIGN and sha(older) == PREVIOUS, "protocol")
    references = json.loads(older.read_text())["layouts"]
    _, x, _ = fixture()
    bases = [sum(1 << j for j, row in enumerate(person) if row[1] > row[0]) for person in x]
    all_data = {}
    count = 0
    for name, file in zip(["native", "dual64"], paths, strict=True):
        results = {}
        h = hashlib.sha256()
        with gzip.open(file, "rb") as f:
            for phase in ["0", "3", "7"]:
                part = audit(f, h, bases)
                ref = references[name]["phases"][phase]["totals"]
                require(
                    part["clean"]["switches"] == 327680 and part["exposed"]["switches"] == ref[2] * 4,
                    "count",
                )
                last = max(
                    i for key in ("clean", "exposed") for i, v in enumerate(part[key]["first"]) if v
                )
                require(last == ref[7], "earliest success")
                count += 327680 + part["exposed"]["switches"]
                results[phase] = part
                print(name, phase, count, flush=True)
            require(not f.read(1) and h.hexdigest() == references[name]["trace"], "source record")
        all_data[name] = dict(trace=h.hexdigest(), phases=results)
    require(
        json.loads(report.read_text())
        == dict(
            schema="tfcd.recovery-hold.v1",
            protocol=DESIGN,
            parent=PREVIOUS,
            fields=NAMES,
            layouts=all_data,
        ),
        "endpoint counts",
    )
    print("Rechecked", count, "switches through step 62.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs=2, type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    verify(args.paths, args.report)
