"""Enumerate the reply tree by counts of verified wins, exposed wins and skipped checks."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from check_recipient import reconstruct
from check_settled_credit import archives, expand, verify_stage
from check_validity import ROOT, require, sha

PLAN = "bb77693b4931b2711f1e7cb016c9cf827e465c6c3411dda1aa24dd52ad0a4351"
PARENT = "e78cce1a84268b631ff6af7662dc007c7b9f37d85efb7fb22e26c96024d4ec9f"
STYLES = ("any", "actor", "donor", "am", "unanimous", "opposed", "withdraw", "never", "first")


def approved(key, style):
    a, m, k = [bool(key & (1 << j)) for j in range(3)]
    return dict(
        am=a and m,
        any=True,
        actor=a,
        donor=m,
        unanimous=a and m and k,
        opposed=a and m and not k,
        never=False,
        withdraw=a and m,
    )[style]


@lru_cache(maxsize=4096)
def branches(method, inputs):
    require(method in STYLES, "variant")
    if method == "first":
        return expand("first", tuple(y for _, y in inputs))

    def walk(i, confirmed, singles, borrowed, conflict, fault):
        floor = confirmed + singles - borrowed - 2 * int(singles > 0 and not conflict)
        require(floor >= 0, "negative balance")
        if i == len(inputs):
            yield ()
            return
        key, right = inputs[i]
        if floor >= 1 and approved(key, method):
            for seq in walk(i + 1, confirmed, singles, borrowed + 1, conflict, fault):
                yield ((int(method != "withdraw"), 0), *seq)
            return
        for vote in (right,) if fault else (right, not right):
            bad = fault or vote != right
            if vote and not (conflict or singles or floor):
                for confirm in (right,) if bad else (right, not right):
                    for seq in walk(
                        i + 1,
                        confirmed + int(confirm),
                        singles,
                        borrowed,
                        not confirm,
                        bad or confirm != right,
                    ):
                        yield ((int(confirm), 2), *seq)
            else:
                for seq in walk(i + 1, confirmed, singles + int(vote), borrowed, conflict, bad):
                    yield ((int(vote), 1), *seq)

    ways = list(walk(0, 0, 0, 0, False, False))
    require(len(ways) == 1 + sum(cost for _, cost in ways[0]), "missing possible reply")
    return ways


def collect(rows):
    output = verify_stage(rows, styles=STYLES, branches=branches)
    results = output["methods"]
    direct = results["am"]
    left, right = direct["return_direct"]
    reference = results["first"]["risk"]["single"]["votes"]
    field = direct["risk"]["single"]
    saved = reference - field["votes"]
    output.update(saved=saved, passed=field["passed"] and 10 * saved >= reference and left > right)
    return output


def check(old, mid, recent, last, fifth, sixth, seventh, har, archive, report):
    past, source = archives(old, mid, recent, last, fifth, sixth, har)
    original = ROOT / "research/evidence/settled-credit.json"
    require(sha(original) == PARENT and sha(ROOT / "research/BORROW_CREDIT_PROTOCOL.md") == PLAN, "study")
    seventh_trace = json.loads(original.read_bytes())["trace"]
    with gzip.open(seventh) as f:
        extra = f.read(19 * seventh_trace["events"] + 1)
    require(
        len(extra) == 19 * seventh_trace["events"]
        and hashlib.sha256(extra).hexdigest() == seventh_trace["disputes"],
        "seventh ledger",
    )
    with TemporaryDirectory() as tmp:
        raw, wire = reconstruct(Path(tmp), har, range(249, 297), origin=240)
    with gzip.open(archive) as f:
        require(f.read(len(raw) + 1) == raw, "new draws")
    groups = defaultdict(list)
    for index, (ledger, indices) in enumerate(
        zip([*past, extra, raw], [(0, 1), (2,), (3,), (4,), (5,), (6, 7), (8, 9), (10, 11)], strict=True)
    ):
        for j in range(0, len(ledger), 19):
            event = ledger[j : j + 19]
            require(len(event) == 19 and event[0] < 2, "entry")
            draw = event[2] + (240 if index == 7 else 0)
            slot = (draw - 9) // 24
            require(slot in indices and (index != 7 or 249 <= draw <= 296), "bank range")
            groups[event[0], slot].append(event)
    layouts = {}
    for arm, key in enumerate(("native", "dual64")):
        values = []
        for j in range(12):
            values.append(collect(groups[arm, j]))
            print("Checked", key, j, flush=True)
        layouts[key] = values
    passed = all(x["passed"] for g in layouts.values() for x in g[10:])
    trace = dict(
        selection=dict(
            protocol=PLAN, prior=PARENT, har=source, draws=[[249, 272], [273, 296]], origin=240
        ),
        wire=wire,
        events=len(raw) // 19,
        streams=30720,
        ticks=20889600,
        disputes=hashlib.sha256(raw).hexdigest(),
    )
    expected = dict(
        schema="tfcd.borrow-credit.v1",
        protocol=PLAN,
        prior=PARENT,
        trace=trace,
        layouts=layouts,
        passed=passed,
    )
    require(expected == json.loads(report.read_bytes()), "fees, gains or safety")
    print("Verified all twelve paired blocks with raw vote branches.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in (
        "old",
        "mid",
        "recent",
        "last",
        "fifth",
        "sixth",
        "seventh",
        "har",
        "archive",
        "report",
    ):
        p.add_argument(field, type=Path)
    check(**vars(p.parse_args()))
