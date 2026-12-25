"""Independently reconstruct origin multiplicities, cold-start queries and late native outcomes."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import har_eval
import numpy as np
from check_paired import FULL, datasets, review, verify_group
from check_quorum import uniforms
from check_spacing import confirm
from check_validity import ROOT, require, sha

LOCK = "d8ddb9fd864710838ca7c8c5b88097648307b73983918e47b48cce3460aac142"
PANELS = (
    "independent",
    "common10",
    "common20",
    "common25",
    "common50",
    "common80",
    "common100",
    "pairs",
    "triple",
    "stale_three",
    "stale_one",
)
WHO = "dual64"
BASE = "founders/reversing/dual64/own"


def plan(kind, rep, i, *, world):
    key = [25122574, rep, i]
    _, a = uniforms(*key)
    phase = int(np.random.default_rng([*key, 1]).integers(4))
    ticks = {t for t in range(680) if t < 64 or t % 4 == phase}
    require(len(ticks) == 218, "query count")
    gates = np.random.default_rng([*key, 3]).uniform(size=680)
    positions = np.random.default_rng([*key, 4]).uniform(size=3400).reshape(680, 5)
    frequency = float(kind.removeprefix("common")) / 100 if kind.startswith("common") else 0
    provenance = {"pairs": "AABBC", "triple": "AAABC", "stale_three": "AAABC"}.get(kind, "ABCDE")
    matrix = []
    for j, ordering in enumerate(positions):
        shifted = world == "reversing" and (160 <= j < 300 or 420 <= j < 560)
        bad_pose = kind in ("stale_three", "stale_one") and shifted
        source = "AAAAA" if gates[j] < frequency else provenance
        values = [bool(a[j, ord(name) - 65] < 0.01) ^ (name == "A" and bad_pose) for name in source]
        matrix.append([0.0 if values[t] else 1.0 for t in sorted(range(5), key=ordering.__getitem__)])
    return ticks, np.asarray(matrix), 2


def compare_groups(schemes, result):
    def founders(k):
        return schemes[k]["cells"][BASE]["totals"]

    def budget(k):
        for name, v in schemes[k]["cells"].items():
            if name.endswith("/dual64/own"):
                limit = schemes["independent"]["cells"][name]["totals"]["votes"] * 6 // 5
                if v["totals"]["votes"] > limit:
                    return False
        return True

    a, b = founders("pairs"), founders("common20")
    gates = dict(
        independent=schemes["independent"]["passed"][WHO],
        pairs=schemes["pairs"]["passed"][WHO],
        lower_error=a["wrong"] / a["queries"] < b["wrong"] / b["queries"],
        budget=budget("pairs"),
    )
    stale = dict(
        result=schemes["stale_one"]["passed"][WHO],
        budget=budget("stale_one"),
        better=founders("stale_one")["recovered"] > founders("stale_three")["recovered"],
    )
    require(
        result["criteria"] == gates
        and result["passed"] == all(gates.values())
        and result["source_criteria"] == stale
        and result["source_passed"] == all(stale.values()),
        "criterion mismatch",
    )


def fixed_world(path):
    records = {}
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            scheme = r.pop("scheme")
            if r["world"] != "fixed" or scheme not in (
                "independent",
                "triple",
                "stale_one",
                "stale_three",
            ):
                continue
            records.setdefault(scheme, hashlib.sha256()).update(json.dumps(r, sort_keys=True).encode())
    for stale, base in (("stale_one", "independent"), ("stale_three", "triple")):
        require(
            records[stale].digest() == records[base].digest(), "unchanged actions should be identical"
        )


def verify(har, folder, workers):
    ledger = folder / "events.jsonl"
    result = json.loads((folder / "origins.json").read_bytes())
    path = ROOT / "research/evidence/capacity.json"
    require(
        sha(ROOT / "research/ORIGINS_PROTOCOL.md") == LOCK == result["protocol"]
        and result["trace"] == sha(ledger)
        and sha(path) == FULL == result["baseline"]
        and sha(har) == har_eval.SHA == result["har"],
        "input checks",
    )
    sealed = json.loads(path.read_bytes())
    require(
        {k: sha(folder / WHO / "src" / (k + ".rs")) for k in ("control", "actor")}
        == sealed["source"][WHO],
        "candidate",
    )
    batch = list(datasets(har))
    n = direct = 0
    schemes = {}
    with ledger.open() as f, ProcessPoolExecutor(max_workers=workers) as pool:
        for name in PANELS:
            jobs = []
            cells = {}
            for packet in batch:
                use = partial(plan, world=packet[2])
                n += verify_group(
                    f, folder, *packet, cells, jobs, scheme=name, sample_plan=use, school=(WHO, "knn48")
                )
            schemes[name] = confirm(cells, sealed["cells"], models=(WHO,))
            require(schemes[name] == result["schemes"][name] and len(jobs) == 100, "outcome " + name)
            direct += sum(pool.map(review, jobs))
            print("Verified", name, n, direct, flush=True)
        require(
            not f.read()
            and result["streams"] == n == 9900
            and direct == 1100
            and result["schemes"] == schemes,
            "coverage",
        )
    fixed_world(ledger)
    compare_groups(schemes, result)
    print("Origin checks complete", result["passed"], result["source_passed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    verify(args.har, args.folder, args.workers)
