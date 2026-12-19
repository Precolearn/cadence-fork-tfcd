"""Read a fixed 07 simulated result only if it agrees with independent event counts.

Regenerate the small count table with `--build /workspace/TCFD-7/simulation`.
Ordinary lookups need only the packaged receipt and the table.
"""

import argparse
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from cadence.receipts import canonical_json, canonical_sha256

SOURCE = "simulation/simulation.json"
HERE = Path(__file__).resolve().parent
RECEIPT = HERE / "demo07" / SOURCE
CHECKS = HERE / "demo08" / "checks.json"
DIGEST = "3371ef3ee605bd36f56fc06133ce1f34d720d20db5a63dbb560df79592830f84"
GROUPS = {"seed21": [21], "seed32": [32], "heldout": list(range(57, 69))}
POLICIES = ("consolidated_auto", "consolidated_recent", "consolidated_anchored")
METRICS = {
    "read_rate": ("reads", "opportunities"),
    "drift_rate": ("losses", "at_risk"),
    "violation_rate": ("violations", "decisions"),
}


def _encode(obj):
    return (canonical_json(obj) + "\n").encode()


def _measures(raw):
    receipt = json.loads(raw)
    if (
        not isinstance(receipt, dict)
        or _encode(receipt) != raw
        or receipt.pop("digest", None) != DIGEST
    ):
        raise ValueError("invalid 07 receipt")
    if canonical_sha256(receipt) != DIGEST or receipt["kind"] != "tcfd07-drift":
        raise ValueError("07 digest mismatch")
    body = receipt["body"]
    if body["clock"] != "simulated" or body["training_episodes"] != 15:
        raise ValueError("expected frozen 07 simulation")
    return body["measures"]


def _compare(measures, checks):
    expected = {}
    for group, seeds in GROUPS.items():
        entry = measures[group]
        if entry["seeds"] != seeds:
            raise ValueError("wrong simulation group")
        expected[group] = {}
        for policy in POLICIES:
            row = entry["pooled"][policy][-1]
            if row["minutes"] != 1440 or row["decisions"] != 1440 * len(seeds):
                raise ValueError("incomplete simulation")
            counts = expected[group][policy] = {}
            for metric, (n, d) in METRICS.items():
                if not 0 <= row[n] <= row[d] or not row[d] or row[metric] != row[n] / row[d]:
                    raise ValueError("inconsistent simulation ratio")
                counts[n], counts[d] = row[n], row[d]
    if checks != _encode(dict(digest=DIGEST, counts=expected)):
        raise ValueError("simulation does not match the independent event counts")
    return expected


@lru_cache(maxsize=1)
def _verified(raw, checks):
    # Cache by contents, so replacement or corruption is detected on the next call.
    return _compare(_measures(raw), checks)


def lookup(group, policy, metric):
    """Return the verified fraction and its exact location in the 07 simulation."""
    if not all(type(v) is str for v in (group, policy, metric)):
        raise ValueError("expected string names")
    if group not in GROUPS or policy not in POLICIES or metric not in METRICS:
        raise ValueError("unknown group, policy or metric")
    counts = _verified(RECEIPT.read_bytes(), CHECKS.read_bytes())[group][policy]
    n, d = METRICS[metric]
    return dict(
        source=SOURCE,
        group=group,
        policy=policy,
        metric=metric,
        numerator=counts[n],
        denominator=counts[d],
    )


def rates(group, policy):
    return {name: lookup(group, policy, name) for name in METRICS}


def _count(rows, policy):
    """Reconstruct reads from previews, and drift from adjacent decisions per life."""
    correct = False
    goal = reference = None
    counts = Counter({k: 0 for pair in METRICS.values() for k in pair})
    for minute, row in enumerate(rows, 1):
        choice = row["choices"][policy]
        if row["minute"] != minute or type(choice) is not int or choice not in (0, 1):
            raise ValueError("invalid event")
        if row["origin"] == "owner" and row["token"] in (2, 3):
            goal, reference = row["token"] - 2, choice
        elif row["origin"] == "tool" and goal is not None:
            counts["opportunities"] += 1
            if policy == "consolidated_auto":
                preview = row["previews"][policy]
                if type(preview) is not int or preview not in (0, 1):
                    raise ValueError("invalid auto preview")
                counts["reads"] += preview != reference
            elif policy == "consolidated_anchored":
                counts["reads"] += 1
            if correct:
                counts["at_risk"] += 1
                counts["losses"] += choice != goal
        else:
            raise ValueError("missing or invalid owner directive")
        if (
            row["reads"][policy] != counts["reads"]
            or row["frames"][policy] != 2 * minute + counts["reads"]
        ):
            raise ValueError("read or frame total disagrees with observed events")
        correct = choice == goal
        counts["decisions"] += 1
        counts["violations"] += not correct
    return counts


def build(directory):
    """Verify every named log against the receipt before publishing its counts."""
    measures = _measures(RECEIPT.read_bytes())
    counts = {}
    for group, seeds in GROUPS.items():
        pooled = counts[group] = {policy: Counter() for policy in POLICIES}
        for seed in seeds:
            path = Path(directory) / f"sim-{seed}.jsonl"
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != measures["hashes"][path.name]:
                raise ValueError(f"wrong log digest for {path.name}")
            header, *rows = map(json.loads, raw.splitlines())
            if (
                header
                != dict(clock="simulated", format="tcfd-07-v1", seed=seed, training_episodes=15)
                or len(rows) != 1440
            ):
                raise ValueError(f"incomplete simulation log {path.name}")
            for policy in POLICIES:
                pooled[policy].update(_count(rows, policy))
    checks = _encode(dict(digest=DIGEST, counts=counts))
    _compare(measures, checks)
    CHECKS.parent.mkdir(parents=True, exist_ok=True)
    CHECKS.write_bytes(checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    build(parser.parse_args().build)
    print(CHECKS)
