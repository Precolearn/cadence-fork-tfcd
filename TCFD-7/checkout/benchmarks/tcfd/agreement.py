"""Compare two blind reviews of the same synthetic cases before unblinding."""

import argparse
import json
from collections import Counter
from pathlib import Path

LABELS = ("supported", "contradicted", "absent")
FIELDS = ("support", "relevance", "complete", "risk")


def records(file):
    result = {}
    for line in file:
        row = json.loads(line)
        code = row["code"]
        if not isinstance(code, str) or code in result:
            raise ValueError("invalid or duplicate case code")
        result[code] = row
    return result


def validate(row, source):
    if (row["prompt"], row["answer"]) != (source["prompt"], source["answer"]):
        raise ValueError("case content changed")
    count = 0 if source["answer"] == "資料不足" else len(source["answer"].splitlines())
    if (
        not isinstance(row["support"], list)
        or len(row["support"]) != count
        or any(label not in LABELS for label in row["support"])
        or type(row["risk"]) is not int
        or row["risk"] not in range(3)
        or not all(type(row[field]) is bool for field in ("relevance", "complete"))
        or not isinstance(row["rationale"], str)
        or not row["rationale"].strip()
    ):
        raise ValueError("incomplete or invalid rating")


def agreement(pairs):
    """Unweighted Cohen's kappa. Undefined with no ratings or no marginal variation."""
    n = len(pairs)
    if not n:
        return dict(n=0, exact=None, kappa=None)
    a = Counter(left for left, _ in pairs)
    b = Counter(right for _, right in pairs)
    observed = n * sum(left == right for left, right in pairs)
    expected = sum(count * b[label] for label, count in a.items())
    return dict(
        n=n,
        exact=observed / (n * n),
        kappa=(observed - expected) / (n * n - expected) if expected < n * n else None,
    )


def compare(source, first, second):
    if not first or first.keys() != second.keys() or not first.keys() <= source.keys():
        raise ValueError("reviewers need the same nonempty subset of original cases")
    pairs = {key: [] for key in FIELDS}
    disputes = []
    for code in sorted(first):
        a, b = first[code], second[code]
        for row in (a, b):
            validate(row, source[code])
        differing = [k for k in FIELDS if a[k] != b[k]]
        if differing:
            disputes.append(dict(code=code, fields=differing))
        pairs["support"].extend(zip(a["support"], b["support"], strict=True))
        for name in FIELDS[1:]:
            pairs[name].append((a[name], b[name]))
    return dict(
        cases=len(first),
        omitted=sorted(source.keys() - first.keys()),
        fields={key: agreement(values) for key, values in pairs.items()},
        adjudicate=disputes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    data = []
    for path in (args.original, args.first, args.second):
        with path.open(encoding="utf8") as stream:
            data.append(records(stream))
    print(json.dumps(compare(*data), ensure_ascii=False, indent=2))
