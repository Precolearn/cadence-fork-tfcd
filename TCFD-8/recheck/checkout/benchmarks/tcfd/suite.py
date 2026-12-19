"""Run the bounded TCFD component studies and verify their raw records together."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from benchmarks.tcfd import (
    claim_gate,
    drift,
    grounding,
    life,
    long_context,
    missions,
    planner,
    review,
)

cd = life.cd
MODULES = (
    "suite",
    "life",
    "energy",
    "tiny_lm",
    "duel",
    "review",
    "drift",
    "long_context",
    "claim_gate",
    "grounding",
    "missions",
    "planner",
)
OUTPUTS = (
    "review.json",
    "drift.json",
    "context.json",
    "claims.json",
    "grounding.json",
    "missions.json",
    "prompts.json",
    "questions.json",
    "blind_review.jsonl",
)


def sources():
    return life.provenance.sources(
        life.ROOT,
        "benchmarks/competitors.py",
        *(f"benchmarks/tcfd/{name}.py" for name in MODULES),
    )


def save(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(json.loads(cd.canonical_json(data)), file, ensure_ascii=False, indent=2)
        file.write("\n")


def aggregate_claims(data, arm):
    rows = [data["report"]["metrics"][t["name"]] for t in data["trials"] if t["arm"] == arm]
    counts = {
        field: sum(r[field] for r in rows)
        for field in (
            "claims",
            "unsupported_claims",
            "assessed_answers",
            "unsupported_answers",
        )
    }
    estimates = {
        field: mean(r[field] for r in rows)
        for field in (
            "accuracy",
            "answerable_coverage",
            "weighted_error",
        )
    }
    return dict(**counts, **estimates, silent_runs=sum(not r["claims"] for r in rows))


def summary(root):
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    reviews = read("review.json")
    arms = {}
    for arm in review.ARMS:
        stats = [review.stats(row) for row in reviews if row["arm"] == arm]
        arms[arm] = {
            key: mean(s[key] for s in stats) if all(s[key] is not None for s in stats) else None
            for key in stats[0]
        }
    drift_data = read("drift.json")
    for trial in drift_data["trials"]:
        if trial["metrics"] != drift.measure(trial["trace"]):
            raise ValueError("drift metrics disagree with trace")
    claims = read("claims.json")
    return dict(
        review=arms,
        simulated=drift_data["pooled"],
        context=[
            [c["tokens"], c["window"]["supported"], c["retrieval"]["supported"]]
            for c in read("context.json")
        ],
        claims={arm: aggregate_claims(claims, arm) for arm in ("raw", "lm")},
        judge=read("grounding.json")["judge"],
        missions={
            mode: {key: value["metrics"] for key, value in rows.items()}
            for mode, rows in read("missions.json")["results"].items()
        },
    )


def verify(root):
    def check(body):
        if body.get("outputs") != {p: digest(root / p) for p in OUTPUTS}:
            return "output hash mismatch"
        if body.get("results") != summary(root):
            return "summary differs from records"
        return None

    ok, message = cd.Receipt.verify(root / "receipt.json", sources=sources(), check=check)
    if not ok:
        raise ValueError(message)
    print(message)


def digest(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, export=None):
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    files = sources()
    initial = cd.Receipt.build("tcfd_agent", {}, files).source
    save(root / "context.json", long_context.run(export=export))
    save(root / "questions.json", missions.questions())
    data = missions.run()
    data["results"]["planner"] = {
        name: missions.play(name, planner.policy) for name in missions.questions()
    }
    save(root / "missions.json", data)
    save(root / "prompts.json", grounding.prompts())
    report = grounding.run()
    grounding.export_review(report, root)
    save(root / "private_key.json", report.pop("private_review_key"))
    save(root / "grounding.json", report)
    save(root / "review.json", review.run(drift.SEEDS))
    save(root / "drift.json", drift.run())
    save(root / "claims.json", claim_gate.run(drift.SEEDS))
    body = dict(
        execution=life.provenance.environment(),
        seeds=drift.SEEDS,
        results=summary(root),
        outputs={p: digest(root / p) for p in OUTPUTS},
    )
    receipt = cd.Receipt.build("tcfd_agent", body, files)
    if receipt.source != initial:
        raise RuntimeError("source changed during the evaluation")
    receipt.write(root / "receipt.json")
    verify(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="new output directory")
    mode.add_argument("--verify", type=Path, help="existing output directory")
    parser.add_argument("--export", type=Path, help="also store the corpora in a new directory")
    args = parser.parse_args()
    if args.verify:
        if args.export:
            parser.error("--export requires --out")
        verify(args.verify)
    else:
        run(args.out, args.export)
