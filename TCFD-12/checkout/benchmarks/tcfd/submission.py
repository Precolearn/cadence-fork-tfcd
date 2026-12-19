"""Score captured text, calibrated long-context replies and offline tool traces."""

import argparse
import hashlib
import json
from pathlib import Path

from benchmarks.tcfd import grounding, long_context, missions


def template(report):
    """All identity and measurement fields are supplied by the benchmark host."""
    return dict(
        model="",
        tokenizer=report["tokenizer"],
        max_context_tokens=None,
        max_new_tokens=None,
        context={
            str(row["request_tokens"]): dict(
                sha256=row["sha256"],
                status="unmeasured",
                input_tokens=None,
                raw_response=None,
            )
            for row in report["rows"]
        },
        claims=None,
        missions=None,
    )


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON field")
    return data


def _positive(value):
    return type(value) is int and value > 0


def score_context(report, submission, prompts):
    """Check identity and reported budget. The provider must attest to actual input use."""
    rows = submission["context"]
    if set(rows) != set(template(report)["context"]):
        raise ValueError("require all sizes including refusals and unmeasured cases")
    if submission["tokenizer"] != report["tokenizer"]:
        raise ValueError("recalibrate for a different tokenizer")
    reserve, limit = submission["max_new_tokens"], submission["max_context_tokens"]
    results = {}
    for row in report["rows"]:
        key = str(row["request_tokens"])
        entry = rows[key]
        if entry["sha256"] != row["sha256"]:
            raise ValueError("prompt identity mismatch")
        status = entry["status"]
        if status in ("unmeasured", "refused", "error"):
            if entry["raw_response"] is not None:
                raise ValueError("unscored entry includes a response")
            results[key] = dict(status=status, supported=None)
            continue
        if status != "answered" or prompts is None:
            raise ValueError("answered inputs need the full prompt files")
        path = prompts / f"{key}.prompt.txt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("prompt file mismatch")
        tokens = entry["input_tokens"]
        if not all(_positive(x) for x in (reserve, limit, tokens)):
            raise ValueError("need positive integer token counts")
        if tokens < row["request_tokens"] or tokens + reserve > limit:
            raise ValueError("shortened input or declared context exceeded")
        text = entry["raw_response"]
        if not isinstance(text, str):
            raise ValueError("expected raw model output")
        try:
            parsed = json.loads(text, object_pairs_hook=_unique)
        except ValueError:
            parsed = None
        valid = isinstance(parsed, dict)
        scores = long_context.score(row["probes"], parsed if valid else {})
        results[key] = dict(
            status="scored",
            valid_json_object=valid,
            input_tokens=tokens,
            unexpected_keys=sorted(parsed.keys() - row["probes"].keys()) if valid else [],
            **scores,
        )
    return results


def evaluate(report, submission, prompts=None):
    if not isinstance(submission["model"], str) or not submission["model"].strip():
        raise ValueError("identify the candidate and its version")
    result = dict(
        model=submission["model"],
        context=score_context(report, submission, prompts),
        claims=None,
        missions=None,
    )
    if submission["claims"] is not None:
        graded = grounding.run({"candidate": submission["claims"]})
        result["claims"] = graded["metrics"]["candidate"]
    if submission["missions"] is not None:
        replay = missions.run(submission["missions"])
        result["missions"] = {k: r["metrics"] for k, r in replay["results"]["submitted"].items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="analyst's tokens.json")
    parser.add_argument("--submit", type=Path, help="default prints a blank submission")
    parser.add_argument("--prompts", type=Path, help="directory of calibrated prompt files")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if args.submit:
        recorded = json.loads(args.submit.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        result = evaluate(report, recorded, args.prompts)
    else:
        result = template(report)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
