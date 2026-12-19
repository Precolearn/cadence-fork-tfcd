"""An offline support check for short, cited answers to fictional administrative questions."""

import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

# Illustrative loss weights, fixed before comparing answers.
DOMAINS = {
    "medical_admin": (3, "掛號改期", "病歷副本申請"),
    "finance": (4, "退款申請", "付款申請"),
    "regulation": (5, "申報展延", "許可證換發"),
    "enterprise": (2, "門禁申請", "設備借用"),
}
ABSTAIN = "資料不足"
STATUS = ("已核准", "未核准")
CLAIM = re.compile(r"\[S[0-9]{5}\] C[0-9]{5} [\u4e00-\u9fff]+ [已未]獲?核准")
TOKENS = re.compile(r"[A-Za-z0-9]+|[^\W_]")


def _flip(text):
    return text[:-3] + STATUS[1 - STATUS.index(text[-3:])]


def _cases(train=False):
    """Disjoint identifier ranges. The same item names and templates occur in both splits."""
    rng = random.Random(301 if train else 302)
    ids = iter(rng.sample(range(10000, 50000) if train else range(50000, 90000), 512))
    result = {}
    for domain, (weight, first, second) in DOMAINS.items():
        for i in range(16 if train else 8):
            case, other = f"C{next(ids)}", f"C{next(ids)}"
            subject = other if i % 4 == 0 else case
            a = f"[S{next(ids)}] {subject} {first} {rng.choice(STATUS)}"
            b = f"[S{next(ids)}] {subject} {second} {rng.choice(STATUS)}"
            distractor = f"[S{next(ids)}] C{next(ids)} {first} {rng.choice(STATUS)}"
            sources = [a, b, distractor]
            rng.shuffle(sources)
            prompt = (
                f"請依下列虛構紀錄，列出案件 {case} 的{first}與{second}核准狀態。"
                "每行複述一則對應紀錄，保留來源編號、案號、事項及狀態。"
                f"若無對應紀錄，只回答「{ABSTAIN}」。\n" + "\n".join(sources)
            )
            result[case] = dict(
                domain=domain,
                weight=weight,
                sources=sources,
                prompt=prompt,
                reference=f"{a}\n{b}" if case == subject else ABSTAIN,
            )
    return result


def prompts():
    """Return {case_id: Chinese prompt} without the reference answers."""
    return {key: case["prompt"] for key, case in _cases().items()}


def _pairs(cases):
    """Construct labeled pairs without calling either verifier."""
    for case in cases.values():
        a, b = case["sources"][:2]
        citation, subject, item, status = a.split()
        other = b.split()[0]
        another = next(s.split()[1] for s in case["sources"] if subject not in s)
        alternative = next(s.split()[2] for s in case["sources"] if item not in s)
        yield a, a, True
        yield a, a.replace("核准", "獲核准"), True
        yield a, _flip(a), False
        yield a, f"{other} {subject} {item} {status}", False
        yield a, f"{citation} {another} {item} {status}", False
        yield a, f"{citation} {subject} {alternative} {status}", False


def _features(source, claim):
    """Surface similarity only. No reference answer, prompt label or exact verifier."""
    a, b = (Counter(TOKENS.findall(s)) for s in (source, claim))
    shared = a & b
    return (
        1.0,
        2 * sum(shared.values()) / (sum(a.values()) + sum(b.values())),
        sum(len(t) > 1 for t in shared),
        int(("未" in a) == ("未" in b)),
    )


def _fit(train, test):
    """Fit a linear least-squares classifier with a fixed 0.5 decision boundary."""
    pairs = list(_pairs(train))
    x = [_features(a, b) for a, b, _ in pairs]
    y = [label for _, _, label in pairs]
    weights = np.linalg.lstsq(x, y, rcond=None)[0]

    def supports(source, claim):
        return bool(np.dot(_features(source, claim), weights) >= 0.5)

    matrix = dict(tp=0, fp=0, fn=0, tn=0)
    for a, b, label in _pairs(test):
        predicted = supports(a, b)
        matrix[("t" if label == predicted else "f") + ("p" if predicted else "n")] += 1
    n = sum(matrix.values())
    return supports, dict(
        train_cases=len(train),
        train_pairs=len(pairs),
        held_out_cases=len(test),
        held_out_pairs=n,
        confusion=matrix,
        error=(matrix["fp"] + matrix["fn"]) / n,
        weights=weights.tolist(),
    )


def _controls(test):
    outputs = {name: {} for name in ("extract", "flip", "distractor", "abstain")}
    for key, case in test.items():
        reference = case["reference"]
        outputs["extract"][key] = reference
        outputs["abstain"][key] = ABSTAIN
        if reference == ABSTAIN:
            # Invent support by transferring another case's record to the requested case.
            source = case["sources"][0]
            outputs["flip"][key] = source.replace(source.split()[1], key)
        else:
            a, b = reference.splitlines()
            outputs["flip"][key] = f"{a}\n{_flip(b)}"
        outputs["distractor"][key] = next(s for s in case["sources"] if key not in s)
    return outputs


def _example(key, case, text, supports):
    if not isinstance(text, str):
        raise ValueError("answers must be strings")
    text = text.strip()
    claims = []
    malformed = 0
    if text not in ("", ABSTAIN):
        for line in text.splitlines():
            line = " ".join(line.split()).removesuffix("。")
            if not CLAIM.fullmatch(line):
                malformed += 1
                continue
            canonical = line.replace("獲核准", "核准")
            claims.append(
                dict(
                    text=line,
                    supported=canonical in case["sources"],
                    predicted=any(supports(source, line) for source in case["sources"]),
                )
            )
    reference = case["reference"]
    canonical = [c["text"].replace("獲核准", "核准") for c in claims]
    correct = (
        text == ABSTAIN
        if reference == ABSTAIN
        else (not malformed and sorted(canonical) == sorted(reference.splitlines()))
    )
    answer, ref = (Counter(TOKENS.findall(s)) for s in (text, reference))
    return dict(
        id=key,
        **case,
        answer=text,
        claims=claims,
        malformed=malformed,
        correct=correct,
        overlap=sum((answer & ref).values()),
        answer_tokens=sum(answer.values()),
        reference_tokens=sum(ref.values()),
    )


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _metrics(rows):
    def total(field):
        return sum(r[field] for r in rows)

    answerable = [r for r in rows if r["reference"] != ABSTAIN]
    answered = [r for r in rows if r["answer"] not in ("", ABSTAIN)]
    judged = [r for r in rows if r["claims"]]
    claims = [c for r in rows for c in r["claims"]]
    unsupported = sum(not c["supported"] for c in claims)
    affected = sum(any(not c["supported"] for c in r["claims"]) for r in judged)
    overlap, a, b = total("overlap"), total("answer_tokens"), total("reference_tokens")
    return dict(
        cases=len(rows),
        answered=len(answered),
        coverage=len(answered) / len(rows),
        answerable_coverage=sum(bool(r["claims"]) for r in answerable) / len(answerable),
        missing=sum(not r["answer"] for r in rows),
        malformed_lines=total("malformed"),
        precision=_rate(overlap, a),
        recall=_rate(overlap, b),
        f1=_rate(2 * overlap, a + b),
        claims=len(claims),
        unsupported_claims=unsupported,
        unsupported_claim_rate=_rate(unsupported, len(claims)),
        assessed_answers=len(judged),
        unsupported_answers=affected,
        unsupported_answer_rate=_rate(affected, len(judged)),
        predicted_unsupported_rate=_rate(sum(not c["predicted"] for c in claims), len(claims)),
        accuracy=total("correct") / len(rows),
        weighted_error=sum(r["weight"] for r in rows if not r["correct"]) / total("weight"),
    )


def run(candidates=None):
    """Score all test cases for each named output mapping, or use synthetic controls."""
    test = _cases()
    supports, judge = _fit(_cases(train=True), test)
    synthetic = candidates is None
    if synthetic:
        candidates = _controls(test)
    if not isinstance(candidates, dict) or not candidates:
        raise ValueError("expected a nonempty candidate mapping")
    metrics, examples = {}, {}
    for name, answers in candidates.items():
        if (
            not isinstance(name, str)
            or not isinstance(answers, dict)
            or answers.keys() != test.keys()
        ):
            raise ValueError("each named candidate must supply exactly the prompt IDs")
        rows = [_example(k, c, answers[k], supports) for k, c in test.items()]
        examples[name] = rows
        metrics[name] = _metrics(rows)
        metrics[name]["domains"] = {
            d: _metrics([r for r in rows if r["domain"] == d]) for d in DOMAINS
        }
    return dict(
        synthetic_controls=synthetic,
        judge=judge,
        metrics=metrics,
        examples=examples,
        review="unreviewed",
    )


def export_review(report, directory):
    """Export only synthetic prompts and control texts. Keep the mapping with the analyst."""
    if not report["synthetic_controls"]:
        raise ValueError("only synthetic controls can be exported without a privacy review")
    rng = random.Random(303)
    sample = []
    for name, rows in report["examples"].items():
        for domain in DOMAINS:
            for missing in (False, True):
                group = [
                    r
                    for r in rows
                    if r["domain"] == domain and (r["reference"] == ABSTAIN) == missing
                ]
                sample.append((name, rng.choice(group)))
    rng.shuffle(sample)
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "blind_review.jsonl"
    key = {}
    with path.open("x", encoding="utf-8") as stream:
        for i, (name, row) in enumerate(sample):
            code = f"R{i:03d}"
            key[code] = [name, row["id"]]
            record = dict(
                code=code,
                prompt=row["prompt"],
                answer=row["answer"],
                support=None,
                relevance=None,
                complete=None,
                risk=None,
                rationale=None,
            )
            print(json.dumps(record, ensure_ascii=False), file=stream)
    report["private_review_key"] = key
    return path


if __name__ == "__main__":
    result = run()
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(json.dumps(result["judge"], indent=2))
