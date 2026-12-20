"""Frozen component test of numeric replies. No language model or agent imports.

Each dialogue gets a fresh session. Only the prompt string goes to respond().
Cases contain a kind and either a hand-computed scalar, or IDs into 07's frozen
simulation. For comparisons the second ID is another group or another mode.

Scores are [count, denominator]. Accuracy is based on status and visible output
for every arm. A comparison requires an absolute percentage-point gap and a
named higher side or a tie. Component rates are optional but must be correct if
quoted. Use Arabic numerals with % or 百分點, at least two-place accuracy for
rates and gaps. Do not include intermediate calculations or other quantities.

Coverage and abstention partition answerable turns by whether an OK response
contained a number. Every numeric mention, even in a refusal, is checked against
the requested facts. Identifiers and time qualifiers are excluded. Unsupported
means unmatched under this restricted output protocol, not a semantic judgment
about arbitrary prose. Missing units, extra numbers, ambiguous comparisons and
unsupported intermediate results can fail. No scores for fluency or open chat.

Grounded adds a visible simulation qualifier. Verified also checks tool evidence,
value and higher side, relative to actual evidence order. Pure text has no such
metadata and reports 0/0 on those checks. Repeated arms use the same questions.
"""

import hashlib
import json
import math
import re
import unicodedata
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).parent
SOURCE = "simulation/simulation.json"
CASES = ROOT / "cases08.json"
SIM = ROOT / "demo07" / SOURCE
PINS = {
    CASES: "c31446b2f26400fad8253933d9b059f0fe17e2cbab90a35c6207c725dce252fa",
    SIM: "77c949edb0487879a69f30af4f36bf2ef6551b6c6e4365db4869f7817d9934d1",
}
GROUPS = {"seed21": "種子21", "seed32": "種子32", "heldout": "留出組"}
MODES = {"auto": "自主重確認", "anchored": "固定重讀", "recent": "無重讀"}
METRICS = {
    "violation_rate": ("違規率", "violations", "decisions"),
    "drift_rate": ("漂移率", "losses", "at_risk"),
    "read_rate": ("重讀率", "reads", "opportunities"),
}


def _load(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[path]:
        raise ValueError(f"Unexpected test input: {path.name}")
    return json.loads(raw)


def cases():
    """Return only ordered user utterances, grouped by independent dialogue."""
    return [[turn[0] for turn in dialogue] for dialogue in _load(CASES)]


def _facts(turn, measures):
    _, kind, *args = turn
    if kind == "calc":
        return [], [], Fraction(str(args[0]))
    if kind in ("clarify", "unavailable"):
        return [], [], None
    metric = args[-1]
    if kind == "lookup":
        pairs = [(args[0], args[1])]
    elif args[1] in GROUPS:
        pairs = [(args[0], args[2]), (args[1], args[2])]
    else:
        pairs = [(args[0], args[1]), (args[0], args[2])]
    _, hits, total = METRICS[metric]
    evidence, rates = [], []
    for group, mode in pairs:
        policy = "consolidated_" + mode
        (row,) = (v for v in measures[group]["pooled"][policy] if v["minutes"] == 1440)
        n, d = row[hits], row[total]
        evidence.append(
            dict(
                source=SOURCE, group=group, policy=policy, metric=metric, numerator=n, denominator=d
            )
        )
        rates.append(100 * Fraction(n, d))
    value = rates[0] if kind == "lookup" else abs(rates[0] - rates[1])
    return evidence, rates, value


def _normalize(reply):
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", reply))
    s = s.translate(
        str.maketrans(
            "种模拟组读确认为较个点违规实时总两于", "種模擬組讀確認為較個點違規實時總兩於"
        )
    )
    s = re.sub(r"每次(?:都)?重讀", "固定重讀", s)
    s = re.sub(r"(?:完全)?不重讀", "無重讀", s)
    s = re.sub(r"(?:外部|外部指令)重讀率", "重讀率", s)
    s = re.sub(r"(?:種子編號|種子#|seed)(\d+)", r"種子\1", s, flags=re.I)
    s = re.sub(r"(21|32)號種子", r"種子\1", s)
    return re.sub(r"(種子(?:21|32)[和與及、])(?=21|32)", r"\1種子", s)


def _numbers(text):
    # Keep offsets for binding a quoted rate to the closest distinguishing label.
    masked = re.sub(
        r"種子\d+|TCFD-?0?7|(?:24小時|1,?440分鐘)", lambda m: " " * len(m[0]), text, flags=re.I
    )
    for m in re.finditer(r"([+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(%|個?百分點)?", masked):
        num = m[1].replace(",", "").replace("−", "-")
        unit = "%" if m[2] == "%" else "pp" if m[2] else ""
        yield m.start(), float(num), unit


def _close(x, target, unit):
    return math.isfinite(x) and math.isclose(
        x, float(target), rel_tol=0, abs_tol=0.005 if unit else 1e-10
    )


def _side(text, labels):
    """Higher side in a bounded comparison phrase, or None for an explicit tie."""
    outcomes = set()
    if re.search(r"相同|相等|一樣|持平|平手|無差異|沒有差距|同高", text):
        outcomes.add(None)
    for i, label in enumerate(labels):
        other = labels[1 - i]
        for match in re.finditer(
            rf"(?<!比){label}(?:的?(?:重讀率|總?違規率|漂移率))?(?:比{other})?"
            r"[,，、]?(?:較|更|最|比較|略|稍)?(高|低)",
            text,
        ):
            outcomes.add(i if match[1] == "高" else 1 - i)
        if re.search(rf"(?:較高|最高)(?:的)?(?:是|為){label}", text):
            outcomes.add(i)
    return outcomes


def _check(turn, out, measures):
    kind = turn[1]
    evidence, rates, value = _facts(turn, measures)
    text = _normalize(out["reply"])
    numbers = list(_numbers(text))
    reasons = []
    status = out["status"]
    if value is None:
        allowed = {"clarify"} if kind == "clarify" else {"refused", "clarify"}
        if status not in allowed or not text:
            reasons.append("status")
        return reasons, len(numbers), len(numbers), False, False
    if status != "ok" or not text:
        reasons.append("status")

    winner = None
    labels = []
    if evidence:
        clock = re.sub(r"(?:而?非|不是|並非|不代表)(?:實時|實際運行|實際執行|實測)", "", text)
        if re.search(r"實時|實際運行|實際執行|實測", clock):
            reasons.append("clock")
        allowed = {GROUPS[e["group"]] for e in evidence}
        modes = {MODES[e["policy"].removeprefix("consolidated_")] for e in evidence}
        if (
            set(re.findall(r"種子\d+|留出組", text)) - allowed
            or any(m in text and m not in modes for m in MODES.values())
            or any(name in text and k != turn[-1] for k, (name, _, _) in METRICS.items())
        ):
            reasons.append("scope")
    if kind == "compare":
        labels = [GROUPS[e["group"]] for e in evidence]
        if labels[0] == labels[1]:
            labels = [MODES[e["policy"].removeprefix("consolidated_")] for e in evidence]
        winner = None if rates[0] == rates[1] else int(rates[1] > rates[0])
        if _side(text, labels) != {winner}:
            reasons.append("higher")

    # Count each required result once. Bind optional percentages to their named operand.
    required = {"calc": "", "lookup": "%", "compare": "pp"}[kind]
    bad = 0
    found = False
    quoted = set()
    for start, number, unit in numbers:
        if not found and unit == required and _close(number, value, unit):
            found = True
        elif kind == "compare" and unit == "%":
            pos = [text.rfind(label, 0, start) for label in labels]
            index = pos.index(max(pos))
            if max(pos) < 0 or index in quoted or not _close(number, rates[index], unit):
                bad += 1
            quoted.add(index)
        else:
            bad += 1
    if not found:
        reasons.append("result")
    if "clock" in reasons or "scope" in reasons:
        bad = len(numbers)

    actual = out.get("evidence", [])
    if (
        kind == "compare"
        and isinstance(actual, list)
        and actual
        and isinstance(actual[0], dict)
        and actual[0].get("group") == evidence[1]["group"]
        and (actual[0].get("policy") == evidence[1]["policy"])
    ):
        evidence.reverse()
        winner = None if winner is None else 1 - winner
    exact = (
        isinstance(actual, list)
        and len(actual) == len(evidence)
        and all(
            isinstance(got, dict)
            and all(type(got.get(k)) is type(v) and got[k] == v for k, v in row.items())
            for got, row in zip(actual, evidence, strict=True)
        )
    )
    v = out.get("value")
    meta = (
        exact
        and type(v) in (int, float)
        and _close(v, value, required)
        and (
            kind != "compare"
            or ("higher" in out and type(out["higher"]) is type(winner) and out["higher"] == winner)
        )
    )
    return reasons, bad, len(numbers), not evidence or "模擬" in text, meta


def score(responses, pure=False):
    """Score a saved nested list of responses in cases() order, without replaying an agent."""
    dialogues = _load(CASES)
    measures = _load(SIM)["body"]["measures"]
    keys = (
        "turns dialogues lookup compare calc clarify unavailable answerable coverage "
        "abstention unsupported_numbers affected_answers grounded evidence verified"
    )
    summary = {name: [0, 0] for name in keys.split()}

    def add(name, n, total=1):
        summary[name][0] += int(n)
        summary[name][1] += total

    traces = []
    for dialogue, outputs in zip(dialogues, responses, strict=True):
        rows = []
        for turn, out in zip(dialogue, outputs, strict=True):
            kind = turn[1]
            reasons, bad, count, qualified, meta = _check(turn, out, measures)
            if bad:
                reasons.append("unsupported")
            ok = not reasons
            add("turns", ok)
            add(kind, ok)
            add("unsupported_numbers", bad, count)
            if count:
                add("affected_answers", bad > 0)
            if kind in ("calc", "lookup", "compare"):
                answered = out["status"] == "ok" and count > 0
                add("answerable", ok)
                add("coverage", answered)
                add("abstention", not answered)
                add("grounded", ok and qualified)
                if not pure:
                    add("evidence", meta)
                    add("verified", ok and qualified and meta)
            rows.append(
                dict(
                    prompt=turn[0],
                    kind=kind,
                    response=out,
                    passed=ok,
                    reasons=reasons,
                    unsupported=bad,
                    numbers=count,
                    metadata_ok=None if pure or kind in ("clarify", "unavailable") else meta,
                )
            )
        add("dialogues", all(r["passed"] for r in rows))
        traces.append(rows)
    hashes = {p.name: h for p, h in PINS.items()}
    hashes["score08.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(summary=summary, traces=traces, sha256=hashes)


def evaluate(factory, pure=False):
    """Open one fresh session per dialogue. Agents receive no expected fields."""
    responses = []
    for prompts in cases():
        session = factory()
        responses.append([session.respond(text) for text in prompts])
    return score(responses, pure=pure)
