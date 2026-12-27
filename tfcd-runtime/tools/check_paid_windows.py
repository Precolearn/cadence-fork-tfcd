"""Reconstruct the detector with integers using only the issuing arm's settled tickets."""

import argparse
import gzip
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from threading import Timer
from types import FunctionType


def verify(ok, description):
    if not ok:
        raise ValueError(description)


def coordinate(value):
    # Fail on coordinates outside this exact grid instead of rounding them.
    numerator, denominator = value.as_integer_ratio()
    scale = 1 << 160
    verify(scale % denominator == 0, "coordinate exceeds exact scale")
    return numerator * (scale // denominator)


def entry(x, earlier):
    source, other, label = earlier
    d = sum((a - b) ** 2 for a, b in zip(x, other, strict=True))
    if not d:
        return d, -source, label, 0
    # q <= 2^256/sqrt(d) < q+1, so no floating point distances or vote sums.
    q = math.isqrt((1 << 512) // d)
    verify(q * q * d <= 1 << 512 < (q + 1) ** 2 * d, "weight bounds")
    return d, -source, label, q


def side(nearest):
    if nearest[0][0] == 0:
        excess = sum(2 * label - 1 for d, _, label, _ in nearest if d == 0)
        return excess
    lower = sum(q if y else -q - 1 for _, _, y, q in nearest)
    upper = lower + len(nearest)
    if lower <= 0 <= upper:
        plus = [d for d, _, y, _ in nearest if y]
        minus = [d for d, _, y, _ in nearest if not y]
        verify(plus == minus, "uncertified nonempty vote")
        return 0
    return 1 if lower > 0 else -1


class Stream:
    def __init__(self):
        self.kept = []

    def settle(self, row):
        j, vector, issued, failure = row
        verify(type(j) is int and 0 <= j < 676, "invalid source")
        verify(len(vector) == 4 and (not self.kept or self.kept[-1][0] < j), "vector or order")
        verify(issued in (0, 1) and failure in (0, 1), "non-binary feedback")
        y = issued if not failure else 1 - issued
        x = tuple(map(coordinate, vector))
        previous = self.kept[-23:]
        earlier = {p[0]: entry(x, p[:3]) for p in previous}
        before = [*previous, (j, x, y, earlier)]
        span = len(before)
        raw, swapped = [], []
        # Align suffix-major votes with the detector's source-major traversal.
        by_source = [[] for _ in before]
        ties = 0
        for width in (span, span // 2, span // 4):
            if width != span and width < 5:
                continue
            suffix = before[-width:]
            # A tie (including the empty prefix) chooses zero on both namings.
            by_source[span - width].append(0)
            losses = suffix[0][2]
            alternate = 1 - losses
            for i, (_, _, expected, pairs) in enumerate(suffix[1:], 1):
                sign = side(sorted(pairs[p[0]] for p in suffix[:i])[:5])
                by_source[span - width + i].append(int(sign > 0))
                losses += (sign > 0) != expected
                alternate += (sign < 0) != (1 - expected)
                ties += sign == 0
            raw.append([width, losses])
            swapped.append([width, alternate])

        def select(scores):
            return max(n for n, e in scores if all(e * k <= a * n for k, a in scores))

        keep = select(raw)
        order = [2 * t + bit for t, _, bit, _ in before]
        self.kept = before[-keep:]
        votes = [bit for source in by_source for bit in source]
        return [[j + 4, j, y, order, raw, keep, keep < span], select(swapped), ties, votes]


def summarize(results):
    events, renamed, hidden = [], [], []
    span = visible = changed = ties = 0
    last = -1
    replay = 0
    for event, alt, n, votes in results:
        verify(len(votes) == sum(width for width, _ in event[4]), "inner vote count")
        replay += len(votes)
        due, _, _, before, _, keep, pulse = event
        hidden.extend([span - visible] * (due - last))
        span = keep
        visible = 1 if pulse else min(visible + 1, keep)
        changed += pulse != (alt < len(before))
        ties += n
        last = due
        events.append(event)
        renamed.append(alt)
    hidden.extend([span - visible] * (679 - last))
    verify(len(hidden) == 680, "tick accounting")
    return {
        "events": hashlib.sha256(json.dumps(events, separators=(",", ":")).encode()).hexdigest(),
        "settled": len(events),
        "triggers": [e[0] for e in events if e[-1]],
        "reset_hidden": sum(v > 0 for v in hidden),
        "comparisons": sum(len(e[4]) for e in events),
        "replay": replay,
        "sum_hidden": sum(hidden),
        "peak_hidden": max(hidden),
        "changed": changed,
        "ties": ties,
        "renamed": renamed,
    }


def worker():
    verify(sys.flags.isolated and sys.flags.no_site, "isolated worker required")
    verify("local_selection" not in sys.modules, "unexpected experimental code")

    def guard(event, _args):
        if event == "open":
            raise PermissionError("worker may not open files")

    sys.addaudithook(guard)
    stream = None
    for line in sys.stdin:
        row = json.loads(line)
        if row is None:
            stream = Stream()
            print("null", flush=True)
        else:
            verify(stream is not None, "stream boundary required")
            print(json.dumps(stream.settle(row), separators=(",", ":")), flush=True)


def packets(raw, case):
    verify(len(raw) == 728 * 11, "row width")
    verify(not any(raw[680 * 11 + 8 :: 11]), "feedback during frozen probes")
    verify(len(case.requested) == 680, "unexpected horizon")
    verify(not any(raw[8 : 4 * 11 : 11]), "early feedback")
    for j, requested in enumerate(case.requested):
        flag = raw[(j + 4) * 11 + 8]
        verify(bool(flag) == bool(requested), "audit schedule")
        if requested:
            yield [j, case.x[j].tolist(), raw[j * 11], flag - 1]


def exchange(child, item):
    child.stdin.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
    child.stdin.flush()
    return json.loads(child.stdout.readline())


def checked_receipts(child, tickets):
    import local_selection as policy

    captured = []

    def record(nearest):
        answer = policy.vote(nearest)
        captured.append(answer)
        return answer

    # Observe the archived loop in the parent without changing the module or the child.
    detect = FunctionType(policy.detect.__code__, {**vars(policy), "vote": record})
    geometry = policy.Geometry()
    kept = []
    for item in tickets:
        reply = exchange(child, item)
        j, vector, issued, failed = item
        point = policy.Point(j, tuple(vector), issued ^ failed, issued)
        points = policy.candidate(kept, point)
        captured.clear()
        signal = detect(geometry, points, j + 4)
        verify(json.loads(json.dumps(signal)) == reply[0], f"floating signal at {j + 4}")
        verify(captured == reply[3], f"inner votes at {j + 4}")
        kept = points[-signal.keep :]
        yield reply


def isolated(streams):
    # Transfer one paid ticket at a time. Wait for the full event before sending the next one.
    cmd = [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()), "--worker"]
    results = {}
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        deadline = Timer(240, proc.kill)
        deadline.start()
        try:
            for name, tickets in streams:
                verify(name not in results and exchange(proc, None) is None, "stream reset")
                results[name] = summarize(checked_receipts(proc, tickets))
            proc.stdin.close()
            verify(proc.wait(timeout=10) == 0 and not proc.stdout.read(), "extra worker output")
        finally:
            deadline.cancel()
    return results


def check(har, trial):
    from core_ablation_plan import data

    root = Path(__file__).resolve().parents[1]
    cases = data(har)
    archive = trial / "independent" / "traces.gz"
    verify(
        hashlib.sha256(archive.read_bytes()).hexdigest()
        == "30c698cc660e15bc6dae40e65f514777b0e5dcf1e9b8ccc9b7bded06098b62a1",
        "unexpected independent ledger",
    )

    def own(arm):
        with gzip.open(archive) as src:
            for line in src:
                name, kind, packed, *_ = json.loads(line)
                if kind == arm:
                    yield name, packets(bytes.fromhex(packed), cases[name])

    trials = {arm: isolated(own(arm)) for arm in ("Reset", "Short", "Dual")}
    # Open reference signals only after the three isolated interpreters have exited.
    reference = (root / "research/evidence/local-selection.json").read_bytes()
    verify(
        hashlib.sha256(reference).hexdigest()
        == "dbd129e25333c1ebf6a6568a261d2bdc27533f98c88cb47e19c139fdcde2acd1",
        "changed reference",
    )
    report = json.loads(reference)
    verify(len({row["name"] for row in report["events"]}) == len(report["events"]) == 100, "cases")
    costs = report["slots"]["Reset"]["detector_only"]
    for name, trial_rows in trials.items():
        verify(len(trial_rows) == 100, "stream count")
        digest = hashlib.sha256()
        for row in report["events"]:
            r = trial_rows[row["name"]]
            for key in ("events", "settled", "comparisons", "replay", "triggers", "reset_hidden"):
                verify(r[key] == row[key], f"{name}/{row['name']}/{key}")
            digest.update(bytes(r["renamed"]))
        verify(
            digest.hexdigest() == "db166a7aad31a1ea41a9fdb455422189187e94cf00943a2b51f306c76fb91bdf",
            "renaming mismatch",
        )
        verify(all(r["ties"] == 0 for r in trial_rows.values()), "nonempty tie in the trial")
        verify(sum(r["sum_hidden"] for r in trial_rows.values()) == costs["sum"], "hidden mass")
        verify(max(r["peak_hidden"] for r in trial_rows.values()) == costs["peak"], "hidden peak")
        print(
            name,
            "matched replay votes, windows, triggers, renamed, implied Reset hidden ticks:",
            sum(r["replay"] for r in trial_rows.values()),
            sum(r["comparisons"] for r in trial_rows.values()),
            sum(len(r["triggers"]) for r in trial_rows.values()),
            sum(r["changed"] for r in trial_rows.values()),
            sum(r["reset_hidden"] for r in trial_rows.values()),
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("har", type=Path)
        parser.add_argument("trial", type=Path)
        args = parser.parse_args()
        check(args.har, args.trial)
