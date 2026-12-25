"""Score the complete tree of one altered answer per path, with no future data in decisions."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from fractions import Fraction
from itertools import groupby
from pathlib import Path

import numpy as np
from fault_eval import demand
from query_confirmation_eval import history
from query_cost_eval import ARMS, EVIDENCE, ROOT, partition
from settled_credit_eval import PARENT, PROTOCOL, SOURCE

from tfcd.artifacts import digest, write

METHODS = ("two", "withdraw", "first", "pair", "confirm", "single", "direct")
PARTS = ("clean", "single", "stream")
IDENTIFIERS = tuple(j for j in range(16) if (j & 7).bit_count() >= 2 or (j & 9) == 9)


def schedule(outcomes, mode, error=0):
    """A fault indexes an actual reply. All later requests follow the altered history."""
    demand(mode in METHODS and error >= 0, "mode")
    paid = level = 0
    result = []
    for bit in outcomes:
        if (
            mode == "direct"
            or (mode == "pair" and level == 1)
            or (mode in ("two", "withdraw") and level == 2)
        ):
            take = mode != "withdraw"
            level = 0 if mode == "pair" else 3
            result.append((int(take), 0))
            continue
        secure = (
            mode in ("pair", "confirm")
            or (mode == "first" and level == 0)
            or (mode in ("two", "withdraw") and level < 2)
        )
        paid += 1
        ok = bool(bit) ^ (paid == error)
        if secure and ok:
            paid += 1
            ok = bool(bit) ^ (paid == error)
            if ok:
                level += 1
            result.append((int(ok), 2))
        else:
            result.append((int(ok), 1))
    demand(paid >= error, "unreachable error")
    return paid, result


def paths(events, keys):
    seen = set()
    for seq, items in groupby(range(len(events)), key=lambda i: bytes(events[i, 1:6])):
        demand(seq not in seen, "split path")
        seen.add(seq)
        order = list(items)
        times = [int(events[i, 7]) * 256 + int(events[i, 8]) for i in order]
        demand(times == sorted(set(times)) and times[0] >= 60 and times[-1] < 680, "path order")
        subset = [i for i in order if keys[i] in IDENTIFIERS]
        if subset:
            yield subset


def assess(rows):
    _, _, goal, ix = partition(rows)
    cases = []
    for indices in paths(rows, ix["key"]):
        changes = []
        for i in indices:
            world = int(ix["world"][i])
            cell = 5 * int(ix["group"][i])
            columns = [cell + world]
            if world == 3:
                columns.extend([159 + int(ix["p"][i]), 190])
                if ix["aligned"][i]:
                    columns.append(cell + 4)
            d = int(ix["delta"][i])
            values = [(j, d) for j in columns]
            if world == 3:
                values.append((191, int(ix["extra"][i])))
            changes.append((d > 0, values))
        cases.append((changes, world == 3, tuple(int(ix["key"][i]) for i in indices)))
    return dict(events=len(rows), target=list(map(int, goal)), unit=ix["unit"], cases=cases)


def trace_payoff(changes, actions):
    net = low = 0
    score = Counter()
    for (right, values), (use, _) in zip(changes, actions, strict=True):
        if use:
            net += 1 if right else -1
            low = min(net, low)
            score.update(dict(values))
    return low, score


def evaluate(data, method, *, simulate=None):
    """Aggregate additive margins for a policy that sees only the recorded proposal signals."""
    decide = schedule if simulate is None else simulate
    clean = Counter()
    one = Counter()
    many = Counter()
    votes = max_single = max_path = peak = max_peak = 0
    low = worst = broken = 0
    answered = extras = wins = losses = selected = no_check = 0
    for changes, back, signals in data["cases"]:
        bits = [row[0] for row in changes]
        observations = bits if simulate is None else tuple(zip(signals, bits, strict=True))
        selected += len(bits)
        count, base = decide(observations, method)
        prefix, normal = trace_payoff(changes, base)
        clean.update(normal)
        votes += count
        peak = max(peak, count)
        low = min(low, prefix)
        path_low = prefix
        for bit, (picked, bill) in zip(bits, base, strict=True):
            answered += int(bill > 0)
            extras += int(bill == 2)
            if bill == 0 and picked:
                no_check += 1
                if back:
                    wins += int(bit)
                    losses += int(not bit)
        loss = Counter()
        top = count
        for t in range(1, count + 1):
            paid, decisions = decide(observations, method, t)
            top = max(top, paid)
            floor, points = trace_payoff(changes, decisions)
            path_low = min(path_low, floor)
            for col in normal.keys() | points.keys():
                loss[col] = max(loss[col], normal[col] - points[col])
        worst = min(worst, path_low)
        broken += int(path_low < 0)
        for col, cost in loss.items():
            one[col] = max(one[col], cost)
        many.update(loss)
        max_single = max(max_single, top - count)
        max_path += top
        max_peak = max(max_peak, top)
    demand(votes == answered + extras, "charge")
    risks = {}
    for k, penalty, due in zip(
        PARTS, (Counter(), one, many), (votes, votes + max_single, max_path), strict=True
    ):
        result = [clean[j] - penalty[j] for j in range(192)]
        bad = [i for i in range(160) if result[i] < data["target"][i]]
        people = result[160:190]
        diff = Fraction(result[-1], data["unit"])
        cells = 32 - len({i // 5 for i in bad})
        gain = result[190]
        valid = not bad and min(people) >= 0 and gain >= data["target"][190] and diff > 0
        bottom = low if k == "clean" else worst
        risks[k] = dict(
            votes=due,
            peak=peak if k == "clean" else max_peak,
            cells=cells,
            protected=sum(v >= 0 for v in people),
            minimum=min(people),
            gain=gain,
            above=[diff.numerator, diff.denominator],
            prefix=bottom,
            score=valid,
            passed=bool(valid and due <= data["events"] and bottom >= 0),
        )
    return dict(
        asked=answered,
        seconds=extras,
        direct=no_check,
        return_direct=[wins, losses],
        admitted=selected,
        violating_paths=broken,
        risk=risks,
    )


def compare(rows):
    data = assess(rows)
    reports = {k: evaluate(data, k) for k in METHODS}
    a, b = reports["two"], reports["withdraw"]
    demand(
        a["risk"]["clean"]["gain"] - b["risk"]["clean"]["gain"]
        == a["return_direct"][0] - a["return_direct"][1],
        "attribution",
    )
    for name in ("two", "withdraw", "first", "pair", "confirm"):
        demand(reports[name]["violating_paths"] == 0, "prefix protection")
    return dict(events=data["events"], required=data["target"][190], methods=reports)


def read_part(path, meta):
    with gzip.open(path) as f:
        body = f.read(meta["events"] * 19 + 1)
    demand(
        len(body) == meta["events"] * 19 and hashlib.sha256(body).hexdigest() == meta["disputes"],
        "ledger",
    )
    return np.frombuffer(body, "u1").reshape(-1, 19)


def stages(old, mid, recent, last, fifth, sixth):
    rows, source = history(old, mid, recent, last)
    previous = EVIDENCE / "query-confirmation.json"
    ref = EVIDENCE / "selective-check.json"
    demand(
        digest(ref) == PARENT
        and digest(previous) == "679a98102a427cb2bedcdee857f0e3d361be3e92adbdba71242b8b441b09a222"
        and source == SOURCE,
        "previous",
    )
    a = read_part(fifth, json.loads(previous.read_bytes()))
    b = read_part(sixth, json.loads(ref.read_bytes()))
    return np.vstack([rows, a, b])


def compute(old, mid, recent, last, fifth, sixth, folder):
    demand(digest(ROOT / "research/SETTLED_CREDIT_PROTOCOL.md") == PROTOCOL, "protocol")
    earlier = stages(old, mid, recent, last, fifth, sixth)
    stamp = dict(protocol=PROTOCOL, prior=PARENT, har=SOURCE, draws=[[201, 224], [225, 248]])
    trace = json.loads((folder / "trace.json").read_bytes())
    demand(
        trace["selection"] == json.loads((folder / "selection.json").read_bytes()) == stamp, "selection"
    )
    later = read_part(folder / "opportunities.bin.gz", trace)
    demand(np.all((later[:, 2] >= 201) & (later[:, 2] <= 248)), "new draws")
    all_rows = np.vstack([earlier, later])
    cells = {}
    for i, key in enumerate(ARMS):
        summaries = []
        for n in range(10):
            where = (all_rows[:, 0] == i) & ((all_rows[:, 2].astype(int) - 9) // 24 == n)
            group = compare(all_rows[where])
            summaries.append(group)
            print(
                key, n, group["events"], group["methods"]["two"]["risk"]["single"]["passed"], flush=True
            )
        cells[key] = summaries
    ok = all(
        data["methods"]["two"]["risk"]["single"]["passed"] for arm in cells.values() for data in arm[8:]
    )
    return dict(
        schema="tfcd.settled-credit.v1",
        prior=PARENT,
        protocol=PROTOCOL,
        trace=trace,
        keys=list(IDENTIFIERS),
        layouts=cells,
        passed=ok,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("old", "mid", "recent", "last", "fifth", "sixth", "folder"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    write(args.folder / "settled-credit.json", compute(**vars(args)))
