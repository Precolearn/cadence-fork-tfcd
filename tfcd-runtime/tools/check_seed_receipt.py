"""Replay the exact query schedule from matured result masks and independent forecast ranks."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from check_candidate_limit import people
from check_validity import ROOT, require, sha


def offers(n, y, options):
    word = 0
    for j in range(20, n):
        seen = (1 << (j - 4)) - 1
        ranks = [((a ^ y) & seen).bit_count() for a in options]
        wins = min(ranks)
        pick = options[0] if ranks[0] <= wins + 2 else options[ranks.index(wins)]
        word |= pick & (1 << j)
    return word >> 20


def schedule(n, wrong, alternative, method, budget):
    """Recompute each safe balance. Unknown proposals still outstanding are all losses."""
    paid = borrow = blocked = 0
    labels = []
    again = resume = 0
    for i in range(n):
        bit = 1 << i
        settled = (1 << max(i - 4, 0)) - 1
        known = paid & settled if method == "late" else paid
        floor = (
            (known & wrong).bit_count() + 2 * (settled & borrow & wrong).bit_count() - borrow.bit_count()
        )
        require(floor >= 0, "overdraft before choice")
        if method == "front":
            if i < budget:
                paid |= bit
        elif bit & alternative:
            veto = settled & borrow & ~wrong
            if floor >= 1 and not (method == "stop" and veto):
                borrow |= bit
                if veto:
                    again |= bit
                if blocked:
                    resume = 1
            elif paid.bit_count() < budget:
                paid |= bit
            else:
                blocked |= bit
        labels.append(1 if bit & paid else 2 if bit & borrow else 3 if bit & blocked else 0)
        if method != "front":
            through = 2 * bit - 1
            extra = (
                (paid & ~wrong).bit_count()
                + (blocked & through & ~wrong).bit_count()
                - (blocked & wrong).bit_count()
            )
            gap = (paid & wrong).bit_count() + 2 * (borrow & wrong).bit_count() - borrow.bit_count()
            raw = 2 * (alternative & through & wrong).bit_count() - (alternative & through).bit_count()
            require(gap == raw + extra and gap >= 0, "decomposition at prefix")
            if budget == n:
                require(gap >= raw, "unlimited should never trail proposal")
    return paid, borrow, again, resume, blocked, labels


def outcomes(n, home, truth, default, proposal, name, limit):
    error = home ^ truth
    q, u, again, resume, blocked, labels = schedule(n, error, home ^ proposal, name, limit)
    taken = home ^ u ^ (q & error)
    diff = taken ^ truth
    clean = n - diff.bit_count()
    total = q.bit_count()
    earns = (q & error).bit_count()
    win = (u & error).bit_count()
    loss = u.bit_count() - win
    own = n - error.bit_count()
    baseline = n - (default ^ truth).bit_count()
    now = after = 0
    for i in range(1, n + 1):
        mask = (1 << i) - 1
        after = min(after, ((default ^ truth) & mask).bit_count() - (diff & mask).bit_count())
        now = min(now, (u & mask & error).bit_count() - (u & mask & ~error).bit_count())
        require((diff & mask).bit_count() <= (error & mask).bit_count(), "prefix deficit")
    require(-now <= earns and own + earns + win - loss == clean, "value of queries")
    row = dict(
        score=clean,
        checked=total,
        active=int(bool(q)),
        worst=2 * total + int(bool(q)),
        paths=1 + 2 * total,
        direct=earns,
        paid_only=own + earns,
        net=win - loss,
        adjusted=clean - earns,
        won=win,
        lost=loss,
        reused=again.bit_count(),
        won_again=(again & error).bit_count(),
        lost_again=(again & ~error).bit_count(),
        declined=blocked.bit_count(),
        restarted=resume,
        free=int(bool(u)),
        ahead=int(clean > own),
        equal=int(clean == own),
        behind=int(clean < own),
        ahead_free=int(win > loss),
        equal_free=int(win == loss),
        behind_free=int(win < loss),
        prefix_free=int(now < 0),
        prefix_d=int(after < 0),
        behind_d=int(clean < baseline),
    )
    return row, now, after, bytes((taken >> j) & 1 for j in range(n)) + bytes(labels)


def check_ballots():
    # Only the original pair may contain the unique false vote. If there is a
    # third call, the observed disagreement has already consumed that vote.
    for t in (0, 1):
        for flip in (0, 1, 2):
            pair = [t ^ (flip == i) for i in (1, 2)]
            if pair[0] != pair[1]:
                pair.append(t)
            require(int(sum(pair) * 2 > len(pair)) == t and len(pair) == 2 + (flip != 0), "ballots")


def panel(group):
    totals = Counter()
    observed = []
    for i, who, n, y, opts, ref in group:
        change = offers(n, y, opts)
        n -= 20
        target = y >> 20
        default, h = opts[0] >> 20, opts[1] >> 20
        proposals = dict(rolling=change, knn48=ref >> 20, default=default, local=h)
        totals.update({k: n - (v ^ target).bit_count() for k, v in proposals.items()})
        proposals.update(front=h, late=change, stop=change)
        observed.append((bytes((i, who, n)), n, h, target, default, proposals))
    policies = {}
    for method in ("front", "default", "rolling", "knn48", "late", "stop"):
        for cap in (1, 4) if method in ("late", "stop") else (0, 1, 2, 4, 8, "all"):
            mark = hashlib.sha256()
            stats = Counter()
            low = lowest = peak = 0
            for address, n, h, target, default, proposals in observed:
                line, gap, late, log = outcomes(
                    n, h, target, default, proposals[method], method, n if cap == "all" else cap
                )
                stats.update(line)
                low = min(low, gap)
                lowest = min(lowest, late)
                peak = max(peak, line["worst"])
                mark.update(address + log)
            policies[f"{method}-{cap}"] = dict(
                stats, trace=mark.hexdigest(), floor=low, floor_d=lowest, peak=peak
            )
    return dict(scores=dict(totals), policies=policies)


def verify(folder, path):
    check_ballots()
    tape = folder / "contexts.gz"
    source = ROOT / "research/evidence/candidate-limit.json"
    old = json.loads(source.read_bytes())
    require(old["ledger"] == sha(tape), "source ledger")
    got = json.loads(path.read_bytes())
    by = {}
    with gzip.open(tape) as f:
        for chunk in f:
            r = json.loads(chunk)
            block = by.setdefault(r["track"] + "/" + r["world"], [])
            require(len(block) == r["index"], "identity")
            block.append(r)
    checked = {}
    for model in ("native", "dual64"):
        checked[model] = {}
        for label, group in by.items():
            cell = panel(list(people(group, model)))
            require(cell == got["cells"][model][label], model + "/" + label)
            checked[model][label] = cell
            print(model, label, "OK", flush=True)
    require(
        got
        == dict(
            schema="tfcd.seed-receipt.v1",
            parent=sha(source),
            protocol=sha(ROOT / "research/SEED_RECEIPT_PROTOCOL.md"),
            ledger=sha(tape),
            primary="rolling-1",
            cells=checked,
        ),
        "report",
    )
    print(
        "Verified paid and unverified gains, every counterfactual ledger and the effect of one bad ticket."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    verify(args.folder, args.path)
