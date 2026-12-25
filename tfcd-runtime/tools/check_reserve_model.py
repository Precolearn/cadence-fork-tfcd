"""Independent arithmetic for two deterministic feature sets and four selected-payoff traces."""

import argparse
import json
from decimal import Decimal as D
from decimal import localcontext
from pathlib import Path

from check_validity import ROOT, require, sha


def micro(q):
    return round(q * 1_000_000)


def start(shape, rule, a):
    cut = D(a) / 20
    c = 1 - cut
    held = D(0)
    for n in range(513):
        v = D(n + 1)
        mu = n / v / 4
        pad = 1 / v.sqrt()
        low = mu - pad
        if shape == "line":
            proposed = (2 - c) * low
            if rule == "separate":
                proposed = 2 * low - c * (mu + pad)
            total = (2 - c + n * cut) * low
        else:
            proposed = -c * (mu + pad) - 1 if rule == "separate" else -c * mu - (1 + c * c / v).sqrt()
            coeff = n * cut - c
            total = coeff * mu - (1 + coeff * coeff / v).sqrt()
        test = held + proposed
        if rule == "refresh":
            test = max(test, total)
        if test >= 0:
            return [n, micro(held), micro(test)]
        if n < 512:
            held += cut * max(0, low)
            if rule == "refresh":
                held = max(held, cut * (n + 1) * low)
    return [None, micro(held), None]


def follow(style, margin, a, feedback):
    # Orthogonal observations reduce to two counts, two sums and the number played.
    c = 1 - D(a) / 20
    known = [21, 21]
    hit = [0, 20]
    amount = D(margin)
    result = []
    books = []
    used = 0
    for t, signal in enumerate(feedback):
        if style == "last":
            go = feedback[t - 1] if t else 1
        elif style == "local":
            go = 0
        else:
            vh, vc = map(D, known)
            h, s = hit[0] / vh, hit[1] / vc

            def entire(n, depth=t + 1, h0=h, s0=s, sh=vh, sc=vc):
                u = (1 - c) * depth - n
                return margin + u * h0 + n * s0 - (u * u / sh + n * n / sc).sqrt()

            fee = (1 / vc + c * c / vh).sqrt()
            if style == "separate":
                fee = 1 / vc.sqrt() + c / vh.sqrt()
            test = amount + s - c * h - fee
            stay = amount + (1 - c) * max(0, h - 1 / vh.sqrt())
            if style == "refresh":
                test = max(test, entire(used + 1))
                stay = max(stay, entire(used))
            go = int(test >= 0)
            amount = test if go else stay
            require(amount >= 0, "negative certificate")
            books.append(amount)
        used += go
        result.append(go)
        known[go] += 1
        hit[go] += int(go == signal)
    return result, books


def rescore(name, answers, style, r, a, steady):
    labels = answers.copy()
    if name == "fault":
        labels[40] = 0
    moves, ledger = follow(style, r, a, labels)
    status = dict(
        choices="".join(map(str, moves)),
        segments=[sum(moves[:40]), sum(moves[40:100]), sum(moves[100:])],
        reports="".join(str(int(i == k)) for i, k in zip(moves, labels, strict=True)),
    )
    strict = relative = over = changed = None
    gain = wins = 0
    smallest = 99999
    residual = r * 20
    for t, (y, take) in enumerate(zip(answers, moves, strict=True)):
        if take != steady[t] and changed is None:
            changed = t
        wins += int(take == y)
        gain += take * (2 * y - 1)
        residual += take * (2 * y - 1) * 20 + (1 - y) * a
        smallest = min(smallest, residual)
        if gain < 0 and strict is None:
            strict = t
        if residual < 0 and relative is None:
            relative = t
        if ledger and ledger[t] * 20 > residual and over is None:
            over = t
    status.update(
        changed=changed,
        strict=strict,
        relative=relative,
        wins=wins,
        gain=gain,
        minimum=smallest,
        end=residual,
        first_local_after_40=moves.index(0, 40) - 40 if 0 in moves[40:] else None,
        first_shared_after_100=moves.index(1, 100) - 100 if 1 in moves[100:] else None,
    )
    if ledger:
        status.update(over=over, claims=list(map(micro, ledger)))
        if name == "fixed":
            require(over is None and relative is None, "fixed premise")
    return status


def verify(file):
    base = ROOT / "research"
    cases = {
        "fixed": [1] * 240,
        "fault": [1] * 240,
        "lasting": [1] * 40 + [0] * 200,
        "return": [1] * 40 + [0] * 60 + [1] * 140,
    }
    saved = json.loads(file.read_bytes())
    panels = {}
    first = {}
    methods = ["joint", "refresh", "separate"]
    with localcontext() as ctx:
        ctx.prec = 60
        for shape in ("apart", "line"):
            first[shape] = {f"{a}-{s}": start(shape, s, a) for s in methods for a in [0, 1]}
        for r in [0, 1]:
            for a in [0, 1]:
                group = {}
                for style in [*methods, "local", "last"]:
                    steady, _ = follow(style, r, a, cases["fixed"])
                    group[style] = {
                        name: rescore(name, word, style, r, a, steady) for name, word in cases.items()
                    }
                panels[f"{r}-{a}"] = group
    require(
        saved
        == dict(
            schema="tfcd.reserve-model.v1",
            protocol=sha(base / "RESERVE_MODEL_PROTOCOL.md"),
            parent=sha(base / "evidence/realized-reserve.json"),
            first=first,
            panels=panels,
        ),
        "model audit",
    )
    print(
        "Verified 12 first admissions, 19,200 selected actions and 11,520 claimed bounds at 60-digit precision."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    verify(**vars(p.parse_args()))
