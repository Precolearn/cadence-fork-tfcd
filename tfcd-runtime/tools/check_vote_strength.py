"""Verify the score frontier with pairwise contradictions, without reproducing the DP."""

import argparse
import hashlib
import json
import math
from bisect import bisect_left, insort
from collections import defaultdict
from pathlib import Path

import numpy as np
from check_context_lock import ROOT, bank, check, sample, votes
from check_late_audit import step
from check_validity import sha

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

PLAN = "9bbb5f3cd715aef3aab9121f6bbcf8f6e5f50c99617dc40e1ef00043cb78e0be"
PREVIOUS = "8dd1c7da584658512982bab02bddc33d958cca958760cdeeea453ceedfd82e39"


def conflicts(contests):
    """Each returned pair forces at least one error in any monotone decision."""
    order = sorted(range(len(contests)), key=lambda i: (contests[i][0], not contests[i][3]))
    available = []
    pairs = []
    for j in order:
        _, h, _, a_right = contests[j]
        if a_right:
            insort(available, (h, j))
        else:
            match = bisect_left(available, (h, -1))
            if match < len(available):
                _, i = available.pop(match)
                pairs.append((i, j))
    used = set()
    for i, j in pairs:
        a, h, _, win = contests[i]
        b, k, _, lost = contests[j]
        check(win and not lost and a <= b and h >= k, "non-conflicting pair")
        check(i not in used and j not in used, "reused witness")
        used.update([i, j])
    return pairs


def gap_ceiling(contests):
    if not contests:
        return 0
    gap = np.array([a - h for a, h, _, _ in contests])
    move = np.array([1 - 2 * int(success) for _, _, _, success in contests])
    order = np.argsort(gap)
    ends = np.r_[gap[order[1:]] != gap[order[:-1]], True]
    return int((move < 0).sum() + max(0, np.cumsum(move[order])[ends].max()))


def certify(entries):
    y, a, h, k48, k64, u, v, d = np.array(entries, dtype=np.int64).T
    changed = (u > v) & (a != h)
    contests = [(s, r, net, label == aa) for label, aa, hh, _, _, s, r, net in entries if aa != hh]
    grouped = sum(len(conflicts([p for p in contests if p[2] == i])) for i in range(-3, 4))
    common = int(np.count_nonzero((a == h) & (a == y)))
    ceiling = common + len(contests)

    def hits(action):
        return int(np.count_nonzero(action == y))

    return dict(
        n=len(entries),
        both=common,
        neither=len(entries) - ceiling,
        A=hits(a),
        H=hits(h),
        knn48=hits(k48),
        knn64=hits(k64),
        strong=hits(np.where(u > v, a, h)),
        three=hits(np.where(d > 0, a, h)),
        won=int(np.count_nonzero(changed & (a == y))),
        moved=int(changed.sum()),
        ties=int(np.count_nonzero((a != h) & (u == v))),
        threshold=common + gap_ceiling(contests),
        monotone=ceiling - len(conflicts(contests)),
        conditioned=ceiling - grouped,
        oracle=ceiling,
    )


def scalar_margin(x, labels):
    ring = [None] * 24
    out = []
    for t, point in enumerate(x.tolist()):
        scale = 1 / math.sqrt(sum(v * v for v in point))
        unit = [v * scale for v in point]
        eligible = []
        for sample0 in ring:
            if sample0 is None:
                continue
            stored, target = sample0
            sim = sum(v * w for v, w in zip(stored, unit, strict=True))
            if sim > 0.7:
                eligible.append((sim, target))
        eligible.sort(key=lambda entry: -entry[0])
        out.append(sum((sim - 0.7) / 0.3 * (1 if bit else -1) for sim, bit in eligible[:3]))
        ring[t % 24] = (unit, labels[t])
    return out


def replay(model, library, x, labels, refs, margins, sealed):
    agent = AuditSession(model, library=library, guarded=True)
    checksum = hashlib.sha256(np.asarray(x, dtype="<f8").tobytes())
    entries = []
    cutoff = 0
    for t in range(680):
        c = step(agent, x, labels[t - 1] if t else None, t)
        a, h = c.action, int.from_bytes(c.raw[80:88], "little")
        check(h == int(margins[t] > 0) == int(refs[2][t]) and c.local == (t < 2), "fallback vote")
        if sealed:
            check(
                (a, h, c.context, int(c.local))
                == tuple(int(sealed[k][t]) for k in ("action", "local", "context", "safe")),
                "native decisions",
            )
        if c.local:
            check(a == h, "safety override")
            cutoff = t + 1
        u = round(abs(c.margin) * 10**6)
        v = round(abs(margins[t]) * 10**6)
        net = sum(int(z[0] == z[1]) - int(z[0] == z[2]) for z in entries[max(cutoff, t - 3) : t])
        y, small, large = int(labels[t]), int(refs[0][t]), int(refs[1][t])
        checksum.update(bytes([y, a, h, c.context, int(c.local), small, large]))
        checksum.update(
            u.to_bytes(4, "little") + v.to_bytes(4, "little") + net.to_bytes(1, "little", signed=True)
        )
        entries.append((y, a, h, small, large, u, v, net))
    return checksum.hexdigest(), entries


def verify(har, ledger, folder):
    parent = ROOT / "research/evidence/native-choice.json"
    source = ROOT / "research/evidence/capacity.json"
    check(
        sha(parent) == PREVIOUS and sha(ROOT / "research/VOTE_STRENGTH_PROTOCOL.md") == PLAN, "protocol"
    )
    prev = json.loads(parent.read_bytes())
    check(sha(source) == prev["parent"] and sha(ledger) == prev["ledger"], "lineage")
    base = json.loads(source.read_bytes())
    check(sha(har) == base["har"], "HAR")
    libs = {}
    for name in ("native", "dual64"):
        check(
            {k: sha(folder / name / "src" / (k + ".rs")) for k in ("actor", "control")}
            == base["source"][name],
            "native sources",
        )
        libs[name] = folder / name / "target/release/libtfcd_s1.so"
    pool = bank(har)
    models, raw, _ = fixture()
    data = defaultdict(list)
    hashes = defaultdict(list)
    rows = [json.loads(line) for line in ledger.read_bytes().splitlines()]
    index = {(r["track"], r["world"], r["index"]): r["paths"] for r in rows}
    for task, seed in (("real", 20000), ("repeat", 25122508)):
        for i, model in enumerate(models):
            inputs = sample(pool, raw, i, True, draw=seed)
            for group, (x, classes) in zip(("train", "test"), inputs, strict=True):
                for world in ("fixed", "reversing"):
                    labels = classes.copy()
                    if world == "reversing":
                        labels[160:300] ^= 1
                        labels[420:560] ^= 1
                    refs = [a for a, _ in votes(x, labels, x[:0], lengths=(48, 64))]
                    margins = scalar_margin(x, labels)
                    for name, lib in libs.items():
                        key = "/".join((name, group, task, world))
                        original = index[task, world, i][name] if group == "train" else None
                        sha256, actions = replay(model, lib, x, labels, refs, margins, original)
                        hashes[key].append(sha256)
                        data[key].extend(actions[60:])
        print("Rebuilt scores and traces", task, flush=True)
    groups = {}
    for key, entries in data.items():
        check(len(entries) == 12400, "group length")
        groups[key] = {"all": certify(entries)}
        name, group, task, world = key.split("/")
        if world == "reversing":
            early = [r for j, r in enumerate(entries) if (j % 620) // 20 in (5, 12, 18, 25)]
            check(len(early) == 1600, "early sample")
            groups[key]["onset"] = certify(early)
        if group == "train":
            sealed = prev["arms"][name]["groups"][task + "/" + world]
            verify0 = groups[key]["all"]
            check(
                all(verify0[k] == v for k, v in sealed["solo"].items())
                and verify0["three"] == sealed["fixed"]["three"]
                and verify0["oracle"] == sealed["oracle"],
                "previous scores",
            )
    expected = dict(
        schema="tfcd.vote-strength.v1",
        protocol=PLAN,
        parent=PREVIOUS,
        ledger=sha(ledger),
        har=sha(har),
        streams=320,
        ticks=217600,
        groups=groups,
        traces=dict(hashes),
    )
    actual = json.loads((folder / "vote-strength.json").read_bytes())
    check(actual["traces"] == expected["traces"], "step hashes")
    check(actual == expected, "score bounds or independent pairs")
    print("Verified 320 streams and all unconditional and net-conditioned certificates")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for item in ("har", "ledger", "folder"):
        cli.add_argument(item, type=Path)
    args = cli.parse_args()
    verify(args.har, args.ledger, args.folder)
