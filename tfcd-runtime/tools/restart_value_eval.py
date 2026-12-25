"""Compare continuation against a fresh founder on the same worlds and reported labels."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import uncued_eval as prior
from fault_eval import demand
from hard_eval import Knn

from tfcd.artifacts import digest, write
from tfcd.session import AuditSession
from tfcd.solver import LIBRARY

STUDY = "e6d1b2f0700bfecb5f3cf64edb38d4cca5cb824ce94cd6da3a66dcc19b93b6b7"
BASE = "0796a109703632689a86926624adeeb6445a7b4d1012c6892a8184a673cf9cc4"
METHODS = ("continued", "fresh", "local", "fresh_local", "knn48", "fresh_knn48", "recent", "robust")
REPORT = prior.R / "evidence/uncued.json"
CASES = [(rule, d) for rule in range(2) for d in prior.ERRORS]


def votes(pre, old, samples, shown):
    carried = Knn()
    carried.mem = list(zip(pre[-48:], old[-48:].tolist(), strict=True))
    clean = Knn()
    replays = []
    for x, y in zip(samples, shown, strict=True):
        choices = []
        for machine in (carried, clean):
            a, _ = machine.act(x)
            choices.append(a)
            machine.learn(a == int(y))
        replays.append(choices)
    return np.asarray(replays)


def blank(m, values, observed, mode, library):
    state = AuditSession(m, guarded=mode == "consolidated", library=library)
    reward = None
    stage = 0
    output = bytearray()
    for j, x in enumerate(values):
        decision, _, _, record = prior.act(state, x, reward, j, mode, stage)
        demand(decision.local == (j < 2), "cold-start fallback")
        output.extend(record)
        reward = bool(decision.action == observed[j])
        stage = decision.mode
    return bytes(output)


def columns(frames):
    data = np.frombuffer(frames, "<u8").reshape(-1, 24)
    return data[:, [11, 10, 12]].astype(int).T


def unpack(tape):
    # Three serialized checkpoints interrupt the prefix; queries follow the last.
    pos = 0
    for length in (160, 140, 120):
        pos += length * 192
        raw = tape[pos - 3 * 192 : pos]
        size = int.from_bytes(tape[pos : pos + 4], "little")
        demand(48 <= size <= 65536 and size % 8 == 0, "checkpoint")
        pos += 4 + size
    pos += 120 * (3 + 192)
    demand(pos + len(CASES) * 120 * 192 == len(tape), "missing return")
    return raw, [tape[p : p + 120 * 192] for p in range(pos, len(tape), 120 * 192)]


def choices(a, h, reports, safety):
    demand(len(a) == len(h) == len(reports) == len(safety), "paired history")
    output = []
    leads = []
    recent = []
    for x, local_vote, y, forced in zip(a, h, reports, safety, strict=True):
        if forced:
            recent.clear()
        diff = sum(recent)
        leads.append(diff)
        output.append((x if diff > 0 else local_vote, x if diff > 2 else local_vote))
        if not forced:
            recent.append(int(x == y) - int(local_vote == y))
            recent = recent[-3:]
    return np.array(output), np.array(leads)


def assess(before, path, cold, extra, truth, reports):
    active, history, forced = columns(before + path)
    new, local, boot = columns(cold)
    demand(not forced.any() and boot[:2].all() and not boot[2:].any(), "unplanned fallback")
    policy, lead = choices(active, history, reports, forced)
    lead = lead[3:]
    s, h = active[3:], history[3:]
    picks = np.column_stack((s, new, h, local, extra, policy[3:]))
    scores = (picks == truth[:, None]).astype(int)
    billing = np.column_stack((extra, lead + 3)).astype("u1").tobytes()
    diff = s != h
    bins = np.zeros((7, 2), int)
    np.add.at(bins, (lead[diff] + 3, (h[diff] == truth[diff]).astype(int)), 1)
    both = [int(np.sum((~diff) & (s == truth))), int(np.sum((~diff) & (s != truth)))]
    demand(sum(both) + bins.sum() == len(truth), "disagreements")
    return dict(
        hits=scores.sum(0).tolist(),
        early=scores[:20].sum(0).tolist(),
        later=scores[2:].sum(0).tolist(),
        splits=bins.tolist(),
        same=both,
    ), billing


def combine(items):
    hits = np.array([v["hits"] for v in items])
    early = np.array([v["early"] for v in items])
    later = np.array([v["later"] for v in items])
    same = np.sum([v["same"] for v in items], axis=0)
    splits = np.sum([v["splits"] for v in items], axis=0)
    cap = int(same[0] + np.max(splits, axis=1).sum())
    total = hits.sum(0)
    demand(
        splits[:, 0].sum() + same[0] == total[0] and splits[:, 1].sum() + same[0] == total[2],
        "paired totals",
    )
    demand(same[0] + splits[:4, 1].sum() + splits[4:, 0].sum() == total[6], "recent score")
    demand(same[0] + splits[:6, 1].sum() + splits[6:, 0].sum() == total[7], "robust score")
    wins = hits[:, 0] - hits[:, 1]
    ranking = [int(sum(wins > 0)), int(sum(wins == 0)), int(sum(wins < 0))]
    return dict(
        hits=total.tolist(),
        early=early.sum(0).tolist(),
        later=later.sum(0).tolist(),
        paired=ranking,
        splits=splits.tolist(),
        same=same.tolist(),
        ceiling=cap,
        continued=bool(total[0] > total[1] and later[:, 0].sum() >= later[:, 1].sum()),
        recent=bool(total[6] > total[2] and total[6] >= total[4]),
        seeds=[v["hits"] for v in items],
    )


def run(har, output, library=LIBRARY):
    demand(
        digest(REPORT) == BASE and digest(prior.R / "RESTART_VALUE_PROTOCOL.md") == STUDY, "sealed trial"
    )
    parent = json.loads(REPORT.read_bytes())
    output.mkdir(parents=True, exist_ok=False)
    data = {f: {m: {f"{w}/{n}": [] for w, n in CASES} for m in prior.MODES} for f in parent["tables"]}
    raw = hashlib.sha256()
    matched = hashlib.sha256()
    with (
        (output / "restart.bin.gz").open("xb") as dst,
        gzip.GzipFile(filename="", mode="wb", fileobj=dst, mtime=0, compresslevel=4) as fp,
    ):
        for family, seed, m, pre, y, q, answers in prior.prepare(har):
            reported = {}
            near = {}
            for case in CASES:
                rule, delay = case
                shown = answers ^ rule
                shown[:delay] ^= 1
                reported[case] = shown
                near[case] = votes(pre, y, q, shown)
            for mode in prior.MODES:
                trace, tape = prior.branch(m, pre, y, q, answers, mode, library)
                demand(trace == parent["tables"][family][mode]["seeds"][seed - 200], "old raw return")
                matched.update(tape)
                prev, archive = unpack(tape)
                fresh = {}
                for case, current in zip(CASES, archive, strict=True):
                    rule, n = case
                    cold = blank(m, q, reported[case], mode, library)
                    fresh[case] = cold
                    scores, out = assess(
                        prev, current, cold, near[case], answers ^ rule, np.r_[y[-3:], reported[case]]
                    )
                    record = cold + out
                    raw.update(record)
                    fp.write(record)
                    data[family][mode][f"{rule}/{n}"].append(scores)
                for (rule, n), v in fresh.items():
                    stop = (n + 1) * 192
                    demand(v[:stop] == fresh[1 - rule, 0][:stop], "premature fresh divergence")
            print("Compared", family, seed, flush=True)
    demand(matched.hexdigest() == parent["trace"], "continued evidence")
    tables = {}
    for corpus, modes in data.items():
        groups = {
            k: {label: combine(rows) for label, rows in values.items()} for k, values in modes.items()
        }
        clean = [group[name] for group in groups.values() for name in ("0/0", "1/0")]
        tables[corpus] = dict(
            continued=sum(row["continued"] for row in clean),
            recent=sum(row["recent"] for row in clean),
            modes=groups,
        )
    write(
        output / "restart-value.json",
        dict(
            schema="tfcd.restart-value.v1",
            protocol=STUDY,
            parent=BASE,
            har=digest(har),
            trace=raw.hexdigest(),
            methods=list(METHODS),
            tables=tables,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--library", type=Path, default=LIBRARY)
    args = p.parse_args()
    run(args.har, args.output, args.library)
