"""One retrospective channel fault per existing trace. No new policy decisions."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from check_local_selection import INDEX, load
from check_validity import require
from core_ablation_eval import put
from detector_audit import canonical
from local_selection import ADAPT, ARMS, Geometry, Proposal, Ticket, candidate, detect, settle
from local_selection_eval import BASE, BOOK, HOLD, WIDTH, inputs
from local_selection_scores import PEER_TRIGGERS, sha

from tfcd.artifacts import digest


def first_split(logs, ask):
    for j in ask:
        if len({int(a[j, 0]) for a in logs}) > 1:
            return int(j)
    return None


def corrupt(case, logs, honest):
    """Collapse the two groups by decoded label, not by their actual vote."""
    ask = np.flatnonzero(case.requested).tolist()
    j = first_split(logs, ask)
    if j is None:
        return None
    actions = [int(a[j, 0]) for a in logs]
    failures = [int(a[j + 4, 8]) - 1 for a in logs]
    y = int(case.y[j])
    require(set(actions) == {0, 1} and failures == [a ^ y for a in actions], "fault origin")
    # All-success decodes to each issued bit. A common bit *flip* instead
    # makes every arm decode 1-y, without any cross-arm divergence.
    require({a ^ (1 - f) for a, f in zip(actions, failures, strict=True)} == {1 - y}, "common flip")
    wrong = logs[failures.index(1)]
    bank = []
    geo = Geometry()
    mutated = []
    first_score = first_keep = witness = None
    for old, source in zip(honest, ask, strict=True):
        t = source + 4
        require(old[:3] == [t, source, int(case.y[source])], "original maturity")
        emitted = Proposal(*map(int, wrong[source, :5]))
        ticket = Ticket(source, tuple(case.x[source].tolist()), emitted)
        failed = 0 if source == j else int(wrong[t, 8]) - 1
        point = settle(ticket, t, failed)
        require(point.label == old[2] ^ int(source == j), "multiple changes")
        full = candidate(bank, point)
        s = detect(geo, full, t)
        bank = full[-s.keep :]
        scores = [list(pair) for pair in s.scores]
        if scores != old[4] and first_score is None:
            first_score = t
        if s.keep != old[5] and first_keep is None:
            first_keep = t
        if s.triggered != old[6] and witness is None:
            witness = dict(t=t, clean=[old[4], old[5]], fault=[scores, s.keep])
        if s.triggered:
            mutated.append(t)
    return dict(
        source=j,
        issued=actions,
        label=y,
        loss=first_score,
        keep=first_keep,
        witness=witness,
        triggers=mutated,
    )


def reconstruct(har, folder, rows):
    archive = folder / "independent/traces.gz"
    require(digest(archive) == load("local-clock")["independent"]["hashes"]["traces.gz"], "raw receipt")
    result = []
    with gzip.open(archive, "rb") as f:
        for case, row in zip(inputs(har), rows, strict=True):
            require(case.name == row["name"], "case")
            vectors = []
            for name in ARMS:
                key, arm, raw, events, _, _ = json.loads(f.readline())
                require(key == case.name and arm == name, "out of order")
                vectors.append(np.frombuffer(bytes.fromhex(raw), "u1").reshape(BASE + HOLD, WIDTH))
                if name in ADAPT:
                    require(canonical(events) == row["events"], "reference drift")
            require(sha(np.stack(vectors).tobytes()) == row["rows"], "unbound votes")
            result.append(corrupt(case, vectors[-3:], events))
        require(not f.read(1), "unseen stream")
    return dict(
        schema="tfcd.detector-channel.1",
        study=INDEX["local-selection"],
        checker=digest(Path(__file__)),
        rule="First audited split, one always-success receipt vs common inversion. Issued votes fixed.",
        rows=result,
    )


def compare(rows, faults):
    original = bytearray()
    altered = bytearray()
    changes = []
    for group, probe in zip(rows, faults, strict=True):
        base = set(group["triggers"])
        ticked = base
        require((probe is not None) == bool(group["discordant"]), "missing or invented split")
        if probe is not None:
            require(set(probe["issued"]) == {0, 1} and probe["label"] in (0, 1), "no disagreement")
            t = probe["source"] + 4
            ticked = set(probe["triggers"])
            require(
                probe["triggers"] == sorted(ticked) and all(13 <= q < BASE for q in ticked),
                "invalid pulse",
            )
            mismatch = sorted(ticked ^ base)
            w = probe["witness"]
            require((w is not None) == bool(mismatch), "missing witness")
            if mismatch:
                require(t <= probe["loss"] <= probe["keep"] <= w["t"] == mismatch[0], "time order")
                for branch, ticks in (("clean", base), ("fault", ticked)):
                    opts, n = w[branch]
                    require((n < opts[0][0]) == (w["t"] in ticks), "wrong trigger")
                    require(any(k == n for k, e in opts), "unknown length")
                    loss = dict(opts)[n]
                    require(
                        all(loss * k < e * n or (loss * k == e * n and n >= k) for k, e in opts), "choice"
                    )
                changes.append((group["name"], len(mismatch), mismatch[0] - t))
        original.extend(int(i in base) for i in range(BASE))
        altered.extend(int(i in ticked) for i in range(BASE))
    require(sha(original) == PEER_TRIGGERS, "honest trigger order")
    return changes, sha(altered)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--har", type=Path)
    p.add_argument("--study", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    require(
        (args.har is None) == (args.study is None) and (not args.output or args.study), "paired inputs"
    )
    rows = load("local-selection")["events"]
    if args.study:
        data = reconstruct(args.har, args.study, rows)
    if not args.output:
        saved = json.loads((BOOK / "evidence/detector-channel.json").read_bytes())
        if args.study:
            require(data == saved, "channel replay changed")
        data = saved
    require(
        data["study"] == INDEX["local-selection"] and data["checker"] == digest(Path(__file__)), "binding"
    )
    changes, fingerprint = compare(rows, data["rows"])
    if args.output:
        put(args.output, data)
    print(
        "One receipt fault, changed trigger paths",
        len(changes),
        "different ticks",
        sum(r[1] for r in changes),
        fingerprint,
    )


if __name__ == "__main__":
    main()
