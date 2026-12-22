"""New groups arrive in waves. Freeze proposals and rollback records before revealing the test labels."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import dormant_eval
import numpy as np
import pocket_eval
import regions_eval
import wrist_data

from tfcd.artifacts import digest
from tfcd.dormant import Circuit, groups, permitted
from tfcd.evolve import info
from tfcd.journal import Record, initialize, journal
from tfcd.lineage import Batch, Lineage, publish
from tfcd.trace import ensure

PROTOCOL = Path(__file__).resolve().parents[1] / "research/LINEAGE_PROTOCOL.md"
CUT = {"waist": ([8], [2]), "pocket": ([6], [2]), "watch": ([10, 20], [3, 6])}


def split(data, kind):
    if kind == "waist":
        path = data / "har.zip"
        parts = regions_eval.waist(path)
        with (
            ZipFile(path) as outer,
            ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z,
            z.open("UCI HAR Dataset/train/subject_train.txt") as f,
        ):
            ids = np.loadtxt(f, dtype=int)
        who = [ids[np.isin(ids, p[2])] for p in parts[:2]]
    elif kind == "pocket":
        path = data / "motion.zip"
        parts = regions_eval.pocket(path)
        counts = {i: 0 for i in range(1, 17)}
        with ZipFile(path) as z:
            for (i, _, _), name in pocket_eval.files(z).items():
                if i <= 16:
                    counts[i] += 1 + (len(pocket_eval.accel(z, name)) - 128) // 64
        who = [np.repeat(p[2], [counts[i] for i in p[2]]) for p in parts[:2]]
    else:
        parts, quality = wrist_data.watch(data / "wisdm-uci.zip")
        counts = {v["person"]: sum(v["support"]) for v in quality}
        who = [np.repeat(p[2], [counts[i] for i in p[2]]) for p in parts[:2]]
    batches = []
    for (x, y, people), ids, cuts in zip(parts[:2], who, CUT[kind], strict=True):
        ensure(len(ids) == len(y), "lost people")
        chunks = []
        for persons in np.split(people, cuts):
            mask = np.isin(ids, persons)
            chunks.append(Batch(x[mask], y[mask], ids[mask]))
        batches.append(chunks)
    return list(zip(*batches, strict=True)), parts[-1]


def signature(m):
    return hashlib.sha256(m.pack()).hexdigest()


def details(batch):
    return dict(groups=sorted(set(batch.who.tolist())), support=np.bincount(batch.labels).tolist())


def play(kind, cohorts, root, *, wrong):
    path = root / ("swapped" if wrong else "regular")
    path.mkdir(mode=0o700)
    store = path / "journal"
    initialize(store)
    outputs = []
    for i, (train, check) in enumerate(cohorts[:2] if wrong else cohorts):
        prior = None
        with journal(store, min_generation=i) as owner:
            if i:
                prior = Lineage.load(owner.current, kind)
            if i == 1 and wrong:

                def shift(b):
                    return Batch(b.x, (b.labels + 1) % groups(kind), b.who)

                train, check = shift(train), shift(check)
            result = publish(owner, kind, train, check)
        with journal(store, min_generation=i + 1) as owner:
            current = Lineage.load(owner.current, kind)
            stats = info(owner.current, kind)
            raw = owner.current.encode()
        protected = None
        if prior is not None:
            if result.accepted:
                protected = hashlib.sha256(current.rollback().current.encode()).hexdigest()
                ensure(
                    current.rollback().current.encode() == prior.current.encode(),
                    "incomplete restoration",
                )
            else:
                ensure(
                    current.current.encode() == prior.current.encode(), "failed proposal modified actor"
                )
        with (path / f"{i}.bin").open("xb") as f:
            f.write(raw)
        with (path / f"{i}.net").open("xb") as f:
            f.write(result.candidate.pack())
        row = dict(
            status=stats,
            practice=details(train),
            review=details(check),
            gate=result.summary(),
            reverted=protected,
            model=signature(current.current.model),
            revision=hashlib.sha256(current.current.encode()).hexdigest(),
        )
        outputs.append((row, current.current.model, result.candidate))
    return outputs


def run(data, kind, root):
    cohorts, test = split(data, kind)
    return survey(cohorts, test, kind, root)


def survey(cohorts, test, kind, root):
    x, y, people = test
    directory = root / kind
    directory.mkdir(mode=0o700)
    runs = {key: play(kind, cohorts, directory, wrong=key == "swapped") for key in ("regular", "swapped")}
    out = dict(people=people, labels=dormant_eval.codes(y))
    for key, rows in runs.items():
        out[key] = []
        for row, accepted, trial in rows:
            row.update(
                accepted=dormant_eval.assess(accepted, x, y), candidate=dormant_eval.assess(trial, x, y)
            )
            out[key].append(row)
    return out


def verify_files(root, kind, name, index, row):
    path = root / kind / name
    tx = Record.decode((path / f"{index}.bin").read_bytes())
    trial = Circuit.restore((path / f"{index}.net").read_bytes(), kind)
    current = Lineage.load(tx, kind)
    ensure(
        row["status"] == info(tx, kind)
        and row["gate"]["proposal"] == signature(trial)
        and current is not None
        and row["model"] == signature(current.current.model)
        and row["revision"] == hashlib.sha256(current.current.encode()).hexdigest(),
        "archived actor mismatch",
    )
    if row["reverted"]:
        ensure(
            hashlib.sha256(current.rollback().current.encode()).hexdigest() == row["reverted"],
            "old examples lost",
        )
    return tx


def verify(kind, case, previous, root=None):
    k = groups(kind)
    cuts = CUT["watch" if kind == "watch-time" else kind]
    y = dormant_eval.read_codes(case["labels"], previous["size"][2], k)
    ensure(
        case["people"] == previous["subjects"][2] and case["labels"] == previous["labels"],
        "different test",
    )
    ensure(case["regular"][0] == case["swapped"][0], "changed first cohort")
    for mode in ("regular", "swapped"):
        n = 2 if mode == "swapped" else len(cuts[0]) + 1
        rows = case[mode]
        ensure(len(rows) == n, "missing step")
        parent = Record(0, 0, 0, bytes(32), b"")
        for i, row in enumerate(rows):
            for j, key in enumerate(("practice", "review")):
                expected = np.split(previous["subjects"][j], cuts[j])[i].tolist()
                ensure(
                    row[key]["groups"] == expected
                    and len(row[key]["support"]) == k
                    and min(row[key]["support"]) > 0,
                    "changed source subjects",
                )
            gate = row["gate"]
            stats = row["status"]
            ensure(
                gate["population"] == row["review"]["support"]
                and stats["generation"] == i + 1
                and stats["physical_authority"] is False
                and stats["bytes"] <= 262144
                and stats["kept_for_fit"] <= k * 11
                and stats["kept_for_review"] <= k * 5,
                "capacity or label leakage",
            )
            if i == 0:
                gains = kept = True
                ensure(
                    not any(gate[t] for t in ("prior", "review", "before", "after")),
                    "unearned experience",
                )
            else:
                gains = permitted(
                    tuple(gate["validation"]), tuple(gate["prior"]), tuple(gate["population"])
                )
                kept = sum(gate["after"]) >= sum(gate["before"]) and all(
                    (a - b) * 20 <= m
                    for a, b, m in zip(gate["before"], gate["after"], gate["review"], strict=True)
                )
                ensure(
                    all(0 < b <= 5 for b in gate["review"])
                    and sum(gate["review"]) == rows[i - 1]["status"]["kept_for_review"],
                    "bad incumbent",
                )
                if gains and kept:
                    ensure(row["reverted"] == rows[i - 1]["revision"], "missing rollback")
                else:
                    ensure(
                        row["revision"] == rows[i - 1]["revision"] and not row["reverted"],
                        "changed old revision",
                    )
            ensure(
                gate["improved"] == gains
                and gate["retained"] == kept
                and gate["accepted"] == (gains and kept),
                "wrong decision",
            )
            expect, program = (
                (row["candidate"], gate["proposal"])
                if gains and kept
                else (rows[i - 1]["accepted"], rows[i - 1]["model"])
            )
            ensure(row["accepted"] == expect and row["model"] == program, "wrong active circuit")
            for role in ["accepted", "candidate"]:
                dormant_eval.check_score(row[role], y, k)
            if root:
                tx = verify_files(root, kind, mode, i, row)
                ensure(bytes.fromhex(parent.digest) == tx.parent, "broken lineage")
                parent = tx
        if root:
            ensure(
                (root / kind / mode / "journal/state").read_bytes() == parent.encode(),
                "wrong terminal program",
            )
    a, b = case["regular"][1], case["swapped"][1]
    for key in ("practice", "review"):
        ensure(np.roll(a[key]["support"], 1).tolist() == b[key]["support"], "unchanged shifted labels")


def audit(doc, prior, root=None):
    ensure(
        doc["schema"] == "tfcd.lineage.v1"
        and doc["protocol"] == digest(PROTOCOL)
        and doc["sources"] == prior["sources"]
        and set(doc["profiles"]) == set(CUT),
        "wrong protocol",
    )
    for kind in CUT:
        verify(kind, doc["profiles"][kind], prior["profiles"][kind], root)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--prior", type=Path, default=PROTOCOL.parent / "evidence/dormant.json")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    prior = json.loads(args.prior.read_bytes())
    dormant_eval.audit(prior)
    args.output.mkdir(mode=0o700)
    doc = dict(schema="tfcd.lineage.v1", protocol=digest(PROTOCOL), sources=prior["sources"], profiles={})
    for name in CUT:
        case = run(args.data, name, args.output)
        verify(name, case, prior["profiles"][name], args.output)
        doc["profiles"][name] = case
        print(
            name,
            [
                (r["gate"]["accepted"], r["accepted"]["hits"], r["candidate"]["hits"])
                for r in case["regular"]
            ],
            case["swapped"][1]["gate"]["accepted"],
            flush=True,
        )
    audit(doc, prior, args.output)
    with (args.output / "lineage.json").open("x", encoding="utf-8") as f:
        print(json.dumps(doc, separators=(",", ":"), sort_keys=True, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
