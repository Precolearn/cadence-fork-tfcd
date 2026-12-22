"""A delayed auxiliary observation is not an extra correctness label."""

import argparse
import base64
import hashlib
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import grounding_eval
import numpy as np
import recall_eval
from learning_eval import advance

from tfcd.artifacts import digest, fixture
from tfcd.associations import Associations
from tfcd.grounding import describe
from tfcd.journal import initialize, journal
from tfcd.second_look import SecondLook, angular, combined
from tfcd.session import AuditSession
from tfcd.trace import ensure

PROTOCOL = Path(__file__).resolve().parents[1] / "research/SECOND_LOOK_PROTOCOL.md"
CASES = ("paired", "extra", "identical", "exchanged")
METHODS = ("primary", "angular", "both", "conditional")


def load(path):
    ensure(digest(path) == grounding_eval.SHA, "changed sensors")
    cues = np.empty((2, 8, 19, 60, 3, 80))
    cols = [9 * i + j for i in (0, 1, 3) for j in range(6)]
    with ZipFile(path) as source:
        for p in range(8):
            for k in range(19):
                for slot in range(60):
                    f = f"data/a{k + 1:02d}/p{p + 1}/s{slot + 1:02d}.txt"
                    with source.open(f) as stream:
                        a = np.loadtxt(stream, delimiter=",", usecols=cols)
                    ensure(a.shape == (125, 18), "wrong window shape")
                    sensor = a.reshape(125, 3, 6).transpose(1, 0, 2)
                    cues[0, p, k, slot] = np.stack([describe(v[:, :3]) for v in sensor])
                    cues[1, p, k, slot] = angular(sensor[:, :, 3:])
            print("loaded", p + 1, flush=True)
    return cues


def train(arrays, model, x, y):
    native = AuditSession(model, guarded=True)
    acc, gyro = Associations(), Associations()
    reward = None
    for role, (start, end) in enumerate(recall_eval.PHASES):
        for t in range(start, end):
            cue = recall_eval.cue(x[t], role)
            observed = advance(native, cue, reward, t, 0)
            j = (t - start) * 30 // (end - start)
            acc.observe(observed, arrays[0][role][j], reward)
            gyro.observe(observed, arrays[1][role][j], reward)
            reward = bool(observed.action == y[t])
    ensure(acc.total == gyro.total and acc.dropped == gyro.dropped == 0, "missing evidence")
    payload = combined(native, acc, gyro)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "saved"
        initialize(root)
        with journal(root) as wr:
            tx = wr.publish(420, payload)
        with journal(root, min_generation=1) as wr:
            ensure(wr.current == tx, "altered state")
            frozen = SecondLook(model, wr.current.data)
    return frozen, dict(
        hash=tx.digest,
        size=len(tx.encode()),
        native=hashlib.sha256(native.checkpoint()).hexdigest(),
        conflicts=list(frozen.conflicts),
    )


def queries(reader, arrays, x, swap):
    before = reader.checkpoint()
    forecasts = {k: [] for k in METHODS}
    reads = []
    for role in range(3):
        for j in range(120):
            i = 30 + j // 4
            raw = recall_eval.cue(x[560 + j], role)
            a = arrays[0][role][i]
            b = arrays[1][1 - role if swap and role < 2 else role][i]
            seen = []

            def extra(b=b, seen=seen):
                seen.append(True)
                return b

            decision = reader.query(raw, a, extra)
            p = reader.strict(raw, a)
            g = reader.strict(raw, b, rotation=True)
            ensure(
                int(decision.asked) == len(seen)
                and decision.asked == (p is None)
                and decision.action == (p if p is not None else g),
                "incorrect second read",
            )
            reads.append(decision.asked)
            for name, v in zip(METHODS, (p, g, p if p == g else None, decision.action), strict=True):
                forecasts[name].append(v)
    ensure(before == reader.checkpoint(), "modified memory")
    return dict(
        codes={k: recall_eval.pack(v) for k, v in forecasts.items()},
        requested=base64.b64encode(np.packbits(reads)).decode("ascii"),
    )


def run(cues, models, x, y, *, pilot=False):
    outputs = []
    for p in range(1 if pilot else 8):
        for k in range(3 if pilot else 19):
            seed = recall_eval.session_index(p, k)
            info = {}
            direct = (k, (k + 1) % 19, (k + 2) % 19)
            same = (k, k, direct[2])
            for name in CASES[:3]:
                bodies = direct if name == "paired" else same
                turns = same if name == "identical" else direct
                data = ([cues[0, p, j] for j in bodies], [cues[1, p, j] for j in turns])
                frozen, result = train(data, models[seed], x[seed], y[seed])
                info[name] = {**result, **queries(frozen, data, x[seed], False)}
                if name == "extra":
                    info["exchanged"] = {**result, **queries(frozen, data, x[seed], True)}
            outputs.append(dict(person=p + 1, start=k, model=seed + 200, results=info))
        print("checked", p + 1, flush=True)
    return outputs


def summary(records, y, prior, *, pilot=False):
    out = {}
    ensure(len(records) == (3 if pilot else 152), "different session count")
    for name in CASES:
        votes = {k: np.zeros((3, 3), dtype=int) for k in METHODS}
        count = [0, 0]
        n = unique = maximum = 0
        for i, item in enumerate(records):
            p, k = divmod(i, 19)
            s = recall_eval.session_index(p, k)
            ensure(
                item["person"] == p + 1
                and item["start"] == k
                and item["model"] == 200 + s
                and set(item["results"]) == set(CASES),
                "wrong sequence",
            )
            row = item["results"][name]
            ensure(
                row["native"] == prior["results"]["near"][i]["native"]
                and row["size"] <= 262144
                and len(row["hash"]) == 64
                and set(row["codes"]) == set(METHODS)
                and len(row["conflicts"]) == 2,
                "bad original task",
            )
            if name == "exchanged":
                refer = item["results"]["extra"]
                ensure(
                    row["hash"] == refer["hash"] and row["requested"] == refer["requested"],
                    "unpaired substitution",
                )
            maximum = max(maximum, row["size"])
            targets = y[s, 560:].astype(int)
            truth = np.stack([targets, 1 - targets, targets])
            second = np.unpackbits(
                np.frombuffer(base64.b64decode(row["requested"], validate=True), dtype=np.uint8)
            ).reshape(3, 120)
            n += int(second.sum())
            unique += int(second.reshape(-1, 4).any(axis=1).sum())
            decoded = {m: recall_eval.unpack(v) for m, v in row["codes"].items()}
            a, g, b, c = (decoded[m] for m in METHODS)
            ensure(
                np.array_equal(second, a == 2)
                and np.array_equal(b, np.where(a == g, a, 2))
                and np.array_equal(c, np.where(a == 2, g, a)),
                "different answers or reads",
            )
            for j, v in enumerate((a, g)):
                conflict = row["conflicts"][j]
                ensure(
                    type(conflict) is bool and (not conflict or np.all(v == 2)), "conflicting map used"
                )
                count[j] += int(conflict)
            for m, v in decoded.items():
                if name == "identical":
                    ensure(np.array_equal(v[0], v[1]), "hidden indicator")
                votes[m] += np.stack(
                    [(v == truth).sum(axis=1), (v == 1 - truth).sum(axis=1), (v == 2).sum(axis=1)], axis=1
                )
        out[name] = dict(
            scores={k: v.tolist() for k, v in votes.items()},
            queries=n,
            windows=unique,
            max_file=maximum,
            blocked=count,
        )
    return out


def audit(doc, prior, *, pilot=False):
    ensure(
        doc["schema"] == "tfcd.extra.v1"
        and doc["source"] == grounding_eval.SHA
        and doc["pilot"] is pilot
        and doc["protocol"] == digest(PROTOCOL),
        "wrong configuration",
    )
    _, _, y = fixture()
    ensure(summary(doc["records"], y, prior, pilot=pilot) == doc["totals"], "changed results")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--prior", type=Path, default=PROTOCOL.parent / "evidence/recall.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    prior = json.loads(args.prior.read_bytes())
    recall_eval.audit(prior)
    cues = load(args.source)
    model, x, y = fixture()
    rows = run(cues, model, x, y, pilot=args.pilot)
    doc = dict(
        schema="tfcd.extra.v1",
        source=grounding_eval.SHA,
        pilot=args.pilot,
        protocol=digest(PROTOCOL),
        records=rows,
        totals=summary(rows, y, prior, pilot=args.pilot),
    )
    audit(doc, prior, pilot=args.pilot)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
    for name, info in doc["totals"].items():
        print(name, info["scores"]["conditional"], info["blocked"], info["queries"])


if __name__ == "__main__":
    main()
