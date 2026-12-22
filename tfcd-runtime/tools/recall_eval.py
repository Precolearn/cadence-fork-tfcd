"""Evaluate frozen, uncued native-context retrieval on paired sensor observations."""

import argparse
import base64
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import grounding_eval
import numpy as np
from learning_eval import advance

from tfcd.artifacts import digest, fixture
from tfcd.associations import Associations, FrozenRecall
from tfcd.journal import initialize, journal
from tfcd.session import AuditSession
from tfcd.trace import ensure

PROTOCOL = Path(__file__).resolve().parents[1] / "research/RECALL_PROTOCOL.md"
ORDERS = {"near": (0, 1, 2), "apart": (0, 7, 13), "alias": (0, 0, 2)}
METHODS = ("last", "recent", "merged", "agreement", "consensus", "hint")
PHASES = ((0, 160), (160, 300), (300, 420))
TASKS = ("A", "B", "C")


def pack(codes):
    a = np.asarray([2 if v is None else v for v in codes], dtype=np.uint8).reshape(-1, 4)
    return base64.b64encode(a @ np.array([1, 4, 16, 64], dtype=np.uint8)).decode("ascii")


def unpack(bits):
    a = np.frombuffer(base64.b64decode(bits, validate=True), dtype=np.uint8)
    data = ((a[:, None] >> np.array([0, 2, 4, 6])) & 3).reshape(3, 120)
    ensure((data != 3).all(), "invalid prediction")
    return data


def store(root, agent, model, memory):
    initialize(root)
    with journal(root) as f:
        r = f.publish(agent.next_tick, memory.checkpoint(agent))
    with journal(root, min_generation=1) as f:
        ensure(f.current == r and f.current.tick == 420, "missing native session")
        restored = FrozenRecall(model, f.current.data)
    return restored, dict(
        slots=memory.size,
        array=memory.nbytes,
        retained=memory.total,
        lost=memory.dropped,
        payload=len(r.data),
        file=len(r.encode()),
        hash=r.digest,
    )


def cue(v, phase):
    return v[[2, 3, 0, 1]] if phase == 2 else v


def trial(groups, model, x, y):
    agent = AuditSession(model, guarded=True)
    recent = Associations(merge=False)
    merged = Associations()
    reward = None
    counters = [Counter() for _ in PHASES]
    for role, (start, end) in enumerate(PHASES):
        for t in range(start, end):
            sensor = groups[role][(t - start) * 30 // (end - start)]
            action = advance(agent, cue(x[t], role), reward, t, 0)
            recent.observe(action, sensor, reward)
            merged.observe(action, sensor, reward)
            reward = bool(action.action == y[t])
            # Diagnostic label belongs to the evaluator. Never passed to Associations.
            if reward and t < 419:
                counters[role][action.context] += 1
    last = action.context
    hints = [min(z, key=lambda c: -z[c]) for z in counters]
    with tempfile.TemporaryDirectory() as folder:
        r, r_info = store(Path(folder) / "recent", agent, model, recent)
        m, m_info = store(Path(folder) / "merged", agent, model, merged)
    originals = (r.checkpoint(), m.checkpoint(), agent.checkpoint())
    codes = {name: [] for name in METHODS}
    for role in range(3):
        for j in range(120):
            v = cue(x[560 + j], role)
            body = groups[role][30 + j // 4]
            short = r.query(v, body)
            full = m.query(v, body)
            decisions = (
                agent.recall(v, last),
                short.combined,
                full.combined,
                full.agreed,
                full.without_cue,
                agent.recall(v, hints[role]),
            )
            for name, result in zip(METHODS, decisions, strict=True):
                codes[name].append(result)
    ensure(
        originals == (r.checkpoint(), m.checkpoint(), agent.checkpoint()), "state changed during recall"
    )
    return dict(
        last=last,
        hints=hints,
        confirmed=sum(sum(z.values()) for z in counters),
        recent=r_info,
        merged=m_info,
        native=hashlib.sha256(originals[-1]).hexdigest(),
        codes={k: pack(v) for k, v in codes.items()},
    )


def session_index(p, k):
    return (19 * p + k) % 20


def evaluate(x, models, commands, labels, *, pilot=False):
    groups = {name: [] for name in ORDERS}
    for p in range(1 if pilot else 8):
        for k in range(3 if pilot else 19):
            seed = session_index(p, k)
            for name, offsets in ORDERS.items():
                kinds = [(k + j) % 19 for j in offsets]
                row = trial([x[p, j] for j in kinds], models[seed], commands[seed], labels[seed])
                groups[name].append(dict(person=p + 1, start=k, model=seed + 200, kinds=kinds, **row))
        print("checked", p + 1, flush=True)
    return groups


def summary(results, y, *, pilot=False):
    out = {}
    signature = {}
    for name, rows in results.items():
        expected = 3 if pilot else 152
        ensure(len(rows) == expected, "session count")
        counts = {k: np.zeros((3, 3), dtype=int) for k in METHODS}
        for i, row in enumerate(rows):
            p, k = divmod(i, 19)
            seed = session_index(p, k)
            ensure(
                [row["person"], row["start"], row["model"]] == [p + 1, k, seed + 200]
                and row["kinds"] == [(k + j) % 19 for j in ORDERS[name]]
                and 0 < row["confirmed"] <= 419
                and row["last"] in range(8)
                and len(row["hints"]) == 3
                and all(c in range(8) for c in row["hints"])
                and len(row["native"]) == 64
                and set(row["codes"]) == set(METHODS),
                "wrong pairing",
            )
            ensure(
                row["native"] == signature.setdefault(seed, row["native"]),
                "sensor modified native training",
            )
            for mode in ("recent", "merged"):
                d = row[mode]
                ensure(
                    1 <= d["slots"] <= 64
                    and d["retained"] + d["lost"] == row["confirmed"]
                    and d["retained"] >= d["slots"]
                    and d["lost"] >= 0
                    and 0 < d["array"] < 65536
                    and d["payload"] + 100 == d["file"] <= 262144
                    and len(d["hash"]) == 64,
                    "bad archive",
                )
            targets = y[seed, 560:].astype(int)
            truth = np.stack([targets, 1 - targets, targets])
            for method, code in row["codes"].items():
                actual = unpack(code)
                if method in ("last", "consensus") or (name == "alias" and method != "hint"):
                    ensure(np.array_equal(actual[0], actual[1]), "exposed hidden context")
                tally = np.stack(
                    [
                        (actual == truth).sum(axis=1),
                        (actual == 1 - truth).sum(axis=1),
                        (actual == 2).sum(axis=1),
                    ],
                    axis=1,
                )
                counts[method] += tally
        out[name] = dict(
            scores={k: a.tolist() for k, a in counts.items()},
            hint_shared=sum(len(set(t["hints"])) < 3 for t in rows),
            correct=sum(t["confirmed"] for t in rows),
            memory={
                mode: dict(
                    max_bytes=max(r[mode]["file"] for r in rows),
                    array_bytes=max(r[mode]["array"] for r in rows),
                    max_slots=max(r[mode]["slots"] for r in rows),
                    lost=sum(r[mode]["lost"] for r in rows),
                )
                for mode in ("recent", "merged")
            },
        )
    return out


def audit(doc, *, pilot=False):
    ensure(
        doc["schema"] == "tfcd.associations.v1"
        and doc["source"] == grounding_eval.SHA
        and doc["pilot"] is pilot
        and doc["protocol"] == digest(PROTOCOL)
        and set(doc["results"]) == set(ORDERS)
        and not doc["hardware"],
        "broken experiment",
    )
    _, _, y = fixture()
    ensure(summary(doc["results"], y, pilot=pilot) == doc["totals"], "bad totals")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    bodies = grounding_eval.load(args.source)[0]
    models, x, y = fixture()
    results = evaluate(bodies, models, x, y, pilot=args.pilot)
    doc = dict(
        schema="tfcd.associations.v1",
        source=grounding_eval.SHA,
        protocol=digest(PROTOCOL),
        hardware=False,
        pilot=args.pilot,
        results=results,
        totals=summary(results, y, pilot=args.pilot),
    )
    audit(doc, pilot=args.pilot)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")), file=f)
    print(doc["totals"])


if __name__ == "__main__":
    main()
