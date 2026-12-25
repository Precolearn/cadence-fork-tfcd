"""Causal context intervention on the original hard tasks, with no replacement of the native package."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import hard_eval as hard
import numpy as np
from applicability_models import Neighbors
from context_lock_build import ARMS, ROOT, libraries
from fault_eval import demand, save
from learning_eval import SWITCHES, advance

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession

PLAN = "193888ca8bec625eb1ec23ef7fe3ee81ee4eaf8d665ff434b1120031cb922402"
CONTROL = "ce9d03b9f7170cfbce66ebdb5fa97c029b6ad827c30d9f64c550e4032060d725"
STUDY = ROOT / "research/CONTEXT_LOCK_PROTOCOL.md"
HARD = ROOT / "research/evidence/hard.json"
SEED = 25122503


def digits(values):
    return "".join(str(int(x)) for x in values)


def run_native(model, library, x, y, q, *, restart=False):
    session = AuditSession(model, library=library, guarded=True)
    actions, contexts, safe, local = [], [], [], []
    response = None
    replica = None
    for t, point in enumerate(x):
        if t == 128 and restart:
            replica = AuditSession.restore(model, session.checkpoint(), library=library)
        choice = advance(session, point, response, t, 0)
        if replica is not None:
            other = advance(replica, point, response, t, 0)
            demand(choice.raw == other.raw, "restart changed a decision")
        contexts.append(choice.context)
        actions.append(choice.action)
        safe.append(choice.local)
        local.append(struct.unpack_from("<Q", choice.raw, 80)[0])
        response = choice.action == int(y[t])
    last = advance(session, x[0], response, len(x), 0)
    frozen = last.context
    before = session.checkpoint()
    if replica is not None:
        tail = advance(replica, x[0], response, len(x), 0)
        demand(tail.raw == last.raw and replica.checkpoint() == before, "restart changed final state")
    hold = digits(session.recall(question, frozen) for question in q)
    demand(before == session.checkpoint(), "recall changed the model")
    return dict(
        action=digits(actions),
        context=digits(contexts),
        local=digits(local),
        safe=digits(safe),
        hold=hold,
        final=frozen,
    )


def run_knn(x, y, q, size):
    policy = Neighbors(size)
    decisions = []
    for t, point in enumerate(x):
        vote = policy.predict(point)
        decisions.append(vote)
        policy.learn(point, vote, vote == int(y[t]))
    return dict(action=digits(decisions), hold=digits(policy.predict(v) for v in q))


def context_f1(regime, ctx):
    # For each regime, match the best single context, then average across regimes.
    scores = []
    for r in np.unique(regime):
        cur = regime == r
        scores.append(
            max(
                2 * int(np.sum(cur & (ctx == c))) / (int(cur.sum()) + int(np.sum(ctx == c)))
                for c in np.unique(ctx)
            )
        )
    return sum(scores) / len(scores)


def score(row, *, intervention=True):
    truth = row["truth"]
    n = len(truth)
    tick = np.arange(n)
    mask = tick >= hard.WARM
    reverse = row["world"] == "reversing"
    after = np.zeros(n, dtype=bool)
    regime = np.zeros(n, dtype=int)
    if reverse:
        for start in SWITCHES:
            after[start : start + 20] = True
            regime[start:] ^= 1
    counts = {}
    for name, log in row["paths"].items():
        hits = np.array([a == y for a, y in zip(log["action"], truth, strict=True)])
        data = dict(
            correct=int(hits[mask].sum()),
            first20=int(hits[after].sum()),
            rest=int(hits[mask & ~after].sum()),
        )
        if "hold" in log:
            data["holdout"] = sum(a == y for a, y in zip(log["hold"], row["target"], strict=True))
        if "context" in log:
            ctx = np.array(list(log["context"]), dtype=int)
            if intervention and name != "native":
                demand(np.array_equal(ctx, regime) and log["final"] == 0, "incorrect intervention")
            data.update(
                contexts=len(set(log["context"])),
                switches=int(np.sum(ctx[1:] != ctx[:-1])),
                f1=context_f1(regime[mask], ctx[mask]),
            )
        counts[name] = data
    return counts


def paired(scores, other, *, main="cue", seed=SEED):
    differences = np.array([row[main]["correct"] - row[other]["correct"] for row in scores])
    passes = np.random.default_rng(seed).integers(0, len(scores), (10000, len(scores)))
    interval = np.percentile(differences[passes].sum(1), (2.5, 97.5))
    denom = len(scores) * (hard.TICKS - hard.WARM)
    return dict(
        delta=int(differences.sum()) / denom,
        ci95=(interval / denom).tolist(),
        wins=int(sum(differences > 0)),
        ties=int(sum(differences == 0)),
        losses=int(sum(differences < 0)),
    )


def aggregate(scores, *, main="cue", seed=SEED, others=("native", "knn48")):
    total = {}
    for policy, results in scores[0].items():
        sums = {key: sum(row[policy][key] for row in scores) for key in results}
        if "f1" in sums:
            sums["f1"] /= len(scores)
        total[policy] = sums
    return dict(
        scores=scores,
        totals=total,
        contrasts={other: paired(scores, other, main=main, seed=seed) for other in others},
    )


def replay(model, pack, libs, track, world, index, reverse):
    x, y, q, target = pack[:4]
    paths = {name: run_native(model, libs[name, reverse], x, y, q) for name in ARMS}
    original = paths["native"]
    for entry in paths.values():
        demand(entry["local"] == original["local"], "independent fallback changed")
        demand(entry["safe"] == "11" + "0" * (len(y) - 2), "safety path changed")
    paths["local"] = dict(action=original["local"])
    for size in (24, 48):
        paths[f"knn{size}"] = run_knn(x, y, q, size)
    return dict(
        track=track,
        world=world,
        index=index,
        paths=paths,
        truth=digits(y),
        target=digits(target),
        input_sha256=hashlib.sha256(x.astype("<f8").tobytes() + q.astype("<f8").tobytes()).hexdigest(),
    )


def evaluate(har, out):
    demand(digest(STUDY) == PLAN and digest(HARD) == CONTROL, "changed source or protocol")
    models, raw, _ = fixture()
    train, tr, _, test, te, _ = hard.load_har(har)
    banks = dict(real=hard.real_bank(train, tr, test, te))
    sealed = json.loads(HARD.read_bytes())["tracks"]
    out.mkdir(parents=True, exist_ok=False)
    libs = libraries(out)
    cells = {}
    events = out / "events.jsonl"
    with events.open("x", encoding="utf8", newline="\n") as f:
        for track in ("real", "margin"):
            for world, reverse in hard.WORLDS:
                scores = []
                for i, model in enumerate(models):
                    pack = hard.founder_pack(
                        track, i, raw, 200 + i + hard.FORMAL_SEED, banks, reverse, None
                    )
                    row = replay(model, pack, libs, track, world, i, reverse)
                    counts = score(row)
                    for name, ref in (("native", "native_on"), ("knn48", "knn")):
                        target = sealed[track][world]["rows"][ref][i]
                        demand(
                            counts[name]["correct"] == target["correct_60"]
                            and counts[name]["holdout"] == target["holdout"],
                            "control drift",
                        )
                    scores.append(counts)
                    print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=f)
                cells[track + "/" + world] = aggregate(scores)
                print(
                    track,
                    world,
                    {k: v["correct"] for k, v in cells[track + "/" + world]["totals"].items()},
                    flush=True,
                )
    met = all(cells["real/" + w]["contrasts"]["knn48"]["delta"] >= 0 for w, _ in hard.WORLDS)
    save(
        out / "context-lock.json",
        dict(
            cells=cells,
            oracle_reaches_knn=met,
            protocol=PLAN,
            hard=CONTROL,
            har=digest(har),
            ledger=digest(events),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    evaluate(args.har, args.out)
