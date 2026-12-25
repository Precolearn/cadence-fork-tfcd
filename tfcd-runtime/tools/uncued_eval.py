"""Split explicit retention, independent first decisions and continued unprompted return."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import hard_eval
import numpy as np
from fault_eval import demand
from learning_eval import recovery

from tfcd.artifacts import digest, fixture, write
from tfcd.session import AuditSession
from tfcd.solver import LIBRARY

R = Path(__file__).resolve().parents[1] / "research"
PROTOCOL = "699cc6cd2d9c8c78c20260f50b7b608169ec33d6787004908e783360863a40ff"
PRIOR = "c810477489aca37d91ffe59267cc91da145dda7e9db41f9282850135bee369c5"
HARD = "ce9d03b9f7170cfbce66ebdb5fa97c029b6ad827c30d9f64c550e4032060d725"
MODES = ("none", "replay", "consolidated")
ERRORS = (0, 1, 8, 16)
FROZEN = (
    "replay_budget",
    "named_a",
    "named_b",
    "last_a",
    "named_agree",
    "first_a",
    "local_a",
    "use_a",
    "use_b",
    "a_correct_at_a",
    "b_correct_at_b",
    "local_delivered",
)
LIVE = (
    "hits",
    "local_hits",
    "target_id",
    "target_hits",
    "first20",
    "by_42",
    "later",
    "not_reached",
    "worst_reached",
)
STEPS = 120


def prepare(har):
    model, x, y = fixture()
    train, ytr, _, test, yte, _ = hard_eval.load_har(har)
    banks = {"real": hard_eval.real_bank(train, ytr, test, yte)}
    for family in ("founder", "har"):
        for i, m in enumerate(model):
            if family == "founder":
                stim, answers, q, truth = x[i], y[i], x[i, 560:], y[i, 560:]
            else:
                stim, answers, q, truth, *_ = hard_eval.founder_pack(
                    "real", i, x, 20200 + i, banks, True, None
                )
            pre = stim[:420].copy()
            pre[300:] = pre[300:, [2, 3, 0, 1]]
            yield family, 200 + i, m, pre, answers[:420].astype(int), q[:120], truth[:120].astype(int)


def act(session, v, feedback, tick, mode, last):
    now = 1 + tick * 1_000_000
    decision = session.observe(v, feedback, release_ns=now, entered_ns=now, stamp_ns=now + 10)
    demand(not decision.detached and decision.tick == tick, "detached or wrong tick")
    work = 0 if mode == "none" else 1 if mode == "replay" else 4 if last == 2 else 0
    update = session.update(replay=work)
    demand((tick == 0) == (update is None) and len(decision.raw) == 128, "transition")
    raw = decision.raw + (update if update is not None else bytes(64))
    demand(len(raw) == 192, "wire length")
    local = int.from_bytes(raw[80:88], "little")
    demand(local in (0, 1) and 0 <= decision.context < 8, "frame")
    return decision, local, work, raw


def prefix(model, pre, y, mode, library):
    agent = AuditSession(model, guarded=mode == "consolidated", library=library)
    tape = bytearray()
    answer = None
    work = previous = 0
    ids = []
    for t, v in enumerate(pre):
        c, _, paid, record = act(agent, v, answer, t, mode, previous)
        tape.extend(record)
        work += paid
        previous = c.mode
        answer = bool(c.action == y[t])
        if t in (150, 290, 419):
            ids.append(c.context)
        if t in (159, 299, 419):
            saved = agent.checkpoint()
            tape.extend(len(saved[64:]).to_bytes(4, "little"))
            tape.extend(saved[64:])
            if mode == "consolidated":
                agent = AuditSession.restore(model, saved, library=library)
                demand(agent.checkpoint() == saved, "changed checkpoint")
    return agent, saved, answer, previous, work, ids, tape


def score_first(first, truth, ids):
    a, b, last, out, local, selected, used = first.T
    ca, cb = selected == ids[0], selected == ids[1]
    values = (
        a == truth,
        b != truth,
        last == truth,
        a == b,
        out == truth,
        local == truth,
        ca,
        cb,
        ca & (out == truth),
        cb & (out != truth),
        used != 0,
    )
    return [int(np.count_nonzero(v)) for v in values]


def score_live(data, truth, context):
    out, local, picked = data.T
    hits = out == truth
    chosen = picked == context
    step = recovery(hits)
    return [
        int(hits.sum()),
        int((local == truth).sum()),
        int(chosen.sum()),
        int((chosen & hits).sum()),
        int(hits[:20].sum()),
        step or 0,
    ]


def branch(model, pre, labels, q, y, mode, library):
    reference, state, previous, stage, work, ids, tape = prefix(model, pre, labels, mode, library)
    frozen = []
    for v in q:
        named = [reference.recall(v, i) for i in ids]
        single = AuditSession.restore(model, state, library=library)
        d, local, _, record = act(single, v, previous, 420, mode, stage)
        tape.extend(named)
        tape.extend(record)
        frozen.append([*named, d.action, local, d.context, int(d.local)])
    demand(reference.checkpoint() == state, "changed on recall")
    frozen = np.asarray(frozen)
    scores = [work, *score_first(frozen, y, ids)]
    rolling = {}
    paths = {}
    for which in (0, 1):
        truth = y ^ which
        for count in ERRORS:
            action = AuditSession.restore(model, state, library=library)
            feedback = previous
            prior = stage
            path = bytearray()
            records = []
            for j, v in enumerate(q):
                d, local, _, raw = act(action, v, feedback, 420 + j, mode, prior)
                if j == 0:
                    demand(
                        [d.action, local, d.context] == frozen[j, 3:6].tolist(), "different first trial"
                    )
                path.extend(raw)
                records.append((d.action, local, d.context))
                feedback = bool(d.action == truth[j]) ^ (j < count)
                prior = d.mode
            tape.extend(path)
            paths[which, count] = path
            rolling[f"{which}/{count}"] = score_live(np.asarray(records), truth, ids[which])
    for (which, count), path in paths.items():
        stop = 192 * (count + 1)
        demand(path[:stop] == paths[1 - which, 0][:stop], "mismatched reports before first evidence")
    return dict(ids=ids, scores=scores, rolling=rolling, trace=hashlib.sha256(tape).hexdigest()), tape


def combine(rows):
    frozen = np.array([item["scores"] for item in rows])
    results = {}
    for key in rows[0]["rolling"]:
        x = np.array([r["rolling"][key] for r in rows])
        reached = x[:, -1]
        summary = [
            *x[:, :5].sum(0),
            sum((reached > 0) & (reached <= 42)),
            sum(reached > 42),
            sum(reached == 0),
            max(reached),
        ]
        results[key] = dict(zip(LIVE, map(int, summary), strict=True))
    total = dict(zip(FROZEN, frozen.sum(0).tolist(), strict=True))
    confusion = sum(r["ids"][0] == r["ids"][1] for r in rows)
    return dict(same_ids=confusion, frozen=total, rolling=results, seeds=rows)


def run(har, folder, library=LIBRARY):
    demand(
        digest(R / "UNCUED_PROTOCOL.md") == PROTOCOL
        and digest(R / "evidence/memory.json") == PRIOR
        and digest(R / "evidence/hard.json") == HARD,
        "sealed inputs",
    )
    folder.mkdir(parents=True, exist_ok=False)
    all_rows = {k: {m: [] for m in MODES} for k in ("founder", "har")}
    trace = hashlib.sha256()
    with (
        (folder / "branches.bin.gz").open("xb") as out,
        gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0, compresslevel=4) as stream,
    ):
        for key, seed, model, pre, labels, q, y in prepare(har):
            demand(len(pre) == 420 and len(q) == len(y) == 120, "branch coverage")
            for mode in MODES:
                row, tape = branch(model, pre, labels, q, y, mode, library)
                all_rows[key][mode].append(row)
                stream.write(tape)
                trace.update(tape)
            print(key, seed, flush=True)
    charts = {name: {mode: combine(z) for mode, z in v.items()} for name, v in all_rows.items()}
    original = json.loads((R / "evidence/memory.json").read_bytes())["retention"]
    for mode, data in charts["founder"].items():
        t = data["frozen"]
        demand(
            dict(correct=t["named_a"], queries=20 * 120, replay_budget=t["replay_budget"])
            == original[mode],
            "old retention",
        )
    result = dict(
        schema="tfcd.uncued.v1",
        protocol=PROTOCOL,
        prior=PRIOR,
        hard=HARD,
        har=digest(har),
        trace=trace.hexdigest(),
        fields=list(FROZEN),
        rolling=["hits", "local_hits", "target_id", "target_hits", "first20", "recovery_or_zero"],
        tables=charts,
        passed=all(row["frozen"]["first_a"] >= 2280 for row in charts["founder"].values()),
    )
    write(folder / "uncued.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--library", type=Path, default=LIBRARY)
    opt = cli.parse_args()
    study = run(opt.har, opt.output, opt.library)
    print("Unprompted A retention", study["passed"])
