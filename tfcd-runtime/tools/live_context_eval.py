"""Read each then-visible context while preserving the original native learning run."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import hard_eval as hard
import numpy as np
from capacity_build import compile_variant
from context_lock_eval import ROOT, digits
from fault_eval import demand, save
from frozen_context_eval import DRAWS_ALL
from learning_eval import advance

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession

PLAN = "2a62f2f2d988e4b06735232b42022a288712d36f627a2dc006cfee1a2aadfff9"
PARENT = "759fb4ac9a8af70fecb32aa5a4896af721978544a57997ab388e3653ee1b810a"
LIMITS = {"native": 8, "dual64": 3}


def probes(model, lib, stream, truth, hold, old, width):
    reference = AuditSession(model, library=lib, guarded=True)
    reward = None
    banks = [[] for _ in range(width)]
    count = 0
    for t, point in enumerate(stream):
        step = advance(reference, point, reward, t, 0)
        local = int.from_bytes(step.raw[80:88], "little")
        demand(
            (step.action, step.context, int(step.local), local)
            == tuple(int(old[k][t]) for k in ("action", "context", "safe", "local")),
            "native reference",
        )
        count = max(count, step.context + 1)
        if t < 2:
            demand(step.local and step.action == local, "warm lease")
        else:
            demand(not step.local and count <= width, "context supply")
        for k, bank in enumerate(banks):
            action = reference.recall(point, k) if t >= 2 and k < count else local
            if k == step.context:
                demand(action == step.action, "read current")
            bank.append(action)
        # Use the local action as the sole observation. Its binary outcome
        # identifies the reference reward even if the two actions differ.
        local_paid = local == int(truth[t])
        reward = bool(local_paid == (local == step.action))
        demand(reward == (step.action == int(truth[t])), "reference feedback")
    final = advance(reference, stream[0], reward, len(stream), 0)
    demand(
        final.context == old["final"]
        and digits(reference.recall(x, final.context) for x in hold) == old["hold"],
        "held questions",
    )
    return dict(
        default=old["action"],
        home=old["local"],
        context=old["context"],
        banks=[digits(col) for col in banks],
        state=hashlib.sha256(reference.checkpoint()[64:]).hexdigest(),
    )


def train_data(har):
    tr, y, people, te, b, others = hard.load_har(har)
    with (
        ZipFile(har) as z,
        ZipFile(io.BytesIO(z.read("UCI HAR Dataset.zip"))) as data,
        data.open("UCI HAR Dataset/train/subject_train.txt") as f,
    ):
        owners = np.loadtxt(f, dtype=int)
    owners = owners[(y == hard.SIT) | (y == hard.STAND)]
    demand(set(owners) == people and len(people) == 21 and not people & others, "people")
    return hard.real_bank(tr, y, te, b), owners


def capture(har, history, out):
    parent = ROOT / "research/evidence/vote-offset.json"
    demand(
        digest(parent) == PARENT and digest(ROOT / "research/LIVE_CONTEXT_PROTOCOL.md") == PLAN,
        "protocol",
    )
    prior = json.loads(parent.read_bytes())["trace"]
    demand(prior["har"] == digest(har) and prior["ledger"] == digest(history), "pinned inputs")
    bank, owners = train_data(har)
    models, raw, _ = fixture()
    out.mkdir(parents=True, exist_ok=False)
    libs = {k: compile_variant(out, k) for k in LIMITS}
    source = {k: {s: digest(out / k / "src" / (s + ".rs")) for s in ("actor", "control")} for k in LIMITS}
    demand(all(v == prior["source"][k + "-base"] for k, v in source.items()), "native source")
    target = out / "live.gz"
    with (
        gzip.open(history, "rt") as before,
        target.open("xb") as binary,
        gzip.GzipFile(filename="", mode="wb", fileobj=binary, mtime=0) as writer,
    ):
        for label, seed in DRAWS_ALL.items():
            for world, reverse in hard.WORLDS:
                for i, model in enumerate(models):
                    old = json.loads(next(before))
                    demand((old["track"], old["world"], old["index"]) == (label, world, i), "line order")
                    draw = 200 + seed + i
                    x, y, q, v = hard.founder_pack("real", i, raw, draw, {"real": bank}, reverse, None)[
                        :4
                    ]
                    ids = hard.draw_balanced(
                        bank[0], bank[1], np.random.default_rng([draw, hard.SEEDS["real_tr"]])
                    )[2]
                    demand(
                        np.array_equal(bank[0][ids], x)
                        and digits(y) == old["truth"]
                        and digits(v) == old["target"]
                        and hashlib.sha256(np.vstack((x, q)).astype("<f8").tobytes()).hexdigest()
                        == old["input_sha256"],
                        "input order",
                    )
                    paths = {
                        k: probes(model, libs[k], x, y, q, old["paths"][k + "-base"], w)
                        for k, w in LIMITS.items()
                    }
                    demand(paths["native"]["home"] == paths["dual64"]["home"], "same H")
                    row = dict(
                        index=i,
                        track=label,
                        world=world,
                        truth=digits(y),
                        owners=owners[ids].tolist(),
                        knn=old["paths"]["knn48"]["action"],
                        paths=paths,
                    )
                    writer.write(
                        (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
                    )
                print(label, world, flush=True)
    save(
        out / "live.json",
        dict(
            protocol=PLAN,
            parent=PARENT,
            har=prior["har"],
            origin=prior["ledger"],
            source=source,
            ledger=digest(target),
        ),
    )


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    for name in ("har", "history", "out"):
        command.add_argument(name, type=Path)
    args = command.parse_args()
    capture(args.har, args.history, args.out)
