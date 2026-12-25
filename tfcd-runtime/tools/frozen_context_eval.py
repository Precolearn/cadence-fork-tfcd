"""Read each frozen bank without writing a new lesson or replacing the native build."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import hard_eval as hard
import numpy as np
from capacity_build import build, replace_one, sources
from capacity_eval import DRAW
from context_lock_eval import ROOT, digits
from fault_eval import demand, save
from learning_eval import advance
from vote_offset_eval import BASE, DRAWS

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession

PLAN = "83ba703886ba1567f2a6f80d7190c0ec034e5ef1470c98e194179256fa96e12f"
PARENT = "759fb4ac9a8af70fecb32aa5a4896af721978544a57997ab388e3653ee1b810a"
DRAWS_ALL = dict(real=hard.FORMAL_SEED, repeat=DRAW, **DRAWS)
READS = ("full", "ring", "teacher", "motor", "local")


def reader(actor, mode):
    demand(mode in READS, "unknown component")
    if mode == "full":
        return actor
    if mode == "local":
        a = actor.index("        let v = self.votes(context, &key, true);")
        b = actor.index("\n    }", a)
        return replace_one(
            actor,
            actor[a:b],
            """        let v = self.fallback.votes(&key[..4]);
        Some(usize::from(v[1] > v[0]))""",
        )
    if mode in ("ring", "motor"):
        actor = replace_one(
            actor, "let v = self.votes(context, &key, true);", "let v = self.votes(context, &key, false);"
        )
    if mode in ("ring", "teacher"):
        actor = replace_one(
            actor, "v[1] + 0.12 * state.fired[1] > v[0] + 0.12 * state.fired[0]", "v[1] > v[0]"
        )
    return actor


def build_readers(out, old):
    versions = {}
    source = {}
    for family in BASE:
        lib = {}
        actor, control = sources(family)
        for mode in READS:
            root = out / (family + "-" + mode)
            lib[mode] = build(root, reader(actor, mode), control)
            stamp = {k: digest(root / "src" / (k + ".rs")) for k in ("actor", "control")}
            if mode == "full":
                demand(stamp == old["source"][family + "-base"], "baseline build")
            source[root.name] = stamp
        versions[family] = lib
        print("Built", family, flush=True)
    return versions, source


def normalized(x):
    sq = x * x
    return x * (1 / np.sqrt(sq[:, 0] + sq[:, 1] + sq[:, 2] + sq[:, 3]))[:, None]


def recent(x, y, q, n):
    # Same angular rule, physical ring position settles exact ties.
    ids = np.arange(len(x) - n, len(x))
    ids = ids[np.argsort(ids % n)]
    a = normalized(q)
    b = normalized(x[ids])
    v = sum(a[:, i, None] * b[None, :, i] for i in range(4))
    top = np.argsort(-v, axis=1, kind="stable")[:, :3]
    weights = (np.maximum(np.take_along_axis(v, top, axis=1), 0.7) - 0.7) / 0.3
    sign = y[ids[top]].astype(int) * 2 - 1
    return digits((weights * sign).sum(1) > 0)


def replay(model, lib, x, y, q, old):
    a = AuditSession(model, library=lib["full"], guarded=True)
    previous = None
    for t, z in enumerate(x):
        step = advance(a, z, previous, t, 0)
        last = step.context
        demand(
            (step.action, last, int(step.local), int.from_bytes(step.raw[80:88], "little"))
            == tuple(int(old[f][t]) for f in ("action", "context", "safe", "local")),
            "trace",
        )
        previous = step.action == int(y[t])
    t = len(x)
    settled = advance(a, x[0], previous, t, 0)
    end = settled.context
    check = a.checkpoint()
    words = np.frombuffer(check, dtype="<u8", offset=64)
    cap = int(words[6])
    demand(
        end == old["final"] == words[7] and cap == max(map(int, old["context"] + str(end))) + 1,
        "context index",
    )
    demand(words[1] == 681 and words[10] == 678, "visible history")
    banks = [digits(a.recall(point, k) for point in q) for k in range(cap)]
    demand(a.checkpoint() == check and banks[end] == old["hold"], "frozen baseline")
    modes = {}
    for k in READS[1:]:
        alt = AuditSession.restore(model, check, library=lib[k])
        demand(alt.checkpoint() == check, "state before read")
        modes[k] = digits(alt.recall(point, end) for point in q)
        demand(alt.checkpoint() == check, "read mutated state")
    return dict(last=last, end=end, banks=banks, reads=modes, wire=hashlib.sha256(check[64:]).hexdigest())


def inputs(zipfile):
    train, y, _, test, b, others = hard.load_har(zipfile)
    bank = hard.real_bank(train, y, test, b)
    with (
        ZipFile(zipfile) as z,
        ZipFile(io.BytesIO(z.read("UCI HAR Dataset.zip"))) as raw,
        raw.open("UCI HAR Dataset/test/subject_test.txt") as f,
    ):
        who = np.loadtxt(f, dtype=int)
    people = who[(b == hard.SIT) | (b == hard.STAND)]
    demand(set(people) == others and len(others) == 9, "test people")
    return bank, people


def capture(har, oldpath, out):
    prior = ROOT / "research/evidence/vote-offset.json"
    demand(
        digest(prior) == PARENT and digest(ROOT / "research/FROZEN_CONTEXT_PROTOCOL.md") == PLAN,
        "protocol",
    )
    old = json.loads(prior.read_bytes())["trace"]
    demand(digest(oldpath) == old["ledger"] and digest(har) == old["har"], "inputs")
    bank, people = inputs(har)
    models, raw, _ = fixture()
    out.mkdir(parents=True, exist_ok=False)
    libs, source = build_readers(out, old)
    target = out / "contexts.gz"
    with (
        gzip.open(oldpath, "rt") as data,
        target.open("xb") as f,
        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as writer,
    ):
        for track, seed in DRAWS_ALL.items():
            for world, _ in hard.WORLDS:
                print(track, world, flush=True)
                for i, model in enumerate(models):
                    oldrow = json.loads(next(data))
                    demand(
                        (oldrow["track"], oldrow["world"], oldrow["index"]) == (track, world, i), "order"
                    )
                    draw = 200 + seed + i
                    x, y, q, truth = hard.founder_pack(
                        "real", i, raw, draw, {"real": bank}, world == "reversing", None
                    )[:4]
                    ids = hard.draw_balanced(
                        bank[2], bank[3], np.random.default_rng([draw, hard.SEEDS["real_te"]])
                    )[2]
                    demand(
                        np.array_equal(q, bank[2][ids])
                        and digits(truth) == oldrow["target"]
                        and digits(y) == oldrow["truth"]
                        and hashlib.sha256(np.vstack([x, q]).astype("<f8").tobytes()).hexdigest()
                        == oldrow["input_sha256"],
                        "match",
                    )
                    refs = {k: oldrow["paths"][k]["hold"] for k in ("knn48", "knn64")}
                    refs.update({f"recent{n}": recent(x, y, q, n) for n in (24, 48, 64)})
                    record = {}
                    for family in BASE:
                        policy = replay(model, libs[family], x, y, q, oldrow["paths"][family + "-base"])
                        demand(policy["reads"]["local"] == refs["recent24"], "local recall")
                        record[family] = policy
                    row = dict(
                        track=track,
                        world=world,
                        index=i,
                        truth=digits(truth),
                        person=people[ids].tolist(),
                        refs=refs,
                        paths=record,
                    )
                    writer.write(
                        (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
                    )
    save(
        out / "visible.json",
        dict(
            protocol=PLAN,
            parent=PARENT,
            origin=old["ledger"],
            archive=old["har"],
            source=source,
            ledger=digest(target),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("har", "history", "out"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    capture(a.har, a.history, a.out)
