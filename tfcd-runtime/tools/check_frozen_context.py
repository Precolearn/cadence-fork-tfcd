"""Independently reconstruct the recipient split, native feedback, frozen banks and frontiers."""

import argparse
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from capacity_build import build, sources
from check_context_lock import ROOT, as_bits, bank, check, sample, validate
from check_expiry import Host
from check_vote_offset import DRAW, SIZES

from tfcd.artifacts import digest, fixture
from tfcd.session import native

COLUMNS = [
    "size",
    "settled",
    "previous",
    "ring",
    "teacher",
    "motor",
    "single",
    "single_h",
    "by_person",
    "by_person_h",
    "each",
    "each_h",
    "knn48",
    "knn64",
    "recent24",
    "recent48",
    "recent64",
]
LAYOUTS = {"native": 8, "dual24": 8, "original64": 3, "dual64": 3}

# The diagnostic returns five bits per question through the temporary recall entry only.
COMPONENTS = """        let ring = self.hot[context].votes(&key[..4]);
        let local = self.fallback.votes(&key[..4]);
        let both = self.votes(context, &key, true);
        let motor = |v: [f64; 2]| usize::from(
            v[1] + 0.12 * state.fired[1] > v[0] + 0.12 * state.fired[0]);
        Some(motor(both) | (usize::from(ring[1] > ring[0]) << 1)
            | (usize::from(both[1] > both[0]) << 2) | (motor(ring) << 3)
            | (usize::from(local[1] > local[0]) << 4))
"""


def compile_checks(folder, stamps):
    libs = {}
    for name in LAYOUTS:
        a, control = sources(name)
        start = a.index("        let v =", a.index("pub(crate) fn recall("))
        stop = a.index("    }\n\n    fn feedback", start)
        excerpt = a[start:stop]
        for k in ("full", "ring", "teacher", "motor", "local"):
            section = excerpt
            if k in ("ring", "motor"):
                section = section.replace("&key, true", "&key, false")
            if k in ("ring", "teacher"):
                section = section.replace(" + 0.12 * state.fired[1]", "").replace(
                    " + 0.12 * state.fired[0]", ""
                )
            if k == "local":
                section = "        let v = self.fallback.votes(&key[..4]);\n        Some(usize::from(v[1] > v[0]))\n"
            check(
                stamps[name + "-" + k]
                == dict(
                    actor=hashlib.sha256((a[:start] + section + a[stop:]).encode()).hexdigest(),
                    control=hashlib.sha256(control.encode()).hexdigest(),
                ),
                "capture source",
            )
        libs[name] = native(build(folder / name, a[:start] + COMPONENTS + a[stop:], control))
    return libs


def votes(features, labels, query, n):
    # Use the physical insertion slot only to settle equal distances.
    unit = features / np.linalg.norm(features, axis=1)[:, None]
    test = query / np.linalg.norm(query, axis=1)[:, None]
    return as_bits(
        weighted(unit[-n:], labels[-n:], test, np.arange(len(features) - n, len(features)) % n)
    )


def weighted(stored, labels, q, slots):
    order = slots.argsort()
    dot = stored[order] @ q.T
    ids = np.argsort(-dot, axis=0, kind="stable")[:3]
    values = np.take_along_axis(dot, ids, axis=0)
    return ((np.maximum(0.0, values - 0.7)) * (2 * labels[order][ids].astype(int) - 1)).sum(0) > 0


def serialized(state, q, capacity, c):
    # magic, actor fields, snapshot header, input matrix, readout, eight positive counts even with three context slots.
    words = np.frombuffer(state, dtype="<u8")
    check(words[0] == 0x5446434400050002 and words[1] == 681 and words[10] == 678, "wire header")
    first = 9 + 4 + 256 + 256 + 8
    width = 192 // capacity
    normal = q / np.linalg.norm(q, axis=1)[:, None]
    result = []
    for start, n in ((first + c * (2 + 5 * width), width), (first + capacity * (2 + 5 * width), 24)):
        count = int(words[start])
        check(0 <= count <= n, "hot size")
        entries = words[start + 2 : start + 2 + 5 * count].reshape(count, 5)
        code = entries[:, 4].astype(int) - 2
        check(set(code) <= {-2, -1, 1, 2}, "hot sign")
        label = np.isin(code, (-1, 2)).astype(int)
        result.append(as_bits(weighted(entries[:, :4].view("<f8"), label, normal, np.arange(count))))
    return result


def inspect(lib, model, x, y, q, old, cap):
    host = Host(lib, model, x, y)
    ch, ac, te = host.addr
    stamp = host.model.ctypes.data
    f = host.frame
    for t in range(681):
        tick = 1 + t * 1000000
        reward = 2 if t == 0 else int(f[11] == host.y[t - 1])
        check(
            lib.tfcd_begin(
                ch,
                ac,
                stamp,
                host.x.ctypes.data + (t % 680) * 32,
                t,
                1 << 63,
                tick,
                tick,
                reward,
                8000000,
                1,
                f,
            )
            == 0,
            "begin",
        )
        check(lib.tfcd_seal(ac, tick + 10, 8000000, 1, f) == 0, "seal")
        ok = lib.tfcd_microstep(ch, te, stamp, 1, 1 << 63, 0, host.record)
        check(ok == int(t != 0), "feedback")
        if ok:
            check(lib.tfcd_submit(ch, te, 1) == 0, "published")
        if t < 680:
            for pos, key in ((5, "context"), (10, "local"), (11, "action"), (12, "safe")):
                check(f[pos] == int(old[key][t]), "same trial")
    wire = host.state()
    c = int(f[5])
    count = int.from_bytes(wire[48:56], "little")
    check(c == old["final"] and 0 <= c < count <= cap, "selection")
    arr = np.ascontiguousarray(q, dtype="<f8")
    banks = []
    arms = {}
    for context in range(count):
        value = np.array(
            [lib.tfcd_recall(ac, stamp, arr.ctypes.data + 32 * i, context) for i in range(680)]
        )
        check(np.all((value >= 0) & (value < 32)), "query")
        banks.append(as_bits(value & 1))
        if context == c:
            arms = {
                key: as_bits((value >> i) & 1)
                for i, key in enumerate(("ring", "teacher", "motor", "local"), start=1)
            }
    check(
        lib.tfcd_recall(ac, stamp, arr.ctypes.data, count) == -1 and host.state() == wire, "bank boundary"
    )
    check(banks[c] == old["hold"], "held action")
    check([arms["ring"], arms["local"]] == serialized(wire, q, cap, c), "independent ring")
    return dict(
        last=int(old["context"][-1]),
        end=c,
        banks=banks,
        reads=arms,
        wire=hashlib.sha256(wire).hexdigest(),
    )


def allocation(har):
    with ZipFile(har) as z, ZipFile(io.BytesIO(z.read("UCI HAR Dataset.zip"))) as d:
        ids = np.array(list(map(int, d.read("UCI HAR Dataset/test/subject_test.txt").split())))
        labels = np.array(list(map(int, d.read("UCI HAR Dataset/test/y_test.txt").split())))
    return ids[np.isin(labels, (4, 5))]


def recipients(all_ids, labels, seed):
    chooser = np.random.default_rng([seed, 56])
    draw = np.concatenate([chooser.choice(np.where(labels == k)[0], 340, replace=False) for k in (3, 4)])
    order = chooser.permutation(len(draw))
    index = np.cumsum(np.isin(labels, (3, 4))) - 1
    return all_ids[index[draw[order]]].tolist()


def pick_scores(flags):
    before = [p[:20].count(True) for p in flags]
    after = [p[20:].count(True) for p in flags]
    picked = []
    for j in range(-1, 20):
        value = before.copy()
        if j != -1:
            for i, v in enumerate(flags):
                value[i] += -1 if v[j] else 1
        ix = 0
        for k, hits in enumerate(value):
            if hits > value[0] + 2 and hits > value[ix]:
                ix = k
        picked.append(ix)
    base = after[0]
    done = after[picked[0]]
    low = min(after[i] for i in picked)
    return dict(
        clean=done,
        worst=low,
        changed=int(picked[0] != 0),
        hurt=int(done < base),
        risk=int(low < base),
        fragile=int(len(set(picked)) > 1),
        uncertain=int(low < done),
        improved=int(done > base),
    )


def recheck(rows, name):
    people = defaultdict(Counter)
    total = Counter()
    second = Counter()
    meta = Counter()
    choices = Counter()
    logs = []
    for row in rows:
        actor = row["paths"][name]
        banks = actor["banks"]
        selected = actor["end"]
        chosen = banks[selected]
        local = actor["reads"]["local"]
        parts = defaultdict(list)
        for i, pid in enumerate(row["person"]):
            parts[str(pid)].append(i)
        y = row["truth"]
        readings = dict(
            **row["refs"],
            previous=banks[actor["last"]],
            settled=chosen,
            **{k: v for k, v in actor["reads"].items() if k != "local"},
        )

        def table(start, parts=parts, y=y, banks=banks, local=local, readings=readings):
            mask = [t for ids in parts.values() for t in ids[start:]]
            out = dict(size=len(mask))
            for k, z in readings.items():
                out[k] = sum(z[t] == y[t] for t in mask)
            for pool, s in ((banks, ""), ([*banks, local], "_h")):
                out["single" + s] = max(sum(z[t] == y[t] for t in mask) for z in pool)
                out["by_person" + s] = sum(
                    max(sum(z[t] == y[t] for t in ids[start:]) for z in pool) for ids in parts.values()
                )
                out["each" + s] = sum(any(z[t] == y[t] for z in pool) for t in mask)
            return out

        early = table(0)
        logs.append([early[k] for k in COLUMNS])
        total.update(early)
        second.update(table(20))
        meta.update(
            dict(
                histories=1,
                banks=len(banks),
                one=int(len(banks) == 1),
                move=int(actor["last"] != selected),
                missed=int(early["single"] != early["settled"]),
                recipients=len(parts),
                scored=sum(len(ids) > 20 for ids in parts.values()),
            )
        )
        for key, ids in parts.items():
            p = people[key]
            p["observed"] += len(ids)
            if len(ids) <= 20:
                p["size"] += 0
                continue
            p["size"] += len(ids) - 20
            for label, z in (
                ("settled", chosen),
                ("local", local),
                ("knn48", row["refs"]["knn48"]),
                ("knn64", row["refs"]["knn64"]),
            ):
                p[label] += sum(z[t] == y[t] for t in ids[20:])
            rivals = [z for i, z in enumerate(banks) if i != selected]
            for k, sourceset in (
                ("either", [chosen, local]),
                ("banks", [chosen, *rivals]),
                ("plus", [chosen, local, *rivals]),
            ):
                flags = [[z[t] == y[t] for t in ids] for z in sourceset]
                for f, v in pick_scores(flags).items():
                    choices[k + "_" + f] += v
                    p[k + "_" + f] += v
    effects = dict(
        motor_twice=total["motor"] + total["settled"] - total["ring"] - total["teacher"],
        teacher_twice=total["teacher"] + total["settled"] - total["ring"] - total["motor"],
    )
    passed = {
        k: choices[k + "_risk"] == 0 and choices[k + "_worst"] >= second["knn48"] and meta["scored"] > 0
        for k in ("banks", "either", "plus")
    }
    out = dict(
        full=dict(total),
        tail=dict(second),
        choices=dict(choices),
        meta=dict(meta),
        effects=effects,
        single_pass=total["single"] >= total["knn48"],
        passed=passed,
    )
    return dict(totals=out, rows=logs, people={k: dict(v) for k, v in people.items()})


def verify(har, history, folder, proof):
    saved = json.loads(proof.read_bytes())
    ref = ROOT / "research/evidence/vote-offset.json"
    parent = json.loads(ref.read_bytes())["trace"]
    traces = json.loads((folder / "visible.json").read_bytes())
    data = folder / "contexts.gz"
    plan = digest(ROOT / "research/FROZEN_CONTEXT_PROTOCOL.md")
    check(
        traces
        == dict(
            protocol=plan,
            parent=digest(ref),
            archive=digest(har),
            origin=digest(history),
            source=traces["source"],
            ledger=digest(data),
        ),
        "manifest",
    )
    check(
        parent["ledger"] == traces["origin"]
        and parent["har"] == traces["archive"]
        and len(traces["source"]) == 20,
        "sources",
    )
    models, raw, _ = fixture()
    owners = allocation(har)
    pool = bank(har)
    cases = {}
    with TemporaryDirectory() as tmp, gzip.open(history, "rt") as prior, gzip.open(data, "rt") as stream:
        libs = compile_checks(Path(tmp), traces["source"])
        for task in ("real", "repeat", "fresh1", "fresh2", "check1", "check2"):
            for world in ("reversing", "fixed"):
                tag = task + "/" + world
                logs = []
                print(tag, flush=True)
                for i, model in enumerate(models):
                    old = json.loads(next(prior))
                    rec = json.loads(next(stream))
                    check((old["track"], old["world"], old["index"]) == (task, world, i), "previous key")
                    block = sample(pool, raw, i, True, draw=DRAW[task])
                    validate(old, block, {}, capacities=SIZES)
                    x = block[0][0]
                    q = block[1][0]
                    y = old["truth"]
                    people = recipients(owners, pool[1][1], 200 + i + DRAW[task])
                    refs = {k: old["paths"][k]["hold"] for k in ("knn48", "knn64")}
                    refs.update(
                        {f"recent{n}": votes(x, np.array(list(y), int), q, n) for n in (24, 48, 64)}
                    )
                    arms = {
                        family: inspect(libs[family], model, x, y, q, old["paths"][family + "-base"], cap)
                        for family, cap in LAYOUTS.items()
                    }
                    check(all(a["reads"]["local"] == refs["recent24"] for a in arms.values()), "H replay")
                    check(
                        rec
                        == dict(
                            track=task,
                            world=world,
                            index=i,
                            truth=old["target"],
                            paths=arms,
                            person=people,
                            refs=refs,
                        ),
                        "row",
                    )
                    logs.append(rec)
                cases[tag] = {k: recheck(logs, k) for k in LAYOUTS}
                check(cases[tag] == saved["cells"][tag], "panel")
        check(stream.read() == "", "extra cases")
    check(
        saved
        == dict(
            schema="tfcd.frozen-context.v1",
            protocol=plan,
            parent=digest(ref),
            inputs=traces,
            fields=COLUMNS,
            primary="dual64",
            cells=cases,
        ),
        "report",
    )
    print(
        "Verified 960 frozen states, all contexts, recipient oracles, shifted reports and conditional scores."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("har", "history", "folder", "proof"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    verify(**vars(args))
