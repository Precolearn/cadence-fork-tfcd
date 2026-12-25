"""Rebuild each veto using previous paid actions and an explicit tree of possible single faults."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from check_paired_receipt import split_rows
from check_personal_limit import lower, paths, summary
from check_qualified_check import SHA, SOURCE, offers, verify_group
from check_query_cost import prepare
from check_validity import ROOT, require, sha

MODES = ["one", "veto", "repeat", "clear", "pool", "uncapped"]


def eligible(tag, run, history):
    require(tag in MODES, "name")
    j = len(history)
    p = run[j][0][1]
    for i in reversed(range(j)):
        if tag != "pool" and run[i][0][1] != p:
            continue
        if tag == "repeat":
            return False
        if tag == "clear":
            return bool(history[i][0])
        if tag != "one" and history[i][1] > 0 and history[i][0] == 0:
            return False
    return True


def diagnose(run, baseline, unlimited):
    paid = Counter()
    claims = {}
    chosen = []
    for j, (take, now, past, earlier) in enumerate(baseline):
        _, p = run[j][0]
        known = run[j][1]
        own = [k for k in chosen if run[k][0][1] == p]
        room = lower([*chosen, j], claims) >= 0 and (unlimited or lower([*own, j], claims) >= -1)
        require(room or now, "credit")
        if room and now:
            require(take == known and now == 1 and past == 0, "newly mandatory")
            paid["rechecked"] += 1
            paid["correct"] += int(known)
        if past:
            require(earlier in chosen and earlier not in claims, "past choice")
            claims[earlier] = (run[earlier][1],)
        if now:
            claims[j] = (known,) * now
        if take:
            chosen.append(j)
        paid["denied"] += int(not take)
        paid["paid"] += now
        paid["past"] += past
        paid["direct"] += int(take and not now)
    return paid


def price(routes, goal, n, size, first, original, name):
    prefix = bytearray()
    counts = Counter()

    def inspect(method, run):
        variants = paths(method, run, allow=lambda hist: eligible(name, run, hist))
        clean = variants[0]
        counts.update(diagnose(run, clean, method == "all"))
        prefix.append(len(run))
        for a, b, c, _ in clean:
            prefix.extend([a, b, c])
        return variants

    data = summary(
        routes, goal, size, n, first, original, "all" if name == "uncapped" else "one", replay=inspect
    )
    return dict(
        **data,
        clean=[counts[k] for k in ("rechecked", "correct", "denied", "paid", "past", "direct")],
        signature=hashlib.sha256(prefix).hexdigest(),
    )


def reconstruct(rows, meta):
    size = meta["population"]
    off = meta["origin"]
    ids = range(meta["draws"][0] - off, meta["draws"][1] + 1 - off)
    compare = verify_group(rows, size, ids)
    grouped = defaultdict(list)
    for buf, step in zip(rows, prepare(rows, draws=ids), strict=True):
        when = int.from_bytes(buf[7:9], "big")
        grouped[buf[1:6]].append((step[0], (when, step[4]), *step[1:]))
    routes = []
    people = set()
    cells = set()
    for entries in grouped.values():
        route = [item[1:] for item in offers(entries, "started")]
        if route:
            routes.append(route)
            for e in route:
                if e[2] == 3:
                    people.add(e[4])
                    cells.add(e[1])
    require(len(people) == size and len(cells) == 32, "coverage")
    goal = compare["required"]
    first = compare["methods"]["first"]["risk"]["single"]["votes"]
    original = compare["methods"]["started"]["risk"]["single"]["votes"]
    methods = {k: price(routes, goal, len(rows), size, first, original, k) for k in MODES}
    return dict(
        size=size,
        events=len(rows),
        paths=len(routes),
        required=goal,
        first=first,
        original=original,
        methods=methods,
    )


def verify(qualified, replay, limit, fresh, report):
    ev = ROOT / "research/evidence"
    ref = ev / "personal-limit.json"
    saved = json.loads(report.read_bytes())
    current = json.loads((fresh / "trace.json").read_bytes())
    plan = sha(ev.parent / "VETO_MEMORY_PROTOCOL.md")
    require(
        current
        == dict(
            protocol=plan,
            prior=sha(ev.parent / "PERSONAL_LIMIT_PROTOCOL.md"),
            har=SHA,
            wisdm=SOURCE,
            trials=current["trials"],
        ),
        "sources",
    )
    blocks = {
        s + "-" + str(i) for s in ("har", "phone", "phone-new", "watch", "watch-new") for i in (465, 489)
    }
    require(set(current["trials"]) == blocks, "blocks")
    panels = {}
    for root, inputs in (
        (qualified, ev / "qualified-check.json"),
        (replay, ev / "paired-replay.json"),
        (limit, ref),
        (fresh, None),
    ):
        trace = json.loads((root / "trace.json").read_bytes())
        require(
            trace == (json.loads(inputs.read_bytes())["trace"] if inputs else current), "source binding"
        )
        for tag, info in trace["trials"].items():
            require(tag not in panels, "overlap")
            if inputs is None:
                origin = int(tag.split("-")[-1]) - 9
                require(
                    info["draws"] == [origin + 9, origin + 32]
                    and info["origin"] == origin
                    and info["streams"] == 15360
                    and info["ticks"] == 10444800
                    and info["population"] == (21 if "new" in tag else 30),
                    "draws",
                )
            with gzip.open(root / (tag + ".bin.gz")) as handle:
                body = handle.read(19 * info["events"] + 1)
            require(
                len(body) == 19 * info["events"] and hashlib.sha256(body).hexdigest() == info["disputes"],
                "tape",
            )
            page = {arm: reconstruct(rows, info) for arm, rows in split_rows(body)}
            require(page == saved["panels"][tag], "veto " + tag)
            panels[tag] = page
            print(tag, flush=True)
    require(
        len(panels) == 31
        and saved
        == dict(
            schema="tfcd.veto-memory.v1",
            protocol=plan,
            prior=sha(ref),
            trace=current,
            primary="veto",
            detail=["rechecked", "correct", "denied", "paid", "past", "direct"],
            panels=panels,
        ),
        "study",
    )
    print("Verified first refusals, individual veto histories, costs and counterfactual ballots.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("qualified", "replay", "limit", "fresh", "report"):
        p.add_argument(label, type=Path)
    verify(**vars(p.parse_args()))
