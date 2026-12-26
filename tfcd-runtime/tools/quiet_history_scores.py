"""Compare the quiet-history controls on full and selectively delayed feedback."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from check_context_lock import votes
from check_expiry import Host
from fault_eval import demand, save
from impulse_limit_scores import HAR, PAIR, SEEDS, STATS, combine, grade, pair
from live_context_eval import train_data
from live_proposal_scores import panel_input
from quiet_history_eval import NAMES, PARENT, PLAN, PROGRAM, ROOT, ROW, STUDY, direct

from tfcd.artifacts import digest, fixture

FRESH = (2027012801, 2027012901, 2027013001, 2027013101)
DIRECT = ("correct", "switch", "only_slow", "vote_change", "lower_fast", "vs_A", "answers", "contexts")
TAPE_FIELDS = (*STATS[:8], *("probe_A_" + k for k in STATS[8:]))


def replay(lib, m, x, y, h, stamp):
    actor = Host(lib, m, x, y)
    sent = []
    ctx = []
    bands = []
    last = None
    for t in range(681):
        stamp.update(actor.next(t, last, "timely"))
        ctx.append(actor.frame[5])
        if t < 680:
            last = actor.frame[11]
            demand(h[t] == actor.frame[10], "fallback drift")
            sent.append(last)
            bands.append(lib.tfcd_quiet_read(actor.addr[1], int(last == y[t])))
    stamp.update(hashlib.sha256(actor.state()).digest())
    decisions = np.asarray(bands)
    demand(np.all(decisions < 16) and np.array_equal(np.diff(ctx) != 0, decisions & 1), "observed switch")
    return np.asarray(sent), np.asarray(ctx), [int(((decisions >> n) & 1).sum()) for n in range(4)]


def immediate(har, prior):
    demand(digest(har) == HAR == prior["har"], "archive")
    data = train_data(har)
    models, raw, _ = fixture()
    panels = {}
    with TemporaryDirectory() as tmp:
        libs = {key: direct(Path(tmp), key) for key in NAMES}
        for seed in (*SEEDS, *FRESH):
            for world, rev in hard.WORLDS:
                stamp = hashlib.sha256()
                rows = []
                for i, m in enumerate(models):
                    x, y, _ = panel_input(data, raw, "real", i, seed, rev)
                    controls = [list(map(int, z)) for z, _ in votes(x, y, x[:0], lengths=(48, 64))]
                    item = [int(np.count_nonzero(y[60:] == c[60:])) for c in controls]
                    for key, lib in libs.items():
                        act, ctx, stats = replay(lib, m, x, y, controls[-1], stamp)
                        score = int((act[60:] == y[60:]).sum())
                        if key == "A":
                            origin, initial = act, ctx
                        item.append(
                            [
                                score,
                                *stats,
                                score - item[3][0] if key != "A" else 0,
                                int((act != origin).sum()),
                                int((ctx != initial).sum()),
                            ]
                        )
                    rows.append(item)
                name = f"{seed}/{world}"
                totals = np.sum([r[:3] for r in rows], axis=0).tolist()
                stats = {
                    k: np.sum([r[j + 3] for r in rows], axis=0).tolist() for j, k in enumerate(NAMES)
                }
                if seed in SEEDS:
                    old = prior["full"][name]
                    col = prior["order"].index("dual64") + 3
                    demand(
                        totals == old["baselines"]
                        and all(
                            new[:3] == v[:3] and new[3][:2] == v[col][:2]
                            for new, v in zip(rows, old["rows"], strict=True)
                        ),
                        "published immediate",
                    )
                panels[name] = dict(baselines=totals, methods=stats, trace=stamp.hexdigest(), rows=rows)
                print(name, [v[0] - totals[0] for v in stats.values()], flush=True)
    return panels


def delayed(folder, prior):
    tape = json.loads((folder / "history.json").read_bytes())
    data = folder / "history.gz"
    _, x, y = fixture()
    target = np.roll(np.argmax(x[:, :, :2], axis=2), -10, axis=0)
    mark = hashlib.sha256()
    counts = {}
    panels = {}
    matched = {}
    origin = {}
    with gzip.open(data, "rb") as stream:
        for key in NAMES:
            for phase in range(4):
                name = f"{key}/{phase}"
                counts[name] = tape["counts"][name]
                sizes = counts[name]
                demand(len(sizes) == 20 and all(218 <= n <= 680 for n in sizes), "sizes")
                batch = []
                comparisons = []
                for i, n in enumerate(sizes):
                    blob = stream.read((n + 1) * ROW)
                    demand(len(blob) == (n + 1) * ROW, "truncated")
                    mark.update(blob)
                    row, trace = grade(blob, i, phase, y[i], target[i])
                    batch.append(row)
                    if key == "A":
                        origin[phase, i] = trace
                    else:
                        comparisons.append(pair(origin[phase, i], trace))
                panels[name] = combine(batch)
                if key == "A":
                    demand(panels[name] == prior["delayed"][f"dual64/{phase}"], "published delayed")
                else:
                    matched[name] = np.sum(comparisons, axis=0).tolist()
                print(name, panels[name]["sustained"], panels[name]["failed"], flush=True)
        demand(not stream.read(1), "trailing bytes")
    demand(
        tape
        == dict(
            schema="tfcd.quiet-tape.v1",
            protocol=PLAN,
            parent=PARENT,
            driver=digest(PROGRAM),
            trace=mark.hexdigest(),
            archive=digest(data),
            counts=counts,
        ),
        "tape",
    )
    return panels, matched, tape


def gates(full, panels):
    checks = {}
    for k in NAMES:
        past, fresh = 0, 0
        for name, p in full.items():
            if p["methods"][k][0] >= p["baselines"][0]:
                if int(name.split("/")[0]) in FRESH:
                    fresh += 1
                else:
                    past += 1
        passed = sum(panels[f"{k}/{t}"]["passed"] for t in range(4))
        checks[k] = [past, fresh, passed, past == fresh == 8 and passed == 4]
    superior = {}
    for alt in ("V", "M"):
        gains = [v["methods"]["B"][0] - v["methods"][alt][0] for v in full.values()]
        sound = True
        for i in range(4):
            a, b = panels[f"B/{i}"], panels[f"{alt}/{i}"]
            sound &= a["robust"] >= b["robust"] and a["sustained"] >= b["sustained"]
            for f, g in zip(a["rows"], b["rows"], strict=True):
                sound &= f["clean"][4] - f["loss"] >= g["clean"][4] - g["loss"]
        superior[alt] = [min(gains), max(gains), sound]
    claim = checks["B"][-1] and all(v[0] >= 0 and v[1] > 0 and v[2] for v in superior.values())
    return dict(panels=checks, versus=superior, claim=claim)


def score(har, folder):
    path = ROOT / "research/evidence/impulse-limit.json"
    demand(digest(path) == PARENT and digest(STUDY) == PLAN, "protocol")
    prior = json.loads(path.read_bytes())
    lagged, matched, tape = delayed(folder, prior)
    full = immediate(har, prior)
    return dict(
        schema="tfcd.quiet-history.v1",
        protocol=PLAN,
        parent=PARENT,
        har=HAR,
        tape=tape,
        fields=list(TAPE_FIELDS),
        direct=list(DIRECT),
        pairs=[*PAIR, "clean_net"],
        order=list(NAMES),
        fresh=list(FRESH),
        delayed=lagged,
        matched=matched,
        full=full,
        gates=gates(full, lagged),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    opt = p.parse_args()
    save(opt.output, score(opt.har, opt.folder))
