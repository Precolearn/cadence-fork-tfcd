"""Evaluate the sealed intervention rule with and without a diagnostic request."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from fork_forecast_fit import HORIZONS, checksum, histories, table, visible
from fork_forecast_metrics import MEASURES, bit
from fork_forecast_scores import TOTALS, describe, first
from probe_wait_eval import (
    ARMS,
    LOCK,
    PARENT,
    PLAN,
    ROOT,
    SETS,
    TRIALS,
    WIDTH,
    check,
    instrument,
    setting,
)

from tfcd.artifacts import digest, fixture


def tapes(folder, reference):
    check()
    raw = folder / "probes.gz"
    meta = json.loads((folder / "probes.json").read_bytes())
    with gzip.open(raw, "rb") as source:
        b = source.read(640 * WIDTH + 1)
    demand(
        len(b) == 640 * WIDTH
        and meta
        == dict(
            schema="tfcd.probe-wait-raw.v1",
            protocol=PLAN,
            prior=LOCK,
            parent=PARENT,
            driver=hashlib.sha256(instrument().encode()).hexdigest(),
            trace=hashlib.sha256(b).hexdigest(),
            archive=digest(raw),
        ),
        "tape",
    )
    tape = np.frombuffer(b, "u1").reshape(2, 320, WIDTH)
    baseline = tape[:, :, :680]
    paths = tape[:, :, 680:].reshape(2, 320, 24, 8, 100)
    old, prior, locked = histories(reference)
    model = json.loads((ROOT / "research/evidence/fork-forecast-lock.json").read_bytes())
    demand(
        locked == model["tape"]
        and np.array_equal(old[0], baseline[0])
        and np.array_equal(prior[0][:, :, [0, 2]], paths[0, :, :, :2]),
        "old baseline and intervention",
    )
    return baseline, paths, meta, table(model["models"][0]["parameters"])


def observe(base, rows):
    records = []
    truth = []
    data = fixture()
    for trial, row in zip(TRIALS, rows, strict=True):
        _, _, y, _, slots = setting(base, trial, data)
        truth.append(y)
        records.append([visible(row[:t], int(row[t] >> 3) & 1, int(row[t] >> 4) & 1) for t in slots])
    obs = np.array(records, "<i2")
    demand(
        (obs[:, 16].reshape(80, 4, -1) == obs[::4, None, 16]).all()
        and (obs[1::4, 20] == obs[2::4, 20]).all(),
        "paired prefixes",
    )
    return obs, np.stack(truth)


def change(asked, hit):
    bad = asked[:, :, :, 4] & ~hit[:, :, :, 4]
    more = (asked[:, :, :, 1:4] & ~hit[:, :, :, 1:4]).any(-1)
    d = np.arange(100)
    a = np.arange(8)[:, None]
    use = (a == 3) | (
        bad[..., None] & ((a == 4) | (a == 5) | ((a == 6) & (d == 5)) | ((a == 7) & more[..., None]))
    )
    return ((a == 1) & (d < 20)) | (use & (d >= 5) & (d < 25))


def check_issues(rows, paths, times, labels):
    idx = np.arange(len(rows))[:, None, None]
    t = times[..., None] + np.arange(-4, 100)
    b = rows[idx, t]
    demand(np.array_equal(paths[:, :, 0], b[:, :, 4:]), "untreated continuation")
    demand(((paths[:, :, :, 0] & 24) == (paths[:, :, :1, 0] & 24)).all(), "votes at fork")
    full = np.concatenate((np.broadcast_to(b[:, :, None, :4], (*paths.shape[:-1], 4)), paths), axis=-1)
    q = bit(full, 1)
    sent = bit(full, 0)
    good = sent == labels[idx, t][:, :, None]
    due = q[:, :, :, :-4]
    demand((bit(paths, 6) == (due & good[:, :, :, :-4])).all(), "receipt")
    demand(
        (bit(paths, 5) == (due & (sent[:, :, :, :-4] == bit(paths, 7)))).all()
        and not (bit(paths, 7) & ~due).any(),
        "replay",
    )
    active = change(q, bit(paths, 6))
    demand(
        (bit(paths, 2) == active).all()
        and (sent[:, :, :, 4:] == np.where(active, bit(paths, 4), bit(paths, 3))).all(),
        "voter",
    )
    phase = np.array([p for p, _, _ in TRIALS])[:, None, None]
    tick = t[:, :, 4:]
    plan = ((tick % 4 == phase) & (tick < 676))[:, :, None]
    used = bit(rows, 1)
    absolute = np.arange(680)
    regular = ((absolute < 64) | (absolute % 4 == phase[:, 0])) & (absolute < 676)
    errors = used[:, :-4] & ~bit(rows[:, 4:], 6)
    req = np.zeros_like(used)
    req[:, 5:] |= errors[:, :675]
    req[:, 6:] |= errors[:, :674]
    extra = req & ~regular & (absolute < 676)
    demand((used == (regular | (extra & (extra.cumsum(1) <= 31)))).all(), "baseline budget")
    remain = 31 - (used & ~regular).cumsum(1)[np.arange(len(rows))[:, None], times - 1]
    prior = errors[idx, t[:, :, :2] - 2]
    missed = np.concatenate(
        (np.broadcast_to(prior[:, :, None], (*paths.shape[:-1], 2)), due & ~bit(paths, 6)), axis=-1
    )
    ask = missed[:, :, :, :-2] | missed[:, :, :, 1:-1]
    ask[:, :, [2, 3, 4, 6, 7], 0] = True
    extra = ask & ~plan & (tick[:, :, None] < 676)
    demand(
        (q[:, :, :, 4:] == (plan | (extra & (extra.cumsum(3) <= remain[:, :, None, None])))).all(),
        "probe budget",
    )
    return good[:, :, :, 4:], q


def evaluate(rows, paths, times, labels):
    good, q = check_issues(rows, paths, times, labels)
    hits = good.cumsum(3, dtype="i2")
    requests = q[:, :, :, 4:].cumsum(3, dtype="i2")
    kept = bit(paths, 5).cumsum(3, dtype="i2")
    low = np.minimum.accumulate(np.minimum(0, hits - hits[:, :, :1]), axis=3)
    net = 4 * (hits - hits[:, :, :1]) - (requests - requests[:, :, :1])
    counts = []
    for h in HORIZONS:
        v = [m[:, :, :, h - 1] for m in (hits, requests, kept)]
        counts.append(
            np.stack(
                (*v, q[:, :, :, h : 4 + h].sum(3), low[:, :, :, h - 1], net[:, :, :, h - 1]), axis=-1
            )
        )
    return np.stack(counts, axis=2).astype("<i2")


def picks(obs, fit):
    f = fit[1 + obs[:, :16, -1], 0]
    top = f[..., 0]
    bottom = f[..., 1]
    risk = 4 * top[:, :, 0] >= bottom[:, :, 0]
    better = top[:, :, 1] * bottom[:, :, 2] > top[:, :, 2] * bottom[:, :, 1]
    eligible = risk & better & (top[:, :, 3] > 0)
    flags = obs[:, :16, -2].astype(bool)
    return first(eligible), first(flags)


def panel(effect, trace, groups):
    a = effect.copy()
    a[:, :, :, :4] -= effect[:, :, :1, :4]
    arms = {}
    for i, name in enumerate(ARMS):
        path = trace[:, i]
        mode = bit(path, 2)
        issued = bit(path[:, 0], 1)
        extra = issued & ~bit(trace[:, 0, 0], 1)
        failed = issued & ~bit(path[:, 4], 6)
        changed = mode & (bit(path, 0) != bit(path, 3))
        stages = []
        for j, h in enumerate(HORIZONS):
            e = a[:, j, i]
            metric = describe(e) if len(e) else [0] * len(TOTALS)
            group = [
                np.bincount(g, e[:, 5], minlength=m).astype(int).tolist()
                for g, m in zip(groups.T, [4, 10, 4], strict=True)
            ]
            stages.append(
                dict(
                    metrics=metric,
                    phase=group[0],
                    founder=group[1],
                    scene=group[2],
                    local=int(mode[:, :h].any(1).sum()),
                    changed=int(changed[:, :h].any(1).sum()),
                )
            )
        arms[name] = dict(
            issued=int(issued.sum()), extra=int(extra.sum()), failed=int(failed.sum()), windows=stages
        )
    main = arms["F"]["windows"][0]
    totals = {k: v["windows"][0]["metrics"][4] for k, v in arms.items()}
    parts = [totals["Q"], totals["W"] - totals["Q"], totals["F"] - totals["W"]]
    tests = dict(
        nonempty=len(effect) > 0,
        net=all(totals["F"] > totals[k] for k in "ACQWP"),
        phases=min(main["phase"]) >= 0,
        founders=min(main["founder"]) >= 0,
        floor=main["metrics"][5] >= -1,
    )
    return dict(n=len(effect), arms=arms, parts=parts, checks=tests, advance=all(tests.values()))


def measure(base, rows, paths, fit):
    obs, truth = observe(base, rows)
    effect = evaluate(rows, paths, obs[:, :, 0], truth)
    ids = np.array([k for k, (_, i, _) in enumerate(TRIALS) if i % 2])
    groups = np.array([[p, i // 2, k % 4] for k, (p, i, _) in enumerate(TRIALS) if i % 2])
    choice, alarm = picks(obs[ids], fit)
    cases = {}
    for key, selected in [
        ("forecast", choice),
        ("warning", alarm),
        ("sample", np.arange(16)),
        ("fixed", np.arange(16, 24)),
    ]:
        if key in ("forecast", "warning"):
            keep = np.flatnonzero(selected >= 0)
            j = selected[keep]
        else:
            keep = np.repeat(np.arange(len(ids)), len(selected))
            j = np.tile(selected, len(ids))
        k = ids[keep]
        cases[key] = panel(effect[k, j], paths[k, j], groups[keep])
        cases[key]["selected"] = checksum(np.column_stack((k, j, obs[k, j, 0])).astype("<i2"))
    if base == SETS[0]:
        original = json.loads((ROOT / "research/evidence/fork-forecast.json").read_bytes())["versions"][
            "N"
        ]
        prev = original["panels"][0]["policies"]["both"]
        demand(
            cases["forecast"]["n"] == prev["chosen"] == 6
            and cases["forecast"]["arms"]["C"]["windows"][0]["metrics"] == prev["metrics"],
            "reproduce selection",
        )
    return dict(base=base, effects=checksum(effect), observations=checksum(obs), panels=cases)


def score(folder, reference):
    rows, paths, meta, fit = tapes(folder, reference)
    versions = [measure(base, r, v, fit) for base, r, v in zip(SETS, rows, paths, strict=True)]
    return dict(
        schema="tfcd.probe-wait.v1",
        tape=meta,
        measures=MEASURES,
        columns=TOTALS,
        horizons=list(HORIZONS),
        versions=versions,
        advance=all(v["panels"]["forecast"]["advance"] for v in versions),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "reference", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    save(a.output, score(a.folder, a.reference))
