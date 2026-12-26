"""Check every reachable fault address and recompute the score ledger from the raw decisions."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_issued_outcome import WIDTH, action, table
from check_single_fault import BREAKS, base_mask
from check_validity import ROOT, require, sha
from double_receipt_records import COLUMNS, GROUPS, ID, reduce_block

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

LENGTH = WIDTH + 4


def read(stream, count, trace):
    chunk = stream.read(LENGTH * count)
    require(len(chunk) == LENGTH * count, "partial block")
    trace.update(chunk)
    records = np.frombuffer(chunk, dtype=[("indices", "<u2", (2,)), ("data", "u1", (WIDTH,))])
    data = records["data"].copy()
    return records["indices"].astype(int) - 1, data, table(data.tobytes())


def addresses(solo):
    planned = np.flatnonzero(solo[0, 1]).tolist()
    singles = [(-1, -1)]
    pairs = []
    removed = 0
    for n, j in enumerate(planned):
        singles.extend([(j, -1), (j, j)])
        single = solo[1 + 2 * n, 1]
        later = j + 1 + np.flatnonzero(single[j + 1 :])
        pairs.extend((j, int(k)) for k in later)
        removed += sum(not single[k] for k in planned[n + 1 :])
    return np.asarray(singles), np.asarray(pairs), removed


def durations(success):
    # A window fails if its second latest error is at most 19 steps old.
    starts = []
    setbacks = []
    failure = np.full(len(success), 999)
    for a, b in pairwise(BREAKS):
        x = success[:, a:b]
        steps = np.arange(1, b - a + 1, dtype=np.int16)
        last = np.maximum.accumulate(np.where(x, 0, steps), axis=1)
        second = np.maximum.accumulate(np.where(x[:, 1:], 0, last[:, :-1]), axis=1)
        ends = steps[19:]
        good = second[:, 18:] <= ends - 20
        first = np.where(good, ends, 999).min(1)
        drop = np.where(~good[:, :43] & (first[:, None] < ends[:43]), ends[:43], 999).min(1)
        failure = np.minimum(
            failure, np.where(first <= 42, np.where(drop == 999, 999, a + drop - 1), a + 41)
        )
        starts.append(np.where(first == 999, 0, first))
        setbacks.append(np.where(drop == 999, 0, drop))
    return np.stack(starts, 1), np.stack(setbacks, 1), failure


def longest(correct):
    # Max gap between consecutive hits, including both virtual endpoints.
    _, tick = np.nonzero(np.pad(correct, ((0, 0), (1, 1)), constant_values=True))
    jump = np.diff(tick) - 1
    return np.maximum.reduceat(jump, np.flatnonzero(tick == 0))


def receipts(address, paths, true, regular):
    choice, asks, _, used, candidate, claim, apply = paths.swapaxes(0, 1)
    hit = choice == true
    ballots = np.stack([hit, hit])
    for ballot, where in zip(ballots, address.T, strict=True):
        idx = np.flatnonzero(where >= 0)
        require(asks[idx, where[idx]].all(), "unused address")
        ballot[idx, where[idx]] ^= True
    paired = asks & (ballots[0] == ballots[1])
    paired[:, 676:] = False
    require(np.array_equal(claim, paired & ballots[1]), "forged report")
    require(not candidate[~paired].any(), "replay without receipt")
    settled = paired & (candidate == choice)
    require(
        np.array_equal(used, settled) and np.array_equal(apply, settled & ballots[1]), "spurious update"
    )
    no = paired & ~ballots[0]
    triggered = np.pad(no[:, :675], ((0, 0), (5, 0)))
    triggered[:, 6:] |= no[:, :674]
    require(np.array_equal(asks, triggered | regular), "decision order")
    return hit


def compare_ancestors(address, paths, solo):
    j, k = address.T
    double = (j >= 0) & (k > j)
    parent = np.zeros(len(j), int)
    parent[double] = np.searchsorted(np.flatnonzero(solo[0, 1]), j[double]) * 2 + 1
    last = address.max(1)
    age = np.arange(680) - last[:, None]
    for column in [0, 1, 3, 4, 5, 6]:
        early = age < (5 if column < 2 else 0)
        require(not ((paths[:, column] ^ solo[parent, column]) & early).any(), "changed prefix")
    future = last >= 676
    require(np.array_equal(paths[future, 2], solo[parent[future], 2]), "post-horizon receipt")
    return last


def inspect(address, paths, solo, truth, target, regular):
    hit = receipts(address, paths, truth, regular)
    last = compare_ancestors(address, paths, solo)
    j, k = address.T
    crossed = sum((j < t) & (k >= t) for t in BREAKS[:-1])
    code = np.select([j < 0, k < 0, j == k, crossed == 0, crossed == 1], [0, 1, 2, 3, 4], default=5)
    extra = (k >= 0) & (~solo[0, 1])[k]
    changed = paths[:, 0] ^ solo[0, 0]
    loss = np.where(changed, np.where(hit, -1, 1), 0)
    future = np.arange(680) > last[:, None] + 4
    retained = (paths[:, 2] != target).sum(1) - np.count_nonzero(solo[0, 2] != target)
    delays, slips, end = durations(hit)
    end = np.minimum(end, np.where(retained > 0, 680, 999))
    misses = np.count_nonzero((delays < 20) | (delays >= 43), axis=1)
    failed = np.count_nonzero(slips, axis=1)
    invalid = paths[:, 3] & ((paths[:, 0] == truth) != paths[:, 6])
    require(not invalid[code != 2].any() and (invalid.sum(1) <= 1).all(), "false update")
    return np.column_stack(
        (
            j,
            k,
            code,
            extra,
            (last + 5 < 680) & (last != -1),
            (last + 4 < 680) & (last != -1),
            paths[:, 1].sum(1),
            paths[:, 3].sum(1),
            invalid.sum(1),
            loss.sum(1),
            np.where(future, loss, 0).sum(1),
            (loss == 1).sum(1),
            longest(hit),
            retained,
            (paths[:, 2] != solo[0, 2]).sum(1),
            (changed & future).any(1),
            misses,
            failed,
            misses > 0,
            (misses > 0) | (failed > 0),
            np.where(end == 999, -1, end),
            retained > 0,
            end != 999,
            delays,
            slips,
        )
    )


def reissue(lib, model, x, held, blob, omitted):
    sent, asked, target, used, shadow, _, paid = table(blob)[0]
    live = AuditSession(model, library=lib, guarded=True)
    pending = None
    seed = None
    checkpoint = None

    def fork(point):
        if checkpoint is None:
            copy = AuditSession(model, library=lib, guarded=True)
            if seed is not None:
                action(copy, x[seed], None)
        else:
            copy = AuditSession.restore(model, checkpoint, library=lib)
        return copy, action(copy, point, pending)

    for t, point in enumerate(x):
        _, issued = fork(point)
        require(issued.action == sent[t], "issued")
        j = t - 4
        if j < 0 or not asked[j] or j in omitted:
            continue
        _, again = fork(x[j])
        require(again.action == shadow[j] and used[j] == (again.action == sent[j]), "eligibility")
        if used[j]:
            require(action(live, x[j], pending).action == sent[j], "committed")
            pending = bool(paid[j])
            if seed is None:
                seed = j
            else:
                checkpoint = live.checkpoint()
    finish, obs = fork(held[0])
    before = finish.checkpoint()
    require(
        [finish.recall(z, obs.context) for z in held] == target.tolist()
        and before == finish.checkpoint(),
        "frozen hold",
    )
    return 1


def replay_cases(address, data, trace, model, lib, x, held, truth, regular, executor):
    picks = {0, 1, 2, len(address) - 1}
    # Reissue all failing two-conflict trajectories and both one-conflict parents when reachable.
    single = {int(address[k, 0]): k for k in np.flatnonzero(trace[:, ID["type"]] == 1)}
    for k in np.flatnonzero((trace[:, ID["type"]] >= 3) & (trace[:, ID["bad_case"]] == 1)):
        picks.add(k)
        for j in address[k]:
            if int(j) in single:
                parent = single[int(j)]
                require(trace[parent, ID["bad_case"]] == 0, "one conflict also failed")
                picks.add(parent)
    for code in range(2, len(GROUPS)):
        subset = np.flatnonzero(trace[:, ID["type"]] == code)
        if not len(subset):
            continue
        picks.add(subset[0])
        r = trace[subset]
        bad = r[:, ID["bad_case"]] > 0
        if bad.any():
            a, b = r[:, :2].T
            rank = np.lexsort((b, a, b - a, np.where(bad, r[:, ID["first_fail"]], 999)))
            picks.add(subset[rank[0]])
        if r[:, ID["lost"]].max() > 0:
            picks.add(subset[r[:, ID["lost"]].argmax()])
        if r[:, ID["new"]].any():
            picks.add(subset[r[:, ID["new"]].argmax()])
    jobs = []
    for index in sorted(picks):
        first, second = address[index]
        blob = data[index].tobytes()
        same = first == second >= 0
        omitted = () if same else tuple(int(k) for k in address[index] if k >= 0)
        if same:
            alt = truth.copy()
            alt[first] = 1 - alt[first]
            twin = receipts(np.array([[-1, -1]]), table(blob), alt, regular)[0]
            actual = table(blob)[0, 0] == truth
            require(np.flatnonzero(twin != actual).tolist() == [first], "opposite score")
        jobs.append(executor.submit(reissue, lib, model, x, held, blob, omitted))
    return jobs


def one_panel(i, streams, stamps, old, count, models, x, y, lib, pool):
    phase, owner = divmod(i, 20)
    hold = (owner + 10) % 20
    regular = base_mask(phase, owner, True)
    target = x[hold, :, 1] > x[hold, :, 0]
    truth = y[owner]
    first, data, solo = read(streams[0], 1 + 2 * count[0], stamps[0])
    require(old.read(WIDTH * (count[0] + 1)) == data[np.r_[0, 1 : len(data) : 2]].tobytes(), "reference")
    skip = WIDTH * (4 + sum(count[1:]))
    require(len(old.read(skip)) == skip, "other controls")
    expected, additional, removed = addresses(solo)
    require(np.array_equal(first, expected), "single sites")
    # An alternative world reverses only the outcome at the double inversion.
    shared = first[2::2, 0]
    alternate = np.tile(truth, (len(shared), 1))
    alternate[np.arange(len(shared)), shared] ^= 1
    twin = receipts(np.full((len(shared), 2), -1), solo[2::2], alternate, regular)
    require(
        np.array_equal(twin != (solo[2::2, 0] == truth), shared[:, None] == np.arange(680)),
        "single score change",
    )
    fragments = [data]
    results = [inspect(first, solo, solo, truth, target, regular)]
    for j in range(0, len(additional), 384):
        wanted = additional[j : j + 384]
        pos, body, logs = read(streams[1], len(wanted), stamps[1])
        require(np.array_equal(pos, wanted), "pair sites")
        results.append(inspect(pos, logs, solo, truth, target, regular))
        fragments.append(body)
    trace = np.vstack(results)
    for case in trace[(trace[:, ID["type"]] >= 3) & (trace[:, ID["bad_case"]] == 1)]:
        print(
            "pair failure",
            phase,
            owner + 200,
            *map(int, case[:2]),
            *map(int, case[ID["r0"] :]),
            flush=True,
        )
    jobs = replay_cases(
        np.vstack((first, additional)),
        np.vstack(fragments),
        trace,
        models[owner],
        lib,
        x[owner],
        x[hold],
        truth,
        regular,
        pool,
    )
    groups = reduce_block(trace)
    require(sum(g["paths"] for g in groups.values()) == len(trace), "omitted records")
    require(
        sum(g["ballot_masks"] for g in groups.values()) == 1 + count[0] * 3 + 4 * len(additional),
        "multiplicity",
    )
    panel = dict(phase=phase, founder=owner + 200, removed=removed, groups=groups)
    return panel, jobs


def verify(folder, previous, report, workers):
    require(1 <= workers <= 8, "workers")
    evidence = ROOT / "research/evidence/issued-outcome.json"
    meta = json.loads(evidence.read_bytes())["inputs"]
    require(sha(previous) == meta["archive"], "old archive")
    reference = json.loads(report.read_bytes())
    models, x, y = fixture()
    normal = x[:, :, 1] > x[:, :, 0]
    normal[:, 160:300] ^= True
    normal[:, 420:560] ^= True
    require(np.array_equal(normal, y), "stream labels")
    fingerprints = [hashlib.sha256(), hashlib.sha256()]
    panels = []
    checks = []
    with (
        TemporaryDirectory() as temp,
        gzip.open(previous, "rb") as old,
        gzip.open(folder / "singles.gz", "rb") as short,
        gzip.open(folder / "pairs.gz", "rb") as long,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        lib = compile_variant(Path(temp), "native")
        for i in range(80):
            panel, jobs = one_panel(
                i, (short, long), fingerprints, old, meta["counts"][i], models, x, y, lib, pool
            )
            require(panel == reference["panels"][i], "panel " + str(i))
            panels.append(panel)
            checks.extend(jobs)
            if i % 5 == 4:
                print(
                    "Confirmed",
                    i + 1,
                    "groups",
                    sum(job.result() for job in checks if job.done()),
                    "API replays so far.",
                    flush=True,
                )
        require(not short.read(1) and not long.read(1), "excess records")
        total = sum(job.result() for job in checks)
    plan = sha(ROOT / "research/DOUBLE_RECEIPT_PROTOCOL.md")
    sources = {}
    for name, trace, names in zip(
        ("singles", "pairs"), fingerprints, (GROUPS[:3], GROUPS[3:]), strict=True
    ):
        counts = [sum(row["groups"][key]["paths"] for key in names) for row in panels]
        part = dict(counts=counts, archive=sha(folder / (name + ".gz")), trace=trace.hexdigest())
        require(json.loads((folder / (name + ".json")).read_bytes()) == part, "digest")
        sources[name] = part
    raw = dict(
        schema="tfcd.double-ledger.v1",
        protocol=plan,
        parent=sha(evidence),
        program=sha(ROOT / "tools/double_receipt.c"),
        driver=sha(ROOT / "tools/single_fault.c"),
        primitives=sha(ROOT / "tools/issued_outcome.c"),
        groups=sources,
    )
    require(raw == json.loads((folder / "double.json").read_bytes()), "inputs")
    require(
        reference
        == dict(
            schema="tfcd.double-receipt.v1",
            protocol=plan,
            inputs=raw,
            columns=list(COLUMNS),
            panels=panels,
        ),
        "whole report",
    )
    print("Verified all fault addresses and", total, "API replays.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "previous", "report"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--workers", type=int, default=2)
    verify(**vars(cli.parse_args()))
