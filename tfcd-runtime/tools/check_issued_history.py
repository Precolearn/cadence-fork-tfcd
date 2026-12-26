"""Seal first, intervene after teacher submission, and check the resulting history byte for byte."""

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import sources
from check_anchor_return import shifts
from check_cohort_alarm import packet, read
from check_context_lock import ROOT, check, votes
from check_expiry import Host
from check_reference_size import budget, proposal, refits
from check_route_balance import KEYS, assess
from context_lock_build import build

from tfcd.artifacts import digest, fixture
from tfcd.session import native

TEST = [2027010901, 2027011001, 2027011101]
ALTERNATIVES = ("pair", "local", "other48")
POST = """
/// # Safety
/// Exclusive non-aliasing arenas, initialized by the test host and sealed on the same step.
#[no_mangle]
pub unsafe extern "C" fn tfcd_history_after(ptr: *mut core::ffi::c_void,
    frame: *mut Decision, tick: u64, action: u64) -> i32 {
    if ptr.is_null() || frame.is_null() || action > 1 { return -1; }
    let a = unsafe { &mut *ptr.cast::<Actor>() };
    let f = unsafe { &mut *frame };
    if a.staged || a.last_action != f.issued as usize || a.expected != tick + 1 || a.sealed_at != f.stamp {
        return -2;
    }
    if f.safe == 0 {
        a.last_action = action as usize;
        f.issued = action;
    }
    0
}
"""


def alternate(folder):
    actor, control = sources("native")
    lib = native(build(folder / "after", actor + POST, control))
    lib.tfcd_history_after.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint64, ct.c_uint64]
    return lib


def replay(lib, m, x, y, h, planned, mark):
    host = Host(lib, m, x, y)
    last = None
    history = np.empty((680, 5), dtype=np.uint64)
    for t in range(681):
        host.next(t, last, "timely")
        f = host.frame
        if planned is not None and 60 <= t < 680:
            act = int(planned[t - 60])
            check(lib.tfcd_history_after(host.addr[1], f, t, act) == 0 and f[11] == act, "post seal")
        mark.update(bytes(f))
        if t:
            check(host.record[0] == t - 1, "last event")
            mark.update(bytes(host.record))
        if t < 680:
            check(f[10] == h[t], "local invariance")
            last = f[11]
            history[t] = f[9], f[5], host.record[3], f[10], last
    final = hashlib.sha256(host.state()).digest()
    mark.update(final)
    return history, final


def paired(left, right, who, member, changed, cuts):
    difference = left - right
    by_person = np.bincount(who.astype(int), weights=difference)[np.unique(who).astype(int)]
    return [
        int((by_person > 0).sum()),
        int((by_person == 0).sum()),
        int((by_person < 0).sum()),
        int(difference[member].sum()),
        int(difference[~member].sum()),
        int(difference[member & (np.arange(60, 680) >= cuts[0])].sum()),
        int(difference[changed].sum()),
    ]


def panel(lib, models, draws, side, w):
    mark = hashlib.sha256()
    primary = {n: [] for n in ALTERNATIVES}
    arms = {n: 0 for n in ALTERNATIVES}
    paired_counts = np.zeros(7, dtype=int)
    totals = {n: np.zeros(5, dtype=int) for n in ("home", *ALTERNATIVES)}
    home = near = original = 0
    for m, (cuts, streams) in zip(models, draws, strict=True):
        x, base, who, order = streams[side]
        n = {"fixed": 0, "one": 1, "minor": len(order) // 2, "all": len(order)}[w]
        member = np.isin(who, order[:n])
        changed = member & (np.searchsorted(cuts, np.arange(len(x)), side="right") % 2 == 1)
        y = base ^ changed
        (nearby, _), (local, _) = votes(x, y, x[:0], lengths=(48,))
        h, k = (np.array(list(s), dtype=int) for s in (local, nearby))
        home += int(np.sum(h[60:] == y[60:]))
        near += int(np.sum(k[60:] == y[60:]))
        old, end = replay(lib, m, x, y, h, None, mark)
        original += int((old[60:, 4] == y[60:]).sum())
        results = refits(streams[1 - side], streams[side])
        earned = {}
        for name in totals:
            planned = h[60:]
            if name != "home":
                a = results[name]
                ready, _, edges, _ = shifts(a, y[24:], 8)
                offers = proposal(a, y[24:], h[24:], who[24:], edges)
                gain, _ = budget(offers, y[60:], who[60:], h[60:], a[36:], ready)
                arms[name] += int(ready)
                earned[name] = gain
                planned = h[60:] ^ abs(gain)
                primary[name].append(
                    assess(gain, a[36:], h[60:], y[60:], who[60:], member[60:], changed[60:], cuts)
                )
            new, final = replay(lib, m, x, y, h, planned, mark)
            check(np.array_equal(old[:60], new[:60]), "same prefix")
            a1, b1, c1, d1 = np.count_nonzero(new[:, :4] != old[:, :4], axis=0)
            totals[name] += [a1, b1, c1, int(final != end), d1]
        paired_counts += paired(
            earned["pair"], earned["local"], who[60:], member[60:], changed[60:], cuts
        )
    methods = {}
    for name, data in primary.items():
        sums = np.sum(data, axis=0)
        sums[9:11] = np.max(data, axis=0)[9:11]
        ok = bool(home + sums[1] >= max(home, near))
        methods[name] = dict(
            zip(KEYS, map(int, sums), strict=True),
            scores_ok=ok,
            passed=bool(ok and sums[0] and sums[9] <= 1 and min(sums[2:6]) >= 0),
        )
    comparison = dict(
        zip(
            ["win", "tie", "loss", "change", "stable", "after", "during"],
            map(int, paired_counts),
            strict=True,
        )
    )
    differences = {
        k: dict(zip(["proposal", "context", "teacher", "checkpoint", "home"], map(int, v), strict=True))
        for k, v in totals.items()
    }
    return dict(
        home=home,
        knn=near,
        native=original,
        trace=mark.hexdigest(),
        methods=methods,
        armed=arms,
        delta=differences,
        paired=comparison,
        better=bool(min(paired_counts[3:]) >= 0 and sum(paired_counts[3:5]) > 0),
        issues=[],
        primary=primary["pair"],
    )


def verify(har, report):
    groups = read(har)
    models, _, _ = fixture()
    cells = {}
    with TemporaryDirectory() as folder:
        lib = alternate(Path(folder))
        for start in (2027010401, 2027010501, 2027010601, *TEST):
            draws = [packet(groups, start + i) for i in range(20)]
            for side, tag in enumerate(("train", "test")):
                for w in ("fixed", "all", "one", "minor"):
                    key = f"{start}/{tag}/{w}"
                    out = panel(lib, models, draws, side, w)
                    for k in out:
                        check(out[k] == report["cells"][key][k], key + "/" + k)
                    cells[key] = out
                    print(key, flush=True)
    check(
        report
        == dict(
            schema="tfcd.issued-history.v1",
            test=TEST,
            protocol=digest(ROOT / "research/ISSUED_HISTORY_PROTOCOL.md"),
            parent=digest(ROOT / "research/evidence/reference-size.json"),
            har=digest(har),
            fields=KEYS,
            cells=cells,
        ),
        "all fields",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    verify(args.har, json.loads(args.result.read_bytes()))
    print(
        "Verified post-seal substitution, each original proposal, fallback, teacher, issued action and checkpoint."
    )
