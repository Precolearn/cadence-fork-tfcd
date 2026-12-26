"""Closed-loop test intervention. Keep the proposed action and alter only the research copy's choice."""

import argparse
import ctypes as ct
import hashlib
import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from anchor_return_scores import monitor
from capacity_build import sources
from check_context_lock import votes
from check_expiry import Host
from cohort_alarm_scores import GROUPS, WORLDS, draw, population, switch
from context_lock_build import build
from fault_eval import demand, save
from live_context_eval import ROOT
from recent_scope_scores import direction
from reference_size_scores import TEST as PRIOR
from reference_size_scores import cut, references
from route_balance_scores import FIELDS, grade

from tfcd.artifacts import digest, fixture
from tfcd.session import native

PLAN = "b37db8b4348506271b9c7ffc1385c02903158f5910cacbf23778204a22703fe0"
PARENT = "8c927099e5a3546670da04b8a47377547651dbcd3ebe12fa6cc7b1d9b0d6d1b7"
TEST = (2027010901, 2027011001, 2027011101)
ARMS = ("native", "home", "pair", "local", "other48")
DIFF = ("proposal", "context", "teacher", "checkpoint", "home")
PAIR = ("win", "tie", "loss", "change", "stable", "after", "during")
PRE = """
/// # Safety
/// The same initialized, exclusive, disjoint arenas as tfcd_seal. Test hosts only.
#[no_mangle]
pub unsafe extern "C" fn tfcd_history_before(ptr: *mut core::ffi::c_void, now: u64,
    frame: *mut Decision, action: u64) -> i32 {
    if action > 1 || ptr.is_null() || frame.is_null() { return -1; }
    let original = unsafe { (*frame).proposed };
    unsafe { (*frame).proposed = action; }
    let code = unsafe { crate::abi::tfcd_seal(ptr, now, 8000000, 1, frame) };
    unsafe { (*frame).proposed = original; }
    code
}
"""


def library(folder):
    actor, control = sources("native")
    lib = native(build(folder / "first", actor + PRE, control))
    lib.tfcd_history_before.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_void_p, ct.c_uint64]
    return lib


class Visible:
    """Use only a receipt and last issue. The previous charge is settled before choosing."""

    def __init__(self):
        self.warm = self.ones = self.score = self.sign = 0
        self.ready = False
        self.book = Counter()
        self.local = defaultdict(deque)
        self.log = deque(maxlen=24)
        self.pending = None
        self.bells = []

    def record(self, success):
        t, person, a, h, z = self.pending
        self.pending = None
        label = z ^ int(not success)
        loss = 1 if a != label else -1
        if t < 60:
            self.ones += a
            self.warm += int(loss < 0)
            if t == 59:
                self.ready = self.warm >= 24 and 3 <= self.ones <= 33
        elif z != h:
            self.book[person] += 1 if success else -1
            demand(self.book[person] >= -1, "account")
        self.log.append(loss)
        self.local[person].append((t, loss))
        if t >= 60 and self.ready and t < 679:
            self.score = max(0, self.score + (-loss if self.sign else loss))
            if self.score == 8:
                self.sign ^= 1
                self.score = 0
                self.bells.append(t + 1)
                self.local.clear()

    def select(self, t, person, a, h, proposed):
        demand(self.pending is None, "unsettled")
        issued = proposed
        if t >= 60:
            issued = h
            d = self.local[person]
            while d and d[0][0] < t - 64:
                d.popleft()
            sense = direction(sum(v for _, v in d), sum(self.log))
            if self.ready and self.book[person] >= 0 and sense:
                issued = a ^ int(sense > 0)
        self.pending = (t, person, a, h, issued)
        return issued


def run(lib, model, x, y, p, a, mode, mark, late=-1):
    host = Host(lib, model, x, y)
    c, b, w = host.addr
    f = host.frame
    point = host.model.ctypes.data
    cursor = host.x.ctypes.data
    history = Visible()
    issued = []
    record = []
    first = None
    warm = hashlib.sha256()
    for t in range(681):
        now = 1 + 3999995 * t
        reward = 2 if t == 0 else int(issued[-1] == y[t - 1])
        if history.pending is not None:
            history.record(reward)
        demand(
            lib.tfcd_begin(
                c, b, point, cursor + 32 * (t % 680), t, 1 << 63, now, now, reward, 8000000, 1, f
            )
            == 0,
            "begin",
        )
        h = f[10]
        d = f[9]
        if t < 680 and mode in ARMS[2:] and t >= 24:
            act = history.select(t, p[t], a[t - 24], h, d)
        elif mode == "home" and 60 <= t < 680:
            act = h
        else:
            act = d
        stamp = now + (11 if t == late else 10)
        if mode == "native" or not 60 <= t < 680:
            code = lib.tfcd_seal(b, stamp, 8000000, 1, f)
        else:
            code = lib.tfcd_history_before(b, stamp, f, act)
        forced = int(t < 2 or t == late)
        demand(code == 0 and f[9] == d and f[12] == forced and f[11] == (h if forced else act), "issue")
        if history.pending is not None and f[11] != act:
            history.pending = (*history.pending[:-1], f[11])
        ok = lib.tfcd_microstep(c, w, point, 1, 1 << 63, 0, host.record)
        demand(ok == int(t > 0), "event")
        if ok:
            demand(host.record[0] == t - 1 and lib.tfcd_submit(c, w, 1) == 0, "publish")
        block = bytes(f) + (bytes(host.record) if ok else b"")
        mark.update(block)
        if t < 60:
            warm.update(block)
        if t < 680:
            issued.append(f[11])
            record.append((d, f[5], host.record[3], h))
            if first is None and f[11] != d and t >= 60:
                first = t
    digest_end = hashlib.sha256(host.state()).digest()
    mark.update(digest_end)
    return issued, record, digest_end, warm.digest(), history, first


def shadow(x, y, h, ids, guess):
    on, _, bells, _ = monitor(guess, y[24:], 8)
    offers = cut(guess, h[24:], ids[24:], y[24:], bells)
    charges = Counter()
    actions = []
    for v, p, q, b in zip(offers, ids[60:], h[60:], y[60:], strict=True):
        choice = v if on and charges[p] >= 0 else q
        charges[p] += int(choice == b) - int(q == b)
        actions.append(choice)
    return on, bells, actions


def match(a, b, y, ids, member, flips, cuts):
    total = Counter()
    stable = changed = after = during = 0
    for t in range(60, 680):
        step = int(a[t] == y[t]) - int(b[t] == y[t])
        total[ids[t]] += step
        if member[t]:
            changed += step
            if t >= cuts[0]:
                after += step
            if flips[t]:
                during += step
        else:
            stable += step
    return [
        sum(x > 0 for x in total.values()),
        sum(x == 0 for x in total.values()),
        sum(x < 0 for x in total.values()),
        changed,
        stable,
        after,
        during,
    ]


def contrast(old, now):
    count = [0] * 4
    demand(old[3] == now[3], "same warmup")
    for r, s in zip(old[1], now[1], strict=True):
        for j in range(4):
            count[j] += int(r[j] != s[j])
    return [*count[:3], int(old[2] != now[2]), count[3]]


def panel(lib, models, batch, group, world):
    mark = hashlib.sha256()
    stats = {k: [] for k in ARMS[2:]}
    diff = {k: Counter() for k in ARMS[1:]}
    paired = Counter()
    armed = Counter()
    home = near = initial = 0
    deviations = []
    for u, (model, (v, cuts)) in enumerate(zip(models, batch, strict=True)):
        x, base, p, order = v[group]
        y, member, reg = switch(p, order, cuts, base, world)
        flip = [int(a and b) for a, b in zip(member, reg, strict=True)]
        choices = references(v[1 - group], v[group])
        (knn, _), (local, _) = votes(x, np.array(y), x[:0], lengths=(48,))
        h = list(map(int, local))
        states = {}
        for name in ARMS:
            result = run(lib, model, x, y, p, choices.get(name), name, mark)
            actions = result[0]
            states[name] = result
            if name == "native":
                demand([r[3] for r in result[1]] == h, "base local")
                initial += sum(q == r for q, r in zip(actions[60:], y[60:], strict=True))
                home += sum(h[t] == y[t] for t in range(60, 680))
                near += sum(int(knn[t]) == y[t] for t in range(60, 680))
                continue
            diff[name].update(dict(zip(DIFF, contrast(states["native"], result), strict=True)))
            actual = [r[3] for r in result[1]]
            if name == "home":
                demand(actual[60:] == actions[60:], "home only")
                expected = h[60:]
            else:
                ref = choices[name]
                on, bells, expected = shadow(x, y, h, p, ref)
                demand(result[4].ready == on and result[4].bells == bells, "clock")
                armed[name] += int(on)
                take = [actions[t] != actual[t] for t in range(60, 680)]
                stats[name].append(
                    grade(take, ref[36:], actual[60:], p[60:], y[60:], member[60:], flip[60:], cuts)
                )
            for t in range(60, 680):
                if actual[t] != h[t] or actions[t] != expected[t - 60]:
                    deviations.append([u, name, t, p[t], h[t], actual[t], expected[t - 60], actions[t]])
                    break
        pair = match(states["pair"][0], states["local"][0], y, p, member, flip, cuts)
        paired.update(dict(zip(PAIR, pair, strict=True)))
    outputs = {}
    for k, all_values in stats.items():
        row = {
            a: (max if a in ("episode", "floor") else sum)(vs)
            for a, vs in zip(FIELDS, zip(*all_values, strict=True), strict=True)
        }
        win = home + row["net"] >= max(home, near)
        valid = (
            not deviations
            and row["floor"] <= 1
            and row["loans"] > 0
            and all(row[f] >= 0 for f in ("stable", "change", "later", "flipped"))
        )
        outputs[k] = dict(**row, scores_ok=win, passed=win and valid)
    compare = all(paired[k] >= 0 for k in PAIR[3:]) and paired["change"] + paired["stable"] > 0
    return dict(
        home=home,
        knn=near,
        native=initial,
        trace=mark.hexdigest(),
        methods=outputs,
        armed=armed,
        delta=diff,
        paired=paired,
        better=compare,
        issues=deviations,
        primary=stats["pair"],
    )


def score(har):
    parent = ROOT / "research/evidence/reference-size.json"
    demand(
        digest(parent) == PARENT and digest(ROOT / "research/ISSUED_HISTORY_PROTOCOL.md") == PLAN,
        "provenance",
    )
    old = json.loads(parent.read_bytes())
    demand(digest(har) == old["har"], "input")
    data = population(har)
    models, _, _ = fixture()
    cells = {}
    with TemporaryDirectory() as folder:
        lib = library(Path(folder))
        for start in (*PRIOR, *TEST):
            samples = [draw(data, start + i) for i in range(20)]
            for side, tag in enumerate(GROUPS):
                for w in WORLDS:
                    name = f"{start}/{tag}/{w}"
                    got = panel(lib, models, samples, side, w)
                    if start in PRIOR:
                        baseline = old["cells"][name]
                        for key in ("home", "knn", "primary"):
                            demand(baseline[key] == got[key], key)
                        for k in ARMS[2:]:
                            demand(baseline["methods"][k] == got["methods"][k], "unchanged action scores")
                    cells[name] = got
                    print(
                        name,
                        got["methods"]["pair"]["passed"],
                        got["better"],
                        got["delta"]["pair"],
                        flush=True,
                    )
    return dict(
        schema="tfcd.issued-history.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        fields=list(FIELDS),
        test=list(TEST),
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.har))
