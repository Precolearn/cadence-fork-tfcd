"""Recover the feedback predicates without access to an instrumented actor."""

import math

import numpy as np
from check_bank_count import HOT
from check_context_lock import check
from check_issued_outcome import action
from check_margin_witness import GATE
from check_reasons_immediate import codewords
from check_switch_outage import normalize

from tfcd.session import AuditSession


def criterion(v, mode, value):
    return int(v > 0.2) | (2 if mode == 1 else 0) | (4 if value < 0.2 else 0)


def value(w, now, key, c, a, fresh):
    # The snapshot arrives before the feedback. The hot rows consulted
    # by that feedback are the old rows, not the rows it leaves behind.
    off = HOT + 482 * c
    n = int(w[off])
    rows = w[off + 2 : off + 2 + n * 5].reshape(-1, 5)
    sim = (rows[:, :4].view("<f8") * key[:4]).cumsum(1)[:, -1]
    score = 0.0
    for k in np.argsort(-sim, kind="stable")[:3]:
        if sim[k] <= 0.7:
            break
        label = int(rows[k, 4]) - 2
        if abs(label) == a + 1:
            score += math.copysign((float(sim[k]) - 0.7) / 0.3, label)
    if fresh:
        v = 269 + 32 * c + 16 * a
        dot = float((now[v : v + 16].view("<f8") * key).cumsum()[-1])
        score += 4.0 * max(0.0, dot * math.sqrt(0.5) - 0.7)
    return score


def inspect(old, cur, prior, latest, j, t, earned, policy):
    action_id = prior.action
    before, after = prior.context, latest.context
    ready = not latest.local
    if old is None:
        check(prior.tick == 0 and not ready and cur[1] == 2, "initial")
        amount = 0.0
        prev = next_vote = 0.0
        old = np.zeros_like(cur)
    else:
        check(
            old[1] == prior.tick + 1
            and old[5] == action_id
            and old[7] == before
            and old[GATE] == prior.mode,
            "previous",
        )
        f = old.view("<f8")
        amount = float(f[GATE + 26 + action_id])
        key = f[GATE + 6 : GATE + 22]
        prev = value(old, cur, key, before, action_id, ready)
        next_vote = value(old, cur, key, after, action_id, ready)
    check(latest.tick + 1 == cur[1] and cur[7] == after and latest.version == cur[9], "new snapshot")
    v = -amount if earned else amount
    mask = criterion(v, prior.mode, next_vote)
    store = bool(mask & codewords(policy)[int(earned)])
    slot = 96
    for c in range(2):
        offset = HOT + c * 482
        size, tail = map(int, old[offset : offset + 2])
        step = int(c == after and store)
        check(
            cur[offset] == min(size + step, 96) and cur[offset + 1] == (tail + step) % 96,
            "write position",
        )
        if step:
            slot = tail
            base = offset + 2 + slot * 5
            check(int(cur[base + 4]) - 2 == (action_id + 1) * (1 if earned else -1), "entry sign")
        if prior.tick:
            start = offset + 2
            moved = (cur[start : offset + 482] != old[start : offset + 482]).reshape(-1, 5).any(1)
            check(not any(k != tail or not step for k in np.flatnonzero(moved)), "other slots")
    return [
        j,
        t,
        action_id,
        int(earned),
        v,
        prior.mode,
        before,
        prev,
        after,
        next_vote,
        mask,
        slot,
        int(ready),
    ]


def reconstruct(lib, policy, model, x, freeze, table, fault):
    sent, asked, _, kept, replay, _, paid = table
    points = np.flatnonzero(kept).tolist()
    subject = AuditSession(model, library=lib, guarded=True)
    old = None
    entry = []
    previous = action(subject, x[points[0]], None)
    for j, k in zip(points, [*points[1:], None], strict=True):
        check(previous.action == sent[j] == replay[j], "issued receipt")
        latest = action(subject, freeze if k is None else x[k], bool(paid[j]))
        cur = np.frombuffer(subject.checkpoint(), "<u8", offset=64)
        row = inspect(old, cur, previous, latest, j, 680 if k is None else k + 4, bool(paid[j]), policy)
        if row[11] < 96:
            pos = HOT + 482 * row[8] + 2 + 5 * row[11]
            check(np.array_equal(cur[pos : pos + 4].view("<f8"), normalize(x[[j]])[0]), "written point")
        entry.append(row)
        old, previous = cur, latest
    omitted = []
    mismatch = []
    for j in np.flatnonzero(asked).tolist():
        if not kept[j]:
            (omitted if j == fault or j + 4 >= 680 else mismatch).append(j)
    return dict(entries=entry, rejected=mismatch, missing=omitted, fault=fault)
