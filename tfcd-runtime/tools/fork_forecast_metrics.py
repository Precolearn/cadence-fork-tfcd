"""Check delayed closed-loop fork logs and derive the finite-horizon effect labels."""

import numpy as np
from fault_eval import demand
from fork_forecast_eval import TRIALS, world
from fork_forecast_fit import HORIZONS

MEASURES = ["hits", "queries", "admitted", "pending", "prefix", "net4"]


def bit(a, k):
    return (a & (1 << k)) != 0


def validate(rows, paths, times, x):
    # Attach the last four issued actions to the front of each continuation for deliveries.
    labels = np.stack([world(p, i, name, x[i]) for p, i, name in TRIALS])
    i = np.arange(len(rows))[:, None, None]
    t = times[..., None] + np.arange(-4, 100)
    all_labels = labels[i, t]
    history = rows[i, t]
    demand(np.array_equal(paths[:, :, 0], history[:, :, 4:]), "unmodified continuation")
    demand(np.all((paths[:, :, :, 0] & 24) == (paths[:, :, :1, 0] & 24)), "votes at fork")
    arms = np.arange(5)[:, None]
    span = np.arange(100)
    active = ((arms == 1) & (span == 0)) | (((arms == 2) | (arms == 3)) & (span < 20))
    demand(np.all(bit(paths, 2) == active), "treatment duration")
    demand(np.array_equal(bit(paths, 0), np.where(active, bit(paths, 4), bit(paths, 3))), "voter")
    before = np.broadcast_to(history[:, :, None, :4], (*paths.shape[:-1], 4))
    full = np.concatenate((before, paths), axis=-1)
    ask = bit(full, 1)
    issued = bit(full, 0)
    expected = issued == all_labels[:, :, None]
    matches = issued[:, :, :, :-4] == bit(paths, 7)
    demand(np.array_equal(bit(paths, 5), ask[:, :, :, :-4] & matches), "commit")
    demand(np.array_equal(bit(paths, 6), ask[:, :, :, :-4] & expected[:, :, :, :-4]), "outcome")
    demand(not (bit(paths, 7) & ~ask[:, :, :, :-4]).any(), "unasked")
    demand(
        np.array_equal(ask[:, :, 3], ask[:, :, 0]) and np.array_equal(ask[:, :, 4], ask[:, :, 2]), "swap"
    )
    for k in (1, 2):
        demand(np.array_equal(ask[:, :, k, :9], ask[:, :, 0, :9]), "early response")
    due = ask[:, :, :, :-4] & ~bit(paths, 6)
    prev = bit(rows[:, :-4], 1) & ~bit(rows[:, 4:], 6)
    prior = prev[i, t[:, :, :2] - 2]
    missed = np.concatenate((np.broadcast_to(prior[:, :, None], (*paths.shape[:-1], 2)), due), axis=-1)
    bursts = missed[:, :, :, :-2] | missed[:, :, :, 1:-1]
    tick = t[:, :, 4:]
    phase = np.array([p for p, _, _ in TRIALS])[:, None, None]
    regular = (((tick % 4) == phase) & (tick < 676))[:, :, None]
    extras = bursts & ~regular & (tick[:, :, None] < 676)
    absolute = np.arange(680)
    planned = ((absolute < 64) | (absolute % 4 == phase[:, 0])) & (absolute < 676)
    baseline = bit(rows, 1)
    demand(not bit(rows, 2).any() and np.array_equal(bit(rows, 0), bit(rows, 3)), "A")
    demand(
        np.array_equal(
            bit(rows[:, 4:], 6), baseline[:, :676] & (bit(rows[:, :676], 0) == labels[:, :676])
        ),
        "original outcomes",
    )
    demand(
        np.array_equal(
            bit(rows[:, 4:], 5), baseline[:, :676] & (bit(rows[:, :676], 0) == bit(rows[:, 4:], 7))
        ),
        "original commitments",
    )
    demand(
        not (rows[:, :4] & 224).any() and not (bit(rows[:, 4:], 7) & ~baseline[:, :676]).any(), "prefix"
    )
    start = np.zeros_like(baseline)
    start[:, 5:] |= prev[:, :675]
    start[:, 6:] |= prev[:, :674]
    more = start & ~planned & (absolute < 676)
    demand(np.array_equal(baseline, planned | (more & (more.cumsum(1) <= 31))), "pre-fork budget")
    used = (baseline & ~planned).cumsum(1)
    remaining = 31 - used[np.arange(len(rows))[:, None], times - 1]
    expected_q = regular | (extras & (extras.cumsum(3) <= remaining[:, :, None, None]))
    demand(np.array_equal(ask[:, :, :3, 4:], expected_q[:, :, :3]), "adaptive schedule")
    return expected[:, :, :, 4:], ask


def outcomes(rows, paths, times, x):
    right, ask = validate(rows, paths, times, x)
    accepted = bit(paths, 5)
    delta = right.astype("i2") - right[:, :, :1]
    prefix = np.minimum.accumulate(delta.cumsum(3, dtype="i2"), axis=3)
    columns = []
    for h in HORIZONS:
        hits = right[:, :, :, :h].sum(3)
        requests = ask[:, :, :, 4 : 4 + h].sum(3)
        kept = accepted[:, :, :, :h].sum(3)
        pending = ask[:, :, :, h : 4 + h].sum(3)
        low = np.minimum(0, prefix[:, :, :, h - 1])
        net = 4 * (hits - hits[:, :, :1]) - (requests - requests[:, :, :1])
        columns.append(np.stack((hits, requests, kept, pending, low, net), axis=-1))
    return np.stack(columns, axis=2).astype("<i2")
