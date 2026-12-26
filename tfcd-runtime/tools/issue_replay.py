"""Pre-seal research loop. A strategy sees the current proposal and the previous receipt only."""

import hashlib

from check_expiry import Host
from fault_eval import demand


def issue(lib, model, x, y, policy, mark):
    live = Host(lib, model, x, y)
    channel, actor, teacher = live.addr
    f = live.frame
    chosen = []
    default = []
    fallback = []
    for t in range(681):
        now = 1 + 3999995 * t
        reward = 2 if not t else int(chosen[-1] == y[t - 1])
        if t:
            policy.receive(t - 1, reward)
        demand(
            lib.tfcd_begin(
                channel,
                actor,
                live.model.ctypes.data,
                live.x.ctypes.data + 32 * (t % 680),
                t,
                1 << 63,
                now,
                now,
                reward,
                8000000,
                1,
                f,
            )
            == 0,
            "begin",
        )
        d, h = f[9], f[10]
        want = d if t == 680 else policy.choose(t, d, h)
        if t >= 60 and t < 680:
            rc = lib.tfcd_history_before(actor, now + 10, f, want)
        else:
            rc = lib.tfcd_seal(actor, now + 10, 8000000, 1, f)
        demand(
            rc == 0 and f[9] == d and f[12] == int(t < 2) and f[11] == (h if t < 2 else want), "sealed"
        )
        micro = lib.tfcd_microstep(channel, teacher, live.model.ctypes.data, 1, 1 << 63, 0, live.record)
        demand(micro == int(t > 0), "delivery")
        if t:
            demand(live.record[0] == t - 1 and lib.tfcd_submit(channel, teacher, 1) == 0, "submission")
        mark.update(bytes(f))
        if t:
            mark.update(bytes(live.record))
        if t < 680:
            chosen.append(f[11])
            default.append(d)
            fallback.append(h)
    mark.update(hashlib.sha256(live.state()).digest())
    return chosen, default, fallback
