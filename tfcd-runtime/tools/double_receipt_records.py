"""Fixed-width record contract and deterministic reduction for the two-ballot tests."""

import hashlib

import numpy as np
from fault_eval import demand

GROUPS = ("clean", "single", "both", "same", "adjacent", "apart")
PHYSICAL = (1, 2, 1, 4, 4, 4)
COLUMNS = (
    "first",
    "second",
    "type",
    "new",
    "online",
    "delivered",
    "asked",
    "written",
    "false_used",
    "loss",
    "late_loss",
    "new_miss",
    "longest",
    "lost",
    "changed",
    "last_change",
    "misses",
    "slips",
    "deadline",
    "hold",
    "first_fail",
    "loss_case",
    "bad_case",
    "r0",
    "r1",
    "r2",
    "r3",
    "s0",
    "s1",
    "s2",
    "s3",
)
TOTALS = (
    "new",
    "online",
    "delivered",
    "asked",
    "written",
    "false_used",
    "loss",
    "late_loss",
    "new_miss",
    "lost",
    "changed",
    "last_change",
    "misses",
    "slips",
    "deadline",
    "hold",
    "loss_case",
    "bad_case",
)
PEAKS = ("longest", "late_loss", "loss", "lost", "asked")
ID = {key: i for i, key in enumerate(COLUMNS)}


def reduce_block(values):
    """End of first miss, then fault separation, then the two issue times. Retention is last."""
    matrix = np.asarray(values, dtype="<i4")
    demand(matrix.shape[1] == len(COLUMNS) and len(matrix) > 0, "metrics")
    summary = {}
    for code, key in enumerate(GROUPS):
        r = matrix[matrix[:, ID["type"]] == code]
        if not len(r):
            continue
        fields = dict(zip(COLUMNS, r.T, strict=True))
        bad = fields["bad_case"].astype(bool)
        fail = fields["first_fail"]
        demand(np.array_equal(bad, fail >= 0), "failure ordering")
        period = r[:, ID["r0"] : ID["s0"]]
        drop = r[:, ID["s0"] :]
        late = (period == 0) | (period > 42)
        risk = late | (drop > 0)
        # The old single-conflict study must be matched on every branch.
        if code < 2:
            demand(not bad.any(), "single regression")
        first = []
        if bad.any():
            j, k = fields["first"], fields["second"]
            winner = np.lexsort((k, j, np.maximum(0, k - j), np.where(bad, fail, 1000)))[0]
            first = r[winner].tolist()
        worst = r[int(np.argmax(fields["lost"]))].tolist() if fields["loss_case"].any() else []
        summary[key] = dict(
            paths=len(r),
            ballot_masks=len(r) * PHYSICAL[code],
            sums={v: int(fields[v].sum()) for v in TOTALS},
            peak={v: int(fields[v].max()) for v in PEAKS},
            latest=period.max(0).tolist(),
            on_time=(~late.any(0)).astype(int).tolist(),
            sustained=(~risk.any(0)).astype(int).tolist(),
            new_fail=int(np.count_nonzero(bad & fields["new"].astype(bool))),
            paired=int(np.count_nonzero(risk[~fields["new"].astype(bool)])) if code >= 3 else 0,
            missed=late.sum(0).tolist(),
            lost_again=(drop > 0).sum(0).tolist(),
            first=first,
            worst=worst,
            trace=hashlib.sha256(r.tobytes()).hexdigest(),
        )
    return summary
