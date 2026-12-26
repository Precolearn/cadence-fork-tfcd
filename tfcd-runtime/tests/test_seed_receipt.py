"""The closed ledger has to pay for each pending decision, even during runs of wins."""

import json
import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_seed_receipt as check
import seed_receipt_scores as score


def run(y, mode="rolling", cap=1, lie=-1):
    return score.build(y, [0] * len(y), [1] * len(y), mode, cap, lie)


@pytest.mark.parametrize("mode,cap", list(product(("rolling", "late", "stop"), (0, 1, 2, None))))
def test_all_short_histories_with_every_reachable_single_fault(mode, cap):
    cases = 0
    for digits in product(range(3), repeat=6):
        # H and C agree, C wins, C loses.
        c = [int(v != 0) for v in digits]
        y = [int(v == 1) for v in digits]
        home = [0] * 6
        initial = score.build(y, home, c, mode, cap)
        a, k, cost = initial
        h = 0
        for i, action in enumerate(a):
            h += int(action == y[i]) - int(y[i] == 0)
            assert h >= 0
        v = sum(bit << i for i, bit in enumerate(y))
        u = sum(bit << i for i, bit in enumerate(c))
        assert k == check.schedule(6, v, u, mode, 6 if cap is None else cap)[-1]
        assert score.totals(y, home, home, initial)["behind"] == 0
        for fault in range(1, cost + 1):
            assert score.build(y, home, c, mode, cap, fault) == (a, k, cost + 1)
            cases += 1
    assert (cases == 0) == (cap == 0)


@pytest.mark.parametrize("n", list(range(1, 17)))
def test_direct_effect_and_no_early_reward(n):
    home = [0] * n
    y = [1] * n
    a, b, t = run(y)
    assert t == 2 and a == [int(i in (0, 1, 6, 7) or 11 <= i < 15) for i in range(n)]
    assert b[0] == score.CHECK
    late = run(y, "late")
    assert late[0][:5] == [1] + [0] * min(n - 1, 4)
    for j in range(1, n):
        changed = y.copy()
        changed[j] = 0
        assert run(changed)[0][: j + 5] == a[: j + 5]
    assert score.totals(y, home, home, (a, b, t))["direct"] == 1


def test_incorrect_first_proposal_never_funds_a_borrow():
    a, k, t = run([0] + [1] * 16, lie=1)
    assert (a, k, t) == ([0] * 17, [score.CHECK] + [score.DECLINE] * 16, 3)
    assert run([1] * 9, cap=0)[0] == [0] * 9


@pytest.mark.parametrize("value", [0, 1])
def test_a_common_failure_can_reverse_the_answer(value):
    replies = iter([value ^ 1, value ^ 1, value])
    assert score.confirm(lambda: next(replies)) != value
    assert next(replies) == value


def test_direct_wins_can_hide_a_loss_on_unchecked_decisions():
    y = [1, 0, 1]
    s = score.totals(y, [0] * 3, [0] * 3, run(y, cap=None))
    assert s["direct"] == 2 and s["net"] == -1 and s["floor"] == -1 and s["behind"] == 0


def test_one_ticket_not_a_free_retry_after_loss():
    y = [1] * 9
    y[1] = 0
    _, k, _ = run(y)
    assert k == [score.CHECK, score.USE] + [score.DECLINE] * 7


def test_totals_and_matched_counterfactual():
    root = json.loads((score.ROOT / "research/evidence/seed-receipt.json").read_bytes())
    assert root["primary"] == "rolling-1" and root["protocol"] == score.PLAN
    cells = root["cells"]["native"]
    assert len(cells) == 12
    rows = [v["policies"]["rolling-1"] for v in cells.values()]
    assert sum(r["score"] for r in rows) == 101658
    assert sum(r["net"] for r in rows) == 6271
    assert sum(r["checked"] for r in rows) == 1628
    assert (
        min(v["policies"]["rolling-1"]["adjusted"] - v["scores"]["knn48"] for v in cells.values()) == 118
    )
    assert all(
        r["net"] == r["score"] - r["paid_only"] and r["net"] > 0 and r["behind"] == 0 for r in rows
    )
