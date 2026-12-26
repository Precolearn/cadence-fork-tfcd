"""Operational tests with the ordinary voter hidden behind a clocked callback."""

import json
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_pivotal_return as other
import pivotal_return_scores as study


def recover(n, action, read):
    """Only past ordinary receipts enter action. Corrections trigger complete replay."""
    replies = []
    verified = set()
    stopped = False
    tape = []
    moves = []
    for t in range(n):
        if t >= 5:
            replies.append(read(t, t - 5, 0))
        baseline = action(t, replies)
        if not stopped:
            for j in range(len(replies)):
                if j in verified:
                    continue
                alt = replies.copy()
                alt[j] ^= 1
                if action(t, alt) == baseline:
                    continue
                ticket = read(t, j, 1)
                tape.append((t, j))
                if ticket != replies[j]:
                    replies[j] = read(t, j, 2)
                    tape.append((t, j))
                    baseline = action(t, replies)
                    stopped = True
                    break
                verified.add(j)
        moves.append(baseline)
    return moves, tape


def play(n, action, truth, wrong=(-1, -1)):
    visited = set()

    def read(t, i, kind):
        assert t >= i + 5 and (i, kind) not in visited
        visited.add((i, kind))
        assert kind == 0 or (i, kind - 1) in visited
        return truth[i] ^ int(wrong == (i, kind))

    return recover(n, action, read)


def ideal(n, action, y):
    return [action(t, y[: max(t - 4, 0)]) for t in range(n)]


def force(n, action, y):
    clean = ideal(n, action, y)
    due = []
    for i in range(len(y)):
        z = y.copy()
        z[i] ^= 1
        alt = ideal(n, action, z)
        if alt != clean:
            due.append((next(j for j in range(n) if clean[j] != alt[j]), i))
    assert play(n, action, y) == (clean, sorted(due))
    for _, j in due:
        path, tape = play(n, action, y, (j, 1))
        assert path == clean and tape[-1] == tape[-2]
    for j in range(len(y)):
        path, tape = play(n, action, y, (j, 0))
        assert path == clean and len(tape) <= len(y) + 1
    return len(due)


def test_every_boolean_function_of_three_mature_bits():
    for table in range(256):

        def action(t, r, table=table):
            return (table >> sum(x << j for j, x in enumerate(r))) & 1 if t == 7 else 0

        assert sum(force(8, action, list(y)) for y in product(range(2), repeat=3)) % 2 == 0


@pytest.mark.parametrize("n", [2, 3, 5, 10, 26])
def test_clean_zero_is_not_an_adversarial_price(n):
    def threshold(t, r):
        return int(t == n + 4 and sum(r) >= 2)

    y = [0] * n
    assert not force(n + 5, threshold, y)
    assert len(play(n + 5, threshold, y, (0, 0))[1]) == n - 1


def test_equal_score_is_not_equal_actions():
    def order(t, r):
        return r[0] ^ (t == 6) if t >= 5 else 0

    base = ideal(7, order, [0, 0])
    other_path = ideal(7, order, [1, 0])
    assert sum(base) == sum(other_path) == 1 and base != other_path
    assert force(7, order, [0, 0]) == 1


def test_a_nonborrowed_return_can_become_pivotal_late():
    def action(t, r):
        return int(t == 6 and all(r))

    assert play(7, action, [0, 1], (0, 0)) == ([0] * 7, [(6, 0), (6, 0)])
    assert play(7, action, [1, 1])[1] == [(6, 0), (6, 1)]


def test_corrected_history_survives_later_decisions():
    def action(t, r):
        return r[0] ^ (t == 6) if t >= 5 else 0

    moves, paid = play(7, action, [0, 1], (0, 0))
    assert moves[5:] == [0, 1] and paid == [(5, 0), (5, 0)]


def test_shared_cause_violates_the_promise():
    def action(t, r):
        return r[0] if t >= 5 else 0

    assert recover(6, action, lambda t, i, k: int(k < 2))[0] != ideal(6, action, [0])


@pytest.fixture(scope="module")
def executable(tmp_path_factory):
    binary = tmp_path_factory.mktemp("pivotal") / "audit"
    study.build(binary)
    return binary


@pytest.mark.parametrize(
    "data",
    [bytes([20, 2]), bytes([100, 1]), bytes([21, 13]), bytes([21, 3]) + b"0" * 63, bytes([25, 4, 1])],
)
def test_invalid_records_fail_closed(executable, data):
    assert subprocess.run([str(executable)], input=data, capture_output=True, check=False).returncode != 0


@pytest.mark.parametrize("n", [21, 26, 34, 64, 106, 127])
@pytest.mark.parametrize("m", [2, 5, 9])
def test_both_replayers_and_all_mature_corrections(executable, n, m):
    rng = np.random.default_rng([n, m, 512])
    y, *options, ref = rng.integers(0, 2, (m + 2, n)).tolist()
    item = ("full/file", "native", 0, 1, y, options, ref)
    ((_, matrix),) = study.restore(executable, [item])

    def bits(a):
        return sum(b << j for j, b in enumerate(a))

    expected = other.variants(n, bits(y), list(map(bits, options)))
    assert np.array_equal(expected, matrix)
    views = study.item_stats(item, matrix)[2]
    lost = other.word(n, bits(y) ^ bits(options[1]))
    for j, name in enumerate(study.METHODS):
        assert views[name] == other.trace(
            expected[:, j, 0], expected[:, j, 1], lost, list(map(bits, options)), name
        )


def test_noncausal_ticket_is_rejected():
    with pytest.raises(RuntimeError, match="causality"):
        study.verify_clock(np.array([[0, 5, 0, 0, 0, 0, 0]]))


def test_cost_and_observability_are_different():
    report = json.loads((study.ROOT / "research/evidence/pivotal-return.json").read_bytes())
    assert report["protocol"] == study.PLAN and report["program"] == study.BUILT
    rows = [v["native/file"]["first"] for v in report["cells"].values()]
    assert sum(r["asked"] for r in rows) == 6614 and sum(r["worst"] for r in rows) == 10423
    assert max(r["burst"] for r in rows) == 34 and sum(r["unused"] for r in rows) == 4015
    assert all(r["unused"] >= r["warm"] and r["asked"] <= r["worst"] <= r["blind_worst"] for r in rows)
