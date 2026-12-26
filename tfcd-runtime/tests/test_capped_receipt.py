"""Test the clocked queue against an independent replay and adverse suffixes."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import capped_receipt_scores as study
import check_capped_receipt as other


@pytest.fixture(scope="module")
def compiler(tmp_path_factory):
    exe = tmp_path_factory.mktemp("slot") / "queue"
    study.build(exe)
    return exe


def pack(bits):
    return sum(x << i for i, x in enumerate(bits))


def trial(y, opts):
    return ("full/file", "native", 0, 1, y, opts, None)


@pytest.mark.parametrize("seed", range(16))
def test_full_replay_including_all_adaptive_faults(seed, compiler):
    n = (21, 25, 31, 43, 65, 96, 127)[seed % 7]
    m = 2 + (seed % 11)
    y, *options = np.random.default_rng(seed).integers(0, 2, (m + 1, n)).tolist()
    data = next(study.restore(compiler, [trial(y, options)]))[1]
    expected = other.generate(n, pack(y), list(map(pack, options)))
    assert np.array_equal(data, expected)
    lost = np.asarray(y) != options[1]
    for b in (2, 3):
        state, stats = other.check_one(expected, n, pack(y), list(map(pack, options)), b)
        assert study.last_state(data[0, 0], lost) == state
        assert study.stats(data, lost, b) == stats


def test_future_labels_and_forecasts_cannot_move_requests(compiler):
    n = 41
    y, *opts = np.random.default_rng(935).integers(0, 2, (7, n)).tolist()
    items = [trial(y, opts)]
    for t in range(5, n):
        start = t - 4
        items.append(trial(y[:start] + [1 - v for v in y[start:]], opts))
        items.append(trial(y, [v[: t + 1] + [1 - x for x in v[t + 1 :]] for v in opts]))
    rows = study.restore(compiler, items)
    reference = next(rows)[1]
    for ix, (_, data) in enumerate(rows):
        t = ix // 2 + 5
        assert np.array_equal(reference[:, 0, : t + 1], data[:, 0, : t + 1])
        for j in (2, 4):

            def prefix(log, t=t, j=j):
                return np.where((log[:, j] <= t)[:, None, :], log[:, j : j + 2], 0)

            assert np.array_equal(prefix(reference), prefix(data))


@pytest.mark.parametrize("m", [2, 3, 4])
def test_every_tie_and_the_first_forecast_that_can_change_it(m):
    e = np.array(list(product(range(7), repeat=m)), dtype=np.int16).T
    pick, rho = other.ranking(e)
    assert np.all(rho >= 0)
    for i, costs in enumerate(e.T):

        def choose(c):
            return int(np.argmin(c)) if c[0] - min(c) >= 3 else 0

        assert choose(costs) == pick[i]
        d = np.zeros(m, dtype=int)
        d[pick[i]] = 1
        assert choose(costs + d * rho[i]) == pick[i]
        assert choose(costs + d * (rho[i] + 1)) != pick[i]


@pytest.mark.parametrize("b", [2, 3])
def test_reject_a_late_urgent_ticket_and_no_spare(b):
    n = 25
    sample = np.zeros((n - 4, 6, n), np.uint8)
    sample[0, 1, 15] = 20
    sample[0, 2 * b - 2, 15] = 21
    sample[0, 2 * b - 1, 15] = b + 4
    with pytest.raises(RuntimeError, match="late"):
        study.stats(sample, np.zeros(n), b)
    sample[0, 2 * b - 2, 15] = 20
    with pytest.raises(RuntimeError, match="reserve"):
        study.stats(sample, np.zeros(n), b)


@pytest.mark.parametrize("b", [2, 3])
def test_too_many_due_now_is_not_an_optional_question(b):
    bounds = np.full((1, b), 20, dtype=int)
    empty = np.zeros((1, 25), np.uint8)
    with pytest.raises(ValueError, match="spare"):
        other.allocate(20, b, bounds, empty.copy(), empty.copy())


def test_first_gain_then_exactly_spent_and_no_pending():
    lost = np.zeros(32, dtype=bool)
    moves = np.zeros(32, dtype=np.uint8)
    assert study.last_state(moves, lost) == "never"
    moves[20] = 1
    assert study.last_state(moves, lost) == "first_loss"
    lost[20] = True
    moves[25] = 1
    assert study.last_state(moves, lost) == "spent"
    moves[25] = 0
    moves[27] = 1
    assert study.last_state(moves, lost) == "open"


def test_unanimity_removes_every_fee(compiler):
    y = [0, 1] * 26
    data = next(study.restore(compiler, [trial(y, [y, y, y])]))[1]
    assert not data.any()


def test_original_file_peak_and_replay_cost():
    saved = json.loads((study.ROOT / "research/evidence/capped-receipt.json").read_bytes())
    assert saved["protocol"] == study.PLAN and saved["program"] == study.BUILT
    for b, n in ((2, 84258), (3, 77109)):
        groups = [v["native/file"][str(b)] for v in saved["cells"].values()]
        assert sum(g["all"]["asked"] for g in groups) == n
        assert sum(g["all"]["score"] for g in groups) == 91286
        for g in groups:
            assert g["all"]["burst"] == b
            assert g["all"]["delay_ordinary"] > 0 and g["all"]["delay_extra"] > 0
            for key in ("people", "asked", "early", "urgent", "pivotal", "score", "worst"):
                assert sum(g[k].get(key, 0) for k in study.LOCKS) == g["all"][key]
