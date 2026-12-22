from itertools import product

import numpy as np
import pytest

from tfcd.inquiry import inquire, narrow


def test_active_questions_skip_uninformative_first_choice():
    pool = ((0, 1, 1, 0, 0, 1, 0, 1), (0, 0, 1, 0, 1, 1, 1, 1))
    ordered = narrow(pool, lambda i: 0, budget=1, errors=0, ordered=True)
    assert ordered.decisions == (None, 1, None, 1)
    active = narrow(pool, lambda i: 0, budget=1, errors=0)
    assert active.history == ((1, 0),)
    assert active.decisions == (1, 1, 1, 1)
    assert narrow(pool, lambda i: None, budget=1, errors=0).decisions == ordered.decisions
    assert narrow(pool, lambda i: pytest.fail("cannot disambiguate")).decisions == ordered.decisions
    assert narrow((), lambda i: pytest.fail("no known policies")).decisions == (None,) * 4


def test_all_two_policy_challenges_with_any_one_bad_response():
    for mask in product(range(2), repeat=4):
        pool = ((0,) * 8, mask + (1,) * 4)
        for true, error in product(range(2), range(4)):
            calls = []

            def teach(i, truth=pool[true], error=error, calls=calls):
                assert 0 <= i < 4 and i not in calls
                calls.append(i)
                return truth[i] ^ int(len(calls) == error)

            result = narrow(pool, teach)
            assert result.remaining >= 1 and len(calls) <= 3
            assert all(v is None or v == true for v in result.decisions)
            if sum(mask) >= 3:
                assert result.decisions == (true,) * 4


def test_contradiction_silence_and_schema():
    pool = ((0, 0, 0, 0, 1, 1, 1, 1), (0, 1, 0, 0, 1, 1, 1, 0))
    a = narrow(pool, lambda i: 1, ordered=True, budget=1, errors=0)
    assert a.remaining == 0 and a.decisions == (None,) * 4
    with pytest.raises(ValueError):
        narrow(pool, lambda i: True, budget=1, errors=0)
    with pytest.raises(ValueError):
        narrow(((1,) * 7,), lambda i: 0)
    with pytest.raises(ValueError):
        narrow(pool, lambda i: 0, budget=4)


def test_observer_gets_only_a_copy_of_a_non_target_stimulus():
    probes = np.eye(4)
    targets = probes * 2

    class Stored:
        def responses(self, data):
            assert data.shape == (8, 4)
            return ((0,) * 8, (1,) * 8)

    def callback(stimulus):
        assert stimulus.sum() == 1
        stimulus[:] = 33
        return 1

    assert inquire(Stored(), probes, targets, callback).decisions == (1,) * 4
    assert np.array_equal(probes, np.eye(4))
    with pytest.raises(ValueError):
        inquire(Stored(), probes, probes, callback)
