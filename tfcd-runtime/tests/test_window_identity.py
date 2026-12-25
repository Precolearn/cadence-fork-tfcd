"""Distinguish repeated recordings from legitimate revisits and check paired accounting."""

import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_window_identity as audit
import window_identity_eval as ledger
import window_identity_scores as results


def recording():
    raw = np.zeros(151, dtype=ledger.TYPE)
    raw["person"] = 1629
    raw["code"] = b"D"
    raw["code"][101:] = b"E"
    raw["time"] = np.arange(len(raw))
    raw["axis"][:, 1] = 9.80665
    return raw


@pytest.mark.parametrize(
    ("key", "value"), [("time", 87), ("axis", 0.0001), ("person", 1628), ("code", b"E")]
)
def test_only_an_exact_whole_file_may_collapse(key, value):
    file = recording()
    pair = np.r_[file, file]
    assert ledger.repeated(pair)
    assert not ledger.repeated(file)
    assert not ledger.repeated(pair[:-1])
    assert not ledger.repeated(pair[:0])
    pair[len(file) + 3][key] = value
    assert not ledger.repeated(pair)


def test_same_posture_and_axes_at_later_times_are_distinct():
    file = recording()
    a, b, c = list(ledger.windows(file))
    assert a[0] != b[0] != c[0]
    np.testing.assert_equal(a[1], b[1])
    assert (a[2], b[2], c[2]) == (0, 0, 1)
    file["code"][49:52] = b"F"
    assert [label for _, _, label in ledger.windows(file)] == [1]


def trial():
    zeros = [0] * 88
    return dict(
        person=1630,
        world="fixed",
        pick=list(range(88)),
        warm=16,
        repeat=1,
        truth=zeros.copy(),
        reported=zeros.copy(),
        native=zeros.copy(),
        local=zeros.copy(),
        candidate=zeros.copy(),
        scoped=dict(flag=zeros.copy(), action=zeros.copy()),
        route=dict(pick=zeros.copy()),
        region=dict(pick=zeros.copy()),
        projection=dict(pick=zeros.copy()),
    )


@pytest.mark.parametrize("name", ledger.STUDIES)
@pytest.mark.parametrize("field", [None, "truth", "reported"])
def test_separate_different_answers_from_different_questions(name, field):
    before = trial()
    after = deepcopy(before)
    key, label = results.SELECTION[name]
    after[key][label][15:18] = [1] * 3
    after["scoped"]["flag"][17] = 1
    after["candidate"][20] = 1
    if field:
        after[field][22] = 1
    values = results.paired(name, before, after)
    independent = [0] * 23
    audit.accumulate(name, before, after, independent)
    assert values == independent
    assert values[1] == 72 and values[7] == 70 - int(field == "truth")
    assert values[13:20] == [int(field == "truth"), int(field == "reported"), 2, 0, 1, 1, 0]
    assert values[20:] == ([0, 0, 0] if field else [1, 72, 70])


@pytest.mark.parametrize(
    ("field", "replacement"),
    [("person", 1631), ("repeat", 2), ("world", "stay"), ("pick", list(range(88))[::-1]), ("warm", 17)],
)
def test_no_unmatched_trials(field, replacement):
    row = trial()
    with pytest.raises(RuntimeError, match="changed cohort"):
        results.paired("handset", row, {**row, field: replacement})


def test_nonbinary_and_reused_inputs_fail():
    row = trial()
    row["candidate"][52] = 2
    with pytest.raises(RuntimeError, match="binary"):
        results.paired("projection", row, row)
    row["pick"][87] = 0
    with pytest.raises(RuntimeError, match="draw"):
        results.paired("handset", row, row)


def test_test_rows_may_not_disappear_from_the_pair():
    x = np.arange(80).reshape(20, 4)
    p = np.repeat([1600, 1631], 10)
    mask = np.ones(20, dtype=bool)
    mask[-1] = False
    with pytest.raises(ValueError, match="test population"):
        list(audit.banks((x, np.arange(20) % 2, p, mask)))
