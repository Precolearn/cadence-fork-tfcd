"""Check eligibility, receipt causality and the two distinct onset coordinates."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_mode_site as audit
import mode_site_eval as generate
import mode_site_scores as score
from single_fault_eval import mask


def history(arm="C", split=False, site=-1):
    # Wrong at 0 and 1. At 8, the issued answers agree but the current votes can differ.
    y = np.zeros(680, bool)
    y[:2] = True
    row = np.zeros((15, 680), bool)
    row[1] = mask("delayed", 1, 0)
    arrived = row[1].copy()
    arrived[676:] = False
    row[10, 6:] = True
    row[11, 6:13] = True
    if arm == "C":
        row[9, 6:13] = True
    if site >= 0:
        row[9, site] ^= True
    row[13, 8] = split
    if arm == "S":
        row[14, 6:13] = True
        row[14, 8] = not split
    elif arm == "R":
        row[14, 8] = split
    else:
        row[14] = row[9]
    row[4, 8] = split and row[14, 8]
    row[3] = arrived & ~row[4]
    row[5] = arrived & ~y
    row[6] = row[3] & row[5]
    return row, y


def validate(row, y, arm, j):
    score.check_mode(row, arm, j, y, 1)
    assert audit.reconstruct(row, None, None, None, y, None, 1, arm, j, False) == 0


@pytest.mark.parametrize("arm", list("CERS"))
@pytest.mark.parametrize("split", [False, True])
def test_same_issued_action_different_replay(arm, split):
    row, y = history(arm, split)
    validate(row, y, arm, -1)
    assert row[3, 8] == (not split or arm in "ES")
    assert generate.sites(row).tolist() == audit.eligible(row) == list(range(6, 13))


@pytest.mark.parametrize("arm", list("CE"))
@pytest.mark.parametrize("split", [False, True])
def test_toggle_only_the_equal_site(arm, split):
    row, y = history(arm, split, 8)
    validate(row, y, arm, 8)
    base, _ = history(arm, split)
    other, _ = history("EC"[arm == "E"], split)
    assert score.effect(base, other, row, 8, y) == [
        8,
        0,
        -1,
        8 if split else -1,
        0,
        int(not split),
        1,
        int(not split),
    ]


@pytest.mark.parametrize(
    "channel,t",
    [
        (0, 8),
        (1, 71),
        (3, 8),
        (4, 8),
        (5, 8),
        (6, 8),
        (9, 6),
        (10, 5),
        (11, 5),
        (12, 678),
        (13, 8),
        (14, 6),
    ],
)
def test_detect_wrong_mode_or_receipt(channel, t):
    row, y = history("R", True)
    row[channel, t] ^= True
    with pytest.raises(RuntimeError):
        score.check_mode(row, "R", -1, y, 1)
    with pytest.raises(ValueError):
        audit.reconstruct(row, None, None, None, y, None, 1, "R", -1, False)


@pytest.mark.parametrize(
    "coord,role", [(0, "issued"), (1, "schedule"), (3, "admission"), (2, "retention"), (7, "J"), (8, "L")]
)
def test_correct_onset_role(coord, role):
    base, _ = history()
    sample = base.copy()
    sample[coord, [71, 132]] ^= True
    found = score.onset(sample, base)
    assert found == audit.compare(sample, base)
    assert dict(zip(score.DELTA, found, strict=True))[role] == 71
    assert found.count(-1) == 5


@pytest.mark.parametrize(
    "channel,t", [(0, 12), (1, 11), (7, 10), (3, 7), (4, 7), (6, 7), (12, 8), (13, 8)]
)
def test_reject_pre_receipt_change(channel, t):
    base, y = history()
    row = base.copy()
    row[channel, t] ^= True
    with pytest.raises(RuntimeError, match="before receipt"):
        score.effect(base, base, row, 8, y)


def test_keep_write_and_action_clocks_distinct():
    base, y = history()
    row = base.copy()
    row[0, 13] = True
    row[3, 9] = False
    row[2, 1] = True
    assert score.effect(base, row, row, 8, y) == [8, -1, 13, 9, 1, 1, 1, 0]


def test_decode_bit_order_and_unsettled_tail():
    row, _ = history("S", True)
    row[[1, 10, 11], 676:] = True
    raw = np.packbits(row, bitorder="little").tobytes()
    assert not any(j >= 676 for j in generate.sites(row))
    assert np.array_equal(generate.decode(raw), audit.decode(raw, 15))
    assert np.array_equal(generate.decode(raw)[0], row)
    with pytest.raises(RuntimeError):
        generate.decode(raw[:-1])
