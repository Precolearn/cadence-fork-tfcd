import numpy as np
import pytest

from tfcd import movement as m


def examples():
    rng = np.random.default_rng(850070)
    n = 600
    matrix = rng.integers(-m.BOUND, m.BOUND + 1, size=(n, 25, 3, 3), dtype=np.int16)
    matrix[0] = m.BOUND
    matrix[1] = -m.BOUND
    matrix[2] = 0
    matrix[3::20, ::2] = m.BOUND
    matrix[3::20, 1::2] = -m.BOUND
    return matrix


def test_all_integer_results():
    cases = examples()
    vectorized = m.describe_many(cases)
    for seq, expected in zip(cases, vectorized.tolist(), strict=True):
        assert list(m.describe(seq)) == expected
    for i in range(3):
        assert not vectorized[i].reshape(3, 10)[:, :7].any()
    assert vectorized.max() > 2**15
    assert (m.describe_many(cases[:, ::-1]) == vectorized).all()
    flipped = m.describe_many(-cases[:, :, :, ::-1])
    np.testing.assert_array_equal(flipped.reshape(-1, 10)[:, :7], vectorized.reshape(-1, 10)[:, :7])
    assert len({m.caption(j) for j in range(m.WIDTH)}) == m.WIDTH


def test_rounding_and_bounds():
    x = np.zeros((25, 3, 3), np.float64)
    x[0, 0] = np.array([-0.5, 1.5, 2.5]) / m.SCALE
    assert m.quantize(x)[0, 0].tolist() == [0, 2, 2]
    for val in (np.nan, -np.inf, np.inf, 156.1, -156.1):
        x[0, 1, 1] = val
        with pytest.raises(ValueError):
            m.quantize(x)
    for bad in ([0] * 30, (0,) * 29, (-1,) * 30, (True,) * 30, (m.BOUND + 1,) * 30):
        with pytest.raises(ValueError):
            m.checked(bad)
    for invalid in (
        np.full((25, 3, 3), -32768, dtype=np.int16),
        np.zeros((25, 3, 2), np.int16),
        np.zeros((25, 3, 3), np.int8),
    ):
        with pytest.raises(ValueError):
            m.describe(invalid)
