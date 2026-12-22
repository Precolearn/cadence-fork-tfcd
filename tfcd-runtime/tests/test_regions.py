import hashlib
from fractions import Fraction

import numpy as np
import pytest

from tfcd.activity import WIDTH
from tfcd.regions import LIMIT, MAX_BYTES, Encoder, Readout, grow, kernel, promote


def test_eligibility_integer_boundaries():
    n = (100,) * 6
    assert promote((45, 58, 50, 50, 50, 50), (50,) * 6, n)
    assert not promote((44, 59, 50, 50, 50, 50), (50,) * 6, n)
    assert not promote((45, 57, 50, 50, 50, 50), (50,) * 6, n)
    with pytest.raises(ValueError):
        promote((101,) * 6, (50,) * 6, n)


def test_global_dynamics_and_bound():
    rng = np.random.default_rng(31)
    x = rng.standard_normal((10, WIDTH))
    x[:, 0] = 1
    p = tuple(rng.normal(0, 0.06, (WIDTH, 4)) for _ in range(4))
    e = Encoder(np.zeros(WIDTH), np.ones(WIDTH), p, (False, True, False, True))
    assert 0 < e.bounds.q < 1 and 0 < e.bounds.c <= LIMIT and e.bounds.contacts == 256
    _, voltage, _ = e.solve(x)
    planes = voltage.reshape(10, 4, 66)

    def phi(u):
        return np.tanh(u * 0.5) * np.where(u < 0, 0.1, 1.0)

    for i, s in enumerate(e.solvers):
        g = s.graph
        inp = x @ p[i]
        if e.links[i]:
            inp = np.column_stack((inp, planes[:, i - 1, -2:]))
        motor = planes[:, i, -2:]
        hidden = phi(inp) @ g.source.T + phi(motor) @ g.r.T + g.association_bias
        assert np.max(abs(hidden - planes[:, i, :64])) < 1e-8
        assert np.max(abs(phi(hidden) @ g.w.T + g.motor_bias - motor)) < 1e-8
    with pytest.raises(ValueError, match="coupled"):
        kernel(1, Fraction(1))
    with pytest.raises(ValueError):
        Encoder(e.mean, e.scale, p, (True,) * 4)
    with pytest.raises(ValueError):
        Encoder(e.mean, e.scale, p, (False,) * 4, (0, 1, 1, 3))
    with pytest.raises(ValueError):
        Encoder(e.mean, e.scale, (2 * np.ones_like(p[0]),), (False,))
    with pytest.raises(ValueError):
        e.solve(np.zeros((2, WIDTH)))


def test_promote_nonlinear_then_reject_and_revert():
    # A small constructed radial classification task makes growth observable.
    rng = np.random.default_rng(40)

    def sample(n):
        y = np.arange(n * 6) % 6
        angle = y // 2 * (2 * np.pi / 3)
        x = np.zeros((len(y), WIDTH))
        x[:, 0] = 1
        x[:, 1:3] = np.column_stack((np.sin(angle), np.cos(angle))) * (
            1 + 2 * (y[:, None] % 2)
        ) + rng.normal(0, 0.15, (len(y), 2))
        return x, y

    train, val, (x, y) = sample(70), sample(20), sample(60)
    history = grow("waist", *train, *val)
    latest = history.model
    original = Readout.restore(history.revisions[0], "waist")
    assert len(history.revisions) == 2 and latest.encoder.founders == (0,)
    assert (latest.scores(x).argmax(1) == y).sum() >= 350
    assert (original.scores(x).argmax(1) == y).sum() < 240
    assert not history.history[-1].eligible
    assert np.array_equal(original.scores(x), history.history[0].model.scores(x))
    with pytest.raises(ValueError):
        latest.weights.setflags(write=True)
    raw = latest.pack()
    assert len(raw) <= MAX_BYTES
    assert np.array_equal(Readout.restore(raw, "waist").scores(x), latest.scores(x))
    with pytest.raises(ValueError):
        Readout.restore(raw, "pocket")
    with pytest.raises(ValueError):
        Readout.restore(raw[:-1], "waist")
    payload = bytearray(raw[:-32])
    payload[10] = 1
    with pytest.raises(ValueError):
        Readout.restore(bytes(payload) + hashlib.sha256(payload).digest(), "waist")
