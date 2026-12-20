from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tfcd.certificates import Graph, motor_2d_block_certificate, weighted_linf_certificate
from tfcd.solver import MotorSolver


def test_full_graph(graph):
    cert = weighted_linf_certificate(graph)
    block = motor_2d_block_certificate(graph)
    assert cert.certified and 0 < cert.q_upper < 1 and min(cert.margins) > 0
    assert weighted_linf_certificate(graph, cert.diagonal) == cert
    assert block.certified and block.c_upper < Fraction(66, 100)
    assert block.accepts(Fraction(1, 10**10), Fraction(1, 10**10))
    assert not block.accepts(Fraction(0), Fraction(1, 10**6))
    with pytest.raises(ValueError):
        block.forward_bound(Fraction(-1))
    with pytest.raises(ValueError):
        weighted_linf_certificate(graph, (1,) * 66 + (0,))
    with pytest.raises(ValueError):
        weighted_linf_certificate(graph, (True,) * 67)
    with pytest.raises(ValueError):
        graph.source.setflags(write=True)
    with pytest.raises(ValueError):
        replace(graph, w=graph.w.astype(np.float32))
    with pytest.raises(ValueError):
        replace(graph, r=np.full_like(graph.r, np.nan))


def test_no_credit_for_noncontractive_or_malformed(graph):
    w = np.zeros_like(graph.w)
    w[0, 0] = 2
    critical = replace(graph, w=w, r=w.T)
    assert motor_2d_block_certificate(critical).c_upper == 1
    assert not motor_2d_block_certificate(critical).certified
    assert not weighted_linf_certificate(critical).certified
    with pytest.raises(ValueError):
        MotorSolver(critical)
    w[0, 0] = np.nextafter(2.0, 0)
    below = replace(graph, w=w, r=w.T)
    assert motor_2d_block_certificate(below).certified
    assert not weighted_linf_certificate(below).certified
    huge = replace(graph, source=np.full((64, 4), float(2**21)))
    with pytest.raises(ValueError):
        weighted_linf_certificate(huge)


@settings(max_examples=25, deadline=None)
@given(st.lists(st.integers(-20, 20), min_size=8, max_size=8))
def test_rational_witness_never_underestimates(values):
    w, r = np.zeros((2, 64)), np.zeros((64, 2))
    w[:, :2] = np.reshape(values[:4], (2, 2)) / 16
    r[:2] = np.reshape(values[4:], (2, 2)) / 16
    g = Graph(np.full((64, 2), 1.2), w, r, np.zeros(64), np.zeros(2))
    fixed = weighted_linf_certificate(g)
    block = motor_2d_block_certificate(g)
    for matrix, upper in ((w.T, block.w_half_upper), (r, block.r_half_upper)):
        left = [Fraction(x) for x in matrix[:, 0]]
        right = [Fraction(x) for x in matrix[:, 1]]
        a = 4 * upper**2 - sum(x * x for x in left)
        b = 4 * upper**2 - sum(x * x for x in right)
        c = sum(x * y for x, y in zip(left, right, strict=True))
        assert a >= 0 and b >= 0 and a * b >= c**2
    if fixed.certified:
        d = fixed.diagonal
        for i in range(64):
            total = 2 * Fraction(1.2) * d[0] + sum(
                abs(Fraction(x)) * d[65 + j] for j, x in enumerate(r[i])
            )
            assert total <= 2 * d[i + 1] * fixed.q_upper < 2 * d[i + 1]
        for j in range(2):
            assert sum(abs(Fraction(x)) * d[i + 1] for i, x in enumerate(w[j])) < 2 * d[65 + j]


def test_solver_vs_full_float(graph, signals):
    def phi(x):
        return np.tanh(x / 2) * np.where(x < 0, 0.1, 1.0)

    inputs = np.vstack((signals[:32], np.array([[-3.0, 2.5, 20.0, -39.0]])))
    a = np.zeros((len(inputs), 64))
    m = np.zeros((len(inputs), 2))
    offer = phi(inputs) @ graph.source.T + graph.association_bias
    for _ in range(160):
        a, m = offer + phi(m) @ graph.r.T, phi(a) @ graph.w.T + graph.motor_bias
    model = MotorSolver(graph)
    s = model.solve(inputs)
    np.testing.assert_array_equal(m.argmax(1), s.voltage[:, 64:].argmax(1))
    assert abs(s.voltage - np.c_[a, m]).max() < 1e-7
    assert (s.steps <= 80).all()
    with pytest.raises(ValueError):
        model.solve(np.full((1, 4), np.inf))
    with pytest.raises(ValueError):
        model.solve(np.ones(6))
