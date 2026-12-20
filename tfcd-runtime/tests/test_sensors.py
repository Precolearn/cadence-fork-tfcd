from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tfcd.artifacts import DATA, IMU_DIGEST, digest
from tfcd.discrete import Relations
from tfcd.episodes import Centroids, Episodes, RevisitMemory
from tfcd.intervention import Interventions, Tier
from tfcd.kinematics import AffineMotion, history
from tfcd.passive import MIN_NEW_INTERVALS, Passive
from tfcd.roles import Gauge, Vocabulary, assignment, bind, unit


def test_velocity_cuts_and_reversed_commands():
    p = np.array([[0.0, 1.0], [2.0, 0.0], [-1.0, 3.0], [1.0, 5.0]])
    u = np.arange(8.0).reshape(4, 2)
    v, prev = history(p, u, [2, 2])
    np.testing.assert_array_equal(v, [[0, 0], [2, -1], [0, 0], [2, 2]])
    np.testing.assert_array_equal(prev, [[0, 0], [0, 1], [0, 0], [4, 5]])
    f = AffineMotion(np.vstack([np.eye(2), np.eye(2), np.zeros((2, 2))]))
    z = np.zeros((1, 2))
    a, b = np.eye(2)[:, None, :]
    np.testing.assert_array_equal(f.predict(z, z, z, [a, b]), [[2, 1]])
    np.testing.assert_array_equal(f.predict(z, z, z, [b, a]), [[1, 2]])
    with pytest.raises(ValueError):
        history(p, u, [1, 1])
    with pytest.raises(ValueError):
        f.predict(p, v, prev, [u[:3]])
    with pytest.raises(ValueError):
        AffineMotion.fit(p, u, [4])


def test_fit_motion_on_training_prefix_only():
    rng = np.random.default_rng(44)
    u = rng.normal(size=(300, 2))
    p = np.zeros_like(u)
    for t in range(1, len(u)):
        p[t] = p[t - 1] + 0.35 * u[t - 1] + (0.1 * u[t - 2] if t >= 2 else 0.0)
    fit = AffineMotion.fit(p[:200], u[:200], [200])
    actual = fit.predict(p[201:298], np.diff(p[200:298], axis=0), u[200:297], [u[201:298], u[202:299]])
    np.testing.assert_allclose(actual, p[203:300], atol=1e-6)


@settings(max_examples=16, deadline=None)
@given(st.integers(1, 6), st.integers(0, 2**32 - 1))
def test_bijection_brute_force(n, seed):
    m = np.random.default_rng(seed).integers(-3, 4, size=(n, n)).astype(float)
    result = assignment(m)
    assert sorted(result) == list(range(n))
    assert m[np.arange(n), result].sum() == max(
        m[np.arange(n), list(p)].sum() for p in permutations(range(n))
    )


def test_role_scope_and_frozen_gauge():
    values = np.eye(6)
    vocab = Vocabulary.centered(values, np.ones(6), eos=5)
    query = np.stack([vocab.pool([i]) for i in range(4)])
    gauge = Gauge.fit(query, query)
    with pytest.raises(ValueError):
        vocab.vectors.setflags(write=True)
    assert not np.allclose(bind(*query[:2]), bind(*query[1::-1]))
    bridge = Relations(vocab, gauge)
    assert bridge.match_isa([([1], [2]), ([2], [1])], [(2, 1), (1, 2)]).tolist() == [1, 0]
    for bad in ([], [-1], [6], [0.0]):
        with pytest.raises(ValueError):
            vocab.pool(bad)
    with pytest.raises(ValueError):
        bridge.match_isa([([1], [2])], [(1, -1)])
    with pytest.raises(ValueError):
        assignment(np.full((2, 2), np.nan))
    with pytest.raises(ValueError):
        unit(np.zeros(3))


def test_episode_reader_and_corruption(tmp_path):
    vault = tmp_path / "example.npz"
    fields = dict(
        ep_keys=np.eye(2, 128, dtype="<f4"),
        ep_len=np.int64(256),
        ep_domain_ids=np.array([0, 4], "u1"),
        ep_tokens=np.ones((2, 256), "<u2"),
        ep_sig_ids=np.arange(64, dtype="<i4").reshape(2, 32),
        ep_sig_w=np.eye(2, 32, dtype="<f4"),
        ep_trust_c=np.array([0, 1], "<f4"),
    )
    np.savez(vault, **fields)
    reader = Episodes.read(vault, digest(vault))
    assert reader.recall(np.eye(128)[0]).tolist() == [1]
    with pytest.raises(ValueError):
        reader.tokens.setflags(write=True)
    with pytest.raises(ValueError):
        reader.recall(np.ones(128), 2)
    with pytest.raises(ValueError):
        Episodes.read(vault, "0" * 64)
    for bad in (
        {"ep_len": np.int64(128)},
        {"ep_trust_c": np.array([np.nan, 0], "<f4")},
        {"ep_sig_ids": np.full((2, 32), -1, "<i4")},
        {"unrelated": np.array([1])},
    ):
        np.savez(vault, **(fields | bad))
        with pytest.raises(ValueError):
            Episodes.read(vault, digest(vault))


def test_bank_never_uses_a_context_label():
    m = RevisitMemory()
    assert m.nbytes == 62208
    rng = np.random.default_rng(50)
    rows = unit(rng.normal(size=(48, 80)))
    actions = np.arange(48) % 2
    m.learn(rows, actions, np.ones(len(rows)))
    assert m.size == 48
    assert np.array_equal(m.read(rows).argmax(1), actions)
    with pytest.raises(ValueError):
        m.read(rows * 2)
    c = Centroids(48, 80)
    with pytest.raises(KeyError):
        c.read(0)
    for i, row in enumerate(rows):
        c.add(i, row)
    assert [c.choose(r) for r in rows] == list(range(48))


def test_passive_timing_and_retirement():
    with pytest.raises(ValueError):
        Passive(DATA / "imu.npz", "c" * 64)
    a = Passive(DATA / "imu.npz", IMU_DIGEST, max_gap_ns=100)
    for i in range(32):
        result = a.observe(np.zeros(3), 100 * i)
        assert not result.confirmed and not result.aroused
        assert result.earliest_confirmation_bound_ns == MIN_NEW_INTERVALS * 100
        assert result.observed_31_ns == (3100 if i == 31 else None)
    with pytest.raises(ValueError):
        a.observe(np.zeros(3), 3201)
    with pytest.raises(ValueError):
        a.observe(np.zeros(3), 3200)


def test_blank_simulation_never_grants_sustained_investment():
    agent = Interventions(200, spent=5)
    keys = [agent.observe(np.full(24, 0.5)) for _ in range(576)]
    assert agent.arena_bytes == 110528 and keys[0].authorized_pair_count >= 5
    assert not any(r.tier == Tier.CONFIRMED for r in keys)
    assert max(np.convolve([r.tier == Tier.MICRO for r in keys], np.ones(96), "valid")) <= 2
    with pytest.raises(ValueError):
        Interventions(200, spent=2**32)
    with pytest.raises(ValueError):
        agent.observe(np.full(24, np.inf))


def test_demand_draw_commitment_and_last_pair(monkeypatch):
    from tfcd import intervention

    calls = []

    def draw(n):
        calls.append(n)
        return b"\x0e"

    monkeypatch.setattr(intervention.os, "urandom", draw)
    agent = Interventions(201, spent=2**32 - 1)
    sample = np.full(24, 0.3)
    first = agent.observe(sample)
    following = agent.observe(np.zeros(24))
    assert [first.simulation_key, following.simulation_key] == [3, 2]
    assert calls == [1] and first.authorized_pair_count == 2**32
    agent.observe(sample)
    assert calls == [1]
    with pytest.raises(ValueError):
        agent.observe(sample)


def test_entropy_failure_retires_simulator(monkeypatch):
    from tfcd import intervention

    def unavailable(_):
        raise OSError("failure")

    agent = Interventions(200)
    monkeypatch.setattr(intervention.os, "urandom", unavailable)
    with pytest.raises(ValueError):
        agent.observe(np.zeros(24))
    with pytest.raises(ValueError):
        agent.observe(np.ones(24))
    x = Interventions(201, randomize=False)
    y = Interventions(201, randomize=False)
    for _ in range(100):
        assert x.observe(np.ones(24)) == y.observe(np.ones(24))
