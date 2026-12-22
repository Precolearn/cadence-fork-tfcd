import numpy as np
import pytest

from tfcd.dynamics import HISTORY, HORIZONS, Predictor, Statistics, Stream, learn, rollout, windows


def trajectory():
    rng = np.random.default_rng(53780)
    u = rng.normal(0.0, 0.5, 416)
    y = np.zeros_like(u)
    for t in range(3, len(y)):
        y[t] = y[t - 1] * 0.75 + 0.08 * u[t - 3]
    return np.column_stack([u, y])


@pytest.mark.parametrize("h", HORIZONS)
def test_every_origin_precedes_its_target_and_inputs_end_one_step_short(h):
    d = trajectory()
    histories, plans, targets = windows(d, h, start=29)
    assert len(histories) == len(plans) == len(targets) == len(d) - 29 - h
    for i in (0, 3, len(targets) - 1):
        anchor = 29 + i
        np.testing.assert_array_equal(histories[i], d[anchor + 1 - HISTORY : anchor + 1])
        np.testing.assert_array_equal(plans[i], d[anchor : anchor + h, 0])
        assert targets[i] == d[anchor + h, 1]
    cold = Statistics(h)
    cold.record(*windows(d, h))
    s = Stream(h)
    for tick, (u, y) in enumerate(d):
        assert s.append(u, y) == (tick >= HISTORY - 1 + h)
        assert s.stats.count == max(0, tick - HISTORY - h + 2)
    np.testing.assert_allclose(s.stats.mean, cold.mean, atol=1e-12)
    np.testing.assert_allclose(s.stats.scatter, cold.scatter, atol=1e-10)
    for kind in ("hold", "output", "interaction", "paired" if h == 1 else "plan"):
        expected = cold.fit(kind)
        resumed = Predictor.unpack(expected.pack())
        assert resumed.pack() == expected.pack()
        plan = plans if kind == "plan" else None
        np.testing.assert_allclose(
            s.stats.fit(kind).predict(histories, plan), resumed.predict(histories, plan), atol=2e-8
        )
        assert not resumed.weights.flags.writeable


@pytest.mark.parametrize("h", HORIZONS)
def test_selection_has_no_future_observations_or_device_switch(h):
    train = trajectory()
    test = train[::-1].copy()
    fitted = learn(train, h)
    past, plan, _ = windows(test, h)
    cut = 3 * len(train) // 4
    assert fitted.prefix == cut - HISTORY - h + 1
    assert fitted.validation == len(train) - cut - h + 1
    for label, p in fitted.models.items():
        assert p.count == len(train) - HISTORY - h + 1
        assert p.kind != "plan" or label == "given"
        use_plan = plan if p.kind == "plan" else None
        expected = p.predict(past, use_plan)
        changed = test.copy()
        changed[HISTORY:, 1] = 1e4
        if p.kind != "plan":
            changed[HISTORY:, 0] = -1e4
        new_past, new_plan, _ = windows(changed, h)
        assert expected[0] == p.predict(new_past, new_plan if p.kind == "plan" else None)[0]
        rebuilt = Stream(h)
        for u, y in test[:HISTORY]:
            rebuilt.append(u, y)
        assert expected[0] == pytest.approx(rebuilt.predict(p, plan[0] if use_plan is not None else None))
        with pytest.raises(ValueError):
            p.predict(past, None if use_plan is not None else plan)


def test_select_delay_and_refuse_recursive_extrapolation():
    train = trajectory()
    chosen = learn(train, 1).models["live"]
    assert chosen.kind in ("paired", "interaction")
    assert min(learn(train, 1).scores[k][0] for k in ("paired", "interaction")) < 1e-8
    pred = rollout(chosen, train[:20], train[20:, 0], (-1.0, 1.0))
    np.testing.assert_allclose(pred, train[20:, 1], atol=1e-6)
    assert len(rollout(chosen, train[:20], train[20:, 0], (-1e-14, 1e-14))) == 0
    constant = np.ones((256, 2))
    assert learn(constant, 8).models["given"].kind == "hold"


def test_bad_input_does_not_count_as_a_transition():
    s = Stream(8)
    for row in trajectory()[:24]:
        s.append(*row)
    assert not s.stats.count
    with pytest.raises(ValueError):
        s.append(float("inf"), 0.0)
    assert s.append(0.0, 0.0) and s.stats.count == 1
    with pytest.raises(ValueError):
        s.stats.fit("hold")
    with pytest.raises(ValueError):
        learn(trajectory()[:46], 16)
    with pytest.raises(ValueError):
        windows(trajectory(), True)
    model = learn(trajectory(), 1).models["live"]
    for raw in [b"", b"bad!" + model.pack()[4:], model.pack()[:-1], model.pack() + b"!"]:
        with pytest.raises(ValueError):
            Predictor.unpack(raw)
    bad = trajectory()
    bad[43, 0] = np.nan
    with pytest.raises(ValueError):
        learn(bad, 8)
