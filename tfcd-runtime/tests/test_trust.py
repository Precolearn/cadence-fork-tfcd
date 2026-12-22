import io
import json

import numpy as np
import pytest

from tfcd.dynamics import HISTORY, HORIZONS, Predictor, learn
from tfcd.journal import journal
from tfcd.trust import DECAY, Trust, create, follow, samples


def pair(h):
    return Predictor(h, "output", 100, 0.0, 1.0, 0.0, np.zeros(7)), Predictor(
        h, "paired", 100, 1.0, 1.0, 0.0, np.zeros(16)
    )


@pytest.mark.parametrize("h", HORIZONS)
def test_first_loss_is_not_visible_until_exact_due_time(h):
    out, live = pair(h)
    stream = Trust(out, live)
    for i in range(HISTORY - 1):
        assert stream.observe(i, 0, 0) is None
    for i in range(h):
        forecast = stream.observe(HISTORY - 1 + i, 0, 0)
        assert forecast.weight == 1 and forecast.settled == 0 and forecast.estimate == 1
    at = HISTORY - 1 + h
    same = Trust.unpack(stream.pack())
    changed = Trust.unpack(stream.pack())
    assert stream.observe(at, 0, 0).weight == 0.0
    assert same.observe(at, 0, 0.25).weight == 0.25
    assert changed.observe(at, 0, 100).weight == 1.0
    # With h=1 the second forecast starts at y=.25. Longer horizons still settle from zero.
    delta = 0.5 if h == 1 else 0.75
    assert same.settled == 1 and same.observe(at + 1, 0, 0.75).weight == pytest.approx(
        (0.25 * DECAY + delta) / (DECAY + 1)
    )


@pytest.mark.parametrize("h", HORIZONS)
def test_checkpoint_during_initialisation_and_with_pending_predictions(h):
    inp = np.random.default_rng(h).normal(size=(401, 2))
    models = learn(inp, h).models
    full = Trust(models["output"], models["live"], warm=52)
    restart = Trust.unpack(full.pack())
    peak = 0
    for t, (u, y) in enumerate(inp):
        if t in (1, 16, 17, 51, 52, 52 + h, 160, 306):
            restart = Trust.unpack(restart.pack())
        assert restart.observe(t, u, y) == full.observe(t, u, y)
        assert full.pack() == restart.pack()
        if t >= 52 + h:
            peak = peak or len(full.pack())
            assert len(full.pack()) == peak <= 2048
    with pytest.raises(ValueError):
        Trust.unpack(full.pack()[:-6] + b"abcdef")
    for args in [(402, 0.0, 0.0), (400, 2.0, 3.0), (401, np.inf, 0.0), (401, 1.0, np.nan)]:
        with pytest.raises(ValueError):
            full.observe(*args)
        assert full.pack() == restart.pack()


def test_cli_recovers_at_saved_prefix_and_has_no_future_input(tmp_path):
    root = tmp_path / "state"
    train = io.StringIO("".join(f"{t},0,{t}\n" for t in range(150)))
    summary = create(root, train, 8, HISTORY)
    assert summary["chosen"] in ("output", "paired", "interaction")
    first = io.StringIO()
    with pytest.raises(ValueError, match="expected sequential"):
        follow(root, io.StringIO("".join(f"{t},0,{t}\n" for t in range(26)) + "27,0,27\n"), first, 20)
    with journal(root) as disk:
        assert Trust.unpack(disk.current.data).tick == 20
    second = io.StringIO()
    follow(root, io.StringIO("".join(f"{t},0,{t}\n" for t in range(20, 38))), second, 20)
    a, b = ([json.loads(line) for line in stream.getvalue().splitlines()] for stream in (first, second))
    assert [v["forecast"] for v in a[20:]] == [v["forecast"] for v in b[:6]]
    assert b[-1]["next_tick"] == 38 and b[-1]["settled"] == 14
    with journal(root) as disk:
        assert disk.current.digest == b[-1]["receipt"]
    for bad in ("time,u,y", "0,0,0,0", "00,True,1", "0,nan,inf", "0,2," + "1" * 255):
        with pytest.raises(ValueError):
            list(samples(io.StringIO(bad)))
    with pytest.raises(ValueError):
        Trust(*reversed(pair(1)))
