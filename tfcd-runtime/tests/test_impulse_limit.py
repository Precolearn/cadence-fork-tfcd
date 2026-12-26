"""Check both sides of the stimulus threshold and the delayed receipt boundary."""

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_impulse_limit as audit
import impulse_limit_eval as tape
import impulse_limit_scores as score


@pytest.mark.parametrize("new,old", tape.ALTS.items())
def test_change_is_limited_to_a_single_gate(new, old):
    before, original = tape.variant(old)
    after, control = tape.variant(new)
    assert before.count("self.fast >= 1.1") == 1
    assert after == before.replace("self.fast >= 1.1", "self.fast >= 1.01")
    assert control == original and tape.probe(new) == tape.probe(old)


@pytest.mark.parametrize(
    "slow,fast,vote,hit,want",
    [
        (0.0299, 0.0, 0.201, False, 1),
        (0.03, 0.0, 0.201, False, 0),
        (0.03, 0.0, 1.0, False, 0),
        (0.03, 1.0099, 1.5, False, 2),
        (0.03, 1.01, 1.5, False, 3),
        (0.1, 1.0595, -1.5, True, 3),
        (0.1, 1.0999, -1.5, False, 0),
        (0.1, 1.1, -1.5, True, 4),
    ],
)
def test_sealed_vote_and_exclusive_boundaries(monkeypatch, slow, fast, vote, hit, want):
    monkeypatch.setattr(audit, "previous_state", lambda *_: ([vote, 0], fast, slow))
    assert audit.category(None, "dual64", None, 0, 0, hit) == 0
    assert audit.category(None, "dual64", None, 1, 0, hit) == want


@pytest.mark.parametrize("t", range(60, 65))
def test_partial_ring_cannot_wrap_into_future_rows(t):
    x = np.zeros((680, 4))
    y = np.zeros(680, dtype=int)
    x[:t, 0] = np.arange(t, 0, -1)
    y[t - 2 : t] = 1
    expected = audit.nearest64(x, y)[t - 60]
    assert not expected
    y[t:] = 1
    assert audit.nearest64(x, y)[t - 60] == expected
    x[t + 1 :, 0] = 100
    assert audit.nearest64(x, y)[t - 60] == expected
    y[t - 3] = 1
    assert audit.nearest64(x, y)[t - 60]


def stream(phase):
    base = tape.mask("delayed", phase, 0).astype(bool)
    sites = np.r_[-1, np.flatnonzero(base)]
    bits = np.zeros((len(sites), 10, 680), np.uint8)
    bits[:, 1] = base
    arrival = base & (np.arange(680) < 676) & (np.arange(680) != sites[:, None])
    for j in (3, 5, 6):
        bits[:, j] = arrival
    return bits


def pack(bits):
    return np.packbits(bits, bitorder="little").tobytes()


@pytest.mark.parametrize("phase", range(4))
def test_fail_closed_on_missing_delayed_receipt(phase):
    bits = stream(phase)
    y = np.zeros(680, dtype=bool)

    def read():
        result, paths = score.grade(pack(bits), 0, phase, y, y)
        other, individual, _ = audit.inspect(pack(bits), 0, phase, y, y)
        assert result == other
        return result, paths, individual

    good, first, old = read()
    assert good["failed"] == 0 and good["early"] == [20] * 4
    assert good["clean"][:5] == [1, 680, 218, 217, 680]
    bits[1, 2, 10] = 1
    bad, second, new = read()
    assert bad["failed"] == 1 and bad["loss"] == 1 and bad["low_site"] == 0
    assert score.pair(first, second) == audit.compare(old, new) == [218, 0, 0, 217, 0, 1, 0, 0, -1, 0]
    for column, t in ((1, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (9, 679)):
        bits[1, column, t] ^= 1
        with pytest.raises(RuntimeError):
            score.grade(pack(bits), 0, phase, y, y)
        with pytest.raises(ValueError):
            audit.inspect(pack(bits), 0, phase, y, y)
        bits[1, column, t] ^= 1


def test_native_decisions_with_and_without_read_only_observer(tmp_path):
    models, x, y = tape.fixture()
    key = "mid64"
    exe = tape.compile_probe(tmp_path, key)
    payload = (
        models[0].tobytes()
        + b"".join(x[i].tobytes() + y[i].tobytes() for i in (0, 10))
        + tape.mask("delayed", 0, 0).tobytes()
    )
    blob = subprocess.check_output([exe], input=payload)
    held = x[10, :, :2].argmax(1)
    info, _, cases = audit.inspect(blob, 0, 0, y[0], held)
    assert info == score.grade(blob, 0, 0, y[0], held)[0]
    (tmp_path / "control").mkdir()
    control = audit.unobserved(tmp_path / "control", key)
    for raw, site in cases:
        assert audit.verify_trajectory((key, control, models[0], x[0], x[10], raw, site)) == 1
    lib = tmp_path / key / "target/release/libtfcd_s1.so"
    a, b = hashlib.sha256(), hashlib.sha256()
    z, h, _, bands = score.actual(tape.observer(lib), models[0], x[0], y[0], key, a)
    z2, codes = audit.series(tape.native(control), key, models[0], x[0], y[0], h, b)
    assert a.digest() == b.digest()
    assert np.array_equal(z, z2) and np.array_equal(bands, codes)
