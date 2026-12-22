"""Read whole and interrupted on-device streams without trusting predicted answers."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from subprocess import run

import pytest

from tfcd import brief, onboard
from tfcd.imu import HEADER
from tfcd.inlet import demo_data


def event_packet():
    # Two seconds at rest followed by another pair with just one active site.
    from struct import pack

    f = brief.Encoder(onboard.START)
    rows = []
    for i in range(100):
        x = 0 if i < 50 else 256 * (1 - 2 * (i % 2))
        row = f.next(pack("<q9hH", i * 40000000, x, *([0] * 9)))
        if row:
            rows.append(row)
    rows.append(f.next(None))
    assert len(rows) == 5
    pos = onboard.START
    packets = []
    for start, stop, trace in [
        (0, 1, b""),
        (1, 2, bytes((9, 144, 0))),
        (2, 4, bytes((0, 0, 0))),
        (4, 5, b""),
    ]:
        raw = b"".join(row[:-4] for row in rows[start:stop])
        ending = stop == 5
        packets.append(onboard.seal(raw + trace, pos, 0 if ending else stop - start, ending))
        for j in range(start, stop):
            pos = brief.decode(rows[j], pos, 25 * j).cursor
    return rows, packets


def test_two_changes_once_only():
    rows, packet = event_packet()
    result = io.BytesIO()
    data = io.BytesIO()
    onboard.convert(io.BytesIO(onboard.MAGIC + b"".join(packet)), result, data)
    assert result.getvalue() == brief.MAGIC + b"".join(rows)
    frames = [json.loads(line) for line in data.getvalue().splitlines()]
    assert [(v["second"], v["mask"], v["choice"], v["first"]) for v in frames] == [
        (2, 0, 1, True),
        (4, 1, 0, False),
    ]
    assert all(not v["occupied"] and not v["enabled"] for v in frames)


def test_reject_wrong_prediction_even_with_new_checksum_and_no_partial_mutation():
    _, packets = event_packet()
    decoder = onboard.Reader()
    decoder.decode(packets[0])
    start = decoder.position
    for i in range(-3, 0):
        invalid = bytearray(packets[1][:-4])
        invalid[i] ^= 1
        with pytest.raises(ValueError, match="forecast"):
            decoder.decode(onboard.checked(invalid, start))
        assert decoder.position == start and decoder.frames == 25 and not decoder.model.past
    decoder.decode(packets[1])
    with pytest.raises(ValueError, match="checksum"):
        decoder.decode(packets[1])
    assert decoder.model.past.mask == 0
    decoder.decode(packets[2])
    assert decoder.model.past.mask == 1
    assert decoder.decode(packets[3]).terminal
    with pytest.raises(RuntimeError):
        decoder.decode(packets[3])


def test_boundaries_corruption_and_explicit_end():
    rows, packets = event_packet()
    raw = onboard.MAGIC + b"".join(packets)
    for i in range(len(raw)):
        with pytest.raises(ValueError):
            tuple(onboard.decode(io.BytesIO(raw[:i])))
        for k in (1, 4, 8, 64, 128):
            changed = bytearray(raw)
            changed[i] ^= k
            with pytest.raises(ValueError):
                tuple(onboard.decode(io.BytesIO(changed)))
    for s in (raw + b"!", onboard.PROBE + raw[8:], onboard.MAGIC + b"\0" + raw[8:]):
        with pytest.raises(ValueError):
            tuple(onboard.decode(io.BytesIO(s)))
    for chunk in (
        onboard.seal(rows[0][:-4] + rows[1][:-4], onboard.START, 2, False),
        onboard.seal(rows[0][:-4] + b"!", onboard.START, 1, False),
        onboard.seal(rows[0][:-4], onboard.START, 13, False),
        onboard.seal(rows[0][:-4], onboard.START, 1, True),
        onboard.seal(rows[-1][:-4], onboard.START, 1, False),
        onboard.seal(rows[-1][:-4], onboard.START, 0, False),
    ):
        with pytest.raises(ValueError):
            onboard.Reader().decode(chunk)


def test_count_aging_and_context_replacement():
    from random import Random

    y = 0
    random = Random(341)
    model = onboard.Predictor()
    all_cases = set()
    for i in range(3000):
        z = random.randrange(7)
        y = z + int(z >= y)
        v = model.predict(2 * (i + 1), y)
        assert v.choice != y and 0 <= v.occupied <= 8
        assert max(model.popularity.values(), default=0) <= 31
        assert 0 <= len(model.following) <= 8 and max(model.waiting.values(), default=0) <= 31
        all_cases.add(v.operation)
    assert {"added", "replaced"} <= all_cases
    remembered = dict(model.popularity)
    model.gap()
    assert model.predict(6800, 0).first
    assert remembered == model.popularity
    for args in ((6802, 0), (6801, 1), (6805, 8), (6802, False)):
        with pytest.raises(ValueError):
            model.predict(*args)


def test_promote_a_child_only_after_observed_advantage():
    model = onboard.Predictor()
    past = None
    changes = []
    hits = baseline = 0
    for i, y in enumerate([0, 1, 2, 1] * 60):
        if past:
            hits += int(past.choice == y)
            baseline += int(past.parent == y)
        x = model.predict(2 + 2 * i, y)
        if x.operation != "unchanged":
            changes.append((i, x.operation))
        past = x
    assert changes[0][1] == "added" and "enabled" in {k for _, k in changes}
    assert hits > baseline


@pytest.mark.parametrize(
    "token",
    [
        "",
        "--",
        "0:0:0:0",
        "-1:0:255:255:0",
        "-1:00:255:255",
        "9223372036854775808:2:2:2",
        "10:1:255:1",
        "800000000:1:1:1",
        "10000000000:20:0:0",
        "1000000000:1:255:255",
    ],
)
def test_invalid_progress(token):
    with pytest.raises(ValueError):
        onboard.position(token)


def test_position_round_trip():
    assert onboard.position(onboard.START.token()) == onboard.START
    assert onboard.position("1960000000:2:7:7").token() == "1960000000:2:7:7"


def test_native_sender(tmp_path):
    name = os.environ.get("TFCD_ONBOARD_NATIVE")
    if name:
        binary = Path(name).resolve(strict=True)
    elif sys.platform.startswith("linux"):
        root = Path(__file__).resolve().parents[1]
        run(["bash", root / "tools/onboard_native.sh", tmp_path / "build"], check=True, timeout=120)
        binary = tmp_path / "build/tfcd-onboard-send"
    else:
        pytest.skip("Native sender is built by the Linux verification suite")

    def send(data, *args, ok=True):
        response = run([binary, *args], input=data, capture_output=True, timeout=20)
        assert (response.returncode == 0) == ok
        return response.stdout

    raw = HEADER + demo_data()
    native = send(raw)
    decoded = io.BytesIO()
    onboard.convert(io.BytesIO(native), decoded)
    ref = run([brief.executable()], input=raw, capture_output=True, timeout=10, check=True)
    assert decoded.getvalue() == ref.stdout
    for position in ("not-valid", "0:0:1:2", "-1:00:255:255"):
        assert not send(raw, position, ok=False)
    for bad in (b"short", raw[:8] + b"bad", raw[:8] + raw[8:36] * 2, raw[:-1], raw[:34] + b"\x02\0"):
        output = send(bad, ok=False)
        with pytest.raises(ValueError):
            tuple(onboard.decode(io.BytesIO(output)))
    a = send(raw[: 8 + 700 * 27])
    left = tuple(onboard.decode(io.BytesIO(a)))
    pos = left[-1].end
    assert pos.saved == 27
    b = send(HEADER + raw[8 + 700 * 27 :], pos.token())
    right = tuple(onboard.decode(io.BytesIO(b), pos))
    assert right[-1].end == tuple(onboard.decode(io.BytesIO(native)))[-1].end
    with pytest.raises(ValueError):
        tuple(onboard.decode(io.BytesIO(b)))
