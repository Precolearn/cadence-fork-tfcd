"""Using a codec is opt-in. All three examples still speak the same protocol."""

import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import pack_stream

from tfcd.imu import HEADER, RECORD


def test_streaming_codecs_encoder_reentry():
    records = [b'{"segment":true}\n']
    output = bytearray(HEADER)
    for t in range(10):
        v = "1e0" if t < 8 else "1"
        records.append(
            (
                '{"arm":[0,0,0],"leg":[0,0,0],"torso":['
                + v
                + ',0,0],"at_ns":'
                + str(t * 40_000_000)
                + "}\n"
            ).encode()
        )
        output.extend(RECORD.pack(t * 40_000_000, 128, *([0] * 8), t == 0))
    for name, cls in pack_stream.ENGINES.items():
        worker = cls()
        sink = io.BytesIO()
        assert pack_stream.convert(io.BytesIO(b"".join(records)), sink, worker) == 10
        assert sink.getvalue() == bytes(output)
        if name == "selective":
            assert worker.bypassed == 4 and worker.recognized == 2 and not worker.misses
        with pytest.raises(ValueError):
            pack_stream.convert(io.BytesIO(records[0]), io.BytesIO(), cls())
