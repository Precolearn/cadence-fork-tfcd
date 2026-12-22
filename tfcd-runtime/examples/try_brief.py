"""Run a public example, stop between commits, then resend only the uncommitted suffix."""

import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from tfcd import brief, edge, imu
from tfcd.brief_receiver import Immediate
from tfcd.inlet import demo_data
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.monitor import Receiver


def start(path):
    initialize(path)
    with journal(path) as owner:
        app = Lab(owner, 200)
        for action, op in (("chronicle", "compact"), ("timing", "enable")):
            app.apply(dict(action=action, op=op, sha256=owner.current.digest))


def send(data, token):
    return subprocess.check_output([brief.executable(), token], input=imu.HEADER + data, timeout=20)


def compare(base):
    source = demo_data()[: 96 * 700]
    original, compact = base / "raw", base / "brief"
    start(original)
    start(compact)
    expected = []
    with journal(original) as owner:
        Receiver(Lab(owner, 200), "packed", 0, 12, expected.append).run(io.BytesIO(imu.HEADER + source))
        saved = owner.current
    before = []
    with journal(compact) as owner:
        app = Lab(owner, 200)
        token = edge.position(app).token()
        wire = send(source, token)
        # A transport interruption immediately after a provisional response.
        reader = io.BytesIO(wire)
        inspector = brief.Reader(reader, edge.position(app))
        for _ in range(8):
            inspector.receive()
        try:
            Immediate(app, sink=before.append).run(io.BytesIO(wire[: reader.tell()]))
        except ValueError as exc:
            if str(exc) != "unclean end":
                raise
        else:
            raise RuntimeError("missing error at disconnection")
    with journal(compact) as owner:
        lab = Lab(owner, 200)
        cursor = edge.position(lab)
        print(
            json.dumps(
                dict(
                    observed=before[-1]["second"],
                    saved=cursor.saved,
                    through=cursor.through,
                    retry=before[-1]["second"] - cursor.saved,
                )
            )
        )
        late = send(source[700 * cursor.saved :], cursor.token())
        after = []
        Immediate(lab, sink=after.append).run(io.BytesIO(late))
        if saved != owner.current:
            raise RuntimeError("inconsistent recovery")
        a = after[-1]
        print(
            json.dumps(
                dict(
                    saved=a["saved"],
                    wire=len(wire),
                    raw=len(source) + 8,
                    resent_wire=len(late),
                    same_state=True,
                    physical_authority=a["physical_authority"],
                )
            )
        )


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        compare(Path(folder))
