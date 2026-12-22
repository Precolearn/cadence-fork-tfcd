"""A single private identity must survive switching between three foreground receivers."""

import json
import subprocess
import sys

from tfcd.journal import journal
from tfcd.lab import Lab


def test_change_receivers_after_a_lesson_and_resume(tmp_path):
    p = tmp_path / "store"

    def call(name, data, *flags):
        cmd = [sys.executable, "-m", "tfcd." + name, "--store", str(p), *flags]
        out = subprocess.run(cmd, input=data, capture_output=True, timeout=25, check=True)
        assert not out.stderr
        return [json.loads(line) for line in out.stdout.splitlines()]

    def interval(a, b):
        return b"".join(
            (
                json.dumps(
                    dict(
                        at_ns=i * 40_000_000,
                        torso=[10 if i % 2 and i // 50 % 2 else 0, 0, 8],
                        arm=[0, 0, 9],
                        leg=[0, 0, 10],
                    )
                )
                + "\n"
            ).encode()
            for i in range(a * 25, b * 25)
        )

    call("chronicle_cli", b"", "--on", "--json")
    one = call("life_feed", interval(0, 8), "--listen")
    two = call("intake", interval(8, 15))
    three = call("agent", interval(15, 108), "--practice", "48")
    four = call("intake", interval(108, 114))
    five = call("life_feed", interval(114, 117), "--listen")
    status = call("agent", b"", "--status")[0]
    assert one[-1]["sha256"] == two[0]["sha256"] and two[0]["through"] == one[-1]["at_ns"]
    assert three[0]["saved"] == 15 and three[-1]["saved"] == 108 and three[-1]["steps"] > 0
    assert four[0]["sha256"] == three[-1]["sha256"]
    assert four[-1]["through"] == 114 * 10**9 - 40_000_000
    assert five[-1]["sha256"] == status["sha256"] and status["saved"] == 117
    assert status["through"] == 117 * 10**9 - 40_000_000
    assert not any(
        row["physical_authority"] for stream in (one, two, three, four, five) for row in stream
    )
    with journal(p) as owner:
        lab = Lab(owner, 200)
        assert lab.mind.chronicle.total == lab.mind.living.changes == 58
        assert lab.mind.crossings.episodes[-1].actual.status == "done"
        assert "兩次" in lab.reply("自主 上次")["text"]
        assert owner.current.digest == status["sha256"]
