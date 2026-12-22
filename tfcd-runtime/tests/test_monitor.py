"""A real byte source owns the journal until EOF, even while the browser is viewing."""

from __future__ import annotations

import http.client
import itertools
import json
import re
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Thread

import pytest

from tfcd.agent import serve
from tfcd.imu import HEADER, encode
from tfcd.inlet import demo_data
from tfcd.journal import initialize, journal
from tfcd.lab import Lab, server
from tfcd.monitor import Receiver


def text():
    values = itertools.repeat([0, 0, 9])
    for i in range(25 * 45 + 7):
        if i in (0, 203, 550):
            yield b'{"segment":true}\n'
        extra = 0 if i < 333 else 5 * 10**8
        yield (
            json.dumps(
                dict(
                    at_ns=i * 40_000_000 + extra,
                    torso=next(values),
                    arm=[-4.0 if i // 50 % 2 and i % 2 else 2.75, 0, 9],
                    leg=[0, 0, 9],
                )
            )
            + "\n"
        ).encode()


@pytest.mark.parametrize("mode", ["jsonl", "packed"])
@pytest.mark.parametrize("limit", [1, 12, 60])
def test_noninteractive_byte_exact_output_including_short_tail(tmp_path, mode, limit):
    raw = b"".join(text())
    if mode == "packed":
        buf = BytesIO()
        encode(BytesIO(raw), buf)
        raw = buf.getvalue()
    plain = []
    display = []
    for k in range(2):
        root = tmp_path / str(k)
        initialize(root)
        with journal(root) as j:
            lab = Lab(j, 200)
            for action in ("chronicle", "timing"):
                lab.apply(dict(action=action, op="enable", sha256=j.current.digest))
            if not k:
                serve(lab, BytesIO(raw), interval=limit, packed=mode == "packed", sink=plain.append)
                canonical = j.current
            else:
                r = Receiver(lab, mode, 0, limit, display.append)
                assert lab.monitor["active"]
                r.run(BytesIO(raw))
                assert not lab.monitor["active"] and not lab.monitor["failed"]
                assert (
                    lab.monitor["uncommitted"] == 0 and lab.monitor["pending"] == plain[-1]["incomplete"]
                )
                assert j.current == canonical
                with pytest.raises(RuntimeError):
                    r.run(BytesIO(raw))
    assert display == plain
    assert display[-1]["discarded"] > 0 and not display[-1]["physical_authority"]


def test_bad_source_retains_only_valid_prefix(tmp_path):
    path = tmp_path / "broken"
    initialize(path)
    log = []
    with journal(path) as j:
        lab = Lab(j, 200)
        pipe = Receiver(lab, "packed", 0, 60, log.append)
        bad = HEADER + demo_data()[: 6 * 700] + b"bad"
        with pytest.raises(ValueError):
            pipe.run(BytesIO(bad))
        saved = lab.mind.living.study.cursor
        assert saved < 6 and log[-1]["saved"] == saved and log[-1]["second"] == 6
        assert not lab.monitor["active"] and lab.monitor["failed"]
    with journal(path) as j:
        lab = Lab(j, 200)
        Receiver(lab, "packed", 0, 60, log.append).run(
            BytesIO(HEADER + demo_data()[saved * 700 : 6 * 700])
        )
        assert lab.mind.living.study.cursor == 6 and not lab.monitor["failed"]


def test_readonly_view_while_stdin_owns_the_learner(tmp_path):
    root = tmp_path / "observe"
    initialize(root)
    with journal(root) as j:
        lab = Lab(j, 200)
        r = Receiver(lab, "packed", 0, 12, lambda _: None)
        with server(lab, 0) as app:
            worker = Thread(target=app.serve_forever)
            worker.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", app.server_port, timeout=10)
                conn.request("GET", "/listen.html")
                token = re.search(rb'name="token" content="([^"]+)"', conn.getresponse().read())[
                    1
                ].decode()
                conn.close()

                def post(obj, route="/inertial"):
                    c = http.client.HTTPConnection("127.0.0.1", app.server_port, timeout=10)
                    try:
                        c.request(
                            "POST",
                            route,
                            json.dumps(obj),
                            {"X-Lab": token, "Content-Type": "application/json"},
                        )
                        v = c.getresponse()
                        return v.status, json.loads(v.read()) if v.status == 200 else None
                    finally:
                        c.close()

                status, initial = post(dict(action="inertial", op="open"))
                assert status == 200 and initial["device"]["active"]
                assert (
                    post(dict(action="timing", op="enable", sha256=initial["sha256"]), "/api")[0] == 400
                )
                assert post(dict(action="inertial", op="watch", epoch=True))[0] == 400
                assert post(dict(action="inertial", op="watch", epoch=9))[0] == 400
                with ThreadPoolExecutor(max_workers=2) as executor:
                    listener = executor.submit(post, dict(action="inertial", op="watch", epoch=1))
                    r.run(BytesIO(HEADER + demo_data()[: 700 * 12]))
                    code, update = listener.result(timeout=8)
                    assert code == 200 and update["device"]["epoch"] > 1
                status, latest = post(dict(action="inertial", op="open"))
                assert latest["saved"] == 12 and not latest["device"]["active"]
                assert post(dict(action="timing", op="enable", sha256=latest["sha256"]), "/api")[0] == 200
            finally:
                app.shutdown()
                worker.join(timeout=3)


def test_foreground_cli_resume_crossing_and_query(tmp_path):
    home = tmp_path / "learner"
    stream = [
        sys.executable,
        "-m",
        "tfcd.lab",
        "--store",
        str(home),
        "--pipe",
        "packed",
        "--retain",
        "--timing",
        "--practice",
        "48",
    ]
    sample = demo_data()
    one = subprocess.run(
        stream, input=HEADER + sample[: 10 * 700 + 28], capture_output=True, check=True, timeout=16
    )
    two = subprocess.run(
        stream, input=HEADER + sample[10 * 700 :], capture_output=True, check=True, timeout=30
    )
    prior = json.loads(one.stdout.splitlines()[-1])
    assert not one.stderr and not two.stderr and prior["incomplete"] == 1
    captured = [json.loads(s) for s in two.stdout.splitlines()]
    assert captured[0]["sha256"] == prior["sha256"]
    assert captured[-1]["saved"] == 1024 and 0 < captured[-1]["steps"] <= 48
    with journal(home) as j:
        lab = Lab(j, 200)
        assert lab.mind.timing.events == lab.mind.chronicle.total
        assert "完整間隔" in lab.reply("等待 為什麼")["text"]
        assert j.current.digest == captured[-1]["sha256"]


def test_pipe_web_live_progress_and_no_writes_after_interrupt(tmp_path):
    p = tmp_path / "feed"
    args = [
        sys.executable,
        "-m",
        "tfcd.lab",
        "--store",
        str(p),
        "--pipe",
        "packed",
        "--web",
        "--port",
        "0",
    ]
    child = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def line(file):
        text = file.readline()
        if not text:
            raise RuntimeError("child exited before acknowledgement")
        return text

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:

            def get(file):
                future = pool.submit(line, file)
                try:
                    return future.result(timeout=10)
                except TimeoutError:
                    child.terminate()
                    raise

            url = get(child.stderr).decode().strip()
            assert "/listen.html" in url
            answer = json.loads(get(child.stdout))
            assert answer["kind"] == "start"
            child.stdin.write(HEADER + demo_data()[:700])
            child.stdin.flush()
            pos = json.loads(get(child.stdout))
            assert pos["kind"] == "durable" and pos["saved"] == 1
            child.stdin.close()
            last = json.loads(get(child.stdout))
            assert last["kind"] == "end"
            assert "感測結束" in get(child.stderr).decode()
            child.send_signal(signal.SIGINT)
            child.wait(timeout=8)
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5)
        child.stdout.close()
        child.stderr.close()
        child.stdin.close()
    with journal(p) as j:
        assert j.current.digest == pos["sha256"]
