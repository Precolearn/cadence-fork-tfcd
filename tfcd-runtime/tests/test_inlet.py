"""Exercise sensor upload boundaries against the real transport and journal."""

import base64
import http.client
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import pytest

from tfcd import imu
from tfcd.agent import serve
from tfcd.inlet import MAX_BLOCK, TTL, demo_data
from tfcd.journal import initialize, journal
from tfcd.lab import Lab, launch_address, server

T = 40_000_000


@pytest.fixture
def lab(tmp_path):
    root = tmp_path / "private"
    initialize(root)
    with journal(root) as j:
        yield Lab(j, 200)


def ready(lab):
    return lab.apply(dict(action="inertial", op="open"))


def cmd(lab, op, **values):
    return lab.apply(dict(action="inertial", op=op, sha256=lab.owner.current.digest, **values))


def begin(lab, fmt="jsonl", resend=False, practice=0):
    return cmd(lab, "begin", format=fmt, resend=resend, practice=practice)


def encode(data):
    return base64.b64encode(data).decode()


def message(token, k, chunk, final):
    return dict(
        action="inertial",
        op="feed",
        serial=token["serial"],
        index=k,
        sha256=token["sha256"],
        data=encode(chunk),
        final=final,
    )


def rows(a, b, offset=0):
    return b"".join(
        (
            json.dumps(
                dict(
                    at_ns=i * T + offset,
                    torso=[0, 0, 9],
                    arm=[(-8 if i % 2 else 8) if i // 50 % 2 else 0, 0, 9],
                    leg=[0, 0, 9],
                )
            )
            + "\n"
        ).encode()
        for i in range(a, b)
    )


def wire(raw):
    dest = BytesIO()
    imu.encode(BytesIO(raw), dest)
    return dest.getvalue()


def enabled(lab):
    for k in ("timing", "chronicle"):
        lab.apply(dict(action=k, op="enable", sha256=lab.owner.current.digest))


@pytest.mark.parametrize("packed", [False, True])
def test_user_interrupt_and_explicit_retransmit_from_file_start(lab, packed):
    enabled(lab)
    mode = "packed" if packed else "jsonl"
    raw = rows(0, 307, 2**55 + 17)
    short = rows(0, 81, 2**55 + 17)
    run = begin(lab, mode)
    now = lab.apply(message(run, 0, wire(short) if packed else short, False))
    assert now["saved"] == 3 and now["through_ns"] == str(2**55 + 17 + 74 * T)
    assert now["timing"]["cursor"] == 3 and now["progress"]["pending"] == 6
    assert now["chronicle"]["retained"] == 1
    stopped = cmd(lab, "cancel", serial=run["serial"], index=1)
    assert (
        not stopped["active"]
        and stopped["progress"]["pending"] == 6
        and not stopped["physical_authority"]
    )
    assert lab.inlet is None
    lab = Lab(lab.owner, 200)
    packet = wire(raw) if packed else raw
    again = begin(lab, mode)
    with pytest.raises(ValueError):
        lab.apply(message(again, 0, packet, True))
    assert ready(lab)["sha256"] == stopped["sha256"]
    new = begin(lab, mode, True)
    last = lab.apply(message(new, 0, packet, True))
    assert last["saved"] == 12 and last["changes"] == 6 and last["progress"]["skipped"] == 75
    assert last["progress"]["complete"] == 9 and last["progress"]["pending"] == 7
    assert last["timing"]["completed"] == 5 and last["timing"]["risk"] == 5
    assert not last["active"] and last["done"]
    assert ready(Lab(lab.owner, 200))["sha256"] == last["sha256"]
    end = begin(lab, mode, True)
    receipt = lab.apply(message(end, 0, packet, True))
    assert receipt["sha256"] == last["sha256"] and not receipt["progress"]["complete"]


def test_boundaries_independent_of_http_chunk_sizes_and_markers(lab, tmp_path):
    parts = [
        rows(0, 17),
        b'{"segment":true}\n',
        rows(17, 133),
        rows(145, 275),
        rows(275, 438),
        rows(438, 500),
        b'{"segment":true}',
    ]
    enabled(lab)
    point = begin(lab)
    for i, data in enumerate(parts):
        point["sha256"] = lab.owner.current.digest
        last = lab.apply(message(point, i, data, i + 1 == len(parts)))
    p = last["progress"]
    assert p["cut"] and p["pending"] == 5 and p["markers"] == 2
    assert p["discarded"] == 17 + 16 and p["complete"] == 18
    assert p["segments"] == 2 and last["timing"]["censored"] == 1
    root = tmp_path / "control"
    initialize(root)
    receipts = []
    with journal(root) as other:
        direct = Lab(other, 200)
        enabled(direct)
        serve(direct, BytesIO(b"".join(parts)), sink=receipts.append)
        assert lab.mind.pack() == direct.mind.pack()
    assert receipts[-1]["discarded"] == p["discarded"]


def test_duplicate_posts_do_not_double_publish(lab):
    token = begin(lab)
    first = message(token, 0, rows(0, 50), False)

    def send(_):
        try:
            return lab.apply(first)["saved"]
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=2) as e:
        assert set(e.map(send, range(2))) == {None, 2}
    # Another sender cannot take a fresh revision or replace the incomplete window.
    with pytest.raises(ValueError):
        begin(lab)
    with pytest.raises(ValueError):
        cmd(lab, "cancel", serial="bad", index=1)
    with pytest.raises(ValueError):
        cmd(lab, "cancel", serial=token["serial"], index=True)
    before = ready(lab)
    assert before["active"] and "serial" not in before
    with pytest.raises(ValueError):
        cmd(lab, "dismiss", confirm="no")
    done = cmd(lab, "dismiss", confirm="停止暫收")
    assert not done["active"] and done["sha256"] == before["sha256"]
    with pytest.raises(ValueError):
        cmd(lab, "cancel", serial=token["serial"], index=1)


def test_stale_input_cannot_overwrite_other_tab_or_survive_timeout(lab):
    run = begin(lab)
    piece = message(run, 0, rows(0, 23), False)
    lab.apply(piece)
    lab.apply(dict(action="timing", op="enable", sha256=run["sha256"]))
    point = lab.owner.current
    with pytest.raises(ValueError):
        lab.apply(message(run, 1, rows(23, 26), True))
    assert not ready(lab)["active"] and point == lab.owner.current
    new = begin(lab)
    lab.inlet.idle -= TTL + 1
    with pytest.raises(ValueError):
        lab.apply(message(new, 0, rows(0, 26), True))
    assert lab.inlet is None and point == lab.owner.current


def test_upload_shape_and_full_chunk_validation_before_publish(lab):
    original = lab.owner.current
    for mode, replay, budget in [
        ("example", False, 0),
        ("packed", 1, 0),
        ("jsonl", True, True),
        ("url", False, 0),
        ("packed", False, 49),
    ]:
        with pytest.raises(ValueError):
            begin(lab, mode, replay, budget)
    for mode, value, final in [
        ("jsonl", rows(0, 26) + b'{"segment":false}\n', True),
        ("jsonl", rows(0, 26).rstrip(), False),
        ("jsonl", rows(0, 26) + rows(0, 1), True),
        ("jsonl", rows(0, 26) + b"x" * 2050, True),
        ("jsonl", b"", True),
        ("jsonl", rows(0, 28), 1),
        ("jsonl", b'{"segment":true}\n' * 1201, True),
        ("jsonl", b"1" * (MAX_BLOCK + 1), True),
        ("packed", b"bad", True),
        ("packed", imu.HEADER + b"1", True),
        ("packed", imu.HEADER + demo_data()[: 28 * 1201], True),
        ("packed", imu.HEADER + demo_data()[: 28 * 1199] + b"x" * 28, True),
    ]:
        run = begin(lab, mode)
        with pytest.raises(ValueError):
            lab.apply(message(run, 0, value, final))
        assert lab.owner.current == original and not ready(lab)["active"]
    run = begin(lab)
    with pytest.raises(ValueError):
        lab.apply(dict(message(run, 0, b"x", True), data="invalid%"))
    assert lab.owner.current == original


def test_isolated_public_example_restarts_and_transfers(lab):
    from functools import partial
    from unittest.mock import patch

    from tfcd.intervention import Interventions

    enabled(lab)
    lab.example = True
    with pytest.raises(ValueError):
        begin(lab, "packed")
    with pytest.raises(ValueError):
        begin(lab, "example", True)
    start = begin(lab, "example", practice=48)
    a = cmd(lab, "feed", serial=start["serial"], index=0, seconds=19)
    assert a["saved"] == 19 and a["through_ns"] == str(19 * 10**9 - T)
    cmd(lab, "cancel", serial=start["serial"], index=1)
    lab = Lab(lab.owner, 200)
    lab.example = True
    run = begin(lab, "example", practice=48)
    calls = 0
    with patch("tfcd.continuity.Interventions", partial(Interventions, randomize=False)):
        for i in range(22):
            tick = cmd(lab, "feed", serial=run["serial"], index=i, seconds=48)
            calls += len(tick["lessons"])
            assert tick["done"] == (i == 20)
            if tick["done"]:
                break
    assert tick["through_ns"] == str(1024 * 10**9 - T)
    assert tick["saved"] == 1024 and not tick["active"]
    assert tick["changes"] == tick["chronicle"]["retained"]
    assert tick["timing"]["completed"] == tick["changes"] - 1
    assert calls == tick["progress"]["steps"] and 0 < calls <= 48
    assert tick["prior_trial"] and "按了" in tick["prior_trial"]
    assert tick["pages"] and tick["timing"]["forecast"]
    assert Lab(lab.owner, 200).mind.timing == lab.mind.timing
    with pytest.raises(ValueError):
        begin(lab, "example")


def test_public_and_failed_journals_cannot_take_a_new_batch(lab, monkeypatch):
    lab.apply(dict(action="life", op="advance", sha256=lab.owner.current.digest))
    assert ready(lab)["public"]
    with pytest.raises(ValueError):
        begin(lab)
    lab.apply(dict(action="life", op="clear", confirm="清除自主研習", sha256=lab.owner.current.digest))
    original = lab.owner.current
    run = begin(lab)

    def fail(self, *args, **kwargs):
        raise OSError("interrupted")

    monkeypatch.setattr(type(lab.owner), "publish", fail)
    with pytest.raises(OSError):
        lab.apply(message(run, 0, rows(0, 75), True))
    assert lab.revoked and lab.inlet is None and original == lab.owner.current
    with pytest.raises(RuntimeError):
        ready(lab)


def test_loopback_header_and_separate_route(lab):
    with server(lab, 0) as app:
        thread = threading.Thread(target=app.serve_forever)
        thread.start()
        port = app.server_port
        try:

            def hit(path, body=None, token="", host=None):
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                try:
                    h = {"Content-Type": "application/json", "X-Lab": token}
                    if host:
                        h["Host"] = host
                    if body is None:
                        c.request("GET", path, headers=h)
                    else:
                        c.request("POST", path, body=json.dumps(body), headers=h)
                    reply = c.getresponse()
                    return reply.status, reply.headers, reply.read()
                finally:
                    c.close()

            status, headers, data = hit("/listen.html")
            assert status == 200 and headers["Permissions-Policy"] == "camera=(), microphone=()"
            assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
            assert hit("/listen.js")[0] == hit("/listen.css")[0] == 200
            assert launch_address(port, listen=True).endswith("/listen.html")
            token = re.search(rb'name="token" content="([^"]+)"', data)[1].decode()
            obj = dict(action="inertial", op="open")
            assert hit("/api", obj, token)[0] == 400
            assert hit("/inertial", obj, "wrong")[0] == 403
            assert hit("/inertial", obj, token, "other.local")[0] == 403
            assert hit("/inertial", dict(action="home", op="open"), token)[0] == 400
            assert hit("/inertial", obj, token)[0] == 200
            run = begin(lab)
            code, _, raw = hit("/inertial", message(run, 0, rows(0, 1000), True), token)
            assert code == 200 and json.loads(raw)["saved"] == 40
        finally:
            app.shutdown()
            thread.join(timeout=4)
