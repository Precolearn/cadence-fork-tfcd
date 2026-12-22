import base64
import http.client
import json
import re
import threading

import numpy as np
import pytest

from tfcd.acoustic import FRAMES, PAD, Sounds, distances, encode, unpack
from tfcd.journal import initialize, journal
from tfcd.lab import Lab, server
from tfcd.response import Listener
from tfcd.voice import pcm


def chirp(k=0):
    t = np.arange(4000) / 8000
    angle = 2 * np.pi * ((210 + 190 * k) * t + 700 * t * t)
    return 0.6 * np.sin(angle) * np.sin(np.pi * 2 * t) ** 2


def clip(k=0):
    return base64.b64encode((32767 * chirp(k)).astype("<i2").tobytes()).decode()


def reference(a, b):
    x, y = unpack(a), unpack(b)
    d = {(0, 0): 0}
    for i in range(1, FRAMES + 1):
        for j in range(1, FRAMES + 1):
            if abs(i - j) > PAD:
                continue
            step = int(sum((x[i - 1] - y[j - 1]) ** 2))
            d[i, j] = min(
                d.get((i - 1, j - 1), 10**12) + 2 * step,
                d.get((i, j - 1), 10**12) + step + 100,
                d.get((i - 1, j), 10**12) + step + 100,
            )
    return d[FRAMES, FRAMES]


def test_acoustic_bands_and_independent_warp():
    one = encode(chirp())
    other = encode(chirp()[::-1])
    assert len(one) == len(other) == 480 and other != one
    with pytest.raises(ValueError):
        unpack(bytes([128]) * 480)
    for a, b in [(one, other), (other, one), (one, one), (bytes([127]) * 480, bytes([129]) * 480)]:
        expected = reference(a, b)
        assert distances((a,), (b,))[0, 0] == expected
        assert distances((a,), (b,), warp=False)[0, 0] >= expected
    for x in [
        np.full(800, 0.2),
        np.ones(640) * np.nan,
        np.zeros(639),
        np.ones((1000, 2)),
        np.ones(24001),
        chirp() * 2,
    ]:
        with pytest.raises(ValueError):
            encode(x)
    for s in [None, "", clip() + "!", "YWJj", "a" * 64001]:
        with pytest.raises(ValueError):
            pcm(s)


def test_bounded_memory_conflicting_signs_and_replacement():
    names = set("abcdefghijklmn")
    z = pcm(clip(0))
    for pair in ["ab", "ba"]:
        bank = Sounds()
        for w in pair:
            bank = bank.teach(w, z, names)
        assert bank.classify((z,))[0].first is None and bank.classify((z,))[0].word is None
        assert bank.teach("b", z, names) is bank
    bank = Sounds()
    for i in range(10):
        bank = bank.teach("a", pcm(clip(i)), names)
    assert len(bank.bank) == 8 and bank.bank[-1] == pcm(clip(9))
    for w in "bcdefghijkl":
        bank = bank.teach(w, z, names)
    assert Sounds.read(bank.pack(), names) == bank
    with pytest.raises(ValueError):
        bank.teach("m", z, names)
    for raw in [None, [], [["x", clip()]], bank.pack() * 2, [["a", "!"]], [["a", "YQ=="]]]:
        with pytest.raises(ValueError):
            Sounds.read(raw, names)


def send(app, operation, **opts):
    return app.apply(dict(action="sound", op=operation, sha256=app.owner.current.digest, **opts))


def test_combined_snapshot_no_shortcut_to_walking(tmp_path):
    path = tmp_path / "audio"
    initialize(path)
    with journal(path) as j:
        app = Lab(j, 200)
        app.train("track")
        app.walk(app.reply("如果 右 上")["trial"], "跳躍")
        receiver = Listener(app, 1, choose=False)
        for n in (1, 2):
            receiver.feed(dict(event="observation", agreement="跳躍", clip=n, sha256="a" * 64))
        app.apply(dict(action="physics", op="next", sha256=j.current.digest))
        before = j.current.digest
        send(app, "teach", label="跳躍", audio=clip())
        state = send(app, "teach", label="左", audio=clip(5))
        data = j.current.data
        assert state["bytes"] == 960 and state["memory"] == {"跳躍": 1, "左": 1}
        assert json.loads(data)["schema"] == 7 and clip().encode() not in data
        send(app, "teach", label="跳躍", audio=clip())
        assert data == j.current.data
        with pytest.raises(ValueError):
            app.apply(dict(action="sound", op="forget", label="左", sha256=before))
        for opts in [
            dict(mode="path", clips=[]),
            dict(mode="language", clips=[clip()]),
            dict(mode="walk", clips=[clip()]),
            dict(mode="path", clips=[clip()] * 4),
        ]:
            with pytest.raises(ValueError):
                send(app, "hear", **opts)
        with pytest.raises(ValueError):
            send(app, "teach", label="未知", audio=clip(1))
        assert data == j.current.data
    with journal(path) as j:
        app = Lab(j, 200)
        assert app.mind.pack() == data and app.mind.physics.stage == 1 and app.mind.responses
        assert not app.mind.ready("track")
        send(app, "place", world="gear")
        payload = j.current.data
        proposal = app.reply("如果 跳躍 左")
        verdict = send(app, "hear", mode="path", clips=[clip(), clip(5)])["answer"]
        assert verdict["path"] == proposal["path"] and verdict["keys"] == proposal["keys"]
        assert verdict["simulator_checked"] and not verdict["physical_authority"]
        assert app.token is None and "trial" not in verdict and j.current.data == payload
        with pytest.raises(ValueError):
            app.walk(proposal["trial"], "")
        send(app, "forget", label="跳躍")
        state = send(app, "forget", label="左")
        assert (
            not state["memory"] and "跳躍" in state["words"] and json.loads(j.current.data)["schema"] == 6
        )
    with journal(path) as j:
        assert Lab(j, 200).mind.pack() == j.current.data


def test_audio_http_session_and_length_limit(tmp_path):
    path = tmp_path / "server"
    initialize(path)
    with journal(path) as j, server(Lab(j, 200), 0) as app:
        bg = threading.Thread(target=app.serve_forever, args=(0.02,))
        bg.start()

        def call(route, body=None, **headers):
            conn = http.client.HTTPConnection("127.0.0.1", app.server_port, timeout=4)
            try:
                conn.request("GET" if body is None else "POST", route, body=body, headers=headers)
                response = conn.getresponse()
                return response.status, response.read()
            finally:
                conn.close()

        try:
            token = re.search(rb'name="token" content="([^"]+)"', call("/")[1])[1].decode()
            hdr = {"Content-Type": "application/json", "X-Lab": token}
            view = json.dumps(dict(action="sound", op="view"))
            assert call("/sound", view)[0] == 403
            assert call("/sound", view, **hdr, Host="elsewhere")[0] == 403
            assert call("/api", view, **hdr)[0] == 400
            assert call("/sound", json.dumps(dict(action="view")), **hdr)[0] == 400
            assert call("/sound", view, **hdr)[0] == 200
            # Only the sound route accepts three 3 s clips.
            body = json.dumps(
                dict(
                    action="sound",
                    op="hear",
                    sha256=j.current.digest,
                    mode="language",
                    clips=["a" * 64000] * 3,
                )
            )
            assert call("/sound", body, **hdr)[0] == 200
            assert call("/api", body, **hdr)[0] == 400
            assert call("/sound", body + " " * 2000, **hdr)[0] == 400
        finally:
            app.shutdown()
            bg.join(4)


def test_repetition_and_unlabeled_request_pool():
    from tfcd.acoustic import OTHER, Guess
    from tfcd.listening import Practice, ask_fresh, repeated

    a = Guess("a", 2, 12, 10)
    b = Guess("a", 10, 11, 12)
    assert repeated(a, b).word == repeated(b, a).word == "a"
    assert repeated(a, Guess("b", 1, 2, 10)).word is None
    assert repeated(b, b).word is None
    assert Guess(OTHER, 1, 20, 10).word is None
    pool = tuple(pcm(clip(n)) for n in range(5))
    bank = Sounds().teach("a", pool[0], {"a"})
    assert ask_fresh(bank, (pool[0], pool[0])) is None
    assert ask_fresh(bank, (pool[0], pool[2], pool[2])) == 1
    queue = Practice(bank, pool[1:])
    history = ()
    for _ in range(4):
        k = queue.ask(bank, history)
        assert k not in history
        history += (k,)
        bank = bank.teach("b", pool[k + 1], {"b"})
    with pytest.raises(ValueError):
        queue.ask(bank, history)
    with pytest.raises(ValueError):
        queue.ask(bank, (1, 1))
    with pytest.raises(ValueError):
        Practice(Sounds(), (pool[1], pool[1]))


def test_sound_ask_teach_negative_and_restart(tmp_path):
    from tfcd.acoustic import OTHER

    root = tmp_path / "negative"
    initialize(root)
    with journal(root) as j:
        app = Lab(j, 200)
        app.train("track")
        send(app, "teach", audio=clip(), label="右")
        data = j.current.data
        request = send(app, "ask", clips=[clip(), clip(4)])
        assert request["selected"] == 1 and j.current.data == data
        send(app, "teach", audio=clip(4), label=OTHER)
        with pytest.raises(ValueError):
            send(app, "repeat", clips=[clip(), clip()])
        attempt = send(app, "repeat", clips=[clip(), clip(4)])["answer"]
        assert not attempt["path"] and len(attempt["attempts"]) == 2 and not app.token
    with journal(root) as j:
        app = Lab(j, 200)
        assert app.mind.pack() == j.current.data
        assert OTHER not in app.mind.audible()
        wrong = send(app, "hear", clips=[clip(4)], mode="path")["answer"]
        assert wrong["heard"][0]["first"] == OTHER and wrong["heard"][0]["word"] is None
        assert wrong["kind"] == "abstain" and not wrong["keys"] and not wrong["path"]
