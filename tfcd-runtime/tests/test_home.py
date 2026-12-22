"""Exercise the actual classroom, independent lifetime and real lab requests."""

import itertools
import json
import re
from http.client import HTTPConnection
from threading import Thread

import pytest

from tfcd.home import Home, local
from tfcd.journal import initialize, journal
from tfcd.lab import MIME
from tfcd.scene_book import Notebook
from tfcd.scene_cards import classroom
from tfcd.tiles import Tile


def opening(lab):
    response = lab.apply(dict(action="scene", op="open"))
    assert response["physical_authority"] is False
    return response


def call(lab, state, op, **extra):
    params = dict(
        version=state["version"],
        index=state["scene"]["practice"]["index"],
        source=state["memory"]["source"],
    )
    params.update(extra)
    return lab.apply(dict(action="scene", op=op, **params))


def test_progress_reopen_and_same_laboratory_memory(tmp_path):
    root = tmp_path / "journal"
    initialize(root)
    before = (root / "state").read_bytes()
    with journal(root) as owner:
        lab = Home(owner, 200, root)
        assert lab.apply(dict(action="home", op="open"))["classroom"]
        state = opening(lab)
        assert not (root / "classroom").exists()
        assert state["scene"]["learned"] == 0 and state["stored_bytes"] == 0
        assert state["scene"]["practice"]["status"] == "unknown"
        assert state["memory"]["source"] == "sample"
        with pytest.raises(ValueError):
            call(lab, state, "study", count=True)
        with pytest.raises(ValueError):
            call(lab, state, "point", word="cant?", cell=1)
        assert not (root / "classroom").exists()
        after = call(lab, state, "study", count=32)
        assert after["scene"]["learned"] == 32 and after["sha256"] == state["sha256"]
        assert not after["scene"]["practice"]["check"]
        with pytest.raises(ValueError):
            call(lab, state, "study", count=1)
        for _ in range(3):
            after = call(lab, after, "study", count=32)
        assert after["scene"]["learned"] == 128
        actions = []
        for i in range(24):
            view = call(lab, after, "select", index=i)
            observed = call(lab, view, "check")
            assert view["scene"]["practice"]["steps"] == observed["scene"]["practice"]["steps"]
            assert observed["version"] == view["version"] == after["version"]
            actions.append(observed["scene"]["practice"]["check"])
        assert any(x and x["exact"] for x in actions)
        saved = (root / "classroom" / "state").read_bytes()
    with journal(root) as owner:
        lab = Home(owner, 200, root)
        again = opening(lab)
        assert again == after and saved == (root / "classroom" / "state").read_bytes()
        lab.apply(dict(action="home", op="step", sha256=owner.current.digest))
        with pytest.raises(ValueError):
            call(lab, again, "study", count=8)
        assert saved == (root / "classroom" / "state").read_bytes()
    assert before != (root / "state").read_bytes()


def test_words_scoped_to_one_source_and_correction_history(tmp_path):
    root = tmp_path / "state"
    initialize(root)
    before = (root / "state").read_bytes()
    with journal(root) as owner:
        h = Home(owner, 200, root)
        response = opening(h)
        tiles = response["memory"]["tiles"]
        duo = next(
            (a, b) for a, b in itertools.combinations(tiles, 2) if (a[2] == b[2]) != (a[3] == b[3])
        )
        u, v = duo
        a = call(h, response, "point", cell=u[0], word="青葉")
        assert a["memory"]["names"][0]["status"] == "ambiguous"
        assert v[0] in a["memory"]["names"][0]["choices"]
        b = call(h, a, "point", cell=v[0], word="青葉")
        assert b["memory"]["names"][0]["status"] == "known"
        with pytest.raises(ValueError):
            call(h, a, "point", cell=True, word="青葉")
        with pytest.raises(ValueError):
            call(h, b, "point", cell=True, word="青葉")
        with pytest.raises(ValueError):
            call(h, b, "point", cell=u[0], word="X?AAA")
        no_words = call(h, b, "find", names=["青葉"], big=False)
        assert no_words["answer"]["status"] == "unknown"
        trained = call(h, b, "study", count=32)
        query = call(h, trained, "find", names=["青葉"], big=True)
        assert query["answer"]["names"] == ["青葉"]
        old = call(h, query, "undo", word="青葉")
        assert old["memory"]["names"] == a["memory"]["names"]
        assert old["version"] != a["version"]
        with pytest.raises(ValueError):
            call(h, old, "find", names=["青葉"], big=0)
    assert before == (root / "state").read_bytes()
    with journal(root) as owner:
        new = opening(Home(owner, 200, root))
        assert new["memory"] == old["memory"]


def test_invalid_storage_and_conflicts():
    course = classroom()
    notes = Notebook()
    notes.practice(course, 1)
    notes.name("live", "晨", Tile(5, 1, 1, 0))
    notes.name("live", "晨", Tile(6, 1, 2, 3))
    assert notes.names("live")["晨"].clues.status == "conflict"
    assert not notes.names("sample")
    blob = notes.save(course)
    assert Notebook.load(course, blob) == notes
    with pytest.raises(ValueError):
        Notebook.load(course, blob + b" ")
    with pytest.raises(ValueError):
        Notebook.load(course, blob.replace(course.key.encode(), b"x"))
    with pytest.raises(ValueError):
        notes.name("live", ";", Tile(2, 1, 1, 0))
    notes.questions.append(notes.questions[0])
    with pytest.raises(ValueError):
        Notebook.load(course, notes.save(course))


def test_real_http_and_nonce(tmp_path):
    root = tmp_path / "lab"
    initialize(root)
    paths = MIME.copy()
    with journal(root) as owner, local(Home(owner, 200, root), 0) as app:
        thread = Thread(target=app.serve_forever, args=(0.02,))
        thread.start()
        try:
            client = HTTPConnection("127.0.0.1", app.server_port, timeout=8)
            client.request("GET", "/scene.html")
            page = client.getresponse()
            assert page.status == 200 and "camera=()" in page.headers["Permissions-Policy"]
            token = re.search(r'name="token" content="([^"]+)"', page.read().decode())[1]
            for path in ("/scene.css", "/scene.js"):
                client.request("GET", path)
                a = client.getresponse()
                assert a.status == 200 and len(a.read()) > 100
            payload = json.dumps(dict(action="scene", op="open"))
            client.request("POST", "/api", payload, {"Content-Type": "application/json"})
            bad = client.getresponse()
            assert bad.status == 403
            bad.read()
            client.request("POST", "/api", payload, {"Content-Type": "application/json", "X-Lab": token})
            response = client.getresponse()
            assert (
                response.status == 200 and json.loads(response.read())["scene"]["practice"]["count"] == 24
            )
            client.close()
        finally:
            app.shutdown()
            thread.join()
    assert paths == MIME


def test_two_terms_restrict_the_target_without_breaking_ties(tmp_path):
    root = tmp_path / "lab"
    initialize(root)
    with journal(root) as owner:
        lab = Home(owner, 200, root)
        row = opening(lab)
        row = call(lab, row, "study", count=32)
        for word, cells in (("晨星", (1, 19)), ("晚風", (4, 22))):
            first = call(lab, row, "point", cell=cells[0], word=word)
            unsure = call(lab, first, "find", names=[word], big=True)["answer"]
            assert (
                unsure["unresolved"] == [word] and unsure["status"] == "unknown" and not unsure["matches"]
            )
            row = call(lab, first, "point", cell=cells[1], word=word)
        assert row["memory"]["available"] == row["memory"]["limit"] - 2
        small = call(lab, row, "find", names=["晨星"], big=False)["answer"]
        assert small["relative"] == -1 and small["matches"] == [1, 19, 35] and small["focus"] == 19
        large = call(lab, row, "find", names=["晨星"], big=True)["answer"]
        assert large["relative"] == 1 and large["focus"] == 1
        tied = call(lab, row, "find", names=["晚風"], big=True)["answer"]
        assert tied["status"] == "ambiguous" and tied["choices"] == [4, 35] and not tied["steps"]
        for terms in (["晚風", "晨星"], ["晨星", "晚風"]):
            q = call(lab, row, "find", names=terms, big=True)["answer"]
            assert q["status"] == "plan" and q["focus"] == 35 and q["matches"] == [35]
        for bad in ([], ["晚風", "晚風"], ["暮色"], ["晨星", "晚風", "河"]):
            with pytest.raises(ValueError):
                call(lab, row, "find", names=bad, big=True)
        clash = call(lab, row, "point", cell=11, word="晨星")
        refused = call(lab, clash, "find", names=["晨星", "晚風"], big=True)["answer"]
        assert refused["unresolved"] == ["晨星"] and refused["focus"] is None
        revised = call(lab, clash, "undo", word="晨星")
        assert revised["version"] != row["version"]
        assert call(lab, revised, "find", names=["晨星"], big=False)["answer"] == small
        assert owner.current.tick == 0


@pytest.mark.parametrize("extended", [False, True])
def test_read_only_live_view_after_real_upload_and_restart(tmp_path, extended):
    from base64 import b64encode

    from tfcd.imu import HEADER
    from tfcd.inlet import demo_data

    root = tmp_path / "lab"
    initialize(root)
    with journal(root) as owner:
        lab = Home(owner, 200, root)
        if extended:
            lab.apply(dict(action="chronicle", op="enable", sha256=owner.current.digest))
        first = opening(lab)
        row = call(lab, first, "point", word="晨星", cell=1)
        token = lab.apply(
            dict(
                action="inertial",
                op="begin",
                sha256=owner.current.digest,
                format="packed",
                practice=0,
                resend=False,
            )
        )
        with pytest.raises(RuntimeError):
            opening(lab)
        for index in (0, 1):
            piece = demo_data()[index * 48 * 700 : (index + 1) * 48 * 700]
            done = lab.apply(
                dict(
                    action="inertial",
                    op="feed",
                    serial=token["serial"],
                    sha256=owner.current.digest,
                    data=b64encode(piece if index else HEADER + piece).decode(),
                    index=index,
                    final=index == 1,
                )
            )
        assert done["saved"] == 96 and done["done"]
        with pytest.raises(ValueError):
            call(lab, row, "point", cell=1, word="晨星")
        current = opening(lab)
        memory = current["memory"]
        assert memory["source"] == "live" and not memory["names"]
        assert 0 < len(memory["events"]) <= 8 and all(
            2 <= e["before"] < e["after"] <= 96 for e in memory["events"]
        )
        public = call(lab, current, "select", source="sample")
        assert public["memory"] == row["memory"] and public["version"] == current["version"]
        assert current["sha256"] == done["sha256"] == owner.current.digest
    with journal(root) as owner:
        assert opening(Home(owner, 200, root)) == current


def test_all_teaching_prefixes_do_not_consume_the_practice_solutions():
    from tfcd.scene_report import forecast

    course = classroom()
    notes = Notebook()
    for checkpoint in (1, 8, 32, 40, 128, 384):
        assert notes.practice(course, checkpoint - len(notes.questions))
        guide = notes.book.compile()
        for item in course.exercises:
            before = forecast(item.view, guide)
            after = forecast(item.view, guide, item.demonstration)
            assert before["check"] is None and before == dict(after, check=None)
            if before["status"] == "plan":
                assert len(before["steps"]) == len(guide.predict(item.view).actions)
                assert after["check"]["exact"] == (guide.predict(item.view).actions == item.demonstration)
        assert Notebook.load(course, notes.save(course)) == notes
    assert notes.ask(course) is None and notes.practice(course, 1) == 0
    assert len(set(notes.questions)) == 384


def test_learn_order_across_reopen_then_apply_to_two_memories(tmp_path):
    root = tmp_path / "join"
    initialize(root)
    with journal(root) as owner:
        lab = Home(owner, 200, root)
        s = opening(lab)
        assert s["rooms"]["learned"] == 0 and s["rooms"]["trial"] is None
        for bad in (True, 0, 33, -1):
            with pytest.raises(ValueError):
                call(lab, s, "explore", count=bad)
        for bad in (False, 24, None):
            with pytest.raises(ValueError):
                call(lab, s, "inspect", exercise=bad)
        cold = call(lab, s, "sequence", example=True, link=0, queries=[])
        assert cold["series"]["status"] == "unknown" and not (root / "classroom").exists()
        one = call(lab, s, "explore", count=1)
        assert one["rooms"]["trial"]["outcome"] == "miss"
        assert one["rooms"]["learned"] == 1 and one["rooms"]["remaining"] == 2880
        with pytest.raises(ValueError):
            call(lab, s, "explore", count=32)
        learned = call(lab, one, "explore", count=32)
        assert learned["rooms"]["learned"] == 33
        assert learned["rooms"]["remaining"] == 1
        assert learned["rooms"]["hits"] == 28
        assert learned["rooms"]["saved"] == 388
        assert [v["reverse"] for v in learned["rooms"]["links"]] == [False, True]
        assert not learned["scene"]["learned"] and not learned["memory"]["names"]
        blank = call(lab, learned, "sequence", example=True, link=1, queries=[])
        assert blank["series"]["status"] == "unresolved" and not blank["series"]["sequence"]
        both = call(lab, learned, "study", count=32)
    with journal(root) as owner:
        lab = Home(owner, 200, root)
        after = opening(lab)
        assert after["version"] == both["version"] and after["rooms"] == learned["rooms"]
        for i in range(24):
            checked = call(lab, after, "inspect", exercise=i)
            a = checked["rooms"]["trial"]
            assert checked["version"] == after["version"] and a["outcome"] == "hit"
            assert a["frames"][0]["opened"] == [] and a["frames"][-1]["opened"] == a["selected"]
            assert len(a["frames"]) <= 65 and len(a["selected"]) == 2
        for link, times, where in ((0, (24, 40), (1, 22)), (1, (40, 24), (22, 1))):
            trial = call(lab, after, "sequence", example=True, link=link, queries=[])
            a = trial["series"]
            assert a["status"] == "ok" and a["sequence"] == where and a["times"] == times
            assert a["chronological"] is (link == 0)
            assert trial["version"] == after["version"] and not trial["memory"]["names"]
            assert trial["sha256"] == s["sha256"]
        for word, cell in (("光", 1), ("光", 19), ("月", 4), ("月", 22)):
            after = call(lab, after, "point", word=word, cell=cell)
        q1 = dict(names=["光"], big=True)
        q2 = dict(names=["月"], big=False)
        for query, status in (
            ([q1, q2], "ok"),
            ([q1, q1], "same"),
            ([q1, dict(names=["月"], big=True)], "unresolved"),
        ):
            r = call(lab, after, "sequence", example=False, link=1, queries=query)
            assert r["series"]["status"] == status and r["version"] == after["version"]
            if status == "ok":
                assert r["series"]["times"] == (40, 24)
            else:
                assert not r["series"]["times"] and r["series"]["chronological"] is None
        for bad in (
            dict(example=True, link=0, queries=[q1, q2]),
            dict(example=False, link=True, queries=[q1, q2]),
            dict(example=False, link=0, queries=[q1]),
            dict(example=False, link=2, queries=[]),
        ):
            with pytest.raises(ValueError):
                call(lab, after, "sequence", **bad)
        after = call(lab, after, "undo", word="月")
        r = call(lab, after, "sequence", example=False, link=0, queries=[q1, q2])
        assert r["series"]["status"] == "unresolved"
        full = call(lab, after, "explore", count=32)
        assert full["rooms"]["learned"] == 64 and full["rooms"]["hits"] == 59
        assert call(lab, full, "explore", count=1)["version"] == full["version"]


def test_legacy_and_inconsistent_order_journal():
    c = classroom()
    old = Notebook().save(c)
    assert b'"rooms"' not in old and Notebook.load(c, old).save(c) == old
    encoded = Notebook(rooms=32).save(c)
    altered = json.loads(encoded)
    altered["order"] = altered["order"][:32] + "ff" * 12 + altered["order"][56:]
    for bad in (
        altered,
        {**altered, "rooms": True},
        {**altered, "rooms": 65},
        {**altered, "order": None},
    ):
        with pytest.raises(ValueError):
            Notebook.load(c, json.dumps(bad, sort_keys=True, separators=(",", ":")).encode())


def test_exact_duration_is_opt_in_and_never_writes(tmp_path):
    root = tmp_path / "precision"
    initialize(root)
    with journal(root) as owner:
        lab = Home(owner, 200, root)
        state = call(lab, opening(lab), "study", count=32)
        shape = dict(example=True, link=0, queries=[True, True])
        blind = call(lab, state, "refine_sequence", **shape)
        assert blind["series"]["status"] == "unknown"
        assert all(p["detail"] is None for p in blind["series"]["parts"])
        state = call(lab, state, "explore", count=32)
        stamp = state["version"]
        old = call(lab, state, "sequence", **shape)
        assert old["series"]["status"] == "unresolved"
        assert old["series"]["parts"][1]["choices"] == [4, 35]
        for op, order in ((0, (24, 30)), (1, (30, 24))):
            tuned = call(lab, state, "refine_sequence", example=True, link=op, queries=[True, True])
            assert tuned["version"] == stamp
            assert not tuned["memory"]["names"] and not tuned["physical_authority"]
            result = tuned["series"]
            assert result["times"] == order and result["chronological"] is (op == 0)
            assert result["parts"][0]["detail"] is None
            second = result["parts"][1]
            assert second["detail"] == dict(reason="precise", coarse=[4, 35], reads=[(4, 6), (35, 5)])
            assert second["steps"][-1][0] == second["focus"] == 4
        assert call(lab, state, "sequence", **shape) == old
        for malformed in ([True], [0, 1], {}, ["big", "big"], None):
            with pytest.raises(ValueError):
                call(lab, state, "refine_sequence", example=True, link=1, queries=malformed)
        for word, cell in (("晚風", 4), ("晚風", 22), ("長草", 1), ("長草", 19)):
            state = call(lab, state, "point", word=word, cell=cell)
        q = dict(names=["晚風"], big=True)
        before = call(lab, state, "find", **q)
        assert before["answer"]["status"] == "ambiguous" and before["answer"]["detail"] is None
        exact = call(lab, state, "refine", **q)
        assert exact["answer"]["focus"] == 4 and exact["answer"]["detail"] == second["detail"]
        assert exact["version"] == state["version"]
        assert call(lab, state, "find", **q) == before
        duo = [dict(names=["長草"], big=True), q]
        personal = call(lab, state, "refine_sequence", example=False, link=1, queries=duo)
        assert personal["version"] == state["version"] and personal["series"]["times"] == (30, 24)
        missing = call(lab, state, "undo", word="長草")
        with pytest.raises(ValueError):
            call(lab, state, "refine", **q)
        refused = call(lab, missing, "refine_sequence", example=False, link=1, queries=duo)["series"]
        assert refused["status"] == "unresolved" and all(p["detail"] is None for p in refused["parts"])
        assert not refused["times"] and not refused["sequence"]
