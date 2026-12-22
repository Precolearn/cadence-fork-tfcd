import itertools

import pytest

from tfcd.continuity import PaidWindow
from tfcd.induction import delta
from tfcd.intervention import Interventions
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.viewpoint import AXES, CAP, D4, Pair, Viewpoint, motion, project, unproject

WORDS = {k: str(k) for k in AXES}
EFFECTS = {w: delta(k) for k, w in WORDS.items()}


def lesson(book, basis, wrong=0, which=0):
    initial = book.history[-1].tick if book.history else 0
    for i in range(1, 9):
        t = book.fit().request(WORDS)
        d = project(basis, t)
        if i == wrong:
            d = [v for v in AXES if v != d][which]
        book = book.add(Pair(initial + i, WORDS[t], t, d))
        assert book == Viewpoint.read(book.pack(), initial + i, EFFECTS)
        if book.fit().live is not None:
            assert book.fit().live == basis
            return book, i
    raise AssertionError("did not find alignment")


def test_all_orientations_changes_and_single_corruptions():
    assert len(set(D4)) == 8
    seen = []
    for v in D4:
        for k in AXES:
            assert unproject(v, project(v, k)) == k
        a, i = lesson(Viewpoint(), v)
        assert i == 4
        for u in D4:
            b, j = lesson(a, u)
            assert j == 4
            c, later = lesson(lesson(b, v)[0], u)
            assert later == 4 and len(c.history) == CAP
        for k, r in itertools.product(range(1, 5), range(3)):
            _, n = lesson(Viewpoint(), v, k, r)
            seen.append(n)
    assert (len(seen), seen.count(5), seen.count(6)) == (96, 80, 16)


@pytest.mark.parametrize(
    "bad",
    [
        [0, [[1, "1", 1, 1]]],
        [1, []],
        [1, [[1, "1", 1, True]]],
        [1, [[1, "1", 2, 1]]],
        [1, [[1, "1", 1, 1], [1, "2", 2, 2]]],
        [1, [[1, "1", 1, 4]]],
        [3, [[3, "1", 1, 1]]],
        [1, [[1, "1", 1, 1]] * 13],
    ],
)
def test_recover_checks_time_source_and_effects(bad):
    with pytest.raises(ValueError):
        Viewpoint.read(bad, 2, EFFECTS)


def line(*directions):
    x, y = 78, 43
    points = [[x, y]]
    for d in directions:
        u, v = delta(d)
        for _ in range(8):
            x += 2 * u
            y += 2 * v
            points.append([x, y])
    return points


def test_trajectory_degenerate_and_out_and_back():
    for a, b, c in itertools.product(AXES, repeat=3):
        if a == b or b == c:
            continue
        assert motion(line(a, b, c)).directions == (a, b, c)
    for bad in (
        [[15, 10]] * 8,
        [*line(1), None],
        [[5, 5], [45, 5], [48, 5]],
        [[k, k] for k in range(40)],
        line(1, 2, -1, -2, 1),
    ):
        assert not motion(bad).directions and motion(bad).reason
    for invalid in (
        [None] * 201,
        [[0, 3], [2, 6], [4, True]],
        [[2, 3]] * 2,
        [[33, 90]] * 4,
        [[3, 4], None, [160, 2]],
    ):
        with pytest.raises(ValueError):
            motion(invalid)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    def fixed(self, base, ceiling, *, seed=200, null_windows=False):
        self.base, self.ceiling, self.last = base, ceiling, base
        self.used = self.suppressed = 0
        self.gate = Interventions(seed, spent=base, null_windows=null_windows, randomize=False)

    monkeypatch.setattr(PaidWindow, "__init__", fixed)
    folder = tmp_path / "vision"
    initialize(folder)
    with journal(folder) as j:
        app = Lab(j, 200)
        app.train("track")
        yield app


def visual(app, op="read", source="desk", **extra):
    return app.apply(dict(action="vision", op=op, source=source, **extra))


def teach(app, basis, source="desk"):
    digest = app.owner.current.digest
    q = visual(app, source=source)["alignment"]["ask"]
    track = line(project(basis, q["effect"]))
    return visual(app, "teach", source, sha256=digest, line=track, word=q["word"])


def read_path(app, *directions, source="desk"):
    return visual(app, "interpret", source, line=line(*directions), sha256=app.owner.current.digest)[
        "answer"
    ]


def test_pixel_path_words_rollout_and_reboot(rig):
    app = rig
    start = app.owner.current
    trial = app.mind.trial_budget
    assert read_path(app, 1)["kind"] == "abstain"
    for i in range(4):
        a = teach(app, (-2, 1))
        assert a["alignment"]["ready"] == (i == 3)
        assert not a["answer"]["physical_authority"]
    assert app.mind.trial_budget == trial
    assert app.owner.current.tick == start.tick + 4
    assert app.reply("畫面方向")["alignment"]["ready"]
    assert not app.reply("鏡頭方向")["alignment"]["ready"]
    assert read_path(app, -2, 1, source="camera")["kind"] == "abstain"
    answer = read_path(app, -2, 1)
    assert answer["words"] == ["右", "上"] and not answer["known"]
    assert answer["simulator_checked"] and app.mind.clock == start.tick + 4
    token = answer["trial"]
    assert app.walk(token, "折角")["kind"] == "walk"
    with pytest.raises(ValueError):
        app.walk(token, "複製")
    recovered = Lab(app.owner, 200)
    assert recovered.mind.pack() == app.owner.current.data
    assert read_path(recovered, -2, 1)["kind"] == "abstain"
    recovered.train("gear")
    a = read_path(recovered, -2, 1)
    assert a["known"] == ["折角"] and a["words"] == ["右", "上"]
    assert recovered.mind.imagine("gear", ["折角"]) == (a["keys"], a["path"])
    assert a["simulator_checked"] and not a["physical_authority"]
    assert not teach(recovered, (1, 2))["alignment"]["ready"]
    with pytest.raises(ValueError):
        recovered.walk(a["trial"], "")
    assert read_path(recovered, -2, 1)["kind"] == "abstain"


def test_invalid_requests_and_unseen_frames_cannot_train(rig):
    request = dict(sha256=rig.owner.current.digest, line=line(1), word="右")
    for invalid in (
        dict(sha256="old"),
        dict(word="左"),
        dict(keys=[0]),
        dict(line=[100, 200]),
        dict(image="pixels"),
    ):
        with pytest.raises(ValueError):
            visual(rig, "teach", **(request | invalid))
    for track in (line(1, 2), [*line(1), None]):
        a = visual(rig, "teach", **(request | {"line": track}))
        assert a["answer"]["kind"] == "abstain"
    assert rig.owner.current.digest == request["sha256"]
    assert not rig.mind.viewpoints
    teach(rig, (1, 2))
    with pytest.raises(ValueError):
        visual(rig, "teach", **request)


def test_reverse_required_to_obtain_new_ticket(rig):
    for _ in range(4):
        teach(rig, (1, -2), "camera")
    before = rig.owner.current
    request = dict(action="retrace", source="camera", sha256=before.digest, line=line(1, -2))
    ticket = read_path(rig, 1, -2, source="camera")["trial"]
    for returning in (line(1, -2), line(-1, 2), [*line(2, -1), None]):
        ans = rig.apply(dict(request, back=returning))["answer"]
        assert not ans["retraced"] and ans["kind"] == "abstain"
        assert not ans["path"] and "trial" not in ans
        assert rig.owner.current == before
    with pytest.raises(ValueError):
        rig.walk(ticket, "")
    ans = rig.apply(dict(request, back=line(2, -1)))["answer"]
    assert ans["retraced"] and ans["simulator_checked"] and ans["words"] == ["右", "上"]
    assert not ans["physical_authority"] and rig.owner.current == before
    assert rig.walk(ans["trial"], "折角")["kind"] == "walk"
    with pytest.raises(ValueError):
        rig.apply(dict(request, back=line(2, -1)))
