import json

import pytest

from tfcd import invention as iv
from tfcd.comparisons import ANSWERS, Comparisons, Pair, Topic
from tfcd.journal import initialize, journal
from tfcd.lab import Lab


def expected(p):
    a, b = (abs(v[-1] - v[0]) for v in (p.left, p.right))
    return 0 if a == b else 1 if a > b else 2


def test_repeat_old_question_with_reversal_and_leave_original_untouched():
    p = iv.questions()[4]
    y = expected(p)
    t = Topic().taught(p, (y + 1) % 3)
    start = iv.Search.begin(t, policy=3)
    s = start
    for _ in range(10):
        q = s.pair(s.question)
        s = s.accept(expected(q))
    assert not s.masks[0]
    again = s.pair(s.question)
    assert again == Pair(p.right, p.left)
    s = s.accept(expected(again))
    assert s.pair(s.question).identity != p.identity
    assert s.prior == start.prior
    assert t.history[0].answer != (y)
    while not s.complete:
        s = s.accept(expected(s.pair(s.question)))
    assert s.options(p) == [y]
    assert s.status()["disagreements"] == 1


def test_even_width_pivots_do_not_prove_the_upper_median_from_one_initial_example():
    p = iv.questions()[1]

    def median(z, upper):
        a, b = (sorted(v)[(len(v) - 1 + upper) // 2] for v in (z.left, z.right))
        return 1 if a > b else 2 if a < b else 0

    assert [median(z, 0) for z in iv.pivots()] == [0] * 4
    assert sorted(median(z, 1) for z in iv.pivots()) == [1, 1, 2, 2]
    a = Comparisons().learn("中", p, median(p, 0))
    b = a
    for _ in range(iv.LIMIT):
        x = a.propose("中")
        y = b.propose("中")
        a = a.extend("中", median(x.pair(x.question), 0))
        b = b.extend("中", median(y.pair(y.question), 1))
    lower = 1 << 74
    assert a.searches["中"].masks[-1] & lower and not b.searches["中"].masks[-1] & lower
    # Regression witness, not a correctness guarantee. Dropping the first sample
    # and taking a lower median survives this truncated history and is wrong.
    assert b.searches["中"].masks[-1] == 1 << 762
    probe = iv.questions()[2]
    assert 2 not in b.searches["中"].chosen
    assert median(probe, 1) == 0 and b.compare(["中"], probe)["winner"] == "左"
    for book in (a, b):
        assert Comparisons.read(json.loads(json.dumps(book.pack()))) == book
    bad = a.pack()
    bad["$extend"][0] = iv.stamp(0)
    with pytest.raises(ValueError):
        Comparisons.read(bad)


def test_extension_interface_restores_a_failed_concept_and_blocks_stale_requests(tmp_path):
    root = tmp_path / "lesson"
    initialize(root)
    payload = dict(action="compare", source="chest", word="變幅")
    with journal(root) as store:
        app = Lab(store, 200)
        step = app.apply(dict(payload, op="help", sha256=store.current.digest))
        for ask, respond in (("help", "teach"), ("probe", "check"), ("grow", "extend")):
            preview = app.apply(dict(payload, op=ask, sha256=step["sha256"]))
            assert preview["sha256"] == step["sha256"]
            step = preview
            while "question" in step:
                q = step["question"]
                a, b = [abs(v["values"][-1] - v["values"][0]) for v in q["channels"]]
                label = ANSWERS[0 if a == b else 1 if a > b else 2]
                req = dict(
                    payload, op=respond, label=label, sha256=step["sha256"], identity=q["identity"]
                )
                step = app.apply(req)
                if ask == "help" and step.get("question") and step["topic"]["count"] == 1:
                    with pytest.raises(ValueError):
                        app.apply(dict(payload, op="grow", sha256=step["sha256"]))
                with pytest.raises(ValueError):
                    app.apply(req)
                if ask == "grow" and "question" in step:
                    assert "尚未" in app.reply("比較訊號 變幅 電路 1 2")["text"]
        assert step["topic"]["survivors"] == 1
        assert step["topic"]["extended"] == 18
        assert not step["physical_authority"]
    with journal(root) as store:
        app = Lab(store, 200)
        assert "取絕對值" in app.reply("比較詞 變幅")["text"]
        assert not app.token and not app.mind.live
        app.apply(dict(payload, op="undo", sha256=step["sha256"]))
        assert not app.mind.comparisons.propose("變幅").complete
