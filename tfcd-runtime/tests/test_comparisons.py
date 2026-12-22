import itertools
import json
import subprocess
import sys
from copy import deepcopy

import numpy as np
import pytest

from tfcd.compare_lab import deck, sources
from tfcd.comparisons import ALL, ANSWERS, MAX_TOPICS, Belief, Comparisons, Pair, Topic, card, description
from tfcd.journal import initialize, journal
from tfcd.lab import Lab


def range_vote(pair):
    a, b = [max(x) - min(x) for x in (pair.left, pair.right)]
    return 1 if a > b else 2 if a < b else 0


def build(word="起伏", lie=None):
    course = deck(200, "chest")
    book = Comparisons()
    while q := course.question(book.topic(word)):
        n = len(book.topic(word).history)
        a = range_vote(q.pair)
        if lie is not None and n == lie:
            a = 1 if a != 1 else 2
        book = book.learn(word, q.pair, a)
    return book


def test_interpret_after_every_single_wrong_answer():
    samples = deck(200, "voltage").picks
    for lie in (None, *range(12)):
        book = build(lie=lie)
        t = book.topic("起伏")
        assert 6 in t.model.rules()
        if lie is None:
            assert t.model.n == 1
        restored = Comparisons.read(book.pack())
        for v in samples:
            y = restored.compare(["起伏"], v.pair)
            assert y["winner"] in (None, ANSWERS[range_vote(v.pair)])
            assert not y["physical_authority"]
        first = t.history[0]
        with pytest.raises(ValueError):
            book.learn("起伏", Pair(first.pair.right, first.pair.left), 1)


def test_no_examples_and_no_survivors_are_distinct_from_an_observed_tie():
    a = tuple(range(25))
    equal = Pair(a, a)
    first = Pair(a, tuple(reversed(a)))
    assert Comparisons().compare(["詞"], equal)["winner"] is None
    assert build().compare(["起伏"], first)["winner"] == "一樣"
    t = Topic()
    for k in (1, 2):
        pair = Pair(a, tuple(j + k for j in a))
        t = t.taught(pair, 1 if k == 1 else 2)
    # A third reply inconsistent with every previous reply leaves no feasible expression.
    t = t.taught(Pair(a, tuple(j + 3 for j in a)), 0)
    assert t.model.n == 0
    broken = Comparisons({"詞": t})
    assert broken.compare(["詞"], equal)["winner"] is None
    assert broken.undo("詞").topic("詞").model.n > 0


def test_per_hypothesis_update_and_composition():
    rng = np.random.default_rng(123)
    for _ in range(100):
        state = Belief()
        errors = np.zeros(64)
        for _ in range(8):
            a, b = rng.integers(-20, 20, (2, 25)).tolist()
            pair = Pair(card(a), card(b))
            assert sum(pair.votes) == ALL
            votes = pair.votes[int(rng.integers(3))]
            errors += np.array([1 - int(bool(votes & (1 << k))) for k in range(64)])
            state = state.update(votes)
            assert state.rules() == np.flatnonzero(errors <= 1).tolist()
    x, y, z = [Topic() for _ in range(3)]
    for q in deck(202, "arm").picks[:7]:

        def teach(old, goal, pick=q):
            return old.taught(
                pick.pair, next(j for j, v in enumerate(pick.pair.votes) if v & (1 << goal))
            )

        x, y, z = teach(x, 6), teach(y, 35), teach(z, 2)
    book = Comparisons(dict(a=x, b=y, c=z))
    for q in deck(203, "voltage").picks:
        expected = {
            next((a for a in options if a), 0)
            for options in itertools.product(*(t.model.alternatives(q.pair.votes) for t in (x, y, z)))
        }
        result = book.compare(["a", "b", "c"], q.pair)
        assert result["choices"] == [ANSWERS[n] for n in sorted(expected)]


def test_strict_names_and_bounds_and_restore():
    words = build()
    p = deck(200, "phone").picks[0].pair
    for term in ("", "./", "A B", "a" * 13, True, 5):
        with pytest.raises(ValueError):
            words.topic(term)
    for bad in ([1] * 7, [True] * 10, [3.0] * 10, [1000000001] * 10, [1] * 65):
        with pytest.raises(ValueError):
            card(bad)
    with pytest.raises(ValueError):
        Pair(tuple(range(10)), tuple(range(9)))
    with pytest.raises(ValueError):
        description(-1)
    with pytest.raises(ValueError):
        words.compare(["詞", "詞"], p)
    for bad in (b"oops", True, 4):
        payload = deepcopy(words.pack())
        payload["起伏"][0][2] = bad
        with pytest.raises(ValueError):
            Comparisons.read(payload)
    full = Comparisons()
    for k in range(MAX_TOPICS):
        full = full.learn(str(k), p, 0)
    with pytest.raises(ValueError):
        full.learn("more", p, 0)


def test_web_teaches_without_giving_away_program_and_retains_meaning_after_restart(tmp_path):
    root = tmp_path / "lab"
    initialize(root)
    with journal(root) as tape:
        lab = Lab(tape, 200)
        first = lab.apply(dict(action="compare", op="open"))
        msg = dict(action="compare", op="help", word="起伏", source="chest", sha256=first["sha256"])
        value = lab.apply(msg)
        for _ in range(16):
            q = value.get("question")
            if not q:
                break
            v = [r["values"] for r in q["channels"]]
            answer = dict(
                msg,
                op="teach",
                sha256=value["sha256"],
                identity=q["identity"],
                label=ANSWERS[range_vote(Pair(*v))],
            )
            with pytest.raises(ValueError):
                lab.apply(dict(answer, identity="FF"))
            value = lab.apply(answer)
            assert not value["physical_authority"]
            with pytest.raises(ValueError):
                lab.apply(answer)
        assert value["topic"]["survivors"] == 1 and value["topic"]["count"] == 10
        baseline = value["sha256"]
        assert lab.token is None
    with journal(root) as tape:
        lab = Lab(tape, 201)
        assert "最大最小差" in lab.reply("比較詞 起伏")["text"]
        assert lab.reply("比較詞")["kind"] == "comparison"
        for kind in sources(201):
            trial = lab.apply(dict(msg, sha256=baseline, source=kind, op="judge", i=0, j=1, after=""))
            pair = Pair(*[v["values"] for v in trial["pair"]["channels"]])
            assert trial["answer"]["winner"] == ANSWERS[range_vote(pair)]
        output = lab.reply("比較訊號 起伏 電路 1 2")
        assert not output["keys"] and not output["physical_authority"] and output["sha256"] == baseline
        assert lab.owner.current.digest == baseline
        after = lab.apply(dict(msg, sha256=baseline, op="undo"))
        assert after["topic"]["count"] == 9 and after["sha256"] != baseline
    with journal(root) as tape:
        assert Lab(tape, 200).mind.comparisons.topic("起伏").model.n == 2


def test_live_cli_uses_restored_meaning_without_motor_authority(tmp_path):
    root = tmp_path / "words"
    initialize(root)
    with journal(root) as tape:
        lab = Lab(tape, 200)
        lab.mind.comparisons = build()
        lab.mind.clock = 10
        receipt = tape.publish(10, lab.mind.pack()).digest
    messages = [
        dict(at_ns=i * 40_000_000, torso=[1 if i < 25 else i % 2 + 1, 0, 0], arm=[0, 1, 0], leg=[1, 0, 0])
        for i in range(50)
    ]
    messages.append({"ask": "比較 起伏"})
    app = subprocess.run(
        [
            sys.executable,
            "-m",
            "tfcd.live",
            str(tmp_path / "readings"),
            "--learn",
            "--read-words",
            str(root),
        ],
        input="".join(json.dumps(row) + "\n" for row in messages),
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=True,
        timeout=15,
    )
    answer = json.loads(app.stdout.splitlines()[-1])
    assert answer["winner"] == "右" and answer["source"] == receipt and not answer["physical_authority"]
    with journal(root) as tape:
        assert tape.current.digest == receipt
