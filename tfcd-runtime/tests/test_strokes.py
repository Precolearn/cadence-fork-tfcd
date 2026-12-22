import copy
import json

import numpy as np
import pytest

from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.strokes import StrokeBook, normalize

RIGHT = [[0, 0], [10, 0], [10, 0], [100, 0]]
LEFT = [[100, 0], [1, 0], [0, 0]]
CORNER = [[0, 0], [100, 0], [100, 100]]


def test_centers_have_order_capacity_and_a_rejection_region():
    b = StrokeBook()
    assert b.match(RIGHT) is None
    allowed = {"右", "上"}
    with pytest.raises(ValueError):
        b.teach("跳", RIGHT, allowed)
    assert b.teach("右", RIGHT, allowed) == "created"
    assert b.teach("右", [[16, 40], [22, 40], [216, 40]], allowed) == "updated"
    assert b.match(RIGHT).word == "右" and not b.match(LEFT).word
    b.teach("上", RIGHT, allowed)
    assert b.match(RIGHT).gap == 0 and b.match(RIGHT).word is None
    for line in [LEFT, [[0, 100], [0, 0]], [[0, 0], [0, 100]]]:
        assert b.teach("右", line, allowed) == "created"
    data = b.pack()
    assert b.teach("右", [[0, 0], [100, 100]], allowed) == "outlier"
    assert b.pack() == data == StrokeBook.read(data, allowed).pack()
    broken = copy.deepcopy(data)
    broken["右"][0][1][3] = 726
    with pytest.raises(ValueError):
        StrokeBook.read(broken, allowed)
    words = {f"w{n}" for n in range(17)}
    c = StrokeBook()
    for name in sorted(words)[:16]:
        assert c.teach(name, RIGHT, words) == "created"
    assert c.teach(sorted(words)[-1], RIGHT, words) == "full"


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [[0, 0]],
        [[0, 0], [4, 4]],
        [[0, 0], [100, True]],
        [[0, 0], [0, 4097]],
        [[1, 1]] * 257,
        [[1, 1], [2.0, 8]],
        [[0, 1], [3, 1]] * 10,
    ],
)
def test_bad_shapes(bad):
    with pytest.raises(ValueError):
        normalize(bad)


def test_same_line_independent_of_position_rate_and_scale():
    np.testing.assert_array_equal(
        normalize(CORNER), normalize([[2, 5], [2, 5], [22, 5], [42, 5], [42, 45]])
    )
    assert not np.array_equal(normalize(LEFT), normalize(RIGHT))


def test_ink_is_tied_to_a_real_demonstration_and_cannot_authorize_a_walk(tmp_path):
    root = tmp_path / "agent"
    initialize(root)
    with journal(root) as j:
        agent = Lab(j, 200)
        agent.train("track")
        assert json.loads(j.current.data)["schema"] == 2
        answer = agent.reply("如果 右 上")
        assert agent.walk(answer["trial"], "轉角")["kind"] == "walk"
        credit = agent.mind.trial_budget
        req = dict(action="stroke", line=CORNER, teach="轉角", sha256=j.current.digest)
        before = j.current
        result = agent.apply(req)["answer"]
        assert agent.mind.trial_budget == credit and j.current.reserved == before.reserved
        assert j.current.tick == before.tick + 1 and result["word"] == "轉角"
        with pytest.raises(ValueError):
            agent.apply(req)
        with pytest.raises(ValueError):
            agent.apply(dict(req, sha256=j.current.digest, teach="不存在"))
        assert json.loads(j.current.data)["schema"] == 3
        assert Mind.recover(j).pack() == j.current.data
    with journal(root) as j:
        agent = Lab(j, 200)
        assert not agent.mind.ready("track")
        agent.train("gear", reverse=True)
        trial = agent.reply("如果 右")["trial"]
        row = j.current
        req.update(teach="", sha256=row.digest)
        r = agent.apply(req)["answer"]
        assert r["word"] == "轉角" and r["simulator_checked"] and not r["physical_authority"]
        assert "trial" not in r and agent.token is None and j.current == row
        assert len(r["keys"]) == 2 and r["path"][0] == agent.mind.position["gear"]
        with pytest.raises(ValueError):
            agent.walk(trial, "")
        assert agent.mind.trial_budget == 16
        for field in ["command", "trial", "physical_authority"]:
            with pytest.raises(ValueError):
                agent.apply({**req, field: True})
