import json
import subprocess
import sys

import numpy as np
import pytest

from tfcd.delta import Delta
from tfcd.journal import initialize, journal
from tfcd.live import Live
from tfcd.pulse import Memory, Search


def feed(reader, offset):
    for i in range(offset, offset + 1250):
        msg = reader.accept(dict(at_ns=i * 40_000_000, torso=[8, 0, 0], arm=[0, 8, 0], leg=[0, 0, 8]))
    return msg["question"]["token"]


@pytest.mark.parametrize("tie", [True, False])
def test_reindexing_including_evicted_witnesses_preserves_every_search(tie):
    book = Memory()
    rng = np.random.default_rng(31823)
    previous = None
    saved = None
    for i in range(84):
        frames = np.zeros((125, 3, 3)) if tie else rng.normal(0, 12, (125, 3, 3))
        word = ("上", "下", "左", "右", "中")[i % 5]
        book.teach(word, frames)
        current = Delta(book, previous, word if previous else None)
        reference = Search(book)
        current.crosscheck()
        assert current.full_pairs == reference.setup_pairs
        assert current.setup_pairs <= current.full_pairs and current.size == reference.size
        assert 5 <= current.dirty <= current.size
        if i == 0:
            saved = current
            assert not current.setup_pairs
        else:
            assert previous.lessons == i
            previous.crosscheck()
        for v in (
            book.clips[word][0],
            book.clips[word][-1],
            np.zeros(36, np.int16),
            rng.integers(-1280, 1281, size=36, dtype=np.int16),
        ):
            for hint in range(-1, len(book.book.names)):
                assert current.find(v, hint) == reference.find(v, hint)
        previous = current
    assert saved.size == 5 and saved.lessons == 1
    saved.crosscheck()
    assert current.setup_pairs < current.full_pairs


def test_changed_older_example_or_incorrect_transition_is_refused():
    m = Memory()
    x = np.zeros((125, 3, 3))
    m.teach("坐", x)
    first = Delta(m)
    with pytest.raises(ValueError):
        Delta(m, first, "坐")
    with pytest.raises(ValueError):
        Delta(m, None, "坐")
    m.teach("站", x)
    with pytest.raises(ValueError):
        Delta(m, first, "坐")
    with pytest.raises(ValueError):
        Delta(m, first, "跑")
    m.clips["坐"][0, 1] += 1
    with pytest.raises(ValueError, match="incompatible"):
        Delta(m, first, "站")
    m.teach("站", x)
    with pytest.raises(ValueError):
        Delta(m, first, "站")
    first.crosscheck()


def test_incremental_failure_has_no_in_memory_publication_and_reopens(tmp_path, monkeypatch):
    state = tmp_path / "edits"
    initialize(state)
    with journal(state) as owner:
        reader = Live(owner, learn=True, incremental=True)
        reader.accept(dict(answer=feed(reader, 0), word="原地"))
        old = reader.search
        receipt = owner.current
        token = feed(reader, 1250)

        def reject(*args):
            raise OSError("no space")

        monkeypatch.setattr(type(owner), "publish", reject)
        with pytest.raises(OSError):
            reader.accept(dict(answer=token, word="跳高"))
        assert reader.search is old and owner.current == receipt
        assert reader.memory.book.names == ("原地",)
        old.crosscheck()
        with pytest.raises(RuntimeError):
            reader.accept(dict(answer=token, word="跳高"))
    with journal(state) as owner:
        resumed = Live(owner, incremental=True)
        assert resumed.search.names == ("原地",)
        assert resumed.digest == Live(owner).digest == receipt.digest
        resumed.search.crosscheck()
    args = [sys.executable, "-m", "tfcd.live", str(state), "--incremental", "--notices", "cautious"]
    result = subprocess.run(
        args,
        capture_output=True,
        input='{"ask":"記得什麼"}\n{"ask":"最近通知"}\n',
        check=True,
        timeout=15,
        encoding="utf-8",
    )
    words, notices = map(json.loads, result.stdout.splitlines())
    assert "原地" in words["text"] and not notices["physical_authority"]
