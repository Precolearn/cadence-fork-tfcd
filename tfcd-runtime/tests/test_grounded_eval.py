"""Keep prediction independent from test labels, even for the baselines."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import grounded_eval as bench
import grounded_source as source

from tfcd.tiles import RIGHT, STEP, Sight, Tile


def test_predictions_exist_before_labels_and_are_invariant(tmp_path):
    move = bytes([STEP, STEP, RIGHT, STEP, STEP])
    train = [
        Sight((9, f, 4 + h), 0, 0, (Tile(14, 1, f, h), Tile(17, 1, 1 - f, h)))
        for f in range(2)
        for h in range(2)
    ]
    novel = train[0]._replace(words=(9, 4, 0))
    trainfile = tmp_path / "train.seen"
    trainfile.write_bytes(b"".join(source.frame(source.pack(v)) for v in train))
    (tmp_path / "train.demo").write_bytes(source.frame(move) * 4)
    (tmp_path / "future.seen").write_bytes(
        b"".join(source.frame(source.pack(v)) for v in (train[1], novel))
    )
    for alt in (False, True):
        folder = tmp_path / str(alt)
        folder.mkdir()
        learner = bench.train(tmp_path, folder, alt)
        row = bench.predict(tmp_path, folder, "future", learner, alt)
        assert row["count"] == 2 and not (tmp_path / "future.gold").exists()
    left = tmp_path / "False"
    assert (left / "future.xz").read_bytes() == (tmp_path / "True" / "future.xz").read_bytes()
    targets = tmp_path / "future.gold"
    targets.write_bytes(source.frame(bytes([14]) + move) * 2)
    report = bench.score(tmp_path, left, "future", row, 5)
    assert report["novel"] == report["duplicate"] == 1
    assert report["methods"]["compose"]["exact"] == 2
    assert report["methods"]["table"]["exact"] == 1
    targets.write_bytes(
        source.frame(bytes([14]) + move[:-1]) + source.frame(bytes([14]) + move + bytes([STEP]))
    )
    counts = bench.score(tmp_path, left, "future", row, 5)["methods"]["compose"]
    assert counts["earlier"] == counts["later"] == 1 and counts["exact"] == 0
    with pytest.raises(ValueError):
        bench.score(tmp_path, left, "future", dict(row, count=3), 5)
    with pytest.raises(ValueError):
        bench.score(tmp_path, left, "future", dict(row, data="changed"), 5)


def test_memo_uses_displacement_and_not_hidden_goal():
    v = Sight((7, 1, 3), 0, 0, (Tile(1, 1, 0, 0), Tile(2, 1, 1, 0)))
    baseline = {bench.command_key(v, 1): bytes([STEP])}
    judged = bench.Response(2, None, "force")
    assert bench.table_lookup(v, judged, baseline) == bench.Response(2, None, "not_stored")
    empty = bench.Response(None, None, "ambiguous")
    assert bench.table_lookup(v, empty, baseline) == empty
    assert bench.most_common({b"b": 2, b"a": 2}) == b"a"
