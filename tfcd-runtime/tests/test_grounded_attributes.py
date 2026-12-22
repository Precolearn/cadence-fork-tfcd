"""Keep observations and demonstrations separate in the independent replay."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import grounded_attributes as reader

ROOT = Path(__file__).resolve().parents[1]


def example():
    return dict(
        command="foo,baz",
        target_commands="walk",
        situation=dict(
            grid_size=6,
            agent_position={"row": 2, "column": 0},
            agent_direction=0,
            target_object={"position": {"row": 2, "column": 1}},
            placed_objects={
                "red": {
                    "position": {"row": 2, "column": 1},
                    "object": {"shape": "circle", "color": "blue", "size": "2"},
                }
            },
        ),
    )


def test_hidden_items_are_excluded():
    data = example()
    lex = {}
    seen = reader.expose(data, lex, True)
    del data["target_commands"]
    del data["situation"]["target_object"]
    data["meaning"] = "junk"
    assert seen[:-1] == reader.expose(data, lex, False) == [6, 12, 0, [137, 208], [[13, 2, 0, 3]]]
    with pytest.raises(ValueError):
        reader.read_view(seen)
    data["command"] = "unknown"
    assert reader.expose(data, lex, False)[3] == [255]


def test_independent_json_selection():
    row = example()
    row["ignore"] = 'hello"]}' * 20000
    original = {"meta": 123, "examples": {"train": [row, row], "extra": [], "dev": [{}]}}
    assert list(reader.records(io.StringIO(json.dumps(original)))) == [
        ("train", row),
        ("train", row),
        ("dev", {}),
    ]
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        list(reader.records(io.StringIO('{"examples":{"train":[{"oops"')))


def test_controls():
    r = reader.stats()
    reader.add(r, [[13, [3]], [13, [3]], None], example(), None)
    reader.add(r, [[13, [3]], [13, [3]], [None, []]], example(), "old")
    assert (r["normal"]["exact"], r["reverse"]["cell"], r["identical"]) == (2, 2, 2)
    assert r["lag"] == {"total": 1, "exact": 0, "declined": 1, "cell": 0}
    assert r["lag_different"] == 1


def test_predict_with_no_answers(tmp_path):
    for corpus in reader.grounded_source.SOURCE:
        home = tmp_path / "input" / corpus
        home.mkdir(parents=True)
        data = example()
        lex = {}
        train = json.dumps(reader.expose(data, lex, True)) + "\n"
        (home / "train.jsonl").write_text(train * 2, encoding="ascii")
        (home / "dev.jsonl").write_text(
            json.dumps(reader.expose(data, lex, False)) + "\n", encoding="ascii"
        )
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "tools/grounded_attributes.py"), "predict", str(tmp_path)],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        check=True,
    )
    for corpus in reader.grounded_source.SOURCE:
        row = json.loads((tmp_path / "output" / corpus / "dev.jsonl").read_bytes())
        assert row[0] == row[1] and row[2] is None
