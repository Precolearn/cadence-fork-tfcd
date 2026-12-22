"""A trainer must never receive gSCAN targets or semantic hints."""

import copy
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import grounded_source as source

from tfcd.tiles import (
    BACK,
    FORWARD,
    STEP,
    UNKNOWN,
    Sight,
    Tile,
    clearance,
    neighbor,
)


def sample():
    def obj(y, x, v):
        return dict(vector=v, position=dict(row=str(y), column=str(x)), object={"color": "misleading"})

    items = {"9": obj(2, 4, "10001001000"), "5": obj(0, 3, "00010010001")}
    return {
        "command": "a,b,c",
        "meaning": "fake",
        "situation": dict(
            grid_size=6,
            agent_position=dict(row=2, column=3),
            agent_direction=0,
            target_object=items["9"],
            placed_objects=items,
            carrying_object=None,
        ),
        "target_commands": "walk",
    }


def test_reject_answer_leakage():
    row = sample()
    new = copy.deepcopy(row)
    new.update(meaning="else", derivation=[], verb_in_command="wrong", manner="whatever")
    hints = new["situation"]
    hints.update(distance_to_target=0, direction_to_target=7, target_object=hints["placed_objects"]["5"])
    hints["placed_objects"] = {
        str(i): v for i, v in enumerate(reversed(list(hints["placed_objects"].values())))
    }
    lex = {}
    scene = source.observation(row, lex, True)
    assert scene == Sight((0, 1, 2), 15, 0, (Tile(3, 4, 2, 3), Tile(16, 1, 0, 0)))
    assert scene == source.observation(new, lex, False) == source.unpack(source.pack(scene))
    assert source.answer(row, True) == source.answer(new, True) == bytes([STEP])
    assert source.answer(row, False) != source.answer(new, False)
    new["target_commands"] = "walk,turn right"
    assert scene == source.observation(new, lex, False)
    assert source.observation(dict(new, command="d,c"), lex, False).words == (UNKNOWN, 2)
    assert len(lex) == 3


def test_skip_without_reading_held(tmp_path):
    row = sample()
    data = json.dumps(
        {
            "examples": {
                "train": [row, row],
                "secret": [{"unreadable": 1}],
                "dev": [dict(row, command="new,a")],
            }
        },
        indent=4,
    ).encode()
    groups, words = source.stream(
        io.BytesIO(data.replace(b'"unreadable"', b"not_valid_json")), tmp_path, True
    )
    assert set(groups) == {"train", "dev"}
    assert groups["train"]["count"] == len(list(source.lessons(tmp_path))) == 2
    assert words == ["a", "b", "c"]
    assert next(source.sights(tmp_path, "dev")).words == (UNKNOWN, 0)
    assert not list(tmp_path.glob("secret.*")) and not (tmp_path / "train.gold").exists()


def test_visible_constraints_and_reject_short_rows(tmp_path):
    scene = source.observation(sample(), {}, True)
    assert clearance(scene, 16, 0, FORWARD) == 1 and clearance(scene, 16, 0, BACK) == 4
    assert neighbor(5, 0) is None and neighbor(6, 2) is None
    scene = scene._replace(tiles=(*scene.tiles, Tile(13, 1, 2, 1)))
    assert clearance(scene, 16, 0, BACK) == 2
    with pytest.raises(ValueError):
        scene._replace(tiles=scene.tiles * 2).check()
    path = tmp_path / "bad"
    path.write_bytes(b"\x03XY")
    with pytest.raises(ValueError):
        next(source.frames(path))


def test_long_grid_keeps_the_second_half_and_long_rows(tmp_path):
    obj = sample()
    obj["situation"]["grid_size"] = 12
    obj["situation"]["placed_objects"]["9"]["position"] = dict(row=11, column=11)
    scene = source.observation(obj, {}, True)
    assert scene.side == 12 and scene.origin == 27 and scene.tiles[-1].cell == 143
    assert source.answer(obj, False) == bytes([143, STEP])
    assert source.unpack(source.pack(scene)) == scene
    assert neighbor(11, 0, 12) is None and neighbor(11, 1, 12) == 23
    assert neighbor(5, 0, 12) == 6 and neighbor(143, 1, 12) is None
    path = tmp_path / "long"
    path.write_bytes(source.frame(bytes([STEP]) * 270))
    assert len(next(source.frames(path))) == 270


def test_ignores_empty_group_but_preserves_following_rows(tmp_path):
    row = sample()
    data = json.dumps({"examples": {"train": [row], "empty": [], "dev": [row]}}, indent=4).encode()
    groups, _ = source.stream(io.BytesIO(data), tmp_path, False)
    assert list(groups) == ["train", "dev"]
    assert next(source.frames(tmp_path / "dev.gold")) == bytes([16, STEP])
