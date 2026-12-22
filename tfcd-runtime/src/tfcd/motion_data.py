"""Small derivative files of public acceleration recordings. See licenses/NOTICE.txt."""

from __future__ import annotations

import hashlib
import json
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from .landmarks import Anchors
from .movement import WIDTH, Code, checked
from .scout import Teacher

FILES = {
    "motion.json": "32c1cf57aa6d06587b90691414a4e1e3aaa8123d37981d1348744b9cd45bfa61",
    "motion.bin": "3f0c0c30fe128a85a628e58a89d43e4f65de1d351eb7b323356665775906617b",
}
DURATIONS = (3225, 2611, 2442)
CAPTIONS = (
    "",
    "站立",
    "坐姿",
    "躺臥",
    "步行",
    "爬樓梯",
    "彎腰",
    "抬臂",
    "蹲起",
    "騎自行車",
    "慢跑",
    "跑步",
    "前後跳",
)


def load(name: str) -> bytes:
    expected = FILES[name]
    data = (Path(__file__).with_name("data") / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("motion dataset changed")
    return data


@lru_cache(maxsize=1)
def foundation() -> Teacher:
    value = json.loads(load("motion.json"))
    if value["schema"] != "tfcd.motion.init.v1":
        raise ValueError("unknown transfer bank")
    references = Anchors(tuple(value["names"]), tuple(tuple(x) for x in value["points"]))
    return Teacher(tuple((k, tuple(row)) for k, row in value["prior"]), references)


@lru_cache(maxsize=1)
def development() -> tuple[tuple[Code, str | None], ...]:
    d = zlib.decompress(load("motion.bin"))
    values = np.frombuffer(d, dtype="<i4").reshape(sum(DURATIONS), WIDTH + 1)
    if np.any((values[:, -1] < -1) | (values[:, -1] >= len(CAPTIONS))):
        raise ValueError("bad demo class")
    return tuple(
        (checked(tuple(row[:-1])), CAPTIONS[row[-1]] if row[-1] > 0 else None) for row in values.tolist()
    )


def prompt(person: int, second: int) -> tuple[Code, str | None]:
    if (
        type(person) is not int
        or not 1 <= person <= len(DURATIONS)
        or type(second) is not int
        or not 0 <= second < DURATIONS[person - 1]
    ):
        raise ValueError("unknown lesson segment")
    return development()[sum(DURATIONS[: person - 1]) + second]
