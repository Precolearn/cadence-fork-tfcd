"""Allow a tentative motion name to be withheld. No held-out labels or user IDs here."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .movement import WIDTH, checked
from .scout import Choice, Reader, combine, coordinates

MIN_VOTES = 6
REACH = 100
REASONS = {
    "no_vote": "還沒有唯一的最高票。",
    "split": "最高票未達六票。",
    "unseen": "還沒有親自學過這個名稱。",
    "alone": "記憶裡還沒有不同名稱可比較。",
    "remote": "同名示範離這次觀測太遠。",
    "close": "另一個名稱的示範也很接近。",
    "supported": "票數、同名距離和異名差距都過關。",
}


class Support(NamedTuple):
    nearest: int | None
    rival: int | None
    lesson: int | None
    reason: str

    @property
    def accepts(self) -> bool:
        return self.reason == "supported"


def verdict(item: Choice, same: int | None, other: int | None) -> str:
    if item.outcome.label is None:
        return "no_vote"
    if item.outcome.certain < MIN_VOTES:
        return "split"
    if same is None:
        return "unseen"
    if other is None:
        return "alone"
    if same >= REACH:
        return "remote"
    if 5 * same >= 4 * other:
        return "close"
    return "supported"


class Witnesses:
    """A fixed index per reader. Prior-device examples may challenge but never vouch."""

    def __init__(self, reader: Reader) -> None:
        self.reader = reader
        pairs = combine(reader.teacher.donors, reader.lessons)
        names = reader.forest.words
        self._start = len(pairs) - len(reader.lessons)
        self._keys = np.asarray([names.index(w) for w, _ in pairs], dtype=np.int32)
        self._points = np.asarray([coordinates(c) for _, c in pairs], dtype=np.int32).reshape(-1, WIDTH)
        self._keys.flags.writeable = self._points.flags.writeable = False

    def inspect(self, item: Choice) -> Support:
        code = checked(item.code)
        if item.outcome != self.reader.forest.vote(code):
            raise ValueError("unmatched motion votes")
        word = item.outcome.label
        if word is None:
            return Support(None, None, None, "no_vote")
        key = self.reader.forest.words.index(word)
        mask = self._keys == key
        local = np.flatnonzero(mask[self._start :])
        query = np.asarray(coordinates(code), dtype=np.int32)
        distances = np.abs(self._points - query).sum(axis=1)
        closest = None
        same = None
        if local.size:
            local_distances = distances[self._start + local]
            at = int(local_distances.argmin())
            closest = int(local[at])
            same = int(local_distances[at])
        others = distances[~mask]
        rival = int(others.min()) if others.size else None
        return Support(same, rival, closest, verdict(item, same, rival))

    def observe(self, measurements: tuple[int, ...], at_ns: int) -> tuple[Choice, Support]:
        item = self.reader.observe(measurements, at_ns)
        return item, self.inspect(item)


class Repetition:
    """Consecutive corroboration for reminders. Reset after a gap, revision or veto."""

    def __init__(self) -> None:
        self.last: str | None = None
        self.streak = 0

    def clear(self) -> None:
        self.last = None
        self.streak = 0

    def next(self, word: str | None) -> str | None:
        if word is None:
            self.clear()
            return None
        self.streak = self.streak + 1 if self.last == word else 1
        self.last = word
        return word if self.streak >= 2 else None
