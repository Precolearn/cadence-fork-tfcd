"""Supervised generations with frozen, non-actuating observation between publications."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TextIO

import numpy as np

from .activity import PROFILES as SITES
from .activity import features, samples
from .certificates import Array
from .dormant import PROFILES, Circuit
from .journal import Record, initialize, journal
from .lineage import Batch, Lineage, publish
from .time_grid import ClockGrid

WRIST = (
    "走路",
    "慢跑",
    "樓梯",
    "坐姿",
    "站姿",
    "打字",
    "刷牙",
    "喝湯",
    "吃洋芋片",
    "吃義大利麵",
    "用杯子喝水",
    "吃三明治",
    "踢足球",
    "接網球",
    "運籃球",
    "寫字",
    "拍手",
    "摺衣服",
)
NAMES = {**SITES, "watch": WRIST, "watch-time": WRIST}
MAX_TEACH = 24000
MAX_LINE = 32768


def parse(stream: TextIO, profile: str) -> tuple[Batch, Batch]:
    labels = NAMES[profile]
    rows: list[list[tuple[Array, int, int]]] = [[], []]
    last: tuple[int, int, int] | None = None
    clock = ClockGrid()
    fields = {"use", "group", "label", "g"}
    if profile == "watch-time":
        fields.add("stamp_ns")
    while line := stream.readline(MAX_LINE + 1):
        if len(line) > MAX_LINE:
            raise ValueError("oversized row")
        record = json.loads(line)
        if not isinstance(record, dict) or set(record) != fields:
            raise ValueError("wrong teaching fields")
        source = record["group"]
        role = ("fit", "review").index(record["use"])
        label = labels.index(record["label"])
        values = record["g"]
        if profile == "watch-time":
            if (
                type(source) is not int
                or not 0 <= source < 2**32
                or not isinstance(values, list)
                or len(values) != 3
                or any(type(q) not in (float, int) for q in values)
            ):
                raise ValueError("invalid timed training row")
            key = role, source, label
            if key != last:
                clock = ClockGrid()
                last = key
            event = clock.push(np.asarray(values, dtype=np.float64), record["stamp_ns"])
            if event:
                if len(rows[role]) >= MAX_TEACH:
                    raise ValueError("too many examples")
                rows[role].append((features(event.frame), label, source))
            continue
        if (
            type(source) is not int
            or not 0 <= source < 2**32
            or not isinstance(values, list)
            or len(values) != 128
            or len(rows[role]) >= MAX_TEACH
            or any(
                not isinstance(v, list) or len(v) != 3 or any(type(q) not in (float, int) for q in v)
                for v in values
            )
        ):
            raise ValueError("bad window or too many examples")
        rows[role].append((features(np.asarray(values, dtype=np.float64)), label, source))

    def unpack(items: list[tuple[Array, int, int]]) -> Batch:
        if not items:
            raise ValueError("need independent fit and review examples")
        x, y, who = zip(*items, strict=True)
        batch = Batch(np.stack(x), np.array(y), np.array(who))
        batch.check(profile)
        return batch

    return unpack(rows[0]), unpack(rows[1])


def _loaded(record: Record, profile: str) -> Lineage:
    memory = Lineage.load(record, profile)
    if memory is None:
        raise ValueError("no completed training")
    return memory


def info(record: Record, profile: str) -> dict[str, object]:
    memory = _loaded(record, profile)
    current = memory.current
    return dict(
        profile=profile,
        classes=list(NAMES[profile]),
        generation=record.generation,
        sha256=record.digest,
        bytes=len(record.encode()),
        active=current.model.slots,
        rewind=memory.previous is not None,
        groups=len(memory.sources),
        kept_for_fit=sum(map(len, current.practice)),
        kept_for_review=sum(map(len, current.review)),
        physical_authority=False,
    )


class Follower:
    """If publication is in progress, report the use of the previously verified version."""

    def __init__(self, root: Path, profile: str):
        self.root = root
        self.profile = profile
        with journal(root) as owner:
            self.record = owner.current
            self.model = _loaded(self.record, profile).current.model

    def refresh(self) -> tuple[bool, int]:
        try:
            with journal(self.root, min_generation=self.record.generation) as owner:
                latest = owner.current
        except BlockingIOError:
            return True, 0
        skipped = latest.generation - self.record.generation - 1
        if skipped < 0:
            if self.record != latest:
                raise ValueError("same generation replaced")
            return False, 0
        if skipped == 0 and latest.parent != bytes.fromhex(self.record.digest):
            raise ValueError("replaced branch")
        current = _loaded(latest, self.profile).current.model
        self.record, self.model = latest, current
        return False, skipped

    def observe(self, source: Iterable[tuple[Array, int]]) -> Iterator[dict[str, object]]:
        if self.profile == "watch-time":
            grid = ClockGrid()
            for point, when in source:
                event = grid.push(point, when)
                if event is None:
                    continue
                busy, skipped = self.refresh()
                yield dict(
                    stamp_ns=event.available_ns,
                    window_end_ns=event.stop_ns,
                    stream=event.stream,
                    generation=self.record.generation,
                    sha256=self.record.digest,
                    writer_busy=busy,
                    skipped=skipped,
                    activity=classify(self.model, event.frame),
                    physical_authority=False,
                )
            return
        values = np.zeros((128, 3))
        last = -1
        n = stream = 0
        period = 50_000_000 if self.profile == "watch" else 20_000_000
        for v, stamp in source:
            a = np.asarray(v, dtype=np.float64)
            if (
                a.shape != (3,)
                or not np.all(np.abs(a) <= 16)
                or type(stamp) is not int
                or not last < stamp < 2**63
            ):
                raise ValueError("bad sensor row")
            if last >= 0 and abs(stamp - last - period) > period // 4:
                n = 0
                stream += 1
            last = stamp
            values[n] = a
            n += 1
            if n == 128:
                n = 0
                busy, skipped = self.refresh()
                yield dict(
                    stamp_ns=stamp,
                    stream=stream,
                    generation=self.record.generation,
                    sha256=self.record.digest,
                    writer_busy=busy,
                    skipped=skipped,
                    activity=classify(self.model, values),
                    physical_authority=False,
                )


def classify(model: Circuit, raw: Array) -> str:
    scores = model.scores(features(raw)[None, :])
    return NAMES[model.profile][int(scores[0].argmax())]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path)
    p.add_argument("action", choices=("teach", "status", "observe", "rewind", "classes"))
    p.add_argument("--profile", choices=PROFILES, required=True)
    p.add_argument(
        "--protect",
        action="store_true",
        help="revise a previously trained readout while guarding old examples",
    )
    args = p.parse_args()
    if args.protect and args.action != "teach":
        p.error("--protect requires teach")

    def emit(value: dict[str, object]) -> None:
        print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)

    if args.action == "classes":
        emit(dict(classes=NAMES[args.profile], profile=args.profile, physical_authority=False))
        return 0
    if args.action == "observe":
        for event in Follower(args.store, args.profile).observe(samples()):
            emit(event)
        return 0
    batches = None
    if args.action == "teach":
        batches = parse(sys.stdin, args.profile)
        if not args.store.exists():
            if args.protect:
                raise ValueError("need an existing model")
            args.store.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            initialize(args.store)
    with journal(args.store) as owner:
        summary = {}
        if batches:
            if args.protect:
                from .protected import publish_protected

                summary = publish_protected(owner, args.profile, *batches).summary()
            else:
                summary = publish(owner, args.profile, *batches).summary()
        elif args.action == "rewind":
            older = _loaded(owner.current, args.profile).rollback()
            owner.publish(older.clock, older.pack())
        emit({**info(owner.current, args.profile), "learning": summary})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
