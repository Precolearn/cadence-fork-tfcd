"""A local, read-only sensor stream. Learn only from an explicit response to a live query."""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import sys
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from .background import Background
from .certificates import Array
from .field import BATCH, CHANNELS, DIM, MAX_DISTANCE, MIN_GAP, Lexicon, agreement, encode, read_frame
from .grounding import ASSETS, LENGTH, SENSORS, describe
from .ingest import queued_lines
from .journal import Journal, initialize, journal
from .response import Listener
from .watch import Watch

EXAMPLE = "b0c24052bf04e649052be84517438592c3fff50608299f2e0c024c5f80720785"
WORDS = ("坐著", "右側躺", "上樓梯", "跑步機跑步", "划船機", "跳躍")
DEMO_STEPS = 18


def classroom(lessons: int) -> tuple[Lexicon, Array, list[dict[str, Any]], dict[str, Any] | None]:
    """An independent classroom example. No supplied signal or stored user data is involved."""
    if type(lessons) is not int or not 0 <= lessons <= DEMO_STEPS:
        raise ValueError("expected 0-18 questions")
    raw = (ASSETS / "field.bin").read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXAMPLE:
        raise ValueError("changed class excerpts")
    x = np.frombuffer(raw, dtype="<f4").reshape(6, 60, 3, DIM).astype(np.float64)
    train = x[:, :30].reshape(-1, 3, DIM)
    ids = np.random.default_rng(200).permutation(len(train)).reshape(-1, BATCH)
    book = Lexicon()
    history = []
    next_question = None
    for i, keys in enumerate(ids):
        batch = train[keys]
        choice = book.select(batch[:, 0])
        j = choice.index
        guess = book.guess("torso", batch[j, 0])
        summary: dict[str, Any] = dict(
            round=i + 1,
            index=j + 1,
            guess=guess.word,
            nearest=guess.nearest,
            distance=guess.distance,
            gain=choice.gain,
        )
        if i == lessons:
            next_question = summary
            break
        label = WORDS[int(keys[j]) // 30]
        summary.update(word=label, change=book.teach(label, batch[j]))
        book = Lexicon.restore(book.pack())
        history.append(summary)
    return book, x, history, next_question


def replay(lessons: int) -> dict[str, Any]:
    book, x, history, next_question = classroom(lessons)
    checks = []
    if lessons:
        truth = np.repeat(WORDS, 30)
        votes: dict[str, list[str | None]] = {}
        for j, k in enumerate(CHANNELS):
            indices, d, gap = book.rank(k, x[:, 30:, j].reshape(-1, DIM))
            names = np.array(book.names)[indices]
            correct = names == truth
            keep = (d <= MAX_DISTANCE) & (gap >= MIN_GAP)
            votes[k] = [str(w) if ok else None for w, ok in zip(names, keep, strict=True)]
            checks.append(
                dict(
                    sensor=SENSORS[k],
                    n=len(truth),
                    correct=int(correct.sum()),
                    accepted=int((correct & keep).sum()),
                    wrong=int((~correct & keep).sum()),
                    refused=int((~keep).sum()),
                )
            )
        combined = [
            agreement(a, b, c) for a, b, c in zip(votes["torso"], votes["leg"], votes["arm"], strict=True)
        ]
        right = sum(1 for name, target in zip(combined, truth, strict=True) if name == target)
        refusals = combined.count(None)
        checks.append(
            dict(
                sensor="兩票同意",
                n=len(truth),
                correct=right,
                accepted=right,
                wrong=len(truth) - right - refusals,
                refused=refusals,
            )
        )
    return dict(
        lessons=lessons,
        seen=BATCH * lessons,
        slots=book.slots,
        words=list(book.names),
        history=history,
        upcoming=next_question,
        tests=checks,
        bytes=len(book.pack()),
        sha256=hashlib.sha256(book.pack()).hexdigest(),
        physical_authority=False,
    )


def paired_clips(index: int) -> tuple[list[dict[str, Any]], str]:
    """A fixed pair from the held-out half. The reference name goes only to the display."""
    if type(index) is not int or not 0 <= index < 6:
        raise ValueError("example index")
    book, x, _, _ = classroom(DEMO_STEPS)
    code = (5, 0, 1, 2, 3, 4)[index]
    memory = hashlib.sha256(book.pack()).hexdigest()
    events = []
    for t, row in enumerate(x[code, 30:32], start=1):
        a, b, c = [book.guess(k, item).word for k, item in zip(CHANNELS, row, strict=True)]
        events.append(dict(event="observation", clip=t, agreement=agreement(a, c, b), sha256=memory))
    return events, WORDS[code]


class FieldStream:
    """125 frames per clip. Late responses cannot silently name a different observation."""

    def __init__(
        self,
        owner: Journal,
        *,
        triple: bool = False,
        deferred: bool = False,
        confirm: Callable[[int, str | None, str], bool] | None = None,
    ):
        if deferred and not triple:
            raise ValueError("arm deferral requires three sites")
        self.confirm = confirm
        self.deferred = deferred
        self.saved: dict[int, Array] = {}
        self.owner = owner
        self.channels = CHANNELS if triple else CHANNELS[:1]
        current = owner.current
        self.book = Lexicon.restore(current.data) if current.data else Lexicon(self.channels)
        if current.reserved or self.book.channels != self.channels or current.tick != self.book.lessons:
            raise ValueError("incompatible sensor memory")
        self.buffer = np.empty((LENGTH, len(self.channels), 3))
        self.previous = -1
        self.filled = 0
        self.frames = 0
        self.pending: tuple[str, int, Array] | None = None
        self.block: list[Array] = []
        self.last: dict[str, Any] | None = None
        self.failed = False

    def accept(self, sample: dict[str, Any]) -> dict[str, Any] | None:
        if self.failed:
            raise RuntimeError("reopen after commit error")
        if not isinstance(sample, dict):
            raise ValueError("expected an object")
        if set(sample) == {"answer", "word"}:
            return self._learn(sample["answer"], sample["word"])
        if set(sample) == {"ask"}:
            return self._reply(sample["ask"])
        ns, vectors, gap = read_frame(sample, self.channels, self.previous)
        if gap:
            self.filled = 0
            self.block = []
            self.saved.clear()
            self.pending = None
        self.previous = ns
        self.buffer[self.filled] = vectors
        self.filled += 1
        if self.filled != LENGTH:
            return {"event": "gap", "at_ns": ns} if gap else None
        self.filled = 0
        self.frames += 1
        x = np.zeros((len(self.channels), DIM))
        result: dict[str, Any] = dict(
            event="observation",
            clip=self.frames,
            at_ns=ns,
            sha256=self.owner.current.digest,
            observations={},
        )
        readings: dict[str, str | None] = {}
        for k in ("torso", "leg", "arm") if self.deferred else self.channels:
            if (
                k == "arm"
                and self.deferred
                and readings["torso"] == readings["leg"]
                and not (self.confirm and self.confirm(self.frames, readings["torso"], result["sha256"]))
            ):
                # Keep this one raw site only until the question is chosen.
                self.saved[len(self.block)] = self.buffer[:, 1, :].copy()
                continue
            i = self.channels.index(k)
            x[i] = encode(describe(self.buffer[:, i, :], native=True))
            guess = self.book.guess(k, x[i])
            readings[k] = guess.word
            result["observations"][k] = dict(**asdict(guess), word=guess.word)
        self.block.append(x)
        result["feature_calls"] = len(readings)
        if len(self.channels) == 3:
            result["agreement"] = agreement(readings["torso"], readings["leg"], readings.get("arm"))
            result["deferred"] = "arm" not in readings
        if len(self.block) == BATCH:
            choice = self.book.select(np.stack(self.block)[:, 0])
            if choice.index in self.saved:
                self.block[choice.index][1] = encode(describe(self.saved[choice.index], native=True))
                result["feature_calls"] += 1
                result["completed_arm_for_question"] = True
            self.saved.clear()
            clip = self.frames - BATCH + choice.index + 1
            key = secrets.token_hex(16)
            self.pending = (key, clip, self.block[choice.index])
            self.block = []
            result["question"] = dict(
                clip=clip, token=key, gain=choice.gain, text=f"第 {clip} 段的動作叫什麼？"
            )
        self.last = result
        return result

    def _learn(self, key: str, word: str) -> dict[str, Any]:
        p = self.pending
        if p is None or not isinstance(key, str) or key != p[0]:
            raise ValueError("expired or unknown question")
        operation = self.book.teach(word, p[2])
        self.failed = True
        record = self.owner.publish(self.book.lessons, self.book.pack())
        self.pending = None
        self.failed = False
        return dict(
            event="taught",
            clip=p[1],
            word=word,
            operation=operation,
            lessons=self.book.lessons,
            slots=self.book.slots,
            sha256=record.digest,
        )

    def _reply(self, q: str) -> dict[str, Any]:
        if not isinstance(q, str) or len(q) > 80:
            raise ValueError("invalid question")
        q = q.strip().rstrip("?？")
        if q in ("學會哪些詞", "你學會了什麼"):
            text = "、".join(self.book.names) or "還沒收到示範。"
        elif q == "為什麼問":
            text = (
                f"在這十段中，補上第 {self.pending[1]} 段的軀幹範例，最能補足其他片段和舊記憶的差異。"
                if self.pending
                else "目前沒有待答的問題。"
            )
        elif q == "上次動作":
            if self.last is None:
                text = "這次啟動後還沒有收到完整片段。"
            else:
                parts = [
                    SENSORS[k] + "推測" + (v["word"] or "不確定")
                    for k, v in self.last["observations"].items()
                ]
                text = f"這次第 {self.frames} 段，" + "，".join(parts) + "。"
                if "agreement" in self.last:
                    text += (
                        "至少兩處同意的答案是「" + (self.last["agreement"] or "無法判定") + "」。"
                        if self.last["agreement"]
                        else "沒有兩處同意的名稱。"
                    )
                    if self.last["deferred"]:
                        text += "這一段的判斷不用右臂投票。"
        elif q.startswith("回想 ") and q[3:] in self.book.groups:
            group = self.book.groups[q[3:]]
            text = f"「{q[3:]}」教過 {sum(p.count for p in group)} 次，保留 {len(group)} 個原型。"
        else:
            text = "可以問「學會哪些詞」、「回想 詞名」、「為什麼問」或「上次動作」。"
        return dict(
            event="reply",
            text=text,
            lessons=self.book.lessons,
            sha256=self.owner.current.digest,
            observed_sha256=self.last["sha256"] if self.last and q == "上次動作" else None,
        )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--store", type=Path)
    mode.add_argument("--demo", metavar="LESSONS", type=int)
    p.add_argument(
        "--queued",
        action="store_true",
        help="read paced input during learning and storage, stop on overflow",
    )
    p.add_argument(
        "--triple",
        action="store_true",
        help="one synchronized torso, arm and leg triple per site at 25 Hz",
    )
    p.add_argument(
        "--defer-arm",
        action="store_true",
        help="skip arm extraction when two earlier votes already decide",
    )
    p.add_argument(
        "--respond-in", type=Path, help="existing lab store with named simulated paths, not a device"
    )
    p.add_argument("--max-cycles", type=int, default=16, help="maximum responses this session (1-128)")
    p.add_argument(
        "--background",
        action="store_true",
        help="process watch responses on a separate bounded simulator thread",
    )
    p.add_argument(
        "--watch",
        action="store_true",
        help="check for changes each second using an existing three-site memory, no teaching",
    )
    p.add_argument(
        "--confirm-all",
        action="store_true",
        help="require all three sites to agree on the actual wake window",
    )
    p.add_argument(
        "--allow-setup",
        action="store_true",
        help="allow additional simulated steps to a feasible start within the same budget",
    )
    p.add_argument(
        "--lab-seed",
        type=int,
        choices=range(200, 220),
        default=200,
        help="use the same seed as the simulator",
    )
    opts = p.parse_args()
    if opts.queued and opts.demo is not None:
        p.error("--queued requires --store")
    if opts.background and not (opts.respond_in and opts.watch):
        p.error("--background requires --respond-in and --watch")
    if opts.watch and (not opts.store or not opts.triple or opts.defer_arm or opts.confirm_all):
        p.error("--watch requires --store and --triple without --defer-arm or --confirm-all")
    if opts.confirm_all and not opts.respond_in:
        p.error("--confirm-all requires --respond-in")
    if opts.allow_setup and not opts.respond_in:
        p.error("--allow-setup requires --respond-in")
    if opts.respond_in and (not opts.triple or not opts.store):
        p.error("--respond-in requires --store and --triple")
    if opts.defer_arm and not opts.triple:
        p.error("--defer-arm requires --triple")

    output_lock = Lock()

    def emit(data: dict[str, Any]) -> None:
        text = json.dumps({**data, "physical_authority": False}, allow_nan=False, ensure_ascii=False)
        with output_lock:
            print(text, flush=True)

    try:
        if opts.demo is not None:
            if opts.triple:
                p.error("the demonstration always uses three sites")
            emit(replay(opts.demo))
            return 0
        if not opts.store.exists():
            if opts.watch:
                p.error("--watch requires a trained three-site memory")
            opts.store.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            initialize(opts.store)
        with ExitStack() as stack:
            owner = stack.enter_context(journal(opts.store))
            receiver: FieldStream | Watch
            receiver = (
                Watch(owner)
                if opts.watch
                else FieldStream(owner, triple=opts.triple, deferred=opts.defer_arm)
            )
            listener = None
            background = None
            if opts.respond_in:
                from .lab import Lab

                memory = stack.enter_context(journal(opts.respond_in))
                listener = Listener(
                    Lab(memory, opts.lab_seed),
                    opts.max_cycles,
                    allow_setup=opts.allow_setup,
                    require_all=opts.confirm_all,
                )
                if isinstance(receiver, FieldStream):
                    receiver.confirm = listener.needs_arm
                if opts.background:
                    background = stack.enter_context(Background(listener, emit).running())

            def consume(line: bytes) -> None:
                if len(line) > 2048:
                    raise ValueError("input line too long")
                try:
                    data = receiver.accept(json.loads(line))
                except (ValueError, RecursionError) as error:
                    if isinstance(receiver, Watch):
                        receiver.reset()
                    elif receiver.failed:
                        raise
                    if background:
                        background.submit({"event": "gap"})
                    elif listener:
                        listener.reset()
                    emit({"event": "invalid", "reason": str(error)[:120]})
                    return
                if data is not None:
                    emit(data)
                    if background:
                        background.submit(data)
                    elif listener:
                        outcome = listener.feed(data)
                        if outcome is not None:
                            emit(dict(event="simulation", **outcome))

            if opts.queued:
                queued_lines(sys.stdin.fileno(), 2048, consume)
            else:
                while line := sys.stdin.buffer.readline(2049):
                    consume(line)
    except (OSError, RuntimeError, OverflowError, ValueError) as err:
        p.error(str(err))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
