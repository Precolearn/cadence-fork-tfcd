"""Read current motion while collecting a bounded number of examples for the next question."""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from collections import Counter, deque
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .certificates import Array
from .comparisons import Card, Comparisons, Pair, amplitude
from .delta import Delta
from .familiar import I64, REASONS, Discovery, Profiles, profile
from .field import BATCH, CHANNELS, encode, read_frame, word_ok
from .grounding import LENGTH, describe
from .ingest import queued_lines
from .journal import Journal, initialize, journal
from .lab import Lab
from .life import Mind
from .notices import POLICIES, Notices
from .pulse import PARTS, RATE, SIZE, Memory, Search, excerpt
from .resample import Resample
from .response import Listener

OTHER = "其他"


@dataclass(frozen=True)
class Example:
    stop: int
    frames: Array
    feature: Array | I64


@dataclass(frozen=True)
class Question:
    token: str
    example: Example


class Evidence:
    def __init__(self) -> None:
        self.latched: str | None = None
        self.previous: str | None = None
        self.vote: str | None = None

    def reset(self, *, gap: bool = True) -> None:
        self.previous = None
        self.vote = None
        if gap:
            self.latched = None

    def push(self, word: str | None, strong: bool) -> tuple[str | None, str | None]:
        vote = word if strong or self.previous == word else None
        stable = vote if vote == self.vote and vote != self.latched else None
        if stable is not None:
            self.latched = stable
        self.previous = word
        self.vote = vote
        return vote, stable


class Live:
    """All queries refer to completed intervals. An answer affects future decisions only."""

    def __init__(
        self,
        owner: Journal,
        *,
        learn: bool = False,
        incremental: bool = False,
        familiar: bool = False,
        short: bool = False,
        discover: bool = False,
        uniform: int | None = None,
        meanings: tuple[Comparisons, str] | None = None,
    ):
        self.owner = owner
        self.memory = Memory.load(owner)
        if discover and (not learn or uniform is not None):
            raise ValueError("discovery needs active teaching")
        self.discovery = Discovery() if discover else None
        self.discovery_codes = np.empty((PARTS, SIZE), dtype=np.int16) if discover else None
        self.familiar = familiar or short
        self.short = short
        self.profiles = Profiles(self.memory) if discover or self.familiar else None
        self.incremental = incremental
        self.search = (
            (Delta if incremental else Search)(self.memory) if self.memory.book.lessons else None
        )
        self.learn = learn
        if not self.search and not self.learn:
            raise ValueError("no saved motion names")
        self.rng = np.random.default_rng(uniform) if uniform is not None else None
        self.block = np.empty((LENGTH, 3, 3))
        self.filled = 0
        self.previous = -1
        self.clock = 0
        self.evidence = Evidence()
        self.pending: Question | None = None
        self.pool: list[Example] = []
        self.digest = owner.current.digest
        self.failed = False
        self.history: deque[dict[str, Any]] = deque(maxlen=60)
        self.meanings = meanings
        self.recent: deque[Card] = deque(maxlen=2)

    def ask(self, text: str) -> dict[str, Any]:
        if isinstance(text, str) and text.startswith("比較 "):
            if self.meanings is None or len(self.recent) < 2 or len(text) > 55:
                raise ValueError("load comparison words and observe at least two seconds")
            book, source = self.meanings
            answer = book.compare(text.split()[1:], Pair(*self.recent))
            return dict(
                answer,
                event="answer",
                source=source,
                sha256=self.digest,
                text="軀幹加速度，前一秒在左，這一秒在右。" + answer["text"],
            )
        if text == "熟悉嗎" and self.familiar:
            if not self.history or self.history[-1]["sha256"] != self.digest:
                message = "還沒有用目前的記憶判斷過。"
                used = None
            else:
                recent = self.history[-1]
                test = recent["familiarity"]
                seconds = test["seconds"]
                detail = REASONS[test["reason"]].replace("最近五秒", f"最近 {seconds} 秒")
                if self.short and test["reason"] == "warming":
                    detail = "還沒有收滿兩秒連續資料。"
                if test["nearest2"] is not None:
                    detail += f" 這 {seconds} 秒最接近「{test['matched']}」，平方距離 {test['nearest2']}，此例上限 {test['radius2']}。"
                message = f"第 {recent['clip']} 個完整秒。" + detail
                used = recent["sha256"]
        elif text == "上次動作":
            last = next((row for row in reversed(self.history) if row["stable"] is not None), None)
            message = (
                f"第 {last['clip']} 個完整秒，最後一次穩定改變為「{last['stable']}」。"
                if last
                else "最近沒有穩定改變的動作。"
            )
            used = last["sha256"] if last else None
        elif text == "最近一分鐘":
            counts = Counter(row["observed"] for row in self.history)
            message = "最近最多 60 個完整秒的單秒判斷。" + "、".join(
                f"{w or '未定'} {n} 秒" for w, n in counts.most_common()
            )
            used = None
        elif text == "記得什麼":
            message = (
                "示範過的名稱有" + "、".join(self.memory.book.names) + "。"
                if self.search
                else "還沒有示範。"
            )
            used = self.digest
        else:
            raise ValueError("unsupported motion question")
        return dict(
            event="answer", text=message, source=used, sha256=self.digest, physical_authority=False
        )

    def _answer(self, token: str, word: str) -> dict[str, Any]:
        q = self.pending
        if (
            not q
            or not self.learn
            or token != q.token
            or not word_ok(word)
            or self.owner.current.digest != self.digest
        ):
            raise ValueError("invalid or expired lesson")
        if word not in self.memory.book.names and len(self.memory.book.names) >= 24:
            raise ValueError("name capacity")
        # Stage a new dictionary and index before committing. The previous reader stays valid on errors.
        candidate = Memory.restore(self.memory.pack()) if self.search else Memory()
        change = candidate.teach(word, q.example.frames)
        index: Search
        if self.incremental:
            if self.search is not None and not isinstance(self.search, Delta):
                raise RuntimeError("inconsistent index")
            index = Delta(candidate, self.search, word if self.search else None)
        else:
            index = Search(candidate)
        profiles = Profiles(candidate) if self.profiles is not None else None
        payload = candidate.pack()
        self.failed = True
        stamp = self.owner.publish(candidate.book.lessons, payload)
        self.search = index
        self.profiles = profiles
        self.memory = candidate
        self.digest = stamp.digest
        self.evidence.reset(gap=False)
        self.pending = None
        self.failed = False
        return dict(
            event="taught",
            word=word,
            end_ns=q.example.stop,
            operation=change,
            lessons=stamp.tick,
            bytes=len(payload),
            sha256=stamp.digest,
            physical_authority=False,
        )

    def _select(self, stamp: int) -> dict[str, Any] | None:
        snapshot = self.block.copy()
        f = (
            profile(self.discovery_codes)
            if self.discovery_codes is not None
            else encode(describe(snapshot[:, 0], native=True))
        )
        self.pool.append(Example(stamp, snapshot, f))
        if len(self.pool) < BATCH:
            return None
        extra = {}
        if self.discovery is not None:
            if self.profiles is None:
                raise RuntimeError("missing discovery profiles")
            matrix = np.stack([v.feature for v in self.pool]).astype(np.int64, copy=False)
            j, gains = self.discovery.choose(self.profiles, matrix)
            extra["coverage_gain"] = gains
        else:
            selector = self.memory.book.select(
                np.stack([v.feature for v in self.pool]).astype(np.float64, copy=False)
            )
            j = selector.index if self.rng is None else int(self.rng.integers(BATCH))
        candidate = self.pool[j]
        self.pending = Question(secrets.token_hex(16), candidate)
        self.pool.clear()
        return dict(
            token=self.pending.token,
            choice=j,
            **extra,
            end_ns=candidate.stop,
            text=f"第 {j + 1} 段主要是什麼動作？結束時間 {candidate.stop} ns。",
        )

    def interrupt(self, stamp: int) -> dict[str, Any]:
        self.filled = 0
        self.evidence.reset()
        self.pending = None
        self.history.clear()
        self.recent.clear()
        if self.profiles is not None:
            self.profiles.reset()
        # Completed five-second examples are self-contained, partial intervals cannot cross a gap.
        return dict(event="gap", at_ns=stamp, physical_authority=False)

    def accept(self, data: dict[str, Any]) -> dict[str, Any] | None:
        if self.failed:
            raise RuntimeError("reopen after write failure")
        if isinstance(data, dict):
            if set(data) == {"answer", "word"}:
                return self._answer(data["answer"], data["word"])
            if set(data) == {"ask"}:
                return self.ask(data["ask"])
        stamp, values, gap = read_frame(data, CHANNELS, self.previous)
        self.previous = stamp
        notice = self.interrupt(stamp) if gap else None
        self.block[self.filled] = values
        self.filled += 1
        if self.filled % RATE:
            return notice
        self.clock += 1
        if self.meanings is not None:
            self.recent.append(amplitude(self.block[self.filled - RATE : self.filled, 0, :]))
        name = None
        strength = visited = 0
        early = False
        code = (
            excerpt(self.block[self.filled - RATE : self.filled])
            if self.search is not None or self.profiles is not None
            else None
        )
        if self.discovery_codes is not None:
            assert code is not None
            self.discovery_codes[self.filled // RATE - 1] = code
        if self.search is not None:
            names = self.search.names
            last = self.evidence.previous
            hint = names.index(last) if last is not None else -1
            assert code is not None
            k, strength, visited, early = self.search.find(code, hint)
            if k >= 0:
                name = names[k]
        audit = None
        if self.familiar:
            if self.profiles is None or code is None:
                raise RuntimeError("missing familiarity profiles")
            outcome = self.profiles.push(code, name, short=self.short)
            audit = outcome.message(name, strength)
            if outcome.reason != "supported":
                name = None
                strength = 0
        vote, change = self.evidence.push(name, strength == 2)
        result: dict[str, Any] = dict(
            event="observation",
            clip=self.clock,
            at_ns=stamp,
            sha256=self.digest,
            observed=name,
            strength=strength,
            examined=visited,
            early=early,
            agreement=vote,
            stable=change,
            physical_authority=False,
        )
        if audit is not None:
            result["familiarity"] = audit
        self.history.append(
            dict(result, familiarity=audit.copy()) if audit is not None else result.copy()
        )
        if self.filled == LENGTH:
            self.filled = 0
            if self.learn and (q := self._select(stamp)) is not None:
                result["question"] = q
        return result


class HundredHz:
    """Invalidate questions on the first missing sample, even before the next complete group."""

    def __init__(self, reader: Live):
        self.reader = reader
        self.clock = Resample()
        self.after_gap = False

    def accept(self, data: dict[str, Any]) -> dict[str, Any] | None:
        if isinstance(data, dict) and set(data) in ({"ask"}, {"answer", "word"}):
            return self.reader.accept(data)
        step = self.clock.push(data)
        if step.gap:
            self.after_gap = True
            return self.reader.interrupt(data["at_ns"])
        if step.frame is None:
            return None
        result = self.reader.accept(step.frame)
        if self.after_gap:
            self.after_gap = False
            if result and result["event"] == "gap":
                return None
        return result


def respond(listener: Listener, item: dict[str, Any]) -> dict[str, Any] | None:
    if item["event"] == "taught":
        return None
    if item.get("agreement") == OTHER:
        if item.get("stable") == OTHER:
            listener.reset()
        else:
            listener.feed({**item, "agreement": None})
        return None
    return listener.feed(item)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path)
    familiar = p.add_mutually_exclusive_group()
    familiar.add_argument(
        "--familiar", action="store_true", help="require a recent five-second match before naming"
    )
    familiar.add_argument(
        "--familiar-early", action="store_true", help="match after two complete seconds, using up to five"
    )
    p.add_argument(
        "--discover",
        action="store_true",
        help="ask for a representative of uncovered five-second observations",
    )
    p.add_argument(
        "--queued",
        action="store_true",
        help="read paced input during learning and storage, stop on overflow",
    )
    p.add_argument(
        "--incremental",
        action="store_true",
        help="retain the unaffected distance witnesses after a lesson",
    )
    p.add_argument(
        "--notices", choices=POLICIES, help="filter optional notifications and simulation responses"
    )
    p.add_argument(
        "--from-100hz",
        action="store_true",
        help="average groups of four consecutive readings, null marks a missing value",
    )
    p.add_argument(
        "--learn", action="store_true", help="ask one question per ten complete five-second clips"
    )
    p.add_argument("--respond-in", type=Path, help="existing simulation memory, no external controls")
    p.add_argument(
        "--read-words", type=Path, help="read a snapshot of comparison words from an existing lab"
    )
    p.add_argument("--max-cycles", type=int, default=16, metavar="N", choices=range(1, 129))
    p.add_argument("--seed", type=int, default=200)
    args = p.parse_args()
    if args.discover and not args.learn:
        p.error("--discover requires --learn")
    if args.respond_in and args.respond_in.resolve() == args.store.resolve():
        p.error("separate lab store required")
    if args.read_words and args.read_words.resolve() == args.store.resolve():
        p.error("separate lab store required")
    meanings = None
    if args.read_words:
        with journal(args.read_words) as saved:
            meanings = (Mind.recover(saved).comparisons, saved.current.digest)
    if args.learn and not args.store.exists():
        args.store.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        initialize(args.store)
    with ExitStack() as stack:
        owner = stack.enter_context(journal(args.store))
        live = Live(
            owner,
            learn=args.learn,
            meanings=meanings,
            incremental=args.incremental,
            discover=args.discover,
            familiar=args.familiar,
            short=args.familiar_early,
        )
        feed = HundredHz(live).accept if args.from_100hz else live.accept
        notices = Notices(args.notices) if args.notices else None
        listener = None
        if args.respond_in:
            lab = Lab(stack.enter_context(journal(args.respond_in)), args.seed)
            listener = Listener(lab, args.max_cycles)

        def consume(line: bytes | str) -> None:
            if len(line) > 4096:
                raise ValueError("overlong message")
            msg = json.loads(line)
            if notices and msg == {"ask": "最近通知"}:
                print(
                    json.dumps({**notices.report(), "sha256": live.digest}, ensure_ascii=False),
                    flush=True,
                )
                return
            item = feed(msg)
            if item is not None:
                if notices:
                    item = notices.apply(item, listener)
                elif listener:
                    item["response"] = respond(listener, item)
                print(json.dumps(item, ensure_ascii=False, allow_nan=False), flush=True)

        if args.queued:
            queued_lines(sys.stdin.fileno(), 4096, consume)
        else:
            while line := sys.stdin.readline(4097):
                consume(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
