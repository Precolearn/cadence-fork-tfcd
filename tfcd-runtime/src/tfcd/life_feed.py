"""Resume public recordings or accept three local 25 Hz acceleration triples on stdin."""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

from .cutoff import ActivityWindow
from .intervals import GAP
from .journal import initialize, journal
from .lab import Lab, default_store
from .life_room import commit, receipt
from .living import LIVE, ROOMS, Life
from .motion_stream import MAX_LINE, decode, emit


class Reader:
    """Sole writer. Only complete seconds become durable, including their source timestamp."""

    def __init__(self, lab: Lab):
        self.lab = lab
        self.window = ActivityWindow()
        state = lab.mind.living
        if state and state.study.kind != LIVE:
            raise ValueError("use a separate store for live data")
        if state:
            self.window.last = state.through
        self.cut = self.window.last < 0
        self.dropped = 0

    def append(self, raw: bytes) -> dict[str, Any] | None:
        row = decode(raw)
        if set(row) == {"segment"} and row["segment"] is True:
            self.dropped += self.window.n
            self.window.clear()
            self.cut = True
            return None
        pending = self.window.n
        y, gap = self.window.append(row)
        if gap:
            self.dropped += pending
            self.cut = True
        if y is None:
            return None
        value = y | (GAP if self.cut else 0)
        old = self.lab.mind.living
        if not old:
            later = Life.create(live=True)
        elif old.study.pulse.sample(value)[1]:
            later = deepcopy(old)
        else:
            # An idle second updates only the cursor, last timestamp and debounce pair.
            later = replace(old, streams={LIVE: replace(old.study)})
        before = later.changes
        trial = later.listen(value, self.window.last)
        commit(self.lab, later)
        x = later.study
        record = self.lab.owner.current
        event = x.history[-1] if later.changes != before else None
        p = x.prediction()
        response = dict(
            at_ns=later.through,
            second=x.cursor,
            mask=y,
            segment=self.cut,
            discarded=self.dropped,
            stable=x.pulse.stable,
            changes=later.changes,
            confirmed=event._asdict() if event else None,
            predict=p.likely if p else None,
            order=x.ideas.predict() if p else None,
            trial=receipt(later, trial) if trial else None,
            tick=record.tick,
            revision=record.generation,
            sha256=record.digest,
            physical_authority=False,
        )
        self.cut = False
        self.dropped = 0
        return response


def apply(lab: Lab, options: argparse.Namespace) -> dict[str, Any]:
    def send(op: str, **args: Any) -> dict[str, Any]:
        req = dict(action="life", op=op, **args)
        if op not in ("open", "say"):
            req["sha256"] = lab.owner.current.digest
        return lab.apply(req)

    room = options.room
    if options.steps is not None:
        left = options.steps
        total = 0
        if not 1 <= left <= 100000:
            raise ValueError("expected 1 to 100000 cycles")
        while left:
            take = min(left, 32)
            res = send("run", steps=take)
            total += sum(k not in ("wait", "finished") for k in res["steps"])
            left -= take
            if (
                len(res["steps"]) < take
                or res["steps"][-1] in ("wait", "finished")
                or (
                    res["life"]["trials"]
                    and res["life"]["trials"][0]["decision"] == "changed"
                    and res["life"]["trials"][0]["tick"] == res["life"]["clock"]
                )
            ):
                break
        res["completed"] = total
        return res
    if options.ask is not None:
        return send("say", text=options.ask, room=room)
    if options.perform is not None:
        return send("try", text=options.perform, room=room)
    if options.remember:
        return send("remember", word=options.remember[0], rule=options.remember[1])
    if options.forget is not None:
        return send("forget", word=options.forget)
    if options.shift:
        return send("shift", room=room)
    if options.clear is not None:
        return send("clear", confirm=options.clear)
    return send("open")


def main() -> int:
    p = argparse.ArgumentParser(description="TFCD 自主研習。只操作軟體模擬器。")
    p.add_argument(
        "--store", type=Path, default=default_store(), help="本機 POSIX 記憶目錄，預設與實驗室共用"
    )
    p.add_argument("--room", choices=ROOMS, default="dial")
    p.add_argument("--json", action="store_true", help="輸出近期證據和狀態")
    p.add_argument(
        "--receipts", action="store_true", help="接收時每筆回覆。只有完整一秒的回覆含有存檔摘要。"
    )
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--steps", type=int, help="最多執行幾步，遇到接線改變時停止")
    modes.add_argument(
        "--listen",
        action="store_true",
        help="從 stdin 讀取 25 Hz 加速度 JSONL，每個完整秒寫入一次。請為個人資料指定獨立目錄。",
    )
    modes.add_argument("--ask", help="提問或推演，不會按鍵")
    modes.add_argument("--try", dest="perform", help="實際試走模擬器")
    modes.add_argument("--remember", nargs=2, metavar=("名稱", "順序"))
    modes.add_argument("--forget", metavar="名稱")
    modes.add_argument("--shift", action="store_true", help="暗中重接模擬器的按鍵")
    modes.add_argument("--clear", help="輸入「清除自主研習」才會移除這一部分記憶")
    a = p.parse_args()
    if a.receipts and not a.listen:
        p.error("--receipts requires --listen")
    root = a.store
    try:
        if not root.exists():
            root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            initialize(root)
        with journal(root) as owner:
            lab = Lab(owner, 200)
            if a.listen:
                stream = Reader(lab)
                while raw := sys.stdin.buffer.readline(MAX_LINE + 1):
                    if (status := stream.append(raw)) is not None:
                        emit(status)
                    elif a.receipts:
                        emit(
                            dict(
                                pending=stream.window.n,
                                at_ns=stream.window.last,
                                physical_authority=False,
                            )
                        )
                tail = stream.window.n + stream.dropped
                if tail:
                    print(f"結尾有 {tail} 筆未滿一秒的資料，未計入。", file=sys.stderr)
                return 0
            result = apply(lab, a)
            if a.json:
                emit(result)
                return 0
            if result["text"]:
                print(result["text"])
            else:
                life = result["life"]
                stream_info = life["streams"][-1]
                stats = stream_info["stats"]
                print(
                    f"{stream_info['name']}第 {stream_info['at']} {stream_info['unit']}，累計確認 {life['changes']} 個狀態，自主按鍵 {life['spent']} 次。"
                )
                print(
                    f"本段首選猜中 {stats['hits']}／{stats['scored']}，目前可用 {len(stream_info['active'])} 種規律。"
                )
                print(life["next"])
                if life["trials"]:
                    print("最近一次試驗　" + life["trials"][0]["text"])
            return 0
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, RecursionError) as error:
        print(f"研習停止。請核對記憶路徑、輸入及最後已保存的位置。{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
