"""Explicit local control, with a required store and no personal data collection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from .chronicle_room import CLEAR
from .journal import initialize, journal
from .lab import Lab
from .motion_stream import emit


def main() -> int:
    p = argparse.ArgumentParser(description="在個人串流目錄延長回想範圍。預設關閉。")
    p.add_argument("--store", type=Path, required=True, help="個人串流專用的 POSIX 記憶目錄")
    p.add_argument("--json", action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--on", action="store_true", help="從已有的最近紀錄開始延長記憶")
    modes.add_argument("--off", metavar="確認字樣", help=f"輸入「{CLEAR}」關閉並刪去延長部分")
    modes.add_argument("--ask", help="查詢已命名的順序或學過的句型")
    modes.add_argument("--rule", help="直接查相等順序，例如 ABA")
    p.add_argument("--since", type=int, help="從收到的第幾個整秒開始，含該秒")
    p.add_argument("--until", type=int, help="到收到的第幾個整秒結束，含該秒")
    a = p.parse_args()
    fields: dict[str, Any] = dict(action="chronicle", op="show")
    if a.ask is not None or a.rule is not None:
        fields.update(
            op="ask" if a.ask is not None else "rule",
            text=a.ask if a.ask is not None else a.rule,
            since=a.since,
            until=a.until,
        )
    elif a.since is not None or a.until is not None:
        p.error("時間限制需要 --ask 或 --rule")
    elif a.on:
        fields.update(op="enable")
    elif a.off is not None:
        if a.off != CLEAR:
            p.error(f"關閉時請輸入「{CLEAR}」")
        fields.update(op="disable", confirm=a.off)
    try:
        if a.on and not a.store.exists():
            a.store.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            initialize(a.store)
        with journal(a.store) as owner:
            lab = Lab(owner, 200)
            result = lab.apply(dict(**fields, sha256=owner.current.digest))
            if a.json:
                emit(result)
            else:
                print(result["chronicle"]["text"])
                if result["result"]:
                    print(result["text"])
                if a.off is not None:
                    print("已移除目前記憶的延長部分。近期紀錄、學習結果及其他副本仍可能保留。")
            return 0
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, RecursionError) as error:
        print(f"無法處理延長記憶。請核對個人目錄、可查範圍及輸入。{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
