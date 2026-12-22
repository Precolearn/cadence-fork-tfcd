"""Inspect or change time-to-confirmation memory without sending any observations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from .journal import initialize, journal
from .lab import Lab
from .motion_stream import emit
from .timing_room import answer


def main() -> int:
    p = argparse.ArgumentParser(description="下一次狀態變化可能何時出現。僅限獨立的即時記憶。")
    p.add_argument("--store", type=Path, required=True, help="和 tfcd-agent 相同的目錄")
    p.add_argument("--json", action="store_true", help="列出樣本、時間範圍、預測和各種方法的累計誤差")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--on", action="store_true", help="從下一次確認起開始記錄間隔及評分")
    modes.add_argument("--off", help="輸入「清除時間預測」以清除此部分記憶")
    modes.add_argument("--within", type=int, help="未來幾個感測秒，1 到 512，預設 5")
    a = p.parse_args()
    op = "enable" if a.on else "disable" if a.off is not None else "show"
    if a.within is not None and not 1 <= a.within <= 512:
        p.error("範圍 1 至 512")
    root = a.store
    try:
        if a.on and not root.exists():
            root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            initialize(root)
        with journal(root) as j:
            lab = Lab(j, 200)
            req: dict[str, Any] = dict(action="timing", op=op, sha256=j.current.digest)
            if op == "show":
                req["horizon"] = a.within or 5
            if op == "disable":
                req["confirm"] = a.off
            response = lab.apply(req)
            t = response["timing"]
            if a.json:
                emit(response)
            elif op == "disable":
                print("時間預測已關閉，其他學習內容保留。")
            else:
                print(t["text"])
                if t["enabled"]:
                    if t.get("why"):
                        print(t["why"])
                    print(answer(t, "準嗎"))
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, RecursionError, OverflowError) as e:
        print(f"無法操作時間預測，請檢查私人目錄、存檔與確認文字。{type(e).__name__}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
