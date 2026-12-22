"""Select an explicit private event storage format without reinitializing history."""

import argparse
import sys
from pathlib import Path

from .journal import initialize, journal
from .lab import Lab
from .motion_stream import emit


def main() -> int:
    p = argparse.ArgumentParser(
        description="查看或更換私人延長記憶格式。原有查詢和清除請用 tfcd-memory。"
    )
    p.add_argument("--store", required=True, type=Path, help="Linux 本機記憶目錄")
    p.add_argument("--json", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--compact", action="store_true", help="開啟分頁壓縮，每頁 256 筆。超出容量會整頁淘汰"
    )
    mode.add_argument("--deflate", action="store_true", help="只使用 DEFLATE 或原文分頁，每頁 256 筆")
    mode.add_argument("--rows", action="store_true", help="切回逐筆格式，容量不足則保持原狀")
    a = p.parse_args()
    op = "compact" if a.compact else "deflate" if a.deflate else "rows" if a.rows else "show"
    try:
        if (a.compact or a.deflate) and not a.store.exists():
            a.store.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
            initialize(a.store)
        with journal(a.store) as owner:
            lab = Lab(owner, 200)
            result = lab.apply(dict(action="chronicle", op=op, sha256=owner.current.digest))
            info = result["chronicle"]
            info.setdefault("compact", False)
            if a.json:
                emit(result)
            else:
                label = "分頁" if info["compact"] else "逐筆" if info["enabled"] else "近期紀錄"
                print(f"{label}　{info['used']:,}／{info['capacity']:,} 位元組。" + info["text"])
            return 0
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, RecursionError) as exc:
        print(f"無法處理延長記憶。請核對指定的私人串流目錄。{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
