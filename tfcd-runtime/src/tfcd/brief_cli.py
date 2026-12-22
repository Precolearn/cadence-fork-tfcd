"""Emit or consume TFCDB001 over ordered, local binary streams."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from threading import Thread

from . import brief, edge
from .agent import BUDGET, DEFAULT, MAXIMUM, progress
from .brief_receiver import Immediate
from .home import Home, local
from .journal import initialize, journal
from .lab import launch_address, show_local


def receive(args: argparse.Namespace) -> None:
    root: Path = args.store
    if not root.exists():
        root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        initialize(root)
    with journal(root) as owner:
        app = Home(owner, 200, root)
        progress(app)
        for action, on in (("chronicle", args.retain), ("timing", args.timing)):
            if on:
                app.apply(dict(action=action, op="enable", sha256=owner.current.digest))
        reader = Immediate(app, args.practice, args.interval)
        if not (args.web or args.open):
            reader.run(sys.stdin.buffer)
            return
        with local(app, args.port) as server:
            worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.25})
            worker.start()
            try:
                print(
                    "TFCD " + launch_address(server.server_port, listen=True), file=sys.stderr, flush=True
                )
                if args.open:
                    Thread(target=show_local, args=(server.server_port, False, True), daemon=True).start()
                reader.run(sys.stdin.buffer)
                print("接收已結束，現在可以查詢。按 Ctrl+C 關閉。", file=sys.stderr, flush=True)
                worker.join()
            finally:
                server.shutdown()
                worker.join()


def main() -> int:
    p = argparse.ArgumentParser(
        description="逐秒交付活動摘要。只用本機有序管線，保留來源直到收到存檔確認。"
    )
    cmd = p.add_subparsers(dest="mode", required=True)
    sender = cmd.add_parser("send", help="從 TFCDI001 產生 TFCDB001")
    sender.add_argument("--resume", help="從 status 取得的已保存位置")
    status = cmd.add_parser("status", help="讀取可接續的位置")
    status.add_argument("--store", type=Path, required=True)
    host = cmd.add_parser("receive", help="從 TFCDB001 逐秒學習，將每次回覆寫到標準輸出")
    host.add_argument("--store", type=Path, required=True)
    host.add_argument("--practice", type=int, default=0, help="感測以外，允許的模擬練習步數，0 到 128")
    host.add_argument("--interval", type=int, default=DEFAULT, help="最多相隔幾個有效秒才存檔，1 到 60")
    host.add_argument("--retain", action="store_true", help="開啟延長記憶")
    host.add_argument("--timing", action="store_true", help="開啟時間預測")
    host.add_argument("--web", action="store_true", help="啟用本機頁面")
    host.add_argument("--open", action="store_true", help="在瀏覽器開啟本機頁面")
    host.add_argument("--port", type=int, default=0)
    args = p.parse_args()
    try:
        if args.mode == "status":
            with journal(args.store) as owner:
                print(edge.position(Home(owner, 200, args.store)).token())
        elif args.mode == "send":
            if sys.stdin.isatty() or sys.stdout.isatty():
                p.error("請使用二進位輸入與輸出管線")
            program = brief.executable()
            argv = [str(program)]
            if args.resume is not None:
                argv.append(args.resume)
            os.execv(program, argv)
        else:
            if sys.stdin.isatty():
                p.error("請從管線或檔案讀取 TFCDB001")
            if (
                not 0 <= args.practice <= BUDGET
                or not 1 <= args.interval <= MAXIMUM
                or not 0 <= args.port <= 65535
            ):
                p.error("練習步數、儲存間隔或連接埠超出範圍")
            receive(args)
        return 0
    except KeyboardInterrupt:
        print("已停止。補送前請核對已存位置。", file=sys.stderr)
        return 130
    except (
        OSError,
        ValueError,
        RuntimeError,
        ArithmeticError,
        TypeError,
        KeyError,
        RecursionError,
    ) as error:
        print("無法繼續，請檢查來源與已存位置。", type(error).__name__, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
