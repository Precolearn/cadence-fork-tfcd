"""Start the bundled local TFCDI001 to TFCDW001 converter."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .artifacts import BIN, digest
from .onboard import START, position


def executable() -> Path:
    path = BIN / "tfcd-onboard-send"
    if (BIN / "onboard.sha256").read_bytes() != f"{digest(path)}  bin/{path.name}\n".encode("ascii"):
        raise ValueError("different onboard executable")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume", type=position, default=START, help="使用 tfcd-brief status 顯示的進度"
    )
    opts = parser.parse_args()
    if sys.stdin.isatty() or sys.stdout.isatty():
        parser.error("請使用二進位輸入與輸出管線")
    try:
        path = executable()
    except (OSError, ValueError) as exc:
        parser.exit(2, f"無法驗證本機送端。{exc}\n")
    os.execv(path, [str(path), opts.resume.token()])


if __name__ == "__main__":
    raise SystemExit(main())
