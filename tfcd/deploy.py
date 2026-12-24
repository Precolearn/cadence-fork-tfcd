from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
BASELINE = REPO.parent / "cadence-fork"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=cwd)


def main() -> int:
    if not BASELINE.exists():
        raise SystemExit(f"missing baseline checkout: {BASELINE}")
    run([sys.executable, "-m", "pip", "install", "-e", str(BASELINE)])
    run([sys.executable, "-m", "pip", "install", "numpy"])
    return subprocess.call([sys.executable, str(ROOT / "healthcheck.py")])


if __name__ == "__main__":
    raise SystemExit(main())
