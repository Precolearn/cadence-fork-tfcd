"""One complete offline example with two receiver lifetimes and an explicit restart.

The source is a public numerical recording, never a private device. Write only
a fresh demonstration journal. Reopen the ending UI only when requested.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp


def invoke(module, args, data=None):
    return subprocess.check_output(
        [sys.executable, "-m", "tfcd." + module, *map(str, args)], input=data, timeout=100
    )


def main():
    parser = argparse.ArgumentParser(description="分兩次送完公開穿戴資料，讓同一份記憶自學與試走。")
    parser.add_argument("--open", action="store_true", help="結束後開啟本機介面")
    parser.add_argument("--store", type=Path, help="新目錄。預設在 Linux 暫存區建立")
    args = parser.parse_args()
    where = args.store if args.store is not None else Path(mkdtemp(prefix="tfcd-example-")) / "memory"
    if where.exists() or where.is_symlink():
        parser.error("請指定新的目錄，以免混入已有的經驗。")
    print("公開資料示範會保存在", where, flush=True)
    folder = ["--store", where]
    invoke("page_cli", [*folder, "--compact"])
    received = paid = policy = 0
    path = Path(__file__).with_name("pipe_motion.py")
    for start in (0, 512):
        position = invoke("edge", ["--state", where]).decode("ascii").strip()
        if int(position.split(":")[1]) != start:
            raise RuntimeError("與預期進度不符，停止送件。")
        raw = subprocess.check_output(
            [sys.executable, str(path), "--fast", "--seconds", "512", "--skip", str(start)], timeout=20
        )
        batched = invoke("edge", ["--resume=" + position], raw)
        data = invoke("lab", [*folder, "--pipe", "edge", "--practice", "48", "--timing"], batched)
        answers = [json.loads(line) for line in data.splitlines()]
        end = answers[-1]
        if (
            end["kind"] != "end"
            or end["saved"] != start + 512
            or any(row["physical_authority"] for row in answers)
        ):
            raise RuntimeError("接收器回覆無法核對。")
        received += len(raw)
        paid += len(batched)
        policy += end["steps"]
        print(f"已存 {end['saved']:,} 秒，本段 {end['commits']} 次感測提交，累計 {policy} 次自主練習。")
        for row in answers:
            if row["kind"] == "policy":
                print("  ", row["event"]["title"], row["event"]["text"])
    print(f"兩段單向資料由 {received:,} 變為 {paid:,} 位元組。耗電要另外量測。")
    for module, extra in (
        ("page_cli", []),
        ("chronicle_cli", ["--rule", "ABA"]),
        ("timing_cli", ["--within", "5"]),
    ):
        print(invoke(module, [*folder, *extra]).decode("utf8").strip())
    if args.open:
        subprocess.run(
            [sys.executable, "-m", "tfcd.lab", "--store", str(where), "--home", "--open", "--port", "0"],
            check=True,
        )


if __name__ == "__main__":
    main()
