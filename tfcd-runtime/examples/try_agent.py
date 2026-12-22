"""Exercise one private synthetic stream. With --store, keep only this new example's learned state."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def samples():
    # A hand-made two-second alternating vibration, not human measurements.
    for i in range(25 * 108):
        amplitude = (8 if i % 2 else -8) if (i // 50) % 2 else 0
        yield (
            json.dumps(dict(at_ns=40_000_000 * i, torso=[0, 0, 9], arm=[amplitude, 0, 9], leg=[0, 0, 9]))
            + "\n"
        ).encode()


def example(path):
    if path.exists():
        raise FileExistsError("示範只用新的目錄，避免混入既有記憶。")
    if not path.parent.is_dir():
        raise ValueError("上層目錄必須存在。")
    cli = [sys.executable, "-m", "tfcd.agent"]
    options = ["--store", str(path)]
    lines = list(samples())

    def receive(packet):
        data = subprocess.check_output([*cli, *options, "--packed", "--practice", "48"], input=packet)
        return [json.loads(row) for row in data.splitlines()]

    def encode(start, end):
        return subprocess.check_output([*cli, "--encode"], input=b"".join(lines[start:end]))

    print("合成範例。手臂訊號每兩秒在靜止和振動之間交替，另外兩處保持不變。")
    first = receive(encode(0, 25 * 8 + 9))
    print(f"第一段已存 {first[-1]['saved']} 秒，保留未滿一秒的 {first[-1]['incomplete']} 筆。")
    status = json.loads(subprocess.check_output([*cli, *options, "--status"]))
    if status["through"] != 199 * 40_000_000 or status["sha256"] != first[-1]["sha256"]:
        raise RuntimeError("重開位置不同")
    offset = status["through"] // 40_000_000 + 1
    records = receive(encode(offset, len(lines)))
    print(f"從第 {offset + 1} 筆開始補送。新發現的狀態、名稱和判斷只在本機處理。")
    for row in records:
        if row["physical_authority"]:
            raise RuntimeError("非模擬輸出")
        if row["kind"] == "policy":
            print(row["event"]["title"], row["event"]["text"])
    final = records[-1]
    if final["saved"] != 108 or final["through"] != 2699 * 40_000_000 or final["incomplete"]:
        raise RuntimeError("漏收資料")
    print(
        f"合計 {final['saved']} 秒，{first[-1]['commits'] + final['commits']} 次感測存檔，{final['steps']} 步額外演練。"
    )
    query = [sys.executable, "-m", "tfcd.lab", *options, "--ask", "自主 上次", "--ask", "自主 代價"]
    for line in subprocess.check_output(query).splitlines():
        answer = json.loads(line)
        if answer["sha256"] != final["sha256"] or answer["keys"] or answer["physical_authority"]:
            raise RuntimeError("提問不得寫入或按鍵")
        print(answer["text"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--store", type=Path, help="若提供新位置，範例結束後仍可打開這份記憶")
    a = p.parse_args()
    if a.store:
        example(a.store)
    else:
        with TemporaryDirectory() as t:
            example(Path(t) / "demo")
