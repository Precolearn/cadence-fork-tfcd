"""Exercise the standalone sender, decoder and ordinary receiver on the packaged sample."""

import itertools
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from tfcd import imu, onboard
from tfcd.inlet import demo_data
from tfcd.trace import ensure


def command(*args, data=b""):
    return subprocess.check_output(args, input=data, timeout=90)


def run(folder):
    build = folder / "sender"
    path = Path(__file__).resolve().parents[1] / "tools/onboard_native.sh"
    command("bash", path, build)
    send = build / "tfcd-onboard-send"
    decode = [sys.executable, "-m", "tfcd.onboard"]
    cli = [sys.executable, "-m", "tfcd.brief_cli"]
    source = imu.HEADER + demo_data()
    native = command(*cli, "send", data=source)
    packet = command(send, data=source)
    log = folder / "forecast.jsonl"
    restored = command(*decode, "--forecasts", log, data=packet)
    ensure(restored == native, "different contents")
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    pairs = [(x, y) for x, y in itertools.pairwise(rows) if not y["first"]]
    baseline, chosen = (sum(x[k] == y["mask"] for x, y in pairs) for k in ("parent", "choice"))
    print(f"原始輸入 {len(source):,} B，逐秒摘要 {len(native):,} B，合併預測 {len(packet):,} B")
    print(
        f"確認 {len(rows)} 次，可核對 {len(pairs)} 次，只看目前狀態答對 {baseline}，使用經驗分支答對 {chosen}"
    )
    for x, y in pairs:
        if x["choice"] != x["parent"]:
            print(
                f"第 {x['second']} 秒，預測由 {x['parent']} 改為 {x['choice']}。第 {y['second']} 秒實際為 {y['mask']}"
            )
    mode = ["--timing", "--retain", "--practice", "24"]

    def accept(path, data):
        messages = command(*cli, "receive", "--store", path, *mode, data=data)
        return json.loads(messages.splitlines()[-1])

    final = accept(folder / "all", restored)
    split = folder / "restart"
    count = 300
    start = command(send, data=source[: 8 + 700 * count])
    left = command(*decode, data=start)
    prior = accept(split, left)
    cursor = command(*cli, "status", "--store", split).decode().strip()
    ensure(prior["saved"] == onboard.position(cursor).saved == count, "wrong saved position")
    suffix = imu.HEADER + source[8 + 700 * count :]
    right = command(send, cursor, data=suffix)
    ending = command(*decode, "--position=" + cursor, data=right)
    ensure(ending == command(*cli, "send", "--resume=" + cursor, data=suffix), "different suffix")
    state = accept(split, ending)
    # Stopping a session may add an early commit. The progress and reconstructed
    # sensor seconds must agree. The two cold predictors need not agree.
    ensure(state["saved"] == final["saved"] == (len(source) - 8) // 700, "wrong progress")
    ensure(
        command(*cli, "status", "--store", split) == command(*cli, "status", "--store", folder / "all"),
        "different progress",
    )
    print(f"第 {count} 秒保存並重開。新分支從空白學習，已存進度一致，最後 {state['saved']:,} 秒。")


if __name__ == "__main__":
    with TemporaryDirectory() as d:
        run(Path(d))
