"""Send a bounded excerpt of the public recording on a raw timeline."""

import argparse
import sys

from tfcd.imu import HEADER
from tfcd.inlet import BATCH, SECONDS, demo_data
from tfcd.pacing import raw, release


def main():
    p = argparse.ArgumentParser(description="依原始節拍將公開範例送到本機學習器")
    p.add_argument("--seconds", type=int, default=30, help="播放秒數，預設 30")
    p.add_argument("--skip", type=int, default=0, help="略過已完成的整秒，保留原始時間戳")
    p.add_argument("--fifo", action="store_true", help="模擬送端先集滿 25 筆再整批交付")
    p.add_argument("--fast", action="store_true", help="不等候，僅供測試")
    args = p.parse_args()
    if not (0 <= args.skip < SECONDS and 1 <= args.seconds <= SECONDS - args.skip):
        p.error("範圍超過 1,024 秒")
    if sys.stdout.isatty():
        p.error("請用管線交給 tfcd-lab --pipe packed 或 tfcd-agent --packed")
    data = demo_data()
    out = sys.stdout.buffer
    out.write(HEADER)
    out.flush()
    stride = 25 if args.fifo else 1
    t0 = raw()
    for index in range(0, args.seconds * 25, stride):
        if not args.fast:
            release(t0 + (index + stride - 1) * 40_000_000)
        a = args.skip * BATCH + 28 * index
        packet = data[a : a + 28 * stride]
        if out.write(packet) != len(packet):
            raise OSError("short public replay")
        out.flush()


if __name__ == "__main__":
    main()
