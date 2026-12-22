// Fixed binary stdin: uint32 count, four doubles (seed), then contiguous RGBA frames.
import { readFileSync } from "node:fs";
import { deepStrictEqual, strictEqual } from "node:assert";
import { Tracker, WIDTH, HEIGHT } from "../src/tfcd/lab_ui/tracker.js";

const buf = readFileSync(0),
  stride = WIDTH * HEIGHT * 4,
  n = buf.readUInt32LE(0);
if (n < 2 || n > 10000 || buf.length !== 36 + n * stride) throw Error("invalid clip");
const seed = Array.from({ length: 4 }, (_, k) => buf.readDoubleLE(4 + k * 8));
const watch = [new Tracker(false), new Tracker(true)];
const direct = [new Tracker(false, false), new Tracker(true, false)];
const records = [];
for (let i = 0; i < n; i++) {
  const start = 36 + i * stride;
  // A copy prevents the tracker from even seeing bytes of a future image.
  const frame = Uint8ClampedArray.from(buf.subarray(start, start + stride));
  if (i === 0) {
    for (const model of [...watch, ...direct]) model.mark(frame, seed);
    continue;
  }
  const row = [];
  for (const j of [i % 2, 1 - (i % 2)]) {
    const before = process.hrtime.bigint();
    const result = watch[j].see(frame);
    const duration = Number(process.hrtime.bigint() - before);
    const { pixels, compared, ...answer } = result;
    const { pixels: full, compared: all, ...reference } = direct[j].see(frame);
    deepStrictEqual(answer, reference);
    strictEqual(all, answer.tried * 121);
    strictEqual(full, answer.quiet ? 0 : WIDTH * HEIGHT);
    row[j] = [result.box, result.tried, duration, pixels, compared];
  }
  records.push(row);
}
process.stdout.write(JSON.stringify(records));
