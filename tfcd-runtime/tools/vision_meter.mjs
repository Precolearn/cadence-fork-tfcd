// Only local, pre-decoded, validated inputs are available during measurement.
import { readFileSync, readSync, writeSync } from "node:fs";
import { createHash } from "node:crypto";
import { strictEqual } from "node:assert";
import { Tracker, WIDTH, HEIGHT } from "../src/tfcd/lab_ui/tracker.js";

const [source, kind, rounds] = process.argv.slice(2);
const manifest = JSON.parse(
  readFileSync(new URL("../research/evidence/vision-power-input.json", import.meta.url)),
);
const data = readFileSync(source);
const digest = (b) => createHash("sha256").update(b).digest("hex");
strictEqual(digest(data), manifest.blob);
const stride = WIDTH * HEIGHT * 4;
let start = 0;
const segments = [];
for (const clip of manifest.clips) {
  const n = data.readUInt32LE(start),
    seed = Array.from({ length: 4 }, (_, k) => data.readDoubleLE(start + 4 + 8 * k));
  const frames = [];
  const stop = start + 36 + stride * n;
  strictEqual(n, clip.count);
  strictEqual(digest(data.subarray(start, stop)), clip.input);
  for (let p = start + 36; p < stop; p += stride)
    frames.push(new Uint8ClampedArray(data.buffer, data.byteOffset + p, stride));
  segments.push({ frames, seed });
  start = stop;
}
strictEqual(start, data.length);
const byte = Buffer.alloc(1);
function receive(c) {
  strictEqual(readSync(0, byte, 0, 1, null), 1);
  strictEqual(byte.toString("ascii"), c);
}
function transact(local, loops, paced, measured) {
  const output = Buffer.alloc((manifest.frames - segments.length) * 36 * loops);
  let used = 0,
    compared = 0,
    pixels = 0,
    tried = 0;
  if (measured) {
    writeSync(1, "r");
    receive("s");
  }
  const prev = process.threadCpuUsage();
  for (let k = 0; k < loops; k++) {
    for (const { frames, seed } of segments) {
      let tracker;
      for (let i = 0; i < frames.length; i++) {
        if (paced) receive("n");
        if (i === 0) {
          tracker = new Tracker(false, local);
          tracker.mark(frames[0], seed);
        } else {
          const r = tracker.see(frames[i]);
          compared += r.compared;
          pixels += r.pixels;
          tried += r.tried;
          if (r.box) {
            for (let p = 0; p < 4; p++) output.writeDoubleLE(r.box[p], used + p * 8);
          }
          output.writeUInt32LE(r.tried, used + 32);
          used += 36;
        }
        if (paced) writeSync(1, "y");
      }
    }
  }
  const cpu = process.threadCpuUsage(prev);
  if (measured) {
    writeSync(1, "e");
    receive("a");
  }
  strictEqual(used, output.length);
  const result = {
    predictions: digest(output),
    cpu_ns: 1000 * (cpu.user + cpu.system),
    compared,
    pixels,
    tried,
    count: loops * manifest.frames,
  };
  if (measured) writeSync(1, JSON.stringify(result) + "\n");
  return result;
}
for (let i = 0; i < 2; i++) {
  const a = transact(false, 1, false, false),
    b = transact(true, 1, false, false);
  strictEqual(a.predictions, b.predictions);
  strictEqual(a.predictions, manifest.prediction);
}
for (const small of [false, true, true, false, true, false, false, true])
  transact(small, Number(rounds), kind === "pace", true);
