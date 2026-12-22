// Produce pixel-driven trajectories for a small closed-loop rehearsal.
// Do not send the simulated direction via the measurement channel.
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
import { Tracker } from "../src/tfcd/lab_ui/tracker.js";
import { trajectory, renderMarker, anchor, ORIENTATIONS, step } from "../src/tfcd/lab_ui/marker.js";

const axes = [1, 2, -1, -2],
  moves = [];
for (const x of axes)
  for (const y of axes)
    if (x !== y) {
      moves.push([x, y]);
      for (const z of axes) if (z !== y) moves.push([x, y, z]);
    }
assert.equal(moves.length, 48);
const hash = createHash("sha256");
let frames = 0;
function clip(orientation, route, condition, ordinal = 0) {
  let seed = ordinal + 7;
  const jitter = () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return (seed % 3) - 1;
  };
  const isNoisy = condition === "jitter";
  const trajectoryFrames = isNoisy ? 9 + (ordinal % 6) : 10;
  const path = trajectory(
    orientation,
    route,
    [80, 45],
    isNoisy ? 15 + (ordinal % 3) : 16,
    trajectoryFrames,
  );
  const model = new Tracker(false);
  const line = [];
  for (let i = 0; i < path.length; i++) {
    let [x, y] = path[i];
    const opts = {};
    if (i > 0 && isNoisy) {
      x += jitter();
      y += jitter();
      opts.tint = Math.round(30 * Math.sin(i / 3));
      opts.radius = 7 + jitter();
    }
    if (condition === "blank" && i >= 8 && i < 12) opts.hidden = true;
    if (condition === "swap" && i > 10) {
      opts.hidden = true;
      const n = route[1],
        v = orientation[Math.abs(n) - 1] * Math.sign(n);
      const [u, w] = step(-v, Math.min(16, (i - 10) * 2));
      opts.twin = [path[10][0] + u, path[10][1] + w];
    }
    const frame = renderMarker([x, y], i, opts);
    frames++;
    hash.update(frame);
    const result = i === 0 ? model.mark(frame, anchor(path[0])) : model.see(frame);
    line.push(result.box?.slice(0, 2) ?? null);
  }
  return line;
}
const readings = ORIENTATIONS.map((orientation, k) => {
  const examples = Object.fromEntries(axes.map((n) => [n, clip(orientation, [n], "cal")]));
  const named = trajectory(orientation, [1, 2], [77, 53], 22, 13);
  const model = new Tracker(false);
  const route = named.map((p, i) => {
    const img = renderMarker(p, i);
    frames++;
    hash.update(img);
    const a = i === 0 ? model.mark(img, anchor(named[0])) : model.see(img);
    return a.box?.slice(0, 2) ?? null;
  });
  const trials = [];
  for (const condition of ["clear", "jitter", "blank", "swap"]) {
    for (let i = 0; i < moves.length; i++)
      trials.push(clip(orientation, moves[i], condition, 48 * k + i));
  }
  return { examples, route, trials };
});
process.stdout.write(JSON.stringify({ readings, frames, input: hash.digest("hex") }) + "\n");
