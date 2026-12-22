// Independent second exposure. No pixels or positions from the first exposure.
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { trajectory, renderMarker, anchor, ORIENTATIONS, step } from "../src/tfcd/lab_ui/marker.js";
import { Tracker } from "../src/tfcd/lab_ui/tracker.js";

const plan = JSON.parse(readFileSync(0, "utf8")),
  hash = createHash("sha256");
let frames = 0;
function draw(basis, pattern, route, n) {
  let state = 0xc0f54936 ^ n;
  function rand() {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return ((state >>> 0) % 3) - 1;
  }
  const path = trajectory(basis, route, [75, 44], 15, 12),
    model = new Tracker(false);
  return path.map(([x, y], i) => {
    const opts = {};
    if (i > 0 && pattern === "jitter") {
      x += rand();
      y += rand();
      opts.radius = 7 + rand();
      opts.tint = Math.round(-30 * Math.sin(i / 4));
    }
    if (pattern === "blank" && i >= 10 && i < 14) opts.hidden = true;
    if (pattern === "swap" && i > 12) {
      opts.hidden = true;
      const dir = route[1];
      const [u, v] = step(-Math.sign(dir) * basis[Math.abs(dir) - 1], Math.min(15, (i - 12) * 2));
      opts.twin = [path[12][0] + u, path[12][1] + v];
    }
    const frame = renderMarker([x, y], i + 23, opts);
    frames++;
    hash.update(frame);
    const obs = i === 0 ? model.mark(frame, anchor(path[0])) : model.see(frame);
    return obs.box?.slice(0, 2) ?? null;
  });
}
const views = ORIENTATIONS.map((basis, id) =>
  plan.map(([mode, route], k) => draw(basis, mode, route, k + id * plan.length)),
);
process.stdout.write(JSON.stringify({ views, frames, digest: hash.digest("hex") }) + "\n");
