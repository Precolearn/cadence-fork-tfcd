// A local optical test rig. Only the rendered pixels and initial box reach
// the tracker. The experimenter can hide, mirror, rotate or perturb the target.
import { WIDTH as W, HEIGHT as H } from "./tracker.js";

export const ORIENTATIONS = [
  [1, -2],
  [-1, -2],
  [2, 1],
  [1, 2],
  [-1, 2],
  [2, -1],
  [-2, 1],
  [-2, -1],
];
export const startPoint = [80, 45];

export function step(axis, dx = 1) {
  const n = Math.sign(axis) * dx;
  return Math.abs(axis) === 1 ? [n, 0] : [0, n];
}
export function trajectory(basis, moves, origin = startPoint, distance = 24, count = 12) {
  const points = [origin];
  let [x, y] = origin;
  for (const move of moves) {
    const direction = basis[Math.abs(move) - 1] * Math.sign(move);
    const [u, v] = step(direction, distance);
    for (let i = 1; i <= count; i++) {
      const t = 0.5 - 0.5 * Math.cos((Math.PI * i) / count);
      points.push([Math.round(x + u * t), Math.round(y + v * t)]);
    }
    x += u;
    y += v;
  }
  return points;
}

function paint(image, x, y, r, g, b) {
  const p = 4 * (y * W + x);
  image[p] = r;
  image[p + 1] = g;
  image[p + 2] = b;
  image[p + 3] = 255;
}
const background = new Uint8ClampedArray(W * H * 4);
for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    const glow = Math.max(0, 1 - Math.hypot(x - 77, y - 38) / 84);
    const dot = x % 10 === 0 && y % 10 === 5 ? 26 : 0;
    const stripe = x % 10 === 0 || y % 10 === 5 ? 3 : 0;
    const lift = dot + stripe;
    paint(background, x, y, 11 + lift + glow * 9, 40 + lift + glow * 23, 44 + lift + glow * 22);
  }
}

function tile(a, cx, cy, r, kind, tint = 0) {
  for (let y = Math.max(0, Math.floor(cy - r)); y <= Math.min(H - 1, cy + r); y++) {
    for (let x = Math.max(0, Math.floor(cx - r)); x <= Math.min(W - 1, cx + r); x++) {
      const u = (x + 0.5 - cx) / r,
        v = (y + 0.5 - cy) / r;
      const dist = u * u + v * v;
      if (kind === 1) {
        if (Math.abs(u) + Math.abs(v) < 1.25) paint(a, x, y, 237, 164, 99);
      } else if (kind === 2) {
        if (Math.max(Math.abs(u), Math.abs(v)) < 0.78) paint(a, x, y, 124, 157, 227);
      } else if (dist <= 1) {
        const high = Math.max(0, 1 - Math.hypot(u + 0.25, v + 0.32));
        if ((u - 0.31) ** 2 + v * v < 0.03 || (u + 0.31) ** 2 + v * v < 0.03) paint(a, x, y, 15, 52, 47);
        else paint(a, x, y, 87 + 110 * high + tint, 204 + 48 * high + tint, 135 + 79 * high + tint);
      }
    }
  }
}

export function renderMarker([x, y], index = 0, opts = {}) {
  const data = background.slice();
  tile(data, 22 + Math.round(6 * Math.sin(index * 0.15)), 23, 5, 2);
  tile(data, 132, 69 + Math.round(8 * Math.cos(index * 0.18)), 5, 1);
  if (!opts.hidden) tile(data, x, y, opts.radius ?? 7, 0, opts.tint ?? 0);
  if (opts.block) tile(data, x, y, 11, 2);
  if (opts.twin) tile(data, opts.twin[0], opts.twin[1], 7, 0);
  return data;
}

export function anchor([x, y], radius = 7) {
  return [x, y, 2 * radius, 2 * radius];
}
