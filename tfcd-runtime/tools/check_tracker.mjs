// Offline mocks only. This test has no browser, media device or permission prompt.
import assert from "node:assert/strict";
import { CameraFeed, CAMERA_MS } from "../src/tfcd/lab_ui/camera.js";
import { Tracker, WIDTH, HEIGHT } from "../src/tfcd/lab_ui/tracker.js";
import { renderMarker, trajectory, anchor, ORIENTATIONS } from "../src/tfcd/lab_ui/marker.js";

function postponed() {
  let resolve;
  const promise = new Promise((r) => {
    resolve = r;
  });
  return { promise, resolve };
}
function virtualTrack() {
  const v = {
    ended: null,
    stops: 0,
    readyState: "live",
    addEventListener(event, f) {
      assert.equal(event, "ended");
      v.ended = f;
    },
    stop() {
      v.stops++;
      v.readyState = "ended";
    },
  };
  return { v, getTracks: () => [v], getVideoTracks: () => [v] };
}
let muted = 0;
const view = { hidden: false };
const player = { srcObject: null, play: async () => {} };
const timers = new Map();
let id = 0;
const lease = new CameraFeed(player, view, () => muted++, {
  setTimeout(f, t) {
    assert.equal(t, 120000);
    timers.set(++id, f);
    return id;
  },
  clearTimeout(key) {
    timers.delete(key);
  },
});
assert.equal(CAMERA_MS, 120000);
assert.equal(lease.stream, null);
let requests = 0;
function fake(get) {
  return {
    getUserMedia: async (c) => {
      requests++;
      assert.equal(c.audio, false);
      assert.equal(c.video.frameRate.max, 25);
      return get();
    },
  };
}
view.hidden = true;
assert.equal(await lease.open(fake(() => {})), null);
assert.equal(requests, 0);
view.hidden = false;
await assert.rejects(
  lease.open(
    fake(() => {
      throw new Error("denied");
    }),
  ),
  /denied/,
);
assert.equal(lease.stream, null);
assert.equal(lease.pending, false);
const pending = postponed(),
  old = virtualTrack(),
  other = virtualTrack();
const request = lease.open(fake(() => pending.promise));
assert.equal(await lease.open(fake(() => other)), null);
lease.close();
assert.equal(await lease.open(fake(() => other)), other);
pending.resolve(old);
assert.equal(await request, null);
assert.equal(old.v.stops, 1);
assert.equal(player.srcObject, other);
const timer = [...timers.values()][0];
timer();
assert.equal(other.v.stops, 1);
assert.equal(muted, 1);
assert.equal(timers.size, 0);
assert.equal(player.srcObject, null);
const current = virtualTrack();
await lease.open(fake(() => current));
other.v.ended();
timer();
assert.equal(lease.stream, current);
current.v.ended();
assert.equal(current.v.stops, 1);
assert.equal(muted, 2);
const late = virtualTrack(),
  playing = postponed(),
  go = postponed();
player.play = async () => {
  playing.resolve(true);
  await go.promise;
};
const q = lease.open(fake(() => late));
await playing.promise;
lease.close();
go.resolve(true);
assert.equal(await q, null);
assert.equal(late.v.stops, 1);
assert.equal(player.srcObject, null);
const faulty = virtualTrack();
player.play = async () => {
  throw new Error("play failed");
};
await assert.rejects(lease.open(fake(() => faulty)), /play failed/);
assert.equal(faulty.v.stops, 1);
assert.equal(timers.size, 0);
const hidden = virtualTrack();
player.play = async () => {
  view.hidden = true;
};
assert.equal(await lease.open(fake(() => hidden)), null);
assert.equal(hidden.v.stops, 1);
assert.equal(muted, 3);
assert.equal(player.srcObject, null);

const dims = WIDTH * HEIGHT;
const tracker = new Tracker();
const flat = new Uint8ClampedArray(dims * 4);
assert.throws(() => tracker.see(flat));
assert.throws(() => tracker.mark(flat, [0, 0, 0, 0]));
assert.throws(() => tracker.mark(new Uint8ClampedArray(2), [9, 9, 8, 8]));
assert.throws(() => tracker.mark(flat, [11, 21, NaN, 10]));
tracker.mark(flat, [40, 40, 8, 8]);
assert.equal(tracker.see(flat).box, null);
const start = [80, 45];
const first = renderMarker(start);
tracker.mark(first, anchor(start));
for (let i = 0; i < 24; i++) assert.equal(tracker.see(first).quiet, true);
assert.equal(tracker.see(first).tried, 1);
const small = Uint8ClampedArray.from(first, (x) => Math.min(255, x + 1));
assert.equal(tracker.see(small).quiet, true);
const larger = Uint8ClampedArray.from(first, (x) => Math.min(255, x + 3));
assert.ok(tracker.see(larger).tried > 0);
for (const basis of ORIENTATIONS) {
  const path = trajectory(basis, [1, 2, -1, -2]);
  const target = new Tracker(false);
  target.mark(first, anchor(start));
  for (let i = 1; i < path.length; i++) {
    const follow = target.see(renderMarker(path[i], i));
    assert.deepEqual(follow.box.slice(0, 2), path[i]);
  }
  assert.equal(target.see(renderMarker(start, 8, { hidden: true })).box, null);
  assert.deepEqual(target.see(first).box.slice(0, 2), start);
}
let n = 1834;
const rnd = (m) => {
  n = (Math.imul(n, 1664525) + 1013904223) >>> 0;
  return n % m;
};
const tests = [
  [0, 0, 4, 4],
  [159.88, 89.98, 10, 4],
  [0, 89, 15, 9],
  [159, 0, 12, 15],
  [80, 45, 160, 90],
];
for (let i = 0; i < 35; i++) tests.push([rnd(WIDTH), rnd(HEIGHT), 0.25 + rnd(113), 0.75 + rnd(83)]);
let calls = 0;
for (const adapt of [false, true]) {
  for (const seed of tests) {
    const a = new Tracker(adapt, true),
      b = new Tracker(adapt, false);
    const frame = new Uint8ClampedArray(dims * 4);
    for (let j = 0; j < 18; j++) {
      for (let k = 0; k < frame.length; k++) frame[k] = rnd(65536) >>> 8;
      if (!j) {
        assert.deepEqual(a.mark(frame, seed), b.mark(frame, seed));
        continue;
      }
      const { compared, pixels, ...left } = a.see(frame);
      const { compared: full, pixels: all, ...right } = b.see(frame);
      assert.deepEqual(left, right);
      assert.ok(pixels <= all && compared <= full);
      calls++;
    }
  }
}
console.log(
  "Camera cancellation, delayed permissions, visual abstention, idle and exact search OK",
  calls,
);
