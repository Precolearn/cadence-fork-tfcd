// A bounded patch tracker. No DOM, files, model downloads or frame history.
export const WIDTH = 160,
  HEIGHT = 90;
const W = WIDTH,
  H = HEIGHT,
  G = 11,
  N = G * G;
const constrain = (x, low, high) => Math.max(low, Math.min(high, x));

function frameOK(a) {
  if (!(a instanceof Uint8ClampedArray) || a.length !== W * H * 4)
    throw new TypeError("expected a 160x90 RGBA image");
}

export class Tracker {
  constructor(adapt = true, conserve = true) {
    this.adapt = adapt;
    this.conserve = conserve;
    this.base = new Float32Array(3 * N);
    this.fast = new Float32Array(3 * N);
    this.weight = new Float32Array(N);
    this.ox = new Int32Array(N);
    this.oy = new Int32Array(N);
    this.total = 0;
    for (let i = 0; i < N; i++) {
      const u = (2 * ((i % G) + 0.5)) / G - 1,
        v = (2 * (Math.floor(i / G) + 0.5)) / G - 1;
      this.weight[i] = Math.exp(-1.7 * (u * u + v * v));
      this.total += this.weight[i];
    }
    this.order = Array.from({ length: N }, (_, i) => i).sort((i, j) => this.weight[j] - this.weight[i]);
    this.weight = Float32Array.from(this.order, (i) => this.weight[i]);
    this.ready = false;
    this.previous = new Uint8Array(3 * N);
  }
  // Estimate foreground odds from the seed and a ring outside it.
  describe(a) {
    const { x, y, w, h } = this;
    const pos = new Float32Array(512),
      neg = new Float32Array(512);
    let zp = 0,
      zn = 0;
    for (let j = Math.max(0, Math.floor(y - h)); j < Math.min(H, y + h); j++) {
      for (let i = Math.max(0, Math.floor(x - w)); i < Math.min(W, x + w); i++) {
        const dx = (2 * (i + 0.5 - x)) / w,
          dy = (2 * (j + 0.5 - y)) / h,
          p = 4 * (i + j * W);
        const k = (a[p] >> 5) * 64 + (a[p + 1] >> 5) * 8 + (a[p + 2] >> 5);
        const rr = dx * dx + dy * dy;
        if (rr < 1) {
          const count = 1 - 0.72 * rr;
          pos[k] += count;
          zp += count;
        } else if (Math.max(Math.abs(dx), Math.abs(dy)) > 1.06) {
          neg[k]++;
          zn++;
        }
      }
    }
    const table = new Int16Array(512);
    for (let k = 0; k < 512; k++) {
      const u = pos[k] / Math.max(1, zp),
        v = neg[k] / Math.max(1, zn);
      table[k] = Math.round((16384 * (u - v)) / (u + v + 0.004));
    }
    this.table = table;
    this.masses = new Int32Array((W + 1) * (H + 1));
    this.image(a, this.conserve ? 0 : W);
    this.strength = Math.max(0, this.color(x, y, w, h));
  }
  // Quantized scores make the prefix sums independent of crop origin:
  // 160*90*16384 < 2^31. A box sum is four integer table reads.
  image(a, range) {
    const t = this.table,
      arr = this.masses;
    // The search grid, velocity, both refinements and the largest local ring.
    const dx = Math.ceil(0.86 * this.w) + range + 3 + Math.abs(Math.round(this.vx));
    const dy = Math.ceil(0.86 * this.h) + range + 3 + Math.abs(Math.round(this.vy));
    const x0 = Math.max(0, this.x - dx),
      y0 = Math.max(0, this.y - dy);
    const x1 = Math.min(W, this.x + dx + 1),
      y1 = Math.min(H, this.y + dy + 1);
    arr.fill(0, (W + 1) * y0 + x0, (W + 1) * y0 + x1 + 1);
    for (let j = y0; j < y1; j++) {
      let row = 0;
      arr[(W + 1) * (j + 1) + x0] = 0;
      for (let i = x0; i < x1; i++) {
        const p = (i + j * W) * 4,
          q = i + (W + 1) * j;
        row += t[(a[p] >> 5) * 64 + (a[p + 1] >> 5) * 8 + (a[p + 2] >> 5)];
        arr[q + W + 2] = row + arr[q + 1];
      }
    }
    return (x1 - x0) * (y1 - y0);
  }
  mass(x, y, w, h) {
    const l = constrain(Math.round(x - w / 2), 0, W - 1),
      r = constrain(Math.round(x + w / 2), l + 1, W);
    const u = constrain(Math.round(y - h / 2), 0, H - 1),
      d = constrain(Math.round(y + h / 2), u + 1, H);
    const a = this.masses,
      top = u * (W + 1),
      bottom = d * (W + 1);
    return (a[bottom + r] - a[bottom + l] - a[top + r] + a[top + l]) / ((r - l) * (d - u) * 16384);
  }
  color(x, y, w, h) {
    const inner = this.mass(x, y, 0.82 * w, 0.82 * h);
    const all = this.mass(x, y, 1.55 * w, 1.55 * h);
    return inner - 0.77 * all;
  }
  layout(w, h) {
    this.w = w;
    this.h = h;
    for (let i = 0; i < N; i++) {
      const idx = this.order[i];
      this.ox[i] = Math.floor(w * (((idx % G) + 0.5) / G - 0.5));
      this.oy[i] = Math.floor(h * ((Math.floor(idx / G) + 0.5) / G - 0.5));
    }
  }
  remember(a, x, y, rate) {
    const { ox, oy, base, fast } = this;
    for (let i = 0; i < N; i++) {
      const p = 4 * (constrain(x + ox[i], 0, W - 1) + W * constrain(y + oy[i], 0, H - 1));
      for (let k = 0; k < 3; k++) {
        const j = 3 * i + k;
        if (rate === 1) base[j] = fast[j] = a[p + k];
        else fast[j] += rate * (a[p + k] - fast[j]);
      }
    }
  }
  error(a, x, y, anchor, offset = 0, best = Infinity) {
    const { ox, oy, base, fast, weight } = this;
    // Nonnegative residuals, positive weights and a fixed per-candidate
    // offset make every partial sum a lower bound. Ties keep the first.
    let s = 0;
    for (let i = 0; i < N; i++) {
      if (this.conserve && (i & 7) === 0 && s / (3 * this.total) + offset >= best) {
        this.compared += i;
        return Infinity;
      }
      const p = 4 * (constrain(x + ox[i], 0, W - 1) + W * constrain(y + oy[i], 0, H - 1));
      const j = 3 * i,
        r = a[p],
        g = a[p + 1],
        b = a[p + 2];
      const orig = Math.abs(r - base[j]) + Math.abs(g - base[j + 1]) + Math.abs(b - base[j + 2]);
      const recent = Math.abs(r - fast[j]) + Math.abs(g - fast[j + 1]) + Math.abs(b - fast[j + 2]);
      s += weight[i] * (Math.min(orig, 330) * anchor + Math.min(recent, 330) * (1 - anchor));
    }
    this.compared += N;
    return s / (3 * this.total);
  }
  mark(a, box) {
    frameOK(a);
    if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite))
      throw new TypeError("invalid seed");
    const [cx, cy, w, h] = box;
    if (cx < 0 || cy < 0 || cx >= W || cy >= H || w <= 0 || h <= 0 || w > W || h > H)
      throw new RangeError("seed outside sensor");
    this.x = constrain(Math.round(cx), 0, W - 1);
    this.y = constrain(Math.round(cy), 0, H - 1);
    this.vx = 0;
    this.vy = 0;
    this.lost = 0;
    this.compared = 0;
    this.layout(w, h);
    this.describe(a);
    this.origW = w;
    this.origH = h;
    this.remember(a, this.x, this.y, 1);
    this.refresh(a, this.x, this.y);
    const scores = [];
    for (let k = 0; k < 8; k++) {
      const u = this.x + Math.round(Math.max(4, 0.8 * w) * Math.cos((Math.PI * k) / 4));
      const v = this.y + Math.round(Math.max(4, 0.8 * h) * Math.sin((Math.PI * k) / 4));
      if (u >= 0 && v >= 0 && u < W && v < H) scores.push(this.error(a, u, v, 1));
    }
    scores.sort((a, b) => a - b);
    this.contrast =
      scores[Math.floor(scores.length / 2)] ??
      this.error(a, this.x + Math.max(5, Math.round(0.42 * w)), this.y, 1);
    this.limit = constrain(this.contrast * 0.93, 24, 74);
    this.ready = true;
    return { box: [this.x, this.y, this.w, this.h], contrast: this.contrast };
  }
  // The anchor for sleeping is the last searched patch. Never replace it while quiet:
  // successive one-bit changes must accumulate and eventually wake the search.
  quiet(a) {
    const { ox, oy, previous, x, y } = this;
    let s = 0;
    for (let i = 0; i < N; i++) {
      const p = 4 * (constrain(x + ox[i], 0, W - 1) + W * constrain(y + oy[i], 0, H - 1)),
        j = 3 * i;
      s +=
        Math.abs(a[p] - previous[j]) +
        Math.abs(a[p + 1] - previous[j + 1]) +
        Math.abs(a[p + 2] - previous[j + 2]);
      if (s > 3 * N * 2.0) return false;
    }
    return true;
  }
  refresh(a, x, y) {
    const { ox, oy, previous } = this;
    for (let i = 0; i < N; i++) {
      const p = 4 * (constrain(x + ox[i], 0, W - 1) + W * constrain(y + oy[i], 0, H - 1)),
        j = 3 * i;
      previous[j] = a[p];
      previous[j + 1] = a[p + 1];
      previous[j + 2] = a[p + 2];
    }
    this.skipped = 0;
  }
  see(a) {
    if (!this.ready) throw Error("select a target first");
    frameOK(a);
    this.compared = 0;
    if (this.contrast >= 4 && this.lost === 0 && this.skipped < 24 && this.quiet(a)) {
      this.skipped++;
      this.vx *= 0.38;
      this.vy *= 0.38;
      return {
        box: [this.x, this.y, this.w, this.h],
        tried: 0,
        lost: 0,
        quiet: true,
        pixels: 0,
        compared: 0,
      };
    }
    const radius = Math.min(21, 8 + 3 * this.lost);
    const pixels = this.image(a, this.conserve ? radius : W);
    // Keep the first selection dominant, particularly after losing sight of it.
    const anchor = this.adapt ? (this.lost > 0 ? 0.86 : 0.72) : 1;
    const x0 = this.x,
      y0 = this.y,
      px = Math.round(x0 + this.vx),
      py = Math.round(y0 + this.vy);
    let best = Infinity,
      x = x0,
      y = y0,
      d = Infinity,
      tried = 0;
    const oldW = this.w,
      oldH = this.h;
    let scale = 1,
      chosen = 1;
    const consider = (u, v) => {
      if (u < 0 || u >= W || v < 0 || v >= H) return;
      tried++;
      const tint = this.color(u, v, this.w, this.h);
      const offset =
        10 * Math.abs(scale - 1) +
        14 * Math.max(0, Math.log(this.origW / this.w)) -
        92 * (tint - 0.35 * Math.max(0, tint - this.strength)) +
        0.36 * Math.sqrt((u - px) ** 2 + (v - py) ** 2) +
        0.09 * Math.sqrt((u - x0) ** 2 + (v - y0) ** 2);
      const raw = this.error(a, u, v, anchor, offset, best),
        score = raw + offset;
      if (score < best) {
        best = score;
        x = u;
        y = v;
        d = raw;
        chosen = scale;
      }
    };
    consider(x0, y0);
    if (this.lost > 0 || d > 1.8) {
      consider(px, py);
      const step = this.lost > 2 ? 3 : 2;
      for (let j = -radius; j <= radius; j += step)
        for (let i = -radius; i <= radius; i += step) consider(px + i, py + j);
      const fx = x,
        fy = y;
      for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) consider(fx + i, fy + j);
    }
    if (d > 1.8 && this.lost === 0) {
      const fx = x,
        fy = y;
      for (const factor of [1.09, 0.92]) {
        const w = oldW * factor,
          h = oldH * factor;
        if (w > W || h > H || w < 3 || h < 3 || w > this.origW * 3.2 || w < this.origW * 0.48) continue;
        scale = factor;
        this.layout(w, h);
        for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) consider(fx + i, fy + j);
      }
      this.layout(oldW * chosen, oldH * chosen);
    }
    const color = this.color(x, y, this.w, this.h);
    if (
      d > this.limit ||
      this.contrast < 4 ||
      (this.strength > 0.18 && color < this.strength * 0.23 && d > 18)
    ) {
      this.layout(oldW, oldH);
      this.lost = Math.min(this.lost + 1, 20);
      this.vx *= 0.65;
      this.vy *= 0.65;
      return { box: null, tried, lost: this.lost, error: d, color, pixels, compared: this.compared };
    }
    this.vx = constrain(0.38 * this.vx + 0.62 * (x - x0), -7, 7);
    this.vy = constrain(0.38 * this.vy + 0.62 * (y - y0), -7, 7);
    if (this.adapt && d < this.limit * 0.91 && this.lost === 0) this.remember(a, x, y, 0.6);
    this.lost = 0;
    this.x = x;
    this.y = y;
    this.refresh(a, x, y);
    return {
      box: [x, y, this.w, this.h],
      tried,
      lost: 0,
      error: d,
      color,
      pixels,
      compared: this.compared,
    };
  }
}
