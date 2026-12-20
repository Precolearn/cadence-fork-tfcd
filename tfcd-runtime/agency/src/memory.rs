// SPDX-License-Identifier: GPL-3.0-only
use crate::{Stream, D};
pub const K: usize = 192;
pub const NONE: usize = K;
const WINDOW: usize = 64;
type Eye = [f64; D];

#[repr(C)]
pub struct Map {
    ring: [Eye; WINDOW],
    len: usize,
    pointer: usize,
    pub codes: [Eye; K],
    pub mean: [Eye; K],
    pub visits: [u64; K],
    last: [u64; K],
    pub tick: u64,
    pub used: usize,
    pub resume: f64,
    pub links: [[usize; 4]; K],
    pub count: [[u64; 4]; K],
    plan: [(usize, usize); K],
    moves: usize,
}
impl Map {
    pub fn reset(&mut self) {
        self.links.fill([NONE; 4]);
    }
    fn revisited(&mut self, x: &Eye) -> bool {
        // Return whether a close row predates the most recent departure.
        // Looking back, newest first, is equivalent to the Python lag test.
        let mut departed = false;
        let mut valid = false;
        for lag in 1..=self.len {
            let y = &self.ring[(self.pointer + WINDOW - lag) % WINDOW];
            let mut close = 0;
            let mut far = 0;
            for j in 0..D {
                let q = (x[j] - y[j]).abs();
                close += (q < 0.019) as u32;
                far += (q > 0.070) as u32;
            }
            if departed && close >= 10 {
                valid = true;
                break;
            }
            departed |= far >= 10;
        }
        self.resume = 0.78 * self.resume + if valid { 0.22 } else { 0. };
        self.ring[self.pointer] = *x;
        self.pointer = (self.pointer + 1) % WINDOW;
        self.len = (self.len + 1).min(WINDOW);
        valid
    }
    pub fn read(&mut self, x: &Eye) -> (usize, bool, bool, bool) {
        let revisit = self.revisited(x);
        let mut hit = NONE;
        let mut best = 9;
        for k in 0..self.used {
            let mut matches = 0;
            for (&known, &actual) in self.codes[k].iter().zip(x) {
                matches += ((known - actual).abs() < 0.021) as u32;
            }
            if matches > best {
                best = matches;
                hit = k;
            }
        }
        let repeat = hit != NONE;
        let mut evicted = false;
        if !repeat {
            if self.used < K {
                hit = self.used;
                self.used += 1;
            } else {
                hit = 0;
                for j in 1..K {
                    if self.last[j] < self.last[hit] {
                        hit = j;
                    }
                }
                self.visits[hit] = 0;
                self.mean[hit] = [0.; D];
                self.count[hit] = [0; 4];
                self.links[hit] = [NONE; 4];
                evicted = true;
                for i in 0..self.used {
                    for j in 0..4 {
                        if self.links[i][j] == hit {
                            self.count[i][j] = 0;
                            self.links[i][j] = NONE;
                        }
                    }
                }
            }
            self.codes[hit] = *x;
            self.mean[hit] = *x;
        }
        self.last[hit] = self.tick;
        self.tick += 1;
        self.visits[hit] += 1;
        for (mean, &value) in self.mean[hit].iter_mut().zip(x) {
            *mean += (value - *mean) / (self.visits[hit] as f64);
        }
        (hit, repeat, revisit, evicted)
    }
    pub fn frontier(&self, here: usize) -> bool {
        if self.count[here].contains(&0) {
            return true;
        }
        if !self.count[..self.used].iter().any(|row| row.contains(&0)) {
            return false;
        }
        let mut seen = [false; K];
        let mut queue = [0; K];
        seen[here] = true;
        queue[0] = here;
        let mut n = 1;
        for _ in 0..K {
            if n == 0 {
                break;
            }
            n -= 1;
            for &j in &self.links[queue[n]] {
                if j != NONE && !seen[j] {
                    if self.count[j].contains(&0) {
                        return true;
                    }
                    seen[j] = true;
                    queue[n] = j;
                    n += 1;
                }
            }
        }
        false
    }
    pub fn exploration(&self) -> (f64, f64) {
        let mut min = u64::MAX;
        let mut max = 0;
        let mut open = 0;
        for k in 0..self.used {
            min = min.min(self.visits[k]);
            max = max.max(self.visits[k]);
            for j in 0..4 {
                open += (self.count[k][j] < 2) as u32;
            }
        }
        let imbalance = (((max - min) as f64 - 2.) / 6.).clamp(0., 1.);
        let uncertainty = (5. * ((open as f64) / ((self.used * 4) as f64))).min(1.);
        (imbalance, uncertainty)
    }

    fn route(&mut self, here: usize, rng: &mut Stream) {
        let mut queue = [0; K];
        let mut parent = [NONE; K];
        let mut depth = [0; K];
        let mut from = [0; K];
        let mut stop = here;
        let mut best = 0.;
        let mut tail = 1;
        queue[0] = here;
        parent[here] = here;
        for head in 0..K {
            if head == tail {
                break;
            }
            let u = queue[head];
            let mut which = [0; 4];
            let mut n = 0;
            for i in 0..4 {
                if self.count[u][i] == 0 {
                    which[n] = i;
                    n += 1;
                }
            }
            if n > 0 {
                stop = u;
                self.plan[0] = (stop, which[rng.pick(n)]);
                self.moves = 1;
                break;
            }
            if u != here {
                let gain = (self.visits[here] as f64 - self.visits[u] as f64)
                    / (1. + 0.18 * depth[u] as f64);
                if gain > best {
                    stop = u;
                    best = gain;
                }
            }
            for i in 0..4 {
                let v = self.links[u][i];
                if v != NONE && parent[v] == NONE {
                    parent[v] = u;
                    from[v] = i;
                    depth[v] = depth[u] + 1;
                    queue[tail] = v;
                    tail += 1;
                }
            }
        }
        for _ in 0..K {
            if stop == here {
                break;
            }
            self.plan[self.moves] = (parent[stop], from[stop]);
            self.moves += 1;
            stop = parent[stop];
        }
    }

    pub fn decide(&mut self, here: usize, awake: bool, rng: &mut Stream) -> usize {
        if self.moves > 0 && self.plan[self.moves - 1].0 != here {
            self.moves = 0;
        }
        if awake && self.moves == 0 {
            self.route(here, rng);
        }
        if self.moves > 0 {
            self.moves -= 1;
            return self.plan[self.moves].1;
        }
        let mut low = f64::INFINITY;
        let mut choice = 0;
        for i in 0..4 {
            let v = self.count[here][i] as f64 + rng.unit() * 0.02;
            if v < low {
                choice = i;
                low = v;
            }
        }
        choice
    }
    pub fn interrupt(&mut self) {
        self.moves = 0;
    }
}
