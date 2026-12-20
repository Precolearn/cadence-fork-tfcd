// SPDX-License-Identifier: GPL-3.0-only
//! A sensor tick consumes only a previous outcome. No current label enters the decision.
use crate::control::{Gate, Hot};
use crate::exchange::{Reader, Snapshot};
use crate::lane::{Event, Lane, Model};
use crate::motor::Point;

pub(crate) struct Actor {
    reader: Reader,
    snapshot: Snapshot,
    context: usize,
    count: usize,
    positive: [u64; 8],
    hot: [Hot; 8],
    fallback: Hot,
    ans: Gate,
    fast: f64,
    slow: f64,
    last_key: [f64; 16],
    last_x: [f64; 4],
    last_action: usize,
    last_votes: [f64; 2],
    last_release: u64,
    last_serial: u64,
    expected: u64,
    staged: bool,
    began_at: u64,
    sealed_at: u64,
    lease: u64,
    group_size: u64,
    uses_teacher: bool,
    detached: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Decision {
    pub serial: u64,
    pub observed: u64,
    pub observed_ns: u64,
    pub checksum: u64,
    pub changed: u64,
    pub context: u64,
    pub stage: u64,
    pub charge: u64,
    pub steps: u64,
    pub proposed: u64,
    pub local: u64,
    pub issued: u64,
    pub safe: u64,
    pub stamp: u64,
    pub margin: f64,
    pub bound_squared: f64,
}

impl Actor {
    pub const NEW: Self = Self {
        reader: Reader::new(),
        snapshot: Snapshot::ZERO,
        context: 0,
        count: 1,
        positive: [0; 8],
        hot: [Hot::ZERO; 8],
        fallback: Hot::ZERO,
        ans: Gate::START,
        fast: 0.,
        slow: 0.,
        last_key: [0.; 16],
        last_x: [0.; 4],
        last_action: 0,
        last_votes: [0.; 2],
        last_release: 0,
        last_serial: 0,
        expected: 0,
        staged: false,
        began_at: 0,
        sealed_at: 0,
        lease: 0,
        group_size: 0,
        uses_teacher: false,
        detached: false,
    };

    fn reset_group(&mut self) {
        self.context = 0;
        self.count = 1;
        self.hot.fill(Hot::ZERO);
        self.fallback = Hot::ZERO;
        self.positive.fill(0);
        self.ans = Gate::START;
        self.fast = 0.;
        self.slow = 0.;
        self.snapshot.serial = 0;
    }

    #[inline]
    fn votes(&self, context: usize, key: &[f64; 16], enabled: bool) -> [f64; 2] {
        let mut result = self.hot[context].votes(&key[..4]);
        if enabled {
            for (arm, score) in result.iter_mut().enumerate() {
                let mut sim = 0.;
                for (x, w) in key.iter().zip(self.snapshot.readout[context][arm]) {
                    sim += x * w;
                }
                *score += 4. * (sim * core::f64::consts::FRAC_1_SQRT_2 - 0.7).max(0.);
            }
        }
        result
    }

    fn feedback(&mut self, reward: bool, enabled: bool) -> bool {
        let a = self.last_action;
        let wrong = if reward {
            self.last_votes[a] < -0.2
        } else {
            self.last_votes[a] > 0.2
        };
        if wrong {
            let mut best = f64::NEG_INFINITY;
            let mut pick = self.context;
            for c in 0..self.count {
                if c != self.context {
                    let v = self.votes(c, &self.last_key, enabled);
                    let rating = if reward {
                        v[a]
                    } else {
                        (-v[a]).max(v[1 - a] - v[a].max(0.))
                    };
                    if rating > best {
                        best = rating;
                        pick = c;
                    }
                }
            }
            if best <= 0.2 && self.count < 8 {
                pick = self.count;
                self.count += 1;
            }
            self.context = pick;
        }
        let mut obs = [0.; 4];
        obs.copy_from_slice(&self.last_key[..4]);
        self.fallback.add(obs, a, reward);
        if wrong || self.ans.mode == 1 || self.votes(self.context, &self.last_key, enabled)[a] < 0.2
        {
            self.hot[self.context].add(obs, a, reward);
            self.positive[self.context] += u64::from(reward);
        }
        wrong
    }

    /// Safety: unique foreground endpoint for this initialized lane and ordered observation stream.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn begin(
        &mut self,
        pipe: &Lane,
        model: &Model,
        x: &[f64; 4],
        tick: u64,
        each: u64,
        released: u64,
        entered: u64,
        reward: u64,
        tau: u64,
        worker: bool,
        out: &mut Decision,
    ) -> i32 {
        if self.staged
            || tick != self.expected
            || tick == u64::MAX
            || each == 0
            || released <= self.last_release
            || released > entered
            || entered < self.sealed_at
            || tau == 0
            || !x.iter().all(|z| z.is_finite() && z.abs() <= 128.)
        {
            return 1;
        }
        let first = tick.is_multiple_of(each);
        if (first && reward != 2) || (!first && reward > 1) {
            return 2;
        }
        if tick == 0 {
            self.lease = tau;
            self.group_size = each;
            self.uses_teacher = worker;
        } else if (tau, each, worker) != (self.lease, self.group_size, self.uses_teacher) {
            return 9;
        }
        if first {
            self.reset_group();
        }
        *out = Decision::default();
        if worker
            && !self.detached
            && unsafe { self.reader.take(&pipe.snapshots, &mut self.snapshot) }
        {
            let v = &self.snapshot;
            if v.serial <= self.last_serial
                || v.observed >= tick
                || v.release_ns >= released
                || v.checksum != v.check_value()
            {
                return 3;
            }
            self.last_serial = v.serial;
            if v.observed / each != tick / each {
                self.snapshot.serial = 0;
            } else {
                out.changed = 1;
            }
        }
        let live = self.snapshot.serial != 0;
        if live {
            out.serial = self.snapshot.serial;
            out.observed = self.snapshot.observed;
            out.observed_ns = self.snapshot.release_ns;
            out.checksum = self.snapshot.checksum;
        }
        let mut fresh = live && entered - self.snapshot.release_ns <= tau;
        let mut wrong = false;
        if !first {
            wrong = self.feedback(reward == 1, fresh);
            if worker && !self.detached {
                let event = Event {
                    tick: tick - 1,
                    release: self.last_release,
                    group: tick / each,
                    x: self.last_x,
                    action: self.last_action as u64,
                    reward,
                    context: self.context as u64,
                };
                if !unsafe { pipe.enqueue(event) } {
                    // A missing lesson breaks the teacher's history. Detach for this
                    // entire session, including later groups. Never retry or rejoin.
                    self.detached = true;
                    self.snapshot.serial = 0;
                    *out = Decision::default();
                    fresh = false;
                }
            }
        }
        let w = if fresh {
            &self.snapshot.weights
        } else {
            &model.weights
        };
        let mut state = Point::ZERO;
        let mut key = [0.; 16];
        if !model.infer(x, w, &model.basis, &mut key, &mut state) {
            return 5;
        }
        let value = self.votes(self.context, &key, fresh);
        let local = self.fallback.votes(&key[..4]);
        let unsure = value[0].max(value[1]) <= 0.2 || self.positive[self.context] < 8;
        let stimulus = (if wrong { 1.63 } else { 0. }) + (if unsure { 0.96 } else { 0. });
        self.fast = 0.35 * self.fast + 0.65 * stimulus;
        self.slow = 0.97 * self.slow + 0.03 * stimulus;
        let u = self.fast - 0.12 * self.slow;
        let signal = if u >= 0.58 {
            2
        } else if u < 0.26 {
            0
        } else {
            1
        };
        let Some(next) = self.ans.next(signal) else {
            return 6;
        };
        self.ans = next;
        self.last_key = key;
        self.last_votes = value;
        self.last_x = *x;
        self.last_release = released;
        out.stage = self.ans.mode as u64;
        out.charge = self.ans.charge as u64;
        out.context = self.context as u64;
        out.steps = state.steps as u64;
        out.margin = value[1] + 0.12 * state.fired[1] - (value[0] + 0.12 * state.fired[0]);
        out.proposed = u64::from(out.margin > 0.);
        out.local = u64::from(local[1] > local[0]);
        out.safe = if self.detached {
            2
        } else {
            u64::from(worker && !fresh)
        };
        let d0 = state.motor[0] - state.previous[0];
        let d1 = state.motor[1] - state.previous[1];
        out.bound_squared = d0 * d0 + d1 * d1;
        self.began_at = entered;
        self.staged = true;
        0
    }

    pub(crate) fn seal(&mut self, now: u64, tau: u64, worker: bool, out: &mut Decision) -> i32 {
        if !self.staged || now < self.began_at || tau != self.lease || worker != self.uses_teacher {
            return 7;
        }
        out.stamp = now;
        if self.detached {
            out.safe = 2;
        } else if worker && (out.serial == 0 || now.saturating_sub(out.observed_ns) > tau) {
            out.safe = 1;
        }
        if out.safe != 0 {
            out.issued = out.local;
            self.last_votes = self.fallback.votes(&self.last_key[..4]);
            self.last_key[4..].fill(0.);
            out.margin = self.last_votes[1] - self.last_votes[0];
        } else {
            out.issued = out.proposed;
        }
        if out.issued > 1 {
            return 8;
        }
        self.last_action = out.issued as usize;
        self.sealed_at = now;
        self.expected += 1;
        self.staged = false;
        0
    }
}
