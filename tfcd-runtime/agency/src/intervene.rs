// SPDX-License-Identifier: GPL-3.0-only
use crate::evidence::{factor, Evidence, MAX_PAIRS};
use crate::memory::{Map, NONE};
use crate::{Eye, Stream};

#[repr(C)]
pub struct Pair {
    rng: Stream,
    previous: Eye,
    key_a: usize,
    key_b: usize,
    phase: u8,
    // Use alignment space before the u64s. Rolling windows are 32 blanks and 128 keys.
    blanks: u8,
    keys: u8,
    review_due: bool,
    null_changes: u32,
    pub starts: u64,
    endpoints: [Eye; 4],
    precise: [bool; 4],
    pending_reset: bool,
    one: Evidence,
    two: Evidence,
    returns: [[u64; 2]; 16],
    home: [Eye; 16],
    different_origins: bool,
    scheduled: bool,
    wait: u8,
    after_blank: bool,
    quota_until: u64,
    next_micro: u64,
    latest_probe: u64,
    predictions: [u32; 4],
    key_changes: [u32; 4],
    pub treatment: u32,
}

impl Pair {
    fn nibble(&mut self, draw: Option<extern "C" fn() -> u32>) -> Option<usize> {
        let v = match draw {
            Some(source) => source() as usize,
            None => (self.rng.next() >> 60) as usize,
        };
        (v < 16).then_some(v)
    }

    fn separated(&self) -> bool {
        self.blanks >= 16
            && self.keys >= 16
            && self.null_changes.count_ones() * 8 <= u32::from(self.blanks)
            && self.key_changes.iter().map(|x| x.count_ones()).sum::<u32>() * 3
                >= u32::from(self.keys) * 2
    }

    // A revoked map needs one S2 review after evidence is rebuilt, even if all
    // cheap one-step links have since been explored. Charge a normal awake tick.
    pub fn needs_review(&self, progress: f64) -> bool {
        self.review_due && self.certified() && !self.pending_reset && progress > 0.
    }

    pub fn setup(&mut self, seed: &[u64], spent: u64, treatment: u32) {
        self.rng.seed(seed);
        self.starts = spent;

        self.treatment = treatment;
    }

    pub fn exhausted(&self) -> bool {
        self.phase == 0 && self.starts >= MAX_PAIRS
    }

    pub fn certified(&self) -> bool {
        match self.treatment {
            0 => true,
            1 => self.one.supported,
            3 => {
                self.one.supported
                    && self.two.supported
                    && self.different_origins
                    && self.separated()
            }
            _ => self.one.supported && self.two.supported && self.different_origins,
        }
    }

    fn score_last(&mut self, at: &Eye) -> (u16, u16, bool) {
        let mut matched = 0;
        for (a, b) in self.previous.iter().zip(at) {
            matched += usize::from((a - b).abs() < 0.021);
        }
        let hit = usize::from(matched >= 10);
        let scores = core::array::from_fn(|a| {
            let count = self.returns[4 * a + self.key_b];
            let rate = |scale: u64| (scale * (count[hit] + 1) / (count[0] + count[1] + 2)) as u16;
            if self.precise[a] {
                let close = self.endpoints[a]
                    .iter()
                    .zip(at)
                    .filter(|(x, y)| (*x - *y).abs() < 0.021)
                    .count();
                if close >= 10 {
                    56 + rate(7)
                } else {
                    1 + rate(3)
                }
            } else {
                1 + rate(22)
            }
        });
        let result = factor(scores, self.key_a);
        let k = 4 * self.key_a + self.key_b;
        // A two-key display has one terminal colour per pair. Require the same
        // ordered pair to return to distinguishable origins, using endpoints only.
        if hit == 1 {
            if self.returns[k][1] == 0 {
                self.home[k] = self.previous;
            } else {
                let distinct = self.home[k]
                    .iter()
                    .zip(&self.previous)
                    .filter(|(a, b)| (*a - *b).abs() > 0.070)
                    .count();
                self.different_origins |= distinct >= 10;
            }
        }
        self.returns[k][hit] += 1;
        self.two.observe(result, self.starts);
        (result.0, result.1, hit != 0)
    }

    // The second action is committed at t. Neither the midpoint's observation nor
    // the first test can change the two-step bet, inclusion, or final key.
    pub fn observe(
        &mut self,
        x: &Eye,
        here: usize,
        matched: bool,
        shock: bool,
        details: &mut [u64; 12],
    ) {
        if self.treatment == 0 {
            return;
        }
        self.pending_reset |= self.certified() && shock;
        if self.treatment == 3 && (self.after_blank || self.phase == 1) {
            let changed = u32::from(
                self.previous
                    .iter()
                    .zip(x)
                    .filter(|(a, b)| (*a - *b).abs() > 0.07)
                    .count()
                    >= 10,
            );
            if self.after_blank {
                self.null_changes = (self.null_changes << 1) | changed;
                self.blanks = (self.blanks + 1).min(32);
                self.after_blank = false;
            } else {
                let mut carry = changed;
                for word in &mut self.key_changes {
                    let high = *word >> 31;
                    *word = (*word << 1) | carry;
                    carry = high;
                }
                self.keys = (self.keys + 1).min(128);
            }
        }
        if self.phase == 1 {
            let score = self.predictions.map(|candidate| {
                let candidate = candidate as usize;
                if candidate == NONE {
                    4
                } else if matched && candidate == here {
                    32
                } else {
                    1
                }
            });
            let (n, d) = factor(score, self.key_a);
            self.one.observe((n, d), self.starts);
            details[0] = n as u64;
            details[1] = d as u64;
        } else if self.phase == 2 {
            let (n, d, hit) = self.score_last(x);
            details[2] = n as u64;
            details[3] = d as u64;
            details[4] = if hit { 2 } else { 1 };
            self.phase = 0;
        }
        if self.phase == 0 && self.pending_reset {
            self.one.clear();
            self.two.clear();
            self.returns.fill([0; 2]);
            self.different_origins = false;
            self.keys = 0;
            self.blanks = 0;
            self.null_changes = 0;
            self.key_changes = [0; 4];
            self.review_due = self.treatment == 3;
            self.pending_reset = false;
            details[5] = 1;
        }
        details[6] = u64::from(self.one.supported);
        details[7] = u64::from(self.two.supported);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decide(
        &mut self,
        x: &Eye,
        map: &Map,
        here: usize,
        t: u64,
        progress: f64,
        aroused: bool,
        plan: usize,
        details: &mut [u64; 12],
        draw: Option<extern "C" fn() -> u32>,
    ) -> Option<(usize, u64)> {
        let active = aroused && progress > 0. && self.certified() && !self.pending_reset;
        if self.treatment == 0 {
            return Some((plan, 2 * u64::from(aroused)));
        }
        let choice;
        if self.phase == 1 {
            self.phase = 2;
            choice = self.key_b;
            details[8] = 2;
        } else {
            let unverified = !self.certified();
            let probe = if unverified {
                progress > 0. || aroused || t >= self.next_micro
            } else {
                t >= self.latest_probe + 12
            };
            if (probe || self.scheduled) && self.starts < MAX_PAIRS {
                // Decide on the delay first. A separate, fresh draw for A,B comes
                // only AFTER all null observations. Never skip B or a bad outcome.
                if self.treatment == 3 && !self.scheduled {
                    self.scheduled = true;
                    self.wait = (self.nibble(draw)? & 3) as u8;
                }
                if self.wait > 0 {
                    self.wait -= 1;
                    self.previous = *x;
                    self.after_blank = true;
                    details[8] = 3;
                    details[10] = self.starts;
                    details[11] = u64::from(self.certified() && !self.pending_reset);
                    return Some((4, 0));
                }
                self.scheduled = false;
                let pair = self.nibble(draw)?;
                self.starts += 1;
                self.latest_probe = t;
                const _: () = assert!(NONE <= u32::MAX as usize);
                self.predictions = map.links[here].map(|index| index as u32);
                self.previous = *x;
                self.key_a = pair >> 2;
                self.key_b = pair & 3;
                for a in 0..4 {
                    let middle = self.predictions[a] as usize;
                    let end = if middle == NONE {
                        NONE
                    } else {
                        map.links[middle][self.key_b]
                    };
                    self.precise[a] = end != NONE;
                    if self.precise[a] {
                        self.endpoints[a] = map.codes[end];
                    }
                }
                self.phase = 1;
                choice = self.key_a;
                details[8] = 1;
                details[9] = pair as u64;
                if unverified && t >= self.next_micro {
                    self.quota_until = t + 2;
                    self.next_micro = t + 96;
                }
            } else {
                choice = plan;
            }
        }
        details[10] = self.starts;
        details[11] = u64::from(self.certified() && !self.pending_reset);
        let tier = if active {
            self.review_due = false;
            2
        } else if t < self.quota_until {
            1
        } else {
            0
        };
        Some((choice, tier))
    }
}
