// SPDX-License-Identifier: GPL-3.0-only
//! Integer competition between a one-event parent and bounded two-event children.
//! No floating point, learned constants, event log or allocation.

const GAP: u8 = 255;
const CAP: usize = 8;
const ZERO: u8 = 0;

#[derive(Clone, Copy)]
struct Branch {
    key: u8,
    scores: [u8; 8],
    advantage: i8,
    enabled: bool,
}

impl Branch {
    const EMPTY: Self = Self {
        key: GAP,
        scores: [0; 8],
        advantage: 0,
        enabled: false,
    };
}

pub struct Model {
    last: u8,
    older: u8,
    age: u8,
    frequency: [u8; 8],
    states: [[u8; 8]; 8],
    waits: [u8; 4],
    durations: [[u8; 4]; 8],
    recent: [Branch; CAP],
}

fn credit<const N: usize>(row: &mut [u8; N], y: u8) {
    let slot = y as usize;
    if row[slot] >= 31 {
        for v in row.iter_mut() {
            *v /= 2;
        }
    }
    row[slot] += 1;
}

fn pick<const N: usize>(except: u8, primary: &[u8; N], tie: &[u8; N], last: &[u8; N]) -> u8 {
    // Only replace on a strict improvement. Ties keep the smallest id.
    let mut best = usize::from(except == 0);
    for j in 0..N {
        if j != except as usize
            && (primary[j], tie[j], last[j]) > (primary[best], tie[best], last[best])
        {
            best = j;
        }
    }
    best as u8
}

impl Model {
    pub const fn cold() -> Self {
        Self {
            last: GAP,
            older: GAP,
            age: 0,
            frequency: [0; 8],
            states: [[0; 8]; 8],
            waits: [0; 4],
            durations: [[0; 4]; 8],
            recent: [Branch::EMPTY; CAP],
        }
    }

    fn key(&self) -> u8 {
        if self.older == GAP {
            GAP
        } else {
            self.older * 8 + self.last
        }
    }

    fn location(&self) -> Option<usize> {
        let key = self.key();
        if key == GAP {
            None
        } else {
            self.recent.iter().position(|p| p.key == key)
        }
    }

    fn predict(&self) -> [u8; 2] {
        let x = self.last;
        let one = &self.states[x as usize];
        let parent = pick(x, one, &self.frequency, &[0; 8]);
        let popular = pick(x, &self.frequency, &[0; 8], &[0; 8]);
        let alternate = if let Some(index) = self.location() {
            let alt = self.recent[index];
            pick(x, &alt.scores, one, &self.frequency) << 3 | 64 | (u8::from(alt.enabled) << 7)
        } else {
            parent << 3
        };
        let delay = pick(GAP, &self.durations[x as usize], &self.waits, &[0; 4]);
        let usual = pick(GAP, &self.waits, &[0; 4], &[0; 4]);
        [
            parent | alternate,
            delay | (usual << 2) | (popular << 4) | (u8::from(self.older == GAP) << 7),
        ]
    }

    fn learn_pair(&mut self, y: u8) -> u8 {
        let key = self.key();
        if key == GAP {
            return ZERO;
        }
        // These counts still describe the forecast emitted at the last event.
        let prior = self.predict()[0];
        let parent = prior & 7;
        let mut change = ZERO;
        let (index, mut b) = if let Some(index) = self.location() {
            let mut b = self.recent[index];
            let child = (prior >> 3) & 7;
            b.advantage = (b.advantage + i8::from(child == y) - i8::from(parent == y)).min(3);
            if b.advantage <= -2 {
                self.recent.copy_within(index + 1..CAP, index);
                self.recent[CAP - 1] = Branch::EMPTY;
                return 5;
            }
            if !b.enabled && b.advantage >= 2 {
                b.enabled = true;
                change = 3;
            }
            if b.enabled && b.advantage <= 0 {
                b.enabled = false;
                change = 4;
            }
            (index, b)
        } else {
            if y == parent {
                return ZERO;
            }
            change = if self.recent[CAP - 1].key == GAP {
                1
            } else {
                2
            };
            (
                CAP - 1,
                Branch {
                    key,
                    ..Branch::EMPTY
                },
            )
        };
        credit(&mut b.scores, y);
        self.recent.copy_within(..index, 1);
        self.recent[0] = b;
        change
    }

    /// Consume one completed observation. Return the *next* prediction only
    /// when a confirmation is available. A break never creates a transition.
    pub fn observe(&mut self, flags: u8) -> Option<[u8; 3]> {
        if flags & 8 != 0 {
            self.last = GAP;
            self.older = GAP;
            self.age = 0;
        }
        self.age = self.age.saturating_add(1);
        if flags & 16 == 0 {
            return None;
        }
        let y = flags & 7;
        let mut change = ZERO;
        if self.last != GAP {
            change = self.learn_pair(y);
            let band = u8::from(self.age > 2) + u8::from(self.age > 4) + u8::from(self.age > 8);
            credit(&mut self.frequency, y);
            credit(&mut self.states[self.last as usize], y);
            credit(&mut self.waits, band);
            credit(&mut self.durations[self.last as usize], band);
        }
        self.age = 0;
        self.older = self.last;
        self.last = y;
        let [actions, times] = self.predict();
        let occupied = self.recent.iter().filter(|b| b.key != GAP).count();
        Some([actions, times, change | ((occupied as u8) << 3)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn confirm(m: &mut Model, y: u8) -> [u8; 3] {
        assert!(m.observe(y).is_none());
        m.observe(16 | y).unwrap()
    }

    #[test]
    fn starts_again_without_crossing_gaps() {
        let mut m = Model::cold();
        assert_eq!(confirm(&mut m, 0), [9, 144, 0]);
        let _ = confirm(&mut m, 7);
        assert_eq!(m.states[0][7], 1);
        assert_eq!(m.waits, [1, 0, 0, 0]);
        assert_eq!(m.observe(8 | 1), None);
        let alert = m.observe(16 | 1).unwrap();
        assert_ne!(alert[1] & 128, 0);
        assert_eq!(m.states[7], [0; 8]);
        assert_eq!(m.durations[7], [0; 4]);
        for _ in 0..500 {
            assert_eq!(m.observe(1), None);
        }
        let _ = confirm(&mut m, 2);
        assert_eq!(m.durations[1], [0, 0, 0, 1]);
    }

    #[test]
    fn saturated_votes_age_together() {
        let mut a = [31, 30, 1, 10];
        credit(&mut a, 0);
        assert_eq!(a, [16, 15, 0, 5]);
    }

    #[test]
    fn separate_histories_and_reuse_eight_slots() {
        let mut m = Model::cold();
        let mut promotions = 0;
        for y in [0, 1, 2, 1].into_iter().cycle().take(120) {
            let result = confirm(&mut m, y);
            promotions += u32::from(result[2] & 7 == 3);
        }
        assert!(promotions > 0);
        let mut evictions = 0;
        let mut seed = 17u32;
        for _ in 0..20000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let y = ((seed >> 24) as u8) % 7;
            let y = y + u8::from(y >= m.last);
            let [z, _, kind] = confirm(&mut m, y);
            evictions += u32::from(kind & 7 == 2);
            assert_ne!(z & 7, y);
            assert_ne!((z >> 3) & 7, y);
            assert!(kind >> 3 <= 8);
            for (i, b) in m.recent.iter().enumerate() {
                if b.key != GAP {
                    assert!(m.recent[..i].iter().all(|p| p.key != GAP && p.key != b.key));
                    assert!((-1..=3).contains(&b.advantage));
                    assert!(b.scores.iter().all(|p| *p <= 31));
                }
            }
        }
        assert!(evictions > 0);
        assert!(core::mem::size_of::<Model>() <= 208);
    }
}
