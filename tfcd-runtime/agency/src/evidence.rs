// SPDX-License-Identifier: GPL-3.0-only
//! Exact comparison of all suffix likelihood products up to 128 interventions.
const W: usize = 128;
pub const MAX_PAIRS: u64 = 1 << 32;
const BLOCK: u64 = 768;
const LIMBS: usize = 25; // 128 factors < 2^12 and a threshold < 2^63.

#[derive(Clone, Copy)]
struct Natural {
    data: [u64; LIMBS],
    used: usize,
}

impl Natural {
    fn new(v: u64) -> Self {
        let mut data = [0; LIMBS];
        data[0] = v;
        Self { data, used: 1 }
    }

    fn mul(&mut self, factor: u64) {
        let mut overflow = 0;
        for i in 0..self.used {
            let y = u128::from(self.data[i]) * u128::from(factor) + overflow;
            self.data[i] = y as u64;
            overflow = y >> 64;
        }
        if overflow > 0 {
            self.data[self.used] = overflow as u64;
            self.used += 1;
        }
    }

    fn at_least(&self, other: &Self) -> bool {
        if self.used != other.used {
            return self.used > other.used;
        }
        for i in (0..self.used).rev() {
            if self.data[i] != other.data[i] {
                return self.data[i] > other.data[i];
            }
        }
        true
    }
}

fn barrier(block: u64) -> u64 {
    // Two tests. Each spends 1/200 of total probability over all starts.
    200 * BLOCK * (block + 1) * (block + 2)
}

#[repr(C)]
pub struct Evidence {
    factors: [(u16, u16); W],
    next: usize,
    terms: usize,
    pub supported: bool,
}

impl Evidence {
    pub fn clear(&mut self) {
        self.terms = 0;
        self.supported = false;
    }

    // Counts are 1-based ordinals and never reset when a rule changes.
    pub fn observe(&mut self, factor: (u16, u16), count: u64) {
        self.factors[self.next] = factor;
        self.next = (self.next + 1) % W;
        self.terms = (self.terms + 1).min(W);
        self.supported = self.crosses(count);
    }

    fn crosses(&self, count: u64) -> bool {
        let mut numerator = Natural::new(1);
        let block = (count - 1) / BLOCK;
        let mut current = Natural::new(barrier(block));
        let previous_needed = count - (self.terms as u64) < block * BLOCK;
        let mut previous = Natural::new(barrier(block.saturating_sub(1)));
        for lag in 1..=self.terms {
            let (n, d) = self.factors[(self.next + W - lag) % W];
            if n != d {
                numerator.mul(n as u64);
                current.mul(d as u64);
                if previous_needed {
                    previous.mul(d as u64);
                }
            }
            let denominator = if count - (lag as u64) < block * BLOCK {
                &previous
            } else {
                &current
            };
            if numerator.at_least(denominator) {
                return true;
            }
        }
        false
    }
}

pub fn factor(scores: [u16; 4], selected: usize) -> (u16, u16) {
    let total = scores.iter().sum::<u16>();
    (total + 28 * scores[selected], 8 * total)
}

/// # Safety
/// Diagnostic seam. The input has exactly 2*len aligned, initialized 16-bit words.
#[no_mangle]
pub unsafe extern "C" fn tfcd_product(raw: *const u16, len: usize, ordinal: u64) -> i32 {
    if raw.is_null()
        || !raw.is_aligned()
        || !(1..=W).contains(&len)
        || !(len as u64..=MAX_PAIRS).contains(&ordinal)
    {
        return -1;
    }
    let mut ev = Evidence {
        factors: [(1, 1); W],
        next: len % W,
        terms: len,
        supported: false,
    };
    for (dst, src) in ev
        .factors
        .iter_mut()
        .zip(unsafe { core::slice::from_raw_parts(raw, len * 2) }.chunks_exact(2))
    {
        if !(1..4096).contains(&src[0]) || !(1..4096).contains(&src[1]) {
            return -1;
        }
        *dst = (src[0], src[1]);
    }
    i32::from(ev.crosses(ordinal))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_envelope() {
        assert!(barrier((MAX_PAIRS - 1) / BLOCK) < (1 << 63));
        let x = [4095u16; 2 * W];
        assert_eq!(unsafe { tfcd_product(x.as_ptr(), W, MAX_PAIRS) }, 0);
        for v in [[32, 1, 4, 1], [1, 2, 63, 42], [1; 4]] {
            let mut sum = 0;
            for a in 0..4 {
                let (n, d) = factor(v, a);
                assert!(n < 4096 && d < 4096);
                sum += n;
            }
            assert_eq!(sum, 4 * factor(v, 0).1);
        }
    }
}
