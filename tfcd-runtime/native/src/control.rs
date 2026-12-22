// SPDX-License-Identifier: GPL-3.0-only
//! Energy-limited arousal and finite local recall.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Gate {
    pub mode: u32,
    pub charge: u32,
    pub age: u32,
    pub cool: u32,
}
impl Gate {
    pub const START: Self = Self {
        mode: 0,
        charge: 18,
        age: 0,
        cool: 0,
    };

    pub fn next(mut self, signal: u32) -> Option<Self> {
        if signal > 2 || self.charge > 18 || self.age > 9 || self.cool > 3 {
            return None;
        }
        match self.mode {
            0 if signal == 2 && self.charge >= 9 && self.cool == 0 => {
                self.mode = 1;
                self.charge -= 1;
                self.age = 1;
            }
            0 => {
                self.charge = (self.charge + 1).min(18);
                self.cool = self.cool.saturating_sub(1);
            }
            1 if self.age == 9 || self.charge == 0 || (self.age >= 2 && signal == 0) => {
                self.mode = 2;
                self.age = 1;
            }
            1 => {
                self.charge -= 1;
                self.age += 1;
            }
            2 if self.age == 2 => {
                self.mode = 0;
                self.age = 0;
                self.cool = 3;
            }
            2 if self.age == 1 => {
                self.age += 1;
            }
            _ => return None,
        }
        Some(self)
    }
}

/// # Safety
/// Inputs must point to initialized and aligned state and a writable, disjoint output.
#[no_mangle]
pub unsafe extern "C" fn tfcd_transition(state: *const Gate, signal: u32, out: *mut Gate) -> i32 {
    if state.is_null() || out.is_null() {
        return -1;
    }
    match unsafe { state.read() }.next(signal) {
        Some(v) => {
            unsafe { out.write(v) };
            0
        }
        None => -1,
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Hot {
    pub(crate) obs: [[f64; 4]; 24],
    pub(crate) decisions: [i8; 24],
    pub(crate) size: usize,
    pub(crate) next: usize,
}
impl Hot {
    pub const ZERO: Self = Self {
        obs: [[0.; 4]; 24],
        decisions: [0; 24],
        size: 0,
        next: 0,
    };
    pub fn add(&mut self, x: [f64; 4], action: usize, reward: bool) {
        self.obs[self.next] = x;
        self.decisions[self.next] = if reward {
            action as i8 + 1
        } else {
            -(action as i8) - 1
        };
        self.size = (self.size + 1).min(24);
        self.next = (self.next + 1) % 24;
    }
    #[inline]
    pub fn votes(&self, x: &[f64]) -> [f64; 2] {
        let mut scores = [0.; 24];
        for (i, v) in scores[..self.size].iter_mut().enumerate() {
            *v = self.obs[i][0] * x[0]
                + self.obs[i][1] * x[1]
                + self.obs[i][2] * x[2]
                + self.obs[i][3] * x[3];
        }
        let mut answer = [0.; 2];
        for _ in 0..3 {
            let (mut best, mut ix) = (0.7, 24);
            for (i, &v) in scores[..self.size].iter().enumerate() {
                if v > best {
                    best = v;
                    ix = i;
                }
            }
            if ix == 24 {
                break;
            }
            let e = self.decisions[ix];
            answer[e.unsigned_abs() as usize - 1] += e.signum() as f64 * (best - 0.7) / 0.3;
            scores[ix] = -1.;
        }
        answer
    }
}

#[inline]
fn inv_norm(s: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_mm_cvtsd_f64, _mm_set_sd, _mm_sqrt_sd};
        let a = unsafe { _mm_set_sd(s) };
        1.0 / unsafe { _mm_cvtsd_f64(_mm_sqrt_sd(a, a)) }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let root: f64;
        unsafe {
            core::arch::asm!("fsqrt {dst:d}, {src:d}", src=in(vreg) s, dst=out(vreg) root, options(pure,nomem,nostack));
        }
        1.0 / root
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let mut v = f64::from_bits(0x5fe6eb50c7b537a9 - (s.to_bits() >> 1));
        for _ in 0..5 {
            v *= 1.5 - 0.5 * s * v * v;
        }
        v
    }
}

#[inline]
pub(crate) fn normalize(values: &mut [f64]) -> bool {
    let s = values.iter().map(|&v| v * v).sum::<f64>();
    if !s.is_finite() || s < 1.0e-28 {
        return false;
    }
    let inv = inv_norm(s);
    for x in values {
        *x *= inv;
    }
    true
}
