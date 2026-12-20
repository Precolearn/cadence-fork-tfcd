// SPDX-License-Identifier: GPL-3.0-only
// Numeric replay for an initialized NumPy PCG64 stream. No external calls.
#[repr(C)]
pub struct Stream {
    pub state: u128,
    pub inc: u128,
    stash: u32,
    pending: bool,
}
impl Stream {
    pub fn seed(&mut self, seed: &[u64]) {
        self.state = (seed[0] as u128) | ((seed[1] as u128) << 64);
        self.inc = (seed[2] as u128) | ((seed[3] as u128) << 64);
        self.pending = false;
    }
    #[inline]
    pub fn next(&mut self) -> u64 {
        let z = self
            .state
            .wrapping_mul(47026247687942121848144207491837523525u128)
            .wrapping_add(self.inc);
        self.state = z;
        ((z as u64) ^ ((z >> 64) as u64)).rotate_right((z >> 122) as u32)
    }
    fn half(&mut self) -> u32 {
        if self.pending {
            self.pending = false;
            return self.stash;
        }
        let x = self.next();
        self.stash = (x >> 32) as u32;
        self.pending = true;
        x as u32
    }
    pub fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64) * (1. / 9007199254740992.)
    }
    pub fn pick(&mut self, n: usize) -> usize {
        if n == 1 {
            return 0;
        }
        let n = n as u32;
        let threshold = n.wrapping_neg() % n;
        // Bounded rejection to preserve the NumPy stream. In [2,4] the
        // only rejected word is 0 for n=3. Abort the trial on exhaustion.
        for _ in 0..8 {
            let y = (self.half() as u64) * (n as u64);
            if (y as u32) >= threshold {
                return (y >> 32) as usize;
            }
        }
        crate::trap()
    }
}
