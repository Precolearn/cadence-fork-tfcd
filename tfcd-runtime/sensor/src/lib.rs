// SPDX-License-Identifier: GPL-3.0-only
//! Three activity bits for one uninterrupted second. The host owns transport,
//! storage and feedback. Incomplete windows never generate a measurement.
#![cfg_attr(not(test), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]

use core::{mem::size_of, slice};

const ABI: u64 = 0x5446_4344_4900_0001;
pub const RATE: u32 = 25;
pub const WIDTH: usize = 28;
pub const PENDING: u32 = u32::MAX;
const SCALE: i64 = 128;
const BOUND: i64 = 156 * SCALE;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    Argument = 1,
    State = 2,
    Size = 3,
    Clock = 4,
    Measurement = 5,
    Flags = 6,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    last: i64,
    n: u32,
    bits: u16,
    first: u16,
    // Integer sums for x,y,z and sum of squared lengths. Never store the input stream.
    sums: [[i64; 4]; 3],
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reading {
    pub stamp: i64,
    pub dropped: u32,
    pub pending: u32,
    pub mask: u32,
    pub first: u32,
    pub additions: u32,
    pub early: u32,
}

impl Window {
    pub fn new(previous: i64) -> Result<Self, Fault> {
        if previous < -1 {
            return Err(Fault::Clock);
        }
        Ok(Self {
            last: previous,
            n: 0,
            bits: 0,
            first: u16::from(previous < 0),
            sums: [[0; 4]; 3],
        })
    }

    pub fn remaining(&self) -> u32 {
        RATE - self.n
    }

    fn bounded(&self) -> bool {
        if self.last < -1 || self.n >= RATE || self.bits > 7 || self.first > 1 {
            return false;
        }
        let bound = i64::from(self.n) * BOUND;
        self.sums.iter().all(|[a, b, c, q]| {
            (-bound..=bound).contains(a)
                && (-bound..=bound).contains(b)
                && (-bound..=bound).contains(c)
                && (0..=3 * BOUND * bound).contains(q)
        })
    }

    fn clear(&mut self, first: bool) {
        self.n = 0;
        self.first = u16::from(first);
        self.bits = 0;
        self.sums = [[0; 4]; 3]
    }

    fn row(&mut self, input: &[u8], result: &mut Reading) -> Result<(), Fault> {
        let stamp = i64::from_le_bytes(input[..8].try_into().map_err(|_| Fault::Size)?);
        if stamp <= self.last {
            return Err(Fault::Clock);
        }
        let flags = u16::from_le_bytes([input[26], input[27]]);
        if flags > 1 {
            return Err(Fault::Flags);
        }
        if flags == 1
            || (self.last >= 0 && !(32_000_000..=48_000_000).contains(&(stamp - self.last)))
        {
            result.dropped += self.n;
            self.clear(true);
        }
        self.last = stamp;
        self.n += 1;
        let n = i64::from(self.n);
        for (site, v) in input[8..26].chunks_exact(6).enumerate() {
            let x = i64::from(i16::from_le_bytes([v[0], v[1]]));
            let y = i64::from(i16::from_le_bytes([v[2], v[3]]));
            let z = i64::from(i16::from_le_bytes([v[4], v[5]]));
            if x.abs() > BOUND || y.abs() > BOUND || z.abs() > BOUND {
                return Err(Fault::Measurement);
            }
            let bit = 1 << site;
            if self.bits & bit != 0 {
                continue;
            }
            let [a, b, c, q] = &mut self.sums[site];
            *a += x;
            *b += y;
            *c += z;
            *q += x * x + y * y + z * z;
            result.additions += 1;
            // n*Q - |S|² is n times the total squared deviation in the prefix.
            // Adding observations cannot lower the total squared deviation.
            let spread = n * *q - *a * *a - *b * *b - *c * *c;
            if spread >= n * i64::from(RATE) * SCALE * SCALE {
                self.bits |= bit;
                result.early += u32::from(self.n < RATE);
            }
        }
        Ok(())
    }

    /// Accept one or more whole frames, never crossing the next possible boundary.
    /// A rejected chunk leaves this state unchanged, even after a valid prefix.
    pub fn push(&mut self, bytes: &[u8]) -> Result<Reading, Fault> {
        if !self.bounded() {
            return Err(Fault::State);
        }
        if bytes.is_empty()
            || !bytes.len().is_multiple_of(WIDTH)
            || bytes.len() > WIDTH * self.remaining() as usize
        {
            return Err(Fault::Size);
        }
        let mut next = *self;
        let mut r = Reading {
            mask: PENDING,
            ..Default::default()
        };
        for frame in bytes.chunks_exact(WIDTH) {
            next.row(frame, &mut r)?
        }
        r.stamp = next.last;
        r.first = u32::from(next.first);
        if next.n == RATE {
            r.mask = u32::from(next.bits);
            next.clear(false);
        }
        r.pending = next.n;
        *self = next;
        Ok(r)
    }
}

#[no_mangle]
pub extern "C" fn tfcd_imu_abi() -> u64 {
    ABI
}

#[no_mangle]
pub extern "C" fn tfcd_imu_size(which: u32) -> usize {
    match which {
        0 => size_of::<Window>(),
        1 => size_of::<Reading>(),
        _ => 0,
    }
}

/// # Safety
/// dest must be writable for one aligned Window, with no concurrent accesses.
#[no_mangle]
pub unsafe extern "C" fn tfcd_imu_init(dest: *mut Window, len: usize, previous: i64) -> u32 {
    if dest.is_null() || !dest.is_aligned() || len != size_of::<Window>() {
        return Fault::Argument as u32;
    }
    match Window::new(previous) {
        Ok(w) => {
            unsafe { dest.write(w) };
            0
        }
        Err(f) => f as u32,
    }
}

/// # Safety
/// The three buffers must be valid, disjoint and exclusively owned for this call.
/// dest was initialized by tfcd_imu_init, src points to len readable bytes, and
/// out points to writable storage for one aligned Reading. No writes on failure.
#[no_mangle]
pub unsafe extern "C" fn tfcd_imu_push(
    dest: *mut Window,
    src: *const u8,
    len: usize,
    out: *mut Reading,
) -> u32 {
    if dest.is_null() || !dest.is_aligned() || src.is_null() || out.is_null() || !out.is_aligned() {
        return Fault::Argument as u32;
    }
    if len == 0 || len > WIDTH * RATE as usize {
        return Fault::Size as u32;
    }
    let window = unsafe { &mut *dest };
    let bytes = unsafe { slice::from_raw_parts(src, len) };
    match window.push(bytes) {
        Ok(r) => {
            unsafe { out.write(r) };
            0
        }
        Err(f) => f as u32,
    }
}

#[cfg(not(test))]
#[panic_handler]
fn abort(_: &core::panic::PanicInfo) -> ! {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::asm!("ud2", options(noreturn, nostack))
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("brk #0", options(noreturn, nostack))
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    loop {
        core::hint::spin_loop()
    }
}

#[cfg(not(test))]
#[no_mangle]
pub extern "C" fn rust_eh_personality() -> ! {
    panic!("unexpected unwind")
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(stamp: i64, x: i16) -> [u8; WIDTH] {
        let mut row = [0; WIDTH];
        row[..8].copy_from_slice(&stamp.to_le_bytes());
        row[8..10].copy_from_slice(&x.to_le_bytes());
        row
    }

    #[test]
    fn exact_threshold() {
        for adjust in [-1, 0, 1] {
            let mut w = Window::new(-1).unwrap();
            let mut s = [0; 25];
            s[17..].copy_from_slice(&[384, -384, 192, -192, 128, -128, 64, -64 - adjust]);
            for (i, x) in s.iter().enumerate() {
                let r = w.push(&sample(i as i64 * 40_000_000, *x)).unwrap();
                assert_eq!(r.first, 1);
                assert_eq!(
                    r.mask,
                    if i == 24 {
                        u32::from(adjust >= 0)
                    } else {
                        PENDING
                    }
                );
            }
            assert_eq!(w.remaining(), 25);
        }
    }
    #[test]
    fn check_even_after_activation() {
        let mut w = Window::new(-1).unwrap();
        let mut data = Vec::new();
        for i in 0..25 {
            let mut s = sample(i * 40_000_000, 0);
            let value: i16 = if i == 0 { -19968 } else { 19968 };
            for b in s[8..26].chunks_exact_mut(2) {
                b.copy_from_slice(&value.to_le_bytes())
            }
            data.extend_from_slice(&s);
        }
        let begin = w;
        for site in 0..9 {
            let mut broken = data.clone();
            let p = 24 * WIDTH + 8 + site * 2;
            broken[p..p + 2].copy_from_slice(&i16::MIN.to_le_bytes());
            assert_eq!(w.push(&broken), Err(Fault::Measurement));
            assert_eq!(w, begin)
        }
        let r = w.push(&data).unwrap();
        assert_eq!((r.mask, r.early, r.additions), (7, 3, 6));
        assert_eq!(w.push(&sample(1_000_000_000, 0)).unwrap().first, 0);
    }
    #[test]
    fn cuts_do_not_complete_a_window() {
        let mut w = Window::new(0).unwrap();
        for t in [32, 80, 120] {
            let r = w.push(&sample(t * 1_000_000, 0)).unwrap();
            assert_eq!((r.first, r.dropped), (0, 0));
        }
        let mut marked = sample(240_000_000, 0);
        marked[26] = 1;
        let data = [sample(151_999_999, 0), sample(200_000_000, 0), marked].concat();
        let r = w.push(&data).unwrap();
        assert_eq!((r.mask, r.first, r.dropped, r.pending), (PENDING, 1, 5, 1));
        let b = w;
        assert_eq!(w.push(&[0; 25 * WIDTH]), Err(Fault::Size));
        for t in [i64::MIN, -1, 0, 240_000_000] {
            assert_eq!(w.push(&sample(t, 0)), Err(Fault::Clock));
        }
        let mut bad = sample(i64::MAX, 0);
        bad[27] = 1;
        assert_eq!(w.push(&bad), Err(Fault::Flags));
        assert_eq!(b, w);
        assert!(w.push(&sample(i64::MAX, 0)).is_ok());
    }
    #[test]
    fn chunking_invariance() {
        for i in 0..8 {
            let mut data = Vec::new();
            for j in 0..25 {
                let mut row = sample(40_000_000 * j, 0);
                for k in 0..3 {
                    let x: i16 = if (i >> k) & 1 == 1 && (j % 2 == 0) {
                        -19968
                    } else {
                        19968
                    };
                    row[8 + 6 * k..10 + 6 * k].copy_from_slice(&x.to_le_bytes())
                }
                data.extend_from_slice(&row);
            }
            let mut end = Window::new(-1).unwrap();
            let all = end.push(&data).unwrap();
            assert_eq!(all.mask, i);
            for k in 1..25 {
                let mut w = Window::new(-1).unwrap();
                let a = w.push(&data[..k * WIDTH]).unwrap();
                let b = w.push(&data[k * WIDTH..]).unwrap();
                assert_eq!(a.mask, PENDING);
                assert_eq!(a.pending, k as u32);
                assert_eq!(
                    (a.additions + b.additions, a.early + b.early, b.mask),
                    (all.additions, all.early, i)
                );
                assert_eq!(w, end)
            }
        }
    }
}
