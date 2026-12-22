// SPDX-License-Identifier: GPL-3.0-only
//! A small sensor-side encoder. Only a whole second can change the
//! two-observation filter. The receiver checks every boundary again.
#![cfg_attr(not(test), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]

pub const MAGIC: &[u8; 8] = b"TFCDE001";
pub const LIMIT: u8 = 12;
pub const MAX_PACKET: usize = 196;
pub const UNKNOWN: u8 = 255;
pub const HEADER: usize = 36;
pub const ROW: usize = 13;
pub const SEGMENT: u8 = 1;
pub const CONFIRM: u8 = 2;
pub const FULL: u8 = 3;
pub const END: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Position {
    pub through: i64,
    pub saved: u64,
    pub stable: u8,
    pub seen: u8,
}

impl Position {
    pub const EMPTY: Self = Self {
        through: -1,
        saved: 0,
        stable: UNKNOWN,
        seen: UNKNOWN,
    };

    pub fn valid(self) -> bool {
        if self.saved == 0 {
            return self == Self::EMPTY;
        }
        if self.through < 768_000_000
            || self.seen >= 8
            || (self.stable != UNKNOWN && self.stable >= 8)
        {
            return false;
        }
        // Each window after the first needs 24 spacings and a strictly
        // newer first stamp. A known stable value requires two matching
        // windows in the same segment. A different seen value needs one more.
        let contiguous = if self.stable == UNKNOWN {
            0
        } else if self.stable == self.seen {
            1
        } else {
            2
        };
        let Some(minimum) = self
            .saved
            .checked_mul(768_000_001)
            .and_then(|x| x.checked_add(contiguous * 31_999_999))
        else {
            return false;
        };
        self.saved > contiguous && minimum <= self.through as u64 + 1
    }
}

/// Each observation must be in 0..8. Bit 4 separates the sample from
/// its predecessor; bit 5 records the resulting local confirmation.
fn observation(stable: u8, seen: u8, mask: u8, first: bool, n: u8) -> (u8, u8, u8) {
    let confirmed = !first && seen == mask && stable != mask;
    let next = if first {
        UNKNOWN
    } else if confirmed {
        mask
    } else {
        stable
    };
    let cause = if first {
        SEGMENT
    } else if confirmed {
        CONFIRM
    } else if n == LIMIT {
        FULL
    } else {
        0
    };
    let code = mask | (u8::from(first) << 4) | (u8::from(confirmed) << 5);
    (next, code, cause)
}

/// For transmission errors only. This is not a source identity check.
pub fn checksum(bytes: &[u8]) -> u32 {
    let mut reg = u32::MAX;
    for &value in bytes {
        reg ^= u32::from(value);
        for _ in 0..8 {
            reg = (reg >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(reg & 1));
        }
    }
    !reg
}

#[cfg(not(test))]
mod device;
#[cfg(not(test))]
pub use device::{Encoder, Fault};

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundary_space() {
        let mut count = 0;
        for &s in &[0, 1, 2, 3, 4, 5, 6, 7, UNKNOWN] {
            for &seen in &[0, 1, 2, 3, 4, 5, 6, 7, UNKNOWN] {
                for m in 0..8 {
                    for sep in [false, true] {
                        for n in 1..=LIMIT {
                            let (next, code, cause) = observation(s, seen, m, sep, n);
                            let changed = seen == m && s != m && !sep;
                            assert_eq!(code & 7, m);
                            assert_eq!(code & 16 != 0, sep);
                            assert_eq!(code & 32 != 0, changed);
                            assert_eq!(cause == SEGMENT, sep);
                            assert_eq!(cause == CONFIRM, changed);
                            assert_eq!(cause == FULL, n == LIMIT && !sep && !changed);
                            assert_eq!(cause == 0, n < LIMIT && !sep && !changed);
                            if sep {
                                assert_eq!(next, UNKNOWN)
                            } else if changed {
                                assert_eq!(next, m)
                            } else {
                                assert_eq!(next, s)
                            }
                            count += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(count, 15552);
    }
    #[test]
    fn packet_and_initial_state() {
        assert_eq!(checksum(b"123456789"), 0xcbf4_3926);
        assert_eq!(checksum(b""), 0);
        assert_eq!(HEADER + ROW * usize::from(LIMIT) + 4, MAX_PACKET);
        assert!(Position::EMPTY.valid());
        assert!(!Position {
            seen: 1,
            ..Position::EMPTY
        }
        .valid());
        let p = Position {
            through: 960_000_000,
            saved: 1,
            stable: UNKNOWN,
            seen: 0,
        };
        assert!(p.valid());
        assert!(!Position { stable: 0, ..p }.valid());
        assert!(!Position {
            saved: u64::MAX,
            ..p
        }
        .valid());
        let q = Position {
            through: 1_568_000_000,
            saved: 2,
            stable: 0,
            seen: 0,
        };
        assert!(q.valid());
        assert!(!Position {
            through: q.through - 1,
            ..q
        }
        .valid());
        assert!(!Position { seen: 7, ..q }.valid());
        assert!(Position {
            through: q.through + 800_000_000,
            seen: 7,
            saved: 3,
            ..q
        }
        .valid());
        assert!(!Position {
            through: i64::MAX,
            saved: u64::MAX,
            ..q
        }
        .valid());
    }
}
