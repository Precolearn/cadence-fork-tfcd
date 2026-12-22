// SPDX-License-Identifier: GPL-3.0-only
//! A record exists only for a complete second or a clean, explicit end.
//! The receiver is the authority on persistence, including after a disconnect.
#![cfg_attr(not(test), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]

pub const MAGIC: &[u8; 8] = b"TFCDB001";
pub const MAX_PACKET: usize = 26;
const STAMP: u16 = 1 << 15;
const FRAGMENTS: u16 = 1 << 14;
const STOP: u16 = u16::MAX;
const SECOND: i64 = 1_000_000_000;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
struct Work {
    dropped: u32,
    additions: u32,
    early: u32,
}

impl Work {
    fn store(self, dst: &mut [u8]) {
        dst[..4].copy_from_slice(&self.dropped.to_le_bytes());
        dst[4..8].copy_from_slice(&self.additions.to_le_bytes());
        dst[8..12].copy_from_slice(&self.early.to_le_bytes());
    }

    fn observation(
        self,
        previous: i64,
        stamp: i64,
        flags: u8,
        out: &mut [u8; MAX_PACKET],
    ) -> usize {
        let mut tag = u16::from(flags);
        let mut n = 2;
        if flags & 8 != 0 || previous.checked_add(SECOND) != Some(stamp) {
            tag |= STAMP;
            out[2..10].copy_from_slice(&stamp.to_le_bytes());
            n = 10;
        }
        if self.dropped != 0 {
            // A dropped prefix always restarts the contiguous window.
            debug_assert_eq!(n, 10);
            tag |= FRAGMENTS;
            self.store(&mut out[10..22]);
            n = 22;
        } else {
            // No fragment means at most 25 readings and one early hit per site.
            debug_assert!(self.additions <= 75 && self.early <= 3);
            tag |= ((self.additions as u16) << 7) | ((self.early as u16) << 5);
        }
        out[..2].copy_from_slice(&tag.to_le_bytes());
        n
    }

    fn end(self, pending: u8, out: &mut [u8; MAX_PACKET]) -> usize {
        out[..2].copy_from_slice(&STOP.to_le_bytes());
        out[2] = pending;
        self.store(&mut out[3..15]);
        15
    }
}

#[cfg(not(test))]
mod device;
#[cfg(not(test))]
pub use device::{Encoder, Fault};

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_short_field_and_absolute_escape() {
        let mut count = 0;
        for mask in 0..8 {
            for first in [false, true] {
                for confirmed in [false, true] {
                    if first && confirmed {
                        continue;
                    }
                    let flags = mask | (u8::from(first) << 3) | (u8::from(confirmed) << 4);
                    for additions in 1..=75 {
                        for early in 0..=3 {
                            let w = Work {
                                dropped: 0,
                                additions,
                                early,
                            };
                            for elapsed in [SECOND, SECOND - 1, SECOND + 1] {
                                let mut out = [0; MAX_PACKET];
                                let n = w.observation(123, 123 + elapsed, flags, &mut out);
                                let tag = u16::from_le_bytes([out[0], out[1]]);
                                let wide = first || elapsed != SECOND;
                                assert_eq!(n, if wide { 10 } else { 2 });
                                assert_eq!(tag & 31, u16::from(flags));
                                assert_eq!(u32::from(tag >> 5 & 3), early);
                                assert_eq!(u32::from(tag >> 7 & 127), additions);
                                assert_eq!(tag & FRAGMENTS, 0);
                                assert_eq!(tag & STAMP != 0, wide);
                                assert_ne!(tag, STOP);
                                if wide {
                                    assert_eq!(&out[2..10], &(123 + elapsed).to_le_bytes());
                                }
                                count += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(count, 21600);
    }
    #[test]
    fn long_counts_and_end_are_disjoint() {
        let mut out = [0; MAX_PACKET];
        let w = Work {
            dropped: 65536,
            additions: 20_000_000,
            early: 4_125,
        };
        assert_eq!(w.observation(-1, i64::MAX, 8, &mut out), 22);
        assert_eq!(&out[..2], &[8, 192]);
        assert_eq!(&out[10..14], &65536u32.to_le_bytes());
        let full = out;
        assert_eq!(w.end(24, &mut out), 15);
        assert_eq!(&out[..3], &[255, 255, 24]);
        assert_eq!(&out[3..15], &full[10..22]);
    }
}
