// SPDX-License-Identifier: GPL-3.0-only
//! Allocation-free recognition of a fixed JSON subset. The caller retains
//! the original line for the general decoder when recognition fails.
#![cfg_attr(not(test), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]

use core::slice;

pub const WIDTH: usize = 28;
pub const LINE: usize = 2048;
const ABI: u64 = 0x5446_4344_4a00_0001;
const SCALE: u64 = 128;

struct Cursor<'a>(&'a [u8]);

impl Cursor<'_> {
    fn whitespace(&mut self) {
        while matches!(self.0.first(), Some(b' ' | b'\r' | b'\n' | b'\t')) {
            self.0 = &self.0[1..];
        }
    }
    fn literal(&mut self, s: &[u8]) -> Option<()> {
        self.whitespace();
        self.0 = self.0.strip_prefix(s)?;
        Some(())
    }
    fn digit(&mut self) -> Option<u64> {
        let d = *self.0.first()?;
        if !d.is_ascii_digit() {
            return None;
        }
        self.0 = &self.0[1..];
        Some((d - b'0') as u64)
    }
    fn natural(&mut self) -> Option<u64> {
        let mut n = self.digit()?;
        if n > 0 {
            while let Some(v) = self.digit() {
                n = n.checked_mul(10)?.checked_add(v)?;
            }
        }
        Some(n)
    }
    fn axis(&mut self) -> Option<i16> {
        self.whitespace();
        let negative = self.0.first() == Some(&b'-');
        if negative {
            self.0 = &self.0[1..]
        }
        let mut n = self.natural()?;
        if n > 156 {
            return None;
        }
        let mut scale = 1;
        if self.0.first() == Some(&b'.') {
            self.0 = &self.0[1..];
            while let Some(d) = self.digit() {
                if scale >= 100_000_000 {
                    return None;
                }
                n = n * 10 + d;
                scale *= 10;
            }
            if scale == 1 {
                return None;
            }
        }
        if n > 156 * scale {
            return None;
        }
        let q = quantize(n, scale);
        Some(if negative { -q } else { q })
    }
}

// Nonnegative numerator, 1 <= scale <= 10^8, n <= 156*scale.
// Half boundaries in the source are odd multiples of 1/256, exact
// in binary64. A non-tie is at least 1/(2*scale) from a scaled tie.
fn quantize(n: u64, scale: u64) -> i16 {
    let top = n * SCALE;
    let q = top / scale;
    let r = 2 * (top % scale);
    (q + u64::from(r > scale || (r == scale && q % 2 == 1))) as i16
}

pub fn parse(input: &[u8], previous: i64, segment: bool) -> Option<(i64, [u8; WIDTH])> {
    if previous < -1 || input.len() > LINE {
        return None;
    }
    let mut c = Cursor(input);
    c.literal(b"{")?;
    c.literal(b"\"at_ns\"")?;
    c.literal(b":")?;
    c.whitespace();
    let t = i64::try_from(c.natural()?).ok()?;
    if t <= previous {
        return None;
    }
    let mut result = [0; WIDTH];
    result[..8].copy_from_slice(&t.to_le_bytes());
    let mut cursor = 8;
    for name in [b"\"torso\"".as_slice(), b"\"arm\"", b"\"leg\""] {
        c.literal(b",")?;
        c.literal(name)?;
        c.literal(b":")?;
        c.literal(b"[")?;
        for axis in 0..3 {
            if axis > 0 {
                c.literal(b",")?
            }
            let v = c.axis()?;
            result[cursor..cursor + 2].copy_from_slice(&v.to_le_bytes());
            cursor += 2;
        }
        c.literal(b"]")?;
    }
    c.literal(b"}")?;
    c.whitespace();
    if !c.0.is_empty() {
        return None;
    }
    result[26] = u8::from(segment);
    Some((t, result))
}

#[no_mangle]
pub extern "C" fn tfcd_decimal_abi() -> u64 {
    ABI
}

/// Return the timestamp, or -1 without writing any output.
///
/// # Safety
/// For 1..=2048 input bytes, input must be readable for len bytes.
/// A non-null output of the requested width must point to 28 writable
/// bytes. No other thread may access this storage during the call.
#[no_mangle]
pub unsafe extern "C" fn tfcd_decimal_packet(
    input: *const u8,
    len: usize,
    previous: i64,
    segment: u32,
    out: *mut u8,
    size: usize,
) -> i64 {
    if input.is_null() || out.is_null() || len == 0 || len > LINE || size != WIDTH || segment > 1 {
        return -1;
    }
    let data = unsafe { slice::from_raw_parts(input, len) };
    let Some((t, body)) = parse(data, previous, segment == 1) else {
        return -1;
    };
    unsafe { core::ptr::copy_nonoverlapping(body.as_ptr(), out, WIDTH) };
    t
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
    const DATA: &[u8] =
        br#" {"at_ns": 0,"torso":[-1.25,1.5,156],"arm":[-156,0.078125,0],"leg": [1,0,-0.00]} "#;
    #[test]
    fn roundtrip() {
        let (t, body) = parse(DATA, -1, true).unwrap();
        assert_eq!(t, 0);
        let axes: [i16; 9] =
            core::array::from_fn(|j| i16::from_le_bytes([body[8 + 2 * j], body[9 + 2 * j]]));
        assert_eq!(axes, [-160, 192, 19968, -19968, 10, 0, 128, 0, 0]);
        assert_eq!(&body[26..], &[1, 0]);
        assert!(parse(DATA, 0, false).is_none());
        for k in 0..DATA.len() - 1 {
            assert!(parse(&DATA[..k], -1, false).is_none());
        }
    }
    #[test]
    fn ties_and_neighbors() {
        for k in 0..19968 {
            // 8 decimals are necessary for an odd multiple of 1/256.
            let mid = (2 * k + 1) * 390625;
            assert_eq!(quantize(mid, 100000000), (k + k % 2) as i16);
            assert_eq!(quantize(mid - 1, 100000000), k as i16);
            assert_eq!(quantize(mid + 1, 100000000), (k + 1) as i16);
        }
    }
    #[test]
    fn bounded_and_strict() {
        for s in [
            "- 1",
            "1.",
            "156.0000001",
            "-156.001",
            "NaN",
            "3.000000000",
            "0000",
            ".2",
            "+1",
            "1e2",
            "18446744073709551619",
        ] {
            let input = format!(r#"{{"at_ns":11,"torso":[{s},0,0],"arm":[0,0,0],"leg":[0,0,0]}}"#);
            assert!(parse(input.as_bytes(), 3, false).is_none());
        }
        for x in 0..=255u8 {
            assert!(parse(&[x; LINE], -1, false).is_none());
        }
    }
    #[test]
    fn faults_are_atomic() {
        let mut output = [99u8; WIDTH];
        for k in 0..DATA.len() - 1 {
            let result =
                unsafe { tfcd_decimal_packet(DATA.as_ptr(), k, -1, 1, output.as_mut_ptr(), WIDTH) };
            assert_eq!(result, -1);
            assert_eq!(output, [99u8; WIDTH]);
        }
    }
}
