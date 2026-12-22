// SPDX-License-Identifier: GPL-3.0-only
//! The command-line adapter uses the same no_std encoder and panic handler
//! as the ARM build. C owns the standard streams and never retains a pointer.
#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]
use core::ffi::c_int;
use tfcd_edge::Position;
use tfcd_onboard::{Encoder, MAGIC, MAX_PACKET};

extern "C" {
    fn onboard_input(dst: *mut u8, size: usize) -> c_int;
    fn onboard_output(src: *const u8, size: usize) -> c_int;
}

fn read(buf: &mut [u8]) -> Result<bool, c_int> {
    // C reads up to len bytes, writes no other memory and distinguishes EOF.
    match unsafe { onboard_input(buf.as_mut_ptr(), buf.len()) } {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(4),
    }
}

fn send(buf: &[u8]) -> Result<(), c_int> {
    if unsafe { onboard_output(buf.as_ptr(), buf.len()) } == 1 {
        Ok(())
    } else {
        Err(6)
    }
}

fn start(token: &str) -> Option<Position> {
    let mut values = token.split(':');
    let p = Position {
        through: values.next()?.parse().ok()?,
        saved: values.next()?.parse().ok()?,
        stable: values.next()?.parse().ok()?,
        seen: values.next()?.parse().ok()?,
    };
    if values.next().is_some()
        || token.split(':').any(|s| {
            s.starts_with('+')
                || (s.starts_with('0') && s != "0")
                || (s.starts_with('-') && s != "-1")
        })
    {
        return None;
    }
    p.valid().then_some(p)
}

fn run(token: &str) -> Result<(), c_int> {
    let cursor = start(token).ok_or(2)?;
    let mut encoder = Encoder::new(cursor).map_err(|_| 2)?;
    let mut header = [0; 8];
    if !read(&mut header)? || &header != b"TFCDI001" {
        return Err(3);
    }
    let mut frame = [0; 28];
    let mut data = [0; MAX_PACKET];
    send(MAGIC)?;
    while read(&mut frame)? {
        let n = encoder.push(&frame, &mut data).map_err(|_| 5)?;
        if n > 0 {
            send(&data[..n])?;
        }
    }
    let n = encoder.finish(&mut data).map_err(|_| 5)?;
    send(&data[..n])
}

/// # Safety
/// The argument is borrowed from argv for this call and readable for len bytes.
#[no_mangle]
pub unsafe extern "C" fn onboard_run(arg: *const u8, len: usize) -> c_int {
    if arg.is_null() || !(1..=56).contains(&len) {
        return 2;
    }
    let raw = unsafe { core::slice::from_raw_parts(arg, len) };
    match core::str::from_utf8(raw) {
        Ok(token) => run(token).err().unwrap_or(0),
        Err(_) => 2,
    }
}
