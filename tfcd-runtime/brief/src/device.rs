// SPDX-License-Identifier: GPL-3.0-only
use super::{Work, MAX_PACKET};
use core::mem::{align_of, size_of};
use tfcd_edge::{checksum, Position, UNKNOWN};
use tfcd_imu::{Window, PENDING, RATE, WIDTH};

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    Argument = 1,
    Closed = 2,
    Clock = 3,
    Frame = 4,
    Overflow = 5,
}

pub struct Encoder {
    window: Window,
    position: Position,
    work: Work,
    ended: bool,
}

impl Encoder {
    pub fn new(start: Position) -> Result<Self, Fault> {
        if !start.valid() {
            return Err(Fault::Clock);
        }
        Ok(Self {
            window: Window::new(start.through).map_err(|_| Fault::Clock)?,
            position: start,
            work: Work::default(),
            ended: false,
        })
    }

    pub fn sent(&self) -> Position {
        self.position
    }
    pub fn pending(&self) -> u8 {
        (RATE - self.window.remaining()) as u8
    }

    // The omitted starting position is part of the checksum input. This is
    // for transmission mistakes only. It cannot authenticate the producer.
    fn seal(&self, out: &mut [u8; MAX_PACKET], len: usize) -> usize {
        let mut data = [0u8; 18 + MAX_PACKET - 4];
        data[..8].copy_from_slice(&self.position.saved.to_le_bytes());
        data[8..16].copy_from_slice(&self.position.through.to_le_bytes());
        data[16] = self.position.stable;
        data[17] = self.position.seen;
        data[18..18 + len].copy_from_slice(&out[..len]);
        let sum = checksum(&data[..18 + len]);
        out[len..len + 4].copy_from_slice(&sum.to_le_bytes());
        len + 4
    }

    /// Exactly one frame per call. No mutation on error. A positive result
    /// is one whole record, to send immediately even before the next frame.
    pub fn push(&mut self, frame: &[u8], out: &mut [u8; MAX_PACKET]) -> Result<usize, Fault> {
        if self.ended {
            return Err(Fault::Closed);
        }
        if frame.len() != WIDTH {
            return Err(Fault::Argument);
        }
        let mut next = self.window;
        let r = next.push(frame).map_err(|_| Fault::Frame)?;
        let work = Work {
            dropped: self
                .work
                .dropped
                .checked_add(r.dropped)
                .ok_or(Fault::Overflow)?,
            additions: self
                .work
                .additions
                .checked_add(r.additions)
                .ok_or(Fault::Overflow)?,
            early: self
                .work
                .early
                .checked_add(r.early)
                .ok_or(Fault::Overflow)?,
        };
        if r.mask == PENDING {
            self.window = next;
            self.work = work;
            return Ok(0);
        }
        let before = self.position;
        if before.saved >= i64::MAX as u64 {
            return Err(Fault::Overflow);
        }
        let mask = r.mask as u8;
        let first = r.first != 0;
        let changed = !first && before.seen == mask && before.stable != mask;
        let stable = if first {
            UNKNOWN
        } else if changed {
            mask
        } else {
            before.stable
        };
        let flags = mask | (u8::from(first) << 3) | (u8::from(changed) << 4);
        let n = work.observation(before.through, r.stamp, flags, out);
        let size = self.seal(out, n);
        self.position = Position {
            saved: before.saved + 1,
            through: r.stamp,
            stable,
            seen: mask,
        };
        self.window = next;
        self.work = Work::default();
        Ok(size)
    }

    pub fn finish(&mut self, out: &mut [u8; MAX_PACKET]) -> Result<usize, Fault> {
        if self.ended {
            return Err(Fault::Closed);
        }
        let n = self.work.end(self.pending(), out);
        self.ended = true;
        Ok(self.seal(out, n))
    }
}

const BYTES: usize = 160;
const _: () = assert!(size_of::<Encoder>() <= BYTES && align_of::<Encoder>() <= 8);

#[no_mangle]
pub extern "C" fn tfcd_brief_abi() -> u64 {
    0x5446_4344_4200_0001
}

#[no_mangle]
pub extern "C" fn tfcd_brief_size() -> usize {
    size_of::<Encoder>()
}

/// # Safety
/// An exclusive writable allocation of at least len bytes and alignment 8.
#[no_mangle]
pub unsafe extern "C" fn tfcd_brief_init(
    dst: *mut u8,
    len: usize,
    through: i64,
    saved: u64,
    stable: u8,
    seen: u8,
) -> i32 {
    if dst.is_null() || !(dst as usize).is_multiple_of(8) || len < BYTES {
        return -(Fault::Argument as i32);
    }
    match Encoder::new(Position {
        through,
        saved,
        stable,
        seen,
    }) {
        Ok(device) => {
            unsafe { dst.cast::<Encoder>().write(device) };
            0
        }
        Err(e) => -(e as i32),
    }
}

/// # Safety
/// The state comes from tfcd_brief_init and is exclusively held. The input
/// and output buffers must be disjoint, of the declared sizes and valid for
/// the duration of this call. A clean end requires a null input and len 0.
#[no_mangle]
pub unsafe extern "C" fn tfcd_brief_push(
    state: *mut u8,
    frame: *const u8,
    len: usize,
    out: *mut u8,
    cap: usize,
) -> i32 {
    if state.is_null()
        || !(state as usize).is_multiple_of(8)
        || out.is_null()
        || cap < MAX_PACKET
        || (if frame.is_null() {
            len != 0
        } else {
            len != WIDTH
        })
    {
        return -(Fault::Argument as i32);
    }
    let encoder = unsafe { &mut *state.cast::<Encoder>() };
    let mut packet = [0u8; MAX_PACKET];
    let result = if frame.is_null() {
        encoder.finish(&mut packet)
    } else {
        encoder.push(
            unsafe { core::slice::from_raw_parts(frame, len) },
            &mut packet,
        )
    };
    match result {
        Ok(n) => {
            unsafe { core::ptr::copy_nonoverlapping(packet.as_ptr(), out, n) };
            n as i32
        }
        Err(e) => -(e as i32),
    }
}
