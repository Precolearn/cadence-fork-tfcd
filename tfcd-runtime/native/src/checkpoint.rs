// SPDX-License-Identifier: GPL-3.0-only
//! Quiescent, single-model checkpoints. Serialize values, never padding, pointers,
//! atomic ownership tokens or the unused contents of the feedback ring.
use crate::{actor::Actor, exchange::Snapshot, lane::Lane, sleep::Teacher};
use core::{ffi::c_void, slice};

pub(crate) struct Wire<'a> {
    words: &'a mut [u64],
    pos: usize,
    load: bool,
}

impl Wire<'_> {
    pub fn word(&mut self, value: &mut u64) -> Option<()> {
        let slot = self.words.get_mut(self.pos)?;
        if self.load {
            *value = *slot;
        } else {
            *slot = *value;
        }
        self.pos += 1;
        Some(())
    }
    pub fn number<T: Copy + TryInto<u64> + TryFrom<u64>>(
        &mut self,
        value: &mut T,
        max: u64,
    ) -> Option<()> {
        let mut v = (*value).try_into().ok()?;
        self.word(&mut v)?;
        if v > max {
            return None;
        }
        *value = T::try_from(v).ok()?;
        Some(())
    }
    pub fn finite(&mut self, values: &mut [f64], bound: f64) -> Option<()> {
        for x in values {
            let mut bits = x.to_bits();
            self.word(&mut bits)?;
            *x = f64::from_bits(bits);
            if !x.is_finite() || x.abs() > bound {
                return None;
            }
        }
        Some(())
    }
}

impl Snapshot {
    pub(crate) fn coefficients(&mut self, w: &mut Wire<'_>) -> Option<()> {
        for row in &mut self.weights {
            w.finite(row, 2.)?;
            if row.iter().any(|v| v.abs() >= 2.) {
                return None;
            }
        }
        for row in self.readout.iter_mut().flatten() {
            w.finite(row, 1.0000001)?;
        }
        Some(())
    }
    pub(crate) fn transfer(&mut self, w: &mut Wire<'_>) -> Option<()> {
        w.word(&mut self.serial)?;
        w.word(&mut self.observed)?;
        w.word(&mut self.release_ns)?;
        w.word(&mut self.checksum)?;
        self.coefficients(w)?;
        (self.serial == 0 || self.check_value() == self.checksum).then_some(())
    }
}

fn transfer(pipe: &mut Lane, a: &mut Actor, b: &mut Teacher, w: &mut Wire<'_>) -> Option<()> {
    if pipe.pending() {
        return None;
    }
    let mut magic = 0x5446434400050001u64 + u64::from(b.guard.enabled);
    w.word(&mut magic)?;
    if !matches!(magic, 0x5446434400050001 | 0x5446434400050002) {
        return None;
    }
    b.guard.enabled = magic == 0x5446434400050002;
    let (tick, release, serial, contexts) = a.transfer(w)?;
    let mut next = if w.load {
        Snapshot::ZERO
    } else {
        pipe.snapshots.unread().unwrap_or(Snapshot::ZERO)
    };
    next.transfer(w)?;
    if next.serial != 0
        && (next.serial != serial + 1
            || next.observed != tick - 2
            || next.release_ns == 0
            || next.release_ns >= release)
    {
        return None;
    }
    b.transfer(w, tick, contexts, serial.max(next.serial), release)?;
    if b.guard.enabled {
        b.guard.transfer(w, tick - 1)?;
    }
    if w.load && next.serial != 0 {
        b.bootstrap(pipe, &next);
    }
    Some(())
}

/// # Safety
/// Caller exclusively owns three initialized arenas and a disjoint array of
/// initialized u64 words. Both endpoints must be stopped. Load into new arenas
/// only and discard them on any error. Returns words transferred, or -1.
#[no_mangle]
pub unsafe extern "C" fn tfcd_checkpoint(
    shared: *mut c_void,
    foreground: *mut c_void,
    background: *mut c_void,
    words: *mut u64,
    length: usize,
    load: u32,
) -> i32 {
    let (p, a, b) = (
        shared.cast::<Lane>(),
        foreground.cast::<Actor>(),
        background.cast::<Teacher>(),
    );
    if p.is_null()
        || !p.is_aligned()
        || a.is_null()
        || !a.is_aligned()
        || b.is_null()
        || !b.is_aligned()
        || words.is_null()
        || !words.is_aligned()
        || !(1..=8192).contains(&length)
        || load > 1
    {
        return -1;
    }
    let mut w = Wire {
        words: unsafe { slice::from_raw_parts_mut(words, length) },
        pos: 0,
        load: load == 1,
    };
    if unsafe { transfer(&mut *p, &mut *a, &mut *b, &mut w) }.is_none()
        || (w.load && w.pos != length)
    {
        return -1;
    }
    w.pos as i32
}
