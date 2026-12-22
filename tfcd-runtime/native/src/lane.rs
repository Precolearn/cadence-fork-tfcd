// SPDX-License-Identifier: GPL-3.0-only
//! Single-owner feedback ring. A full queue forces permanent local operation.
use crate::exchange::Mailbox;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU64, Ordering};

const CAPACITY: usize = 4096;
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Event {
    pub tick: u64,
    pub release: u64,
    pub group: u64,
    pub x: [f64; 4],
    pub action: u64,
    pub reward: u64,
    pub context: u64,
}
impl Event {
    pub const ZERO: Self = Self {
        tick: 0,
        release: 0,
        group: 0,
        x: [0.; 4],
        action: 0,
        reward: 0,
        context: 0,
    };
}

#[repr(C, align(64))]
pub struct Lane {
    pub(crate) snapshots: Mailbox,
    head: AtomicU64,
    _pad: [u64; 7],
    tail: AtomicU64,
    _pad2: [u64; 7],
    events: [UnsafeCell<Event>; CAPACITY],
}

// head releases a complete event, tail releases its slot for reuse by exactly one sender.
unsafe impl Sync for Lane {}
impl Lane {
    pub(crate) fn initialize(&mut self) {
        self.snapshots.reset_control();
        *self.head.get_mut() = 0;
        *self.tail.get_mut() = 0;
    }
    /// Safety: unique sender, no reset for the lifetime of the stream.
    pub(crate) unsafe fn enqueue(&self, e: Event) -> bool {
        let seq = self.head.load(Ordering::Relaxed);
        let taken = self.tail.load(Ordering::Acquire);
        if seq == u64::MAX || seq.wrapping_sub(taken) >= CAPACITY as u64 {
            return false;
        }
        unsafe { self.events[seq as usize % CAPACITY].get().write(e) };
        self.head.store(seq + 1, Ordering::Release);
        true
    }
    pub(crate) fn pending(&self) -> bool {
        self.tail.load(Ordering::Relaxed) < self.head.load(Ordering::Acquire)
    }
    pub(crate) fn depth(&self) -> u64 {
        let tail = self.tail.load(Ordering::Relaxed);
        self.head.load(Ordering::Acquire).saturating_sub(tail)
    }

    /// Safety: unique receiver, no reset for the lifetime of the stream.
    pub(crate) unsafe fn dequeue(&self) -> Option<Event> {
        let seq = self.tail.load(Ordering::Relaxed);
        if seq >= self.head.load(Ordering::Acquire) {
            return None;
        }
        let e = unsafe { self.events[seq as usize % CAPACITY].get().read() };
        self.tail.store(seq + 1, Ordering::Release);
        Some(e)
    }
}

#[repr(C)]
pub struct Model {
    pub weights: [[f64; 64]; 4],
    pub rec: crate::motor::Recurrent,
    pub bias: [f64; 64],
    pub basis: [[f64; 12]; 64],
}

impl Model {
    pub(crate) fn infer(
        &self,
        x: &[f64; 4],
        weights: &[[f64; 64]; 4],
        basis: &[[f64; 12]; 64],
        key: &mut [f64; 16],
        point: &mut crate::motor::Point,
    ) -> bool {
        use crate::control::normalize;
        let signal = x.map(crate::motor::phi);
        let mut offer = [0.; 64];
        for j in 0..64 {
            let a = signal[0] * weights[0][j] + signal[1] * weights[1][j];
            let b = a + signal[2] * weights[2][j] + signal[3] * weights[3][j];
            offer[j] = b + self.bias[j];
        }
        if !self.rec.solve(&offer, point) {
            return false;
        }
        key[..4].copy_from_slice(x);
        key[4..].fill(0.);
        for (i, row) in basis.iter().enumerate() {
            for j in 0..12 {
                key[4 + j] += row[j] * point.hidden[i];
            }
        }
        normalize(&mut key[..4]) && normalize(&mut key[4..])
    }
}
