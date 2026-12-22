// SPDX-License-Identifier: GPL-3.0-only
//! Single-writer, single-reader ownership transfer. Both endpoints must live for the whole run.
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU8, Ordering};

const DIRTY: u8 = 0x80;
const INDEX: u8 = 3;
pub const WORDS: usize = 516;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Snapshot {
    pub serial: u64,
    pub observed: u64,
    pub release_ns: u64,
    pub checksum: u64,
    pub weights: [[f64; 64]; 4],
    pub readout: [[[f64; 16]; 2]; 8],
}
const _: () = assert!(core::mem::size_of::<Snapshot>() == WORDS * 8);

impl Snapshot {
    pub const ZERO: Self = Self {
        serial: 0,
        observed: 0,
        release_ns: 0,
        checksum: 0,
        weights: [[0.; 64]; 4],
        readout: [[[0.; 16]; 2]; 8],
    };

    /// Diagnostic integrity check only. The SPSC ownership invariant prevents concurrent access.
    pub fn check_value(&self) -> u64 {
        let mut a = [0u64; 8];
        // repr(C) with no padding, all inputs have initialized bit representations.
        let words = unsafe { &*(self as *const Self).cast::<[u64; WORDS]>() };
        for chunk in words[4..].chunks_exact(8) {
            for j in 0..8 {
                a[j] = a[j].rotate_left(7).wrapping_add(chunk[j]) ^ (j as u64 + 1);
            }
        }
        let mut t = self.serial ^ self.release_ns.rotate_left(17) ^ self.observed.rotate_left(29);
        for h in a {
            t = t.rotate_left(9).wrapping_add(h);
        }
        t
    }
}

#[repr(C, align(64))]
pub struct Mailbox {
    ready: AtomicU8,
    _pad: [u8; 63],
    data: [UnsafeCell<Snapshot>; 3],
}

// Only private tokens issued by split (or the unsafe, lifetime-bound C endpoints) access slots.
// Publish releases all payload writes. The reverse exchange releases the reader's old slot.
unsafe impl Sync for Mailbox {}

pub struct Writer {
    owned: u8,
}
pub struct Reader {
    owned: u8,
}

impl Mailbox {
    pub const fn new() -> Self {
        Self {
            ready: AtomicU8::new(1),
            _pad: [0; 63],
            data: [const { UnsafeCell::new(Snapshot::ZERO) }; 3],
        }
    }
    pub fn split(&mut self) -> (Producer<'_>, Consumer<'_>) {
        *self = Self::new();
        (Producer(self, Writer::new()), Consumer(self, Reader::new()))
    }
    pub(crate) fn reset_control(&mut self) {
        *self.ready.get_mut() = 1;
    }
    /// Both owners have stopped. Do not consume a pending publication.
    pub(crate) fn unread(&mut self) -> Option<Snapshot> {
        let tag = *self.ready.get_mut();
        (tag & DIRTY != 0).then(|| *self.data[(tag & INDEX) as usize].get_mut())
    }
}
impl Default for Mailbox {
    fn default() -> Self {
        Self::new()
    }
}

pub struct Producer<'a>(&'a Mailbox, Writer);
pub struct Consumer<'a>(&'a Mailbox, Reader);
impl Producer<'_> {
    pub fn send(&mut self, source: &Snapshot) {
        unsafe { self.1.publish(self.0, source) }
    }
}
impl Consumer<'_> {
    pub fn receive(&mut self, out: &mut Snapshot) -> bool {
        unsafe { self.1.take(self.0, out) }
    }
}

impl Writer {
    pub(crate) const fn new() -> Self {
        Self { owned: 2 }
    }

    /// Safety: only the unique producer may call this on its associated mailbox.
    #[inline]
    pub(crate) unsafe fn publish(&mut self, pipe: &Mailbox, next: &Snapshot) {
        unsafe {
            self.stage(pipe, next);
            self.commit(pipe);
        }
    }
    /// Safety: exclusive producer. Staging cannot change the published slot.
    #[inline]
    pub(crate) unsafe fn stage(&self, pipe: &Mailbox, next: &Snapshot) {
        unsafe {
            pipe.data[self.owned as usize].get().write(*next);
        }
    }
    /// Safety: commit only a staged slot on the same mailbox.
    #[inline]
    pub(crate) unsafe fn commit(&mut self, pipe: &Mailbox) {
        self.owned = pipe.ready.swap(self.owned | DIRTY, Ordering::AcqRel) & INDEX;
    }
}
impl Reader {
    pub(crate) const fn new() -> Self {
        Self { owned: 0 }
    }
    #[inline]
    fn pending(&self, pipe: &Mailbox) -> bool {
        pipe.ready.load(Ordering::Acquire) & DIRTY != 0
    }
    #[inline]
    fn exchange(&mut self, pipe: &Mailbox) {
        let ready = pipe.ready.swap(self.owned, Ordering::AcqRel);
        debug_assert_ne!(ready & DIRTY, 0);
        self.owned = ready & INDEX;
    }
    /// Safety: only the unique consumer may call this on its associated mailbox.
    #[inline]
    pub(crate) unsafe fn take(&mut self, pipe: &Mailbox, out: &mut Snapshot) -> bool {
        if !self.pending(pipe) {
            return false;
        }
        self.exchange(pipe);
        unsafe {
            *out = pipe.data[self.owned as usize].get().read();
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::thread;

    fn pattern(n: u64) -> Snapshot {
        let mut row = Snapshot::ZERO;
        row.serial = n;
        row.observed = n - 1;
        row.release_ns = n * 1_000_000;
        let w = unsafe { &mut *(&mut row as *mut Snapshot).cast::<[u64; WORDS]>() };
        for (i, v) in w[4..].iter_mut().enumerate() {
            *v = n * 10000 + i as u64;
        }
        row.checksum = row.check_value();
        row
    }
    fn audit(row: &Snapshot) {
        assert!(row.serial > 0);
        assert_eq!(row.checksum, row.check_value());
        let w = unsafe { &*(row as *const Snapshot).cast::<[u64; WORDS]>() };
        for (i, v) in w[4..].iter().enumerate() {
            assert_eq!(*v, row.serial * 10000 + i as u64);
        }
    }
    #[test]
    fn adversarial() {
        for rounds in [4096u64, 100000] {
            let mut channel = Mailbox::new();
            let (mut producer, mut reader) = channel.split();
            let mut row = Snapshot::ZERO;
            for n in 1..=4 {
                producer.send(&pattern(n));
            }
            assert!(reader.receive(&mut row));
            assert_eq!(row.serial, 4);
            producer.send(&pattern(5));
            for i in 0..rounds {
                let n = 5 + 2 * i;
                assert!(reader.1.pending(reader.0));
                producer.send(&pattern(n + 1));
                reader.1.exchange(reader.0);
                producer.send(&pattern(n + 2));
                row = unsafe { reader.0.data[reader.1.owned as usize].get().read() };
                audit(&row);
                assert_eq!(n + 2 - row.serial, 1);
            }
            assert!(reader.receive(&mut row));
            audit(&row);
            assert_eq!(row.serial, 5 + 2 * rounds);
            assert!(!reader.receive(&mut row));
            println!("handoff,{rounds},{},1,0,0", row.serial);
        }
    }
    #[test]
    fn concurrent() {
        let mut channel = Mailbox::new();
        let (mut producer, mut reader) = channel.split();
        let done = AtomicBool::new(false);
        thread::scope(|scope| {
            scope.spawn(|| {
                for n in 1..=100_000 {
                    producer.send(&pattern(n));
                }
                done.store(true, Ordering::Release);
            });
            let mut row = Snapshot::ZERO;
            let mut reads = 0;
            let mut previous = 0;
            while !done.load(Ordering::Acquire) {
                if reader.receive(&mut row) {
                    assert!(row.serial > previous);
                    audit(&row);
                    previous = row.serial;
                    reads += 1;
                }
            }
            if reader.receive(&mut row) {
                audit(&row);
                reads += 1;
            }
            assert_eq!(row.serial, 100_000);
            println!("concurrent,{reads},{},0", row.serial);
        });
    }
}
