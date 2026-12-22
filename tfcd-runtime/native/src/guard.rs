// SPDX-License-Identifier: GPL-3.0-only
//! Positive-only write filter. No source labels. Applies before insertion in replay.
use crate::{checkpoint::Wire, lane::Event};

#[derive(Clone, Copy)]
struct Cell {
    epoch: u64,
    written: u64,
    last: [f64; 4],
    candidate: u64,
    confirmed: u64,
}
impl Cell {
    const EMPTY: Self = Self {
        epoch: 0,
        written: 0,
        last: [0.; 4],
        candidate: 0,
        confirmed: 0,
    };
    fn admit(&mut self, e: &Event) -> bool {
        let epoch = e.tick / 32;
        if self.epoch != epoch {
            self.written = 0;
            if epoch - self.epoch > 1 {
                self.confirmed = 0;
            }
            self.epoch = epoch;
        }
        if self.confirmed > 0 && self.last == e.x {
            return false;
        }
        self.last = e.x;
        if self.confirmed == 0 || self.candidate != e.action {
            self.candidate = e.action;
            self.confirmed = 1;
            return false;
        }
        self.confirmed = 2;
        if self.written >= 4 {
            return false;
        }
        self.written += 1;
        true
    }
}

pub(crate) struct Guard {
    pub enabled: bool,
    cells: [[Cell; 8]; 8],
    pub accepted: u64,
    pub withheld: u64,
}
impl Guard {
    pub const OFF: Self = Self {
        enabled: false,
        cells: [[Cell::EMPTY; 8]; 8],
        accepted: 0,
        withheld: 0,
    };
    pub fn admit(&mut self, e: &Event) -> bool {
        if !self.enabled || e.reward == 0 {
            return true;
        }
        let mut ix = 0;
        for i in 1..4 {
            if e.x[i].abs() > e.x[ix].abs() {
                ix = i;
            }
        }
        let cluster = 2 * ix + usize::from(e.x[ix] < 0.);
        let ok = self.cells[e.context as usize][cluster].admit(e);
        if ok {
            self.accepted += 1;
        } else {
            self.withheld += 1;
        }
        ok
    }
    pub fn transfer(&mut self, w: &mut Wire<'_>, seen: u64) -> Option<()> {
        w.number(&mut self.accepted, seen)?;
        w.number(&mut self.withheld, seen - self.accepted)?;
        for c in self.cells.iter_mut().flatten() {
            w.number(&mut c.epoch, seen / 32)?;
            w.number(&mut c.written, 4)?;
            w.finite(&mut c.last, 128.)?;
            w.number(&mut c.candidate, 1)?;
            w.number(&mut c.confirmed, 2)?;
        }
        Some(())
    }
}
