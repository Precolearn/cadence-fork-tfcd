// SPDX-License-Identifier: GPL-3.0-only
//! Bounded sensor-side forecasting with checksummed groups of valid seconds.
//! The instrumented variant adds a single zero byte for silent input frames.
#![no_std]
#![forbid(unsafe_code)]

mod model;
use model::Model;
use tfcd_brief::{Encoder as Front, Fault, MAX_PACKET as WIDTH};
use tfcd_edge::{checksum, Position, LIMIT};

pub const MAGIC: &[u8; 8] = if cfg!(acknowledge) {
    b"TFCDW101"
} else {
    b"TFCDW001"
};
// 11 non-triggering absolute times at 10 B, one 22 B triggering row,
// at most 3 B of prediction, plus length, count and checksum.
pub const MAX_PACKET: usize = 141;
const PREFIX: usize = 18;
const BEGIN: usize = PREFIX + 2;
const _: () = assert!(LIMIT == 12 && core::mem::size_of::<Encoder>() <= 544);
const _: () = assert!(core::mem::size_of::<Model>() <= 208);

pub struct Encoder {
    front: Front,
    context: Model,
    block: [u8; PREFIX + MAX_PACKET - 4],
    offset: usize,
    count: u8,
}

impl Encoder {
    pub fn new(start: Position) -> Result<Self, Fault> {
        let mut m = Self {
            front: Front::new(start)?,
            context: Model::cold(),
            block: [0; PREFIX + MAX_PACKET - 4],
            offset: BEGIN,
            count: 0,
        };
        m.reset_prefix();
        Ok(m)
    }

    fn reset_prefix(&mut self) {
        let p = self.front.sent();
        self.block[..8].copy_from_slice(&p.saved.to_le_bytes());
        self.block[8..16].copy_from_slice(&p.through.to_le_bytes());
        self.block[16] = p.stable;
        self.block[17] = p.seen;
        self.offset = BEGIN;
        self.count = 0;
    }

    fn append(&mut self, part: &[u8]) {
        let end = self.offset + part.len();
        self.block[self.offset..end].copy_from_slice(part);
        self.offset = end;
    }

    fn emit(&mut self, out: &mut [u8; MAX_PACKET], ending: bool) -> usize {
        let n = self.offset - PREFIX;
        self.block[PREFIX] = (n + 4) as u8;
        self.block[PREFIX + 1] = self.count | (u8::from(ending) << 7);
        let sum = checksum(&self.block[..self.offset]);
        out[..n].copy_from_slice(&self.block[PREFIX..self.offset]);
        out[n..n + 4].copy_from_slice(&sum.to_le_bytes());
        self.reset_prefix();
        n + 4
    }

    pub fn push(&mut self, frame: &[u8], out: &mut [u8; MAX_PACKET]) -> Result<usize, Fault> {
        let mut row = [0; WIDTH];
        let n = self.front.push(frame, &mut row)?;
        if n != 0 {
            self.append(&row[..n - 4]);
            self.count += 1;
            if let Some(report) = self.context.observe(row[0]) {
                self.append(&report);
            }
            if row[0] & 24 != 0 || self.count == LIMIT {
                return Ok(self.emit(out, false));
            }
        }
        if cfg!(acknowledge) {
            out[0] = 0;
            return Ok(1);
        }
        Ok(0)
    }

    pub fn finish(&mut self, out: &mut [u8; MAX_PACKET]) -> Result<usize, Fault> {
        let mut row = [0; WIDTH];
        let n = self.front.finish(&mut row)?;
        self.append(&row[..n - 4]);
        Ok(self.emit(out, true))
    }
}
