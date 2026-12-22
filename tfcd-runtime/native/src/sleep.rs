// SPDX-License-Identifier: GPL-3.0-only
//! Incremental S2. The only training input is an observed prefix of past choices.
use crate::control::normalize;
use crate::exchange::{Snapshot, Writer};
use crate::lane::{Event, Lane, Model};
use crate::motor::{phi, Point};

#[repr(C)]
#[derive(Default)]
pub struct Update {
    pub source: u64,
    pub serial: u64,
    pub release_ns: u64,
    pub digest: u64,
    pub updates: u64,
    pub changed: u64,
    pub extent: f64,
    pub gram_loss: f64,
}

pub(crate) struct Teacher {
    pub(crate) guard: crate::guard::Guard,
    writer: Writer,
    view: Snapshot,
    group: u64,
    seen: u64,
    serial: u64,
    replay: [Event; 64],
    length: usize,
    cursor: usize,
    next: usize,
    trained: u64,
    ready: bool,
    prototypes: [[[f64; 64]; 2]; 8],
    counts: [[u64; 2]; 8],
}

impl Teacher {
    pub(crate) fn enable_filter(&mut self) -> bool {
        if self.seen != 0 || self.ready || self.guard.enabled {
            return false;
        }
        self.guard.enabled = true;
        true
    }

    pub const NEW: Self = Self {
        guard: crate::guard::Guard::OFF,
        writer: Writer::new(),
        view: Snapshot::ZERO,
        group: u64::MAX,
        seen: 0,
        serial: 0,
        replay: [Event::ZERO; 64],
        length: 0,
        cursor: 0,
        next: 0,
        trained: 0,
        ready: false,
        prototypes: [[[0.; 64]; 2]; 8],
        counts: [[0; 2]; 8],
    };

    fn reset(&mut self, model: &Model, group: u64) {
        if self.guard.enabled {
            self.guard = crate::guard::Guard::OFF;
            self.guard.enabled = true;
        }
        self.group = group;
        self.view.weights = model.weights;
        self.view.readout.fill([[0.; 16]; 2]);
        self.prototypes.fill([[0.; 64]; 2]);
        self.counts.fill([0; 2]);
        self.length = 0;
        self.cursor = 0;
        self.next = 0;
    }

    // One positive example, one local gradient. No inferred labels for failures.
    fn lesson(&mut self, model: &Model, e: Event, replay: bool) -> Option<(f64, f64)> {
        let c = e.context as usize;
        let a = e.action as usize;
        if c >= 8 || a >= 2 || e.reward > 1 || self.group != e.group {
            return None;
        }
        if e.reward == 0 {
            return Some((0., 0.));
        }
        let mut key = [0.; 16];
        let mut point = Point::ZERO;
        if !model.infer(&e.x, &self.view.weights, &model.basis, &mut key, &mut point) {
            return None;
        }
        let mut h = point.hidden;
        if !normalize(&mut h) {
            return None;
        }
        let label = if self.counts[c][1 - a] > 0 { 1 - a } else { a };
        let anchor = &self.prototypes[c][label];
        let similarity = h.iter().zip(anchor).map(|(x, y)| x * y).sum::<f64>();
        let residual = if self.counts[c][label] == 0 {
            0.
        } else {
            similarity - f64::from(label == a)
        };
        let signal = e.x.map(phi);
        let mut extent = 0.0_f64;
        let lr = if replay { 0.002 } else { 0.035 };
        // Local contrastive update, with a decay toward the original sensory weights.
        // A whole proposal outside the proven envelope is refused, never clipped.
        for j in 0..64 {
            let v = point.hidden[j];
            let scale = if v < 0. { 0.1 } else { 1. };
            let derivative = 0.5 * scale * (1.0 - (v / scale) * (v / scale));
            let direction = residual * (anchor[j] - similarity * h[j]) * derivative;
            for (i, &feature) in signal.iter().enumerate() {
                let base = model.weights[i][j];
                let u = self.view.weights[i][j];
                let next = u + lr * (base - u - 0.025 * feature * direction);
                if !(next.is_finite() && next.abs() < 2.0) {
                    return None;
                }
                self.view.weights[i][j] = next;
                extent = extent.max((next - base).abs());
            }
        }
        let alpha = if replay {
            0.002
        } else {
            1.0 / (self.counts[c][a].min(63) + 1) as f64
        };
        let centroid = &mut self.prototypes[c][a];
        for j in 0..64 {
            centroid[j] += alpha * (h[j] - centroid[j]);
        }
        let read = &mut self.view.readout[c][a];
        for j in 0..16 {
            read[j] += alpha * (key[j] * core::f64::consts::FRAC_1_SQRT_2 - read[j]);
        }
        if !normalize(centroid) || !normalize(read) {
            return None;
        }
        self.counts[c][a] = self.counts[c][a].saturating_add(1);
        self.trained = self.trained.saturating_add(1);
        Some((extent, residual * residual))
    }

    pub(crate) fn rehearse(&mut self, models: &[Model]) -> i32 {
        if self.ready {
            return -1;
        }
        if self.length == 0 {
            return 0;
        }
        let Some(model) = models.get(self.group as usize) else {
            return -2;
        };
        let record = self.replay[self.cursor];
        self.cursor = (self.cursor + 1) % self.length;
        if self.lesson(model, record, true).is_some() {
            2
        } else {
            -2
        }
    }

    /// Safety: sole consumer of this event ring. No other producer may publish snapshots.
    pub(crate) unsafe fn microstep(
        &mut self,
        lane: &Lane,
        models: &[Model],
        each: u64,
        saturate: bool,
        stats: &mut Update,
    ) -> i32 {
        if self.ready || each == 0 {
            return -1;
        }
        let event = unsafe { lane.dequeue() };
        let Some(e) = event else {
            return if saturate { self.rehearse(models) } else { 0 };
        };
        if e.group >= models.len() as u64
            || e.tick / each != e.group
            || e.tick == u64::MAX
            || e.tick < self.seen
        {
            return -3;
        }
        self.seen = e.tick + 1;
        let model = &models[e.group as usize];
        if self.group != e.group {
            self.reset(model, e.group);
        }
        if e.action >= 2 || e.context >= 8 || e.reward > 1 {
            return -4;
        }
        let accepted = self.guard.admit(&e);
        let Some((extent, loss)) = (if accepted {
            self.lesson(model, e, false)
        } else {
            Some((0., 0.))
        }) else {
            return -4;
        };
        if accepted && e.reward != 0 {
            self.replay[self.next] = e;
            self.next = (self.next + 1) % 64;
            self.length = (self.length + 1).min(64);
        }
        self.view.observed = e.tick;
        self.view.release_ns = e.release;
        self.view.serial = self.serial + 1;
        self.view.checksum = self.view.check_value();
        unsafe {
            self.writer.stage(&lane.snapshots, &self.view);
        }
        self.ready = true;
        *stats = Update {
            source: e.tick,
            serial: self.view.serial,
            release_ns: e.release,
            digest: self.view.checksum,
            updates: self.trained,
            changed: u64::from(accepted && e.reward != 0),
            extent,
            gram_loss: loss,
        };
        1
    }

    /// Safety: exclusive writer, same lane for the full session.
    pub(crate) unsafe fn submit(&mut self, lane: &Lane, permit: bool) -> i32 {
        if !self.ready {
            return -1;
        }
        self.ready = false;
        if permit {
            self.serial += 1;
            unsafe {
                self.writer.commit(&lane.snapshots);
            }
        }
        0
    }
}

impl Teacher {
    pub(crate) fn transfer(
        &mut self,
        w: &mut crate::checkpoint::Wire<'_>,
        tick: u64,
        contexts: usize,
        serial: u64,
        release: u64,
    ) -> Option<()> {
        if self.ready {
            return None;
        }
        w.number(&mut self.group, 0)?;
        w.number(&mut self.seen, tick - 1)?;
        w.number(&mut self.serial, self.seen)?;
        if self.seen != tick - 1 || self.serial != serial {
            return None;
        }
        self.view.coefficients(w)?;
        w.number(&mut self.length, 64)?;
        w.number(&mut self.cursor, 63)?;
        w.number(&mut self.next, 63)?;
        w.word(&mut self.trained)?;
        if self.cursor >= self.length.max(1) || (self.length < 64 && self.next != self.length) {
            return None;
        }
        for (i, e) in self.replay.iter_mut().enumerate() {
            w.number(&mut e.tick, tick - 2)?;
            w.number(&mut e.release, release - 1)?;
            w.number(&mut e.group, 0)?;
            w.finite(&mut e.x, 128.)?;
            w.number(&mut e.action, 1)?;
            w.number(&mut e.reward, 1)?;
            w.number(&mut e.context, (contexts - 1) as u64)?;
            if (i < self.length) != (e.reward == 1) || (e.reward == 1 && e.release == 0) {
                return None;
            }
        }
        for row in self.prototypes.iter_mut().flatten() {
            w.finite(row, 1.0000001)?;
        }
        for count in self.counts.iter_mut().flatten() {
            w.number(count, self.trained)?;
        }
        Some(())
    }

    pub(crate) fn bootstrap(&mut self, lane: &Lane, snapshot: &Snapshot) {
        // Both owners are quiescent, with a fresh mailbox and endpoint tokens.
        unsafe {
            self.writer.publish(&lane.snapshots, snapshot);
        }
    }
}
