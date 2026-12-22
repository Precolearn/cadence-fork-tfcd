// SPDX-License-Identifier: GPL-3.0-only
//! Single-stream E2 and two-stage intervention evidence. No device or network I/O.
#![cfg_attr(not(test), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]
#[path = "../../native/src/control.rs"]
#[allow(dead_code)]
mod control;
mod evidence;
mod intervene;
mod math;
mod memory;
mod random;
use core::f64::consts::FRAC_PI_2 as RIGHT;
use core::mem::{align_of, size_of};
use memory::{Map, NONE};
use random::Stream;
const D: usize = 24;
const MAGIC: u64 = 0x54464344414e5303;
const FIELDS: usize = 24;
type Eye = [f64; D];

fn trap() -> ! {
    panic!("invalid intervention transition");
}
#[cfg(not(test))]
#[panic_handler]
fn fault(_: &core::panic::PanicInfo) -> ! {
    // The host watchdog must withdraw the actuator lease on process death.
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
        core::hint::spin_loop();
    }
}

// Linker anchor for unwind tables in the distributed core library. This crate aborts on panic.
#[cfg(not(test))]
#[no_mangle]
pub extern "C" fn rust_eh_personality() -> ! {
    panic!("unwind attempted in an abort-only runtime");
}

fn angle(x: &Eye, y: &Eye) -> f64 {
    let (mut xx, mut yy, mut xy) = (0., 0., 0.);
    for i in 0..D {
        let a = 2. * x[i] - 1.;
        let b = 2. * y[i] - 1.;
        xx += a * a;
        yy += b * b;
        xy += a * b;
    }
    math::angle(
        ((xy + 0.5625) / (math::root(xx + 0.5625) * math::root(yy + 0.5625))).clamp(-1., 1.),
    )
}

#[repr(C)]
struct Agent {
    policy: Stream,
    pair: intervene::Pair,
    mark: u64,
    map: Map,
    prev: usize,
    last: usize,
    prior: Eye,
    usual: Eye,
    fast: f64,
    slow: f64,
    recent: f64,
    demand: f64,
    persistence: f64,
    ans: control::Gate,
}
impl Agent {
    fn measure(&mut self, x: &Eye) -> f64 {
        let mut result: f64 = 0.;
        if self.prev != NONE {
            for (i, &value) in x.iter().enumerate() {
                let gap = (value - self.prior[i]).abs();
                let unit = 2. * self.usual[i] + 0.05;
                if gap > unit {
                    result = result.max(math::surprise(gap / unit));
                }
                let share = if gap > self.usual[i] { 0.5 } else { 0.01 };
                self.usual[i] += share * (gap - self.usual[i]);
            }
        }
        self.prior = *x;
        result
    }
    fn step(&mut self, x: &Eye, draw: Option<extern "C" fn() -> u32>) -> Option<[u64; FIELDS]> {
        let surprise = self.measure(x);
        let prior = if self.prev != NONE {
            self.map.links[self.prev]
        } else {
            [NONE; 4]
        };
        let expected = prior[self.last];
        let theta = if expected == NONE {
            RIGHT
        } else {
            angle(x, &self.map.mean[expected])
        };
        let (u, matched, revisit, evicted) = self.map.read(x);
        let err = if revisit {
            0.70 * (angle(x, &self.map.codes[u]) / RIGHT) + 0.30 * (theta / RIGHT).min(1.)
        } else {
            1.
        };
        self.fast += 0.30 * (err - self.fast);
        self.slow += 0.003 * (err - self.slow);
        let progress = (self.slow - self.fast).max(0.);
        if self.prev != NONE && !(evicted && u == self.prev) {
            self.map.links[self.prev][self.last] = u;
            self.map.count[self.prev][self.last] += 1;
        }
        let frontier = self.map.frontier(u) as u8 as f64;
        let (imbalance, uncertainty) = self.map.exploration();
        let shock = expected != NONE && expected != u && matched && theta > 0.65;
        self.recent = (0.62 * self.recent).max(shock as u8 as f64);
        let gain = (10. * progress).min(1.);
        let support = (5. * self.map.resume).min(1.);
        let score = gain
            * uncertainty
            * (0.88 * (theta / 1.1).min(1.)
                + frontier
                + 0.92 * support * imbalance
                + 0.09 * surprise.min(1.))
            + 1.10 * self.recent;
        self.demand = 0.35 * self.demand + 0.65 * score;
        self.persistence = 0.97 * self.persistence + 0.03 * score;
        let signal = self.demand - 0.12 * self.persistence;
        self.ans = self
            .ans
            .next(if signal >= 0.58 || self.pair.needs_review(progress) {
                2
            } else if signal < 0.26 {
                0
            } else {
                1
            })
            .unwrap_or_else(|| trap());
        let mut evidence = [0u64; 12];
        self.pair.observe(x, u, matched, shock, &mut evidence);
        if evidence[5] == 1 {
            self.map.reset();
            self.map.count.fill([0; 4]);
            self.map.interrupt();
        }
        let ready = self.ans.mode == 1;
        let plan = self
            .map
            .decide(u, ready && self.pair.certified(), &mut self.policy);
        let (choice, tier) = self.pair.decide(
            x,
            &self.map,
            u,
            self.map.tick - 1,
            progress,
            ready,
            plan,
            &mut evidence,
            draw,
        )?;
        if choice != plan {
            self.map.interrupt();
        }
        // Arm 3 reserves key 4 for a real null interval. Never add it to the four-key map.
        self.prev = if choice == 4 { NONE } else { u };
        self.last = if choice == 4 { 0 } else { choice };
        let mut out = [0u64; FIELDS];
        out[..12].copy_from_slice(&[
            self.map.tick - 1,
            choice as u64,
            self.ans.mode as u64,
            self.ans.charge as u64,
            tier,
            u as u64,
            u64::from(shock),
            u64::from(revisit),
            u64::from(matched),
            theta.to_bits(),
            progress.to_bits(),
            score.to_bits(),
        ]);
        out[12..].copy_from_slice(&evidence);
        Some(out)
    }
}

/// Arena bytes, alignment, number of input channels, output width, ordinal limit and ABI.
#[no_mangle]
pub extern "C" fn tfcd_ans_size(item: u32) -> u64 {
    match item {
        0 => size_of::<Agent>() as u64,
        1 => align_of::<Agent>() as u64,
        2 => D as u64,
        3 => FIELDS as u64,
        4 => evidence::MAX_PAIRS,
        5 => MAGIC,
        _ => 0,
    }
}

/// # Safety
/// Exclusive fresh storage, aligned to tfcd_ans_size(1), plus two disjoint initialized
/// four-word PCG states. Arm 0 and 1 are diagnostic ablations. Arm 2 is the two-test policy.
#[no_mangle]
pub unsafe extern "C" fn tfcd_ans_init(
    raw: *mut u8,
    capacity: usize,
    seed: *const u64,
    spent: u64,
    arm: u32,
) -> i32 {
    if raw.is_null()
        || !raw.cast::<Agent>().is_aligned()
        || capacity < size_of::<Agent>()
        || seed.is_null()
        || !seed.is_aligned()
        || spent >= evidence::MAX_PAIRS
        || arm > 3
    {
        return -1;
    }
    let keys = unsafe { core::slice::from_raw_parts(seed, 8) };
    if keys[2] & 1 == 0 || keys[6] & 1 == 0 || keys[..4] == keys[4..] {
        return -2;
    }
    let a = unsafe {
        raw.write_bytes(0, size_of::<Agent>());
        &mut *raw.cast::<Agent>()
    };
    a.mark = MAGIC;
    a.policy.seed(&keys[..4]);
    a.pair.setup(&keys[4..], spent, arm);
    a.map.reset();
    a.prev = NONE;
    a.fast = 1.;
    a.slow = 1.;
    a.ans = control::Gate::START;
    0
}

/// # Safety
/// One initialized exclusive owner, disjoint from an aligned 24-element input and
/// 24-word output. Stop on any negative status. Save the cumulative pair ordinal.
#[no_mangle]
pub unsafe extern "C" fn tfcd_ans_tick(raw: *mut u8, input: *const f64, output: *mut u64) -> i32 {
    unsafe { tick(raw, input, output, None) }
}

/// # Safety
/// Same contract as tfcd_ans_tick. The source must return an independent uniform
/// nibble on demand or a value >= 16 on error. It must never reenter this agent.
#[no_mangle]
pub unsafe extern "C" fn tfcd_ans_tick_random(
    raw: *mut u8,
    input: *const f64,
    output: *mut u64,
    draw: Option<extern "C" fn() -> u32>,
) -> i32 {
    if draw.is_none() {
        return -4;
    }
    unsafe { tick(raw, input, output, draw) }
}

unsafe fn tick(
    raw: *mut u8,
    input: *const f64,
    output: *mut u64,
    draw: Option<extern "C" fn() -> u32>,
) -> i32 {
    if raw.is_null()
        || !raw.cast::<Agent>().is_aligned()
        || input.is_null()
        || !input.is_aligned()
        || output.is_null()
        || !output.is_aligned()
    {
        return -1;
    }
    let a = unsafe { &mut *raw.cast::<Agent>() };
    if a.mark != MAGIC || a.map.tick >= (1 << 48) || a.pair.exhausted() {
        return -2;
    }
    let x = unsafe { &*input.cast::<Eye>() };
    if x.iter().any(|v| !v.is_finite() || v.abs() > 16.) {
        return -3;
    }
    let Some(result) = a.step(x, draw) else {
        a.mark = 0;
        return -4;
    };
    unsafe {
        output.cast::<[u64; FIELDS]>().write(result);
    }
    0
}
