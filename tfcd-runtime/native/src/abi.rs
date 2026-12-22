// SPDX-License-Identifier: GPL-3.0-only
//! Stable C ABI. A host supplies three preallocated, 64-byte aligned, disjoint regions.
use crate::{
    actor::{Actor, Decision},
    lane::{Lane, Model},
    sleep::{Teacher, Update},
};
use core::{ffi::c_void, mem::size_of, slice};

pub const ABI: u64 = 0x5446434400030002;

#[no_mangle]
pub extern "C" fn tfcd_abi() -> u64 {
    ABI
}
#[no_mangle]
pub extern "C" fn tfcd_size(item: u32) -> usize {
    match item {
        0 => size_of::<Lane>(),
        1 => size_of::<Actor>(),
        2 => size_of::<Teacher>(),
        3 => size_of::<Model>(),
        4 => size_of::<Decision>(),
        5 => size_of::<Update>(),
        _ => 0,
    }
}

fn valid<T>(ptr: *const T) -> bool {
    !ptr.is_null() && ptr.is_aligned()
}

/// # Safety
/// Regions are disjoint, writable for tfcd_size(i) bytes, initialized exactly once with no live readers.
#[no_mangle]
pub unsafe extern "C" fn tfcd_initialize(
    shared: *mut c_void,
    foreground: *mut c_void,
    background: *mut c_void,
) -> i32 {
    let (p, a, b) = (
        shared.cast::<Lane>(),
        foreground.cast::<Actor>(),
        background.cast::<Teacher>(),
    );
    if !valid(p) || !valid(a) || !valid(b) {
        return -1;
    }
    crate::dispatch::initialize();
    unsafe {
        p.write_bytes(0, 1);
        (*p).initialize();
        a.write(Actor::NEW);
        b.write(Teacher::NEW);
    }
    0
}

/// # Safety
/// Exclusive foreground and Decision, single live lane, four doubles x and immutable certified model.
/// Every begin must be followed by one seal before the next begin.
#[no_mangle]
pub unsafe extern "C" fn tfcd_begin(
    shared: *const c_void,
    foreground: *mut c_void,
    model: *const Model,
    x: *const f64,
    tick: u64,
    each: u64,
    release: u64,
    entered: u64,
    reward: u64,
    tau: u64,
    worker: u32,
    output: *mut Decision,
) -> i32 {
    let (p, a) = (shared.cast::<Lane>(), foreground.cast::<Actor>());
    if !valid(p) || !valid(a) || !valid(model) || !valid(x) || !valid(output) || worker > 1 {
        return -1;
    }
    unsafe {
        output.write(Decision::default());
        (*a).begin(
            &*p,
            &*model,
            &*x.cast::<[f64; 4]>(),
            tick,
            each,
            release,
            entered,
            reward,
            tau,
            worker != 0,
            &mut *output,
        )
    }
}

/// # Safety
/// Pass the same private state, configuration and untouched Decision as the preceding successful begin.
#[no_mangle]
pub unsafe extern "C" fn tfcd_seal(
    foreground: *mut c_void,
    now: u64,
    tau: u64,
    worker: u32,
    output: *mut Decision,
) -> i32 {
    let a = foreground.cast::<Actor>();
    if !valid(a) || !valid(output) || worker > 1 {
        return -1;
    }
    unsafe { (*a).seal(now, tau, worker != 0, &mut *output) }
}

/// # Safety
/// Unique consumer of the event ring. Supply an immutable array of count certified models.
#[no_mangle]
pub unsafe extern "C" fn tfcd_microstep(
    shared: *const c_void,
    background: *mut c_void,
    models: *const Model,
    count: usize,
    each: u64,
    saturate: u32,
    output: *mut Update,
) -> i32 {
    let (p, b) = (shared.cast::<Lane>(), background.cast::<Teacher>());
    if !valid(p)
        || !valid(b)
        || !valid(models)
        || !valid(output)
        || count == 0
        || count > 1024
        || saturate > 1
    {
        return -1;
    }
    unsafe {
        output.write(Update::default());
        (*b).microstep(
            &*p,
            slice::from_raw_parts(models, count),
            each,
            saturate != 0,
            &mut *output,
        )
    }
}

/// # Safety
/// Publish or discard the most recent pending update. Same background owner and same lane.
#[no_mangle]
pub unsafe extern "C" fn tfcd_submit(
    shared: *const c_void,
    background: *mut c_void,
    permit: u32,
) -> i32 {
    let (p, b) = (shared.cast::<Lane>(), background.cast::<Teacher>());
    if !valid(p) || !valid(b) || permit > 1 {
        return -1;
    }
    unsafe { (*b).submit(&*p, permit != 0) }
}

/// # Safety
/// Only valid on exclusively owned storage before the first tick and with the initialized layout.
#[no_mangle]
pub unsafe extern "C" fn tfcd_actor_reset(foreground: *mut c_void) -> i32 {
    let a = foreground.cast::<Actor>();
    if !valid(a) {
        return -1;
    }
    unsafe {
        a.write(Actor::NEW);
    }
    0
}

/// # Safety
/// The consumer owns the initialized lane for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn tfcd_pending(shared: *const c_void) -> i32 {
    let p = shared.cast::<Lane>();
    if !valid(p) {
        return -1;
    }
    i32::from(unsafe { (*p).pending() })
}

/// # Safety
/// The single consumer owns the initialized lane. Exact at quiescence only.
#[no_mangle]
pub unsafe extern "C" fn tfcd_queue_depth(shared: *const c_void) -> u64 {
    let p = shared.cast::<Lane>();
    if !valid(p) {
        return u64::MAX;
    }
    unsafe { (*p).depth() }
}

/// # Safety
/// Exclusive background storage. Same array as in tfcd_microstep.
/// Exposed for exact offline playback of interleaved replay and observation events.
#[no_mangle]
pub unsafe extern "C" fn tfcd_rehearse(
    background: *mut c_void,
    models: *const Model,
    count: usize,
    steps: u64,
) -> i32 {
    let b = background.cast::<Teacher>();
    if !valid(b) || !valid(models) || count == 0 || count > 1024 || steps > 1_000_000 {
        return -1;
    }
    let rows = unsafe { slice::from_raw_parts(models, count) };
    let mut state = 0;
    for _ in 0..steps {
        state = unsafe { (*b).rehearse(rows) };
        if state != 2 {
            break;
        }
    }
    state
}

/// # Safety
/// Quiescent actor, one immutable certified model and four doubles. Offline recall only.
#[no_mangle]
pub unsafe extern "C" fn tfcd_recall(
    foreground: *const c_void,
    model: *const Model,
    x: *const f64,
    context: u32,
) -> i32 {
    let a = foreground.cast::<Actor>();
    if !valid(a) || !valid(model) || !valid(x) {
        return -1;
    }
    unsafe { (*a).recall(&*model, &*x.cast::<[f64; 4]>(), context as usize) }
        .map_or(-1, |k| k as i32)
}

/// # Safety
/// One exclusive teacher and three disjoint writable u64 words. Opt in only at creation.
#[no_mangle]
pub unsafe extern "C" fn tfcd_filter(background: *mut c_void, enable: u32, out: *mut u64) -> i32 {
    let b = background.cast::<Teacher>();
    if !valid(b) || !valid(out) || enable > 1 {
        return -1;
    }
    if enable == 1 && !unsafe { (*b).enable_filter() } {
        return -1;
    }
    let g = unsafe { &(*b).guard };
    unsafe {
        out.cast::<[u64; 3]>()
            .write([u64::from(g.enabled), g.accepted, g.withheld])
    }
    0
}
