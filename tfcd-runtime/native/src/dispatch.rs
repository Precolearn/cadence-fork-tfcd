// SPDX-License-Identifier: GPL-3.0-only
//! Detect OS-enabled SIMD once outside a live foreground. Uninitialized means base ISA.
use core::sync::atomic::{AtomicU32, Ordering};

static WIDTH: AtomicU32 = AtomicU32::new(0);

#[cfg(target_arch = "x86_64")]
fn detect() -> u32 {
    use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};
    let state = (1 << 26) | (1 << 27) | (1 << 28);
    if __cpuid(0).eax < 7 || __cpuid(1).ecx & state != state {
        return 0;
    }
    // OSXSAVE and XSAVE have been confirmed. Only inspect the enabled XCR0 bits.
    let os = unsafe { _xgetbv(0) };
    let isa = __cpuid_count(7, 0).ebx;
    if os & 0x6 != 0x6 || isa & (1 << 5) == 0 {
        return 0;
    }
    if os & 0xe6 == 0xe6
        && isa & (1 << 16) != 0
        && __cpuid(1).ecx & ((1 << 12) | (1 << 29)) == ((1 << 12) | (1 << 29))
    {
        512
    } else {
        256
    }
}

pub(crate) fn initialize() {
    #[cfg(target_arch = "x86_64")]
    WIDTH.store(detect(), Ordering::Relaxed);
}

#[inline]
pub(crate) fn width() -> u32 {
    WIDTH.load(Ordering::Relaxed)
}

#[no_mangle]
pub extern "C" fn tfcd_vector_width() -> u32 {
    width()
}
