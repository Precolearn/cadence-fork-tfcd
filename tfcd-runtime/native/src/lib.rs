// SPDX-License-Identifier: GPL-3.0-only
#![cfg_attr(not(test), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]

pub mod abi;
mod actor;
mod checkpoint;
pub mod control;
mod dispatch;
pub mod exchange;
mod guard;
mod lane;
pub mod motor;
mod sleep;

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
