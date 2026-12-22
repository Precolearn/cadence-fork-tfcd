// SPDX-License-Identifier: GPL-3.0-only
//! Software-only MPS2 AN386 test target, no physical board support.
//! Read the fixture in place. UART0 carries the binary stream and a
//! diagnostic trailer for the test harness. No file access or semihosting.
#![no_main]
#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::{asm, global_asm};
use core::ptr::{read_volatile, write_volatile};
use tfcd_edge::{Encoder, Position, MAGIC, MAX_PACKET};

#[link_section = ".sample"]
#[used]
static INPUT: [u8; 716800] = *include_bytes!("../../src/tfcd/data/listen.bin");

// The linker script rejects any mutable statics. Fill the complete stack
// arena before entering Rust. After it returns, check the lowest touched
// address before calling the serial diagnostic path.
global_asm!(
    r#"
    .syntax unified
    .thumb
    .section .vectors, "a", %progbits
    .word 0x20004000
    .word Reset
    .rept 14
    .word Failed
    .endr
    .section .text.Reset, "ax", %progbits
    .global Reset
    .type Reset, %function
    .thumb_func
Reset:
    ldr r1, =0x20000000
    ldr r2, =0x20004000
    ldr r3, =0x5aa5c33c
1:
    str r3, [r1], #4
    cmp r1, r2
    blo 1b
    bl application
    ldr r1, =0x20000000
    ldr r2, =0x20004000
    ldr r3, =0x5aa5c33c
2:
    ldr r4, [r1]
    cmp r3, r4
    bne 3f
    adds r1, #4
    cmp r1, r2
    blo 2b
3:
    subs r1, r2, r1
    bl result
    .type Failed, %function
    .thumb_func
Failed:
    wfi
    b Failed
"#
);

const UART0: usize = 0x4000_4000;

fn write(data: &[u8]) {
    for &byte in data {
        // CMSDK APB UART0. The virtual transmitter accepts one byte
        // when TXFULL is clear. Only the test foreground writes here.
        unsafe {
            while read_volatile((UART0 + 4) as *const u32) & 1 != 0 {
                core::hint::spin_loop()
            }
            write_volatile(UART0 as *mut u32, u32::from(byte));
        }
    }
}

#[no_mangle]
pub extern "C" fn application() -> u32 {
    unsafe {
        write_volatile((UART0 + 0x10) as *mut u32, 217);
        write_volatile((UART0 + 8) as *mut u32, 1);
    }
    let Ok(mut node) = Encoder::new(Position::EMPTY) else {
        return 1;
    };
    let mut packet = [0u8; MAX_PACKET];
    write(MAGIC);
    for frame in INPUT.chunks_exact(28) {
        let Ok(count) = node.push(frame, &mut packet) else {
            return 2;
        };
        if count > 0 {
            write(&packet[..count]);
        }
    }
    let Ok(count) = node.finish(&mut packet) else {
        return 3;
    };
    write(&packet[..count]);
    if node.observed().saved != 1024 || node.observed() != node.sent() || node.pending() != 0 {
        return 4;
    }
    0
}

#[no_mangle]
pub extern "C" fn result(status: u32, stack: u32) -> ! {
    write(b"TFCDEND1");
    for n in [
        status,
        stack,
        core::mem::size_of::<Encoder>() as u32,
        INPUT.len() as u32,
    ] {
        write(&n.to_le_bytes())
    }
    loop {
        unsafe { asm!("wfi", options(nomem, nostack, preserves_flags)) }
    }
}
