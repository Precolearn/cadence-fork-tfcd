// SPDX-License-Identifier: GPL-3.0-only
//! Only for the MPS2-AN386 system model. Input and output are streamed.
//! No fixture, allocator, semihosting or mutable static data.
#![no_main]
#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::{asm, global_asm};
use core::ptr::{read_volatile, write_volatile};
use tfcd_brief::{Encoder, MAGIC, MAX_PACKET};
use tfcd_edge::Position;

// PRIMASK stays set. Only UART0 RX is enabled in the NVIC. Its pending
// state wakes WFI without exception entry. No foreground memory is shared.
global_asm!(
    r#"
    .syntax unified
    .thumb
    .section .vectors, "a", %progbits
    .word 0x20004000
    .word Reset
    .rept 15
    .word Failed
    .endr
    .section .text.Reset, "ax", %progbits
    .global Reset
    .type Reset, %function
    .thumb_func
Reset:
    cpsid i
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
    subs r0, r2, r1
    bl report_stack
    .type Failed, %function
    .thumb_func
Failed:
    wfi
    b Failed
"#
);

const UART: usize = 0x4000_4000;
const ISER: usize = 0xe000_e100;
const ICPR: usize = 0xe000_e280;
const RX: u32 = 2;

fn send(data: &[u8]) {
    for &value in data {
        // Virtual CMSDK APB UART. Wait for space only when transmitting.
        unsafe {
            while read_volatile((UART + 4) as *const u32) & 1 != 0 {
                core::hint::spin_loop()
            }
            write_volatile(UART as *mut u32, u32::from(value))
        }
    }
}

struct Input {
    waits: u32,
    bytes: u32,
}

impl Input {
    fn read<const N: usize>(&mut self) -> Result<[u8; N], u32> {
        let mut data = [0; N];
        for dest in &mut data {
            loop {
                // Clear sticky RX, then its pending bit. Check data after both
                // clears: an input during this sequence must not be lost.
                let state = unsafe {
                    write_volatile((UART + 12) as *mut u32, RX);
                    write_volatile(ICPR as *mut u32, 1);
                    asm!("dsb", "isb", options(nostack, preserves_flags));
                    read_volatile((UART + 4) as *const u32)
                };
                if state & 12 != 0 {
                    return Err(1);
                }
                if state & RX != 0 {
                    *dest = unsafe { read_volatile(UART as *const u32) as u8 };
                    self.bytes += 1;
                    break;
                }
                self.waits = self.waits.checked_add(1).ok_or(2u32)?;
                unsafe { asm!("dsb", "wfi", "isb", options(nostack, preserves_flags)) }
            }
        }
        Ok(data)
    }
}

fn serve(port: &mut Input) -> Result<(), u32> {
    let start = Position {
        through: i64::from_le_bytes(port.read()?),
        saved: u64::from_le_bytes(port.read()?),
        stable: port.read::<1>()?[0],
        seen: port.read::<1>()?[0],
    };
    let mut unit = Encoder::new(start).map_err(|_| 3u32)?;
    let count = u32::from_le_bytes(port.read()?);
    if count > 1_000_000 || &port.read::<8>()? != b"TFCDI001" {
        return Err(4);
    }
    send(MAGIC);
    let mut out = [0; MAX_PACKET];
    for _ in 0..count {
        let frame = port.read::<28>()?;
        let n = unit.push(&frame, &mut out).map_err(|e| 16 + e as u32)?;
        if n > 0 {
            send(&out[..n]);
        }
    }
    if &port.read::<8>()? != b"FINISH01" {
        return Err(5);
    }
    let n = unit.finish(&mut out).map_err(|e| 32 + e as u32)?;
    send(&out[..n]);
    Ok(())
}

#[no_mangle]
pub extern "C" fn application() {
    unsafe {
        write_volatile((UART + 0x10) as *mut u32, 217);
        write_volatile((UART + 8) as *mut u32, 11);
        write_volatile(ISER as *mut u32, 1);
        // QEMU 8.2 CMSDK only signals chardev readiness on a DATA read.
        // The sender must wait for READY001, so no valid input can be lost.
        let _ = read_volatile(UART as *const u32);
    }
    send(b"READY001");
    let mut port = Input { waits: 0, bytes: 0 };
    let status = serve(&mut port).err().unwrap_or(0);
    unsafe {
        write_volatile((UART + 8) as *mut u32, 1);
        write_volatile((UART + 12) as *mut u32, RX);
        write_volatile(ICPR as *mut u32, 1);
    }
    send(b"TFCDARM1");
    for field in [
        status,
        port.bytes,
        port.waits,
        core::mem::size_of::<Encoder>() as u32,
    ] {
        send(&field.to_le_bytes())
    }
}

#[no_mangle]
pub extern "C" fn report_stack(depth: u32) -> ! {
    send(&depth.to_le_bytes());
    loop {
        unsafe { asm!("wfi", options(nomem, nostack, preserves_flags)) }
    }
}
