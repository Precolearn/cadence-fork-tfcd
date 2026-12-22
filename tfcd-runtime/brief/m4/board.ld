/* Memory map for QEMU mps2-an386 only. No peripheral or boot setup for
 * a physical board. Reserve 16 KiB for the watermark measurement. */
ENTRY(Reset)
MEMORY {
    CODE (rx) : ORIGIN = 0x0, LENGTH = 4M
    RAM (rw) : ORIGIN = 0x20000000, LENGTH = 16K
}
SECTIONS {
    .vectors ORIGIN(CODE) : { KEEP(*(.vectors)) } > CODE
    .text : { *(.text .text.*) } > CODE
    .rodata : { *(.rodata .rodata.*) } > CODE
    .ARM.exidx : { *(.ARM.exidx .ARM.exidx.*) } > CODE
    .sample : ALIGN(16) { KEEP(*(.sample)) } > CODE
    .data : { *(.data .data.*) } > RAM AT > CODE
    .bss (NOLOAD) : { *(.bss .bss.*) *(COMMON) } > RAM
    /DISCARD/ : { *(.ARM.attributes) *(.eh_frame*) }
}
ASSERT(SIZEOF(.vectors) == 68, "expected core plus one external exception vector")
ASSERT(SIZEOF(.sample) == 0, "must not embed the stream")
ASSERT(SIZEOF(.data) == 0, "unexpected mutable static data")
ASSERT(SIZEOF(.bss) == 0, "unexpected BSS")
