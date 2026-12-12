/* SRAM image. Only the application constants and its scratch space live in SDRAM. */
ENTRY(reset_handler)
MEMORY {
    AXI (rwx) : ORIGIN = 0x24000000, LENGTH = 512K
    EXT (rw) : ORIGIN = 0xd0000000, LENGTH = 64M
}
SECTIONS {
    .vectors : { KEEP(*(.vectors)) } > AXI
    .text : { *(.text .text.*) } > AXI
    .ARM.exidx : { *(.ARM.exidx*) } > AXI
    .payload : {
        payload_start = .;
        *case_*.o(.rodata .rodata.*)
        . = ALIGN(32);
        payload_end = .;
    } > EXT
    .scratch (NOLOAD) : {
        . = ALIGN(32);
        scratch_start = .;
        *case_*.o(.bss .bss.* COMMON)
        . = ALIGN(32);
        scratch_end = .;
    } > EXT
    .rodata : { *(.rodata .rodata.*) } > AXI
    .data : { *(.data .data.*) . = ALIGN(4); } > AXI
    .bss (NOLOAD) : {
        bss_start = .;
        *(.bss .bss.* COMMON)
        . = ALIGN(4);
        bss_end = .;
    } > AXI
    end = .;
    /* DTCM: 96 KiB mailbox followed by a 32 KiB stack. */
    stack_top = 0x20020000;
    ASSERT(bss_end <= 0x24080000, "internal RAM overflow")
}
