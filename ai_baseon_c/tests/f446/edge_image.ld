/* Separate the SWD record, program data and checked stack within the F446RE's SRAM. */
ENTRY(reset_handler)
MEMORY {
    ROM (rx) : ORIGIN = 0x08000000, LENGTH = 512K
    MAIL (rw) : ORIGIN = 0x20000000, LENGTH = 16K
    RAM (rwx) : ORIGIN = 0x20004000, LENGTH = 112K
}
SECTIONS {
    .vectors : { KEEP(*(.vectors)) } > ROM
    .text : { *(.text .text.*) *(.rodata .rodata.*) } > ROM
    .ARM.exidx : { *(.ARM.exidx*) } > ROM
    .data : {
        . = ALIGN(4); data_start = .;
        *(.data .data.*)
        . = ALIGN(4); data_end = .;
    } > RAM AT> ROM
    data_load = LOADADDR(.data);
    .bss (NOLOAD) : {
        . = ALIGN(4); bss_start = .;
        *(.bss .bss.*) *(COMMON)
        . = ALIGN(4); bss_end = .;
    } > RAM
    end = .;
    stack_top = ORIGIN(RAM) + LENGTH(RAM);
    ASSERT(bss_end + 16384 <= stack_top, "Reserve at least 16 KiB for the F446 test stack")
}
