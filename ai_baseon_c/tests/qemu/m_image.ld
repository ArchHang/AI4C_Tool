/* Use the same bounded RAM footprint on MPS2 and Netduino Plus 2.
 * qemu_rom_base selects the board's boot memory. The CPU reads the reset
 * vectors at zero through its boot alias when this address is 0x08000000. */
ENTRY(reset_handler)
MEMORY {
    ROM (rx) : ORIGIN = qemu_rom_base, LENGTH = 1024K
    RAM (rw) : ORIGIN = 0x20000000, LENGTH = 128K
}
SECTIONS {
    .vectors : { KEEP(*(.vectors)) } > ROM
    .text : { *(.text .text.*) *(.rodata .rodata.*) } > ROM
    .ARM.exidx : { *(.ARM.exidx*) } > ROM
    .data : {
        . = ALIGN(4);
        data_start = .;
        *(.data .data.*)
        . = ALIGN(4);
        data_end = .;
    } > RAM AT> ROM
    data_load = LOADADDR(.data);
    .bss (NOLOAD) : {
        . = ALIGN(4);
        bss_start = .;
        *(.bss .bss.*) *(COMMON)
        . = ALIGN(4);
        bss_end = .;
    } > RAM
    end = .;
    stack_top = ORIGIN(RAM) + LENGTH(RAM);
    ASSERT(bss_end + 8192 <= stack_top, "Cortex-M test image needs at least 8 KiB stack")
}
