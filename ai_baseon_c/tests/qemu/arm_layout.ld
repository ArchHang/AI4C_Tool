/* The QEMU generic loader copies the ELF PT_LOAD segments, including zero-fill
 * of .bss, into board RAM. Each virtual board starts with a fresh image. */
ENTRY(_start)
SECTIONS
{
    . = ram_base;
    .text : { KEEP(*(.text.entry)) *(.text .text.*) }
    .rodata : { *(.rodata .rodata.*) }
    .ARM.exidx : { *(.ARM.exidx*) }
    .data : { *(.data .data.*) }
    .bss (NOLOAD) : { *(.bss .bss.*) *(COMMON) }
    . = ALIGN(16);
    end = .;
    _end = .;
    stack_top = . + 0x10000;
}
