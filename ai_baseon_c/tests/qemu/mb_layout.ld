/* The board maps its 128 MiB DDR at 0x90000000. The generic loader supplies
 * the ELF PT_LOAD mapping including the zero-filled tail for static storage. */
ENTRY(_start)
SECTIONS
{
    . = 0x90100000;
    .text : { KEEP(*(.text.entry)) *(.text .text.*) }
    .rodata : { *(.rodata .rodata.*) }
    .sdata2 : { _SDA2_BASE_ = . + 0x8000; *(.sdata2 .sdata2.* .sbss2 .sbss2.*) }
    .data : { *(.data .data.*) }
    .sdata : { _SDA_BASE_ = . + 0x8000; *(.sdata .sdata.* .sbss .sbss.*) }
    .bss (NOLOAD) : { *(.bss .bss.*) *(COMMON) }
    . = ALIGN(16);
    end = .;
    _end = .;
    stack_top = . + 0x10000;
}
