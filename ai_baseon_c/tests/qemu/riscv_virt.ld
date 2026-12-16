/* QEMU virt 单核测试镜像，代码和数据随 ELF 直接装入 RAM。 */
OUTPUT_ARCH(riscv)
ENTRY(_start)
MEMORY {
    RAM (rwx) : ORIGIN = 0x80000000, LENGTH = 16M
}
SECTIONS {
    .text : { KEEP(*(.text.start)) *(.text .text.*) } > RAM
    .rodata : { *(.srodata .srodata.* .rodata .rodata.*) } > RAM
    .data : {
        *(.data .data.*)
        PROVIDE(__global_pointer$ = . + 0x800);
        *(.sdata .sdata.*)
    } > RAM
    .bss (NOLOAD) : {
        . = ALIGN(8);
        __bss_start = .;
        *(.bss .bss.* .sbss .sbss.* COMMON)
        . = ALIGN(8);
        __bss_end = .;
    } > RAM
    _end = .;
    PROVIDE(end = _end);
    __stack_top = ORIGIN(RAM) + LENGTH(RAM);
    ASSERT(_end + 65536 <= __stack_top, "Guest exceeds reserved RAM")
}
