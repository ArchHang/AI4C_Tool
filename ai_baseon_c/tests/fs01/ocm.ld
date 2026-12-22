/* DR1M90M. Reserve the boot area and only map the backed-up OCM window. */
ENTRY(_start)
PHDRS { code PT_LOAD FLAGS(5); data PT_LOAD FLAGS(6); }
MEMORY { ram (rwx) : ORIGIN = 0x61010000, LENGTH = 0x24000 }
/* Boundary vectors need 2 x 65794 bytes but return only the header. */
__report = DEFINED(edge_case) ? 0x61034000 : 0x61030000;
SECTIONS
{
    .text : {
        KEEP(*(.boot))
        . = ALIGN(2048);
        KEEP(*(.vectors))
        *(.text .text.*)
        *(.rodata .rodata.*)
    } > ram :code
    /* 仅权重位置对照固件使用，起始和结束都与普通代码页隔离。 */
    .bench_weights : ALIGN(4096) {
        __weight_base = .;
        KEEP(*(.bench_weights))
        . = ALIGN(4096);
        __weight_end = .;
    } > ram :code
    .data : ALIGN(4096) {
        __writable = .;
        *(.data .data.* .sdata .sdata.*)
        *(.got .got.*)
        BYTE(0)
    } > ram :data
    .bss (NOLOAD) : ALIGN(16) {
        __bss_start = .;
        *(.bss .bss.* .sbss .sbss.*)
        *(COMMON)
        . = ALIGN(16);
        __bss_end = .;
        end = .;
        _end = .;
    } > ram :data
    ASSERT(done == 0x61010004, "Unexpected park address")
    ASSERT(__bss_start >= __writable, "BSS in read-only pages")
    ASSERT(__bss_end <= __report, "Overlaps result area")
    /DISCARD/ : { *(.comment*) *(.note*) *(.eh_frame*) }
}
