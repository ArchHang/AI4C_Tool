/* Bare-metal MicroBlaze ABI entry: initialize the two small-data anchors and
 * the first stack frame before calling any C code. */
.section .text.entry, "ax"
.global _start
_start:
    la r13, r0, _SDA_BASE_
    la r2, r0, _SDA2_BASE_
    la r1, r0, stack_top-32
    brlid r15, run_models
    nop
    add r5, r0, r3
    brlid r15, qemu_finish
    nop
1:  bri 1b
