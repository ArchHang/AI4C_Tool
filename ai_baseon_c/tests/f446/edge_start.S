/* Standalone F446 numerical-test entry. SWD reads results after completion. */
.syntax unified
.thumb
.section .vectors, "a", %progbits
.balign 512
.word stack_top
.word reset_handler
.rept 110
.word fault_handler
.endr

.section .text.reset_handler, "ax", %progbits
.thumb_func
.global reset_handler
reset_handler:
    cpsid i                 /* No peripherals or interrupts participate in this test. */
    ldr r0, =0x20000000
    movs r1, #0
    str r1, [r0, #4]        /* Invalidate any record left by an earlier reset. */
    ldr r0, =0xe000ed88
    ldr r1, [r0]
    orr r1, r1, #(15 << 20)
    str r1, [r0]            /* Enable both FPU coprocessors before entering C. */
    dsb
    isb
    ldr r0, =data_load
    ldr r1, =data_start
    ldr r2, =data_end
1:  cmp r1, r2
    bhs 2f
    ldr r3, [r0], #4
    str r3, [r1], #4
    b 1b
2:  ldr r1, =bss_start
    ldr r2, =bss_end
    movs r3, #0
3:  cmp r1, r2
    bhs 4f
    str r3, [r1], #4
    b 3b
4:  bl run_models
5:  b 5b

.thumb_func
fault_handler:
    ldr r0, =0x20000000
    ldr r1, =0x4641554c    /* FAUL: a fault invalidates incomplete data. */
    str r1, [r0, #4]
    dsb
6:  b 6b
.section .note.GNU-stack, "", %progbits
