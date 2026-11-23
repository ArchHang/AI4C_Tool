/* Cortex-M exception vectors and Arm semihosting for trusted test firmware.
 * The CPU loads MSP and PC before C can run. BKPT exposes two services only. */
.syntax unified
.thumb

.section .vectors, "a", %progbits
.balign 128
.word stack_top
.word reset_handler
.rept 14
.word fault_handler
.endr

.section .text.reset_handler, "ax", %progbits
.thumb_func
.global reset_handler
reset_handler:
#if defined(__ARM_FP) && __ARM_FP != 0
    ldr r0, =0xe000ed88      /* SCB CPACR. Enable CP10 and CP11 before any C call. */
    ldr r1, [r0]
    orr r1, r1, #(15 << 20)
    str r1, [r0]
    dsb
    isb
#endif
    ldr r0, =data_load      /* Copy initialized words from the ROM image into RAM. */
    ldr r1, =data_start
    ldr r2, =data_end
1:  cmp r1, r2
    bhs 2f
    ldr r3, [r0], #4
    str r3, [r1], #4
    b 1b
2:  ldr r1, =bss_start     /* Clear uninitialized data before entering the test. */
    ldr r2, =bss_end
    movs r3, #0
3:  cmp r1, r2
    bhs 4f
    str r3, [r1], #4
    b 3b
4:  bl run_models
    b semihost_exit

.thumb_func
fault_handler:
    ldr r0, =fault_message
    bl qemu_write
    movs r0, #1
    b semihost_exit

.thumb_func
.global qemu_write
qemu_write:
    mov r1, r0              /* SYS_WRITE0 takes a pointer to a NUL-terminated string. */
    movs r0, #4
    bkpt #0xab
    bx lr

.thumb_func
semihost_exit:
    ldr r1, =0x20026        /* ADP_Stopped_ApplicationExit with the guest status in word 2. */
    push {r0, r1}
    str r1, [sp]
    str r0, [sp, #4]
    mov r1, sp
    movs r0, #0x20          /* SYS_EXIT_EXTENDED. */
    bkpt #0xab
5:  b 5b

.section .rodata, "a", %progbits
fault_message:
    .asciz "Cortex-M guest fault\n"
.section .note.GNU-stack, "", %progbits
