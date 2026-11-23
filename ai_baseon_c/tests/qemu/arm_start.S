/* Bare-metal Arm test entry. Selecting an exception level, enabling the FPU and
 * passing semihosting argument registers require target instructions. */
.section .text.entry, "ax"
.global _start
.global qemu_write
#if defined(__aarch64__)
_start:
    ldr x0, =stack_top
    mov sp, x0
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne 1f
    msr cptr_el3, xzr
1:  cmp x0, #8
    b.lo 2f
    msr cptr_el2, xzr
2:  mov x0, #(3 << 20)
    msr cpacr_el1, x0
    isb
    msr fpcr, xzr
    bl run_models
    mov x2, #0x26
    movk x2, #2, lsl #16
    stp x2, x0, [sp, #-16]!
    mov x1, sp
    mov x0, #0x20
    hlt #0xf000
3:  b 3b

qemu_write:
    mov x1, x0
    mov x0, #4
    hlt #0xf000
    ret
#else
.syntax unified
.arm
_start:
    ldr sp, =stack_top
    mrc p15, 0, r0, c1, c0, 2
    orr r0, r0, #(15 << 20)
    mcr p15, 0, r0, c1, c0, 2
    isb
    mov r0, #(1 << 30)
    vmsr fpexc, r0
    mov r0, #0
    vmsr fpscr, r0
    bl run_models
    mov r1, r0
    ldr r0, =0x20026
    push {r0, r1}
    mov r1, sp
    mov r0, #0x20
    svc #0x123456
1:  b 1b

qemu_write:
    mov r1, r0
    mov r0, #4
    svc #0x123456
    bx lr
#endif
