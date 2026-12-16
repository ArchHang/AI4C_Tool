/* QEMU virt 裸机入口，仅用于测试。由加载器装入数据段，不依赖操作系统。 */
.section .text.start, "ax"
.globl _start
.option push
.option arch, +zicsr
_start:
    .option push
    .option norelax
    la gp, __global_pointer$
    .option pop
    la sp, __stack_top
    la t0, .Ltrap
    csrw mtvec, t0

    /* 只有实际编译了相应指令时才初始化浮点或向量上下文。 */
#ifdef __riscv_flen
    li t0, 0x6000
    csrs mstatus, t0
    csrw fcsr, zero
#endif
#ifdef __riscv_vector
    li t0, 0x600
    csrs mstatus, t0
    csrw vstart, zero
#endif
    la t0, __bss_start
    la t1, __bss_end
.Lclear:
    bgeu t0, t1, .Lrun
    sw zero, 0(t0)
    addi t0, t0, 4
    j .Lclear
.Lrun:
    call run_models
    bnez a0, .Lerror
    li t0, 0x5555
    j .Lexit
.balign 4
.Ltrap:
    csrr a0, mcause
    addi a0, a0, 32
.Lerror:
    slli a0, a0, 16
    li t0, 0x3333
    or t0, t0, a0
.Lexit:
    li t1, 0x100000
    sw t0, 0(t1)
    j .Lexit

/* 通过 virt 的 16550 串口逐字节发送以零结尾的测试记录。 */
.globl qemu_write
qemu_write:
    li t0, 0x10000000
.Lsend:
    lbu t1, 0(a0)
    beqz t1, .Ldone
.Lready:
    lbu t2, 5(t0)
    andi t2, t2, 32
    beqz t2, .Lready
    sb t1, 0(t0)
    addi a0, a0, 1
    j .Lsend
.Ldone:
    ret
.option pop
