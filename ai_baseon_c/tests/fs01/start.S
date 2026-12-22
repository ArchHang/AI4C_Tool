/* EL3h 测试入口。OpenOCD 负责原通用寄存器和 OCM，固件恢复其余被修改的状态。
 * 0x61030000 为结果，35000 起三页为页表，38000 起为 16 KiB 栈，3c000 为保存区。 */
.section .boot, "ax"
.global _start, done
_start:
    b enter
done:
    b done

.macro save reg, off
    mrs x9, \reg
    str x9, [x28, #\off]
.endm
.macro restore reg, off
    ldr x9, [x28, #\off]
    msr \reg, x9
.endm

enter:
    ldr x28, =0x6103c000
    ldr x27, =__report
    mov sp, x28
    mrs x0, midr_el1
    mrs x1, mpidr_el1
    mrs x2, CurrentEL
    mrs x3, sctlr_el3
    str w0, [x27, #16]
    str w1, [x27, #20]
    str w2, [x27, #24]
    str w3, [x27, #28]
    /* 已启用地址翻译或缓存的目标不属于本测试的启动环境。 */
    mov w0, #0x1005
    tst x3, x0
    b.ne occupied
    save vbar_el3, 0
    save elr_el3, 8
    save spsr_el3, 16
    save esr_el3, 24
    save far_el3, 32
    save sctlr_el3, 40
    save mair_el3, 48
    save tcr_el3, 56
    save ttbr0_el3, 64
    save cptr_el3, 72
    str xzr, [x28, #80]
    adr x0, vectors
    msr vbar_el3, x0
    isb

    /* 保存整套 SIMD 寄存器。EL3 的 FP 访问受 CPTR_EL3.TFP 控制。 */
    ldr x0, [x28, #72]
    bic x0, x0, #(1 << 10)
    msr cptr_el3, x0
    isb
    save fpcr, 88
    save fpsr, 96
    add x0, x28, #256
    .irp n,0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
        str q\n, [x0, #(\n * 16)]
    .endr
    .irp n,1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31
        str q\n, [x0, #(\n * 16)]
    .endr
    msr fpcr, xzr
    msr fpsr, xzr
    mov x0, #1
    str x0, [x28, #80]

    /* 不接管正在工作的 PMU。只启用本核时钟计数，不修改时钟树。 */
    save pmcr_el0, 104
    save pmcntenset_el0, 112
    save pmccfiltr_el0, 120
    save pmccntr_el0, 128
    save pmovsclr_el0, 136
    save pmintenset_el1, 144
    ldr x0, [x28, #112]
    str w0, [x27, #60]
    cbnz w0, busy
    mov x0, #2
    str x0, [x28, #80]
    mov x1, #0x80000000
    msr pmintenclr_el1, x1
    msr pmccfiltr_el0, xzr
    msr pmccntr_el0, xzr
    msr pmcntenset_el0, x1
    mov x2, #0x41
    msr pmcr_el0, x2
    isb
    mrs x3, pmcr_el0
    str w3, [x27, #32]
    mrs x3, cntfrq_el0
    str w3, [x27, #36]
#ifdef BENCH_EVENTS
    bl bench_save_events
#endif

    /* 只在本核临时建立 4 KiB 恒等映射。可执行页只读，可写页不可执行。 */
#if defined(BENCH_DDR) || defined(BENCH_TRAIN)
    ldr x0, =0x61034000
#else
    ldr x0, =0x61035000
#endif
    ldr x1, =0x61038000
1:  stp xzr, xzr, [x0], #16
    cmp x0, x1
    b.lo 1b
    ldr x0, =0x61035000
#ifdef BENCH_TRAIN
    /* 训练程序只可访问 DDR 控制器及复位寄存器，DDR 数据区尚未映射。 */
    ldr x1, =0x61034003
    str x1, [x0, #24]
    .irp dev,0xf8400000,0xf8800000
        ldr x2, =(0x61034000 + (((\dev >> 21) & 511) * 8))
        ldr x1, =(\dev | 0x705 | (1 << 54))
        str x1, [x2]
    .endr
#endif
#ifdef BENCH_DDR
    /* 仅映射经板级脚本核准的 8 MiB 测试区。代码、栈和结果均留在 OCM。 */
    ldr x1, =0x61034003
    str x1, [x0]
    ldr x2, =(0x61034000 + ((BENCH_DDR >> 21) * 8))
    ldr x1, =(BENCH_DDR | 0x701 | (1 << 54))
#ifdef BENCH_NC
    orr x1, x1, #8
#endif
    .rept 4
        str x1, [x2], #8
        add x1, x1, #512, lsl #12
    .endr
#endif
    ldr x1, =0x61036003
    str x1, [x0, #8]
    ldr x1, =0x61037003
    ldr x2, =(0x61036000 + (((0x61010000 >> 21) & 511) * 8))
    str x1, [x2]
    ldr x2, =(0x61037000 + (((0x61010000 >> 12) & 511) * 8))
    ldr x1, =0x61010000
    ldr x3, =__writable
    ldr x4, =0x6103d000
#ifdef BENCH_WEIGHT_MODE
    /* 同一组镜像只改变下方一条 MOV 的立即数。先以物理地址复制再映射，
     * 三组 C 代码、虚拟地址和缓存组索引完全相同。 */
    mov w11, #BENCH_WEIGHT_MODE
    ldr x12, =__weight_base
    ldr x13, =__weight_end
    ldr x14, =0x59000000
    str w11, [x27, #92]
    str w12, [x27, #96]
    str w13, [x27, #100]
    mov x8, x12
    sub x9, x8, x14
16: ldr x10, [x8], #8
    str x10, [x9], #8
    cmp x8, x13
    b.lo 16b
    dsb sy
#endif
2:  mov x5, #0x703
    orr x5, x1, x5
    orr x6, x5, #0x80
    orr x5, x5, #(1 << 54)
    cmp x1, x3
    csel x5, x6, x5, lo
#ifdef BENCH_WEIGHT_MODE
    cmp x1, x12
    b.lo 17f
    cmp x1, x13
    b.hs 17f
    orr x5, x5, #(1 << 54)
    cbz w11, 17f
    sub x5, x5, x14
    cmp w11, #2
    b.ne 17f
    orr x5, x5, #8
17:
#endif
#if defined(BENCH_NC) && !defined(BENCH_DDR)
    /* 只改变被测数据页的属性，避免关闭指令 Cache 造成混淆。 */
    ldr x8, =bench_area
    sub x8, x1, x8
    /* bench_area 长度为 24 页。 */
    cmp x8, #24, lsl #12
    orr x9, x5, #8
    csel x5, x9, x5, lo
#endif
    str x5, [x2], #8
    add x1, x1, #4096
    cmp x1, x4
    b.lo 2b
    dsb sy
    /* 先失效本次窗口内的旧行，避免从上一次镜像取指或读数。 */
    ldr x1, =0x61010000
3:  dc ivac, x1
    add x1, x1, #32
    cmp x1, x4
    b.lo 3b
    ic iallu
    dsb sy
    tlbi alle3
    dsb sy
    isb
    msr ttbr0_el3, x0
    ldr x1, =0x80820019
    msr tcr_el3, x1
    ldr w7, [x27, #8]
    mov x1, #0x44
    mov x2, #0xff
    cmp w7, #0
    csel x1, x2, x1, ne
#if defined(BENCH_NC) || defined(BENCH_WEIGHT_MODE)
    movk x1, #0x44, lsl #16
#endif
    msr mair_el3, x1
    isb
    ldr x0, [x28, #40]
    bic x0, x0, #2
    orr x0, x0, #1
    cbz w7, 4f
    orr x0, x0, #4
    orr x0, x0, #0x1000
4:  msr sctlr_el3, x0
    isb
    mrs x0, sctlr_el3
    str w0, [x27, #40]
    ldr x0, =__bss_start
    ldr x1, =__bss_end
5:  cmp x0, x1
    b.hs 6f
    stp xzr, xzr, [x0], #16
    b 5b
6:  ldr x0, =0x61038000
    mov x1, #0x6e59
7:  stp x1, x1, [x0], #16
    cmp x0, x28
    b.lo 7b
    mov x0, x27
    bl run_test
    mov w26, w0
    ldr x0, =0x61038000
    mov x1, #0x6e59
8:  cmp x0, x28
    b.hs 9f
    ldr x2, [x0]
    cmp x2, x1
    b.ne 9f
    add x0, x0, #8
    b 8b
9:  sub x0, x28, x0
    str w0, [x27, #44]
    b cleanup

occupied:
    mov w26, #0xdead
    b finish
busy:
    mov w26, #0xdead
    add w26, w26, #1
    b cleanup
#ifdef BENCH_TRAIN
.global abort_training
abort_training:
    ldr x28, =0x6103c000
    ldr x27, =__report
    mov w26, w0
    b cleanup
#endif
fault:
    ldr x28, =0x6103c000
    ldr x27, =__report
    mrs x0, esr_el3
    mrs x1, elr_el3
    mrs x2, far_el3
    str w0, [x27, #48]
    str w1, [x27, #52]
    str w2, [x27, #56]
    mov w26, #0xeeee
cleanup:
    /* 此后不再写栈。回写仅覆盖本次测试持有的片内 RAM。 */
    dsb sy
    mrs x0, sctlr_el3
    tbz x0, #2, 11f
#if defined(BENCH_DDR) && !defined(BENCH_NC)
    /* 清理本次独占的外存窗口，防止下次非缓存访问读到旧数据。 */
    ldr x1, =BENCH_DDR
    ldr x2, =(BENCH_DDR + 0x800000)
15: dc civac, x1
    add x1, x1, #64
    cmp x1, x2
    b.lo 15b
    dsb sy
#endif
    ldr x1, =0x61010000
    ldr x2, =0x6103d000
10: dc civac, x1
    add x1, x1, #32
    cmp x1, x2
    b.lo 10b
11: dsb sy
    restore sctlr_el3, 40
    isb
    ic iallu
    tlbi alle3
    dsb sy
    isb
    restore ttbr0_el3, 64
    restore tcr_el3, 56
    restore mair_el3, 48
#ifdef BENCH_EVENTS
    bl bench_restore_events
#endif
    ldr x0, [x28, #80]
    cmp x0, #2
    b.lo 12f
    mov x1, #0x80000000
    msr pmcntenclr_el0, x1
    isb
    restore pmcr_el0, 104
    restore pmccfiltr_el0, 120
    restore pmccntr_el0, 128
    ldr x2, [x28, #136]
    tbnz x2, #31, 12f
    msr pmovsclr_el0, x1
12: cbz x0, 14f
    cmp x0, #2
    b.lo 13f
    restore pmintenset_el1, 144
13: add x1, x28, #256
    .irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        ldr q\n, [x1, #(\n * 16)]
    .endr
    restore fpcr, 88
    restore fpsr, 96
14: restore cptr_el3, 72
    restore esr_el3, 24
    restore far_el3, 32
    restore spsr_el3, 16
    restore elr_el3, 8
    restore vbar_el3, 0
    isb
finish:
    dsb sy
    str w26, [x27, #4]
    dsb sy
    b done
    .ltorg

.section .vectors, "ax"
.balign 2048
vectors:
.rept 16
    b fault
    .balign 128
.endr
