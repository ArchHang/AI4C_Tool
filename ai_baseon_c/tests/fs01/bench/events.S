/* 仅由 FS01 计时固件在 EL3 调用。x28 指向启动代码保留的系统寄存器页。 */
.text
.global bench_save_events, bench_restore_events

bench_save_events:
    mrs x0, pmcr_el0
    ubfx x0, x0, #11, #5
    cmp x0, #6
    b.lo 1f
    mrs x0, mdcr_el3
    str x0, [x28, #768]
    mrs x1, csselr_el1
    str x1, [x28, #776]
    add x3, x28, #784
    .irp n,0,1,2,3,4,5
        mrs x1, pmevtyper\n\()_el0
        mrs x2, pmevcntr\n\()_el0
        stp x1, x2, [x3, #(16 * \n)]
    .endr
    mov x1, #3
    str x1, [x28, #80]
    orr x0, x0, #0x20000
    msr mdcr_el3, x0
    mov x1, #63
    msr pmintenclr_el1, x1
    isb
1:  ret

bench_restore_events:
    ldr x0, [x28, #80]
    cmp x0, #3
    b.ne 2f
    mov x0, #63
    msr pmcntenclr_el0, x0
    isb
    add x3, x28, #784
    .irp n,0,1,2,3,4,5
        ldp x1, x2, [x3, #(16 * \n)]
        msr pmevtyper\n\()_el0, x1
        msr pmevcntr\n\()_el0, x2
    .endr
    ldr x1, [x28, #136]
    bic x1, x0, x1
    msr pmovsclr_el0, x1
    ldr x0, [x28, #768]
    ldr x1, [x28, #776]
    msr csselr_el1, x1
    msr mdcr_el3, x0
    isb
2:  ret
