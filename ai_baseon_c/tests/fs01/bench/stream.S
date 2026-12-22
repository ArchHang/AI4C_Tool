/* 单依赖链隔离读取延迟。下列批量读写使用八个独立目标寄存器。 */
.text
.balign 64
.global chase
chase:
1:  .rept 32
        ldr x0, [x0]
    .endr
    subs x1, x1, #32
    b.ne 1b
    ret

.macro fill n
    movi v\n\().16b, #165
    fmov x1\n, d\n
.endm

/* x0 为首地址，x1 为读写总字节数，x2 为重复次数。复制时两半各占一半。 */
.macro pair op, reg, lo, hi, offset, step
    .ifc \op,write
        stp \reg\()\lo, \reg\()\hi, [x3, #((\offset + \lo) * \step)]
    .else
        ldp \reg\()\lo, \reg\()\hi, [x3, #((\offset + \lo) * \step)]
        .ifc \op,copy
            stp \reg\()\lo, \reg\()\hi, [x4, #((\offset + \lo) * \step)]
        .endif
    .endif
.endm

.macro stream name, op, reg, step
.balign 64
.global \name
\name:
    .ifc \op,write
        .irp n,0,1,2,3,4,5,6,7
            fill \n
        .endr
    .endif
    .ifc \op,copy
        lsr x1, x1, #1
    .endif
    add x5, x0, x1
    b 2f
.balign 64
2:  mov x3, x0
    mov x4, x5
1:  .irp offset,0,8
        pair \op, \reg, 0, 1, \offset, \step
        pair \op, \reg, 2, 3, \offset, \step
        pair \op, \reg, 4, 5, \offset, \step
        pair \op, \reg, 6, 7, \offset, \step
    .endr
    add x3, x3, #(16 * \step)
    .ifc \op,copy
        add x4, x4, #(16 * \step)
    .endif
    cmp x3, x5
    b.lo 1b
    subs x2, x2, #1
    b.ne 2b
    ret
.endm
stream read_gpr, read, x1, 8
stream read_simd, read, q, 16
stream write_gpr, write, x1, 8
stream write_simd, write, q, 16
stream copy_gpr, copy, x1, 8
stream copy_simd, copy, q, 16
