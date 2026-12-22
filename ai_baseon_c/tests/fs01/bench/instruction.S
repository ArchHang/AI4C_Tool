/* 一段 96 KiB 的固定代码。传入起点决定每轮执行末尾的多少条 ADD。
 * 不使用自修改代码。循环外的入口与返回只计一次。
 */
.text
.balign 64
.global run_span
run_span:
    mov x2, x0
    mov x0, xzr
    br x2

.balign 64
.rept 24576
    add x0, x0, #1
.endr
.global span_end
span_end:
    subs x1, x1, #1
    b.eq 1f
    br x2
1:  ret
