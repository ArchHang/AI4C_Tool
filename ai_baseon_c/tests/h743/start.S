/* 仅从 AXI SRAM 运行，复位后由原 Flash 固件重新启动。 */
.syntax unified
.thumb
.section .vectors, "a", %progbits
.balign 1024
.word stack_top
.word reset_handler
.rept 174
.word fault_handler
.endr

.section .text.reset_handler, "ax", %progbits
.thumb_func
.global reset_handler
reset_handler:
    cpsid i
    ldr sp, =stack_top
    ldr r0, =0xe000ed08
    ldr r1, =0x24000000
    str r1, [r0]
    ldr r0, =0xe000ed88
    ldr r1, [r0]
    orr r1, r1, #(15 << 20)
    str r1, [r0]
    dsb
    isb

    ldr r0, =bss_start
    ldr r1, =bss_end
    movs r2, #0
1:  cmp r0, r1
    bhs 2f
    str r2, [r0], #4
    b 1b
2:  bl run_models
3:  b 3b

.thumb_func
fault_handler:
    ldr r0, =0x20000000
    ldr r1, =0x4641554c
    str r1, [r0, #4]
    dsb
4:  b 4b
.section .note.GNU-stack, "", %progbits
