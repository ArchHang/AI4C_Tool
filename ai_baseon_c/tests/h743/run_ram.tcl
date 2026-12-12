# Run from a directory containing boot.bin and payload.bin. Caller selects
# a single V3 by PID and serial, and passes UID words in register order.
proc require_word {address expected} {
    set actual [lindex [read_memory $address 32 1] 0]
    if {$actual != $expected} {
        error [format "Unexpected word at 0x%08x: 0x%08x" $address $actual]
    }
}

proc await_state {expected polls} {
    for {set i 0} {$i < $polls} {incr i} {
        sleep 50
        set state [lindex [read_memory 0x20000004 32 1] 0]
        if {$state == $expected} {
            return
        }
        if {$state != 0 && $state != 0x52445921} { break }
    }
    echo [read_memory 0x20000000 32 16]
    echo [read_memory 0xe000ed28 32 6]
    dump_image failed.bin 0x20000000 98304
    error [format "Mailbox state: 0x%08x" $state]
}

proc run_image {} {
    global entry suite words checksum
    reset halt
    mww 0x20000004 0
    load_image boot.bin 0x24000000 bin
    require_word 0x24000000 0x20020000
    require_word 0x24000004 $entry
    resume [expr {$entry & ~1}]
    await_state 0x52445921 160
    require_word 0x2000000c $suite
    halt
    load_image payload.bin 0xd0000000 bin
    if {[info exists ::inspect]} {
        dump_image check.bin 0xd0000000 [file size payload.bin]
    }
    mww 0x20017ffc $checksum
    mww 0x20000020 0x474f2121
    resume
    await_state 0x444f4e45 2400
    require_word 0x20000008 $words
    dump_image capture.bin 0x20000000 [expr {4 * $words}]
}

targets stm32h7x.cm7
require_word 0x1ff1e800 $uid0
require_word 0x1ff1e804 $uid1
require_word 0x1ff1e808 $uid2
if {([lindex [read_memory 0x5c001000 32 1] 0] & 0xffff0fff) != 0x20030450} {
    error "This test needs an STM32H743 revision V"
}
set failed [catch {run_image} detail]
reset run
if {$failed} { error $detail }
echo "AI4C RAM TEST COMPLETE"
shutdown
