# FS01 DR1M90MEG484 -2. Values match the reviewed soc_hw HPF and this JTAG boot state.
# Called only after both expected boot loops are halted. Never write the I/O or DDR PLL.
set clock_fields {
    {0xf8801010 0x00555555 0x00ffffff}
    {0xf8801014 0x00ffffff 0x00555555}
    {0xf8801018 0x00555555 0x00111111}
    {0xf8801040 0x00000000 0x00000000}
    {0xf8801104 0x00002400 0x00002400}
    {0xf8801124 0x07311e4f 0x01310e77}
    {0xf8801120 0x350f0f01 0x490a0f01}
    {0xf880114c 0x02000002 0x01000001}
    {0xf8801148 0x01000001 0x01000001}
}

proc clock_word {addr} {
    return [lindex [read_memory $addr 32 1] 0]
}

proc clock_expect {profile} {
    global clock_fields
    foreach row $clock_fields {
        set addr [lindex $row 0]
        set val [clock_word $addr]
        echo "CLOCK_FIELD $addr $val"
        if {$val != [lindex $row $profile]} {error "Unexpected CPU clock register $addr"}
    }
    if {!([clock_word 0xf8801180] & 1)} {error "CPU PLL is not locked"}
}

proc clock_write_checked {addr value} {
    mww $addr $value
    if {[clock_word $addr] != $value} {error "CPU clock write failed $addr"}
}

proc clock_program {profile} {
    global clock_fields
    # Select the slow reference, update the dividers, reset PLL and wait for lock.
    clock_write_checked 0xf8801040 0x10
    foreach row [lrange $clock_fields 0 2] {
        clock_write_checked [lindex $row 0] [lindex $row $profile]
    }
    clock_write_checked 0xf8801104 0x2600
    foreach row [lrange $clock_fields 5 end] {
        clock_write_checked [lindex $row 0] [lindex $row $profile]
    }
    clock_write_checked 0xf8801104 0x2400
    for {set i 0} {$i < 200} {incr i} {
        if {[clock_word 0xf8801180] & 1} {
            sleep 2
            if {[clock_word 0xf8801180] & 1} {
                clock_write_checked 0xf8801040 0
                clock_expect $profile
                return
            }
        }
        sleep 1
    }
    error "CPU PLL lock timeout"
}

proc clock_start {mode} {
    if {$mode eq "require"} {
        clock_expect 2
    } else {
        set prior [expr {$mode eq "boost" ? 1 : 2}]
        clock_expect $prior
        if {([clock_word 0xf8801074] & 0x4000) || ([clock_word 0xf84211bc] & 1) ||
            ([clock_word 0xf8421004] & 7)} {error "Refuse switching with DDR active"}
        if {[catch {clock_program [expr {3 - $prior}]} err]} {
            echo "CLOCK_CHANGE_FAILED $err"
            clock_program $prior
            error "CPU clock rollback complete"
        }
    }
    echo "CPU_CLOCK_START $mode"
}
