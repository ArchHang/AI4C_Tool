# Only called on a parked FS01 in JTAG boot. No clock switching, PL or Flash access.
proc fsreg {addr} {
    return [lindex [read_memory $addr 32 1] 0]
}

proc save_ddr {} {
    global original
    set original {}
    foreach addr {0xf8801074 0xf840e004 0xf840f004 0xf8420804 0xf8420004 0xf8420008} {
        set old [fsreg $addr]
        echo "DDR_OLD $addr $old"
        lappend original [list $addr $old]
    }
    if {([fsreg 0xf8801074] & 0x4000) || ([fsreg 0xf84211bc] & 1) ||
        ([fsreg 0xf8421004] & 7) || [fsreg 0xf8420804] || [fsreg 0xf8420004] ||
        [fsreg 0xf840e004] != 0x801 || [fsreg 0xf840f004] != 0x801} {
        error "DDR is not in the expected unused reset state"
    }
    for {set i 0} {$i < 8} {incr i} {
        foreach off {28 32 36 44 48} {
            set addr [expr {0xf8428000 + 4096 * $i + $off}]
            lappend original [list $addr [fsreg $addr]]
        }
    }
}

proc check_ddr {} {
    targets dr1m90.pstap
    set bus [fsreg 0xf8801074]
    set dfi [fsreg 0xf84211bc]
    set stat [fsreg 0xf8421004]
    set pll [fsreg 0xf8420180]
    echo "DDR_STATUS $bus $dfi $stat $pll"
    if {!(($bus & 0x4000) && ($dfi & 1) && ($stat & 7) == 1 && ($pll & 1))} {
        error "DDR controller not ready"
    }
}

# Isolate the bus first, restore the two original protection bits and assert DDR resets.
proc isolate_ddr {} {
    global original
    foreach item $original {
        lassign $item addr old
        set current [fsreg $addr]
        if {$addr == 0xf8801074 && (($current ^ $old) & 0xffffbfff)} {
            error "unexpected unrelated reset change"
        }
        if {$current != $old} {mww $addr $old}
    }
    foreach item $original {
        lassign $item addr old
        if {[fsreg $addr] != $old} {error "DDR register readback $addr"}
    }
    echo "DDR_END [fsreg 0xf8801074] [fsreg 0xf84211bc] [fsreg 0xf8421004]"
    echo "DDR_ISOLATED"
}
