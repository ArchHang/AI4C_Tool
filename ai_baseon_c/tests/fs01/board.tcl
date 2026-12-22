# FD OpenOCD. Only for the idle DR1M90M boot loops on a uniquely identified cable.
set JTAG_SPEED 2000
source [find target/anlogic/dr1m90.cfg]
telnet_port disabled
tcl_port disabled
gdb_port disabled
init

proc pl_status {} {
    irscan dr1m90.fpga 0x46
    set value [drscan dr1m90.fpga 32 0]
    runtest 15
    irscan dr1m90.fpga 0xff
    runtest 15
    return $value
}

proc contents {path} {
    set f [open $path rb]
    set data [read $f]
    close $f
    return $data
}

proc checked_load {path length} {
    targets dr1m90.pstap
    if {[file size $path] != $length} {error "length changed"}
    load_image $path 0x61010000 bin
    dump_image check.bin 0x61010000 $length
    if {[contents $path] ne [contents check.bin]} {error "OCM verify failed: $path"}
}

proc run_one {tag idx mode seed repeats address bytes} {
    global active
    targets dr1m90.pstap
    mww $address 0 64
    mww $address $seed
    mww [expr {$address+8}] $mode
    mww [expr {$address+12}] $repeats
    set flag [expr {$address+4}]
    if {[lindex [read_memory $flag 32 1] 0] != 0} {error "stale mailbox"}
    targets dr1m90.core.$idx
    set is_clock [string match "bench_clock*" $tag]
    set pause_ms [expr {$is_clock ? 1 : 50}]
    set active $idx
    set begin [clock milliseconds]
    resume 0x61010000
    # Poll only the final completion word. No layer timing via JTAG.
    if {!$is_clock} {sleep 250}
    targets dr1m90.pstap
    for {set i 0} {$i < 60000 / $pause_ms} {incr i} {
        if {[lindex [read_memory $flag 32 1] 0] != 0} {break}
        sleep $pause_ms
    }
    if {$is_clock} {echo "CLOCK $tag [expr {[clock milliseconds] - $begin}]"}
    targets dr1m90.core.$idx
    halt 2500
    poll
    set pc [dict get [get_reg {pc}] pc]
    if {$pc == 0x61010004} {set active -1}
    targets dr1m90.pstap
    set data [read_memory $address 32 24]
    echo "RESULT $tag $idx $pc $data"
    if {$active == -1 && [lindex $data 1] != 0x50415353} {
        dump_image $tag.failure $address $bytes
    }
    if {$active != -1 || [lindex $data 1] != 0x50415353 ||
        [lindex $data 0] != $seed || ([lindex $data 4] & 0xfff0) != 0xd040 ||
        ([lindex $data 5] & 0xffffff) != $idx || [lindex $data 6] != 12 ||
        [lindex $data 11] >= 16384 || [lindex $data 16] != ($seed ^ 0x39c52e7a)} {
        error "CPU check failed: $tag"
    }
    dump_image $tag.raw $address $bytes
    if {[file size $tag.raw] != $bytes} {error "short result: $tag"}
}

if {[jtag cget dr1m90.fpga -idcode] != 0x6c1570e3 ||
    [jtag cget dr1m90.apu -idcode] != 0x5ba00477 ||
    [jtag cget dr1m90.rsv -idcode] != 0x414e9001} {
    error "Unexpected JTAG chain"
}
targets dr1m90.pstap
if {[lindex [read_memory 0xf8800200 32 1] 0] != 0} {error "Require JTAG boot"}
set before [pl_status]
echo "PL_BEFORE $before"
if {[string tolower $before] ne $expected_pl} {error "Unexpected PL state"}
set span 184320
set changed 0
set active -1
set ddr_owned 0
set ddr_checked 0
if {![info exists train_fs01]} {set train_fs01 0}
if {![info exists clock_mode]} {set clock_mode "keep"}
set touched {}
set regs {x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 x16 x17 x18 x19 x20 x21 x22 x23 x24 x25 x26 x27 x28 x29 x30 sp pc cpsr}
set failed [catch {
    foreach idx {0 1} {
        set cpu dr1m90.core.$idx
        targets $cpu
        poll
        set old($idx) [$cpu curstate]
        if {$old($idx) ni {running halted}} {error "unknown core state"}
        lappend touched $idx
        halt 2500
        set saved($idx) [get_reg $regs]
        set pc [dict get $saved($idx) pc]
        echo "PARK $idx $old($idx) $pc"
        if {$pc != (0x6103ffe8 - 16*$idx) ||
            ([dict get $saved($idx) cpsr] & 0x3ff) != 0x3cd ||
            [lindex [read_memory $pc 32 1] 0] != 0x14000000} {
            error "Not in the expected EL3 boot loop"
        }
    }
    targets dr1m90.pstap
    dump_image backup.bin 0x61010000 $span
    dump_image check.bin 0x61010000 $span
    if {[file size backup.bin] != $span || [contents backup.bin] ne [contents check.bin]} {
        error "OCM backup failed"
    }
    set previous ""
    if {$clock_mode ne "keep"} {clock_start $clock_mode}
    if {$train_fs01} {
        save_ddr
        set ddr_owned 1
    }
    foreach job $jobs {
        lassign $job image tag idx mode seed repeats address bytes
        if {$image eq "bench_train" && (!$ddr_owned || $previous ne "" || $idx != 0)} {
            error "Unexpected DDR training request"
        }
        if {[string match "bench_ddr*" $image]} {
            if {!$ddr_owned || (!$ddr_checked && $image ne "bench_ddr_guard")} {
                error "Require dedicated DDR validation"
            }
            check_ddr
        }
        set len [file size $image.bin]
        if {$len < 4096 || $len > 131072 || $idx ni {0 1} || $mode ni {0 1} ||
            $address ni {0x61030000 0x61034000} || $bytes < 256 ||
            $address + $bytes > 0x61035000} {error "invalid job"}
        if {$previous ne $image} {
            set changed 1
            checked_load $image.bin $len
            set previous $image
        }
        run_one $tag $idx $mode $seed $repeats $address $bytes
        if {$image eq "bench_train"} {
            check_ddr
            echo "DDR_READY"
        }
        if {$image eq "bench_ddr_guard"} {set ddr_checked 1}
    }
} why]

# Never write the backup over a running CPU or an unfinished MMU transition.
set restored 1
foreach idx $touched {
    targets dr1m90.core.$idx
    if {[catch {halt 2500} err]} {
        echo "STOP ERROR $idx $err"
        set restored 0
    }
}
if {$active != -1} {
    echo "CPU $active did not park, keep recovery files"
    set restored 0
}
if {$ddr_owned && $restored} {
    targets dr1m90.pstap
    if {[catch {isolate_ddr} err]} {
        echo "DDR ISOLATION ERROR $err"
        set failed 1
    }
}
if {$changed && $restored} {
    if {[catch {checked_load backup.bin $span} err]} {
        echo "OCM RESTORE ERROR $err"
        set restored 0
    } else {
        echo "OCM_RESTORED $span"
    }
}
if {$restored && !$failed && $clock_mode ne "keep"} {
    targets dr1m90.pstap
    if {[catch {clock_expect [expr {$clock_mode eq "restore" ? 1 : 2}]} err]} {
        echo "CLOCK END ERROR $err"
        set failed 1
    } else {
        echo "CPU_CLOCK_END $clock_mode"
    }
}
if {$restored} {
    foreach idx $touched {
        if {[catch {
            targets dr1m90.core.$idx
            if {$changed} {
                set_reg $saved($idx)
                resume
                sleep 15
                halt 2500
                set actual [get_reg $regs]
                foreach name $regs {
                    if {[dict get $saved($idx) $name] ne [dict get $actual $name]} {
                        error "register $name differs"
                    }
                }
            }
            if {$old($idx) eq "running"} {resume}
            poll
            if {[dr1m90.core.$idx curstate] ne $old($idx)} {error "state mismatch"}
            echo "RESTORED $idx $old($idx)"
        } err]} {
            echo "CORE RESTORE ERROR $idx $err"
            set restored 0
        }
    }
}
set after [pl_status]
echo "PL_AFTER $after"
if {!$restored || $failed || $after ne $before} {
    echo "TEST ABORT $why"
    shutdown error
} else {
    echo "CPU_SEQUENCE_OK"
    shutdown
}
