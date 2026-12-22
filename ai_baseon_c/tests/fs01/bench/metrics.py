"""Decode the FS01 integer PMU payloads. Keep ratios in useful units, without overhead subtraction."""

import re

import numpy as np

import arithmetic

EVENTS = ("cycles", "instructions", "l1d_access", "l1d_refill", "l2_access", "l2_refill", "l1i_refill")
STREAMS = ("sequential", "random", "read_gpr", "read_neon", "write_gpr", "write_neon",
           "copy_gpr", "copy_neon")
DOTS = ("scalar_i4", "neon_i4", "scalar_i8", "neon_i8", "scalar_i16", "neon_i16",
        "scalar_i32", "neon_i32", "scalar_i64", "scalar_f32", "neon_f32", "neon_f32_split",
        "scalar_f64", "neon_f64")


def require(test, message):
    if not test:
        raise ValueError(message)


def summary(samples, divisor=1):
    """Report median and both endpoints. Runs of a complete model use counts per image."""
    require(np.all(samples[:, :2] > 0), "missing PMU cycles or instructions")
    median = np.median(samples, axis=0) / divisor
    cycles = samples[:, 0] / divisor
    return dict(zip(EVENTS, median, strict=True), runs=len(samples), min_cycles=min(cycles),
                max_cycles=max(cycles), ipc=median[1] / median[0])


def arithmetic_rows(data, mhz):
    values = data.reshape(-1, arithmetic.REPEATS, 7)
    count = arithmetic.LOOPS * arithmetic.UNROLL
    expected = count + 2 * arithmetic.LOOPS
    require(np.all((values[:, :, 1] >= expected) & (values[:, :, 1] < expected + 128)),
            "arithmetic loop did not retire as expected")
    for entry, times in zip(arithmetic.cases(), values, strict=True):
        name, lanes, instruction, _, chains = entry
        stats = summary(times)
        elements = lanes * count / stats["cycles"]
        yield dict(operation=name, chains=chains, lanes=lanes,
                   instruction=instruction.format(d=4, v=16), cycles_per_op=stats["cycles"] / count,
                   lanes_per_cycle=elements, million_lanes_s=mhz * elements, **stats)


def inputs(seed):
    for _ in range(1024):
        seed = (1664525 * seed + 1013904223) & 0xffffffff
        yield (seed >> 28) - 8


def dot_rows(data, mhz, kernels=DOTS):
    products = np.multiply(list(inputs(193)), list(inputs(8713))).cumsum()
    for n, row in zip((8, 16, 64, 192, 1024), data.reshape(5, -1), strict=True):
        require(row[0] == n and row[1] == int(products[n - 1]) & 0xffffffff, "dot reference")
        times = row[2:].reshape(len(kernels), 7, 7)
        terms = (65536 // n) * n
        for kernel, runs in zip(kernels, times, strict=True):
            stats = summary(runs)
            yield dict(length=n, kernel=kernel, terms=terms, cycles_per_term=stats["cycles"] / terms,
                       mmac_s=terms * mhz / stats["cycles"], **stats)


def instruction_rows(data):
    for row in data.reshape(13, 51):
        kib, loops = map(int, row[:2])
        stats = summary(row[2:].reshape(7, 7))
        count = kib * 256 * loops
        require(count <= stats["instructions"] <= count + 3 * loops + 64, "instruction span")
        yield dict(kib=kib, cycles_per_add=stats["cycles"] / count,
                   refills_per_pass=stats["l1i_refill"] / loops, **stats)


def memory_rows(data, mhz):
    for row in data.reshape(10, 393):
        kib = int(row[0])
        lines = kib * 16
        hops = -(-16384 // lines) * lines
        total = -(-256 // kib) * kib * 1024
        for method, times in zip(STREAMS, row[1:].reshape(8, 7, 7), strict=True):
            stats = summary(times)
            chase = method in STREAMS[:2]
            delay = stats["cycles"] / hops
            if chase:
                require(hops <= stats["instructions"] < hops * 1.08, "pointer chase")
            yield dict(kib=kib, access=method, hops=hops if chase else "",
                       cycles_per_load=delay if chase else "", ns_per_load=delay * 1000 / mhz if chase else "",
                       l1d_refill_per_load=stats["l1d_refill"] / hops if chase else "",
                       l2_refill_per_load=stats["l2_refill"] / hops if chase else "",
                       total_bytes="" if chase else total, bytes_cycle="" if chase else total / stats["cycles"],
                       MB_s="" if chase else total * mhz / stats["cycles"], **stats)


def clock_rows(directory):
    log = (directory / "cpu.log").read_text(encoding="utf8")
    for tag, elapsed in re.findall(r"^CLOCK (\w+) (\d+)$", log, re.M):
        raw = np.fromfile(directory / (tag + ".raw"), "<u4")
        data = raw[64:80]
        require(131072 <= data[9] < 131200 and not raw[9], "counter control")
        require(data[4] & 0xc0011a == 0xc0011a, "missing event support")
        require(list(data[1:4]) == [0x700fe01a, 0x201fe00a, 0x707fe03a], "cache geometry")
        yield dict(session=directory.name, core=int(raw[5] & 1), period=int(data[15]), elapsed_ms=int(elapsed),
                   pmcr=hex(raw[8]), pmceid=hex(data[4]), retired=int(data[9]), overhead=int(raw[17]))
