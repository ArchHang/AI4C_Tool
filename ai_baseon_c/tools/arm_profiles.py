"""Arm target contracts shared by the planner, Studio and both C emitters."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ArmTarget:
    """One validated combination of core, integer backend, FPU and ABI."""

    cpu: str
    label: str
    architecture: str
    backend: str
    precision: str
    fpu: str
    abi: str
    schedule: int = 0

    @property
    def compiler(self) -> str:
        if self.architecture == "__aarch64__":
            return "aarch64-none-elf-gcc"
        return "arm-none-eabi-gcc"

    @property
    def scalar_v7(self) -> bool:
        return self.schedule in (4, 7) and self.backend == "portable"

    @property
    def flags(self) -> tuple[str, ...]:
        """Compile the model without granting the compiler forbidden DSP ops."""
        if self.scalar_v7:
            return ("-mthumb", "-march=armv7-m", f"-mtune={self.cpu}",
                    *self._float_flags())
        cpu = self.cpu
        if cpu == "cortex-m33" and self.backend == "portable":
            cpu += "+nodsp"
        mode = ("-mthumb",) if cpu.startswith("cortex-m") else ()
        return (f"-mcpu={cpu}", *mode, *self._float_flags())

    def _float_flags(self) -> tuple[str, ...]:
        if self.abi in ("aapcs64", "project"):
            return ()
        fpu = (f"-mfpu={self.fpu}",) if self.fpu != "none" else ()
        return (*fpu, f"-mfloat-abi={self.abi}")

    @property
    def link_flags(self) -> tuple[str, ...]:
        """GCC has no standard Armv7-M plus FPU multilib. Select by real CPU."""
        if self.scalar_v7 and self.abi != "soft":
            return (f"-mcpu={self.cpu}", "-mthumb", *self._float_flags())
        return self.flags

    def metadata(self) -> dict:
        return {
            "arm_cpu": self.cpu,
            "arm_backend": self.backend,
            "arm_fpu": self.fpu,
            "arm_float_abi": self.abi,
            "arm_gcc": self.compiler,
            "arm_gcc_target_flags": list(self.flags),
            "arm_gcc_link_flags": list(self.link_flags),
        }


def _profiles() -> dict[str, ArmTarget]:
    """Enumerate legal combinations once. A bare CPU key is its default."""
    profiles = {}

    def add(key, cpu, label, arch, backend, precision, fpu, schedule=0):
        if precision == "project":
            abis = ("project",)
        elif precision == "native":
            abis = ("aapcs64",)
        elif precision == "none":
            abis = ("soft",)
        else:
            abis = ("hard", "softfp")
        for abi in abis:
            name = key + ("-softfp" if abi == "softfp" else "")
            if name in profiles:
                raise ValueError(f"Duplicate Arm target {name}")
            profiles[name] = ArmTarget(
                cpu, label, arch, backend, precision, fpu, abi, schedule,
            )

    for core, arch in (("M0+", "6M"), ("M3", "7M")):
        cpu = "cortex-" + core.lower().replace("+", "plus")
        add(cpu, cpu, f"Cortex-{core}", f"__ARM_ARCH_{arch}__",
            "portable", "none", "none")
    for number in (4, 7, 33):
        cpu = f"cortex-m{number}"
        label = f"Cortex-M{number}"
        arch = "__ARM_ARCH_8M_MAIN__" if number == 33 else "__ARM_ARCH_7EM__"
        schedule = number if number in (4, 7) else 0
        single = "fpv4-sp-d16" if number == 4 else "fpv5-sp-d16"
        for backend in ("arm_dsp", "portable"):
            key = cpu if backend == "arm_dsp" else cpu + "-no-dsp"
            macro = "__ARM_ARCH_7M__" if schedule and backend == "portable" else arch
            # A core identifies a schedule, not the optional FPU or firmware ABI.
            add(key + "-project", cpu, label, macro, backend,
                "project", "project", schedule)
            # Keep the established bare M4/SP, M7/DP and M33/software defaults.
            if number == 7:
                add(key, cpu, label, macro, backend, "double", "fpv5-d16", schedule)
            add(key if number == 4 else key + "-sp", cpu, label, macro,
                backend, "single", single, schedule)
            add(key if number == 33 else key + "-soft", cpu, label, macro,
                backend, "none", "none", schedule)
    for number, neon, vfp in ((7, "neon-vfpv4", "vfpv4-d16"),
                              (9, "neon", "vfpv3-d16")):
        cpu = f"cortex-a{number}"
        args = (cpu, f"Cortex-A{number}", "__ARM_ARCH_7A__")
        add(cpu, *args, "neon", "double", neon)
        add(cpu + "-vfp", *args, "portable", "double", vfp)
        add(cpu + "-soft", *args, "portable", "none", "none")
    for number in (35, 53):
        cpu = f"cortex-a{number}"
        add(cpu, cpu, f"Cortex-A{number}", "__aarch64__", "neon",
            "native", "advanced-simd")
    # Existing automation expects this exact ID to produce a soft ABI.
    profiles["stm32f407-no-dsp"] = profiles["cortex-m4-no-dsp-soft"]
    return profiles


ARM_TARGETS = _profiles()
SCHEDULE_CORES = ("m4", "m7", "a7", "a9", "a35", "a53")
ARM_CPUS = tuple(key for key, p in ARM_TARGETS.items() if key == p.cpu)


def select_arm_target(
    target: str, *, backend: str | None = None, fpu: str | None = None,
    abi: str | None = None,
) -> str:
    """Resolve explicit choices without silently dropping an extension or ABI."""
    if backend is None and fpu is None and abi is None:
        return target
    if target not in ARM_TARGETS:
        raise ValueError("Arm options require an explicit Arm --runtime-target")
    base = ARM_TARGETS[target]
    if fpu is None:
        fpu = "none" if abi == "soft" else base.precision
    if backend is None:
        backend = base.backend
        if backend == "neon" and fpu == "none":
            backend = "portable"
    if abi is None:
        if fpu == "none":
            abi = "soft"
        elif base.abi in ("soft", "project") and fpu != "project":
            abi = "hard"
        else:
            abi = base.abi
    for key, p in ARM_TARGETS.items():
        if (p.cpu == base.cpu and p.backend == backend
                and p.precision == fpu and p.abi == abi):
            return key
    raise ValueError(
        f"Incompatible Arm configuration: {base.cpu}, backend={backend}, "
        f"FPU={fpu}, ABI={abi}. Check the chip and firmware float ABI."
    )


def arm_preamble(target: str, *, graph: bool = False) -> str:
    """Check available compiler features, leaving host replay possible."""
    p = ARM_TARGETS[target]
    checks = [f"!defined({p.architecture})"]
    if p.backend == "arm_dsp":
        checks.extend(["!defined(__ARM_FEATURE_DSP) || !__ARM_FEATURE_DSP",
                       "!defined(__ARM_FEATURE_SIMD32) || !__ARM_FEATURE_SIMD32",
                       "(defined(__ARM_BIG_ENDIAN) && __ARM_BIG_ENDIAN)"])
    elif p.backend == "neon":
        checks.append("!defined(__ARM_NEON) || !__ARM_NEON")
    elif p.cpu.startswith("cortex-m"):
        checks.extend(["(defined(__ARM_FEATURE_DSP) && __ARM_FEATURE_DSP)",
                       "(defined(__ARM_FEATURE_SIMD32) && __ARM_FEATURE_SIMD32)"])
    else:
        checks.append("(defined(__ARM_NEON) && __ARM_NEON)")
    if p.schedule:
        checks.append(f"(defined(__CORTEX_M) && __CORTEX_M != {p.schedule})")
    if p.abi == "project" and p.cpu in ("cortex-m4", "cortex-m33"):
        checks.append("(defined(__ARM_FP) && (__ARM_FP & 8))")
    if p.abi not in ("aapcs64", "project"):
        if p.abi == "soft":
            checks.append("(defined(__ARM_FP) && __ARM_FP != 0)")
        else:
            mask = 12 if p.precision == "double" else 4
            checks.append(f"!defined(__ARM_FP) || (__ARM_FP & 12) != {mask}")
        checks.append("!defined(__ARM_PCS_VFP)" if p.abi == "hard"
                      else "defined(__ARM_PCS_VFP)")
    condition = " || \\\n    ".join(checks)
    guard = (
        "#if defined(__arm__) || defined(__thumb__) || defined(__aarch64__) || defined(__riscv)\n"
        f"#if {condition}\n"
        f'#error "{p.label} target mismatch. Check ISA, FPU and float ABI in README.txt"\n'
        "#endif\n"
    )
    if graph and p.schedule:
        guard += (
            "#ifndef NN_GRAPH_M_CORE\n"
            f"#define NN_GRAPH_M_CORE {p.schedule}\n"
            f"#elif NN_GRAPH_M_CORE != {p.schedule}\n"
            '#error "Graph core schedule conflicts with the selected Arm target"\n'
            "#endif\n"
        )
    return guard + "#endif\n"


def build_notes(profile: ArmTarget, common: str, sources: str) -> str:
    """Provide separate compile and link recipes when the driver needs both."""
    compiler = profile.compiler
    flags = " ".join(profile.flags)
    link = " ".join(profile.link_flags)
    if profile.abi == "project":
        flags += " <project-float-flags>"
        link += " <project-float-flags>"
    text = (
        f"Integer backend: {profile.backend}. FPU: {profile.fpu}. ABI: {profile.abi}.\n"
        f"  {compiler} {flags} {common} -c model.c{sources}\n"
        f"Firmware link flags: {link}\n"
        f"  {compiler} {link} -print-multi-directory\n"
        "Match the float ABI of the startup, application and all libraries. "
        "Supply the board linker script and libm.\n"
    )
    if profile.abi == "project":
        text += (
            "Replace <project-float-flags> with the firmware's -mfloat-abi and "
            "explicit -mfpu when applicable. The core alone does not specify "
            "an FPU. Use -mfloat-abi=soft without an FPU. When using hardware "
            "floating point, enable it and preserve FP state on task switches.\n"
        )
    elif profile.abi != "soft":
        text += ("Enable the FPU before executing floating-point code. "
                 "Preserve FP state across task switches.\n")
    if profile.flags != profile.link_flags:
        text += (
            "Use the model flags for all exported C sources. "
            "Compile them separately without LTO. Use the firmware flags to "
            "link the objects against the matching Thumb FPU libraries. "
            "Do not recompile model sources at link time. Board and library "
            "code may use DSP. Audit the final ELF if all DSP is forbidden.\n"
        )
    return text
