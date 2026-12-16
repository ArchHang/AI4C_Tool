"""Build the H743 SRAM test platform from the matching local Cube project."""

from pathlib import Path
import subprocess


def build(gcc: Path, project: Path, work: Path, *, external_workspace: bool = False) -> list[Path]:
    """Compile the board adapter and Cube support for a hard-float M7 image.

    The caller provides an isolated build directory, a reset entry and the
    SRAM linker script. The board project remains read-only. Link the objects
    with section garbage collection and the matching Arm C runtime.
    """
    drivers = project / "Drivers"
    hal = drivers / "STM32H7xx_HAL_Driver"
    cmsis = drivers / "CMSIS"
    includes = (
        project / "Core/Inc",
        hal / "Inc",
        hal / "Inc/Legacy",
        cmsis / "Device/ST/STM32H7xx/Include",
        cmsis / "Include",
    )
    sources = [
        Path(__file__).resolve().with_name("board_init.c"),
        project / "Core/Src/fmc.c",
        project / "Core/Src/system_stm32h7xx.c",
    ]
    for module in (
        "hal", "hal_cortex", "hal_gpio", "hal_pwr", "hal_pwr_ex",
        "hal_rcc", "hal_rcc_ex", "hal_sdram", "ll_fmc",
    ):
        sources.append(hal / "Src" / f"stm32h7xx_{module}.c")

    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(source)

    flags = [
        "-mcpu=cortex-m7", "-mthumb", "-mfpu=fpv5-d16", "-mfloat-abi=hard",
        "-std=c11", "-Os", "-ffunction-sections", "-fdata-sections",
        "-DSTM32H743xx", "-DUSE_HAL_DRIVER",
    ]
    flags.extend(f"-I{folder}" for folder in includes)
    work.mkdir(parents=True, exist_ok=True)
    objects = []
    for source in sources:
        output = work / f"{source.stem}.o"
        checks = ["-Wall", "-Wextra", "-Werror"] if source == sources[0] else []
        # Scope the board-specific clock hooks to the local test image. The Cube
        # project, other HAL clients and the emitted model stay unchanged.
        if external_workspace and source == sources[0]:
            checks.append("-DBOARD_EXTERNAL_WORKSPACE=1")
        if external_workspace and source == sources[1]:
            checks.extend(("-DHAL_RCCEx_PeriphCLKConfig=board_fmc_clock",
                           "-DHAL_SDRAM_ProgramRefreshRate=board_fmc_refresh"))
        subprocess.run(
            [gcc, *flags, *checks, "-c", source, "-o", output], check=True
        )
        objects.append(output)
    return objects
