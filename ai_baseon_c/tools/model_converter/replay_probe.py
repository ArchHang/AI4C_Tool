"""Export an isolated, data-free depthwise timing probe for a deployment target."""

import argparse
import tempfile
from pathlib import Path

from .api import convert_checkpoint
from .graph_ir import save_graph_checkpoint
from .publication import staged_export
from .replay_profile import PROBE_OFFSETS, PROBE_REPEATS
from .schema import ConversionError

_HEADER = """\
#ifndef AI4C_PROBE_H
#define AI4C_PROBE_H
#include "model.h"

#define AI4C_PROBE_WORDS 64u
#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 在实际部署存储区测量深度卷积的两种执行方式。
 * @param[in,out] workspace 探针模型的独占工作区，调用后内容失效。
 * @param[in] ticks 单调递增的 32 位计数器，单次卷积小于一个回绕周期。
 * @param[out] words 与工作区分离的记录，成功时保存全部 64 个字。
 * @param[in] capacity 记录容量，单位为 uint32_t。
 * @return 成功返回 0，参数、时钟或结果校验异常返回负值。
 */
int32_t ai4c_probe(ai_model_workspace_t *workspace, uint32_t (*ticks)(void),
                   uint32_t *words, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
"""

_SOURCE = """
#include "probe.h"

#if !GRAPH_REPLAY_LOOP || !GRAPH_Q28_CHANNELS
#error "Probe requires channel scales and replay"
#endif

/** @brief 在计时区间之外校验编码、输出步长与最终记录。 */
static uint32_t probe_digest(const void *buffer, size_t bytes)
{
    const unsigned char *data = buffer;
    uint32_t digest = 2166136261u;

    for (size_t i = 0; i < bytes; i++) {
        digest = (digest ^ data[i]) * 16777619u;
    }

    return digest;
}

/** @brief 固定形状、权重和地址，按保留、重算、重算、保留的顺序采样。 */
static int32_t probe_shape(ai_model_workspace_t *workspace, uint32_t (*ticks)(void),
                           uint32_t *record, int32_t index)
{
    static const int32_t shapes[4][3] = {
        {12, 16, 1}, {24, 24, 1}, {48, 12, 2}, {18, 20, 1}
    };
    static const int32_t repeats[4] = {@REPEATS@};
    const int32_t side = shapes[index][0];
    const int32_t channels = shapes[index][1];
    const int32_t stride = shapes[index][2];
    const int32_t width = side / stride;
    const size_t elements = (size_t)channels * side * side;
    const size_t outputs = (size_t)channels * width * width;
    int8_t *input = (int8_t *)(void *)workspace->arena;
    graph_conv_t cfg = graph_cfg_2;
    graph_q28_filter_t filter = {
        .weights = graph_param_2_q,
        .scales = graph_param_2_scale,
        .bias = graph_param_3,
        .activation = GRAPH_DYN_RELU,
        .relu = 1,
        .read_steps = 0,
        .write_steps = -1
    };
    uint32_t reference = 0u;

    /* 检查完整暂存的最大写入范围，再填充可重复的无样本输入。 */
    if (elements + 4u * outputs > sizeof(workspace->arena)
        || (size_t)channels * sizeof(float) > sizeof(workspace->channel_steps)
        || channels > cfg.outputs) {
        return -2;
    }

    cfg.inputs = channels;
    cfg.outputs = channels;
    cfg.groups = channels;
    cfg.spatial.height = side;
    cfg.spatial.width = side;
    cfg.spatial.output_height = width;
    cfg.spatial.output_width = width;
    cfg.spatial.stride_x = stride;
    cfg.spatial.stride_y = stride;

    for (size_t i = 0; i < elements; i++) {
        input[i] = (int8_t)((73u * i + i / 17u) & 127u);
    }

    for (int32_t c = 0; c < channels; c++) {
        workspace->channel_steps[c] = 1.0f / 256.0f;
    }

    /* 各臂独立热身。四个工作集共用 60 个读数，维持 256 字节接口。 */
    for (int32_t arm = 0; arm < 4; arm++) {
        filter.replay_channels = (arm == 1 || arm == 2) ? channels : 0;

        for (int32_t run = 0; run <= repeats[index]; run++) {
            float step = 1.0f;
            const uint32_t start = ticks();
            const int32_t status = graph_q28_conv(&cfg, input, &filter, input + elements,
                                                  &step, workspace->channel_steps);
            const uint32_t elapsed = ticks() - start;

            if (status != CNN_NORMAL || elapsed == 0u) {
                return -3;
            }
            if (run > 0) {
                *record++ = elapsed;
            }

            if (run == repeats[index]) {
                const uint32_t hash = probe_digest(input + elements, outputs)
                                      ^ probe_digest(&step, sizeof(step));

                if (arm != 0 && hash != reference) {
                    return -4;
                }
                reference = hash;
            }
        }
    }

    return 0;
}

int32_t ai4c_probe(ai_model_workspace_t *workspace, uint32_t (*ticks)(void),
                   uint32_t *words, size_t capacity)
{
    if (workspace == NULL || ticks == NULL || words == NULL || capacity < AI4C_PROBE_WORDS) {
        return -1;
    }

    words[0] = 0x41494352u;
    words[1] = 2u;
#if defined(GRAPH_NEON_A64)
    words[2] = 1u;
#elif GRAPH_USE_ARM_DSP && NN_GRAPH_M_CORE == 7
    words[2] = 2u;
#else
    words[2] = 0u;
#endif

    /* 每项的起点等于前面各工作集的四臂读数之和，加上 3 个头字段。 */
    static const uint32_t offsets[4] = {@OFFSETS@};

    words[63] = 0u;
    for (int32_t i = 0; i < 4; i++) {
        const int32_t status = probe_shape(workspace, ticks, words + offsets[i], i);

        if (status != 0) {
            return status;
        }
    }

    words[63] = probe_digest(words, 63u * sizeof(*words));

    return 0;
}
"""


def export_probe(destination: Path) -> None:
    """Compile the fixture through the same graph backend without modifying a user model."""
    import torch
    from torch import nn

    with tempfile.TemporaryDirectory() as temp, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(5309)
        net = nn.Sequential(nn.Conv2d(3, 24, 1), nn.ReLU(),
                            nn.Conv2d(24, 24, 3, padding=1, groups=24), nn.ReLU(),
                            nn.Conv2d(24, 4, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten()).eval()
        checkpoint = save_graph_checkpoint(net, torch.randn(1, 3, 24, 24), Path(temp) / "probe.pth")
        with staged_export(destination) as staging:
            package = Path(temp) / "converted"
            convert_checkpoint(checkpoint, package, q28=True, optimize="manual", input_scale=1 / 16,
                               bundle_runtime=True)
            source = (package / "model.c").read_text(encoding="utf-8")
            if not all(key in source for key in ("graph_cfg_2", "graph_param_2_q", "graph_q28_conv(")):
                raise ConversionError("Incompatible depthwise probe layout")
            if len(PROBE_REPEATS) != 4 or PROBE_OFFSETS[-1] != 63:
                raise ConversionError("Replay probe exceeds its fixed record layout")
            probe = _SOURCE.replace("@REPEATS@", ", ".join(map(str, PROBE_REPEATS)))
            probe = probe.replace("@OFFSETS@", ", ".join(f"{v}u" for v in PROBE_OFFSETS[:-1]))
            (staging / "model.c").write_text("#define NN_GRAPH_KEEP_REPLAY 1\n" + source + probe,
                                             encoding="utf-8")
            (staging / "probe.h").write_text(_HEADER, encoding="utf-8")
            (staging / "model.h").write_bytes((package / "model.h").read_bytes())


def main(argv: list[str]) -> int:
    """Generate a standalone C99 probe. No device access or toolchain installation."""
    parser = argparse.ArgumentParser(prog="--replay-probe", allow_abbrev=False)
    parser.add_argument("--output-dir", required=True, type=Path)
    export_probe(parser.parse_args(argv).output_dir)
    return 0
