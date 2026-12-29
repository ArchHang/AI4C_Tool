# AI4C Tool User Guide

[Project home](../README.md) · [中文使用手册](guide.md) · [Quick start](#quick-start) · [Operators](#operators) · [C API](#c-api) · [Troubleshooting](#validation)

AI4C Tool turns a PyTorch model or a supported ONNX graph into C99 source, a header, an example and a deployment manifest. The host captures the computation graph, quantizes weights and plans memory. The target needs contiguous input and output buffers and an initialized workspace. No Python interpreter, GPU or operating system is required on the target.

**To switch to English**, open **语言 / Language → English** in Model Studio. To switch back, use **Language → 中文**. Chinese is the default on first launch. Menu choices are saved for your user account. Switching leaves the current model and deployment options in place. Close any child dialogs and let running jobs finish first. Paths, tensor names, generated code, command-line options and manifest keys are independent of the display language. Existing log entries and external diagnostics keep their original wording.

| I want to… | Start here |
|---|---|
| Check a checkpoint and its input layout | [Files and shapes](#supported-models) · [Operator constraints](#operators) |
| Try the desktop app | [Installation](#installation) · [Studio workflow](#gui) |
| Repeat a deployment or understand a trade-off | [Projects](#projects) · [Comparison](#compare-plans) · [Layer diagnostics](#diagnose) · [ONNX inputs](#onnx) |
| Use my own model | [Weights and training code](#custom-checkpoint) · [Model instance](#save-graph) · [Named inputs and outputs](#named-ports) |
| Generate and run an example | [First export](#quick-start) · [Plan before exporting](#plan) |
| Automate a deployment | [Headless CLI, MCP and Skill](#ai-agent) |
| Reduce error or memory use | [Quantization](#quantization) · [Calibration and pruning](#compression) |
| Build firmware | [Compilation and scheduling](#platforms) · [Runtime calls](#c-api) · [Streaming](#streaming) |
| Select an Arm kernel | [Joint planning or fixed layout](#arm-schedule) · [Read a prediction](#prediction) |
| Confirm a deployment | [Verification and troubleshooting](#validation) |

<a id="supported-models"></a>
## 1. Check the model and input layout

A filename ending in `.pth` or `.pt` tells you how a file is named. The contents determine which import route works.

| What you have | What to do |
|---|---|
| Captured `torch_graph_v1` checkpoint | Open it directly. The graph and parameters travel together. |
| A registered original TorchVision checkpoint | [Match the file hash](#weight-graphs) to load the built-in forward graph offline. |
| Safetensors or a PyTorch tensor mapping in `.pth`, `.pt`, `.ckpt` or `.bin` | Inspect tensors. Supply a data-only graph, the original architecture or a trusted training factory. PyTorch wrappers may use `state_dict`, `model_state_dict`, `model`, `net` or `weights`. |
| A runnable `nn.Module` in a training project | Capture it in evaluation mode with [the Python API](#save-graph). |
| A recognized built-in time-series classifier checkpoint | Confirm dimensions and the forward computation before using the available model-specific options. |
| Self-contained FP32 ONNX model | Check the [ONNX subset](#onnx) and open the file directly. |
| Prequantized signed INT8 TFLite | Use the [source CLI](#lite-int8) with its optional reader. Only a subset is supported. |
| TFLite, TorchScript, a quantized QAT graph or an arbitrary pickled module | Return to the training project and capture a supported floating-point model. These formats have no general direct import route. |

Use a fixed shape and a batch size of one. A new resolution, sequence length or branch configuration can require a new capture. Keep the same cropping, color order, normalization and signal processing used during training. Apply each preprocessing step exactly once.

| Example | Shape | Contiguous storage |
|---|---|---|
| RGB image | `[1,3,16,24]` | All red pixels in row order, then green, then blue. Reorder interleaved camera input first. |
| 1D feature map | `[1,8,64]` | All 64 positions of one channel, then the next channel. |
| Sequence | `[1,64,8]` or `[64,1,8]` | Eight adjacent features per step. Check `batch_first`. |

Check the meaning of the output. Scores before Softmax are logits. For a single multiclass head, the largest logit gives the predicted class. For binary or multilabel tasks, reproduce the training threshold and activation. For regression, undo target normalization if applicable. For spatial or multi-head outputs, interpret each position or head separately.

<a id="installation"></a>
## 2. Install or launch

Use the [source installation](#from-source) for Python or automation. A local Windows candidate package includes its own runtime. If you received one, start with `START_HERE.html` and compare the file hashes against `SHA256SUMS.txt`. Keep the entire versioned directory together.

<a id="windows-exe"></a>
### Windows x64

Open `AI4C-Model-Studio.exe`. The standalone build includes a CPU environment. Leave space in the system temporary directory for extraction. If the model factory imports additional training dependencies, run the second command below and select the matching interpreter. From the executable's directory in PowerShell:

```powershell
.\AI4C-Model-Studio.exe --language en
.\AI4C-Model-Studio.exe --choose-python --language en
```

`--language en` and `--language zh` override the saved language for this launch. Changing the menu selection saves a preference. If the preference is unreadable or invalid, Studio starts in Chinese.

<a id="from-source"></a>
### Run from source

Run the examples from the repository root using Python 3.10 or newer, NumPy and PyTorch 2.6 or newer. A CPU build is sufficient. The desktop UI requires Tk. Install GCC separately for compiling the examples, host verification and data-driven searches that compile candidate C packages.

```sh
python -m pip install -r ai_baseon_c/requirements.txt
python ai_baseon_c/tools/model_studio_gui.py --check-environment
python ai_baseon_c/tools/model_studio_gui.py --language en
```

Windows users can also run `ai_baseon_c/start_model_studio.cmd`. For a system without a desktop, use the [CLI](#quick-start). If you already have the exported package, go to [compilation](#platforms).

<a id="gui"></a>
## 3. Export from Model Studio

Hover over the circled exclamation mark or press `Tab` to focus it, then press Space or Enter. Press `Esc` to dismiss the hint. For quantization, pruning and memory settings, the hint explains the selected option. For example, prioritizing RAM may reduce temporary storage by repeating some calculations. After changing a setting, choose **Update estimates** and compare outputs on the same held-out samples.

![The English Model Studio graph view for the image example, showing shapes, MACs and resource estimates](assets/model-studio.en.png)

The [quick-start model](#quick-start) has 340 parameters. With the single INT8 path shown here, exported parameters occupy 480 bytes. The 15 KiB minimum workspace is a separate RAM estimate.

1. Choose **File → Open model** or press `Ctrl+O`. Select a checkpoint. If the graph is missing, see [weight inventory](#inventory).
2. In **Import and analyze**, check the input and output shapes, branches and operators. Press `Ctrl+F` to find a layer. Inspect weights and computation in the detailed tables.
3. In **Quantize and export**, choose a target, precision and optimization goal. Start with the default dynamic INT8 and **Balanced (recommended)**. Choose **INT8 + FP32 · Both** for a numerical comparison.
4. Click **Update estimates** after changing settings. Under **Tools → Check memory budget**, set capacities and reserves. Choose **Apply to exports** to enforce the limits.
5. For a host check, expand **Verify C before export**, select **Run locally with GCC** and provide independent validation inputs. See [validation data](#validation).
6. Select **Export C model** or press `Ctrl+E`. Choose a parent directory. Studio creates a separate deployment folder. Read `README.txt` and `manifest.json` before compiling.

| Metric | How to read it |
|---|---|
| Parameters | A count of model values. Quantization usually changes how many bytes each value occupies. |
| MACs | Dense multiply–accumulates per inference. A reshape, copy or activation may have zero MACs and still consume cycles. |
| Parameter size / constant size | Storage for exported arrays. Include executable code, padding and other firmware when checking Flash. |
| Min. workspace | A lower bound. Include ABI padding, stack, state and input/output buffers when checking total RAM. |

<a id="inventory"></a>
### When Studio can only show weights

Tensor names, shapes, types, element counts, byte counts and statistics can be inspected and saved. A tensor may be a parameter or a buffer. Weights alone generally omit pooling, activation placement, branches and data layout. An unavailable MAC count does not mean zero work. Review the compatibility report and follow the import wizard. A successful match to a known weight layout still requires checking the training model's `forward`.

<a id="projects"></a>
### Reopen a deployment project on another computer

Select a candidate, input encoding, CPU policy and budget. To rerun checks later, enable C verification and select independent samples and limits. Choose **File → Save deployment project as…** and select the parent folder. A new folder contains `project.ai4c`, a snapshot of the active candidate as `model.pth` and any selected data. ONNX inputs become captured graphs. Training code, prior verdicts, optimization history, compilers and installed packages are outside the snapshot.

Copy the entire folder to a computer with the same AI4C Tool version. Use **File → Open deployment project…**. Export again to run the checks. For CLI-only settings, use `--project` without overrides. The project records Python, PyTorch and NumPy versions. Recheck results when changing environments. File hashes help detect changes but cannot authenticate the sender. Use trusted files only. Check privacy before sharing the model and the **entire** selected `.npy` or `.npz` files. CSV references and custom device measurement files are outside the portable format.

From the repository root, use fresh output folders. The Windows candidate also accepts `.\AI4C-Model-Studio.exe --convert` in place of `python ai_baseon_c/tools/convert_model.py`.

```sh
python ai_baseon_c/tools/convert_model.py --demo image --output-dir demo
python ai_baseon_c/tools/convert_model.py --save-project demo/model.pth --io-contract demo/io.json --runtime-target portable --verify-data demo/samples.npz --verify-max-abs 0.01 --verify-min-accuracy 1 --output-dir image_project
python ai_baseon_c/tools/convert_model.py --project image_project/project.ai4c --output-dir image_c
```

<a id="compare-plans"></a>
### Compare deployment options

Choose **Tools → Compare deployment options…**. With C verification off, choose No for resource estimates alone or Yes to provide samples. With verification on, the selected samples and limits apply. The comparison uses default strategies per precision while retaining the CPU, objective, input encoding and resource limits. Custom caching, channel policies, fractional precision, recurrent projections and calibration searches are outside this baseline comparison. Use projects to replay a specific configuration.

| Input | Evidence |
|---|---|
| None | Estimated known RAM and parameter bytes for FP32, dynamic INT8 and INT16. No training set or compiler required |
| `inputs` | Native GCC runs generated C and compares quantized results with FP32 C. Host time for independent frames |
| Add `reference` | Validate against original floating-point scores. This can catch a conversion error affecting both C versions |
| Add `labels` or `task_targets` | Classification accuracy or regression RMSE. Supply one of these two |
| Separate calibration inputs | Adds MinMax static INT8. Use representative samples separate from evaluation. No retraining is required |

```sh
python ai_baseon_c/tools/convert_model.py --compare demo/model.pth --output-dir sizes
python ai_baseon_c/tools/convert_model.py --compare demo/model.pth --verify-data demo/samples.npz --verify-min-accuracy 1 --output-dir checked
```

In `report.json`, inspect every status and failure reason. A star means the candidate belongs to `frontier.candidates`. No other eligible candidate equals or improves all common metrics and improves at least one. Without samples, the metrics are known RAM and parameter bytes. With samples, only successfully measured candidates that satisfy the configured limits qualify. The list can be empty. Always verify linked firmware size and actual target timing separately.

<a id="diagnose"></a>
### Locate numerical differences and slow segments

Select an integer format, then **Tools → Layer error and timing…**. Use independent frames and standard quantization. Use regular export for continuous streams, calibration search and device measurements.

```sh
python ai_baseon_c/tools/convert_model.py --diagnose demo/model.pth --precision int8 --verify-data demo/samples.npz --output-dir trace
```

Start with `output_error`. Check the first observable difference and segments where error grows sharply. `worst_sample` and `element` are zero-based sample and flattened output indices. Differences include errors inherited from earlier layers. Inspect those inputs against the training framework before attributing the error to any one operator.

The profiler uses up to the first 64 frames and limits each trace to 32 MiB. Reduce the sample count if necessary. Fused segments expose only materialized boundaries. Missing errors indicate unavailable comparisons. Fixed classifiers may only report final scores. The uninstrumented host entry supplies the overall median of seven per-sample means after warm-up. Segment measurements carry probe overhead and should not be added together. Check acceptance separately in the final deployment manifest.

<a id="onnx"></a>
### Open an ONNX model

Open a `.onnx` file directly or run `python ai_baseon_c/tools/convert_model.py model.onnx --plan --precision fp32`. The Windows candidate includes the parser. For source installs add `python -m pip install -r ai_baseon_c/requirements-onnx.txt` to the active environment. Provision matching wheels in advance for offline use. Generated C requires no ONNX libraries.

Use one fixed FP32 input with leading batch 1 and one fixed FP32 output, ranks 1–4, standard domain opset 13–21 and 1–4096 nodes. Each file and the expanded parameters must fit 64 MiB. Constants are FP32 or INT64 shapes and axes. External weights, custom domains, control flow, ONNX recurrent nodes, dynamic shapes and prequantized graphs are unsupported.

| Nodes | Conditions |
|---|---|
| Conv, BatchNormalization, MaxPool, AveragePool, GlobalAveragePool, GlobalMaxPool | Channel-first 1D or 2D, symmetric or no padding, fixed weights and inference statistics. MaxPool values only. No dilated averages |
| Gemm, MatMul | Constant right matrix. Gemm supports transB, alpha, beta and scalar or per-output bias with transA=0 |
| Relu, LeakyRelu, Tanh, Sigmoid, HardSwish, Gelu, Abs, Neg, Clip, Softmax, LogSoftmax | Constant parameters, at least one bound for Clip, default last axis for Softmax |
| Add, Sub, Mul, Concat, ReduceMean, ReduceSum, ReduceMin, ReduceMax | Compatible broadcasting, runtime tensors for Concat, fixed reduction axes and rank ≥1 output |
| HardSigmoid, Softplus, Dropout | Use ONNX alpha and beta. Dropout requires inference defaults and a single output. |
| Squeeze, Unsqueeze | Fixed, distinct INT64 axes. Squeeze accepts omitted axes. Keep rank 1–4. |
| DepthToSpace, SpaceToDepth | NCHW and a positive block size. DepthToSpace supports DCR and CRD. |
| Identity, Constant, Flatten, Reshape, Transpose | Tensor-valued Constant, fixed INT64 shape and allowzero=0 for Reshape |

The converter checks each node and the declared output shape. Verify with independent `reference` scores from the original framework or ONNX Runtime.

<a id="custom-checkpoint"></a>
## 4. Bring your own PyTorch model

<a id="weight-graphs"></a>
### Recover a graph without Python training code

Open a registered file directly. The converter compares every byte through a full SHA-256 digest against the [offline catalog](../ai_baseon_c/tools/model_converter/vision_recipes.json). It includes these graphs and parameter bindings. Bring your own weights.

| TorchVision version | Model names |
|---|---|
| `IMAGENET1K_V1` | `squeezenet1_0`, `squeezenet1_1`, `mobilenet_v3_small`, `resnet18`, `shufflenet_v2_x0_5`, `shufflenet_v2_x1_0`, `efficientnet_b0`, `mnasnet0_5` |
| `IMAGENET1K_V2` | `mobilenet_v2`, `mobilenet_v3_large`, `resnet50`, `regnet_x_400mf`, `efficientnet_b1` |

For `efficientnet_b1-c27df63c.pth`, the built-in deployment graph uses 224×224. The TorchVision B1 V2 evaluation transform resizes the shorter side to 255 and crops to 240×240. To match that transform, capture the model with `save_graph_checkpoint` and a `[1,3,240,240]` example. Report scores and compute costs separately for these two resolutions.

All entries use FP32 RGB in NCHW order, shape `[1,3,224,224]`. Follow the [weight-specific preprocessing and label order](https://docs.pytorch.org/vision/stable/models.html). Changing a file name is harmless. Fine-tuning or re-saving changes the digest. If you know the exact architecture, select the corresponding `@vision:` entry in Studio or run the following commands. A different classifier, stride or forward path requires its actual graph.

```powershell
python ai_baseon_c/tools/prepare_graph.py weights.safetensors --vision-model mobilenet_v3_small --output graph.pth
python ai_baseon_c/tools/convert_model.py graph.pth --precision fp32 --runtime-target portable --output-dir deploy
```

For custom weights, describe the edges in JSON. This example expects `head.weight` of shape `[2,3]` and `head.bias` of shape `[2]`. Save it as `head.json`, choose it in the Studio import dialog, or run `python ai_baseon_c/tools/prepare_graph.py head.safetensors --graph-json head.json --output head_graph.pth`.

```json
{
  "input_shape": [1, 3],
  "nodes": [
    {"op": "linear", "inputs": [-1], "params": {"weight": "head.weight", "bias": "head.bias"}},
    {"op": "relu", "inputs": [0]}
  ],
  "output": 1
}
```

Use `-1` for the model input. Other indices start at zero and refer to earlier nodes. The last node is the output. Parameter names are exact. Use `attrs` for operator options. The limit is 8192 connected nodes and 4 MiB of JSON. Shape checks alone cannot verify an unknown forward pass. Compare FP32 against the original model before testing INT8. Check INT16 or FP32 when channel gates and depthwise layers are sensitive to quantization.

PyTorch capture also supports fixed `chunk` and `split` with integer selection, `nn.ChannelShuffle`, `nn.PixelShuffle`, `nn.PixelUnshuffle`, and evaluation-mode TorchVision stochastic depth. Only static channel-group reshaping can temporarily use rank five.

### From weights and training code

Choose **Tools → Build graph from training code**. Select the original Python source file. The source scan lists potential factories and hints without running the file. It covers UTF-8 source up to 2 MiB. Enter a factory manually if needed. A hint can refer to an unused branch. A clean scan still requires capture and a forward check.

| Field | Example | Meaning |
|---|---|---|
| Weights | `training/weights.pth` | One unambiguous set of floating-point weights. |
| Import root | `training` | Directory from which Python can import the top-level module. |
| Model factory | `network:build_model` | A class or function callable without arguments. Wrap a constructor if it needs the training configuration. |
| Input | `1 3 16 24` or `sample.npy` | Shape for a zero input or one preprocessed, finite FP32 example including the batch dimension. |
| Output | `build/network_graph.pth` | Use a new filename in an existing directory. |

**Trust and run checks executes the selected module and its dependencies.** Only run trusted code. The worker process does not provide security isolation. The loader reads weights with `weights_only=True`, tries exact keys first and can remove shared `module.` or `_orig_mod.` prefixes up to four times. Keys, shapes and dtypes must match. The wizard compares PyTorch and the captured FX graph on the example before saving. Repeat with independent real inputs for deployment validation.

The same workflow is available on the command line. Create the parent directory first.

```sh
python ai_baseon_c/tools/prepare_graph.py training/weights.pth --project-dir training --factory network:build_model --input-shape 1 3 16 24 --output build/network_graph.pth --compatibility-report build/checks.json
python ai_baseon_c/tools/convert_model.py build/network_graph.pth --output-dir build/network --precision both
```

<a id="save-graph"></a>
### From a model instance

Run this in the training environment with the repository root as the working directory. Replace `model` and `sample` with the trained instance and an example of the actual input.

```python
from pathlib import Path
import sys

sys.path.insert(0, str(Path("ai_baseon_c/tools").resolve()))
from model_converter import convert_checkpoint, save_graph_checkpoint

Path("build").mkdir(exist_ok=True)
model = model.float().eval()
graph = save_graph_checkpoint(model, sample.float(), "build/network_graph.pth")
info = convert_checkpoint(graph, "build/network", precision="both")
```

<a id="named-ports"></a>
### Named inputs and dictionary outputs

Use keyword inputs and a flat dictionary of output tensors. For a model with `forward(self, hour, minute)`, match the keyword names exactly. Each port uses FP32 and a leading batch axis of size one. If necessary, wrap a single tensor output as `{"score": score}`.

```python
from model_converter import save_named_graph_checkpoint

samples = {"hour": x_hour.float(), "minute": x_min.float()}
path = save_named_graph_checkpoint(model.float().eval(), samples, "build/dual.pth")
info = convert_checkpoint(path, "build/dual", precision="fp32")
```

Use letters, digits and underscores, start with a non-digit, limit names to 48 characters and keep names unique ignoring case within each direction. Inputs and outputs each follow insertion order. Copy a flattened port to its offset, for example `input + AI_MODEL_INPUT_HOUR_OFFSET`. Read a head from `output + AI_MODEL_OUTPUT_SCORE_OFFSET`. The matching `_ELEMENTS` macros and offsets use elements. Supply calibration and verification data as `[N,total_input_elements]` in that order. The byte interface shares one scale and zero point across ports. Prefer floating-point input when the ports have very different ranges.

<a id="conversion"></a>
<a id="quick-start"></a>
## 5. Generate and run a C package

### Start with known answers

Open `START_HERE.html` in the local Windows package or choose **Image classification** or **Sensor trend** on the welcome screen. No external weights, GPU or board are needed. From source, provision the dependencies first and use fresh output directories.

```sh
python ai_baseon_c/tools/convert_model.py --demo image --output-dir build/first-image
python ai_baseon_c/tools/convert_model.py --demo sensor --output-dir build/first-sensor
```

The image example divides 4×4 grayscale pixels by 255. A bright second row scores 1 for horizontal and 0.25 for vertical. The sensor example divides eight percentages by 100. Four zeros followed by four ones score 1 for rising and 0 for falling. These synthetic cases check integration. They say nothing about accuracy on real data.

- Open `demo.json`. **preview** shows expected scores only. Add a native host GCC to PATH, restart and repeat in a new folder to run C. An MCU cross-compiler alone cannot run a host check.
- **host_verified** means that FP32 and INT8 each classified four inputs correctly with a maximum absolute error of 0.01 or less against the provided reference. Compile `c99/example.c` following `c99/README.txt` to inspect the two entry points on the first sample.
- Import `model.pth`. Enable host verification, select `wrong_order.npz` and enter 0.9 for minimum accuracy. This input swaps height and width or reverses time while keeping the original labels. Expect a blocked export. Retry with `samples.npz`. The samples are already normalized.

### Try an untrained image model

The quick start saves a model with known answers in `build/first-image/model.pth`. The planning and automation examples below use a separate, untrained image model in `build/examples/image.pth`. Run the generator once in a fresh directory, then export and compile the model.

```sh
python ai_baseon_c/tools/generate_example_models.py --image-graph --output-dir build/examples
python ai_baseon_c/tools/convert_model.py build/examples/image.pth --output-dir build/image --precision both
gcc -std=c99 -O2 -ffp-contract=off -fno-fast-math build/image/model.c build/image/example.c -lm -o build/image_example
```

Run `./build/image_example` on Linux or macOS, or `.\build\image_example.exe` in Windows PowerShell. Expect four scores from an all-zero input. This exercises the toolchain. The generated weights have no trained classification accuracy.

The standalone executable also provides `--convert`, `--prepare-graph`, `--joint` and `--schedule` as first arguments. For example, use `.\AI4C-Model-Studio.exe --convert model.pth --output-dir build/network`. Use the source CLI for console help and JSON output when your host does not display output from a windowed executable.

<a id="plan"></a>
### Plan before writing files

```sh
python ai_baseon_c/tools/convert_model.py build/examples/image.pth --plan --precision int8 --ram-budget-bytes 65536
python ai_baseon_c/tools/convert_model.py --help
```

`--plan` produces a JSON assessment. Choose either `--plan` or `--output-dir`. A plan is an estimate. Confirm the final package after calibration and linking. Keep application files outside the export directory because CLI exports can update existing generated files.

<a id="lite-int8"></a>
### Export an existing INT8 TFLite model

The source CLI can reuse the weights, scales and zero points in a trusted `.tflite` file. It requires no training or calibration data. For this path alone, install just the dependencies below. PyTorch is optional. The GUI file picker and MCP do not expose it. Run the commands from the repository root and use a new output directory.

```shell
python -m pip install -r ai_baseon_c/requirements-lite.txt
python ai_baseon_c/tools/convert_model.py --lite-int8 network.tflite --plan --workspace-bytes 43008
python ai_baseon_c/tools/convert_model.py --lite-int8 network.tflite deploy_int8 --workspace-bytes 43008
```

The example limits activations and temporary storage to 42 KiB. Reserve additional space for the stack, caller I/O and other tasks. Omit the byte limit to use shape-based grouping. Smaller groups may cause more input reads. Compare whole-model latency across budgets. Use `--full-planes` for a control that retains all intermediate channels. On a failed plan, check stderr and the exit code. The planner is heuristic and its reported requirement is not a proven minimum.

**Reduce parameter storage** by adding `--compact-zero-channels` to both commands. On a private convolution → depthwise → convolution chain, this can remove groups of four depthwise outputs that always encode real zero and adjust downstream biases. Inspect `zero_channels` in the manifest for the removed original channel indices. An empty list means no channels qualified. The proof needs no samples. The peak workspace and the speedup depend on the shapes.

1. Check the model hash and I/O in `manifest.json`. Compile `model.c` with `model.h`. The target needs no interpreter. Define `NN_FORCE_SCALAR=1` to test the portable implementation.
2. Allocate one `ai_model_workspace_t arena` per concurrent instance and call `ai_model_init(&arena, sizeof arena)`. Keep large workspaces off the task stack.
3. Match the original preprocessing and input rounding. Encode `q = clip(round(x / scale) + zero_point, -128, 127)` and keep NHWC order for images. Pass the signed bytes unchanged, with no extra offset, to `ai_model_run_int8((const uint8_t *)q, AI_MODEL_INPUT_ELEMENTS, scores, AI_MODEL_OUTPUT_ELEMENTS, &arena)`. Input, float output and workspace must be disjoint. Both functions return zero on success.
4. The output contains the dequantized scores of the original graph. No softmax is added. Compare every score with your reference interpreter on identical input bytes. Convolution and depthwise convolution use two rounding steps, dense layers use one. Interpreter versions and kernel implementations can differ.

The reader accepts one fixed-shape, batch-one subgraph with one input and output, signed INT8 activations, constant INT8 weights and INT32 biases. It supports rank-four images and rank-two vectors, ungrouped Conv2D, square depthwise convolution with multiplier one (stride 1 or 2, no dilation), constant spatial PAD before convolution, equal-shape ADD, global average pooling, non-overlapping VALID max pooling, grid-preserving RESHAPE and dense layers. Fused activations are limited to NONE, ReLU and ReLU6. Mixed float graphs, broadcasting, standalone softmax and custom operators are unsupported. Files are limited to 32 MiB and 1024 operators. Run the planner to check versions, scales and accumulator bounds.

<a id="ai-agent"></a>
### Automate a deployment with the CLI, MCP and Skill

The CLI runs directly in a terminal. MCP exposes the same operations to an AI client, and the [repository Skill](../.agents/skills/ai4c-deploy/SKILL.md) explains when to stop and what to verify. All three paths use the existing converter. Install the [source dependencies](#installation) in the selected Python 3.10+ environment. Isolated Python (`-I`) ignores user-site packages. The server needs no additional MCP package, GUI or GPU.

**Run from the repository root.** Reuse the example inputs above. Supply model and data paths relative to `--root`. Export only after checking that `ok` and `fits_budget` are true. Choose a fresh output name for every export.

```sh
python -I -B ai_baseon_c/tools/ai4c.py info --root build/examples
python -I -B ai_baseon_c/tools/ai4c.py plan image.pth --root build/examples --ram-budget-bytes 65536
python -I -B ai_baseon_c/tools/ai4c.py export image.pth image_int8 --root build/examples --ram-budget-bytes 65536
```

| MCP tool | CLI | Check |
|---|---|---|
| `ai4c_info` | `info` | Inspect `root`, `targets`, packages, `gcc_found` and limits without loading a model. |
| `ai4c_plan` | `plan` | Check `dimensions`, `inferred_from_weights`, `budget`, `calibration_required` and `checkpoint_sha256`. Only supplied limits apply. Account for code, stack and I/O separately. |
| `ai4c_export` | `export` | Inspect `verification`, the C99 files and `manifest.json` in the new directory. Built-in classifiers include the runtime. |

In automation, pass the plan digest as `--expected-sha256` and keep all deployment options unchanged. A different checkpoint is rejected before deserialization. Dynamic INT8 is the default. For static INT8, set `--activation-policy static` on both calls and add `--calibration-data train.npy` at export only.

To run generated C with host GCC, add `--verify-data eval.npz`. Use independent samples in a NumPy array or an NPZ with `inputs`. An NPZ can also contain `labels` for accuracy and float32 `reference` scores shaped `[N, output_count]`. The `--verify-max-abs` threshold compares against these scores when available, otherwise against FP32 C for quantized models. The `--verify-min-accuracy` threshold requires labels. Failed checks prevent publication. The status values `not_run`, `measured` and `passed` distinguish no replay, measurements only and successful threshold checks. Measure target latency separately.

**Connect a client.** Print the configuration for the chosen Python environment and data directory. Merge the first format into the [Codex MCP configuration](https://developers.openai.com/codex/mcp/) or use the second format with clients that read `mcpServers`. No client settings are edited. Regenerate the configuration if the interpreter, repository or root moves.

```sh
python -I -B ai_baseon_c/tools/ai4c.py config --root build/examples
python -I -B ai_baseon_c/tools/ai4c.py config --root build/examples --format json
```

The client starts `mcp --root …` over [local stdio](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio). The server opens no listening port. It accepts per-request version `2026-07-28` and handshake versions including `2025-11-25`. You can also use `$ai4c-deploy` with the CLI alone. For example, ask it to plan `image.pth` with 64 KiB of workspace, export to `image_new` only if it fits and explain which checks ran.

Use snake_case for MCP arguments. Pass `{"checkpoint":"image.pth","ram_budget_bytes":65536}` to `ai4c_plan`, then add `output_dir` and `expected_sha256` for export. The three CLI operations emit one line of UTF-8 JSON. Exit codes are 0 for success, 3 for an oversized plan and 2 for failure. For MCP, inspect `isError`, then `ok`, `fits_budget` or the returned `code` and `message`.

For 64 KiB of total device RAM, use `device_ram_bytes` with optional `reserved_ram_bytes`, `stack_bytes` and `instances`. Check the [device estimates](#deployment-budget) in `resources`. Supply `io_contract` as a relative JSON path under the configured root on export. Inspect `acceptance.numerical` and `acceptance.task` separately. The legacy `verification.status` only summarizes requested host gates. Passing a numerical gate alone does not establish task accuracy.

**Limits.** Select a local directory containing only trusted data. Each server handles one conversion at a time with a 120-second timeout. Windows caps committed memory for the worker job at 3072 MiB by default. Linux caps virtual address space per process at 6144 MiB by default. Other systems have no enforced memory ceiling here. Set `--timeout-seconds` and `--memory-mib` on the CLI or when generating the configuration. Tool calls cannot increase them. Separate server processes have independent limits.

Files must be `.pth`, `.pt`, `.npy` or `.npz`, up to 64 MiB each. ZIP archives may expand to 128 MiB with up to 8192 entries. Traversal, symlinks, junctions and existing output paths are rejected. There is no arbitrary command, deletion or flashing tool. Resource limits and [restricted loading](https://docs.pytorch.org/docs/stable/notes/serialization.html) do not secure arbitrary untrusted files. Use section 4 and the full `convert_model.py` CLI for custom architecture capture and streaming options.

<a id="auto-plan"></a>
### Choose an optimization goal

First subtract the space needed by the application, I/O, stack and other tasks. Supply the remaining capacities in bytes. Omit an unknown limit. The planner compares eligible strategies at the selected precision on the host.

| Studio goal | `--optimize` | What it favors |
|---|---|---|
| Balanced (recommended) | `balanced` | Limit extra work, consider memory traffic and integer connections, then reduce workspace among comparable plans. |
| Minimize latency | `speed` | Fewer extra operations and more values passed between layers in integer form. Measure on the target to establish actual latency. |
| Minimize RAM | `ram` | Lower total context memory. Dynamic INT8 can retain part of an accumulator buffer and recompute the rest. |
| Minimize constant size | `flash` | Fewer bytes for weights, scales, biases and tables. Executable size still depends on the target build. |

**Saving space in already sparse models.** Choose dynamic INT8, per-row MaxAbs and **Minimize constant size** (`--optimize flash`). Eligible linear layers store a bitmap and the nonzero codes. Check `sparse_linear.layers` and `saved_bytes` in `manifest.json`. Each block stores its position mask immediately before its nonzero weights. The `block_columns` field gives the width. Deploy the code and weights from the same export. The CPU target and compiler flags determine which decoder runs. The estimate counts constant arrays. Use the linker map for final Flash usage. Encoding preserves every INT8 code and performs no pruning. Evaluate any earlier pruning separately. If decoding costs too much time, export again with `--optimize speed`.

**Comparing gated rescaling.** When `q28.signed_gate_index` appears, every relevant projection has signed SiLU or Hardswish post-processing. AArch64 NEON and Cortex-M7 DSP builds can compute a nearest-even index directly. Compile `model.c` with `-DAI4C_GATE_INDEX=0` to compare the generic path. A value of `1` still requires graph eligibility. This only affects the branch with 28 fractional bits. Weights, scales and workspace stay unchanged.

For explicit control use `--optimize manual`. Inspect `manifest.json` for the chosen plan. On operator graphs, `memory.optimization.projection_outputs` lists the output of each convolution or linear layer. The machine-readable values `q28`, `channel_encoded` and `fp32` indicate the fixed-point path, per-channel encoding and floating-point output respectively. A floating-point output can follow an integer dot product. Read `integer_rescale` for the actual coefficient precision.

<a id="quantization"></a>
## 6. Choose a numerical format

Choose **tensor bit width**, **activation ranges** and **requantization precision** separately. Start by comparing the uncompressed FP32 graph with PyTorch. Use the same inputs to measure the additional error from quantization.

| Export | Dot product | Common use |
|---|---|---|
| `fp32` | FP32 | Reference for capture and numerical checks. |
| `int8` | INT8 weights and inputs, INT32 accumulation on supported paths | First choice for small weight arrays. Compatible connections can pass integer activations directly. Other operators and output scores may use FP32. |
| `int16` | INT16 weights and inputs, INT64 accumulation | Try when INT8 error is too large. Supported graphs need a convolution, linear layer or recurrent projection. Allow more memory and check target speed. |
| `both` | Separate FP32 and INT8 paths | Compare both versions in one program. Export a single precision for production if only one is needed. |

<a id="mixed-activations"></a>
**If spatial SiLU loses small signals**, select dynamic INT8 in Studio and enable **Higher precision SiLU (INT16)** under quantization. The option appears for compatible configurations with spatial SiLU. Alternatively, pass `--mixed-activations` to the converter or agent CLI, or set `mixed_activations` to true in Python or MCP. The converter inspects graph edges, weights and normalization gains. Selected SiLU operations use dynamic INT16 input and output codes. Weights remain INT8. The option is off by default and requires no training or calibration data.

```powershell
python ai_baseon_c/tools/convert_model.py network.pth --precision int8 --mixed-activations --output-dir out
```

- Use a single-call dynamic INT8 operator graph. Static calibration, FP32 depthwise overrides and projection fusion are incompatible. Direct integer links to convolutions stay intact. The planner may separate SiLU before global average pooling. It leaves 1×1 gates and Hardswish unchanged.
- Inspect `graph_optimizations.int16_activation_nodes` in `manifest.json`. An empty object means the original path was retained. When available, `activation_gain_inf` reports local error amplification bounds for downstream convolutions. These bounds do not predict task accuracy.
- `graph_optimizations.silu_plane_readers` lists private links to per-channel depthwise convolutions that can consume codes directly. If the planner cannot prove that output writes preserve unread input, it keeps separate scratch space. Read the actual workspace size from `ai_model_workspace_size()`. When code space is tight, try `--optimize flash` and check the linked size and latency separately.
- `graph_optimizations.packed_silu` lists pointwise projections that use compact scratch storage. Products accumulate in INT32. The usual compact format uses three bytes per sum. When `silu_sum_bytes = 2`, the kernel recomputes any sum it cannot store directly from the unchanged input. This reduces peak workspace. Latency can vary with input. For deadline analysis, `silu_replay_max_macs` gives the maximum additional MAC count per inference for this path.
- `m7_projection_offsets_bytes` gives byte offsets for the Cortex-M7 DSP kernel to reorder inputs in unused workspace. Other targets can use the standard projection. Measure stack usage separately on the target.
- Protected nodes share a 770-byte table. Latency can increase. The kernel needs no full INT16 feature map, but separating pooling can change peak workspace. Check `--plan` first. Use `--compare` with this option to include the mixed candidate and check both exports on identical inputs.

**If small positive activations lose detail**, try `--full-range-relu` in the source CLI or `full_range_relu=True` in `convert_checkpoint`. This option requires a dynamic INT8 graph with current-frame peak scaling. Eligible ReLU and ReLU6 outputs use 256 nonnegative levels instead of 128, still one byte per element. The next operation must be an unpadded, ungrouped 1×1 convolution with exclusive use of that input and proven integer bounds. The converter skips incompatible edges. If none qualify, remove the option to export with the usual encoding.

Run `python ai_baseon_c/tools/convert_model.py model.pth --precision int8 --full-range-relu --plan` to check the budget. Replace `--plan` with `--output-dir build/full` to export. Check `full_range_relu.edges` and `correction_bytes` in the manifest for the selected connections and extra constant storage. Rounding and latency can change. Compare both versions on the same inputs against the same floating-point reference and task metrics. The option is off by default.

<a id="int16"></a>
One million densely stored weights require about 4 MB in FP32, 2 MB in INT16 or 1 MB in INT8, before scales, biases and code. A narrower type does not change the number of model parameters. INT16 uses wider accumulators because three full-scale same-sign products can exceed INT32. INT16 cannot be combined with `--integer-rescale`.

### Scales and rounding

For a real value $x$, scale $s>0$ and zero point $z$, the affine encoding and its reconstruction are

$$
q=\operatorname{clip}(\operatorname{round}(x/s)+z,q_{\min},q_{\max}),
\qquad \hat{x}=s(q-z).
$$

**Dynamic** activation quantization finds ranges from the current input. It needs no calibration data. **Static** quantization fixes ranges using representative training samples. Inputs outside a calibrated range can saturate. For many convolutional models, use dynamic ranges until you have validated the static model on independent data. Recurrent graphs use dynamic activation quantization.

<a id="refine"></a>
### Weight scale estimation

The graph exporter treats an output channel of a convolution or one row of a linear layer as one weight group. Each method below runs on the host without calibration examples. A lower weight reconstruction error may still change the final prediction.

| `--weight-scaling` | Studio | What it does |
|---|---|---|
| `maxabs` | Maximum absolute value | The default maps the largest magnitude to the signed limit, 127 for INT8 or 32767 for INT16, with a small positive scale floor. |
| `dc` | DC response protection | Try three row scales on the host. Accept changes only if neither weight MSE nor the error for a constant input increases relative to MaxAbs. No calibration or additional device parameters. Check end-to-end accuracy. |
| `mse` | Minimum MSE | By default, try 101 scales from 50% to 100% of the maximum-based scale. Choose the smallest mean squared weight error. Larger outliers may clip. |
| `refine` | Least-squares refinement | Start from the MSE search. For fixed codes, try $s=\sum_j w_j q_j/\sum_j q_j^2$ when the denominator is positive. Re-encode and retain improvements for up to eight iterations. |

<a id="q28"></a>
<a id="adaptive-q28"></a>
### Requantization precision

Open **Quantize and export → Memory and operators → Requantization precision** on a compatible INT8 graph. Requantization converts an accumulator to the next tensor's codes. If $A_c$ is the zero-point-corrected dot product and the bias $b_c$ is in real units, an illustrative affine step before activation and clipping is

$$
m_c=\frac{s_xs_{w,c}}{s_y},\quad d_c=\frac{b_c}{s_y},\qquad
q_{y,c}\approx z_y+
\operatorname{round}\!\left(\frac{\operatorname{round}(2^K m_c)A_c+
\operatorname{round}(2^K d_c)}{2^K}\right).
$$

$K$ counts fractional bits of the coefficients. For $m_c=0.25$, $K=16$ encodes the multiplier as 16384. With $A_c=120$, $d_c=z_y=0$, the output code is 30. Increasing $K$ changes the resolution of the coefficients and the range required for intermediates. It cannot restore an input value already rounded to zero.

| Option | Use it when | CLI |
|---|---|---|
| Auto · Weight-based | Start here. The exporter estimates dot-product bounds from quantized weights and chooses a base precision. Dynamic ranges still depend on input data. | Omit both precision overrides. Add `--integer-rescale` to require an eligible connection. |
| Manual · Fixed bits | Match another implementation or reproduce a test. Enter **Fractional bits**, 16 through 48. Dynamic integer safety checks remain active. | `--fraction-bits 23` |
| Normalized multiplier | Check whether small multipliers or long dot products are sensitive to precision. Dynamic projections select per output channel. Static projections share a safe precision chosen after calibration. | `--normalize-multiplier` |

Use one override at a time. These controls apply to eligible INT8 connections. Requesting integer requantization on a graph with no eligible connection produces a diagnostic. A compatible subgraph may use integer lookup tables for nonlinearities and scaled integer arithmetic for branches. An unsupported consumer, incompatible scale or final score can still require a floating-point boundary.

**Use a third-party model.** Supply the graph and its weights. If you have the original PyTorch model, load the weights in a trusted environment, call `model.eval()` and capture the deployment shape with `save_graph_checkpoint(model, sample.float(), "network.pth")`. You can also import a supported ONNX graph. A bare `state_dict` usually omits strides, pooling and branch connections. Changing the filename or specifying an input shape cannot recover them.

The planner uses operators, dependencies, shapes, data types and resource limits. Under the default dynamic INT8 policy, a convolution and its private activation can run together even if the file places an independent convolution between them. The planner preserves shared values and the input order of sums and concatenations. You do not need to select a network family.

**Check the exported plan.** In `manifest.json`, inspect `graph_optimizations.conv_epilogues` for fused operations, `q28.integer_operators` for integer nodes and `q28.float_boundaries` for reasons to return to floating point. When `optimization.operator_order` is present, compare the two plans and read `selected` and `reason`. The zero-based `source_indices[i]` maps execution slot `i` to the original node. Other optimizations can still apply when this section is absent. Moving a quantization boundary can change rounding. Check outputs on independent samples and measure latency on the target.

**Choosing a schedule for branches.** Start with full dynamic INT8 and Balanced. In `optimization.branch_fusion`, `selected` describes the final choice. Under `baseline_routes_and_trials`, `routes` records how the original plan handles Add, Mul and Concat. The edges in `encode_edges` share a single observed maximum across float inputs. In `pools`, a block size of 8 means that eight convolution channels are computed and pooled immediately. A zero means that branches are pooled separately in the original channel order. Compare `original_bytes`, `candidate_bytes` and `reason`. Early rejections have no candidate size.

For a tight memory limit, compare Balanced and RAM. Explicit Cortex-A35 with Speed favors contiguous pooling. On Cortex-M7, `dynamic_m7_gate` lists broadcast products eligible for specialization. Compiler options and the current frame's multiplier determine whether the integer fast path runs. The generic integer kernel handles other cases. To check the original layout, use Manual with the same quantization settings.

Inspect `q28.paths` and `q28.scale_preserving_nodes` for integer connections. Zero padding, reflection, replication, circular padding, axis permutations and negation can operate on signed bytes when the tensor shares one symmetric scale and every branch ends at a compatible convolution or linear layer. A nonzero constant fill or a reader requiring per-channel input scales can break this path.

**Trace continuous INT8 transfers.** For a dynamic integer graph, inspect `memory.q28.segments` in the plan or `q28.segments` in the manifest. Each connected segment lists `transfers` from a `producer` via its fused `output` to all `readers`. A true `per_channel` means the connection carries a scale for each channel. The `logical_bytes` count includes a tensor shared by two branches only once. It describes encoded values and cannot predict peak RAM, bus traffic or latency. The final reader may still emit floats. The field is omitted when there are no dynamic integer transfers.

Planning and export in the lightweight CLI and MCP return an `integer_segments` summary. The `count`, `transfers` and `logical_bytes` fields give the number of segments, number of transferred tensors and total logical bytes. Use the full `convert_model.py --plan` report or the exported manifest for individual nodes.

For calibrated activation tables, `q28.lookup_entries` counts logical grid points and `q28.lookup_storage_bytes` counts stored bytes. Tanh and Abs each cover 1,023 points with a 512-byte table. Check the linked image for code size and alignment costs.

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/auto --precision int8 --integer-rescale
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/manual --precision int8 --fraction-bits 23
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/normalized --precision int8 --normalize-multiplier
```

In `manifest.json → integer_rescale` check `selection`, `fraction_bits` and `signed_dot_bound`. A null fractional-bit count indicates runtime normalization where applicable. Dynamic channels can adjust precision to protect tiny nonzero multipliers and prevent overflow. Check predictions and latency before choosing an override.

The terminology follows the affine scale and zero point in the [LiteRT quantization specification](https://developers.google.com/edge/litert/quantization/quantization_spec) and the fixed-point multiplier and shift described by [Jacob et al., CVPR 2018](https://arxiv.org/abs/1712.05877). The three menu options and range protections are specific to AI4C Tool.

### Dynamic range search

For a first deployment, keep **Dynamic · Per sample** and **Full · Current input**. Static activation scales require representative calibration inputs. The three dynamic policies below use the same peak definition and no previous frames. Select one in Studio under the memory and kernel settings or use `--peak-policy` (`peak_policy` in Python).

| Policy | Behavior |
| --- | --- |
| `full` (default) | Measure every channel of the current input before encoding. Compatible AArch64 NEON kernels can reuse released storage on the second pass. |
| `certified` | Skip redundant range probes only when a bound proves they cannot change the peak. Applies to selected 1×1 and pooled 3×3 convolutions. Selected depthwise layers also require a version 2 profile. |
| `predict` | Predict the scale from the retained prefix of a partially replayed 1×1 projection. Verify all remaining extrema before saturation. A miss discards provisional codes and replays the full layer once. Frequent misses can be slower. |

On Cortex-M7 with DSP and room for additional code, try `--optimize speed` while keeping `full`. Selected 1×1 projections may share input loads across two output channels. Check `dynamic_pointwise.m7_pair` for candidates and confirm the linked size and stack high-water mark on your target. Change `--peak-policy` separately to isolate the effect of prediction.

```sh
python ai_baseon_c/tools/convert_model.py model.pth --plan --precision int8 --integer-rescale --ram-budget-bytes 65536 --peak-policy predict
```

Replace the example RAM limit with your budget and `--plan` with `--output-dir build/predict` to export. In `manifest.json` check `peak_policy` and `peak_search.predicted_layers` or `peak_search.certified_layers`. These identify compiled candidates. An empty list means full measurement. Backend restrictions can also disable a path. Replay counts include the worst-case retry. Do not shrink RAM just to trigger prediction. The optional modes require single-run dynamic INT8 graphs without calibration, output matching or projection fusion.

<a id="replay-profile"></a>
### Optional target measurement for recomputation

A dynamic INT8 depthwise convolution first finds its output range. Saving the dot products avoids a second convolution. Computing them again can avoid writing and reading a large temporary buffer. The faster option can change when you move the workspace.

**Standard exports need no setup.** To measure a target once, use the same compiler flags, cache configuration and workspace placement as the intended deployment. The result can be reused across models without training data, a memory map or bandwidth settings.

1. Run `python ai_baseon_c/tools/convert_model.py --replay-probe --output-dir build/probe` with a new destination. Compile the generated C99 `model.c` separately from your application model.
2. Place the probe workspace in the intended memory. Supply a monotonically increasing 32-bit timer. One measurement must take at least one tick and fewer than $2^{31}$ ticks. Minimize background activity. The probe warms up each arm and measures both orders.

```c
#include "probe.h"

static ai_model_workspace_t arena;
static uint32_t record[AI4C_PROBE_WORDS];

extern uint32_t read_ticks(void);

/* Read the record with your debugger or transport after success. */
int measure_memory_cost(void)
{
    return ai4c_probe(&arena, read_ticks, record, AI4C_PROBE_WORDS);
}
```

3. Only on a zero return value, save the 64 little-endian words in order as a 256-byte binary file. Use the following commands or pass `replay_profile="device.bin"` to `convert_checkpoint`.

```powershell
python ai_baseon_c/tools/convert_model.py model.pth --plan --replay-profile device.bin
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/network --replay-profile device.bin
```

**Read the result.** In `manifest.json`, `replay_cost.layers` lists `replay` for additional recomputation, `peak_replay` for a bounded peak search, `retain` for saving the sums or `preserve` for an unchanged schedule. `private_layers` identifies dedicated kernels. No timer or probe is linked into the deployment.

Add `--peak-policy certified` to enable bounded depthwise search with a version 2 record. The record alone keeps full range measurement. Check `replay_cost.bound_table_bytes` for read-only storage and verify linked size and stack separately.

**Check partial replay.** Look for `suffix_schedule.method` in each affected buffer under `q28.dynamic_buffers`. If a hardware profile was used, also check `replay_cost.suffix_layers`. The compact CLI and MCP summaries include the requested policy and selected layer counts under `peak_search`. A zero count means the ordinary path was retained. Counts describe the plan and cannot predict how often a trial will succeed at run time.

| Method | Effect |
| --- | --- |
| `positive_window` | For 3×3 convolutions with max pooling, use nonnegative inputs and weight signs to skip redundant range scans. |
| `plane_bound` | Check a 1×1 convolution against the current frame’s range for each input plane and reuse released storage. |
| `repack` | Keep the original peak scan. On the second pass, reuse space released by compression to compute and encode one output plane at a time. |
| `auto_repack` | Use the same storage on eligible AArch64 NEON builds, leaving other backends unchanged. |
| `predict` | Check the provisional step and repeat at most once. `max_repeated_channels` includes the prefix. |

Missing fields mean that the original path remains active. This can happen when all sums fit, the profile is unsuitable, buffers overlap, or a Flash limit applies. The workspace already includes reused bytes. Check stack use and linked size separately.

**Check memory use.** With `replay_cost.record_version` 2, the converter tries to reclaim storage for sums that will be recomputed in full. It reports `prior_workspace_bytes` and `reclaimed_bytes` only if the verified layout cuts total workspace by at least 5%. Version 1 records still work and keep the layout during this selection step. Update both the C source and header after export. Use `ai_model_workspace_size()` to allocate each instance. Check the final linked size because a dedicated kernel may add code.

**Scope.** The CLI and Python option requires a single-run dynamic INT8 graph and enables integer rescaling. Use balanced, speed or manual optimization with projection fusion off. Only eligible 3×3 depthwise convolutions with ReLU and safe input lifetimes are considered. Corrupt files and incompatible explicit targets are rejected. Automatic targeting cannot detect a changed workspace location. Remeasure after changing the target, clocks, compiler, cache or memory placement. Omit this option when a representative measurement is unavailable.

<a id="depthwise-quantization"></a>
### Depthwise convolution

**Depthwise precision** controls the input activation scale of a depthwise convolution. In a tensor with shape `[1,32,28,28]`, **Per channel** uses 32 scales, one for each 784-element plane. **Per tensor** shares one across 25,088 values. Both use one byte per INT8 code. If two channel peaks are 12.7 and 0.0127, a shared step of 0.1 rounds the entire weaker channel to zero.

- Start with **Per channel** (`--depthwise-per-channel`), the default for eligible depthwise layers.
- Try **Per tensor** (`--depthwise-per-tensor`) only after measuring accuracy and speed.
- Use **Keep FP32** (`--fp32-depthwise`) to isolate the error from those layers. At least one other quantizable operator must remain. These three switches are mutually exclusive.

<a id="resize"></a>
### Resize, buffers and weight access

For compatible resize and convolution patterns, `--resize-policy auto` considers compact windows under memory pressure. Use `compact` to request them or `off` for an explicit resize baseline. Verify output shape, interpolation convention and boundaries on a small nonuniform input.

The default `--cache-policy none` reads constant weights directly. `copy` uses part of the workspace to copy eligible INT8 convolution weights during initialization. `packed` can pre-expand eligible weights for Cortex-M DSP kernels. Set `--cache-budget-bytes` when needed. Compare one-time initialization, repeated inference, workspace and binary size on the actual device.

<a id="compression"></a>
## 7. Calibrate and compress

### Prepare the data once

Use representative training inputs for calibration. Keep separate, unseen inputs for final verification. For example, a graph with input `[1,3,32,32]` accepts a batch of examples shaped `[N,3,32,32]` or `[N,3072]` in the same order. Built-in 1D CNNs use `[N,C,L]`. Recurrent classifiers use `[N,T,F]`. Store an array in `.npy` or use `.npz` with named arrays:

```python
import numpy as np

np.savez("train.npz", inputs=x_train, labels=y_train)
np.savez("eval.npz", inputs=x_eval, labels=y_eval, reference=fp32_scores)
```

Use finite, preprocessed floating-point data or `uint8` codes matching the export scale and zero point. Labels are optional zero-based integers of shape `[N]`. Use `reference` for FP32 output vectors of shape `[N,output_elements]` at the same processing stage as C. With no ground truth you can measure agreement, not task accuracy. For multiple output heads use numerical comparisons.

<a id="joint-ptq"></a>
<a id="weight-matching"></a>
<a id="graph-algebra"></a>
### Fuse adjacent operators

**With weights only**, select dynamic INT8 and a single invocation, then enable **Fuse affine regions without samples** for a feed-forward graph. This is off by default. It requires no training data, calibration data or host C compiler. Keep it off if decisions must stay identical.

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/projections --precision int8 --projection-fusion --optimize speed --bundle-runtime
```

Candidates include consecutive linear layers, a convolution followed by a unit-stride pointwise projection, aligned branches added at the same resolution, and a global average after a pointwise convolution. The converter can average first and project once. A nonlinear activation between these operators blocks the rewrite. The planner checks channel groups, sampling, single-use intermediates and parameter ownership.

Each candidate must fit the budget. Parameter bytes, aligned workspace and estimated MACs including replay must each stay flat or decrease. The normal MAC threshold is 5%, or 2% with a global mean move. A 10% reduction in parameter bytes or workspace can also qualify. Measure latency on the target. Export fails if neither plan fits. Check `projection_fusion.selected` and `reason` in `manifest.json`. The `changes` list can describe a rejected candidate.

Optional `--verify-data eval.npz` uses GCC to compare the export with FP32 C from the **original graph**. It does not select the graph. Evidence is recorded as `structure_only`, `unlabelled` or `labelled`. See `acceptance` for measured error, task metrics and any threshold decisions. Measurements without limits have status `measured`.

**With calibration samples**, use the following search instead. The two options are mutually exclusive.

For a single-output, feed-forward graph in dynamic INT8, select **Tune with training data → Fuse linear layers and convolutions**. This replaces the dynamic parameter search. The converter checks adjacent linear maps and a regular 1D or 2D convolution followed by a unit-stride, zero-padding-free pointwise convolution. It can cross identities and one compatible inference BatchNorm. It preserves nonlinearities, branch points and tied parameters.

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/fused --precision int8 --calibration-method algebra --calibration-data train.npz --verify-data eval.npz --bundle-runtime
```

Use native GCC and at least 16 independent examples. Shuffle class-ordered data before applying a sample cap. Every fourth input is reserved for review. Keep a separate file for final verification. Supply optional `labels` or regression `task_targets`. Grouped calibration and streaming are unsupported in this mode. Leave fusion off if you need bit-identical INT8 output.

Planning shows the original graph. Read the deployed sizes in `analysis.json` from Studio. In `manifest.json`, inspect `graph_algebra.trials` and `selected`. Trial zero is the original. Without timings, the tool estimates work from MAC counts. To select by real P95 cycles, use `--profile-candidates`, measure the programs in `benchmark.zip` under identical conditions and fill in `profile.json` including linked bytes and peak stack. Repeat the export in a new directory with `--device-profile profile.json` instead of the first flag. Only the profiling workflow considers folding BatchNorm throughout the graph. Keep separate measurements per device and build.

### Improve dynamic INT8 using training samples

In **Quantization and calibration**, enable **Tune with training data**. Start with **Search dynamic INT8 settings**. Leave **Allow static activation ranges** unchecked to require dynamic activations. The host compiles and runs candidates. GCC must be on PATH. Start with at least 16 representative inputs and a separate validation set.

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/tuned --precision int8 --calibration-method dynamic_fit --calibration-data train.npz --verify-data eval.npz
```

| `--calibration-method` | Use |
|---|---|
| `dynamic_fit` | Search weight encodings and applicable projection precisions while retaining dynamic ranges. |
| `match` | Evaluate weight choices and eligible output-layer or feedback adjustments against model outputs. |
| `sensitivity` | Test mixed input precision per recurrent matrix with actual generated C. |
| `joint` | Allow applicable static feed-forward or mixed recurrent alternatives. Read the selected policy in the manifest. |

Use `labels` for classification or `task_targets` for regression during supported searches. Preserving previously correct classifications can increase score error. Use `calibration_groups` to distinguish conditions when evaluating supported recurrent heads. Inspect overall and per-group results. Fitting on a small sample cannot guarantee a benefit on the target distribution.

<a id="static-calibration"></a>
### Use static activation ranges

Choose **Activation quantization → Static · Calibrated**, then provide a representative sample file. The default limit is 256 samples. Shuffle a class-sorted dataset or select a balanced subset first. Static quantization is available on supported feed-forward graphs and built-in CNNs.

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/static --precision int8 --activation-policy static --calibration-data train.npz --calibration-method minmax --verify-data eval.npz
```

| Method | Where and why |
|---|---|
| MinMax calibration (`minmax`) | Baseline observed ranges. Also available on supported INT16 feed-forward graphs. |
| L3 range search (`lp3`) | INT8 graphs. Balance clipping against rounding using an absolute error raised to the third power. No labels required. Check large inputs separately. |
| Output reconstruction (`reconstruct`) | Eligible INT8 graphs with at least 16 training samples. Adjust weight rounding on the host to improve layer outputs. Verify end-to-end error. |
| Class-balanced calibration (`balanced`) | Built-in CNN with labels. A protected class may gain recall while false positives increase. Fit and reuse a classifier profile only with matching model, ranges and calibration settings. |

The distinction between calibration and scale granularity is discussed in [Wu et al., Integer Quantization for Deep Learning Inference](https://arxiv.org/abs/2004.09602). [Nagel et al., AdaRound](https://arxiv.org/abs/2004.10568) describe optimizing weight rounding through reconstruction. The table names the choices implemented by this exporter. It does not imply equivalence to a particular research implementation.

### Compare pruning candidates

**General operator graphs.** For existing sparse weights, export with dynamic INT8, MaxAbs and **Minimize constant storage**. Look for `indexed_pointwise` in `manifest.json`. Its `layers` section lists original and retained input widths and executed dot-product MACs. The savings in `saved_bytes` include index costs. The exporter keeps all nonzero INT8 coefficients. Dense layers remain supported.

The Python API offers three ways to change a graph before export. Put `ai_baseon_c/tools` on `PYTHONPATH`. The desktop app accepts the resulting checkpoint. Its built-in structured pruning controls remain limited to the sequence classifiers listed below.

1. **Keep a fixed mask while fine-tuning.** Use a `groups=1` pointwise convolution. With `2:4`, four output rows share two retained inputs per group of four. `block50` removes half of the 4×4 blocks. The lighter `3:4` and `block25` masks usually retain dense execution.

```python
import torch
from model_converter import pointwise_mask

mask = pointwise_mask(conv.weight, pattern="2:4")
with torch.no_grad():
    conv.weight.mul_(mask)
# Repeat the masked update after every optimizer.step(), then capture the model again.
```

2. **Narrow an SE inverted residual block.** Supply a `torch_graph_v1` checkpoint and representative preprocessed floating-point inputs in `[N,C,H,W]` order. Labels are optional. Provide a new destination. Use `device="cuda"` only with an available CUDA installation. CPU is the default.

```python
from model_converter import prune_bottlenecks

report = prune_bottlenecks(
    "image.pth", "image_small.pth", "train_inputs.npy",
    amount=0.125, max_samples=128,
)
print(report["blocks"])
```

The permitted removal fraction is 0.0625 to 0.25. The count is rounded down to a multiple of eight in each eligible block. Only isolated, shape-compatible Hardswish and SE expansions are accepted. Conversion reports an error when none qualify. An input file can be `.npy` or `.npz` with an `inputs` array. Lists of shards are supported. Check accuracy on separate data and measure latency, linked size and stack on your target.

3. **Search dense, sparse and physically narrower variants.** This opt-in Python path requires labeled samples and a native GCC on PATH. It fits weights and compiles multiple candidates. Use ordinary export when the existing scores must be preserved. Model Studio can open the resulting `selected.pth`.

```python
from model_converter import PruningPolicy, convert_pruned_checkpoint

policy = PruningPolicy(
    processor="cortex-a35",
    parameter_bytes=2_540_000,
    workspace_bytes=453_900,
    max_top1_drop=0.025,
    max_relative_l2=0.225,
)
report = convert_pruned_checkpoint(
    "image.pth", "image_deploy",
    fit=["train_a.npy", "train_b.npy"],
    validation="selection.npz", policy=policy,
)
print(report["selected"], report["parameters"], report["workspace"])
```

- Select `cortex-a35` or `cortex-m7` for the cost prior. Configure the target compiler and NEON or DSP separately. The search covers only [profiled shapes and private edges](algorithms.md#joint-pruning). It accepts a single NCHW `torch_graph_v1` input with one `[1, classes]` output. Export uses dynamic INT8, row-wise MaxAbs, integer rescaling and `optimize="flash"`.
- Use one to sixteen files of preprocessed floating-point training inputs for `fit`. The converter reads up to 512 rows in file order. Supply a separate `.npz` with floating-point `inputs` and integer `labels` for `validation`. Use an even count from 32 to 512, subject to tensor-size limits. Make both halves representative. The first ranks candidates, the second can only veto. Keep a separate test set.
- The byte limits apply to parameters and one workspace. Budget code, I/O and stack separately. The example permits a drop of 2.5 percentage points in Top-1 and a relative L2 change of 22.5% in scores against the original dynamic INT8 model. These are example limits on validation data.
- The destination must be new. It receives C sources, `selected.pth` and `pruning.json`. Check `selected` for node indices, method and nominal removal fraction. Check `indexed` for actual sparse execution. An empty selection preserves the original when it fits. No package is published when all verified options exceed the limits. The input checkpoint stays untouched.

#### Compare candidates in Model Studio

1. Under **Compress and validate**, record the original model's results on independent data.
2. Select a method and a target reduction. A structured percentage applies to each eligible layer, with at least one unit retained. The overall parameter reduction will vary.
3. Click **Create candidate**. Compare task metrics, parameter bytes, MACs and workspace with the baseline.
4. Click **Restore original** before comparing another method. Applying a second operation to the current candidate compresses it again. Save an editable checkpoint if needed, then verify the final C package.

| Method | Trade-off |
|---|---|
| Structured L1 pruning | Removes channels or hidden units with small weight norms. No examples required. |
| FPGM channel pruning | Uses distances between weight vectors to identify redundant units. See [He et al., CVPR 2019](https://arxiv.org/abs/1811.00250). |
| Pruning and distillation | Uses the original model's soft predictions to fit the smaller model. Provide at least eight training examples. |
| Taylor and reconstruction / Channel reconstruction | Uses calibration inputs to estimate sensitivity or restore outputs. Channel reconstruction requires the supported built-in CNN. |
| CNN classifier SVD | Factorizes consecutive linear layers with no intervening nonlinearity. The available rank limits compression. |
| Merge classifier · optional group pruning | For a built-in 1D CNN with consecutive linear layers and fewer classes than hidden units. Dynamic INT8 can bypass an intermediate quantizer. |
| Unstructured pruning | Zeros selected weights. Dense arrays and dense MAC counts stay the same. |

**Merge only.** With this method selected, entering `0` still merges the two layers. Start with dynamic INT8 and per-row MaxAbs weights. Removing the intermediate quantizer can change both scores and decisions. Restore the original if exact agreement is required.

**Reduce storage further.** Restore the original, then try `12.5` to remove one eighth of the eight-feature groups, rounding the group count down. Use 16–128 representative training examples and a separate validation set. Group pruning requires at least two complete groups, no remainder, and no ECA or global average pooling. Gathering features costs time. Measure latency as well as storage.

Check `int8_classifier` in `manifest.json`. The layout is `projected` for one dense projection or `shared8` for bitmap packing. The field `stored_columns` counts active columns. FP32 and static INT8 retain the two layers in the candidate. Keep the full candidate checkpoint with its metadata. Check the exported C scores and per-class recall before deployment.

<a id="platforms"></a>
## 8. Compile for an embedded target

| Starting point | Next step |
|---|---|
| A C package for your build system | Compile the sources in the manifest using the [C99 settings](#keil-c99). |
| An INT8 graph and a memory limit | Use [joint planning](#joint-plan) to compare layouts and kernels. |
| An existing Arm deployment with a fixed layout | Use [Arm scheduling](#arm-schedule) to compile alternative kernels. |
| A selected object and matching header | Link `model.o` once. Exclude `model.c` and all other trials from that target. |

<a id="keil-c99"></a>
### Files and compiler settings

Begin with the package's `README.txt`. The required files depend on the exported model.

| File | Action |
|---|---|
| `model.c`, `model.h` | Compile the source and include the header. A self-contained operator graph carries its implementation. |
| `runtime/` if present | Add this include directory and compile the sources listed in `bundled_runtime.sources`. For a built-in classifier, `--bundle-runtime` can package the required library files. Otherwise link the matching [C library](../ai_baseon_c/README.md). |
| `example.c` | Standalone entry point for a smoke test. Omit it when your firmware already has a `main`. |
| `manifest.json` | Host record of model identity, layout, precision and resource estimates. Keep it with the build. |
| `README.txt` | Use the target-specific compiler flags and source list provided here. |

Enable C99 in Keil or use `-std=c99` in GCC. Start with strict floating-point behavior and disable contraction where required by the package. Avoid fast math for reference comparisons. Check the target's math library, linker map, startup code, FPU enablement and task context handling. To link several models, use unique `--prefix` values and separate include paths for the generated headers.

`auto` selects kernels **at compile time**. Build for the processor that will run the binary. For host verification of an INT8 operator graph, enable `-mavx2` only on a compatible host. Use `-DNN_GRAPH_USE_AVX2=0` to turn off the graph's explicit AVX2 dot products for comparison. To support older x86 processors, also remove compiler options that enable AVX2, such as `-march=native` on an AVX2 build host. For Arm and RISC-V, use the cross-compiler options listed in the package.

<a id="portable-c99"></a>
### Use the same C99 source on different processors

Under **Quantize and export → Auto or select a processor**, choose **Portable C · Scalar** or add `--runtime-target portable` to the export command. Compile the same package in C99 mode for each processor. Choose **Auto · select at compile time** to let the library enable DSP or NEON kernels based on target compiler flags.

Keep your current package when upgrading. Export to a new directory using the same model, input contract and calibration data. Compare outputs on the same independent samples, then replace `model.c`, `model.h` and any bundled `runtime/` together. The input format, quantization settings and workspace API stay the same.

- For speed, try `-O3`. Scalar INT8 convolutions can share weights across adjacent windows. For long static 1×1 projections the converter may request blocks of 16 positions. It skips this request when you specify a stack budget.
- For small Flash budgets, build the same package with `-Os`. Compilers that define `__OPTIMIZE_SIZE__` select a compact single-column loop. Compare linked code and constants, then measure stack use. Loop expansion may outweigh the savings from smaller parameter tables.
- `portable` disables explicit ISA acceleration in the library. Set the target compiler flags to match the actual FPU, DSP and vector capabilities. Leave compiler-provided macros unchanged.

For a static INT8 channel multiply, one gate value may be reused across an entire plane. The optional `channel_gates.broadcast_input` field in `manifest.json` maps each multiply to its gate source. For example, a key of 11 and a value of 10 mean that node 11 reads its gates from node 10.

### Check dynamic INT8 pointwise convolution

Select dynamic INT8 and a speed build. Choose automatic targeting, Cortex-M7 DSP or little-endian AArch64 NEON. No calibration samples or manual weight packing are required. With automatic targeting, use the compiler flags for the actual instruction set. If the M7 project does not identify the core, define `NN_GRAPH_M_CORE=7` for `model.c` and enable DSP support in the compiler.

In `manifest.json`, look for `dynamic_pointwise`. The lists `m7_pair` and `a64_panels` identify candidate nodes. The `planned_groups` entry estimates group counts for the retained channels on the first pass. For example, `{"4": 2, "3": 1}` covers 11 channels in two groups of four and one group of three. See `q28.dynamic_buffers` for the channels that require recomputation. The final path depends on the build, arithmetic bounds and available space. When the section is absent, the standard kernels apply.

Zero `workspace_extra_bytes` means the kernels reuse planned space. Do not allocate `dynamic_neon.quad_panel_bytes` a second time. The call stack and linked size may grow. To exclude these specializations, set an explicit stack or Flash budget before export. Check the stack high-water mark with the production compiler flags. See the [workspace derivation](algorithms.md#dynamic-pointwise).

**How can I reduce input rearrangement on AArch64?** Check `dynamic_neon.input_reuse` in the dynamic INT8 export's `manifest.json`. When possible, the producer writes codes in the order the next 1×1 convolution needs. Other eligible layers may pack their inputs on the consumer side. The two switches are independent.

| Manifest field | Deployment behavior | Disable separately |
|---|---|---|
| `direct_layouts` | The encoder interleaves adjacent channels. `channel_block` gives the group size, 2 or 4. `in_place` uses their original slots. `contiguous` borrows free space in the existing arena. `tail_bytes` stay in planar order. | `-DNN_GRAPH_USE_DIRECT_LAYOUT=0` |
| `candidates` | The consumer packs inputs into unused output space. Only this path uses `enabled_by_default`. `repeated_interleave_bytes` estimates the amount of repeated rearrangement avoided. | `-DNN_GRAPH_USE_INPUT_PANEL=0` |

Keep the same public input, output and workspace. The `borrowed_bytes` are already included in the arena. Compiler flags and the target ISA determine which candidates run. If code or stack space is tight, disable direct writes for `model.c` first. Keep other flags fixed and compare scores, latency, linked size and stack usage on the same inputs. Set both switches to zero to disable both paths. No action is needed if these fields are absent.

**How do I check Cortex-M7 projection layouts?** In `manifest.json`, `dynamic_m7.transpose_offsets_bytes` lists reserved transpose locations by consumer node. If the consumer also appears in `m7_direct_layout.edges`, a gate can write the channels for each position directly into the projection panel. `offset_bytes` is relative to `arena`. The workspace already includes `panel_bytes`. The two backends can reuse the same addresses. To isolate the effect of direct writes, compile `model.c` with `-DNN_GRAPH_USE_M7_FEED=0`. The consumer can still transpose its input and use DSP instructions. Compare scores, linked size, and stack usage on the same inputs.

<a id="arm-static"></a>
### Check the Arm paths for a static INT8 graph

1. Select INT8 and static activation quantization. Supply representative calibration inputs and reserve separate samples for verification. Keep the input type, scale and zero point unchanged when comparing two builds.
2. In `manifest.json`, `arm_convolutions.candidates` maps node IDs to candidate kernels. Bundles with Arm specialization also keep `arm_channel_gates` for existing deployment scripts.
3. Build the exported package with the target compiler. The instruction set, build options and arithmetic bounds determine which candidates run. For a controlled comparison, rebuild the same `model.c` with `-DNN_GRAPH_SPECIALIZE=0`. This switch leaves basic DSP and NEON kernels available.
4. Compare every output score, total latency, linked size and stack high-water mark with identical data, clock and cache settings. The workspace excludes the call stack. For a smaller footprint, specify a stack budget or prioritize Flash at export. See the [selection criteria](algorithms.md#static-arm-conv).

**For byte-for-byte reproduction**, archive the entire export directory. If you calibrate again, keep the sample order, preprocessing, PyTorch version, device and thread settings fixed. Parallel floating-point reductions can change the integer multipliers. With MKL, set `MKL_NUM_THREADS` and `OMP_NUM_THREADS` to the same positive integer before starting the app or CLI. Record any explicit thread settings in code as well. Compare the SHA-256 of `model.c` and per-sample outputs across machines. The same accuracy can hide changes in individual predictions.

<a id="arm-targets"></a>
### Arm CPU, integer backend and floating-point ABI

Choose **Auto or select a processor** in the export pane.

| What you know | Action | Output |
|---|---|---|
| Your build already supplies architecture flags | Keep **Auto · select at compile time** (`auto`) | The converter checks shapes. The target compiler enables compatible kernels. Recompile the same C package for each processor. The desktop CPU and USB devices do not determine this choice. |
| You know the target core | Select it and check the integer, FPU and ABI options | The package records target-specific hints and build flags. Match these to the actual hardware and libraries. |
| You can time a dynamic INT8 graph on Arm | Export with `auto`, then choose **Tune on Arm measurements…** | Generate trials, time them on the device and import the evidence. Link the selected `model.o` with its matching header. Studio does not program the board. |

For graphs, inspect `backend_schedule` in `manifest.json`. The Arm scheduling command reports `compiled_dispatch` in `schedule.json`. It includes the backend, M-series hint and compile-time gates. A layer may still use another path because of shape, memory or tail constraints.

For Cortex-M4 and M7, the graph uses an explicit `NN_GRAPH_M_CORE` (4, 7 or generic 0) before a CMSIS `__CORTEX_M` visible to `model.c`. Without either hint, an Armv7E-M build with DSP and double-precision support can use M7 scheduling unless optimizing for size. Single-precision M4 and M7 builds can have identical feature macros. Generic DSP remains available in that case. A hint never grants instructions outside the target ISA.

- On Cortex-M4, M7 and M33, DSP and the FPU are separate settings. A scalar integer backend can still use hardware floating point. Check single versus double precision on M7.
  To benchmark [dynamic INT8 convolution and requantization on M4](algorithms.md#m4-dynamic), export an INT8 graph for Cortex-M4 with DSP. Build `model.c` with Arm GCC 8 or later and the project's floating-point ABI. Rebuild with `-DNN_GRAPH_M4_DYNAMIC=0` for a baseline that keeps other DSP kernels. Use identical inputs, clock, memory placement and optimization level. Both `--optimize flash` and `-Os` already disable this optimization.
- On Cortex-A7 and A9, check NEON and floating-point support. Cortex-A35 and A53 profiles target AArch64.
  For INT8 graphs, the converter selects [NEON kernels](algorithms.md#neon-kernels) from the layer shapes and the compiler checks the target instruction set. To compare on the same device, rebuild `model.c` with `-DNN_GRAPH_NEON_TUNE=0`. This keeps basic NEON while disabling the extra scheduling for requantization, convolution and dense layers. `--optimize flash` and `-Os` already disable this scheduling.

  If the manifest contains `neon_pointwise`, eligible static INT8 pointwise layers can reduce three products at a time on little-endian AArch64 NEON. The converter checks the final weights against the full signed byte input range. Rebuild with `-DNN_GRAPH_NEON_TRIPLES=0` to compare speed and size with just this feature disabled. Weights, quantization scales and output values stay the same.
  On little-endian AArch64, eligible static INT8 stride-two 3×3 convolutions reuse a 288-byte input panel across output channels. Eligible 3×3 and 5×5 depthwise layers use a 400-byte tile. These are local stack arrays. Check the full call chain and the target stack high-water mark separately from the workspace size. Rebuild with `-DNN_GRAPH_NEON_TUNE=0` if the extra stack use is unsuitable.
  Only build with `+dotprod` if every target CPU supports that extension. `-DNN_GRAPH_USE_DOTPROD=0` disables explicit dot products in the graph. Apply `-DNN_USE_DOTPROD=0` to all sources to cover the bundled runtime as well. Compiler auto-vectorization still follows the target flags.
- `hard` and `softfp` can both use hardware floating-point instructions. The calling conventions differ. `soft` uses software floating point. Match all linked objects and libraries to the project ABI.

For example, request scalar integer kernels and a single-precision FPU using the hard-float ABI:

```sh
python ai_baseon_c/tools/convert_model.py model.pth --runtime-target cortex-m4 --arm-backend scalar --arm-fpu single --arm-float-abi hard --plan
```

<a id="riscv"></a>
### RISC-V

Match the ISA, ABI and runtime state to the chip. RV32IMC and RV32IMAC profiles use software floating point. RV32IMAFC can use a single-precision FPU. Use Nuclei Xxldsp only on compatible RV32 implementations. Zve32x and RV64GCV require vector support and enabled vector state. Confirm the exact flags in the generated package and the toolchain's supported ISA strings.

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/rv32 --runtime-target rv32imc --ram-budget-bytes 32768
```

<a id="deployment-budget"></a>
### Enforce memory limits

With `--optimize speed`, eligible dynamic INT8 pointwise kernels reuse existing sums to process multiple output channels. A parameter array cap still permits this path. An explicit stack reservation must be at least 8,192 B. A device Flash limit keeps the conservative path. Check the linked size and stack high-water mark even when the workspace is unchanged.

Choose **Model limits** for the amount left for inference alone. Choose **From device capacity** for total available RAM or Flash. Enter KiB in Studio and bytes on the command line or through MCP. Leave an unknown device capacity blank.

```sh
python ai_baseon_c/tools/convert_model.py model.pth --plan --device-ram-bytes 65536 --device-flash-bytes 262144 --reserved-ram-bytes 8192 --reserved-flash-bytes 32768 --stack-bytes 2048
```

The planner subtracts reserved space, the total stack allowance and additional float I/O buffers before selecting kernels. If a model-only limit is also given, the tighter constraint wins. Keep the same options for export. Inspect `resources` in the plan or manifest.

For dynamic INT8 with a RAM limit, inspect `q28.dynamic_buffers` in `manifest.json`. A `sum_storage_bits` value of 16 or 24 means the exporter proved a lossless range for pooled sums. The MACs still use INT32. Compare `recomputed_channels`, `extra_macs` and workspace at equal budgets. The base plan gives a conservative replay count. Actual work depends on the input. Two optional records explain how the runtime uses the existing buffer without extra calibration.

- `adaptive_rows` counts channels. A record holds one pooled row or one spatial plane. `plane_scan` indicates that a complete plane is scanned before compression. `retained_channels` is the guaranteed count. `max_retained` and `max_replay` bound the retained and recomputed channels respectively. `narrow_bytes` and `wide_bytes` give the record sizes.
- `adaptive_matrix` counts dot products for a constant-weight projection. The prefix may end partway through a row. `capacity_bytes` is borrowed from the output, so `accumulator_bytes` may be zero. `min_retained` and `max_retained` bound the number of values saved. Each dot product has `terms` inputs.

Check program and stack size separately. The codec cost in `q28.planning` is an estimate in MAC equivalents. Leave the RAM limit unset when memory is ample.

Some SiLU and Hardswish layers reuse consumed scratch space for a 256-byte lookup table. Each table uses the current activation scale. Check linked code size and stack usage separately, even when workspace size stays the same.

Look for `post_gate_table` on a SiLU layer in `q28.dynamic_buffers`. Eligible Cortex-M7 DSP and AArch64 NEON builds use compact integer thresholds. Compile `model.c` with `-DAI4C_COMPACT_SILU=0` for full thresholds or `=1` to try compact thresholds on another binary32 target. Keep the separate interpolation option `AI4C_APPROX_SILU` off for exact code comparisons.

- Known RAM equals all aligned workspaces, persistent states, float input and output arrays, application reserves and the stack allowance, minus I/O already included in application reserves. Each concurrent instance owns its buffers. Counts are totals across instances. The default float API uses four bytes per element even with INT8 weights.
- Use `--reuse-input` or `--reuse-output` only for application buffers already counted in reserved RAM. Input, output and workspace still require disjoint storage. An unspecified stack allowance leaves peak stack use unknown.
- Known Flash includes shared parameters once and the application reserve. `within_known_limits` only applies to declared limits and known costs. For `exceeded`, inspect `ram_shortfall_bytes` and `flash_shortfall_bytes` for this candidate. Changing a limit can change the selected candidate. Confirm final code size, alignment and stack usage in the firmware.

#### Model-only limits

- **Flash budget** covers model arrays. Reserve space for executable code, libraries, read-only application data and alignment separately.
- **RAM budget** covers the configured contexts. For `--usage stream`, include persistent state. Use `--instances` for concurrent contexts. They may share read-only constants. Reserve the input, output, stacks, interrupts and other tasks separately.
- **Contiguity** matters. A workspace must fit in one available region. If memory is fragmented, optionally supply sizes using repeated `--ram-region`. The planner does not concatenate separate banks into one buffer.

For dynamic INT8, the converter checks whether adjacent convolutions can share storage for partial sums and final codes. The export manifest lists tiled pairs under `dynamic_pipeline.channel_pairs`. If present, `head_gap_bytes` reports a temporary loan to the first layer. Both are already reflected in the workspace size. Do not subtract them again. Compare runtime stack usage and linked firmware size separately. The original scale boundaries still apply.
- Confirm `deployment_budget` and target `sizeof` checks, then examine the linked ELF or map file. The compiler's actual alignment and the firmware's stack use matter.

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/limited --precision int8 --flash-budget-bytes 262144 --ram-budget-bytes 65536
python ai_baseon_c/tools/convert_model.py stream.pth --plan --usage stream --instances 2 --ram-region 65536 --ram-region 65536
```

<a id="joint-plan"></a>
<a id="arm-schedule"></a>
### Compare schedules on Arm

Use **Tools → Plan RAM and Flash** for a dynamic INT8 graph with automatic target selection and integer requantization. It needs at least one eligible convolution or linear projection with an intermediate integer output. Enter available capacities. The planner evaluates contiguous workspaces, recomputation and kernel choices. For an existing export, use **Tools → Compile and schedule for Arm**. Static INT8 scheduling applies to convolution graphs.

Set `--core` to `m4` or `m7` for Thumb DSP with hard-float FPv4-SP or FPv5-D16 respectively. Use `a7` or `a9` for Arm state with NEON and hard-float AArch32. These four profiles use `arm-none-eabi-gcc`. Select `a35` or `a53` for AArch64 Advanced SIMD with `aarch64-none-elf-gcc`. Each requires its matching objdump in the same directory. Check your firmware ABI and actual extensions. Use `--compiler` to specify an installed compiler. Studio updates its suggested compiler when you change profiles and preserves a custom path.

```sh
python ai_baseon_c/tools/convert_model.py --joint model.pth --ram-bytes 24576 --flash-bytes 147456 --emit-trials --output-dir build/joint
```

<a id="prediction"></a>
#### Read the first recommendation

The converter first removes objects outside your limits and selects a layout with little recomputation or copying. It can then rank eligible kernels in that layout on the host. In `schedule.json`, `prediction.status` is `predicted` for a change, `retained` for insufficient evidence to switch, or `fallback` for an uncalibrated case. A candidate's `relative_cycles` of 0.95 predicts about 5% fewer cycles than the baseline. Use `--joint ... --no-prediction` for the baseline. Importing valid timings bypasses prediction.

The calibrated profiles are Cortex-M7 with Arm GCC 14.3.1 and Cortex-A35 AArch64 with Arm GCC 11.2.0, both at `-O3`. The model covers single-sample dynamic INT8 chains of two to four Linear layers with ReLU between them, five outputs and no recomputation, subject to [shape limits](algorithms.md#arm-predictor). Other targets and graphs retain the existing rules. Clock, cache and memory placement can change the ranking.

Read `schedule.json`. An unmeasured selection is provisional. Link one object at a time with the header for its layout. Copy `timings.template.json` to `timings.json` and enter measured cycles from at least five identical, ordered inputs per candidate. Keep clocks, compiler, memory placement and timing boundaries constant. Check the outputs against the same host C reference and retain the required integrity fields. Use the same options for the measured selection.

```sh
python ai_baseon_c/tools/convert_model.py --joint model.pth --ram-bytes 24576 --flash-bytes 147456 --timings build/joint/timings.json --output-dir build/selected
```

For an existing package, `python ai_baseon_c/tools/convert_model.py --schedule build/network --core m4 --output-dir build/trial --emit-trials` generates eligible trials. Studio does not program a board automatically. Verify the selected firmware again after linking. The default `--goal auto` applies the same prediction rules. When the original kernel exceeds the limits, it uses the feasible object with the smallest load size. Use `--goal default` to require the original kernel.

In `schedule.json`, inspect `hardware.dense_layers` for the default number of simultaneous outputs and the input block size. Joint planning records this separately for each layout. Candidate switches can change these defaults. For a fixed export, add `--mix-layers` to both runs to compare individual projection changes. Convolution window overrides use the M4 and M7 DSP profiles. Turning off layer comparisons still allows whole-model alternatives.

Once you supply valid timings, joint planning selects the fastest eligible median by default. The option `--latency-slack-pct 3` lets the planner minimize Flash and then RAM among candidates whose median and p95 are both at most 103% of the fastest candidate's corresponding values. The allowed range is 0–5. Compare `measurement.fastest` and `selected` and confirm the result on independent inputs.

<a id="measured-kernels"></a>
#### Choose a whole-graph kernel from board measurements

In **Tune on Arm measurements…**, use the same auto package, compiler, core and budgets for both steps, with separate output directories. Check `flags.rsp` against your hardware and ABI. Presets cover Cortex-M4, M7, A7, A9, A35 and A53. For other combinations, compile the C package with your project flags and measure it in your own build.

Packing and reduction can outweigh parallel arithmetic on small layers. Use `--compare-kernels` on a bundled, auto-target dynamic INT8 graph with integer rescaling. Choose `O2` or `O3`. Studio enables layer comparisons by default in measured mode. Pass `--mix-layers` to both steps below for the same search. Omit it from both to compare only global switches and reduce build and test time. Replace `m7` with `a35` for an AArch64 Cortex-A35. If needed, pass the same `--compiler` path to both commands.

```sh
python ai_baseon_c/tools/convert_model.py --schedule build/net --core m7 --compare-kernels --mix-layers --emit-trials --output-dir build/trials
python ai_baseon_c/tools/convert_model.py --schedule build/net --core m7 --compare-kernels --mix-layers --timings build/trials/timings.json --output-dir build/chosen
```

1. Run the first command. Without timings, `auto` keeps the default in this mode. Link each distinct trial object separately. On M4, M7, A35 and A53, `scalar` restricts the instruction set and disables automatic vectorization while retaining the floating-point ABI. `portable` allows compiler vectorization. `separate` splits only optional pipelines. `planar` disables applicable input panels or direct feeds. `panel` tests interleaved packing when the default retains planar input. The template lists the available alternatives.
2. Copy `timings.template.json` to `timings.json`. Keep the `ai4c_arm_reloads_v1` format and compilation identities. Fix the clock, memory placement, compiler and ordered inputs. Reload candidates once in forward order and once in reverse. Set `cores` and fill `loads[reload][core]` with an independent capture containing its raw `sha256`, measured `stack_bytes` and `cycles`. Set `clock_hz` to the CPU frequency. For a peripheral timer, set `counter_hz` to the number of ticks per second. A missing or null value means one tick per CPU cycle. Enter raw ticks in `cycles`, using the same counter throughout. Each row contains three timed calls on one frame after warm-up. Provide at least five frame medians across both loads per candidate and use a diverse input set.
3. Record `image_bytes` as separately linked model `text+data` including parameters. Supply ELF, input and output hashes. Check every output byte against host C, verify repeatability and guard bytes, and confirm that cycle counts did not wrap. The collector is responsible for matching hashes to raw data. Optional `limits` cap linked bytes, observed stack or workspace plus stack. Leave unused fields `null` and reserve extra space for interrupts, callers and I/O.
4. Run the second command. Inspect `measurement.shortlist` and `selected` in `schedule.json`. A feasible default is replaced only if all per-load and per-core means beat its best mean, the average falls by more than 1%, the median falls by at least 2%, p95 rises by at most 1% and at least 60% of paired observations improve. If the default exceeds the measured limits, selection is restricted to feasible objects. Link `build/chosen/model.o` with the matching header and recheck on separate inputs. Remeasure after changing clocks, toolchain or memory layout.

**Why keep the default?** In `measurement.candidates`, check `rejected_by`. Resource fields and `compile_budget` report size or stack constraints. `load_order` means the alternative did not consistently beat the reference across loads and cores. `mean`, `median`, `p95` and `paired_wins` identify missed speed or consistency thresholds. Multiple plans can pass, in which case the fastest mean wins with p95 and resources as tie-breakers.

**Read the layer plan** by finding `selected` in `schedule.json` and looking up its entry in `candidates`. Each `layer_overrides` item names a graph node by zero-based `index` and an eligible `kernel`. Similar nodes can share a switch. Runtime capacity checks still apply.

| Case | Options to compare |
|---|---|
| Short 1×1 projections | `shortc` uses fixed-length C loops. `shortvec` also tests a NEON reduction on AArch64 |
| Input layout | On M7, `block` transposes four positions at a time and `direct` skips selected transposes. AArch64 `reuse` checks whether enough output groups can share the packed input |
| Dense 3×3 with FP32 output | `patch` reuses one neighborhood across outputs. `patchlite` bounds the copy, `shared` limits GCC cloning, and `localc` changes only the patch dot product. Check measured stack use and linked size |
| Producer and consumer | `partial` splits selected pipelines only where a full buffer exists. `joint` tests interactions |

The tool deduplicates identical objects. If a plan is missing, check the export version, node shapes and budgets. A different graph or switch set requires fresh timing records. Full-model timings decide which object ships.

<a id="c-api"></a>
## 9. Call the model from C

The default prefix is `ai_model`. Initialize one workspace per concurrent caller. Call `predict` once per input after a successful initialization. The following example uses static storage for a single serial caller.

```c
#include "model.h"

static ai_model_workspace_t workspace;

/** @brief Initialize once. Zero means the workspace is ready. */
int32_t init_inference(void)
{
    return ai_model_init(&workspace, sizeof(workspace));
}

/** @brief Run the default path on one preprocessed, contiguous input. */
int32_t predict(const float *input, size_t input_count, float *output, size_t output_capacity)
{
    return ai_model_run(input, input_count, output, output_capacity, &workspace);
}
```

Pass **bytes** to `ai_model_init`. Pass **elements** to inference functions. Use exactly `AI_MODEL_INPUT_ELEMENTS` for the input and at least `AI_MODEL_OUTPUT_ELEMENTS` for output capacity. The generated RGB example has 1,152 input elements and four output elements. Read outputs only on success. Keep input, output and workspace separate. When using a memory pool, call `ai_model_workspace_size()` and `ai_model_workspace_alignment()`. Both values are in bytes.

| Entry point | Input | Availability and behavior |
|---|---|---|
| `ai_model_run` | `const float *` | All packages. Uses the selected precision in a single-path build. **Defaults to FP32 in a dual-path build.** |
| `ai_model_run_fp32` | `const float *` | `fp32` or `both`. Explicit reference path. |
| `ai_model_run_quantized` | `const float *` | `int8`, `int16` or `both`. Explicit quantized path with floating-point input. |
| `ai_model_run_int8` | `const uint8_t *` | Quantized packages. Accepts unsigned input bytes. The selected internal precision still applies. |

The byte input uses $x=(q-z)s$. Defaults are `--input-scale` of $1/255$ and `--input-zero-point` of 0, representing $[0,1]$. Use the real training convention. The value 255 does not necessarily occur in each sample. Avoid stretching a frame just to fill the byte range. For signed floating-point inputs to a general graph, prefer `ai_model_run_quantized`. Built-in time-series classifiers can encode floats through the byte interface and clip values outside its range.

To trace a call, start at the default entry near the end of `model.c`. In a general graph, the node numbers match `manifest.json`. Each execution block identifies its output type, shape and byte offset from the start of `workspace->arena`. Inspect the result before a later node reuses the same storage. See the [execution walkthrough in Chinese](../CONTRIBUTING.md#runtime-flow).

<a id="recurrent-projection"></a>
### Recurrent input and feedback projections

In **Memory and operators**, select the projection strategy and **Recurrent projections and state** when available. By default the planner considers input shape, activation traffic and memory limits.

- `--recurrent-block 1` uses less temporary storage. `--recurrent-block 2` can read one weight row for two available input steps. Each step retains its own scale. Hidden-state updates remain sequential. An odd final step runs alone.
- `--recurrent-policy dynamic` is the default. It scales the input and hidden vectors independently per step.
- `--recurrent-policy mixed` temporarily encodes feedback as INT16 while keeping INT8 weights. Check long sequences and allow additional workspace. Hidden width must not exceed 512.
- `--recurrent-policy bounded` uses a fixed hidden scale of $1/127$ for bounded tanh RNN, GRU or standard LSTM states. Avoid this policy for ReLU RNNs.

Check `memory.recurrent` in the plan and `recurrent` in the manifest for block size and estimated weight reads. The estimates exclude cache effects. In GRU, the reset gate multiplies the projected hidden contribution including its bias. In LSTM, both the hidden and cell states matter.

<a id="fixed-gates"></a>
### Gate functions

**Recurrent gate functions** selects the implementation of Sigmoid and Tanh. The automatic policy can share a 516-byte integer lookup table across eligible INT8 layers. With a tight constant budget, a size-focused plan or manual scheduling, the planner can use floating point. Use `--fixed-gates` to request the table or `--no-fixed-gates` to select floating-point gates. The table's fractional precision is independent of feed-forward requantization. Hidden and cell states stay FP32. Evaluate long sequences because errors feed into later steps.

<a id="streaming"></a>
### Preserve state across blocks

Ordinary inference starts from zero state on every call. Look for `AI_MODEL_STREAM_FEATURES` in `model.h` and `streaming` in the manifest. A stream is supported when one unidirectional recurrent module consumes the model input directly and no other branch rereads that input. That module may have multiple layers. A bidirectional model needs future data.

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/stream --precision int8 --usage stream --fixed-gates
```

For a quantized stream, reset once per independent sequence. Submit nonoverlapping blocks in time order. The stream context includes workspace and state. Use `ai_model_stream_size()` or `streaming.total_bytes` per stream.

```c
#include "model.h"

static ai_model_stream_t stream;

/** @brief Start a new independent sequence. */
int32_t start_sequence(void)
{
    return ai_model_stream_reset(&stream, sizeof(stream));
}

/** @brief Append a block to the current sequence. */
int32_t push_block(const float *features, size_t elements, float *scores, size_t capacity)
{
    return ai_model_stream_run_quantized(features, elements, scores, capacity, &stream);
}
```

<a id="stream-data"></a>
### Prepare a streaming check

Use one row per input block in an NPZ file. Keep blocks from the same sequence together. `stream_start` has one 0 or 1 per block. The first entry and each new sequence start use 1. For supported short blocks, pad the row on the right and supply the valid length in `stream_steps`. Check `streaming.min_steps` and `max_steps`. A head that reads earlier time positions may require a full block.

For a model accepting up to eight steps with eight features each, the following example sends 11 steps from `first` and eight from `second`.

```python
import numpy as np

blocks = np.zeros((3, 8, 8), dtype=np.float32)
blocks[0] = first[:8]
blocks[1, :3] = first[8:11]
blocks[2] = second[:8]
np.savez("eval_stream.npz", inputs=blocks.reshape(3, -1),
         stream_start=[1, 0, 1], stream_steps=[8, 3, 8])
```

Generate optional reference outputs with the same resets and valid lengths. To tune feedback, use a separate training file with at least 16 blocks from at least four sequences. Set `--calibration-samples` high enough to include the whole file. Compare early and late blocks. Do not replay overlapping windows into a persistent state.

<a id="matrix-sensitivity"></a>
<a id="device-profile"></a>
### Test mixed precision and measured costs

For supported single-output recurrent graphs, start from the dynamic policy. Under **Tune with training data**, select the automatic search or disable it and choose **Mixed precision per matrix**. The host compiles candidate C paths. Eligible input, feedback and linear projections can use temporary INT16 encodings. Check both workspace and error on long sequences.

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/mixed --precision int8 --usage stream --fixed-gates --calibration-method sensitivity --calibration-data train_stream.npz --calibration-samples 10000 --verify-data eval_stream.npz
```

For device-aware selection, enable **Use target measurements → Export benchmark.zip first** or add `--profile-candidates` to an eligible search. Build each candidate separately and fill in `profile.json` with the device and build, clock frequency, P95 cycles, firmware bytes and stack high-water mark. Keep candidate IDs and signatures. Repeat with identical model, samples and settings, disable the first checkbox and supply the measured JSON via `--device-profile` or the file chooser. This profile compares quantization candidates. The `timings.json` file in [Arm scheduling](#arm-schedule) compares compiled schedules.

<a id="validation"></a>
## 10. Verify the result and troubleshoot

<a id="host-check"></a>
### Build a repeatable acceptance test

Open **Input and output contract** in Studio or pass `--io-contract io.json` on export. Use a UTF-8 JSON object up to 64 KiB. For example, a grayscale binary classifier can declare the following fields.

```json
{"layout":"NCHW","channels":["gray"],"unit":"gray level","mean":[0],"std":[255],"labels":["horizontal","vertical"],"state_reset":"each_call"}
```

Omit unknown fields. Layouts include `NC`, `NT`, `NCL`, `NLC`, `NTC`, `TNC`, `NCT`, `NCHW`, `NHWC`, `NCTHW` and `NTHWC`. List channels in C-axis order and labels in zero-based output order. The caller applies `(raw − mean) / std` with equally sized lists of length one or the channel count. Use `each_call` for independent inputs and `stream_start` for streams. The exporter records these declarations in `io_contract` and checks dimensions. It cannot infer channel semantics or detect swapped axes of equal length. It does not add preprocessing.

Set maximum absolute error and minimum accuracy independently. Leave a field blank to measure without enforcing it. Read `acceptance.numerical` for error and reference, and `acceptance.task` for task quality. Missing labels cannot produce a classification pass. **Checks and errors** lists up to 20 errors with zero-based indices into `inputs`. Threshold failures block publication. The automation interfaces include the measured evidence in the failure response.

1. Match the preprocessing, input order and output semantics of the training model. Keep real, small, large, boundary and all-zero inputs.
2. Compare PyTorch with FP32 C on the same samples to isolate capture or layout issues.
3. Compare FP32 C with quantized C. In a `both` build call the explicit functions. Check maximum absolute error, RMSE and the metric for the task. Classification accuracy needs labels. Recall for class $c$ is $TP_c/(TP_c+FN_c)$. Macro recall weights each evaluated class equally.
4. Repeat with the final target compiler and firmware. Check workspace size, stack high-water mark, linked image, output differences, repeated calls, cold initialization and steady-state cycles. Use the same memory placement and inputs for timing comparisons.

In **Compress and validate**, **Compare FP32 outputs** compares the baseline and current candidate before quantization. Accuracy changes are shown in percentage points (pp). A drop from 90% to 70% is −20 pp. Run the separate C check below for quantization error.

With GCC on PATH, request a host check before publishing a package. The following thresholds are examples for a labeled classifier.

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/checked --precision int8 --verify-data eval.npz --verify-min-accuracy 0.90 --verify-protect 0
```

`--verify-max-abs` limits the largest output error against an explicit reference or, for a quantized path without a supplied reference, the FP32 C baseline. `--verify-min-accuracy` needs labels. Repeat `--verify-protect` to protect class recall. Include examples for every protected class. See `manifest.json → host_check` for entry points, metrics and the first lost or recovered predictions. Indices start at zero.

| Symptom | Check first |
|---|---|
| The import only lists tensors | Supply the factory and input. Check the model version and any shared key prefixes. |
| The wizard stops | Read the first failed stage. A later stage marked as skipped has not been verified. Check the Python environment and model factory before retrying. |
| A supported operator is rejected | Check the exact function, ranks, arguments, consumer of any indices, evaluation mode and [operator limits](#operators). |
| A graph has no integer connection | Inspect branch consumers, activations and pooling. Omit forced requantization for a baseline. Review the resulting manifest. |
| A deployment exceeds the budget | Check the largest contiguous block, stream count, tables and reserves. Try the RAM or constant-size goal and compare the new plan. |
| INT8 looks identical in speed to FP32 | Check the selected C entry point in a dual build, actual layer coverage, compiler flags and memory traffic. |
| Predictions change after several blocks | Compare sequence boundaries, valid step counts, reset rules and gate functions. Verify a full sequence in its original order. |
| Compilation or linking fails | Match the package source list, include paths, C99 mode, ABI, math library and unique model prefixes. Check for a duplicate `main`. |

<a id="operators"></a>
## Appendix. PyTorch operator checklist

This checklist covers PyTorch. For a single-file ONNX graph, use the [ONNX import steps](#onnx) and the [node and attribute table](operators.md#onnx). For the exact PyTorch signatures, see the [full reference](operators.md#pytorch). The command `python ai_baseon_c/tools/convert_model.py model.pth --plan --precision fp32` checks a supported checkpoint without writing a deployment package.

Here `nn` means `torch.nn` and `F` means `torch.nn.functional`. Capture checks the operations visible to Torch FX, including their arguments. Use finite FP32 tensors with one to four nonempty dimensions. A general graph may reuse a layer or branch. Loops with a fixed iteration count can be unrolled during capture. Tensor-dependent Python control flow cannot be captured this way.

A supported graph can use FP32 operators inside a quantized package. INT8 needs a quantizable projection or an eligible Abs or SiLU operation. INT16 needs a quantizable projection. Read the manifest for actual integer connections and fusions. See the [full function index in Chinese](operators.md) for additional aliases.

| Family | PyTorch forms | Key constraints |
|---|---|---|
| Convolution | `nn.Conv1d`, `nn.Conv2d`, `F.conv1d`, `F.conv2d`, `torch.conv1d`, `torch.conv2d` | NCL or NCHW. Fixed parameters. Groups divide input and output channels. For depthwise, groups equal input channels greater than one. Same padding requires unit stride. |
| Linear | `nn.Linear`, `F.linear` | Last dimension equals `in_features`. Fixed weights, optional bias. |
| Normalization | `nn.BatchNorm1d/2d`, `nn.InstanceNorm1d/2d`, `nn.LayerNorm`, `nn.GroupNorm` and corresponding `F.batch_norm`, `F.instance_norm`, `F.layer_norm`, `F.group_norm` | BatchNorm needs fixed running statistics. LayerNorm uses trailing dimensions. GroupNorm splits axis 1 into equal groups. |
| Inference identity | `nn.Identity`, `nn.Dropout`, `nn.Dropout1d`, `nn.Dropout2d` | Evaluation mode. Remove randomness and forward hooks. |
| Padding | `F.pad` and 1D/2D ZeroPad, ConstantPad, ReflectionPad, ReplicationPad and CircularPad modules | Fixed nonnegative sizes, last axis first. Each reflected side is shorter than its axis. Circular padding per side cannot exceed the axis length. |
| Pooling | 1D and 2D `nn.MaxPool`, `nn.AvgPool`, `nn.AdaptiveMaxPool` and `nn.AdaptiveAvgPool` families and their functional forms | Keep values only. If indices are returned, leave them unused. Fixed windows support stride and padding. Adaptive pooling uses a fixed output size. |
| Reductions | `torch.mean`, `sum`, `amax`, `amin` and tensor methods. `torch.max` or `min` with a single fixed axis | Use explicit dimensions and retain at least one output dimension. For max/min use only `.values` or item 0. |
| Resize | `nn.Upsample`, `F.interpolate`, `nn.UpsamplingNearest2d`, `nn.UpsamplingBilinear2d` | Specify either size or scale. Use nearest or nearest-exact for 1D/2D, linear for 1D, bilinear for 2D. Omit `align_corners` for nearest modes. Antialiasing is unsupported. |
| Activations | `nn.ReLU`, `ReLU6`, `LeakyReLU`, `Hardtanh`, `Sigmoid`, `Tanh`, `Hardsigmoid`, `Hardswish`, `SiLU`, `GELU`, `Softplus` and their supported functional forms | GELU accepts `none` and `tanh` approximations. Softplus needs a positive constant beta and finite threshold. |
| Magnitude and clipping | `abs(x)`, `torch.abs`, `torch.absolute`, `x.abs()`, `x.absolute()`, `torch.clamp`, `torch.clip` and tensor methods | Clipping needs at least one finite scalar bound. |
| Probabilities | `nn.Softmax`, `nn.Softmax2d`, `nn.LogSoftmax`, `F.softmax`, `F.log_softmax` | Specify the class axis where applicable. Avoid applying Softmax twice. |
| Arithmetic | `+`, `-`, unary minus, `*`, `torch.add`, `sub`, `subtract`, `neg`, `negative`, `mul`, `multiply` and tensor methods | Broadcasting aligns trailing dimensions. Use `alpha=1` for addition and subtraction. A per-channel 2D gate usually needs shape `[1,C,1,1]`. |
| Selection and joins | `torch.where(x >= 0, a, b)`, `torch.cat`, `concat`, `concatenate`, `stack` | For this selection pattern the three runtime tensors have equal shape and the comparison uses a finite scalar. Both branches execute. Stack needs equal shapes. Concatenation needs equal sizes outside the join axis. |
| Layout | `nn.Flatten`, `torch.flatten`, `reshape`, `squeeze`, `unsqueeze`, `transpose`, `swapaxes`, `swapdims`, `permute`, their tensor forms, `x.view`, `x.contiguous()` | Preserve element count when reshaping. At most one inferred dimension. A view must match the underlying layout. |
| Shapes and indexing | `x.shape`, `x.size`, `x.dim()`, `x.ndim`, `len(x)`, `torch.numel`, `x[:, -1, :]`, `x[..., ::2]` | Static dimensions, integer indices, positive slice steps and at most one ellipsis. Use `unsqueeze` for a new axis. Empty tensors, scalars and tensor masks are unsupported. |
| Recurrent | `nn.RNN` (tanh or ReLU), `nn.GRU`, `nn.LSTM` | Fixed sequences, optional bias, multiple layers and bidirectional inference. Omit explicit initial states. LSTM requires `proj_size=0`. For persistent state see [streaming](#streaming). |

Prefer out-of-place expressions for shared tensors, input tensors and views. Some in-place activations and arithmetic can be used on fresh, single-use intermediates. Keep `argmax`, index-dependent unpooling, general `torch.matmul`, transposed or 3D convolution, cell-by-cell recurrent modules and data-dependent Python branches outside the captured graph. If you change a model to make it exportable, compare its output with the trained model before quantization.
