"""Attach an existing PyTorch state_dict to its original forward graph for AI4C."""

import argparse
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

from model_converter import ConversionError, save_graph_checkpoint
from model_converter.graph_ir import _input_shape
from model_converter.graph_origin import ForwardPath
from model_converter.loaders import load_weights, tensor_state, unwrap_state
from model_studio.factories import inspect_source


_CHECKS = (
    ("输入样例", "检查输入形状、batch 和数值。样例须为单个有限的 float32 数组。"),
    ("读取权重", "检查权重文件和保存格式。若含多套权重，请在训练环境中明确选出一套。"),
    ("创建模型", "核对导入根目录、依赖和入口。入口必须无需参数并返回原模型。"),
    ("匹配权重", "核对模型版本和构造参数。名称、形状及数据类型均须与训练时一致。"),
    ("前向图与样例", "检查下方的节点或源码位置，核对输入布局、算子支持范围和输出类型。"),
)


@contextmanager
def _check(report: dict, index: int):
    """Record the earliest confirmed failure, leaving subsequent stages untested."""
    item = report["checks"][index]
    try:
        yield item
    except Exception as exc:
        item.update(status="failed", detail=str(exc)[:4000])
        report.update(title=item["name"] + "未通过", action=_CHECKS[index][1])
        if "control flow" in str(exc):
            report["action"] = "FX 不能判定依赖张量的 Python 分支。请检查 forward 中的条件判断。"
        elif "values/indices" in str(exc):
            report["action"] = "仅使用数值时可选取结果的第 0 项。若模型依赖索引，请保留原语义。"
        cause = exc
        while cause is not None:
            if getattr(cause, "source_location", None):
                item["location"] = cause.source_location
                break
            frames = [frame for frame in traceback.extract_tb(cause.__traceback__)
                      if frame.name == "forward" and Path(frame.filename).name != "graph_ir.py"]
            if frames:
                frame = frames[-1]
                item["location"] = f"{Path(frame.filename).name}:{frame.lineno}"
                break
            cause = cause.__cause__
        raise
    item["status"] = "passed"


def _example(input_shape, example_input):
    if (input_shape is None) == (example_input is None):
        raise ConversionError("Supply either an input shape or a representative FP32 .npy tensor")
    if example_input is None:
        return torch.zeros(1, dtype=torch.float32).expand(_input_shape(input_shape))
    try:
        values = np.load(example_input, allow_pickle=False, mmap_mode="r")
    except (OSError, ValueError) as exc:
        raise ConversionError(f"Unable to load example tensor: {exc}") from exc
    if isinstance(values, np.lib.npyio.NpzFile):
        values.close()
        raise ConversionError("Expected a single float32 .npy array, received an .npz archive")
    if not isinstance(values, np.ndarray) or values.dtype != np.float32:
        raise ConversionError("Expected a single float32 .npy array with the full batch shape")
    _input_shape(values.shape)
    example = torch.from_numpy(np.array(values, order="C", copy=True))
    if not torch.isfinite(example).all().item():
        raise ConversionError("The example must contain finite float32 values")
    return example


def _construct(factory, factory_file):
    module_name, sep, attribute = factory.partition(":")
    if not sep or not attribute.isidentifier() or not all(s.isidentifier() for s in module_name.split(".")):
        raise ConversionError("Specify an importable trusted training module and factory as module:callable")
    try:
        module = importlib.import_module(module_name)
        if factory_file is not None and Path(module.__file__).resolve() != factory_file.resolve():
            raise ConversionError("同名模块与选中的源码文件不一致，请核对导入根目录。")
        model = getattr(module, attribute)()
    except Exception as exc:
        raise ConversionError(f"Could not construct {factory} from the training environment: {exc}") from exc
    if not isinstance(model, torch.nn.Module):
        raise ConversionError(f"{factory} must return an nn.Module with the original architecture")
    return model


def _match(model, state, factory, item):
    """Summarize all mismatch categories before strict loading can cast a dtype."""
    expected = model.state_dict()
    state = unwrap_state(state, expected)
    missing = sorted(expected.keys() - state.keys())
    unexpected = sorted(state.keys() - expected.keys())
    shapes, types = [], []
    for key in sorted(state.keys() & expected.keys()):
        actual, wanted = state[key], expected[key]
        if actual.shape != wanted.shape:
            shapes.append(f"{key}: {list(actual.shape)} → {list(wanted.shape)}")
        if actual.dtype != wanted.dtype:
            types.append(f"{key}: {actual.dtype} → {wanted.dtype}")
    issues = []
    for label, entries in (("缺少", missing), ("多出", unexpected),
                           ("形状不同", shapes), ("类型不同", types)):
        if entries:
            issues.append({"kind": label, "count": len(entries),
                           "examples": [name[:256] for name in entries[:5]]})
    if issues:
        item["issues"] = issues
        summary = "，".join(f"{issue['kind']} {issue['count']}" for issue in issues)
        raise ConversionError(f"Checkpoint does not match {factory}: {summary}")
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ConversionError(f"Checkpoint does not match {factory}: {exc}") from exc
    item["detail"] = f"{len(state):,} 个张量的名称、形状和数据类型匹配，严格加载成功。"


def _source_review(factory: str):
    """Inspect the imported entry file only. Missing source is not a failure."""
    module = sys.modules.get(factory.partition(":")[0])
    filename = getattr(module, "__file__", None)
    if filename:
        try:
            # The loader can keep the import spelling in co_filename.
            path = Path(filename)
            return inspect_source(path), ForwardPath(path)
        except (OSError, ValueError, RuntimeError):
            pass
    return None, None


def prepare(checkpoint, factory, input_shape, output, example_input=None, *,
            report=None, factory_file=None, graph_json=None):
    """Instantiate a trusted factory, match its state and verify one fixed input."""
    checkpoint, output = Path(checkpoint), Path(output)
    if checkpoint.resolve() == output.resolve():
        raise ConversionError("Choose a different output path to preserve the original checkpoint")
    if example_input is not None and Path(example_input).resolve() == output.resolve():
        raise ConversionError("Choose a different output path to preserve the example tensor")
    review = report is not None
    if not review:
        report = {}
    else:
        report.clear()
    report.update(file=checkpoint.name, factory=factory, checks=[
        {"name": name, "status": "not_run", "detail": ""} for name, _ in _CHECKS])
    with _check(report, 0) as item:
        if graph_json is not None or (factory and factory.startswith("@vision:")):
            from model_converter.graph_recipe import read_recipe, vision_recipe

            recipe = (read_recipe(graph_json) if graph_json is not None
                      else vision_recipe(factory.split(":", 1)[1]))
            if input_shape is None and example_input is None:
                input_shape = recipe.get("input_shape")
        else:
            recipe = None
        example = _example(input_shape, example_input)
        item["detail"] = f"{'全零输入' if example_input is None else '真实样例'} · float32 {list(example.shape)}"
    with _check(report, 1) as item:
        try:
            raw = load_weights(checkpoint)
        except Exception as exc:
            raise ConversionError(f"Unable to load tensor checkpoint {checkpoint}: {exc}") from exc
        state = tensor_state(raw)
        del raw
        item["detail"] = f"读取到 {len(state):,} 个张量。"
    if recipe is not None:
        from model_converter.graph_ir import _save_graph
        from model_converter.graph_recipe import bind_recipe

        with _check(report, 2) as item:
            if graph_json is not None and graph_json.resolve() == output.resolve():
                raise ConversionError("Preserve the original graph description")
            if recipe.get("input_shape") != list(example.shape):
                raise ConversionError(f"Graph expects input_shape={recipe.get('input_shape')}")
            item["detail"] = "读取声明式计算图，不执行训练代码。"
        with _check(report, 3) as item:
            weights, metadata = bind_recipe(state if graph_json is not None else unwrap_state(state), recipe)
            item["detail"] = f"已匹配 {len(state)} 个张量。"
        with _check(report, 4) as item:
            destination = _save_graph(weights, metadata, output)
            item["detail"] = "图连接和张量形状已验证，未执行训练模型。请对比原模型输出。"
        report.update(title="已检查手动指定的计算图", action="请用独立样例核对原模型与 C 的输出。")
        return destination

    with _check(report, 2) as item:
        model = _construct(factory, factory_file)
        item["detail"] = f"{factory} → {type(model).__name__}"
    with _check(report, 3) as item:
        _match(model, state, factory, item)
        del state
    info, path = _source_review(factory) if review else (None, None)
    try:
        with _check(report, 4) as item:
            destination = save_graph_checkpoint(
                model.eval(), example, output, forward_path=path)
            item["detail"] = "已捕获计算图，原模型与 FX 的本条样例输出一致。"
    finally:
        if info is not None:
            report["path_checks"] = info.path_checks(
                path.filename, path.lines, path.complete, report["checks"][4])
            report["path_observed"] = path.complete
    report.update(title="已检查权重和计算图", action="导出后还需对比 PyTorch 与 C 的输出。")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    graph = parser.add_mutually_exclusive_group(required=True)
    graph.add_argument("--graph-json", type=Path, help="Data-only graph with named weight bindings")
    graph.add_argument("--vision-model", help="Explicit built-in TorchVision architecture, 1 3 224 224")
    graph.add_argument("--factory", help="Trusted importable training module:factory. "
                        "This executes the named factory. It must take no arguments and return your model.")
    parser.add_argument("--project-dir", type=Path, help="Optional trusted training project import directory")
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument("--input-shape", type=int, nargs="+", help="Check an all-zero sample of this fixed shape")
    sample.add_argument("--example-input", type=Path, help="Representative float32 .npy tensor including batch")
    parser.add_argument("--output", required=True, type=Path, help="Destination graph checkpoint")
    parser.add_argument("--compatibility-report", type=Path,
                        help="Write import checks to a new JSON file, including failed checks")
    parser.add_argument("--factory-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.vision_model:
        args.factory = "@vision:" + args.vision_model
    del args.vision_model
    report_path = args.compatibility_report
    del args.compatibility_report
    report = {}
    if report_path is not None and (report_path.suffix.lower() != ".json"
                                    or report_path.resolve() == args.output.resolve()
                                    or report_path.exists() or report_path.is_symlink()
                                    or not report_path.parent.is_dir()):
        print("Choose a new .json report file in an existing directory", file=sys.stderr)
        return 2
    project_dir = args.project_dir
    del args.project_dir
    previous_path = sys.path
    failure = None
    try:
        if project_dir is not None:
            if not project_dir.is_dir():
                raise ConversionError(f"Training project directory not found: {project_dir}")
            sys.path = [str(project_dir.resolve()), *previous_path]
        destination = prepare(**vars(args), report=report if report_path else None)
    except Exception as exc:
        failure = str(exc)
        if not report:
            report.update(file=args.checkpoint.name, factory=args.factory, title="导入设置无效",
                          action="请检查工程目录和文件路径。",
                          checks=[{"name": "导入设置", "status": "failed", "detail": failure}])
    finally:
        sys.path = previous_path

    if report_path is not None:
        try:
            with report_path.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2)
        except OSError as exc:
            print(f"cannot save compatibility report: {exc}", file=sys.stderr)
            return 2
    if failure is not None:
        print(f"graph preparation failed: {failure}", file=sys.stderr)
        return 2
    print(f"Saved deployment graph to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
