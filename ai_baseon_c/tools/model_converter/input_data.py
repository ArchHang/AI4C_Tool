"""Read local calibration and evaluation samples under shared memory and CPU limits."""

import ast
import csv
import io
import math
from pathlib import Path
import tokenize
import zipfile

import numpy as np

from .schema import ConversionError


MAX_DATA_BYTES = 512 * 1024 * 1024
MAX_INPUT_ELEMENTS = 64 * 1024 * 1024
MAX_SAMPLES = 100000
MAX_NUMPY_HEADER_BYTES = 10000
BATCH_SIZE = 32
# Evaluation admission limits, separate from converter/static-analysis limits.
# These guard local CPU execution; they are not measurements of process RSS.
MAX_CPU_WORKING_BYTES = 256 * 1024 * 1024
MAX_CPU_MODEL_BYTES = 256 * 1024 * 1024
CPU_WORKSPACE_FACTOR = 4
MAX_CPU_SEQUENCE_LENGTH = 8192
MAX_CPU_SAMPLE_MACS = 100000000
MAX_CPU_TOTAL_MACS = 2000000000


def _shape(spec):
    dimensions = spec.dimensions
    if spec.architecture == "graph":
        shape = tuple(dimensions["input_shape"])
        return shape[1:] if shape[0] == 1 and len(shape) > 1 else shape
    if spec.architecture == "cnn":
        return (dimensions["input_channels"], dimensions["input_length"])
    return (dimensions["seq_length"], dimensions["input_size"])


def _graph_cpu_cost(spec):
    """Conservative shape accounting, without allocating activations or a model."""
    dimensions = spec.dimensions
    inputs, classes = dimensions["input_elements"], dimensions["num_classes"]
    hidden = dimensions["hidden_size"]
    if spec.architecture == "cnn":
        # Include conv/BN/ReLU outputs, pool outputs and a full im2col buffer
        # for every block, even though many buffers do not coexist in eval.
        intermediates = sum(3 * outputs * width + outputs * pooled
                            + channels * kernel * width
                            for outputs, channels, kernel, width, pooled in dimensions["conv_shapes"])
        intermediates += hidden + classes
        macs = sum(outputs * channels * kernel * width
                   for outputs, channels, kernel, width, _ in dimensions["conv_shapes"])
        macs += hidden * dimensions["flatten_size"] + classes * hidden
        parameters = sum(outputs * channels * kernel + 5 * outputs
                         for outputs, channels, kernel, _, _ in dimensions["conv_shapes"])
        parameters += hidden * dimensions["flatten_size"] + hidden + classes * hidden + classes
        kernel_size = dimensions.get("eca_kernel_size", 0)
        if kernel_size:
            channels, _, _, _, width = dimensions["conv_shapes"][-1]
            intermediates += channels * (width + kernel_size + 3)
            # Attention also reduces C*T values and multiplies the gate at each position.
            macs += channels * (kernel_size + 2 * width)
            parameters += kernel_size
    else:
        sequence, width = dimensions["seq_length"], dimensions["input_size"]
        if sequence > MAX_CPU_SEQUENCE_LENGTH:
            raise ConversionError(f"CPU evaluation sequence length {sequence} exceeds "
                                  f"the limit {MAX_CPU_SEQUENCE_LENGTH}; static analysis remains available")
        gates = 4 if spec.architecture == "lstm" else 1
        # PyTorch returns the complete [batch, sequence, hidden] output.
        # Reserve another gate sequence plus hidden/cell scratch, then apply
        # a workspace factor for backend packing and temporary buffers.
        intermediates = sequence * hidden * (1 + gates) + hidden * (gates + 2) + classes
        macs = sequence * gates * hidden * (width + hidden) + classes * hidden
        parameters = gates * hidden * (width + hidden + 2) + classes * hidden + classes
    if macs > MAX_CPU_SAMPLE_MACS:
        raise ConversionError(f"CPU evaluation requires {macs} estimated dense MACs per sample "
                              f"for one graph; limit is {MAX_CPU_SAMPLE_MACS}; static analysis remains available")
    return {"working_bytes_per_sample": 4 * (2 * inputs + CPU_WORKSPACE_FACTOR * intermediates),
            "model_bytes": 4 * parameters, "macs_per_sample": macs}


def _evaluation_plan(*specs):
    costs = [_graph_cpu_cost(spec) for spec in specs]
    per_sample = sum(item["working_bytes_per_sample"] for item in costs)
    # Both models are resident during comparison. Account for two FP32 copies
    # while modules are initialized and weights are copied into them.
    model_bytes = 2 * sum(item["model_bytes"] for item in costs)
    if per_sample > MAX_CPU_WORKING_BYTES:
        raise ConversionError(f"CPU evaluation estimated local activation/workspace bytes per sample "
                              f"are {per_sample}; budget is {MAX_CPU_WORKING_BYTES}; "
                              "static analysis remains available")
    if model_bytes > MAX_CPU_MODEL_BYTES:
        raise ConversionError(f"CPU evaluation estimated FP32 model reconstruction bytes are {model_bytes}; "
                              f"budget is {MAX_CPU_MODEL_BYTES}; static analysis remains available")
    return {"batch_size": min(BATCH_SIZE, MAX_CPU_WORKING_BYTES // per_sample),
            "estimated_working_bytes_per_sample": per_sample,
            "estimated_model_reconstruction_bytes": model_bytes,
            "estimated_macs_per_sample": sum(item["macs_per_sample"] for item in costs),
            "working_bytes_limit": MAX_CPU_WORKING_BYTES, "model_bytes_limit": MAX_CPU_MODEL_BYTES,
            "total_macs_limit": MAX_CPU_TOTAL_MACS, "single_graph_macs_per_sample_limit": MAX_CPU_SAMPLE_MACS,
            "sequence_length_limit": MAX_CPU_SEQUENCE_LENGTH, "workspace_factor": CPU_WORKSPACE_FACTOR,
            "accounting": "Conservative FP32 shape estimate: input copies, CNN conv/BN/ReLU/pool and "
                          "im2col buffers, or full recurrent output/gate sequences and hidden/cell scratch; "
                          "intermediates use the workspace factor, and compared graphs are summed. "
                          "Model reconstruction has a separate two-copy estimate. This is an admission "
                          "budget, not measured or guaranteed peak process memory; excludes existing "
                          "sessions, dataset storage, Python and backend allocator overhead."}


def _check_evaluation_count(count, limit, plan):
    if plan is None:
        return
    selected = min(count, limit)
    macs = selected * plan["estimated_macs_per_sample"]
    if macs > MAX_CPU_TOTAL_MACS:
        raise ConversionError(f"CPU evaluation of {selected} samples requires {macs} estimated dense MACs; "
                              f"total budget is {MAX_CPU_TOTAL_MACS}; reduce max_samples")


def _capacity(count, elements):
    if count < 1:
        raise ConversionError("Evaluation dataset is empty")
    if count > MAX_SAMPLES or count * elements > MAX_INPUT_ELEMENTS:
        raise ConversionError(f"Dataset capacity exceeded: at most {MAX_SAMPLES} samples and "
                              f"{MAX_INPUT_ELEMENTS} input elements are supported")


def _labels(values, count, classes):
    if values is None:
        return None
    if (values.shape != (count,) or not np.issubdtype(values.dtype, np.integer)
            or np.issubdtype(values.dtype, np.bool_)):
        raise ConversionError("labels must be a one-dimensional integer array matching inputs")
    if np.any(values < 0) or np.any(values >= classes):
        raise ConversionError(f"labels must lie in [0, {classes - 1}]")
    return values.astype(np.int64, copy=False)


def _balanced_indices(labels, limit):
    """Equal class budgets with unused slots redistributed, spread across file order."""
    ids, sizes = np.unique(labels, return_counts=True)
    count = min(limit, len(labels))
    lo, hi = 0, count
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if np.minimum(sizes, mid).sum() <= count:
            lo = mid
        else:
            hi = mid - 1
    quotas = np.minimum(sizes, lo)
    spare = count - int(quotas.sum())
    quotas[np.flatnonzero(quotas < sizes)[:spare]] += 1
    groups = [np.flatnonzero(labels == cls)[np.linspace(0, size - 1, quota, dtype=int)]
              for cls, size, quota in zip(ids, sizes, quotas) if quota]
    return np.sort(np.concatenate(groups))


def _arrays(inputs, labels, spec, limit, plan=None, *, balanced=False):
    expected = _shape(spec)
    elements = spec.dimensions["input_elements"]
    if tuple(inputs.shape[1:]) not in ((elements,), expected):
        raise ConversionError(f"inputs must have shape [N, {elements}] or [N, {', '.join(map(str, expected))}]")
    _capacity(inputs.shape[0], elements)
    if inputs.nbytes > MAX_DATA_BYTES:
        raise ConversionError(f"Input array exceeds the {MAX_DATA_BYTES}-byte capacity")
    if inputs.dtype != np.uint8 and not np.issubdtype(inputs.dtype, np.floating):
        raise ConversionError("inputs must be uint8 quantized frames or floating preprocessed values")
    if np.issubdtype(inputs.dtype, np.floating):
        # Validate the complete dataset, even when inference uses a prefix.
        scan_batch = BATCH_SIZE if plan is None else plan["batch_size"]
        for begin in range(0, inputs.shape[0], scan_batch):
            values = inputs[begin:begin + scan_batch]
            if not np.all(np.isfinite(values)) or np.any(np.abs(values) > np.finfo(np.float32).max):
                raise ConversionError("inputs contain NaN/Inf or values outside finite float32 range")
    labels = _labels(labels, inputs.shape[0], spec.dimensions["num_classes"])
    count = min(inputs.shape[0], limit)
    # Copy once in C order before closing mappings/archives. Converting float
    # data to the model's FP32 type here also avoids retaining a second float64
    # dataset or making another whole-array copy when reshaping Fortran data.
    dtype = np.uint8 if inputs.dtype == np.uint8 else np.float32
    selected = (_balanced_indices(labels, count) if balanced and labels is not None and count < len(labels)
                else slice(0, count))
    return np.array(inputs[selected], dtype=dtype, copy=True, order="C").reshape(count, *expected), (
        None if labels is None else labels[selected].copy())


def _read_numpy_header(stream, size):
    """Read bounded NPY metadata using public NumPy APIs, without array allocation."""
    try:
        version = np.lib.format.read_magic(stream)
        if version not in ((1, 0), (2, 0), (3, 0)):
            raise ConversionError(f"Unsupported NPY format version: {version}")
        length_size = 2 if version == (1, 0) else 4
        length_bytes = stream.read(length_size)
        if len(length_bytes) != length_size:
            raise ConversionError("Truncated NPY header length")
        header_size = int.from_bytes(length_bytes, "little")
        # Check the advertised length before reading it. This also bounds reads
        # from compressed NPZ members, not just later NumPy array allocation.
        if header_size > MAX_NUMPY_HEADER_BYTES:
            raise ConversionError(f"NPY header exceeds the {MAX_NUMPY_HEADER_BYTES}-byte capacity")
        if stream.tell() + header_size > size:
            raise ConversionError("Truncated NPY header")
        header_bytes = stream.read(header_size)
        if len(header_bytes) != header_size:
            raise ConversionError("Truncated NPY header")
        if version in ((1, 0), (2, 0)):
            reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                      else np.lib.format.read_array_header_2_0)
            shape, fortran_order, dtype = reader(io.BytesIO(length_bytes + header_bytes),
                                                max_header_size=MAX_NUMPY_HEADER_BYTES)
        else:
            # NPY 3.0 uses UTF-8 instead of 1.0/2.0's latin1. NumPy exposes
            # public header readers for 1.0/2.0 only; parse the bounded literal
            # metadata for 3.0 without evaluating code or loading its payload.
            metadata = ast.literal_eval(header_bytes.decode("utf-8"))
            if not isinstance(metadata, dict) or set(metadata) != {"descr", "fortran_order", "shape"}:
                raise ConversionError("NPY header must contain descr, fortran_order and shape")
            shape = metadata["shape"]
            fortran_order = metadata["fortran_order"]
            dtype = np.lib.format.descr_to_dtype(metadata["descr"])
        if (not isinstance(shape, tuple)
                or any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in shape)):
            raise ConversionError("NPY header shape must be a tuple of nonnegative integers")
        if not isinstance(fortran_order, bool):
            raise ConversionError("NPY header fortran_order must be a boolean")
        return shape, dtype
    except ConversionError:
        raise
    except (ValueError, TypeError, SyntaxError, EOFError, OverflowError, RecursionError,
            tokenize.TokenError) as error:
        raise ConversionError(f"Invalid NPY header: {error}") from error


def _inspect_numpy_header(stream, size, spec, labels=False, count=None):
    """Reject huge or object NPY payloads before NumPy allocates the array."""
    shape, dtype = _read_numpy_header(stream, size)
    if dtype.hasobject:
        raise ConversionError("Object arrays are forbidden; pickle loading is disabled")
    if labels:
        if (shape != (count,) or not np.issubdtype(dtype, np.integer)
                or np.issubdtype(dtype, np.bool_)):
            raise ConversionError("labels must be a one-dimensional integer array matching inputs")
    else:
        expected = _shape(spec)
        elements = spec.dimensions["input_elements"]
        if shape[1:] not in ((elements,), expected):
            raise ConversionError(f"inputs header has incompatible shape {shape}")
        _capacity(shape[0], elements)
        if dtype != np.uint8 and not np.issubdtype(dtype, np.floating):
            raise ConversionError("inputs must be uint8 quantized frames or floating preprocessed values")
    elements = math.prod(shape)
    payload = elements * dtype.itemsize
    if payload > MAX_DATA_BYTES:
        raise ConversionError("NPY array header exceeds the configured byte capacity")
    if stream.tell() + payload != size:
        raise ConversionError("NPY array header and payload size do not match")
    return shape


def _numpy_data(path, spec, limit, plan=None, *, balanced=False):
    if path.stat().st_size > MAX_DATA_BYTES:
        raise ConversionError(f"Dataset file exceeds the {MAX_DATA_BYTES}-byte capacity")
    if path.suffix.lower() == ".npy":
        with path.open("rb") as stream:
            shape = _inspect_numpy_header(stream, path.stat().st_size, spec)
        _check_evaluation_count(shape[0], limit, plan)
        inputs = np.load(path, allow_pickle=False, mmap_mode="r")
        try:
            return _arrays(inputs, None, spec, limit, plan, balanced=balanced)
        finally:
            mapping = getattr(inputs, "_mmap", None)
            if mapping is not None:
                mapping.close()
    with zipfile.ZipFile(path) as archive:
        if sum(item.file_size for item in archive.infolist()) > MAX_DATA_BYTES:
            raise ConversionError("Decompressed npz dataset exceeds the configured capacity")
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ConversionError("npz dataset contains duplicate array names")
        if "inputs.npy" not in archive.namelist():
            raise ConversionError("npz dataset requires an inputs array (and optional labels)")
        member = archive.getinfo("inputs.npy")
        with archive.open(member) as stream:
            shape = _inspect_numpy_header(stream, member.file_size, spec)
        if "labels.npy" in archive.namelist():
            member = archive.getinfo("labels.npy")
            with archive.open(member) as stream:
                _inspect_numpy_header(stream, member.file_size, spec, labels=True, count=shape[0])
        _check_evaluation_count(shape[0], limit, plan)
    with np.load(path, allow_pickle=False) as archive:
        if "inputs" not in archive.files:
            raise ConversionError("npz dataset requires an inputs array (and optional labels)")
        return _arrays(archive["inputs"], archive["labels"] if "labels" in archive.files else None,
                       spec, limit, plan, balanced=balanced)


def _manifest_data(path, spec, limit, plan=None, *, balanced=False):
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ConversionError("Evaluation manifest exceeds the 16 MiB capacity")
    elements = spec.dimensions["input_elements"]
    classes = spec.dimensions["num_classes"]
    files = []
    total = 0
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"feat_bin", "label_id"}.issubset(reader.fieldnames):
            raise ConversionError("manifest.csv requires feat_bin and label_id columns")
        for line, row in enumerate(reader, 2):
            try:
                feature_text = row["feat_bin"]
                if not isinstance(feature_text, str) or not feature_text.strip():
                    raise ValueError("feat_bin must be a nonempty relative feature path")
                raw_path = Path(feature_text.replace("\\", "/"))
                if raw_path.is_absolute() or not str(raw_path) or str(raw_path) == ".":
                    raise ValueError("feat_bin must be a relative feature path")
                feature_path = (path.parent / raw_path).resolve()
                if not feature_path.is_relative_to(path.parent.resolve()):
                    raise ValueError("feat_bin must remain within the manifest directory")
                label = int(row["label_id"])
                if not 0 <= label < classes:
                    raise ValueError(f"label_id must lie in [0, {classes - 1}]")
                size = feature_path.stat().st_size
                if not feature_path.is_file() or size == 0 or size % elements:
                    raise ValueError(f"feat_bin size must be a positive multiple of {elements}: {feature_path}")
                frames = size // elements
                if row.get("frames", "") and int(row["frames"]) != frames:
                    raise ValueError("frames field does not match feat_bin size")
                total += frames
                _capacity(total, elements)
                files.append((feature_path, label, frames))
            except (OSError, TypeError, ValueError) as error:
                raise ConversionError(f"Invalid manifest row {line}: {error}") from error
    _capacity(total, elements)
    _check_evaluation_count(total, limit, plan)
    count = min(total, limit)
    inputs = np.empty((count, elements), np.uint8)
    labels = np.empty(count, np.int64)
    if balanced and count < total:
        all_labels = np.repeat([label for _,label,_ in files], [rows for _,_,rows in files])
        selected = _balanced_indices(all_labels, count)
        start = 0
        for feature_path, _, rows in files:
            begin, end = np.searchsorted(selected, (start, start + rows))
            if begin < end:
                if feature_path.stat().st_size != rows * elements:
                    raise ConversionError(f"Feature file changed while reading: {feature_path}")
                mapped = np.memmap(feature_path, mode="r", dtype=np.uint8, shape=(rows,elements))
                try:
                    inputs[begin:end] = mapped[selected[begin:end] - start]
                finally:
                    mapped._mmap.close()
            start += rows
        return inputs.reshape(count, *_shape(spec)), all_labels[selected]
    cursor = 0
    for feature_path, label, frames in files:
        take = min(frames, count - cursor)
        if take <= 0:
            break
        values = np.fromfile(feature_path, dtype=np.uint8, count=take * elements)
        if values.size != take * elements:
            raise ConversionError(f"Feature file changed while reading: {feature_path}")
        inputs[cursor:cursor + take] = values.reshape(take, elements)
        labels[cursor:cursor + take] = label
        cursor += take
    return inputs.reshape(count, *_shape(spec)), labels
