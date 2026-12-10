# Contributing

## Scope

AI4C Tool maintains a C inference library and a Python/Tk model-conversion
application. Read the [user guide](docs/guide.md),
[project layout](docs/project_layout.md), and [license notices](NOTICE.md)
before proposing a change. Source publication does not imply a new license grant
for unannotated components.

## Development

1. Create a branch from `main` and keep the change focused.
2. Use Python 3.10 or newer and the documented NumPy/PyTorch dependencies.
3. Run `python ai_baseon_c/tools/check_repository.py --build-system cmake`.
   Use `--require-gui` when a display and Tk are available.
4. For an operator, backend, quantization rule, or schema change, add an
   independent numerical reference or a regression that distinguishes the bug.
   Include relevant size, overflow, alignment, repeated-call, and boundary cases.
5. Explain the change, validation, compatibility impact, and any unverified
   platforms in the pull request.

Keep C code in `ai_baseon_c/src` and public headers in
`ai_baseon_c/include/ai_baseon_c`. Compatibility forwarding files are not a second
implementation. Preserve C11 portability, caller-owned workspaces, and the
documented floating-point and rounding contracts. Do not enable fast-math to
obtain a speed result that changes numerical semantics.

Changes to supported model graphs must update the schema parser, emitter,
analysis, compression dependencies, and conversion tests together. An unknown
state dictionary must not be presented as a supported inference graph.

Use the library's [formatting configuration](ai_baseon_c/.clang-format) for touched C code. Use four spaces, a
100-column limit, braces around control flow, and pointer stars next to the
declared name. Document buffer lengths, aliasing, ownership and status values
on public interfaces. Preserve existing ABI and member order when improving
older APIs. Keep ISA-specific arithmetic in the backend headers. When extracting
a hot helper, compare the target binary and latency with the same inputs.
Changes in compiler inlining can affect MCU timings even with identical logits.

Leave exactly one empty line after a group of local declarations, including
initialized variables inside a loop. Separate complete outer control blocks,
even consecutive guard clauses. Give input checks, preparation, computation,
writeback and the final return their own paragraphs when present. Keep comments
with the code they explain, calls with their error checks, and each `if` chain
or `do ... while` intact. Omit empty lines just inside braces.

Apply the same rules in both C emitters. Mark logical breaks in the templates.
`model_converter/c_layout.py` handles optional sections and wraps expressions
after symbol substitution. Stream weight arrays separately so formatting does
not require a second copy of the model or a formatter on the user's machine.
For deep graphs, keep each operation and its error check together. Split only
where all live tensors are already in the caller's workspace. Check that a
failure in a later helper leaves the output untouched. Compare optimized
objects as well as outputs, since changing C scopes can alter register use.

Write explanatory comments in Simplified Chinese (UTF-8) throughout the C
runtime, public headers, backend kernels and C code emitted by the converter.
Document caller requirements at the declaration and explain algorithms, data
flow and edge cases beside the implementation. Preserve original license
notices, identifiers, instruction names, standard abbreviations and Doxygen tags.

When reviewing the runtime, check the public headers as standalone C11 and C++
includes. Match each declaration against its implementation and its documented
parameters. Exercise boundary inputs at both `-O0` and `-O3`. For changes to
quantized arithmetic, compare outputs against an independent reference.

For each public function, document the buffer element type, element count,
direction, permitted overlap and return values next to its declaration. Use a
named configuration or buffer descriptor when a new operation has several
related arguments. Keep exported signatures available to existing C and C++
callers. Private backend headers use `static inline` so the compiler can select
an instruction sequence and fold constant widths without an indirect call.

Check handwritten C from the repository root with clang-format 15 or newer.
Review logical grouping separately. The Python conversion tests also inspect
the generated files, including the expanded convolution template.

```powershell
$files = git ls-files 'ai_baseon_c/src/*.[ch]' 'ai_baseon_c/include/*.h' 'ai_baseon_c/tests/*.c' 'ai_baseon_c/tools/model_converter/*.h'
clang-format --dry-run --Werror $files
```

For a new operator, start with `tools/model_converter/graph_ir_capture.py` for
PyTorch forms and `graph_ir_ops.py` for the independent shape and parameter
checks. `graph_emit.py` plans live buffers and emits a standalone C package
using the private C templates beside it. Sequence operators share
`recurrent_graph.py` and `recurrent_graph_c.py`. Exercise the public capture,
checkpoint import, Studio analysis and native C entry points with a model whose
module names and topology reflect a normal training project. Check a negative
case with an incompatible shape or operator.

The specialized deployment formats use `model_converter/c_graph.py` for their
C call sequence, `emitter.py` for parameters and `library_sources.py` for the
runtime files. Compile every generated package as a separate consumer.

## Evidence and documentation

Keep the README short. Put usage and numerical definitions in the user guide;
put experiments, methods, results, and limitations in the benchmark report.
Use repository-relative links and documented commands. Report parameter count,
weight bytes, total firmware size, and runtime memory separately.

Performance comparisons must use the same checkpoint, input, clock, compiler,
timing boundary, and runtime configuration for the factor being compared.
Distinguish host execution, target compilation, instruction emulation, and
physical measurements. Do not call an aggregate speaker accuracy a general
speaker-verification result.

## Files and cleanup

Keep generated exports, build products, and temporary files under `build/`,
`artifacts/`, or a task-owned `.work/` directory. Clean only files whose purpose
has ended; preserve inputs, final artifacts, key logs, and recovery evidence.
Follow [AGENTS.md](AGENTS.md) for Windows path and cleanup rules.

Before committing, review `git diff --cached --stat` and
`git diff --cached --check`. Do not commit recordings, real speaker checkpoints,
credentials, machine snapshots, generated executables, or SDK installations.
Add any public fixture by an explicit path and document its synthetic origin.
