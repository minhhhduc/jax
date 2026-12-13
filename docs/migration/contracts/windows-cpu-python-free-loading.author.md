# Windows CPU Python-Free Loading Contract

Status: bounded static trace only. This records the next executable review
boundary for the pinned XLA CPU plugin; it does not claim a build, Python-free
closure, or runtime backend.

## Scope and evidence

The selected standalone XLA workspace is traced from its pinned
`MODULE.bazel`, not from JAX's Python wheel build. No Python process, Bazel
query, action query, repository query, or build was run. The source tree is the
verified XLA archive at commit `97b8433b3ed82b78b742f751d2c7f510e5d78d25`.

The module-extension calls present before target analysis are:

- `MODULE.bazel:193-238`: `rules_python` toolchains and pip lock/wheel
  repositories;
- `MODULE.bazel:245-271`: Python-version, TSL, LLVM, RBE, and remote execution
  extensions;
- `MODULE.bazel:273-344`: CUDA/NCCL/SYCL/sysroot/toolchain/local-clang
  extensions; and
- `MODULE.bazel:343-364`: ROCm, TensorRT, PJRT timestamp/RC, and libdrm
  extensions.

The local bodies inspected before any query show these concrete boundaries:

- `third_party/extensions/python_version.bzl:30-40` only writes BUILD and
  `py_version.bzl` files; it has no process execution.
- `third_party/extensions/third_party.bzl:15-132` invokes archive repository
  helpers including `ml_dtypes`, `nanobind`, and `uv`, but has no direct
  `ctx.execute`/`repository_ctx.execute`. Whether a loaded helper invokes
  Python is not proven.
- `third_party/extensions/llvm.bzl:25-93` defines a PyYAML `py_library` and
  invokes `llvm_configure`; its local body does not execute Python. The
  external `@llvm-raw` implementation is unavailable for equivalent proof.
- `third_party/extensions/rbe_config.bzl:18-22` calls
  `tools/toolchains/remote_config/configs.bzl:20-69`; Windows RBE entries carry
  a Python path but are not the selected local CPU execution platform.
- `third_party/py/python_repo.bzl:157-159` can execute `python3 --version` for
  `default_python_version == "system"`; `:591-621` can execute shell
  `configure`/`make` for a custom Python build. This repository rule is not
  directly referenced by the inspected XLA Bzlmod path, but remains a risk
  until external toolchain implementations are closed.

The CPU target itself is narrower: `xla/pjrt/c/BUILD:587-625` uses the CPU
wrapper/internal libraries and `:628-655` links `:pjrt_c_api_cpu`.
`xla/pjrt/cpu/BUILD:169-289` lists C++ CPU client, PJRT, MLIR/HLO, and C++
proto targets, with no `py_*`, Python, or nanobind label in that stanza. The
visible code-generation inputs are `*_proto_cc` C++ protocol targets and
MLIR/LLVM C++ passes, not Python source generators. This is static evidence;
transitive loading, external toolchain implementations, and final action tools
still require an action-graph audit.

JAX's separate packaging path is not a valid standalone route:
`jax/MODULE.bazel:311-339` registers wheel repositories,
`jaxlib/jax_python_wheel.bzl:17-35` reads `version.py`, and
`build/build.py:1-56` plus `jaxlib/tools/build_wheel.py:24-30` are Python build
programs. If wheel packaging is later required, these helpers need Rust/native
replacements under R-07; they are not needed for the standalone PJRT artifact.

## Required closure before queries or build

The external implementations of `rules_python`, `rules_ml_toolchain`,
`@llvm-raw`, and loaded repository helpers must be statically traced to
distinguish definitions that merely exist from Python executions reachable by
the selected Windows local CPU target. The next safe step is source-only
inspection of those exact extension and repository-rule implementations,
recording every reachable `.bzl`/`.py` process-execution label and line. Only
after a Python-free closure is evidenced may `cquery`, `aquery`, or a build be
run.

If a reachable helper is Python-dependent, the smallest R-07 replacement is a
Rust/native repository/configuration helper that preserves its generated
repository files and ordering; do not add a Python shim or general build
runtime. JAX wheel helpers remain outside this bounded standalone target.

## Windows toolchain prerequisite

`tensorflow.bazelrc:493-498` selects
`tools/toolchains/win2022/t20260812:toolchain`, and that BUILD file at
`:479-524` records:

- LLVM `C:/tools/LLVM-19.1.7/bin/clang-cl.exe`, `lld-link.exe`, and
  `llvm-lib.exe`;
- Visual Studio Build Tools MSVC `14.44.35207`; and
- Windows SDK `10.0.26100.0` UCRT/UM/shared/winrt headers and x64 libraries.

Bounded checks found those exact paths absent, including standard Visual Studio
discovery paths. The workspace cache contains only XLA descriptions/wrappers
and Bazel's embedded JDK, not these tool binaries or SDK. MinGW is present but
is not an ABI-compatible substitute. No installer, archive, or system setting
was changed. Official references are [Bazel's Windows clang guidance](https://bazel.build/docs/windows#build-c-with-clang),
[Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/),
and the [Windows SDK download](https://developer.microsoft.com/en-us/windows/downloads/windows-sdk/).

## Smallest native export step after closure

The existing ignored proposal
`target/windows-cpu-build-cache/pjrt-cpu-windows-export-overlay.patch` has
SHA-256
`32fa6728d8d77f773c23a21e99eedb51293d30ed18e9cd76d41644c4513b90ce`.
It adds a Windows `.def` containing only `GetPjrtApi` and selects it through
`/DEF:` while leaving the pinned C++ algorithms, headers, and non-Windows link
branches unchanged. It is not applied or build-tested. After Python-free and
toolchain closure, apply this small overlay, build the selected CPU target,
then verify PE exports/dependencies and the Rust load/smoke path.

## Blockers and non-claims

- external loading/action closure is incomplete;
- clang-cl/MSVC/SDK prerequisites are absent;
- the export overlay is unvalidated; and
- no compile/link output, PE export report, dependency report, transfer smoke
  test, or final compile/execute test exists.

No Python runtime, fake backend, native algorithm rewrite, global install, or
WSL fallback is authorized or claimed by this contract.
