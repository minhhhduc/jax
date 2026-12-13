# Windows CPU External-Rule Loading Audit

Status: source-acquisition and static execution audit only. No Python process,
Bazel query/action query, repository query, or build was run. This report does
not claim a Python-free closure or a runnable backend.

## Pinned artifacts and provenance

The source is the XLA archive pinned by JAX at commit
`97b8433b3ed82b78b742f751d2c7f510e5d78d25`. Before extraction, the following
archives were downloaded from their source-defined URLs and SHA-256 verified:

- `rules_python` 2.4.5: URL from XLA `third_party/py/python_init_rules.bzl:31-32`,
  SHA-256
  `05088402fa356af097064dbccd7082a061171ef39fbd748fab946e9775f46a16`.
  The official BCR `modules/rules_python/2.4.5/source.json` reports the same
  URL and integrity `sha256-BQiEAvo1avCXBk28zXCCoGEXHvOfvXSPq5Rul3X0ahY=`.
- `rules_ml_toolchain` commit
  `9ff8598c6dfa182f4fd49f9af761c67bc2e50abd`: XLA `MODULE.bazel:49-60`
  archive override integrity `sha256-/1briGaZkaD0h8Tsh0vp8TCLwHClrYDDjXyP9792gds=`;
  verified SHA-256
  `ff56eb88669991a0f487c4ec874be9f1308bc070a5ad80c38d7c8ff7bf7681db`.

Both verified archives are retained only in the ignored
`target/windows-cpu-build-cache/external-rules/` tree. The pinned LLVM
`llvm-project` archive is recorded by XLA
`third_party/llvm/workspace.bzl:22-31` with commit
`c03c4571b1b00894a559a265baefe1924db73a27` and SHA-256
`394eec52b89c50379b3ff086ed3a0aa45bdf2372740ef13b042c0faa866c0c2c`.
Its large archive downloads were interrupted before checksum verification and
are retained as `.partial*` failure artifacts, never unpacked. The two exact raw
LLVM helper files needed for this audit were fetched at that commit instead:

- `utils/bazel/configure.bzl`, SHA-256
  `fe17f6359ed0786c980106344af157edf1f349d7ba502ddc9a2f9f1870e867b2`;
- `utils/bazel/linux_uapi.bzl`, SHA-256
  `b488f3ae70eaf30a09a37fd8f79ae3aceb031b7c1bd1da1c1a8545bf28d4e658`.

## Reachable native-CPU loading path

XLA `MODULE.bazel:193-223` unconditionally registers `rules_python` Python
toolchains and five `pip.parse` calls for Python 3.11 through 3.15 using
`requirements_lock_3_11.txt`/`requirements_lock_3_12.txt`. The selected CPU
target has no direct `@xla_pypi`, `//xla/python`, `py_*`, or nanobind dependency
in `xla/pjrt/c/BUILD:587-655` or `xla/pjrt/cpu/BUILD:169-289`, but the module
extension still creates the PyPI spoke repositories. Whether Bazel fetches
those lazy repositories for the CPU target is an action/repository graph fact
that remains unverified because queries are gated.

If an `xla_pypi` spoke is fetched, Python execution is source-proven, not a
hypothesis:

- `rules_python/python/private/pypi/pip_repository.bzl:85-95` resolves the
  interpreter and executes it with `-c "import sys; print(...)"`;
- `rules_python/python/private/pypi/pip_archive.bzl:294-318` resolves the same
  interpreter and invokes the wheel installer module with `-m
  python.private.pypi.whl_installer.wheel_installer`; and
- `rules_python/python/private/pypi/extension.bzl:369-441` creates those
  repository rules from each XLA `pip.parse` tag.

This is the mandatory R-07 replacement frontier for a genuinely Python-free
workspace: preserve the locked wheel inputs, generated repository names,
requirements parsing, and ordering in a Rust/native repository generator, or
provide already-generated checked-in repository metadata. Do not replace it
with a Python shim or silently omit the extension. The replacement is not
needed if an independently proven CPU-only repository graph demonstrates that
all `xla_pypi` spokes remain unfetched and unused.

The `rules_python` runtime repositories themselves are download/extract
operations: `python/private/python_repository.bzl:170-183` calls
`download_and_extract` for the pinned CPython artifacts and generates toolchain
files. `python/private/python.bzl:194-270` wires those repositories from the
module tags. These definitions do not execute Python while defining the
runtime, but the resulting interpreter is later used by the pip repository
rules above. `py_binary`/precompile actions are unused definitions for the
native CPU target based on the direct CPU BUILD stanzas.

## ML toolchain and LLVM helper classification

The XLA module unconditionally calls the ML toolchain extensions at
`MODULE.bazel:245-246`, `:286-287`, and `:340-341`.

- `rules_ml_toolchain/extensions/python_version.bzl:13-35` only reads
  environment values and writes `BUILD.bazel`/`py_version.bzl`; it does not
  execute Python.
- `rules_ml_toolchain/extensions/local_sysroot_configure.bzl:3-15` delegates to
  `cc/sysroots/local_sysroot_configure.bzl:17-54`. The latter runs the selected
  compiler with `--version`; its include discovery uses
  `gpu/compiler_common_tools.bzl:51-103`, which probes `-E`, `-v`,
  `-no-canonical-prefixes`, and `-print-resource-dir`. These are compiler
  probes, not Python subprocesses.
- `rules_ml_toolchain/extensions/local_clang_configure.bzl:16-21` delegates to
  `cc/llvms/local/local_clang_configure.bzl:40-50,61-123`. It uses
  `common/common.bzl:14-47` to call Windows `where.exe` and, if a compiler is
  found, runs that compiler for `-print-resource-dir` and `--version`. No
  Python command is present.
- `rules_ml_toolchain/common/common.bzl:217-262` is the shared
  `repository_ctx.execute` wrapper. Its Windows branches call `where.exe`,
  `cmd.exe`, or the configured shell for filesystem/environment probes; none
  select Python for the local CPU path.
- The LLVM helper at the pinned `utils/bazel/configure.bzl` uses Starlark file
  reads and repository symlinks/files (`_extract_cmake_settings` explicitly
  avoids external `sed`/Python). No process execution exists in the fetched
  helper. XLA's `third_party/extensions/llvm.bzl:70-79` adds a PyYAML archive
  and invokes `llvm_configure`; the `py_library` text there is a build rule,
  not a Python process.

The unused XLA WORKSPACE path remains distinct:
`third_party/py/python_repo.bzl:157-159` can execute `python3 --version`, and
`:591-621` can execute shell `configure`/`make`. The inspected Bzlmod
`MODULE.bazel` path does not reference that rule directly; it must not be
silently substituted for the Bzlmod result.

## Windows configuration and required setup

The selected source-defined configuration is
`tensorflow.bazelrc:493-498`, which selects
`tools/toolchains/win2022/t20260812:toolchain` and its clang-cl toolchain.
That BUILD file at `:479-524` requires LLVM 19.1.7 tools, MSVC
14.44.35207, and Windows SDK 10.0.26100.0. The configuration also sets
`tensorflow.bazelrc:591-598` for a Windows shell and disables the Python zip;
the RBE-specific Python paths elsewhere in `configs.bzl` are not the selected
local CPU configuration.

No workspace override currently supplies the missing compiler/SDK. Before any
user-level installation decision, the required source-defined setup is a
workspace-local, provenance-verified tool layout matching those exact paths,
or an explicitly reviewed Bazel toolchain overlay that preserves the ABI. No
version, platform, MinGW, WSL, or global-path substitution is proposed.

## Remaining edge and next safe step

The external source edges are now classified as follows: local CPU compiler
probes are non-Python; LLVM helper setup is non-Python; unused WORKSPACE Python
autoconfiguration is inactive for this Bzlmod path; and `rules_python` pip
spokes contain concrete Python subprocesses whenever those spokes are fetched.
The remaining unknown is only whether the selected CPU action/repository graph
fetches or references `xla_pypi` spokes and which transitive external repos are
needed by the final action set. That requires the gated action/repository graph
audit after a Python-free replacement or a narrowly justified exclusion is
approved. No query, build, native algorithm change, or backend claim is made
here.
