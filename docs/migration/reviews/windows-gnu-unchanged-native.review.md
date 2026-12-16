# Windows GNU unchanged-native review — 2026-12-13

## Result

The standard pinned `xla_windows_x86_cpu_2022` invocation is not compatible
with the selected MSYS2 MinGW GCC/G++ configuration as-is. This does **not**
prove that every unchanged GCC route is impossible: the same pinned source
contains a legacy `mingw-gcc` toolchain entry. Its selection outside the
standard clang-cl config remains an unverified Bazel configuration question.
The blocker below is the source-defined standard Windows configuration, not a
proposed native patch:

- `tensorflow.bazelrc:493-498` makes `xla_windows_x86_cpu_2022` inherit
  `win_clang_base`, sets `--compiler=clang-cl`, selects the
  `t20260812` clang-cl toolchain, and selects a clang-cl execution platform.
- `tensorflow.bazelrc:351-395,423-445` adds MSVC/clang-cl spelling to every
  Windows action, including `/W0`, `/Zc:*`, `/permissive-`,
  `/d2ReducedOptimizeHugeFunctions`, `/std:c++20`, `/DEBUG`, `/OPT:*`, and
  `/Zc:preprocessor`.
- The existing `x86_64-w64-mingw32-g++` rejects those options as input files or
  missing linker inputs. The exact read-only probe results are recorded in the
  ignored
  `D:/work/projects/rust-jax/.worktrees/windows-cpu-build/target/windows-cpu-build-cache/gnu-probe/gnu-route-probes-20261213.txt`.

This is a hard incompatibility for the unchanged `xla_windows_x86_cpu_2022`
invocation. No native source, header, BUILD file, Bazel configuration,
compatibility shim, compiler installation, or system setting was changed.

## Pinned source and tool evidence

The audit used the already verified XLA archive at
`97b8433b3ed82b78b742f751d2c7f510e5d78d25` under the retained Windows cache.
Its archive SHA-256 is
`d938d6b873fa15c8f0c017bb58da4757fe78901ae2677ac88d24ed5a51763bb2`.
The extracted XLA `.bazelversion` is `8.8.2`, matching the retained verified
Bazel executable. The existing compiler is
`C:/tools/msys64/mingw64/bin/g++.exe`, x86_64-w64-mingw32 GCC 15.2.0. The
previous prerequisite audit found no clang-cl, MSVC, or Windows SDK at the
source-defined paths; no replacement was installed.

## Source-defined MinGW option and its limit

The pinned `tools/toolchains/win2022/t20260812/BUILD` does contain a
`cc-compiler-x64_windows_mingw`/`msys_x64_mingw` toolchain (`:136-192`) with
the exact host paths `c:/tools/msys64/mingw64/bin/*`, `compiler =
"mingw-gcc"`, and the `@bazel_tools//tools/cpp:mingw` execution constraint.
This proves a source-defined MinGW toolchain exists; it does not prove that
the XLA CPU config selects it. The selected platform is explicitly
`windows_ltsc2022_clang_ml_actions`, whose constraint is clang-cl.

The source-defined legacy selection keys are therefore a concrete candidate
for a no-source-edit audit:

```text
--noincompatible_enable_cc_toolchain_resolution
--crosstool_top=//tools/toolchains/win2022/t20260812:toolchain
--cpu=x64_windows
--compiler=mingw-gcc
```

Those values correspond directly to the suite key and labels in the pinned
BUILD file; they were not executed. The root `.bazelrc` enables modern C++
toolchain resolution (`.bazelrc:14`), while the XLA Windows config also forces
the clang platform and `win_clang_base`. A `--compiler=mingw-gcc` spelling
alone cannot remove the unconditional MSVC-style `common:windows` flags. The
candidate must first be tested with a controlled Bazel-rc/configuration audit
to establish whether the workspace rc can be bypassed or whether a required
flag remains. Any source/build edit, shim, or flag substitution is outside the
selected scope and must not be applied silently.

The non-Msvc branch of
`tools/toolchains/win2022/t20260812/windows_cc_toolchain_config.bzl:1185-1417`
does define GNU-style compile/link features, including `-std=gnu++14`,
`-lstdc++`, `-O3`, and `-Wl,--gc-sections`; the `mingw-gcc` branch is not
itself rejected as a toolchain definition. The unresolved edge is selection
and inherited action flags, not absence of a GNU implementation.

## PJRT target and export boundary

The unchanged target `xla/pjrt/c/BUILD:628-655` is an `xla_cc_binary` named
`pjrt_c_api_cpu_plugin.so`, `linkshared = True`, with
`pjrt_c_api_cpu_version_script.lds` and GNU
`-Wl,--version-script,...`/`--no-undefined` link options. The C entry point is
unchanged `xla/pjrt/c/pjrt_c_api_cpu.cc:20`, returning the static CPU PJRT
table through `GetPjrtApi`.

A standalone existing Win32 probe accepted the pinned `.lds` syntax under
MinGW and produced a PE DLL, so the version-script syntax alone is not marked
as a hard GNU failure. That probe exported only its own `probe_win32` symbol;
it is not proof that the full XLA target exports `GetPjrtApi`, links, or has a
valid dependency closure. The full target and the ignored historical Windows
export overlay remain unbuilt/unapplied.

The direct CPU dependency stanza `xla/pjrt/cpu/BUILD:169-289` is C++/MLIR/HLO
and PJRT-oriented and shows no direct Python or nanobind label. The transitive
repository and action closure remains unverified.

## Python-free gate

No Python process, Bazel loading/query, `cquery`, `aquery`, repository query,
or native build was run. The retained static audit traces the exact pinned
Bzlmod boundary:

- `MODULE.bazel:181-238` overrides `rules_python` to 2.4.5, registers Python
  3.11–3.15 toolchains, and declares five `pip.parse` spokes under
  `xla_pypi`.
- In the retained rules source, `python/private/pypi/pip_repository.bzl:85-98`
  invokes the selected interpreter with `-c`, and
  `python/private/pypi/pip_archive.bzl:291-324` invokes it with `-m
  python.private.pypi.whl_installer.wheel_installer` when a spoke is
  materialized.
- The direct CPU BUILD stanzas have no `py_*`, `//xla/python`, `@xla_pypi`, or
  nanobind dependency, but static source inspection cannot prove that all
  module-extension repositories remain lazy/unfetched for the configured
  target.

The Python-free repository and action gate therefore remains open before any
Bazel query or build, in accordance with R-07. Local ML toolchain and LLVM
helper bodies inspected in the retained contracts use compiler/filesystem
probes or Starlark file operations; their external transitive implementations
and final action closure remain unverified.

## Recommendation to root

Treat the standard `xla_windows_x86_cpu_2022` route as blocked for GCC/G++,
but keep the existing `mingw-gcc` legacy selection as an explicit bounded
investigation rather than declaring all unchanged routes impossible. The next
safe step is a Bazel-rc/configuration-only proof of the candidate flags and
toolchain/platform resolution, followed by the gated Python-free repository
closure. If that proof cannot be obtained without changing original XLA files
or adding a shim, stop and escalate rather than substituting a compiler or
rewriting native code.

This review is evidence for R-02/R-22; it does not claim a CPU DLL, PJRT
runtime, Python-free closure, or backend compatibility.
