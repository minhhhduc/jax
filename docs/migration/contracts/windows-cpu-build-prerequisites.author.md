# Windows CPU PJRT build prerequisites audit

Status: prerequisite evidence for the selected Windows x86-64 CPU backend.
This is not a backend build, DLL, action-graph, or runtime acceptance. No
Python, WSL, native algorithm rewrite, graph/index mutation, or global tool
installation was used.

## Pinned source and verified artifacts

The JAX 0.12.1 `jax/MODULE.bazel` source pin is:

- XLA commit `97b8433b3ed82b78b742f751d2c7f510e5d78d25`;
- URL `https://github.com/openxla/xla/archive/97b8433b3ed82b78b742f751d2c7f510e5d78d25.tar.gz`;
- recorded integrity `sha256-2TjWuHP6FcjwwBe7WNpHV/54kBriZ3rIjSTtWlF2O7I=`;
- SHA-256 hex `d938d6b873fa15c8f0c017bb58da4757fe78901ae2677ac88d24ed5a51763bb2`;
- downloaded size `52,252,702` bytes.

The archive was hashed and matched the recorded integrity before extraction.
The verified archive and extracted inspection tree are retained only in the
ignored worktree cache under `target/windows-cpu-build-cache/`. Windows GNU
tar reported invalid-name errors for upstream `.claude/skills` and
`configure.py` entries, so the extraction is not claimed complete; the
relevant XLA build and PJRT C files were extracted and inspected successfully.

The official Bazel 8.8.2 Windows x86-64 binary was acquired from the Bazel
GitHub release:

- URL `https://github.com/bazelbuild/bazel/releases/download/8.8.2/bazel-8.8.2-windows-x86_64.exe`;
- official sidecar checksum URL ending in
  `bazel-8.8.2-windows-x86_64.exe.sha256`;
- SHA-256 `07e467a78e709a4c9b0dca13da15121b4fcd7c6a037dfb4b17c72e527d4d6785`;
- downloaded size `57,769,081` bytes.

The sidecar checksum matched before execution. The binary reported Bazel
`8.8.2` when invoked with the explicit worktree output root
`target/windows-cpu-build-cache/bazel-output-user-root`; no global Bazel cache
or settings were used. Its version call did not load a workspace.

## Static XLA build audit

The extracted XLA `.bazelversion` is `8.8.2`. The CPU target in
`xla/pjrt/c/BUILD` is the unchanged `xla_cc_binary` target
`pjrt_c_api_cpu_plugin.so`, with `linkshared = True` and dependency
`:pjrt_c_api_cpu`. The immediate CPU chain is
`:pjrt_c_api_cpu` -> `:pjrt_c_api_cpu_internal` -> the PJRT C wrappers,
`//xla/pjrt/cpu:cpu_client`, and `//xla/pjrt/plugin/xla_cpu:cpu_client_options`.
The wrapper source `xla/pjrt/c/pjrt_c_api_cpu.cc` only forwards
`GetPjrtApi()` to the native CPU plugin table. No C++ algorithm or pinned C
header was changed.

The current target unconditionally supplies the ELF
`pjrt_c_api_cpu_version_script.lds` and GNU `--version-script`/`--no-undefined`
link options outside its macOS branch. The Windows configuration in
`tensorflow.bazelrc` selects `xla_windows_x86_cpu_2022`, a clang-cl toolchain,
and explicit Windows action/host platforms. The smallest proposed adaptation
is therefore an isolated Windows `.def` export overlay, not a source rewrite.

The root `.bazelrc` imports `tensorflow.bazelrc`. The latter contains
`rules_python` settings, Python bootstrap configuration, and a Python path for
an RBE configuration. JAX `MODULE.bazel` also declares Python-related module
extensions and loads XLA extension files that can configure repositories. The
CPU BUILD stanza itself has no direct `//xla/python` dependency (those appear
in the adjacent GPU target), but this static inspection does not prove the
transitive repository or action closure is Python-free.

Accordingly, no `cquery`, `aquery`, repository query, configuration rule, or
build was run. Those actions remain gated until their repository/loading tools
are statically shown to avoid Python under R-07.

## Windows toolchain audit

The host is Windows x86-64, as selected by the coordinator. Explicit bounded
path checks found:

- present: `C:/tools/msys64/mingw64/bin/x86_64-w64-mingw32-g++.exe`, GNU
  15.2.0;
- present: `C:/tools/msys64/mingw64/bin/g++.exe`, GNU 15.2.0;
- present: `C:/tools/msys64/usr/bin/bash.exe`;
- absent at the checked standard paths: LLVM `clang-cl.exe`/`lld-link.exe`,
  Visual Studio 2022 BuildTools/Community/Professional/Enterprise clang-cl,
  `C:/Program Files (x86)/Windows Kits/10/bin`, and the standard
  Visual Studio `vswhere.exe` path;
- unresolved by bounded `Get-Command`: `clang-cl`, `clang++`, `cl`, `bazel`,
  `bazelisk`, `cmake`, `ninja`, and `vswhere`.

MinGW is evidence of a local C++ compiler only; it does not establish the
clang-cl/MSVC ABI, CRT, linker, or Windows SDK required by the pinned
`xla_windows_x86_cpu_2022` configuration. No substitution was made.

## Export overlay proposal

The ignored cache file
`target/windows-cpu-build-cache/pjrt-cpu-windows-export-overlay.patch` has
SHA-256
`32fa6728d8d77f773c23a21e99eedb51293d30ed18e9cd76d41644c4513b90ce`.
It proposes only these source-preserving changes:

1. add `xla/pjrt/c/pjrt_c_api_cpu_plugin.def` containing exactly
   `EXPORTS` and `GetPjrtApi`;
2. select that `.def` as the Windows additional linker input while retaining
   the `.lds` input for non-Windows builds; and
3. select `/DEF:$(location :pjrt_c_api_cpu_plugin.def)` on Windows while
   retaining the existing macOS and GNU options elsewhere.

The proposal is separate, hash-recorded, and not applied or build-tested.
PE format, undecorated `GetPjrtApi` export, dependent DLL closure, and the
Rust load/smoke path remain required acceptance checks.

## Remaining prerequisites and blockers

The exact XLA and Bazel artifacts are now locally available and provenance-
verified. The selected build remains blocked by:

- no verified clang-cl/MSVC-compatible compiler, linker, CRT, or Windows SDK;
- incomplete Python-free repository/loading/action-graph evidence;
- no validated application of the export overlay;
- no XLA compile/link output, PE/export report, dependency report, buffer
  transfer smoke test, or final compile/execute test.

These are evidence blockers, not reasons to switch versions, use WSL, invoke
Python, redistribute a toolchain, or implement CPU arithmetic in Rust.
