# Windows CPU PJRT build contract

Current user decision (2026-12-13): Windows CPU with the existing GCC/G++ GNU toolchain. Preserve original JAX/XLA C/C++, headers and build files unchanged. Visual Studio/MSVC installation, native export patches and compatibility shims are not authorized. Earlier compiler/setup proposals below are historical research, not executable instructions. Report concrete unchanged-source GNU incompatibilities before choosing a workaround.


Status: research contract after the user selected Windows CPU directly (Q-04)
and diagnostic process termination for malformed callback-error factories
(Q-06). This document defines the smallest evidence-backed path to a
Python-free Windows x86-64 CPU PJRT DLL. It does not claim that the DLL or a
complete native action graph exists.

## Pinned authorities and current evidence

The source pins are:

- JAX 0.12.1 at
  [`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`](https://github.com/jax-ml/jax/tree/f89b64d60e936e8612f15d8d5dd0c0003d5007fb);
- the XLA archive in `jax/MODULE.bazel` at
  [`97b8433b3ed82b78b742f751d2c7f510e5d78d25`](https://github.com/openxla/xla/tree/97b8433b3ed82b78b742f751d2c7f510e5d78d25),
  with integrity `sha256-2TjWuHP6FcjwwBe7WNpHV/54kBriZ3rIjSTtWlF2O7I=`; and
- the exact PJRT C ABI in
  [`xla/pjrt/c/pjrt_c_api.h`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h).

The pinned XLA `.bazelversion` requires Bazel 8.8.2. The JAX checkout's own
`.bazelversion` is 9.3.1, so a build of the pinned XLA archive must not infer
its Bazel version from the JAX workspace root. No Bazel, Bazelisk, MSVC,
`clang-cl`, CMake, or Ninja was found through `Get-Command` on the host. The
existing host compiler is only
`C:/tools/msys64/mingw64/bin/g++.exe` (MSYS2 MinGW g++ 15.2.0); `vswhere.exe`
was not present at the standard Visual Studio Installer path. This is bounded
host evidence, not proof that another installation cannot be selected by an
explicit path.

The official XLA Windows configuration names
[`xla_windows_x86_cpu_2022`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/tensorflow.bazelrc#L442-L447)
and selects a `clang-cl` toolchain. XLA's
[Windows build notes](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/docs/build_from_source.md#L60-L94)
also require a Visual C++ toolchain, a Bash shell, and LLVM/Clang.
Those notes additionally mention Python for the general XLA build; Python is
not permitted by R-07, so that general recipe cannot be adopted unchanged.

## What the pinned CPU target proves

The pinned [`pjrt_c_api_cpu.h`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api_cpu.h)
declares `extern "C" const PJRT_Api* GetPjrtApi()` and says that ownership of
the returned table is not transferred. The implementation in
[`pjrt_c_api_cpu.cc`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api_cpu.cc)
only forwards to the CPU plugin's static API table. The CPU internal target
keeps the native client and wrapper implementation in XLA; it does not authorize
rewriting CPU algorithms in Rust.

The public BUILD target is
[`//xla/pjrt/c:pjrt_c_api_cpu_plugin.so`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/BUILD#L557-L623).
It is an `xla_cc_binary`/`cc_binary` with `linkshared = True` and depends on
`pjrt_c_api_cpu`. `xla_cc_binary` adds XLA shared-object-sensitive C++
dependencies. The target selects macOS export/install-name flags and otherwise
passes an ELF GNU version script plus `--no-undefined`; it has no explicit
Windows branch. The pinned version script exports only `GetPjrtApi`, but an ELF
`.lds` script is not a Windows export mechanism.

Therefore the smallest Windows adaptation is a separately reviewed Bazel
configuration patch, not a native algorithm change:

1. Keep the CPU sources, C ABI, target label, and transitive C++ dependencies
   at the pinned revision.
2. Under the Windows select, replace the GNU version-script input/link flags
   with a Windows module-definition file containing only `GetPjrtApi` (or an
   equivalent MSVC-compatible `/EXPORT:GetPjrtApi` option). Keep the existing
   macOS and non-Windows branches unchanged.
3. Verify that the resulting file is a PE x86-64 DLL and that the export is
   exactly discoverable by `GetProcAddress`; do not infer this from the `.so`
   target label or filename. A deterministic staging rename is acceptable only
   after PE and export verification.
4. Keep this adaptation outside Rust's native algorithm layer and record its
   patch hash alongside the XLA archive hash. No C++ source edit is needed for
   the export itself.

The adaptation is not yet implemented or build-tested. It is a source-defined
technical requirement exposed by the pinned BUILD file, not a claim that any
particular linker accepts the current target unchanged.

## Smallest portable workspace-tool path

The preferred local path is a workspace-scoped, reproducible tool bundle:

1. Acquire Bazel 8.8.2 (or a Bazelisk binary whose resolver is pinned to
   8.8.2) into an approved workspace tools/cache directory. Do not use the JAX
   root's 9.3.1 pin for the XLA archive.
2. Provide an MSVC-compatible `clang-cl` toolchain plus the matching Visual C++
   libraries and Windows SDK. The compiler driver may be LLVM, but the linker,
   CRT, headers, and SDK contract remain MSVC-compatible. Set explicit
   `BAZEL_LLVM`/toolchain paths or use the pinned XLA Windows toolchain config;
   do not rely on ambient `PATH` discovery.
3. Provide MSYS2 or Git Bash only for the shell behavior required by Bazel's
   Windows configuration. Bash is a build utility, not a Python runtime.
4. Record each tool archive/version/hash and the selected CRT policy in a
   workspace manifest. The manifest must not download or invoke Python.

Bazel's Windows guidance confirms that `clang-cl` still needs Visual C++ build
tools for the Windows libraries and supports an explicit LLVM path; see the
[Bazel Windows Clang guidance](https://bazel.build/docs/windows#build-c-with-clang).

MinGW g++ is not the smallest supported choice for this pinned target. It does
not establish the `clang-cl`/MSVC ABI and linker environment selected by
`xla_windows_x86_cpu_2022`; the host's GNU compiler is therefore evidence of a
possible C++ compiler, not evidence of a usable XLA Windows CPU toolchain.

Acquire build tools from their official distributions and record immutable
versions and hashes. This project does not need to redistribute a compiler or
SDK to establish its local build. No tool download or installation was
performed during this research; a portable LLVM driver alone does not supply
the required Visual C++ libraries and Windows SDK.

## Python-free action-graph gate

The XLA [`.bazelrc`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/.bazelrc#L30-L34)
imports [`tensorflow.bazelrc`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/tensorflow.bazelrc#L50-L82).
That file contains Python-rule loads/settings, `USE_PYWRAP_RULES=True`,
protocol-buffer Python environment settings, and Python bootstrap
configuration. The XLA Starlark support also loads Python rule definitions.
These are configuration and rule-definition facts, not proof that the CPU
plugin target executes Python.

Conversely, the direct plugin target is a C++ shared binary whose visible CPU
implementation includes the PJRT C wrapper, CPU client, error/status helpers,
FFI/layout/phase-compile/sharding/XLA-transform helpers, and XLA's C++ runtime.
The source inventory does not establish whether a transitive code generator or
repository rule runs Python for this exact configured target.

First audit repository/module extension and loading/configuration paths before
running either query below: Bazel queries can themselves execute repository
tools. Do not invoke a Python repository bootstrap merely to obtain the action
graph. Once the relevant repository/configuration tools are proven Python-free,
with the pinned tool bundle and Windows config:

- inspect `bazel cquery` for the configured target and its transitive labels;
- inspect `bazel aquery` text/proto output for every action tool, executable,
  input, and environment entry; and
- reject the build unless the target's repository/configuration and action
  closure contain no Python interpreter, CPython headers/libs, nanobind,
  `.py`-driven code-generation action, or Python package bootstrap.

An action graph is not a runtime proof: after a successful build, inspect the
DLL import table and run the Rust smoke test in an environment without Python.
No full action graph was executed for this contract because the host lacks the
required Bazel/toolchain; no Python action claim is made.

## Artifact, export, and DLL-closure acceptance

The build handoff must include:

- XLA archive hash, the Windows export-adaptation patch hash, Bazel/toolchain
  versions, target/configuration, compiler/CRT/SDK identity, and output SHA-256;
- a PE x86-64 header check and an export-table report proving
  `GetPjrtApi` (undecorated C name) is present;
- a dependency report from `dumpbin /DEPENDENTS`, `llvm-readobj --coff-imports`,
  or an equivalent tool, including every non-system DLL and its hash; and
- a clean-directory load test proving the DLL does not resolve dependencies
  from Python, a JAX wheel, the source checkout, or an accidental ambient PATH.

The current Rust loader uses `LoadLibraryW`/`GetProcAddress` and retains the
module owner while the API table is used. The runtime gate must load the exact
absolute DLL path, resolve `GetPjrtApi`, validate the pinned PJRT API prefix and
major/minor compatibility, and keep the module alive until every client,
device, buffer, event, and executable owner is destroyed. The Windows loader's
search behavior and dependent-DLL directory policy must be made explicit; a
successful symbol lookup alone is not dependency-closure proof.

## Python-free runtime and staged tests

The first real test is deliberately small and uses no Python or Python-linked
wheel:

1. Load the approved DLL and resolve `GetPjrtApi`.
2. Validate `PJRT_Api` `struct_size`, major version `0`, supported minor
   prefix, and every function slot needed by the test.
3. Call plugin initialization if covered, copying and destroying every
   returned `PJRT_Error`; if the callback-error factory is absent/invalid,
   terminate the process with the selected diagnostic rather than returning
   false success.
4. Create one CPU client, enumerate one addressable device, create one dense
   one-element `f32` host buffer, wait for completion, copy it back, and destroy
   buffer/event/client/module owners in the documented order.
5. Only after this passes, add a checked HLO/StableHLO compile/execute fixture.
   Do not replace native compilation or arithmetic with Rust calculations.

Required negative/runtime checks include missing DLL, missing export, an
unresolvable dependent DLL, incompatible API table prefix, every returned
error/cleanup path, and module-close refusal while native owners remain live.
The final runtime process must show no CPython module or Python DLL dependency.

## Coordinator decisions and remaining evidence

Source-defined facts are the pinned revisions, Bazel 8.8.2, the
`xla_windows_x86_cpu_2022` clang-cl configuration, the C `GetPjrtApi` ABI, the
GNU-versus-Windows export gap, and Q-06 diagnostic termination. The existing
requirements also resolve these implementation questions without a new user
decision:

- Start with the current Windows x86-64 host. This is an implementation batch,
  not an exclusion of ARM64 or other upstream code from final translation.
- Use official tool distributions with pinned provenance; local build
  verification does not require redistribution of vendor toolchains.
- Root assigns review of the thin export/build adaptation; its exact path must
  be recorded under the project's source-layout rules before implementation.
- Preserve and audit the selected upstream Windows configuration and CPU flags;
  do not invent host-specific code generation settings to make tests pass.
- Client/device and buffer checks are staged gates. The final project still
  requires real compile/execute behavior; no first-stage smoke test replaces it.

Unproven items are the concrete tool/library closure, the Python-free
repository and build-action closure, the Windows export/link result and the
real runtime tests. These require evidence rather than another policy question.

No decision here authorizes a Python build step, MinGW substitution, WSL/Linux
execution, a Rust CPU implementation, or a native algorithm rewrite.

## Current conclusion

The smallest credible route is a pinned XLA 97b8433 build through Bazel 8.8.2
and the existing Windows clang-cl/MSVC-compatible configuration, with a narrow
Windows `.def`/export adaptation and an explicit Python-free action-graph and
DLL-closure gate. The host is not ready to execute that route, and no real DLL,
link result, action graph, or runtime has been produced. Until those gates pass,
the PJRT Windows CPU backend remains blocked at artifact production rather than
being replaced by Python or a Rust numerical fallback.
