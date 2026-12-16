# Python-free native CPU backend research contract

Current user decision (2026-12-13): Windows CPU with the existing GCC/G++ GNU toolchain. Preserve original JAX/XLA C/C++, headers and build files unchanged. Visual Studio/MSVC installation, native export patches and compatibility shims are not authorized. Earlier compiler/setup proposals below are historical research, not executable instructions. Report concrete unchanged-source GNU incompatibilities before choosing a workaround.


Status: research contract, updated after the user selected **Windows CPU
directly** (Q-04) and **process termination with a diagnostic** for malformed
PJRT callback-error factories (Q-06) on 2026-12-13. No real backend is claimed.
The earlier comparison below is research evidence; its more direct Linux
candidate does not supersede the chosen Windows target. A concrete Python-free
Windows build and runtime dependency closure remain to be established.

## Windows build follow-up after the user decision

Read-only host inspection on 2026-12-13 found the existing MinGW C++ compiler
at `C:/tools/msys64/mingw64/bin/g++.exe`. `Get-Command` did not resolve
`clang-cl`, `clang++`, `cl`, `bazel`, `bazelisk`, `cmake`, or `ninja`; the
standard Visual Studio Installer `vswhere.exe` path was absent. This is a
bounded tool-discovery observation, not proof that no other installation
exists elsewhere. No global toolchain installation or backend build ran.

The pinned XLA [`.bazelversion`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/.bazelversion)
requires Bazel 8.8.2. Its [configuration](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/.bazelrc)
imports `tensorflow.bazelrc`; that [file](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/tensorflow.bazelrc)
contains Python-rule/repository settings. Their presence alone does not prove
which actions a CPU-only build executes. Before running a build, audit its
repository/configuration and transitive code-generation actions for R-07.
Do not execute Python configuration glue to discover a workaround afterward.

The pinned CPU plugin [target](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/BUILD#L596-L623)
selects macOS flags versus a GNU version script/no-undefined branch, with no
explicit Windows branch at that target. Establish a minimal Windows export
and linker adaptation around the unchanged CPU implementation, its compiler
ABI and DLL closure, before claiming a build recipe works. Native algorithm
rewrites, Python wheels and WSL execution do not satisfy the selected target.

## Authorities and scope

The JAX source authority is 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Its `MODULE.bazel` pins the XLA
archive at `97b8433b3ed82b78b742f751d2c7f510e5d78d25`. The declaration and CPU
entry-point authorities are the pinned
[`pjrt_c_api.h`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h),
[`pjrt_c_api_cpu.h`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api_cpu.h),
[`pjrt_c_api_cpu.cc`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api_cpu.cc),
and its [`xla/pjrt/c/BUILD`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/BUILD).

The local binding and ownership constraints are in
[native-ffi.md](../../architectures/native-ffi.md),
[native-pjrt-bootstrap.md](native-pjrt-bootstrap.md),
[pjrt-plugin-initialize.md](pjrt-plugin-initialize.md),
[pjrt-client-devices.md](pjrt-client-devices.md),
[pjrt-error-transport.md](pjrt-error-transport.md), and
[native-value-thread-safety.md](native-value-thread-safety.md). They require
direct PJRT C calls, copied errors before foreign destruction, explicit client
leases, no CPython/nanobind bridge, and no unproved `Send`/`Sync` claim.

The pinned `pjrt_c_api_cpu.h` exposes `GetPjrtApi()` and explicitly says that
the returned table's ownership is not transferred. The pinned C++ implementation
returns the CPU plugin's process-lifetime table. This is a usable native ABI
boundary only after a real artifact and its dependent-library closure are
available; a header or Rust mock is not a backend.

## What official sources establish

OpenXLA's [PJRT integration guide](https://github.com/openxla/xla/blob/main/docs/pjrt/pjrt_integration.md#how-to-integrate-with-pjrt)
defines two legitimate plugin routes: implement the PJRT C API directly, or
implement the C++ API and use the C-to-C++ wrapper. It requires a
`GetPjrtApi` function returning a `PJRT_Api*`. For this project, the direct C
route is the smaller Rust boundary; choosing a C++ facade remains an option,
not an authorization.

At the pinned XLA revision, the BUILD file provides:

- `pjrt_c_api_cpu_internal`, which depends on the CPU client, PJRT C wrapper,
  error/status helpers, executable/compile support, FFI/XLA-transform
  extensions, and CPU client options;
- `pjrt_c_api_cpu`, a public C++ library containing the C entry point; and
- `pjrt_c_api_cpu_plugin.so`, an `xla_cc_binary(linkshared = True)` with a
  version script, `--no-undefined`, and the exported `GetPjrtApi` entry point
  on the non-macOS linker path.

Thus an official *source build target* exists, but no official prebuilt CPU
PJRT shared artifact was found. The [OpenXLA release page](https://github.com/openxla/xla/releases)
currently has no binary releases. OpenXLA issue [#7038](https://github.com/openxla/xla/issues/7038)
shows an external user building `//xla/pjrt/c:pjrt_c_api_cpu` and linking it
from C++, and issue [#33092](https://github.com/openxla/xla/issues/33092)
shows the shared `//xla/pjrt/c:pjrt_c_api_cpu_plugin.so` target. These are
useful build-shape evidence, not immutable project-approved artifacts or
runtime proof.

The pinned JAX BUILD instead makes `_jax` a nanobind extension. Its dependency
set includes the Python runtime headers, nanobind, IFRT, compiler/MLIR,
`xla_cpu_pjrt_client`, and many other XLA libraries. The JAX wrapper calls
`_xla.get_tfrt_cpu_client` or `_xla.get_c_api_client`; those are Python-facing
construction paths, not Rust ABIs. The corresponding pinned files are
[`jaxlib/BUILD`](https://github.com/jax-ml/jax/blob/f89b64d60e936e8612f15d8d5dd0c0003d5007fb/jaxlib/BUILD),
[`xla_client.py`](https://github.com/jax-ml/jax/blob/f89b64d60e936e8612f15d8d5dd0c0003d5007fb/jaxlib/xla_client.py),
and [`MODULE.bazel`](https://github.com/jax-ml/jax/blob/f89b64d60e936e8612f15d8d5dd0c0003d5007fb/MODULE.bazel).

Current official packages confirm the distinction rather than closing it:

- [jaxlib 0.12.1 on PyPI](https://pypi.org/project/jaxlib/0.12.1/) publishes
  CPython-tagged CPU wheels for Linux x86-64/aarch64, macOS arm64, and Windows
  x86-64. Its package description identifies it as containing Python bindings,
  XLA, PJRT, and kernels. These wheels are not standalone Rust-loadable CPU
  plugin artifacts.
- [jax-cuda12-pjrt 0.12.1](https://pypi.org/project/jax-cuda12-pjrt/0.12.1/)
  and [jax-cuda13-pjrt 0.12.1](https://pypi.org/project/jax-cuda13-pjrt/0.12.1/)
  publish Linux `py3-none-manylinux_2_27` packages, while the corresponding
  plugin packages are CPython-tagged Linux wheels. They are CUDA artifacts,
  not a CPU choice, and their package format does not establish a general
  Python-free CPU distribution.

JAX's [installation guide](https://github.com/jax-ml/jax/blob/main/docs/installation.md#cpu)
lists Windows x86-64 CPU wheels as experimental and Linux x86-64 as a normal
CPU platform. Its [source-build notes](https://github.com/jax-ml/jax/blob/main/docs/developer.md#additional-notes-for-building-jaxlib-from-source-on-windows)
require a Visual Studio C++ toolchain and MSYS/Bazel setup on Windows. Those
facts establish JAX wheel/build support, not a standalone `GetPjrtApi` CPU
DLL suitable for this Rust project.

## Historical platform comparison before Q-04 was selected

| Candidate | Evidence-supported route | What is actually available now | Blocking questions |
| --- | --- | --- | --- |
| Linux x86-64 glibc | Build the pinned `//xla/pjrt/c:pjrt_c_api_cpu_plugin.so`, then load it with `dlopen`/`dlsym` and call `GetPjrtApi`. A static `pjrt_c_api_cpu` plus its complete C++ dependency closure is an alternative. | The pinned source and public Bazel target exist; no `.so`, `.a`, Bazel output, or dependency closure exists in this workspace. WSL Ubuntu is installed but stopped and has no Rust/C++ toolchain available. | Choose glibc baseline/architecture, compiler and Bazel version, artifact provenance, runtime library policy, and whether the project may invoke a separate native build outside Cargo. |
| Windows x86-64 | A separately built CPU C ABI DLL could expose the same `GetPjrtApi`; `LoadLibrary`/`GetProcAddress` is the loader analogue. The existing MSYS2 MinGW C fixtures show only that a C compiler is available. | No official standalone Windows CPU PJRT DLL/import library was found. The pinned target is named `.so` and uses the non-macOS GNU linker version-script/no-undefined flags; Windows support for that target is not established. JAX's Windows `jaxlib` wheel is CPython-bound. | Choose MSVC vs MinGW ABI, adapt/verify the XLA target and export mechanism, resolve dependent DLLs and C++ runtime, and prove the resulting artifact against the pinned table. |

The evidence makes Linux the more direct *candidate route* because the pinned
source names a Linux-style shared plugin target. The user subsequently chose
Windows CPU directly. Windows requires a real supported build target
and DLL dependency policy are established. The current host has MSYS2
`x86_64-w64-mingw32-gcc` 15.2.0 and Rust 1.100.1; the WSL Ubuntu instances
are stopped and no Linux Rust/C++ compiler was available. Existing Windows C
fixtures compile, but they exercise only project ABI fixtures and are not CPU
backend evidence.

## What must remain native and what must be ported

The CPU client, XLA compiler, executable implementation, kernels, scheduling,
buffer runtime, and PJRT backend algorithms stay in OpenXLA/XLA. Rust should
add only:

1. a selected-platform loader or link boundary;
2. exact declarations copied from the pinned C header, with prefix/version and
   field-presence checks;
3. owned error conversion before `PJRT_Error_Destroy`;
4. client/device/buffer/event/executable owners retaining the plugin lease and
   observing the pinned asynchronous cleanup rules; and
5. safe, narrow metadata and smoke-test surfaces.

The Python `build/build.py`, Python requirement locks, `_xla`/`xla_client.py`,
`py_client.cc`, nanobind classes, Python package discovery, and Python callback
factories cannot be invoked or reused under R-07. A separate Bazel invocation
may be an external artifact-production step only if its inputs, XLA revision,
compiler, output, and transitive shared-library closure are recorded and the
result is demonstrably usable without CPython. A Cargo build must not silently
run Python build glue or consume a Python-linked `jaxlib` extension.

## Minimum real Rust-to-native validation plan

This plan is intentionally staged and does not invent numerical behavior.
Each stage requires a real selected artifact, not a fixture or mock.

1. **Artifact and loader gate.** Record the immutable artifact hash, target
   tuple, compiler/runtime ABI, dependent libraries, and license/provenance.
   Resolve exactly `GetPjrtApi` (`GetProcAddress` on Windows or `dlsym` on
   POSIX), retain the library owner, validate non-null/alignment, API table
   size, version `major=0`/compatible minor, and every slot before reading it.
   The loader must not close the library while any API table, client, device,
   buffer, event, or executable can remain live.
2. **Initialization/error gate.** Call `PJRT_Plugin_Initialize` only when the
   table prefix covers it. Copy code/message and destroy every returned
   `PJRT_Error`, including cleanup errors. Under the confirmed Q-06 policy,
   an absent/invalid callback-error factory terminates with a diagnostic;
   returning null must not disguise a provider failure as success.
3. **Client/device gate.** Create one client with the selected API; enumerate
   addressable devices; validate count/pointer pairs; copy platform/version,
   device descriptions, IDs, and addressability while the client lease is
   live. Verify that dropping the client handle does not invalidate a device
   owner, and that final client destruction happens exactly once.
4. **Buffer transfer gate.** Create one real dense `f32` scalar/one-element
   host buffer using the PJRT host-buffer semantics. Keep host memory alive
   through the documented completion event, read back element type/dimensions,
   copy the result to host, destroy event/buffer, then release the client and
   loader. This is the first point at which native data movement is proven.
5. **Compile/execute gate, only after the API exists.** Use a checked,
   pre-authored real HLO/StableHLO fixture and the selected plugin's compile
   and execute slots. Do not fabricate output or implement arithmetic in Rust.
   Track caller-owned argument/output lists, async completion, donation/delete,
   loaded-executable destruction, and every returned error. If no supported
   compiler/serialized input is available, stop at buffer transfer and report
   compile/execute as blocked rather than substituting Rust numerics.
6. **Concurrency/cleanup gate.** Keep current client/device wrappers
   non-`Send`/non-`Sync` until a selected backend explicitly proves those
   operations. A PJRT buffer may have a stronger thread-safety promise, but
   that does not generalize to its client/device owner or final destruction.
   Test loader close refusal while any owner remains and exactly-once cleanup
   on success and all failure paths.

The existing local contracts already define the required API record sizes,
owner graph, and error handling for the client/device slice. This plan does
not authorize adding a native array to `CoreIrValue`; the current `Rc` client
and device wrappers remain outside that `Send + Sync` boundary.

## Resolved decisions and remaining evidence

The user selected Windows CPU directly and diagnostic termination for Q-06.
The initial technical route is the current Windows x86-64 host, the pinned
upstream Windows compiler configuration and a CPU C API DLL consumed by the
existing Rust loader. Use official tool distributions with pinned provenance;
local verification does not require redistributing compiler toolchains.
The detailed source/build audit is in [Windows CPU build](windows-cpu-build.md).

Client/device and buffer smoke checks are stages; the final scope still
requires real compile/execute behavior. No extra user decision is needed to
retain that requirement. Artifact provenance, exports, runtime dependencies
and Python-free repository/build actions require evidence. A new C++ owner
facade or unresolved thread/lifetime representation must be investigated and
escalated if the existing direct C boundary cannot preserve the source.

The header did not define the malformed factory policy; the user's explicit
decision supplies it. No source
evidence establishes that CPU client/device operations are generally
thread-safe; only buffer-level promises may be available for a selected
implementation. The dependency graph from the pinned XLA target and the
runtime ABI of its produced artifact must be verified before any `Send`/`Sync`
or end-to-end claim.

## Research boundary and current conclusion

There is a real, documented OpenXLA CPU PJRT source target and a stable C
entry-point shape, but no approved standalone artifact in this workspace or
official OpenXLA binary release. CPU `jaxlib` wheels and CUDA PJRT wheels are
not substitutes: the former are CPython extensions and the latter are Linux
CUDA packages. The next step is therefore to establish the selected Windows
Python-free build and a hash-pinned artifact, then execute the staged smoke
plan. No Rust fallback numerics, fake plugin, Python bridge, graph/index
mutation, or native source change is justified by the current evidence.
