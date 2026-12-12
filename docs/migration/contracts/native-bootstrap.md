# Native bootstrap proposal and approval questions

Status: source research only. No ABI, build integration, platform, graph state,
or Rust implementation has been selected.

Baseline: JAX `v0.12.1`, commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The pinned checkout is under
`jax/`; its native build is Bazel/Bzlmod-based. The Rust crate currently has no
native build script, FFI dependency, C/C++ adapter, or native header under the
Rust project (`Cargo.toml` has only `num-bigint`; `src/lib.rs` and
`src/_src/mod.rs` contain no native modules).

## What the upstream build actually supplies

`jax/MODULE.bazel` pins XLA through an archive override at lines 33–42:

- XLA archive commit: `97b8433b3ed82b78b742f751d2c7f510e5d78d25`.
- The archive is fetched from `openxla/xla` and verified with the recorded
  SHA-256 integrity value.
- The checkout contains only `jax/third_party/xla/wsl_vmm_large_allocations.patch`;
  the XLA headers are external Bazel inputs, not files in this checkout. In
  particular, `xla/pjrt/c/pjrt_c_api.h` and `xla/ffi/api/c_api.h` are absent
  locally.
- `MODULE.bazel` obtains nanobind and other C++ dependencies through XLA's
  `third_party` extension (lines 77–89), so a Rust/Cargo build cannot assume
  those include paths or libraries exist.

`jax/jaxlib/BUILD` makes the boundary explicit:

- `jaxlib` is a Python library aggregating `_jax`, `_xla`, `xla_client`, MLIR,
  and other nanobind extensions (lines 56–105).
- The `ffi_headers` target exports only XLA FFI headers from the external XLA
  repository (lines 143–148).
- `cpu_feature_guard` is a nanobind extension depending on XLA's Python runtime
  headers (lines 277–285).
- `_jax` is a `nanobind_pywrap_extension` (lines 398–500). Its dependencies
  include nanobind, Python runtime headers, PJRT C API headers, PJRT/IFRT C++
  clients, CPU client implementations, MLIR, compiler, executable, and array
  infrastructure. This is a Python extension target, not a Python-free ABI.
- `_xla` is also a nanobind extension (lines 528–550). It includes PJRT C API
  headers and the XLA-transform extension, but its public entry point is still
  Python-bound.
- `dlpack` (lines 695–738) and `ffi` (lines 740–772) are C++ libraries with
  nanobind and Python-runtime dependencies. `ffi.h` directly includes
  `Python.h` and nanobind (`jax/jaxlib/ffi.h:19–33`).

## Boundary findings

### Candidate direct C surfaces

The build names these external C-facing targets, which are the strongest
candidate inputs for a Python-free Rust adapter:

- `@xla//xla/pjrt/c:pjrt_c_api_hdrs`
- `@xla//xla/pjrt/c:pjrt_c_api_helpers`
- `@xla//xla/pjrt/c:pjrt_c_api_status_utils`
- `@xla//xla/pjrt/c:pjrt_c_api_xla_transform_extension_hdrs`
- `@xla//xla/ffi/api:c_api` and `@xla//xla/ffi/api:ffi`

The source proves these APIs are consumed, but the checkout does not provide
their declarations or ABI text. Exact structs, function pointers, extension
versions, `struct_size` rules, error deleters, and handle lifetimes must be
read from the pinned XLA archive before any Rust `extern "C"` declaration is
written.

`jax/jaxlib/xla.cc` demonstrates PJRT C API extension use at lines 215–301:
it validates a `pjrt_c_api` capsule, locates the XLA-transform extension,
registers callbacks, converts `PJRT_Error*` through XLA helpers, and clears the
registration. This is evidence for an extension surface, not a Rust ABI
contract.

`jax/jaxlib/jax.cc` demonstrates plugin and client operations, but through C++
and nanobind: CPU client creation uses `xla::GetPjRtCpuClient` and IFRT client
construction (`jax.cc:454–510`); plugin loading and API capsules use
`pjrt::LoadPjrtPlugin`, `pjrt::PjrtApi`, and nanobind capsules
(`jax.cc:511–547`); C API client construction still wraps C++ IFRT objects
(`jax.cc:549–594`). These are not directly callable from Rust without a
separately approved C ABI or C++ adapter.

### Coupled Python paths that cannot be reused

- `_src/lib/__init__.py` imports `jaxlib`, checks Python package versions, and
  raises Python exceptions (`jax/jax/_src/lib/__init__.py:28–43, 46–81`). It
  imports the CPU feature guard and many nanobind modules before exposing
  `_jax`, `_xla`, FFI, IFRT proxy, and HLO objects
  (`jax/jax/_src/lib/__init__.py:83–134`). A Rust port needs independent
  version and feature-provider paths.
- `jaxlib/py_client.h` includes `Python.h`, nanobind, and XLA IFRT/PJRT headers
  (`py_client.h:19–49`). `PyClient` is explicitly a Python wrapper around an
  IFRT client (`py_client.h:62–99`), so it is not a suitable Rust ABI.
- `jaxlib/xla.cc` stores `nanobind::object` callbacks and acquires the Python
  GIL while invoking them (`xla.cc:49–109`). Its PJRT extension callback also
  invokes Python objects under the GIL and stores Python-owned callback state
  (`xla.cc:111–167, 215–266`). This path is blocked until a Rust callback and
  allocation/cleanup contract is designed.
- `jaxlib/ffi.h` wraps XLA FFI buffers in Python-facing objects and invokes
  Python callbacks under the GIL (`ffi.h:40–99, 101–141`). The XLA FFI C API
  itself may be reusable, but this wrapper is not.
- GPU custom-call registration uses PJRT extensions but accepts nanobind
  capsules/dictionaries and Python objects (`jaxlib/gpu/gpu_plugin_extension.cc:
  45–145, 208–243`). It cannot be reused as-is for Rust.

### Capabilities not established by PJRT alone

PJRT C API access may provide a runtime/plugin boundary, but it does not by
itself prove coverage for XLA compiler/HLO transformations, MLIR conversion,
IFRT array/device metadata, distributed client construction, custom FFI
callbacks, DLPack ownership, Python callback registration, or all backend
extensions. The upstream `_jax` dependency list mixes these capabilities with
PJRT and C++ implementations (`jaxlib/BUILD:414–500`). Those capabilities
must remain explicit integration work; no “PJRT covers all native behavior”
claim is valid.

## Three design options for approval

### Option A — PJRT C API first

Build a small Rust FFI layer against the pinned XLA PJRT C headers and expose
only versioned C API operations whose declarations and ownership rules are
verified from that archive. Wrap `PJRT_Error*`, clients, devices, buffers, and
executables in Rust handles with explicit destruction and async-completion
rules. Add extensions only when their exact version is available.

Tradeoff: the cleanest Python-free ABI and smallest adapter, but compiler/MLIR,
IFRT-only behavior, CPU client construction, FFI callbacks, and other C++ APIs
remain blocked or require later adapters.

### Option B — Thin C ABI over selected XLA C++ APIs

Keep XLA C++ implementations and add a narrowly scoped C ABI adapter for the
needed C++/IFRT operations (for example CPU client creation, compilation, and
buffer transfer). Convert `absl::Status`/C++ exceptions to an owned C error
object before crossing into Rust; never let C++ exceptions or Rust panics cross
the boundary.

Tradeoff: broader access to existing JAX/XLA behavior, but requires a native
adapter target, a C++ toolchain and ABI policy, explicit handle/threading
contracts, and a stable build integration separate from nanobind.

### Option C — Hybrid staged boundary

Use PJRT C API for plugin/runtime operations and add separate C adapters only
for capabilities absent from PJRT (compiler/MLIR, IFRT-specific operations,
CPU/distributed setup, and FFI/custom callbacks). Keep each adapter capability
scoped and testable.

Tradeoff: allows incremental progress and avoids one monolithic ABI, but has
the highest coordination cost and risks semantic differences between C and C++
paths unless ownership, errors, and feature selection are centralized.

## Exact next owned files and tests (contingent)

No files should be created until an option and build authority are approved.
The smallest proposed Option A slice is:

- `src/native/mod.rs`: public module boundary and capability gating.
- `src/native/pjrt_c_api.rs`: unsafe declarations copied only from the pinned
  XLA headers, plus safe handle wrappers after lifetime review.
- `src/native/error.rs`: owned Rust error conversion after the exact
  `PJRT_Error` status/deleter contract is verified.
- `build.rs` or an explicitly chosen native build target: include/library
  discovery and link policy; the choice must not silently invoke Python/Bazel
  runtime code.
- `tests/native/pjrt_api_smoke_test.rs`: real linked CPU/plugin smoke test,
  error-path and cleanup checks. A mock-only test is insufficient.

For Option B or C, add an explicitly named C/C++ adapter target (for example a
project-local `native/` adapter) and matching Rust FFI tests only after the
adapter's ownership and exception policy is approved. Do not claim these files
are ready targets until the build-system choice is made.

Without resolving platform decision Q-04, the following can proceed
independently: source inventory, verification of the pinned XLA archive and
headers, Rust-side version parsing corresponding to
`_src/lib/__init__.py:48–81`, and a written capability/error contract. Real
client/device/plugin tests, CPU feature checks, native linking, and backend
behavior cannot proceed honestly without a selected platform/toolchain.

## Questions requiring user approval

1. Which boundary is approved first: PJRT C API (smallest, narrower), a thin
   C ABI over selected XLA C++ APIs (broader, heavier), or the hybrid staged
   approach (incremental, more coordination)?
2. Where must the pinned XLA headers and native libraries come from: a Bazel
   external repository produced from the exact archive, a separately vendored
   immutable header/build snapshot, or another approved toolchain? The Rust
   build must not fetch unpinned headers or depend on nanobind/Python runtime
   libraries.
3. Which initial platform/backend and native capability set does Q-04 approve,
   and what are the required ABI guarantees for handles, asynchronous work,
   callbacks, errors, and allocation/free ownership?

Until these are answered, preserve the existing C++/nanobind implementation,
keep unresolved external headers and capabilities active, and do not add Rust
FFI declarations or link targets.
