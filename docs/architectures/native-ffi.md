[Index](README.md) | [Requirements](../requirements.md)

# Native integration: confirmed direction

The initial real backend target is **Windows CPU directly**, selected by the
user on 2026-12-13 (Q-04), using **GCC/G++ from MSYS2 MinGW** as subsequently
specified. WSL/Linux or Visual Studio/MSVC is not a substitute for this target.
All original native C/C++, headers and build files remain immutable. Report
compiler incompatibilities before proposing source changes or compatibility
shims; no earlier export/build-overlay proposal is applied or accepted.
For an absent/invalid native PJRT callback-error factory, the user selected
**process termination with a diagnostic** (Q-06). This avoids reporting false
success through a null error pointer. Neither decision establishes a working
CPU DLL, a Python-free native build or the safety of a particular candidate.

- Rust bindings/FFI call existing native components without embedding Python, calling Python APIs, or using Python bindings as a bridge.
- Preserve native source files and backend algorithms unchanged. Keep new Rust-facing integration separate from those implementations. Binding generators and dependencies have not been selected.
- Prefer existing native interfaces where suitable. Do not assume the PJRT C API covers every capability JAX requires.
- If an existing native interface cannot provide required C++ access, report the concrete boundary before choosing an adapter or shim. Do not modify native code or treat earlier adapter proposals as authorization.
- Inventory Python dependencies within native code as well. `jaxlib` contains nanobind-based Python bindings, and some native execution paths may be coupled to CPython. Preserving those binaries does not automatically yield execution without Python.
- Interfaces that only work with CPython are blockers requiring an independent integration design that preserves native implementations. Do not fall back to Python or declare the corresponding functionality outside scope.

## RustTree layer (R-23 / R-24)

On 2026-12-14 the user authorized an equivalent Rust implementation of the
Python-coupled PyTree layer (requirements R-23/Q-07). The pinned native
PyTree surface uses `PyObject` and nanobind values; the Rust equivalent
preserves its tree definitions, registrations, flatten/unflatten behavior,
identity, ordering and errors without a Python runtime. Original native
PyTree files and XLA/PJRT algorithms remain unchanged. This approval is
specific to the tree layer and does not resolve other Python-coupled native
boundaries.

The R-24 `PyTree`-to-`RustTree` naming migration has been completed across
Rust-owned modules, exports, macros, callers, tests, and documentation:

- `jaxlib::_jax::rusttree` (`jaxlib/_jax/rusttree.rs`, corresponding to
  upstream `jaxlib/pytree.cc` / `_jax.pytree`) and `jaxlib::_jax::jax_jit`:
  `RustTreeResult`, `RustTreeValue`, `RustTreeRegistry`, `RustTreeNodeKind`,
  `RustTreeNodeData`, `RustTreeDef`, `RustTreeKey`.
- `jax::tree_util` and `jax::_src::tree_util`: `RustTree`, `RustTreeAux`,
  `RustTreeAuxValue`, `RustTreeClassRegistration`, `RustTreeDataclass`,
  `RustTreeDataclassAux`, `RustTreeDataclassField`,
  `RustTreeDataclassFieldValue`, `RustTreeDataclassMetadataRegistration`,
  `RustTreeDef`, `RustTreeDict`, `RustTreeKeyPaths`, `RustTreeList`,
  `RustTreeNodeClass`, `RustTreeNodeKind`, `RustTreeNodeSpec`, `RustTreeNone`,
  `RustTreeRegistry`, `RustTreeTuple`, `RustTreeValue`,
  `RustTreeWithKeysClass`; functions `rusttree_none`,
  `register_rusttree_node`, `register_rusttree_node_class`,
  `register_rusttree_with_keys`, `register_rusttree_with_keys_class`, and
  `equality_errors_rusttreedef`; attribute macros
  `#[register_rusttree_node_class]` and `#[register_rusttree_with_keys_class]`
  plus `jax::macros::_src::tree_util::*!` bang facades.
- `jax::experimental::array_serialization::{rusttree_serialization, rusttree_serialization_utils}`
  (`RUSTTREEDEF_FILE`, `RustTreeFuture`, `serialize_rusttreedef`,
  `deserialize_rusttreedef`) and other Rust-owned helpers (`register_zero_rusttree`,
  `ensure_slice_rusttree`, `RustTreeLeaf`, `RustTreeMismatch`,
  `rusttreedef_mismatch_err_msg`, `RustTreeDefKind`).
- **Preserved unchanged**: original upstream `/jax/` and `jaxlib/pytree.cc`
  reference attribution, unchanged `jaxlib/native/` C/C++ files and C ABI
  symbols, and external wire/serialization literals (`"pytreedef.json"`,
  `"__jax_pytreedef_repr"`, FlatBuffers `"PyTreeDef"`).

## Configuration boundary

The nanobind-coupled configuration implementation is no longer a blocker. Under
Q-08/R-25 the user authorized splitting `jax/jaxlib/config.{h,cc}`: the global
plus thread-local algorithm is implemented in the tracked
`jaxlib/native/config/config_core.{h,cc}`, a function-table C ABI in
`config_c_api.{h,cc}` exposes it, and `jaxlib::config` binds that table for Rust.
Upstream native files stay unmodified: `/jax/` is an ignored embedded checkout,
so edits inside it cannot be versioned. The core cites and reproduces the
pinned algorithm instead of rewriting backend behavior.

Limits: the core and ABI are compiled and exercised here with the selected G++
toolchain, including registration order, unset identity, thread-local overrides,
snapshots and exact context-arity diagnostics. The upstream nanobind translation
unit is unmodified and unbuilt here (no nanobind/absl toolchain); the Rust port
replaces that layer rather than calling it, and `config_test.py` remains its
upstream reference.

`jax::_src::config::native::ConfigNativeProvider::open(path)` connects the
existing Rust option registry to this ABI. Its value codec currently supports
None, booleans, arbitrary-precision integers, binary64 floats, strings and the
two initial dtype-policy enums; remaining
option types and registrations stay in scope. Unset remains distinct from None.
The loaded config module is pinned for the process lifetime: native global
state and TLS have no shutdown protocol, so the Rust API offers no unload
operation. Provider handles can cross threads while overrides remain local to
the calling thread.

## Current bounded PJRT boundary

The `jaxlib` workspace member uses the unchanged PJRT header from pinned XLA
revision `97b8433b3ed82b78b742f751d2c7f510e5d78d25`. The ABI-prefix and OS
loader and native error transport have bounded independent acceptance.
Refer to the implementation reports and reviews in
`docs/migration/` for the exact checks and current findings.

## Linux/WSL2 real CPU PJRT plugin (2026-12-19)

Under the updated Q-04 decision (Option 2: Linux/WSL2 CPU first), the unchanged
upstream XLA target `//xla/pjrt/c:pjrt_c_api_cpu_plugin.so` was built in WSL2
Ubuntu with Bazel 8.8.2 (`--config=linux_cpu --jobs=3 --local_ram_resources=4800
--strip=always`), completing all 13,139 actions with zero edits to XLA sources.

- Artifact: `/home/revent/opt/pjrt_c_api_cpu_plugin.so` (215 MB stripped ELF x86-64; moved from `/root/` for non-root execution).
- SHA-256: `e2a2fbdd3ba5a5a2319e959f1794452968f0a62befcab5bdcbede1a5fdf71243`.
- Dynamic closure (`ldd`): `linux-vdso.so.1`, `librt.so.1`, `libm.so.6`,
  `libdl.so.2`, `libpthread.so.0`, `libc.so.6`, `ld-linux-x86-64.so.2` (zero
  `libpython` or `libstdc++`; `libc++` is statically linked).
- Export table (`nm -D`): only `GetPjrtApi@@VERS_1.0`.
- Smoke test (using `jaxlib/native/xla/pjrt/c/pjrt_c_api.h`):
  `struct_size=1144` (matches header `1144`), PJRT version `0.118`,
  `PJRT_Plugin_Initialize` ok, `PJRT_Client_Create` ok, platform `cpu`,
  devices `4`, `PJRT_Client_Destroy` ok, exit code `0`.
- Teardown note: calling `dlclose()` on the plugin triggered a segmentation
  fault during static destructor teardown; keep the loaded CPU plugin pinned
  for the process lifetime (matching JAX's plugin-lease model).
- Cleanup: `/root/xla-build` and `/root/.cache/bazel` were removed immediately
  after verification, reclaiming ~21 GB (WSL2 `/` back to 5.1 GB used).

Loading is explicitly unsafe for a trusted native library. Prefix validation
checks sizes and copies initialized scalar fields; it does not prove later
function slots are physically readable or callable. The error adapter has a
separate stronger unsafe binding contract and retains a borrow of the owner.
Owned native errors use the same API's destructor, with sized message bytes
copied before destruction. Foreign function pointers and error handles cannot
gain validity merely from a non-null value or a large reported size.

The next operation follows the
[plugin-initialization contract](../migration/contracts/pjrt-plugin-initialize.md).
Its low-level C call remains distinct from the existing C++ plugin registry,
device-name canonicalization, compatibility policy, and successful-init flag.
Those native behaviors must be preserved through an eventual thin binding;
they are not authority to reimplement backend algorithms in Rust.

Current Windows C fixtures prove bounded ABI, call, and cleanup paths. They
do not prove real PJRT backend execution, Unix runtime behavior, real CPU clients,
buffers, compilation, or Python-free construction of a complete native backend.

## CPU LAPACK custom calls

The CPU LAPACK primitives (`potrf`, `getrf`, `geqrf`, `orgqr`/`ungqr`, `geqp3`,
`syevd`/`heevd`, `gesdd`, `trsm`, `gees`, `geev`) lower to StableHLO
`custom_call @lapack_<p><routine>_ffi` in
`src/_src/interpreters/mlir/lapack.rs`. `jaxlib/cpu/lapack_kernels.rs` registers
the matching FFI handlers and calls the native LAPACK symbols supplied by the
native library, matching the path Python JAX uses on CPU. Translated
`jax.numpy.linalg` and `jax.scipy.linalg` code composes these primitives; it
does not reimplement the factorizations or solvers on `ndarray_host` (R-29).

Public eager operations require a real StableHLO/PJRT backend. On Windows hosts
without the CPU PJRT plugin they return the explicit `requires a StableHLO/PJRT
backend` error; Linux/WSL2 with `PJRT_CPU_PLUGIN_PATH` pointing at
`pjrt_c_api_cpu_plugin.so` is the verified execution target (Q-04).

Pass `XLA_FLAGS=--xla_cpu_enable_fast_min_max=false` when running against the
CPU PJRT plugin to preserve symmetric IEEE `NaN` propagation in
`stablehlo.maximum` / `stablehlo.minimum` (with the plugin's default
`xla_cpu_enable_fast_min_max=true`, `maximum(0.0, NaN)` evaluates to `0.0`
while `maximum(NaN, 0.0)` evaluates to `NaN`, breaking
`_src::nn::functions::tests::nan_propagation_and_inf_stability`).

## Integrated client and device slice

Source checkpoint `6acf2d6` integrates the reviewed direct client/device API
prefix through byte 296 on the audited 64-bit layout. Client creation,
destruction, key-value callbacks, platform/process/version metadata, device
enumeration/lookup and device-description/addressability operations have
header-based C fixtures and fresh workspace gates. Callback errors follow the
confirmed diagnostic-termination policy when the native error factory is
malformed; Rust must not return false success or use a foreign allocator.

Client and device handles share an `Rc` owner. Devices retain the client,
callback state and DLL lease until final destruction; metadata cache guards
are released before foreign calls/destruction. This is not permission to add
`Send`/`Sync` to native owners or weaken the core value bounds. Native buffers,
events, executables, Python-wrapper orchestration and real backend execution
remain active. Fixture results are not a substitute for the selected Windows
CPU DLL and its dependency/build/runtime evidence.

## Native cache boundary

The nanobind-coupled cache boundary follows R-27: the tracked cache core is
Python-free C++ and is connected to Rust through a thin C ABI. The upstream
cache files and native algorithms remain unchanged; Rust does not reimplement
the cache algorithm and no Python dependency is introduced. The current bounded
extraction is the strong LRU engine with callback retention/release,
hashing/equality, error-status, LRU operations, and source-shaped in-flight
computation deduplication. Context/args/treedef object-key ownership and the
weak reverse-index/liveness layers remain pending; no weak-liveness hook is
currently exposed by this ABI.
