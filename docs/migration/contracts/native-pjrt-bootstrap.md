# Native PJRT bootstrap contract

Status: source-verified, platform-neutral bootstrap contract. This document
does not choose Windows CPU, Linux CPU, or Linux CUDA, and it does not select a
plugin, compiler, artifact source, build system, or Rust FFI implementation.

Baseline sources:

- JAX `v0.12.1`, analyzed commit
  [`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`](https://github.com/jax-ml/jax/tree/f89b64d60e936e8612f15d8d5dd0c0003d5007fb).
- XLA archive override in `jax/MODULE.bazel`: commit
  [`97b8433b3ed82b78b742f751d2c7f510e5d78d25`](https://github.com/openxla/xla/tree/97b8433b3ed82b78b742f751d2c7f510e5d78d25).
- The exact PJRT C declaration authority is
  [`xla/pjrt/c/pjrt_c_api.h`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h).

The local checkout contains no PJRT header, native library, Bazel output, CMake
target, Cargo build script, or Rust native module. The source checkout under
`jax/` remains reference input only.

## Boundary and non-goals

PJRT is a backend runtime API. It is not a replacement for JAX's Python-facing
argument/tracing/configuration orchestration, PyTree registration and object
access, weak interning, IFRT metadata, compiler/MLIR integration, or
`NamedSharding`/`PyArray` semantics. Those are separate Rust contracts and
native boundaries. A successful PJRT smoke test must not be reported as a
complete JAX native integration.

No Python runtime, CPython bridge, nanobind object, Python callback, Python
build script, mock library, or fabricated error bridge may cross the Rust
runtime boundary. A prebuilt native artifact is acceptable only if it can be
loaded and exercised without Python at runtime.

## Exact PJRT ABI facts

The pinned header defines `PJRT_API_MAJOR 0` and `PJRT_API_MINOR 118`. The major
version changes for ABI-incompatible changes; minor additions are negotiated by
the `struct_size` fields. Every declaration uses the `PJRT_STRUCT_SIZE`-derived
constant for its last known field, and the `PJRT_Api` table is append-only.
The Rust adapter must therefore:

1. use the exact pinned C layout and C calling convention;
2. initialize every argument struct with its exact pinned `*_STRUCT_SIZE` and
   zero/null optional fields;
3. reject a null API pointer, a major-version mismatch, a too-small API table,
   or a required function pointer not covered by `api->struct_size`;
4. never read an API-table field beyond the reported `struct_size`; and
5. treat a newer minor version as usable only through the known prefix and
   fields whose offsets are covered by the reported size. Unknown extensions
   and optional operations remain unavailable until explicitly mapped.

The header's core API table includes plugin initialization and attributes,
error destruction/message/code, client create/destroy, device enumeration and
lookup, client compile/load, host-to-device buffer creation, executable
execution, buffer destruction/inspection/copy-back, and event destruction and
waiting. The table is declared at
[`PJRT_Api`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h#L2772-L2948).

### Plugin entrypoint

The pinned CPU plugin exports:

```c
const PJRT_Api* GetPjrtApi();
```

The declaration explicitly says the returned table is not owned by the caller
and the implementation returns a process-lifetime static table:
[`pjrt_c_api_cpu.h`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api_cpu.h#L18-L24),
[`pjrt_c_api_cpu.cc`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api_cpu.cc#L13-L17).
The loader must keep the dynamic-library handle alive for every API-table call;
it must never free or copy the returned table.

The native loader is platform-specific: `LoadLibrary`/`GetProcAddress` on
Windows and `dlopen`/`dlsym` on POSIX are possible implementations. The
platform and loader policy remain pending. A symbol lookup is not proof that
the plugin's dependent runtime libraries are resolvable.

### Errors

PJRT methods generally return a nullable `PJRT_Error*`; the implementation
allocates it and the caller always destroys it with `PJRT_Error_Destroy`. The
message pointer is valid only for the error lifetime. Error codes use the
Abseil-compatible enum (`INVALID_ARGUMENT`, `UNIMPLEMENTED`, `INTERNAL`, and
others). The exact declarations are in
[`pjrt_c_api.h`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h#L122-L220).

The adapter must convert an error to an owned Rust error before destroying the
foreign error, copying the code and message. It must destroy errors returned by
cleanup calls too. A null error means success; output handles must still be
validated before constructing Rust references.

## Minimal Python-free smoke contract

This is the smallest real-linked smoke flow after a platform and artifact are
approved. It is a contract, not an implementation or a mock-test recipe.

### 1. Load and validate the plugin

- Open the approved native plugin with the selected platform loader.
- Resolve exactly `GetPjrtApi` and call it once.
- Validate the API pointer, `api->struct_size`, `api->pjrt_api_version`, major
  version, and function-pointer coverage as described above.
- Do not infer plugin compatibility from a filename, Python package version, or
  an unversioned header.

### 2. Initialize and inspect errors

If the table covers `PJRT_Plugin_Initialize`, call it once with
`PJRT_Plugin_Initialize_Args_STRUCT_SIZE` before any client operation. Accept a
null function pointer only when the table prefix legitimately predates that
field. On a returned error, copy code/message, destroy the error, and stop.

`PJRT_Plugin_Attributes` is optional for the smoke path. If called, copy the
returned attributes before any API operation that could end the plugin lifetime;
the header states that the array has process lifetime. Do not claim a platform
or XLA version from missing attributes.

### 3. Create one client and one device view

Call `PJRT_Client_Create` with no options and no distributed key-value callbacks
for the single-process smoke. On success, the client owns the returned opaque
client graph. Call `PJRT_Client_AddressableDevices`, require a non-null device
array when the count is non-zero, and select one addressable device. Devices,
device descriptions, memories, and platform strings are owned by the client and
must not be freed independently; the pinned declarations document these
lifetimes at
[`client/device declarations`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h#L479-L621)
and
[`device declarations`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h#L1306-L1366).

Record platform name/version and device kind only by copying strings while
their documented owner remains alive. Validate every returned count and pointer
before slicing a foreign array.

### 4. Create and destroy one host-to-device buffer (when supported)

Use one immutable, dense `f32` scalar or one-element buffer, with dimensions
`[1]`, `PJRT_Buffer_Type_F32`, and
`PJRT_HostBufferSemantics_kImmutableOnlyDuringCall`. Keep the input allocation
alive through the call. Pass either the selected device or its default memory,
never both. The exact structure is
[`PJRT_Client_BufferFromHostBuffer_Args`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h#L1114-L1156).

On success, require a non-null `PJRT_Buffer*`; the caller owns it and must call
`PJRT_Buffer_Destroy`. If `done_with_host_buffer` is non-null, wait for it when
the selected semantics require it and destroy the event. The buffer itself may
be asynchronously used by the runtime, so `Drop` cannot free host storage or
the buffer without first honoring the event/ownership contract.

Read back element type and dimensions only while the buffer is alive, using
`PJRT_Buffer_ElementType` and `PJRT_Buffer_Dimensions`. `PJRT_Buffer_Delete`
and `PJRT_Buffer_Destroy` are distinct: delete drops device-memory ownership
while retaining a tombstone, whereas destroy frees the buffer object. The
header's delete semantics are at
[`buffer delete`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h#L2277-L2298).

### 5. Cleanup and failure ordering

The normal cleanup order is: wait/destroy transfer events, destroy buffers,
destroy loaded executables/executables if any, then destroy the client, and only
then close the dynamic-library handle. Cleanup errors are collected, not allowed
to cross Rust unwinding. If a call fails after returning a partially initialized
output, the adapter must follow that method's documented ownership and release
the output exactly once. Rust panics and C++ exceptions must never cross the C
ABI.

Compile/execute is not required for the bootstrap gate. If enabled later,
`PJRT_Client_Compile` consumes caller-owned serialized HLO/MLIR bytes and
returns a loaded executable; `PJRT_LoadedExecutable_Execute` requires caller
allocated input/output lists, output buffer destruction, and completion-event
destruction. Those ownership rules are explicit in
[`compile`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h#L673-L719)
and
[`execute`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h#L1884-L1920).
No fake HLO, fake output, or mock plugin counts as this gate.

## JAX wrapper trace and Python coupling

The baseline Python wrapper does not itself provide the Rust ABI:

| JAX source | Observed operation | Native consequence |
| --- | --- | --- |
| `jaxlib/xla_client.py:66-80` | `make_cpu_client` calls `_xla.get_tfrt_cpu_client(...)` | C++/IFRT CPU path; not a direct PJRT C call |
| `xla_client.py:110-132` | plugin loaded, initialized, and queried through `_xla` | Python wrapper around native plugin state |
| `xla_client.py:137-168` | `make_c_api_client` calls `_xla.get_c_api_client(...)` | C API is wrapped by nanobind/C++ client construction |
| `jax/_src/lib/__init__.py:119-147` | plugin modules are discovered/imported and version checked | Python package discovery/version policy cannot be reused at runtime |
| `jaxlib/BUILD:398-500` | `_jax` depends on PJRT C headers plus C++ IFRT, compiler, executable, MLIR, and CPU client targets | `_jax` is a nanobind extension, not a Python-free Rust ABI |
| `jaxlib/BUILD:528-550` | `_xla` also exports PJRT-related nanobind bindings | Nanobind export is evidence of a Python-facing entrypoint only |

The Rust path must independently load or link the C API, validate its version,
and construct its own ownership wrappers. It must not call `_xla`, `xla_client`,
`py_client.h`, or any nanobind/CPython entrypoint.

## Capability table

| Capability/source object | PJRT C ABI status | Minimal new adapter or preservation requirement |
| --- | --- | --- |
| Plugin load and `GetPjrtApi` | Available as a plugin convention; platform loader unresolved | Dynamic-loader adapter, symbol validation, library-handle lifetime |
| API/version/struct prefix | Available; pinned major `0`, minor `118` | Exact C layouts, prefix checks, field-presence checks |
| Error code/message/destroy | Available | Copy code/message before `PJRT_Error_Destroy`; never leak cleanup errors |
| Plugin initialize/attributes | Available when table fields are present | One-time state and owned copied attributes; no Python version inference |
| Client create/destroy | Available | Opaque client owner with non-null/error invariants and shutdown ordering |
| Device/addressable-device lookup | Available | Borrowed handles tied to client lifetime; count/pointer validation |
| Host-to-device buffer | Available where plugin implements it | Host allocation/event contract; buffer owner and async completion |
| Compile/load | PJRT surface exists; input format/options and backend support vary | Rust serialization/input lifetime plus loaded-executable owner |
| Execute | PJRT surface exists; async output/event/donation semantics vary | Caller-owned pointer arrays, completion events, and buffer destruction |
| XLA compiler/MLIR/IFRT/JAX lowering | Not established by PJRT alone | Separate C/C++ adapter or preserved native target with a Python-free ABI |
| PyTree (`pytree.cc/.h`) | Blocked: registry/traversal uses `PyObject*`, nanobind, Python callbacks | Backend-neutral extraction or equivalent Rust traversal decision; PJRT does not help |
| Native config (`config.cc/.h`) | Blocked: `nanobind::object`, Python GC, and Python thread-local values | Provider preserving native global/local/unset/snapshot semantics |
| Weak interner (`weak_value_interner.cc/.h`) | Blocked: Python weakrefs/vectorcall/nanobind objects | `NativeWeakInternerProvider` boundary below; no Rust `WeakHashMap` rewrite |
| DLPack/custom FFI/callback extensions | Extension-specific; not in bootstrap | Separate exact extension header and callback/error/lifetime contract |

## Target-dependent artifact evidence

This is availability evidence, not a platform recommendation.

| Candidate target | Source/build evidence | Present artifact evidence | Current blocker |
| --- | --- | --- | --- |
| Windows CPU | The JAX build tooling recognizes Windows and the jaxlib BUILD has Windows conditionals. The pinned XLA archive contains the CPU PJRT C API source/header. | No Windows DLL/import library or Bazel output exists in this workspace. | Need approved Windows compiler/toolchain, exact XLA build target, dependent runtime DLL policy, and a real artifact. |
| Linux CPU | `jaxlib/BUILD` depends on `@xla//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client`; the pinned XLA tree exports `pjrt_c_api_cpu.cc/.h`. | No `.so`, `.a`, or Bazel output exists in this workspace. | Need approved Linux architecture/libc/compiler and exact static/shared target plus dependency closure. |
| Linux CUDA | JAX `MODULE.bazel` configures Linux CUDA toolchains and CUDA redist repositories; the build files produce CUDA PJRT/plugin wheels conditionally. | No CUDA plugin/runtime library or CUDA build output exists in this workspace. | Need approved CUDA major, driver/toolkit ABI, architecture, compiler, and real plugin artifact; CUDA must not be inferred from source-only wheel rules. |

All three candidates require a build or artifact authority. The JAX Python
`build/build.py` and Python dependency locks are reference evidence only and
cannot be invoked by the Rust build under R-07. Bazel's transitive build graph
also contains Python-facing nanobind targets; only a target proven to produce a
Python-independent native artifact may be used.

## Weak interning boundary for future identity work

`jax/jax/_src/util.py:343` aliases
`lib_weakref_lru_cache.weak_value_interner` directly. The implementation is the
native `jaxlib/weak_value_interner.{h,cc}` class, exported from the
`weakref_lru_cache` nanobind extension (`jaxlib/BUILD:320-350`). It is not a
generic C++ map:

- keys strongly retain interned keyword-name objects and argument objects;
- key lookup uses interned-name pointer identity plus nanobind equality/hash;
- values are Python weakrefs, evicted by Python weakref callbacks;
- misses invoke a Python callable through `PyObject_Vectorcall` outside the
  shard lock, then install the value weakref;
- shards use nanobind lock objects (16 when free-threaded, otherwise 1); and
- `tp_traverse`/`tp_clear` participate in Python GC.

`JaxprEqnContext` is already an identity-interned consumer
(`jax/jax/_src/core.py:376-404`). Future `ShapedArray` identity work must depend
on a named boundary such as:

```text
NativeWeakInternerProvider
  intern(strong_key_parts, constructor) -> weakly-held opaque native value
  lookup(key) -> borrowed value while provider guard is alive
  evict(value_identity) / drop callback -> provider-owned cleanup
```

The provider must specify opaque-object identity, strong-key retention,
weak-value eviction, callback reentrancy, thread safety, and owner lifetime. It
must not silently replace source identity semantics with a Rust weak dictionary
or a closed typed key universe. No provider is selected or implemented here.

## Gated implementation plan after target selection

After the target answer, the first ready plan is:

1. freeze the target tuple (OS, architecture, compiler/runtime ABI, backend),
   and identify an immutable artifact or an exact non-Python native build;
2. obtain the pinned header and verify `sizeof`/offsets and the complete
   dependency closure against the selected artifact;
3. implement only the load/version/error/client/device/buffer wrappers needed by
   the smoke contract, with `SAFETY` comments covering nullability, layout,
   ownership, async completion, aliasing, and `Send`/`Sync` claims;
4. run the real linked smoke on the target, including one failure-path call,
   cleanup, and sanitizer/loader diagnostics where available; and
5. add compile/execute, extensions, compiler/IFRT, and the
   `NativeWeakInternerProvider` only as separately approved capability slices.

Required inputs before implementation are the target tuple, artifact/build
authority and path, ABI/compiler/runtime version, whether a C++ adapter is
allowed for missing PJRT capabilities, and the real plugin's supported API
prefix/operations. Until then this document remains the complete bootstrap
contract and no native code or SDK configuration should be added.
