# Native value and ownership-thread contract

Status: source-verified boundary contract. This document records the minimum
decision needed before carrying a native array or device through core IR. It
does not add a native array, select a backend, choose a callback-factory
policy, or claim Python-free end-to-end execution.

## Authorities

The JAX authority is 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`; the checkout in `jax/` is detached
at that revision. The native C declaration authority is the unchanged PJRT
header from XLA revision
`97b8433b3ed82b78b742f751d2c7f510e5d78d25`:
[`pjrt_c_api.h`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h).
The C++ adapter authority at the same revision is
[`pjrt_client.h`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/pjrt_client.h),
[`pjrt_c_api_client.h`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c_api_client/pjrt_c_api_client.h),
and
[`pjrt_c_api_client.cc`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c_api_client/pjrt_c_api_client.cc).
The Rust client/device implementation audited here is the unintegrated
`work/pjrt-native` worktree, commit `c4c768f8faee3569a88349f97b3b2e539d151610`.

This is an ownership and thread contract, not an ABI acceptance report. The
existing PJRT loader/error leases remain prerequisites, and the callback-error
factory policy remains the separate R-19 question.

## Decision

The current `CoreIrValue` representation must remain unchanged:

```rust
pub type CoreIrValue = Arc<dyn Any + Send + Sync>;
```

Direct `PjrtClient` or `PjrtDevice` values cannot be carried in it. The native
branch intentionally stores the client and device owner graph in `Rc`, and
marks the client/API views non-`Send`/non-`Sync` with `PhantomData<*mut ()>`.
This is a useful conservative boundary: it prevents a native pointer whose
cross-thread and destruction contract has not been established from entering
the globally shared core IR. Do not add an `unsafe impl Send` or `unsafe impl
Sync` to make the types fit.

This does not block core IR metadata, abstract values, or host values that
already satisfy the existing bounds. It does block a native-backed array/device
from being represented as a `CoreIrValue`, a literal value, a Jaxpr constant,
or an opaque equation value until a separate adapter proves the required
ownership and thread contract.

## Existing core boundary and impact surface

`CoreIrValue` is used by these existing paths in `src/_src/core.rs`:

| Surface | Current requirement | Native consequence |
| --- | --- | --- |
| `AbstractValue` and `AbstractValueRef` | Provider is `Send + Sync`; update/lower/raise/value-space hooks use `CoreIrValue` | A provider holding a non-thread-safe native handle cannot implement this trait directly. |
| `FlatTreeProvider` and `FlatTreeValues` | Provider and metadata are `Send + Sync`; values are `CoreIrValue` | Flattened native arrays need a thread-safe value adapter, not a raw device pointer. |
| `Literal` and `Jaxpr` consts | Raw values are cloned through `Arc`; Jaxpr handles and lists are shared with `RwLock` | Native ownership must survive every cloned literal/const and any cross-thread IR use. |
| `JaxprEqn` params, `source_info`, and `ctx` | `JaxprParams` and opaque fields use `CoreIrValue` | A native context/device token cannot be inserted merely as an opaque `Any`. |
| `PrimitiveProvider`, construction runtime, and shared lists | Provider/runtime bounds are `Send + Sync` | Relaxing one bound would have wider effects on transformations and shared IR. |

The direct implementation and test callers are `src/_src/core.rs`,
`src/_src/linear_util.rs`'s established `Arc<dyn Any + Send + Sync>` marker
path, `tests/core_ir_test.rs`, `tests/core_jaxpr_test.rs`,
`tests/core_jaxpr_util_test.rs`, and `tests/linear_util_test.rs`. Public module
wiring is `src/_src/mod.rs`; no export change is authorized by this contract.
The future native-array surface must also reach `src/_src/basearray.rs` and
`src/_src/typing.rs`, `ShapedArray`/core integration, transformation value
carriers, the `jaxlib` PJRT adapter, and focused native/core tests. None of
those later files should be changed to work around this contract now.

## Current Rust native ownership

The worktree's `PjrtClient` is a cheap handle around `Rc<PjrtClientInner>`;
the inner contains the PJRT client pointer, copied callbacks, callback state,
operations, and a strong loader lease. `PjrtDevice` is an `Rc<PjrtDeviceInner>`
containing a raw device pointer and an `Rc` clone of the client owner. The
device therefore keeps the native client alive after the original client
handle is dropped, and the final owner performs the single native destroy.
The owner graph is in `jaxlib/pjrt_client.rs:811-855,993-1021,1273-1295` in
the native worktree.

That implementation deliberately uses `Rc`, `Cell`, `RefCell`, and
`PhantomData<*mut ()>`; it has no `Send`/`Sync` implementation. Its tests also
prove that device handles remain usable after the client handle is dropped and
that the loader lease remains active until all device owners are gone. Those
tests prove same-thread ownership and cleanup, not safe cross-thread calls.
There is no `PjrtArray`, `PJRT_Buffer` owner, or native array value in this
branch yet.

## Pinned SDK facts

The pinned PJRT C header documents that client strings, device pointers, and
lookup results are owned by the client and remain valid for the client's
lifetime; there is no independent device destroy operation. See the client
declarations around `PJRT_Client_Destroy`, `PJRT_Client_Devices`, and device
lookup in the [pinned header](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h).
The Rust owner token is therefore semantically required; replacing it with a
borrowed raw pointer or `'static` lifetime would be incorrect.

The exact pinned C++/IFRT contracts add an important distinction:

- `PjRtClient` says its caller must keep the client alive as long as any other
  runtime objects are alive ([header lines 433-437](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/pjrt_client.h#L433-L437)).
- `PjRtBuffer` is explicitly documented as thread-safe ([lines 1006-1013](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/pjrt_client.h#L1006-L1013)). Its delete operation may race with enqueueing from another thread and leaves asynchronous reclamation to the runtime ([lines 1154-1163](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/pjrt_client.h#L1154-L1163)).
- IFRT `Array` says implementations must be thread-safe and uses a reference-counted, non-copyable `ArrayRef` ([array.h lines 57-68](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/python/ifrt/array.h#L57-L68)). IFRT `Value` is likewise reference-counted, non-copyable, and deletion may be asynchronous ([value.h lines 31-65](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/python/ifrt/value.h#L31-L65)).
- The device/client declarations do not make a blanket `PjRtClient` or
  `PjRtDevice` thread-safety promise. `PjRtDevice` is non-copyable and exposes
  a client owner pointer; IFRT `Device` is also non-copyable and refers back to
  its client ([device.h lines 36-50](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/python/ifrt/device.h#L36-L50)). Buffer/array thread safety must not be generalized to client/device access or destruction.
- Host-to-device creation has explicit asynchronous ownership. Immutable-until-
  transfer-completes keeps host data alive until the runtime releases its hold;
  zero-copy keeps it alive for the array/buffer lifetime ([PjRtClient header lines 833-867](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/pjrt_client.h#L833-L867)). IFRT's modern API transfers a shared host-buffer hold and releases it on both success and failure ([client.h lines 96-142](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/python/ifrt/client.h#L96-L142)).

Consequently, the SDK evidence is sufficient to treat a future IFRT/PJRT
array implementation as a candidate for a thread-safe value, but it is not
sufficient to mark the current client/device wrapper `Send` or `Sync`. A C
API `PJRT_Buffer` adapter still needs its own destroy, delete, event, client
lease, and backend-specific thread contract.

## C++ C-API wrapper proof and its limit

The pinned XLA C++ wrapper makes the ownership graph concrete, but it does not
add a blanket client/device thread guarantee:

- At the lower C ABI wrapper layer, `PJRT_Client` owns the C++ client and C
  device wrappers, `PJRT_Device` points back to that client owner, and
  `PJRT_Buffer` owns its C++ buffer while retaining a raw client pointer. The
  buffer mutex protects its external-reference bookkeeping, not every buffer
  operation ([wrapper header lines 63-109 and 183-199](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api_wrapper_impl.h#L63-L109),
  [183-199](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api_wrapper_impl.h#L183-L199)). `PJRT_Client_Destroy` deletes that owner wrapper ([implementation lines 581-613](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api_wrapper_impl.cc#L581-L613)), so a Rust buffer owner must retain the client lease until its final buffer/event cleanup.
- `PjRtCApiClient` subclasses `PjRtClient` and owns the C client through a
  `std::unique_ptr`; it also owns every `PjRtCApiDevice` in a vector and keeps
  raw-pointer lookup maps ([header lines 347-367](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c_api_client/pjrt_c_api_client.h#L347-L367),
  [548-570](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c_api_client/pjrt_c_api_client.h#L548-L570)).
  `PjRtCApiDevice` stores a raw device pointer and a raw pointer back to that
  client; the comment says the C client owns the device ([lines 148-207](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c_api_client/pjrt_c_api_client.h#L148-L207)).
  The implementation initializes those vectors and maps from the C client's
  device list ([source lines 182-216](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c_api_client/pjrt_c_api_client.cc#L182-L216)).
- The wrapper's only visible client-side mutex guards the registered callback
  vector ([header lines 568-570](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c_api_client/pjrt_c_api_client.h#L568-L570)); the callback registration path uses that mutex only while appending the callback ([source lines 320-350](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c_api_client/pjrt_c_api_client.cc#L320-L350)). It is not a lock around all client/device C-API calls or client destruction.
- `PjRtCApiBuffer` keeps a raw `PjRtCApiClient*`, owns the C buffer and readiness event with `unique_ptr` deleters, and has a mutex only for cached layout/shape state ([header lines 639-669](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c_api_client/pjrt_c_api_client.h#L639-L669)). Its methods directly pass the raw buffer to C API calls; for example `Delete`, `IsDeleted`, and host copies do so without a wrapper-wide lock ([source lines 3622-3651](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c_api_client/pjrt_c_api_client.cc#L3622-L3651)). The base `PjRtBuffer` thread-safe promise therefore supports a buffer value, but cannot be generalized to its client/device owner.
- The `PjRtClient` class comment promises only that callers keep the client alive while other runtime objects exist ([header lines 433-487](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/pjrt_client.h#L433-L487)); it does not promise that client or device methods are thread-safe. The explicit thread-safe wording is on `PjRtBuffer` ([lines 1006-1013](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/pjrt_client.h#L1006-L1013)).

Thus the answer to the client-thread question is **no**: the pinned C++
`PjRtClient`/`PjRtCApiClient` declarations do not explicitly promise general
thread safety. The wrapper does establish a trusted C++ owner graph, and it
does expose a thread-safe buffer abstraction, but a Rust `Arc` or a Rust mutex
cannot manufacture a stronger guarantee for an arbitrary plugin. A lock is
source-faithful only if it serializes every client/device call and destruction
that the selected backend requires, including asynchronous callbacks and
events; the current Rust C ABI wrapper does not provide that facade.

This also explains the JAX GIL evidence. The pinned Python wrapper keeps a
strong client owner with each device/array and releases the GIL around waiting
and final IFRT-array destruction ([`py_client.cc:116-153`](https://github.com/jax-ml/jax/blob/f89b64d60e936e8612f15d8d5dd0c0003d5007fb/jaxlib/py_client.cc#L116-L153),
[`py_array.cc:899-914`](https://github.com/jax-ml/jax/blob/f89b64d60e936e8612f15d8d5dd0c0003d5007fb/jaxlib/py_array.cc#L899-L914),
[`py_array.cc:1331-1352`](https://github.com/jax-ml/jax/blob/f89b64d60e936e8612f15d8d5dd0c0003d5007fb/jaxlib/py_array.cc#L1331-L1352)).
That relies on the IFRT array and PJRT buffer contracts while those calls run
without the Python lock. It is not a promise that arbitrary `PjRtClient`
methods, C API plugins, or Rust drops may run concurrently; Rust has no Python
GIL to substitute for a missing native contract.

## Pinned JAX C++ ownership and GIL behavior

The Python-facing JAX classes are not a Rust ABI and must not be imported or
emulated through CPython, but they establish source ownership semantics:

- [`py_client.h:64-80,140-151,255-277`](https://github.com/jax-ml/jax/blob/f89b64d60e936e8612f15d8d5dd0c0003d5007fb/jaxlib/py_client.h#L64-L80) stores a
  `std::shared_ptr<xla::ifrt::Client>`, caches `PyDevice` wrappers, and exposes
  device enumeration/lookup. [`py_client.cc:116-153,166-200`](https://github.com/jax-ml/jax/blob/f89b64d60e936e8612f15d8d5dd0c0003d5007fb/jaxlib/py_client.cc#L116-L153) creates each
  `PyDevice` with a strong `nb_class_ptr<PyClient>` and releases the GIL before
  clearing the IFRT client in the destructor (`:142-145`).
- `jax/jaxlib/py_device.h:38-81` makes devices non-copyable/non-movable and
  stores the strong client wrapper beside the borrowed IFRT device pointer.
  `py_device.cc:59-99` delegates identity, addressability, metadata, and
  strings to that device.
- `jax/jaxlib/py_array.h:54-93,113-184` stores a strong Python client wrapper,
  an IFRT `ArrayRef`, owned dtype/shape metadata, a result future, and mutable
  state protected by a mutex. The storage constructor registers the array in
  a client shard (`py_array.cc:550-580`). `BlockUntilReady` releases the GIL
  while awaiting device work (`:899-914`). Storage destruction requires the
  GIL to unlink the Python bookkeeping, then releases it before destroying the
  IFRT array (`:1331-1352`) to avoid backend/callback deadlock.

These GIL requirements belong to the nanobind/Python wrapper. They are not
evidence that a Rust native handle may call or drop on arbitrary threads, nor
permission to retain `PyObject*`, `nb_class_ptr`, or Python callbacks in
`CoreIrValue`.

## Minimum source-faithful options

### A. Backend-specific trusted owner with `Arc`/locking (preferred when proven)

Keep all existing `Send + Sync` bounds. Introduce a later Rust-native array
value only when its complete owner graph is itself safe to share and drop:

```text
CoreIrValue
  -> Arc<NativeArrayValue>
       -> owned metadata (dtype, shape, sharding identity)
       -> thread-safe native array/buffer reference
       -> client/device lease that remains valid through final drop
```

The adapter must use the existing `Arc`/lease/error patterns, retain the
client for every device/buffer pointer, copy borrowed strings/metadata, and
model asynchronous host holds, ready events, delete/donation, and cleanup
errors. It may implement `Send + Sync` only when the selected backend (or a
native facade for that backend) explicitly covers concurrent calls and
destruction. An `Arc` around the current `Rc` wrapper is not sufficient, and a
mutex that guards only Rust bookkeeping is not sufficient. Until that evidence
exists, this option is a contractual shape, not an implementation
authorization.

### B. Neutral C++-owned handle facade (portable fallback)

Reuse the pinned C++ ownership pattern in a non-Python adapter: one native
owner holds the client, device identity, buffer/event handles, and any required
mutex/lease; Rust receives an opaque owner token whose C++ API documents the
cross-thread call and final-destruction rules. This is more source-faithful
than asserting that `PjRtCApiClient` itself is thread-safe, and can preserve
`CoreIrValue` bounds if the facade's full owner graph is demonstrably
`Send + Sync`. It is a new C++ boundary, not present in the current Rust C ABI
branch, so it is not an implementation authorization by itself.

### C. Keep native handles local and keep them out of core IR (temporary frontier)

Retain the current non-`Send`/non-`Sync` client/device wrappers and use them
only in a same-thread native boundary. Core IR may carry owned metadata or an
opaque, thread-safe identity token, but a token-to-native-handle registry
would be a new lifetime/runtime design and is not present today. This option
does not support native arrays as literal values across transformations until
that registry and its teardown rules are specified. It is acceptable as the
current integration frontier only; it cannot satisfy the full native-array-in-
IR goal.

### D. Relax core IR to permit local values (not selected)

Changing `CoreIrValue`, `AbstractValue`, `FlatTreeProvider`, primitive/runtime
traits, shared lists, and callers to allow non-`Send` values would impose a
global single-thread or split-IR model. Neither the pinned JAX source nor the
current Rust architecture requires that change. Do not select it merely to
accept the current native wrapper.

## Required next contract before native Array port

The next native-array contract must answer, with a real C/IFRT implementation
or authoritative SDK/backend evidence:

1. whether client/device operations and final destruction may occur on a
   thread other than the creating thread;
2. whether the selected array/buffer handle is thread-safe independently of
   its client owner, including delete/donation and readiness calls;
3. how the client lease, device identity, buffer destruction, async events,
   host-buffer holds, and loader lease compose through `Drop`;
4. whether errors and callbacks can arrive after the Rust owner is dropped,
   and which thread performs callback/destructor work; and
5. which core callers carry concrete arrays versus abstract metadata, so the
   adapter is not widened to unrelated opaque values.

The concrete caller impact is bounded but nontrivial. The native
`jaxlib/pjrt_client.rs` owner graph must either be replaced by the selected
trusted/neutral owner or remain explicitly same-thread. A future native buffer
module must retain the client lease alongside every device/buffer handle and
must mirror the C++ buffer's readiness event, async host hold, delete/donation,
and callback lifetime behavior. Only then can a concrete `NativeArrayValue` be
wrapped by `Arc` and reach `CoreIrValue`; its metadata still flows through
`basearray.rs`, `typing.rs`, and the transformation value carriers. The core
callers listed above do not need bound changes for either viable adapter. A
global single-thread API or a relaxation of `CoreIrValue` is not a minimum
source-faithful response to the missing client guarantee.

The current technical decision is therefore: preserve the core bounds, keep
the current native client/device handles outside `CoreIrValue` as a temporary
frontier, and make no production change until either a backend-specific owner
or a neutral C++ facade answers those points. This is a technical blocker for
native-backed array values, not a blocker for the existing provider-independent
core metadata slices.

