# Native configuration boundary contract

Status: source-derived design contract; documentation only. This file does not
select an ABI, add an adapter, or claim that native configuration is available
to the Python-free Rust build.

The source authority is JAX v0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The relevant source paths are
`jax/jax/_src/config.py`, `jax/jaxlib/config.h`, `jax/jaxlib/config.cc`,
`jax/jaxlib/_jax/config.pyi`, and `jax/jaxlib/BUILD`. The Rust state contract
in `docs/migration/contracts/config-state.md` remains a separate wrapper
contract and is not modified here.

## Boundary finding

`jax._src.config.State` is not a Python-only value holder. At
`jax/jax/_src/config.py:249-322`, `State` subclasses `config_ext.Config`; its
constructor calls the native constructor, and `State._set` delegates global
mutation to `set_global`. `StateContextManager` delegates entry to
`swap_local` and restoration to `set_local` (`config.py:324-362`). The native
object therefore owns the process-global value, the current-thread override,
the unset distinction, and the snapshot lists used by tracing and caching.

The native header (`jax/jaxlib/config.h`) exposes these operations:

```text
Config(name, value, include_in_jit_key, include_in_trace_context,
       include_in_jaxpr_eqn_ctx)
Name()
Get(), GetGlobal(), SetGlobal(value)
GetLocal(), SetLocal(value), SwapLocal(value)
JitConfigs(), JitConfigNames()
TraceContext(), TraceContextNames()
JaxprEqnCtxVals(), JaxprEqnCtxNames()
SwapLocalJaxprEqnCtx(tuple), SetLocalJaxprEqnCtx(tuple)
```

The value type at this boundary is `nanobind::object`, not a Rust primitive.
`None` is a valid configuration value. Unset is a separate singleton object
created by `Config::UnsetObject()` and is represented internally by an absent
thread-local entry. A Rust `Option<T>` must therefore not be used directly as
the native wire value: `Some(None)` and `Unset` have different meanings.

This boundary is currently CPython/nanobind-coupled. `config.cc` includes
`Python.h`, owns Python objects, and implements `tp_traverse`/`tp_clear` for
the global and thread-local values. The Bazel `config` target in
`jax/jaxlib/BUILD` depends on nanobind, the Python runtime, free-threading
support, and `python_ref_manager`; the `_jax` extension exports it through
`BuildConfigSubmodule`. A successful Rust type check or a nanobind export is
not evidence of a Python-free ABI.

## Native responsibilities to preserve

The provider must preserve the native algorithm rather than replace it with a
Rust `RwLock`, a disconnected `std::thread_local!`, or a fake C ABI.

* `GlobalConfigState` is a process-wide singleton. Global entries, names, and
  the three metadata key lists are registered in constructor order. Global
  replacement is synchronized; the old value is released after the lock is
  released (`config.cc:86-188`).
* `ThreadLocalConfigState` is native thread-local storage. A missing local
  entry falls back to the global value for `Get`, but `GetLocal` reports the
  unset sentinel. `SetLocal(unset)` clears the local entry. A local override
  does not change when another thread updates the global value.
* `SwapLocal` returns the previous local value, or the native unset sentinel,
  and then installs the new value. This identity-preserving operation is the
  primitive needed for nested context managers and panic/unwind restoration.
* The native object participates in Python GC traversal and clearing. Any
  extracted adapter must specify the equivalent value ownership and cleanup
  rules; it must not borrow a pointer beyond the native owner or let a C++
  exception/panic cross an incompatible ABI.
* `JitConfigs`, `TraceContext`, and `JaxprEqnCtxVals` select local values when
  present and global values otherwise, in registration order. The corresponding
  name lists are parallel and deterministic.
* The tuple helpers require exact arity. The native errors are
  `Invalid tuple size for swap_local_jaxpr_eqn_ctx` and
  `Invalid tuple size for set_local_jaxpr_eqn_ctx`.

The source tests in `jax/jaxlib/config_test.py` are useful behavioral evidence:
`testBasic` covers global/local/unset transitions and global updates under a
local override; `testThreading` covers per-thread local values and global
visibility; the race and uninitialized-clear tests cover concurrent reads,
writes, and cleanup. They do not establish a Rust ABI.

## Responsibility split

The future Rust config wrapper is responsible for the Python-to-Rust part of
the port:

* option names, aliases, registration policy, and source registration order;
* typed parsers, environment/CLI handling, defaults, and source-compatible
  diagnostics;
* global and thread-local update hooks, called after the provider mutation in
  the order used by `State` and `StateContextManager`;
* the Rust context-manager/RAII guard, including same-thread, LIFO restoration
  and restoration on early return or panic;
* typed conversion of provider values for Rust callers; and
* public snapshots and cache-key plumbing after the provider returns an
  immutable ordered snapshot.

The native provider is responsible for the storage and algorithmic part:

* stable configuration identity and constructor-time registration;
* process-global storage and current-thread storage;
* the native unset identity and local-to-global fallback;
* value ownership, destruction, and thread/GC safety;
* ordered JIT, trace, and jaxpr-equation snapshots; and
* native error details and exact context tuple validation.

The provider must not invoke Rust hooks while holding a native storage lock.
The wrapper must not normalize, stringify, clone-by-value, or truthiness-coerce
an opaque native value merely to fit a Rust type. A wrapper parser may reject a
bad typed input before calling the provider, but a successful provider call
must preserve the value and its identity.

## Proposed provider contract

The following is a semantic Rust contract, not an ABI or a promise that these
names are final. `NativeValue` is intentionally opaque until the representation
of arbitrary config values is decided.

```rust
pub type ConfigId = /* opaque stable native key */;

pub struct ConfigSpec {
    pub name: String,
    pub default: NativeValue,
    pub include_in_jit_key: bool,
    pub include_in_trace_context: bool,
    pub include_in_jaxpr_eqn_ctx: bool,
}

pub enum NativeSlot {
    Unset,
    Value(NativeValue), // includes a valid value representing Python None
}

pub trait NativeConfigProvider {
    fn register(&self, spec: ConfigSpec) -> Result<ConfigId, NativeConfigError>;
    fn name(&self, id: ConfigId) -> Result<String, NativeConfigError>;

    fn get(&self, id: ConfigId) -> Result<NativeValue, NativeConfigError>;
    fn get_global(&self, id: ConfigId) -> Result<NativeValue, NativeConfigError>;
    fn get_local(&self, id: ConfigId) -> Result<NativeSlot, NativeConfigError>;
    fn set_global(&self, id: ConfigId, value: NativeValue)
        -> Result<(), NativeConfigError>;
    fn set_local(&self, id: ConfigId, value: NativeSlot)
        -> Result<(), NativeConfigError>;
    fn swap_local(&self, id: ConfigId, value: NativeSlot)
        -> Result<NativeSlot, NativeConfigError>;

    fn jit_configs(&self) -> Result<Vec<NativeValue>, NativeConfigError>;
    fn jit_config_names(&self) -> Result<Vec<String>, NativeConfigError>;
    fn trace_context(&self)
        -> Result<Vec<NativeValue>, NativeConfigError>;
    fn trace_context_names(&self) -> Result<Vec<String>, NativeConfigError>;
    fn jaxpr_eqn_ctx_values(&self)
        -> Result<Vec<NativeValue>, NativeConfigError>;
    fn jaxpr_eqn_ctx_names(&self) -> Result<Vec<String>, NativeConfigError>;
    fn swap_local_jaxpr_eqn_ctx(&self, values: &[NativeSlot])
        -> Result<Vec<NativeSlot>, NativeConfigError>;
    fn set_local_jaxpr_eqn_ctx(&self, values: &[NativeSlot])
        -> Result<(), NativeConfigError>;
}
```

`register` must return the native identity allocated at that registration
point. IDs are never reused for a different option while any handle or
snapshot can refer to them. Duplicate-name policy belongs to the Rust option
registry; the native C++ constructor itself allocates an index and does not
provide the Python registry's duplicate-name diagnostic.

`NativeSlot::Unset` is the only clearing operation. A value whose payload is
`None`, an empty string, `false`, zero, or an empty collection remains
`NativeSlot::Value`. `get` performs native local-or-global fallback; `get_local`
does not. `swap_local` must return the prior slot after installing the new one,
including `Unset` identity. This is deliberately more precise than the
`Option<T>` convenience shape in the wrapper contract; the wrapper may map
`Unset` to its hook's `None` only after the provider operation succeeds.

`NativeValue` handles must be owned or reference-counted across the boundary.
The contract requires:

* no borrowed pointer returned from a provider call without an explicit owner
  that outlives the Rust use;
* clone/copy operations preserve native object identity and equality/hash
  behavior required by cache keys;
* destruction uses the allocator and thread/GC rules of the native provider;
* conversion failures retain the native error and do not partially mutate
  global/local state; and
* a provider shutdown either outlives every handle or explicitly invalidates
  the provider and returns a stable `ProviderUnavailable` error.

The provider's public error model should distinguish at least:

```text
ProviderUnavailable / NotConnected
InvalidConfigId
InvalidContextArity { family, expected, actual }
NativeValueConversion { operation, detail }
ThreadViolation / LifetimeViolation
NativeFailure { operation, detail }
```

An adapter may add structured source error codes, but it must not turn a
native failure into a fabricated default. `Send`/`Sync` bounds on the trait
are intentionally pending the adapter's actual synchronization proof. If a
global Rust singleton exposes the provider across threads, its implementation
must prove both process-global synchronization and current-thread-local access;
the wrapper must not add a second TLS layer to compensate.

## Cache and caller coupling

The storage boundary is observable beyond `config.py`:

* `jax/jaxlib/pjit.cc` uses `JitConfigs()` in the call signature and cached
  hash (the `CallSignature::configs` field is declared in
  `jax/jaxlib/jax_jit.h`). Registration order, metadata filtering, and native
  value hash/equality therefore affect compiled-cache reuse.
* `jax/jaxlib/jax_jit.cc` exposes config-backed state setters, while
  `jax/jaxlib/py_values.cc` reads `enable_x64_state->Get()` in
  `GetEnableX64`. The Rust x64 hook must connect to the live provider/native
  state; it must not hard-code false or silently maintain a disconnected copy.
* Python callers such as `jax/_src/linear_util.py`, `util.py`, `cache_key.py`,
  and `core.py` consume trace and jaxpr snapshots. The corresponding Rust
  consumers must use the provider's ordered snapshots, not independently
  re-enumerate Rust states.

The provider therefore is not merely a getter/setter façade. Any extraction
must preserve identity, ordering, metadata inclusion, local fallback, and
snapshot atomicity closely enough that JIT and trace cache keys remain valid.

## Integration shape and current blocker

The existing `jaxlib/config` target is not a usable Python-free Rust ABI: it
is a nanobind extension component and its values are Python objects. A future
neutral C++ extraction may split the storage core from the Python object/GC
adapter and expose a narrow C or C++ boundary implementing the operations above.
That extraction is a proposal only. It must preserve the existing native
storage algorithm and provide explicit declarations for value representation,
allocator/lifetime, exception translation, registration lifetime, and thread
ownership before Rust bindings are written.

The representation of arbitrary config values remains an unresolved design
choice. Options include a closed Rust value enum, an opaque native handle, or a
native value protocol analogous to the user-PyTree problem. No choice is
authorized by this contract, and an adapter must not fake arbitrary Python
objects with a lossy string or JSON encoding. PJRT is not a substitute for
this config boundary.

## Tests and acceptance gates

Source-derived wrapper tests may use a deterministic test provider, but they
only validate wrapper sequencing and typed conversion. They should cover:

1. registration order and all three metadata bits;
2. global/local/unset transitions, including `Value(None)` versus `Unset`;
3. nested `swap_local` restoration, LIFO guards, and panic/early-return drop;
4. a global update while a local value is active;
5. independent local values on two threads and unchanged global fallback;
6. ordered JIT/trace/jaxpr snapshots and exact tuple-arity errors;
7. identity/hash preservation for opaque values; and
8. native error propagation without mutation or default substitution.

The real integration gate is separate and cannot be satisfied by those mocks.
It requires the linked native adapter, with no Python runtime or bridge, and
must exercise global/local operations, unset cleanup, concurrent threads,
snapshot ordering, JIT-cache configuration changes, native error paths, and
sanitizer/cleanup coverage where available. Until that gate is met, native
configuration is an explicit capability gap; a Rust default is not evidence of
native compatibility.

## Implemented wrapper slice (provider still required)

The bounded Rust wrapper in `src/_src/config.rs` now keeps the source-facing
state handle raw: `State<P>::value`, `get_global`, `get_local`, `set_global`,
`set_local`, and `swap_local` forward the provider's `P::Value`/`NativeSlot`
without selecting a closed value universe. `set`/`Config::update` are the
source `_set` path: the optional parser receives the original opaque value,
then the provider is mutated, then the fallible global hook receives the
parsed value. Raw `set_global` intentionally bypasses parser and hook, as the
inherited native `Config::SetGlobal` operation does.

`NativeConfigCodec<P, T>` supplies explicit typed convenience methods
(`typed_value`, `typed_global`, `typed_local`, `set_typed`, and `with_typed`);
typed decoding is never performed before the source parser. The bool factory
parser invokes a `SourceTruthiness` protocol on the original provider value,
so custom truthiness and its error remain available. Enum factories similarly
canonicalize a provider value through a verified codec. The first three
states reuse the existing dtype enums and register in source order:
`jax_explicit_x64_dtypes`, `jax_numpy_dtype_promotion`, then `jax_enable_x64`.

Hooks are fallible and preserve an error source chain. Mutation occurs before a
hook, so a hook failure does not roll back the already-updated native value.
Context-manager restoration has an explicit fallible `finish`; `Drop` performs
best-effort restoration because Rust `Drop` cannot return an error. This
best-effort path is an active parity gap and is not presented as equivalent to
an error-returning Python `__exit__`. If an enter hook fails or panics after
the native swap, the manager records the previous slot but does not enable
automatic Drop restoration, matching Python's lack of an automatic `__exit__`
call after failed `__enter__`; an explicit `finish` remains available for
manual restoration. `finish` disables automatic Drop before provider restore
or hook calls, preventing retries or a second panic during unwinding. Native
`Unset` remains distinct from a valid native `None` payload in storage; the
provider's `is_none` protocol makes both appear as source `None` to thread-local
hooks, matching Python callback semantics.

Enum-class parsers use a source-aware provider-value codec. Strings are passed
to the enum constructor and preserve its invalid-value/class diagnostic;
exact enum instances are accepted and can run `extra_validator`, while the
source string branch returns before that validator. Other provider values
retain their source `str(value)` text and source type text in the
TypeError-shaped diagnostic. In the public `SourceEnumInput::Other` codec,
the field historically named `repr` therefore means source `str(value)` text,
not Rust `Debug` output or Python `repr(value)`; invalid string constructor
errors may still use Python-style `repr` for the input string. This avoids a
generic `TryInto` conversion message or a closed lossy dynamic-value model.

The provider trait does not force `Send`/`Sync` on opaque values or providers.
A concrete native adapter may add those bounds after proving its own
cross-thread/global and current-thread-local guarantees. No production Rust
TLS or global value implementation is included.

No source, Cargo, native build, graph, or index changes are part of this
contract.
