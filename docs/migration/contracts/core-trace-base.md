# Core `Trace` base contract

Status: implementation-ready bounded contract for the source base class only,
2026-12-12. The source authority is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, primarily
`jax/jax/_src/core.py:796-844`. This contract does not implement a tracer,
primitive dispatch, an eager fallback, a native thread-local context, or any
derived interpreter.

## Current delivery decisions

The reviewed bounded implementation uses concrete-owner `TraceBase<O>`,
`TraceOwner`, `TraceRef<O>`, and `TraceWeak<O>` with the same owner allocation.
The heterogeneous `TraceObject` sketches below are future interface proposals,
not an approved final Primitive/tracer dispatch ABI.

`main` returns an arbitrary tag value, including false and zero. The current
`TraceTagValue = Arc<dyn Any>` metadata handle deliberately has no blanket
Send/Sync requirement. It is not restricted to the source `TraceTag` class.
The property macro, derived interpreter dispatch, and native trace context
remain active. See `core-trace-state.author.md` and its independent review for
the actual implemented API and checks.

## Source-defined behavior

`Trace` uses `__slots__ = ("__weakref__", "_invalidated", "_weakref",
"requires_low")`. Its constructor, including when called by a derived trace,
performs these operations in order:

1. `_invalidated = False`;
2. `_weakref = weakref.ref(self)`, where the referent is the same concrete
   derived object, not a separately allocated base object; and
3. `requires_low = True`.

The base methods have the following exact contracts:

| Source method | Required behavior |
| --- | --- |
| `stage_value(val)` | Raise `NotImplementedError("must override")`. Do not return `val` or evaluate it. |
| `process_primitive(primitive, tracers, params, /)` | Raise the same typed error and exact message. The value/primitive/ordered-parameter ABI is a future provider boundary. |
| `invalidate()` | Set `_invalidated` to `True`. |
| `is_valid()` | Return `not _invalidated`. |
| `__repr__()` | Return the concrete class's short name (`self.__class__.__name__`). |
| `process_custom_jvp_call(...)` | Raise `NotImplementedError` with `f"{type(self)} must override process_custom_jvp_call to handle custom_jvp primitives"`. |
| `process_custom_vjp_call(...)` | Raise `NotImplementedError` with `f"{type(self)} must override process_custom_vjp_call to handle custom_vjp primitives"`. |
| `full_raise(x)` | Return the exact same object/value `x`, without provider dispatch. |
| `main` | Return `getattr(self, "tag", None)`: missing `tag` is `None`; only `AttributeError` is suppressed, while other provider errors propagate. |

All of these failures are source `NotImplementedError` and must map to the
existing typed `SourceErrorClass::NotImplementedError`. The message for the
first two methods is exactly `must override`; do not use the existing
`CoreIrError::NotImplemented { method }` display as a substitute when that
would add or lose text. The custom-call messages include the source type
representation, which Python formats as `type(self)`, followed by the exact
method-specific suffix above.

The source `TraceTag` class is a separate dependency. Each construction has a
distinct object identity used by interpreter code with `is`, while its source
`__eq__` accepts another `TraceTag` and its hash is class-based. A Rust tag
handle must not conflate identity matching with any source-level equality or
hash adaptation.

## Callers and derived-trace evidence

The pinned source directly establishes these consumers:

- `Primitive.bind_with_trace` reads `trace.requires_low`, optionally calls
  `Primitive.to_lojax` under the trace, and otherwise calls
  `trace.process_primitive` (`core.py:681-684`).
- `Tracer` stores its `_trace` and `Primitive.bind` rejects a tracer whose
  `is_valid()` is false (`core.py:663`).
- `custom_derivatives.py:387` and `:1183` call the custom-JVP and custom-VJP
  trace hooks with keyword-only `symbolic_zeros` and, for VJP, `out_trees`.
- `TracingContext.set_trace` stores both a strong trace and its `_weakref`
  (`core.py:1380-1408`). Leak checking invalidates the trace, drops the strong
  local, and inspects the weak referent (`core.py:1435-1448` and `1548-1558`).
- `unsafe_get_trace_state` exposes that weak state (`core.py:4489-4503`), so a
  weak reference to a separate base allocation would be observably wrong.

The direct derived classes are `JaxprTrace`, `DynamicJaxprTrace`, `BatchTrace`,
`JVPTrace`, `LinearizeTrace`, `RematTrace`, and `ShardMapTrace`. Their
constructors call `super().__init__()` and then commonly set
`requires_low = False`; therefore this is shared mutable state, not a copied
constructor option. `LinearizeTrace` exposes a tag through its tangent trace.
`DynamicJaxprTrace.invalidate` deliberately does not call `super().invalidate()`
and clears its frame instead. A Rust provider interface must permit that
source-defined override rather than unconditionally forcing base invalidation
from every derived cleanup operation.

The derived methods also prove that the base defaults are real extension
points: each interpreter supplies its own `stage_value` and
`process_primitive`, and the relevant interpreters supply custom-JVP/custom-VJP
handlers. Their values include tracers, avals, primitive callbacks, and
ordered parameter mappings that are not represented by the current bounded
Rust core ABI.

## Smallest Rust representation

Use one identity-bearing allocation for each concrete trace. A suitable shape
is:

```text
TraceBase {
    invalidated: Cell<bool>,
    requires_low: Cell<bool>,
    weak: Weak<dyn TraceObject>,
}

TraceRef(Arc<dyn TraceObject>)
TraceWeak(Weak<dyn TraceObject>)
```

`TraceObject` is an object-safe provider implemented by each concrete derived
trace and owns its `TraceBase` inline. Construct a concrete object with
`Arc::new_cyclic`, initialize the base weak field from that same allocation,
then coerce the `Arc<ConcreteTrace>` to `Arc<dyn TraceObject>`. `TraceRef::weak`
returns the precomputed weak handle. `TraceRef::same_identity` can use
`Arc::ptr_eq`; upgrading the weak handle must recover the same concrete trace
allocation. Do not allocate `Arc<TraceBase>` and `Arc<DerivedTrace>` separately:
that makes the source `_weakref` point at base state rather than at the
derived trace identity.

The base state may use `Cell<bool>` because trace state is owned by the active
thread and this preserves the existing non-`Send`/non-`Sync` frontier. An
`AtomicBool` is also valid if a later provider requires cross-thread access, but
the base trait must not impose `Send + Sync` on every trace provider merely
because `Arc` is used for identity. The existing Rust `Primitive` and IR
handles establish `Arc`/pointer identity; the config context manager already
uses a `Rc` marker to prevent accidental thread transfer. No global trace
registry or process-wide weak map is needed.

The base-facing handle should provide:

```text
TraceRef::invalidate()             // provider may override; base default sets true
TraceRef::is_valid() -> bool
TraceRef::requires_low() -> bool
TraceRef::set_requires_low(bool)
TraceRef::weak() -> TraceWeak
TraceRef::full_raise<T>(value: T) -> T
TraceRef::main() -> Result<Option<TraceTagValue>, SourceError>
TraceRef::source_name() -> String  // source short class name / repr
```

`full_raise` is an inherent generic identity function, not an object-safe
provider method. The default `invalidate` implementation mutates the shared
base state; a concrete provider may replace it to preserve source overrides
such as `DynamicJaxprTrace`. `is_valid` reads the shared state unless a later
derived contract establishes an explicit override.

## Provider and diagnostic interface

The object-safe provider should expose source metadata and attribute lookup
independently from the unresolved dispatch payloads:

```text
TraceObject::base() -> &TraceBase
TraceObject::source_name() -> &str                 // e.g. "JaxprTrace"
TraceObject::source_type_repr() -> String          // e.g. "<class '...'>"
TraceObject::tag() -> Result<Option<TraceTagValue>, SourceError>
TraceObject::invalidate_override()                 // optional replacement
```

`main()` calls `tag()`. It converts only an `AttributeError` result to
`Ok(None)`, returns `Ok(Some(tag))` unchanged, and propagates every other
`SourceError` class/message/cause unchanged. A missing tag should be
represented as `Ok(None)` when the concrete provider can state that directly.
Do not catch all errors as if they were missing attributes.

`source_name()` supplies the short class name used by `repr`. Custom default
diagnostics must use `source_type_repr()` rather than Rust's
`std::any::type_name`, because Rust module paths are not the source Python
`type(self)` representation. For a source-shaped concrete provider, its type
representation is implementation metadata and must be explicitly supplied;
the base default is the representation of `jax._src.core.Trace`.

The default provider helpers must produce these typed errors without invoking a
callback:

```text
SourceError(NotImplementedError, "must override")
SourceError(NotImplementedError,
  "<source type> must override process_custom_jvp_call to handle custom_jvp primitives")
SourceError(NotImplementedError,
  "<source type> must override process_custom_vjp_call to handle custom_vjp primitives")
```

The final `stage_value`, `process_primitive`, and custom-call method signatures
remain a provider ABI decision. They must preserve source argument order,
keyword names/options, callback output identity, and typed errors once the
tracer/aval/primitive/value types are available. They must not be erased to a
host scalar, `CoreIrValue` merely for convenience, or an eager primitive
evaluation. A future object-safe dispatch trait can be layered on
`TraceObject`; it must retain the same concrete `Arc` allocation and default
errors described above.

## Context and native boundary

`Trace` state and trace context are separate concerns. The source
`TracingContext`, `set_current_trace`, `take_current_trace`, and
`trace_state_strong_ref` use `config_ext` thread-local storage and are also
coupled to axis/config state. Their Rust implementation needs a separate
context contract that preserves stack restoration on success and every error,
strong-vs-weak state, leak checking, and thread ownership. It must not be
folded into `TraceBase`, replaced with a global mutex/registry, or reimplement
C++ configuration/TLS algorithms. Existing Rust config state uses native
providers and an explicit non-`Send` context-manager marker; that is the
relevant thread-safety precedent.

Native tracing/lowering calls (`to_lojax`, backend compilation, and C++ state)
are not part of this base contract. Preserve them behind the future native
provider boundary and do not make a base `Trace` operation appear runnable by
returning an input or fabricating a tracer.

## Independent implementation groups and tests

The following groups can be implemented and reviewed independently:

1. `TraceBase`/`TraceRef`/`TraceWeak` construction, same-allocation weak
   identity, shared `requires_low`, invalidation, validity, and repr.
2. Typed default errors, exact custom-call diagnostics using explicit source
   type metadata, `full_raise` identity, and `main` AttributeError-only
   suppression.
3. A source-shaped `TraceTag` identity handle, keeping source equality/hash
   distinct from interpreter identity comparisons.
4. The eventual dispatch provider ABI for stage/process/custom calls, after
   tracer, aval, primitive, and parameter types are agreed.
5. Thread-local trace context and native config integration, including leak
   checking and restoration; this group must remain separate from base state.
6. Concrete derived traces and their source-specific overrides.

Focused Rust tests for groups 1-3 should use a dummy concrete provider and
assert:

- the upgraded weak handle is pointer-identical to the original concrete
  `TraceRef`, and becomes empty after the final strong handle is dropped;
- clones share `requires_low` and invalidation state;
- defaults are `requires_low == true`, valid, and source-named;
- derived-style mutation to `requires_low == false` is visible through every
  alias;
- `invalidate` changes `is_valid` and no operation silently revalidates it;
- stage/process/custom default errors preserve class, exact message, and
  cause behavior;
- a custom source type representation appears verbatim in both custom-call
  diagnostics;
- `full_raise` returns an identity-bearing value unchanged; and
- `main` returns the tag, maps only `AttributeError` to `None`, and propagates
  other errors with their original class/message/cause.

No test should claim a complete tracing implementation until the dispatch and
context groups are present. There is no required function-like macro for
these receiver methods. The canonical decorator map was inspected: generic
`property` support remains an active macro frontier, and its existing verified
rows cover `Store.val` and `EqualStore.val`, not this `Trace.main` getter.

## Dependency frontier and unresolved choices

Ready from source alone: base defaults, shared mutation, same-concrete-object
weak identity, exact typed failures, repr/type diagnostics, identity
`full_raise`, AttributeError-only `main`, and an override-capable provider
boundary. These do not require a primitive evaluator, arrays, native backend,
GC emulation, or a global trace registry.

The genuinely unresolved choices for root are:

1. The erased callback ABI and ownership for tracers, avals, primitives,
   ordered params, and custom-call functions. Python's dynamic types do not
   select `Fn` vs `FnMut`, lifetimes, or an erased Rust value representation.
2. The concrete object-safe dispatch shape for heterogeneous derived traces.
   `Arc<dyn TraceObject>` with inline base state and `Arc::new_cyclic` is the
   smallest identity-preserving direction; the dispatch extension should wait
   for choice 1.
3. The source metadata supplied for `type(self)` when a Rust provider has no
   one-to-one Python class path. Falling back to Rust type names would change
   the required diagnostics and should be an explicit adaptation decision.
4. Whether any future derived provider is intentionally `Send`/`Sync`. The
   base contract must impose neither bound; native/config thread ownership and
   callback safety should decide this per provider.
5. The trace context/TLS adapter and native config ownership. This is a
   separate implementation choice, not a reason to add global state to Trace.

These questions do not block implementing groups 1-3 with a dummy provider,
provided the implementation keeps the callback methods as typed provider
frontiers and does not introduce eager or Python-backed behavior.

## Evidence limits

The local read-only GitNexus helper identified the upstream `jax` repository at
`D:\\work\\projects\\rust-jax\\jax`, indexed at the pinned commit with
full source retention (1,816 files, 65,337 symbols, 170,934 edges; FTS was
unavailable). Its separate Rust entry is stale at primary commit
`14c24322b94c15829ff400e979fee49b52badd49`; no Rust Trace implementation is
indexed. Direct pinned-source inspection established the Trace methods,
derived classes, and callers above. The connected MCP store was not treated as
Rust or upstream evidence, and no graph/index state was changed.

No Python execution, production prototype, Cargo change, graph mutation, or
commit/push was performed for this research contract.
