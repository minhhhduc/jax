# Bounded core Trace state implementation

This slice implements only the identity/state portion of JAX 0.12.1
`core.py:796-844`.

## Implemented Rust API

- `TraceBase<O>` stores `invalidated` and `requires_low` atomics plus a weak
  pointer to the same concrete owner allocation.
- `TraceOwner` is a concrete-owner extension trait. It provides source class
  name/type metadata, arbitrary tag lookup, and an overrideable `invalidate`.
- `TraceRef<O>` and `TraceWeak<O>` use one `Arc<O>` allocation. Constructors
  use `Arc::new_cyclic`; no base-state allocation is split from the owner.
- `TraceRef::full_raise` returns its input unchanged.
- `TraceRef::main` returns `Arc<dyn Any>` tag values, preserving arbitrary
  values such as `false` and `0` without imposing `Send + Sync`; only
  `AttributeError` is suppressed.
- Default error builders preserve `NotImplementedError` and exact source
  messages, including explicit source type metadata for custom-call errors.
- `trace_new`/`trace_weak` and their bang facades share the same function core;
  each macro input expression appears once and trailing commas are accepted.

The actual `stage_value`, `process_primitive`, custom-call callback payload,
trace context/TLS, GC/leak machinery, Primitive dispatch, tracers, and derived
interpreters remain active. The slice exposes typed default-error builders
rather than selecting an erased callback ABI or fabricating successful
execution.

## Test contract

`tests/core_trace_test.rs` covers same-owner weak upgrade/expiry, no retained
strong cycle, fresh-versus-clone identity, shared flags, a derived-owner weak
fixture and invalidation override, repr/type metadata, exact default errors,
full-raise identity, generic false/zero tags, AttributeError-only suppression,
provider error preservation, and function/macro evaluation-once behavior.

The canonical decorator map was read before implementation. `main` is a
source property, but no generic property attribute macro is claimed; that
macro remains active and unimplemented.
