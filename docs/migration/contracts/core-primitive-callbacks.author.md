# Primitive callback implementation slice

Status: implemented batches A and B only; bind/trace and automatic callable
registration remain active frontiers.

The implementation follows the pinned JAX 0.12.1 `core.Primitive` methods
(`core.py:686-715`) through the approved raw Rust ABI:

```text
Arc<dyn Fn(&[CoreIrValue], &JaxprParams)
    -> Result<CoreIrValue, CoreIrError> + Send + Sync + 'static>
```

Each concrete `Primitive` stores callback handles in a lock separate from its
metadata. Registration stores a clone and returns the original `Arc` handle.
Replacement drops the prior handle after releasing the callback lock. Direct
invocation snapshots the selected callback, releases the lock, creates a new
ordered keyword mapping by shallow-cloning its `CoreIrValue` handles, and only
then calls user code. `get_bind_params` remains the identity-preserving
pass-through.

`def_impl` and direct effectful abstract evaluation preserve the raw callback
return handle. Effect-free abstract evaluation pairs the raw value with a
single cached `CoreIrValue` containing the borrowed static `no_effects`
collection. Generic effectful evaluation constructs a new effect set only
after callback success and inserts a `GenericEffect` for the current
primitive. The generic policy is metadata, so registration does not create a
primitive/callback ownership cycle. No `multiple_results` interpretation or
raw payload coercion occurs here.

The function and function-like macro forms share the same helpers. Focused
tests cover callback identity and laziness, insertion order and fresh keyword
aliases, arbitrary raw payloads, effect/error phase ordering, exact default
diagnostics, callback/drop re-entry, and macro parity.

The source decorator use of these setters is recorded, but the Rust attribute
macro, extracted callable getter, module-registration, bind, trace, lowering,
and `to_lojax` designs remain active. This slice does not claim those APIs or
the complete `Primitive` class.
