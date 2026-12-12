# Core IR identity/provider slice

Status: implemented bounded Slice A identity/provider frontier. The broader
`core-ir.md` contract remains active; this file records only this worker's
source mapping and verification evidence.

## Source mapping

Baseline JAX 0.12.1 (`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`):

- `jax/_src/core.py:490-504`, `Var`: `src/_src/core.rs::Var`.
- `jax/_src/core.py:513-519`, `DropVar`: `src/_src/core.rs::DropVar`.
- `jax/_src/core.py:1781-1859`, `AbstractValue`: `src/_src/core.rs::AbstractValue`.
- `jax/_src/core.py:510`, `gensym = lambda: Var`: `src/_src/core.rs::gensym`.

No Jaxpr, Literal, DebugInfo, SourceInfo, primitive evaluator, array provider,
or native interner was added. Those dependencies remain active frontiers.

## Rust adaptations

`Var` owns an `Arc` allocation containing a type-erased abstract-value handle.
Cloning a variable aliases the same allocation, while each constructor call
allocates a fresh identity. The allocation address is the runtime identity
adapter for Python's `id(self)`; no process-global gensym counter is used.
The aval is behind `RwLock`, preserving source-permitted mutation across
aliases. `Var` equality and hashing use that same allocation identity.
`DropVar` wraps the same identity-bearing representation with an
explicit drop predicate, `_` display/debug output, and context-independent
pretty printing.

`AbstractValueRef` is the shared-handle boundary. Source self-defaults are
implemented on that handle, so weak-type/manual-axis no-ops, normalization,
and `lo_ty` return the exact existing allocation even when a provider's own
clone operation would not. Concrete providers can opt into weak-type,
manual-axis, `lo_ty`, and leading-axis overrides through explicit hooks, so
metadata-changing implementations remain possible. Provider stringification is fallible and retains
`SourceError` class/message/cause. Required overrides retain the source
`NotImplementedError` class and exact `must override` text; arity failures
retain the source `ValueError` unpacking text. Rank, sharding, and value-space
arithmetic report `CoreIrError::UnsupportedProvider` with the source provider
operation name; they do not invent eager numerical behavior.

`FlatTreeProvider` is an explicit flatten/unflatten boundary. `raise_val2`
calls provider unflattening and `lower_val2` lowers before provider flattening,
returning `FlatTreeValues` with provider-owned metadata. No flat-vector alias
is presented as a tree implementation. `CoreIrValue` is an owned, Python-free
type-erased value boundary for these provider methods.

## Verification

- `cargo fmt --all -- --check`
- `cargo test --test core_ir_test` (6 passed)
- `cargo clippy --test core_ir_test -- -D warnings`

The focused tests cover fresh identity, clone aliasing, mutable aval sharing,
DropVar predicate/repr/pretty-print behavior, constructor-valued `gensym`,
source errors and fallible repr/name boundaries, flat-tree call order, and
reentrant provider destruction after the write lock is released.
