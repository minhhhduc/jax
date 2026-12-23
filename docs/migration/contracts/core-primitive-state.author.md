# Core Primitive state author handoff

Status: implemented bounded state/identity slice, 2026-12-12.

Source authority is JAX 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`jax/jax/_src/core.py:611-734`. This change owns only the construction,
identity, mutable metadata, parameter pass-through, and direct `is_high`
parameter scan of `Primitive`.

## Rust representation

`Primitive` owns an `Arc` allocation containing a locked metadata record.
Cloning a primitive aliases that allocation; constructing another primitive,
including one with the same name, creates a distinct identity. `Eq`, `Hash`,
`Debug`, `Display`, and `repr` use that source identity/name contract.

The five source boolean fields default to `false`:
`multiple_results`, `call_primitive`, `ref_primitive`,
`skip_canonicalization`, and `ref_allocating`. `is_effectful` defaults to
`None` and is stored as `Option<CoreIrValue>`, so `None`, an opaque `false`,
and an opaque zero remain distinct values. Rust uses explicit getters and
setters for the source's mutable instance attributes; aliases and converted
`PrimitiveRef` handles observe the same state. Replaced opaque values are
dropped after releasing the write guard, preserving re-entrant destruction.

`Primitive::as_primitive_ref`, `From<Primitive> for PrimitiveRef`, and
`Primitive::from_primitive_ref` all retain the original `Arc` allocation.
Existing custom `PrimitiveProvider` callers continue through the separate
provider variant of `PrimitiveRef`.

`get_bind_params` returns the exact incoming `JaxprParams` handle. `is_high`
does not inspect avals and scans the insertion-ordered parameter values only
for direct `Jaxpr` values whose `is_high` flag is true; nested tuples are not
traversed. The read guard is scoped before returning from the helper.

## Function and macro forms

The decorator-to-macro lookup was performed in
`docs/migration/decorator-macro-map.md`: `Primitive` construction and these
receiver helpers are ordinary source APIs, not decorators. The shared core
provides `core::primitive`, `primitive_ref`, `primitive_get_bind_params`, and
`primitive_is_high`, with direct function-like forwards in
`macros::_src::core`. No attribute macro is claimed for these non-decorator
APIs.

The broader source functions `bind`, `bind_with_trace`, `def_impl`,
`def_abstract_eval`, `def_effectful_abstract_eval`,
`def_effectful_abstract_eval2`, `def_bind_with_trace`, `impl`,
`abstract_eval`, and `to_lojax` remain explicitly active. This slice does not
choose a callback ABI, tracing representation, eager array behavior, or JIT
placeholder.

## Verification

- `cargo fmt --all -- --check`
- `cargo test --test core_primitive_test`
- `cargo clippy --test core_primitive_test -- -D warnings`
- Existing Jaxpr/IR tests and full workspace checks remain coordinator scope.

Focused tests cover fresh versus clone identity, hash/repr/defaults, aliasing
of every mutable metadata field, `None` versus opaque false/zero, re-entrant
opaque destruction, identity-preserving conversions, custom providers,
insertion order, direct-only Jaxpr scanning, and function/bang parity.
