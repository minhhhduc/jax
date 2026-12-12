# Utility axis/name helper implementation handoff

Status: implemented bounded slice, 2026-12-11. This author note records the
Rust mapping and verification evidence; array consumers and `moveaxis` remain
active.

## Source mapping

| Pinned source | Rust mapping | Status |
| --- | --- | --- |
| `jax/jax/_src/util.py:433-434` `wrap_name` | `src/_src/util.rs::wrap_name` | Pure string formatting; no validation or array dependency. |
| `util.py:455-462` `canonicalize_axis` | `src/_src/util.rs::canonicalize_axis` | Fallible `IndexProtocol`, arbitrary-precision conversion, exact bounds diagnostic, bool rank spelling, negative normalization. |
| `util.py:464-473` `canonicalize_axis_tuple` | `canonicalize_axis_tuple` and `canonicalize_axis_tuple_with_options` | Explicit `AxisInput::{None,Scalar,Sequence}`; ordered fallible visitor; duplicate check only after complete canonicalization; checked `None` range construction. |
| `util.py:475-487` `moveaxis` | Not implemented | Native/array consumer remains active by explicit scope. |

## Protocol and error decisions

`PyIndex` remains unchanged for the previously translated sequence helpers.
Axis conversion uses the new minimal `IndexProtocol` returning
`Result<BigInt, core::SourceError>`. Primitive integers, `bool`, and `BigInt`
have explicit adapters that reuse `PyIndex`; references forward explicitly.
`ShapeDimensionIndex` is an opt-in adapter over the existing
`ShapeDimensionInput`, preserving its `ShapeIndexError` payload and owned
`SourceError` cause without requiring standalone custom indexers to implement
shape/tracer/array methods.

`AxisError::Source` preserves protocol/tracer/provider classes and causes.
Range validation is `ValueError`, a positive `None` rank above `isize::MAX` is
`OverflowError`, and `Vec::try_reserve` failures are `MemoryError`. No generic
VM or dtype taxonomy was added, and no arbitrary allocation cap was introduced.
For the source's existing float shape adapter, its core-provided source message
is retained unchanged; this slice does not invent an axis-specific replacement.

`num_dims`/`ndim` is a `PyIndex` metadata value, not a fallible axis protocol:
the value is compared as `BigInt`, while its lazy `source_repr` is used in the
range diagnostic. Thus axis `True` renders as `1`, but rank `True` renders as
`True`. Negative `None` ranks return `()`, and oversized positive ranks fail
before allocation.

## Function and bang forms

The source helpers are not decorators; the canonical decorator map has no
entry to add. Function-like forwards live in
`src/macros/_src/util.rs` and call the shared functions through `$crate`.
`canonicalize_axis_tuple!` has a two-argument default form and a three-argument
explicit `allow_duplicate` form; both delegate to the same implementation.

## Verification

Focused `cargo test --test util_test` passes 19 tests, including existing
sequence coverage plus custom fallible indexers, first getter failure/order,
post-canonicalization duplicate diagnostics, bool/BigInt/rank behavior,
negative and oversized `None` ranks, exact errors, and function/bang
evaluation-once parity. `cargo fmt --all -- --check`,
`cargo clippy --test util_test -- -D warnings`,
`cargo clippy --lib --tests -- -D warnings`, and the full `cargo test` suite
also pass.

The source graph showed 81 direct `canonicalize_axis` call edges and 8 direct
`canonicalize_axis_tuple` callers. No caller was rewritten in this slice;
translated array, native ownership, and platform frontiers remain active.

