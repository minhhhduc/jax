# Dtypes core author report

Scope: bounded translation of the dtype metadata/promotion foundation from
`jax/jax/_src/dtypes.py` at JAX 0.12.1 (`f89b64d…`). The implementation and
focused tests are limited to `src/_src/dtypes.rs` and
`tests/dtypes_test.rs`; the coordinator-authorized shared export is the one
`pub mod dtypes;` line in `src/_src/mod.rs`.

## Implemented

- Closed `DType` catalog covering builtin, sub-byte, ml_dtypes float, complex,
  `float0`, and string metadata, with names, categories, widths, and
  `supports_inf` behavior.
- `DtypeConfig` carries x64 mode, explicit-x64 policy, NumPy promotion mode,
  and provider-visible available dtype entries. Optional catalog names do not
  automatically participate in promotion when omitted by a provider.
- Weak host scalar nodes remain distinct from strong dtype nodes.
- x32 canonicalization, explicit-x64 Allow/Error/Warn behavior, and warning
  delivery through `deprecations::warn_with_category`.
- Standard/strict promotion lattice, least-upper-bound errors, weak result
  flags, numeric conversion helpers, subtype/kind checks, item-size metadata,
  safe casts, and concrete extended-dtype rules.
- `DType -> effects::DtypeValue` conversion and use of the existing
  `effects::ShapeDim`/`ShapeDtype` protocol; no parallel shape/dtype erasure
  was introduced.

## Focused verification

- `cargo test --test dtypes_test`: 9 passed, 0 failed.
- `cargo test --lib dtypes::tests`: 3 passed, 0 failed.
- `cargo clippy --test dtypes_test -- -D warnings -A clippy::collapsible-if -A clippy::manual-pattern-char-comparison`: passed. The two allowances are required by concurrent OMPI cluster code; no dtype lint remains.
- `rustfmt --edition 2024 --check src/_src/dtypes.rs tests/dtypes_test.rs`: passed.
- `cargo fmt --all -- --check` reaches concurrent OMPI files and reports their
  formatting differences; no cluster files were modified here.
- The singleton strong `Int64` regression under default x32 now returns
  `Int32`, matching source `result_type` canonicalization.

## Active remainder

NumPy-style coercion aliases/structured dtype rejection, canonicalize-value
registries, array values, tracing/core abstract values, native ml_dtypes
storage, backend lowering, public exports, and config context management
remain active provider work. This slice does not claim full `dtypes.py`
translation or native numerical behavior.

