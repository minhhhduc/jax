# Dtypes core follow-up report

Status: bounded review fixes, 2026-12-11.

This follow-up addresses the independent review findings against the pinned JAX
0.12.1 dtypes source. Scope remains src/_src/dtypes.rs,
tests/dtypes_test.rs, the dtypes migration contract, and the authorized macro
facade src/macros/_src.rs plus src/macros/_src/dtypes.rs. No Cargo, native
kernel, config implementation, core, typing, graph, or cluster files changed.

## Source-backed changes

- Added ArrayDType and DTypeInput::Array to distinguish an explicit strong
  dtype specifier from an already-created array/literal descriptor. Array
  origin preserves an existing x64 dtype; weak results still canonicalize to
  the configured default kind.
- Added DtypeResult (builtin or ExtendedDType), source-named
  lattice_result_type support for identical extended values, and explicit
  lattice_builtin_result_type for old builtin-only callers. Unequal extended
  values reject implicit promotion rather than collapsing by display name.
- Added ExtendedDTypeOwner operations and bounded PrimalTangentDType metadata.
  Concrete owner type and values participate in identity/equality; no generic
  opaque backend or universal subclass behavior is fabricated. DtypeResult can
  feed the existing effects::DtypeValue identity wrapper.
- Added result_type_with_weak_flag and retained result_type's weak result
  handling. Existing explicit Strong inputs are canonicalized under x32;
  ArrayDType inputs are not.
- Added provider-availability checks before singleton/repeated promotion
  shortcuts. Optional int1/uint1 standard-lattice edges are inserted only
  when the provider catalog includes them.
- Corrected to_inexact_dtype to match the source table: int1/int2/uint1/uint2
  are no longer promoted to float32.
- Added source function context to explicit-x64 warning/error diagnostics.
  UserWarning, stacklevel 4 delivery, and shared warning-filter Error
  promotion are covered through deprecations::warn_with_category.
- Added source-shaped bang macros for result_type, promote_types, and
  short_dtype_name. They forward to canonical functions and do not duplicate
  metadata or promotion logic.
- Updated the contract and added focused tests for all of the above.

## Verification

cargo test --test dtypes_test: 16 passed, 0 failed.

The suite now covers x32/x64 defaults, explicit-vs-array origin,
weak-result flags, provider omission for singleton and repeated values,
optional int1 edges, narrow conversion boundaries, extended owner/value
identity, source diagnostics and warning promotion, shared effects metadata,
and function/bang macro parity.

The config-state contract was only documentation work. It now records the
native config_ext.Config constructor/GetGlobal/GetLocal/SetLocal/SwapLocal and
native trace-context boundary as a required provider seam; it does not claim
a Rust std TLS implementation or a translated config runtime.

