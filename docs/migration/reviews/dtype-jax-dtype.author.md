# `jax_dtype` frontend fix report

Status: bounded implementation follow-up, 2026-12-11.

## Scope

This change is limited to the source-backed `jax_dtype` explicit-strong input
case:

* `src/_src/dtypes.rs`: preserve `DTypeInput::Strong` unchanged in
  `jax_dtype`.
* `tests/dtypes_test.rs`: add literal regression assertions for `Int64`,
  `Uint64`, `Float64`, and `Complex128` under x32 and x64 configurations and
  `Warn`, `Error`, and `Allow` explicit-x64 policies.
* `docs/migration/contracts/dtype-input-coercion.md`: record the complete
  input/coercion/cache boundary and the still-active provider work.

No lattice, safe-cast, canonicalization helper, config, native, cache, or
Cargo behavior was broadened.

## Source basis

Pinned JAX 0.12.1 `jax/jax/_src/dtypes.py:288-300` handles `jax_dtype` in
this order: `None` selects the default float dtype, extended dtypes pass
through, builtin scalar classes use `_DEFAULT_TYPEMAP`, and all remaining
objects go to `np.dtype(obj, align=align, copy=copy)`. It does not call
`canonicalize_dtype` for an explicit NumPy dtype object. The old Rust `Strong`
arm did call `canonicalize_dtype`, narrowing 64-bit metadata under x32.

The fix therefore returns `DTypeInput::Strong(dtype)` as supplied. Explicit
x64 policy remains owned by the existing explicit-canonicalization and lattice
front doors until their separate contract is approved.

## Verification

The regression was observed failing before the production edit with
`Strong(Int32)` returned for an explicit `Strong(Int64)` under x32. After the
one-arm change:

* `cargo test --test dtypes_test jax_dtype_preserves_explicit_strong_dtype_metadata` — passed.

The full targeted dtype suite and workspace checks remain coordinator-level
verification for the combined worktree.

## Untranslated remainder

The source `align`/`copy` provider constructor, raw NumPy object/structured and
non-native-endian dtype descriptors, exact scalar class/value origin handling,
provider-backed `dtype`/`check_and_canonicalize_user_dtype`, and the source
canonicalization/LUB caches remain active. No Python runtime or NumPy oracle is
introduced.

