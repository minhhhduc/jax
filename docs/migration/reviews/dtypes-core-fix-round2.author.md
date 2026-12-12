# Dtypes core round-2 fix report

Status: implementation follow-up to dtypes-core-fix-round1 review, 2026-12-11.

Scope is limited to src/_src/dtypes.rs, tests/dtypes_test.rs,
src/macros/_src.rs, src/macros/_src/dtypes.rs, the dtypes contract, and this
new report. No config, Cargo, native, core, typing, graph, or cluster files
were changed.

## Fixed findings

- Explicit Strong inputs now pass through
  canonicalize_explicit_dtype_with_name(..., Some("dtype")) at the shared
  lattice_result_type front door. Warn uses the shared UserWarning provider,
  Error returns DtypePromotionError::Dtype(DtypeError::ExplicitX64Unavailable),
  and ArrayDType inputs remain uncanonicalized.
- promote_types remains a direct raw LUB path and does not apply explicit dtype
  canonicalization.
- DtypePromotionError preserves the source error family and Error::source
  chain instead of flattening dtype errors into promotion text.
- Weak flags are suppressed for bool outputs on singleton, repeated, all-weak,
  and mixed result paths, matching source out_dtype != bool_ behavior.
- Float0 and String remain closed-catalog metadata tags but are hidden from the
  source public kind helper surface; isdtype/issubdtype return false for those
  unsupported public categories.
- All included dtype functions now have forwarding bang macros in
  jax::macros::_src::dtypes. Macro arguments are forwarded once in source
  order; an explicit side-effect/count test covers this.
- short_dtype_name now has an actual OnceLock/Mutex cache keyed by complete
  builtin or extended dtype value/owner identity. The contract maps source
  @export to preserved pub functions and source functools.cache to this
  implemented bounded cache.

## Tests added

The focused suite now covers explicit Strong singleton/repeated Warn and Error
behavior, direct promote_types distinction, bool weak-flag suppression,
unsupported public kind categories, macro argument evaluation, and the full
function/bang forwarding surface.

## Verification status

Current focused results after the config worker restored compilation:

- cargo test --test dtypes_test: 18 passed, 0 failed.
- cargo test --lib dtypes::tests: 3 passed, 0 failed.
- cargo clippy --all-targets -- -D warnings: blocked only by five unrelated
  config.rs lints (wrong-self-convention and type-complexity).
- cargo clippy --all-targets -- -D warnings -A clippy::wrong-self-convention
  -A clippy::type-complexity: passed; no dtype or macro diagnostics.
- cargo fmt --all -- --check: blocked only by concurrent config.rs and
  src/_src/mod.rs formatting changes; owned dtype/test/macro files are
  rustfmt-clean.

