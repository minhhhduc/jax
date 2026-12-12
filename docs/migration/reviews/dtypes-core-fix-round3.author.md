# Dtypes core round-3 fix report

Status: bounded source-backed follow-up, 2026-12-11.

Scope remains src/_src/dtypes.rs, tests/dtypes_test.rs, dtype-specific
contract/map rows, and this report. No config, Cargo, native, graph, or
unrelated macro files were changed.

## Fixes

- Added executable all-weak standard and strict promotion checks for int+float
  and int+complex; each preserves the source weak result.
- Added source-specific decorator map rows for every pinned dtypes.py
  @export site, the private _canonicalize_dtype functools.cache (explicitly
  unmapped), public short_dtype_name functools.cache (implemented cache), and
  private _least_upper_bound cache (active remainder). No generic decorator or
  private cache equivalence is claimed.
- Reworked safe_to_cast around source dtype extraction for both operands:
  explicit Strong values use the x64 policy, ArrayDType values preserve array
  origin, weak scalars resolve to configured default dtypes, and ExtendedDType
  values retain complete identity. Equality is checked before promotion, then
  the output dtype is passed as a strong result input as in the source.
- Added safe-cast coverage for array output, weak input/output, identical and
  unequal extended values, strict same-dtype/differing-dtype behavior, and
  explicit-x64 error propagation.
- Direct promote_types remains raw direct-LUB behavior.
- Corrected to_floating_dtype to follow the source finfo component behavior:
  complex32/bcomplex32 become float16/bfloat16, complex64/complex128 become
  float32/float64, and unsupported int1/int2/uint1/uint2/float0/string inputs
  return typed invalid-dtype errors. to_complex_dtype retains its source
  complex64 fallback behavior.

## Verification

- cargo check --lib --message-format short: passed.
- cargo check --tests --message-format short: passed.
- cargo test --test dtypes_test: 21 passed, 0 failed, including complete
  conversion-table branch coverage.
- cargo test --lib dtypes::tests: 3 passed, 0 failed.
- cargo check --tests --message-format short: passed.
- cargo clippy --all-targets -- -D warnings: passed.
- rustfmt --edition 2024 --check on owned dtype/test/macro files: passed.
- cargo fmt --all -- --check is blocked only by an unrelated formatting
  difference in concurrent src/macros/_src/custom_api_util.rs; no file owned
  by this slice is involved.

