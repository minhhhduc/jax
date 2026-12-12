# Dtypes core round-5 fix report

Status: bounded source-backed follow-up, 2026-12-11.

Scope remains src/_src/dtypes.rs, tests/dtypes_test.rs, the dtype contract, and
this report. No config, Cargo, native, graph, or unrelated files changed.

## Fix

Pinned FinfoValueError provider displays now preserve the exact scalar
representations established by the ml_dtypes/NumPy source path:

- int1/int2/uint1/uint2 use ml_dtypes scalar class representations;
- float0 uses the zero-width NumPy void scalar representation;
- string uses the provider's str scalar representation.

The six negative tests assert literal complete messages and the outer error
display, while retaining the existing typed Finfo family and source chain.
InvalidDtype coercion errors remain unchanged.

## Verification

- cargo check --tests --message-format short: passed.
- cargo test --test dtypes_test: 21 passed, 0 failed.
- cargo test --lib dtypes::tests: 3 passed, 0 failed.
- cargo clippy --all-targets -- -D warnings: passed.
- rustfmt owned dtype/test/macro checks: passed.
- cargo fmt --all -- --check: passed.

