# Dtypes core round-4 fix report

Status: bounded source-backed follow-up, 2026-12-11.

Scope remains src/_src/dtypes.rs, tests/dtypes_test.rs, the dtype contract, and
this report. No config, Cargo, native, graph, or unrelated files changed.

## Fix

The source to_floating_dtype delegates unsupported inputs to
ml_dtypes.finfo, whose NumPy-compatible failure is ValueError-family
"data type ... not inexact", rather than the dtype-coercion InvalidDtype
family. Added DtypeError::Finfo(FinfoValueError), preserving the provider
message and an Error::source chain to the typed inner ValueError adapter.
InvalidDtype remains unchanged for canonicalization and other type-like
invalid paths. No to_complex_dtype fallback or conversion mapping was changed.

The negative conversion tests now assert every represented unsupported branch
(int1, int2, uint1, uint2, float0, string), including dtype identity,
"not inexact" wording, ValueError-family variant, and source-chain cause.

## Verification

- cargo check --tests --message-format short: passed.
- cargo test --test dtypes_test: 21 passed, 0 failed.
- cargo test --lib dtypes::tests: 3 passed, 0 failed.
- cargo clippy --all-targets -- -D warnings: passed.
- rustfmt owned dtype/test/macro checks: passed.
- cargo fmt --all -- --check: passed.

Provider/source evidence: NumPy finfo documents complex inputs returning their
real component dtype and raises the "data type ... not inexact" ValueError for
non-inexact inputs; ml_dtypes publishes the complex32/float16 and
bcomplex32/bfloat16 type relationships. The Rust branch is limited to those
source-defined metadata/error semantics and does not fabricate provider
storage.

