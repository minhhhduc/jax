# Typing protocols fix round 1 review

Status: bounded re-review of the four findings in
`docs/migration/reviews/typing-protocols.review.md` against the pinned JAX
0.12.1 source (`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`). Scope is
`src/_src/typing.rs`, `tests/typing_test.rs`, and the public typing re-exports.
The runtime checker, native/provider owner, `ArrayLike`, basearray operations,
and owner-backed symbolic dimensions remain active and are not reviewed as
missing implementation here.

## Prior findings

All four prior findings are addressed; no new typing-specific fidelity finding
was identified.

1. `DeprecatedArg` now stores an `Arc<()>` identity. `new()` and `default()`
   allocate fresh identities, `Clone` aliases the same identity, and equality
   and hashing use the allocation identity rather than the constant
   representation. `Debug`, `Display`, and `repr()` remain exactly
   `Deprecated`. The regression covers fresh/default instances, clone aliasing,
   unequal identities, equal alias hashes, and distinct hashes.
2. `DLDeviceType` now exposes the exact source member paths
   `kDLCPU`, `kDLCUDA`, `kDLCUDAHost`, `kDLROCM`, `kDLROCMHost`, `kDLTPUHost`,
   and `kDLOneAPI`, and the focused test compiles and exercises all seven.
3. `TryFrom<BigInt>` and `TryFrom<&BigInt>` share one non-narrowing path;
   `TryFrom<i32>` is only an adapter. Unknown errors retain the original
   `BigInt` and display `<value> is not a valid DLDeviceType`. Tests cover
   `99`, positive `2^200`, and negative `-2^200`.
4. `SupportsShape` has both `Cow::Owned` and `Cow::Borrowed` fixtures, and the
   owned fixture's failing getter preserves a nested source error. Provider
   construction remains getter-free until explicit resolution; the test checks
   zero then one getter call, `Arc` identity, and the provider error source.

The public `typing::DType` and `typing::ExtendedDType` re-exports resolve to
the existing metadata types; no duplicate dtype catalog or generic runtime
`Any`/VM was introduced. `provider_dtype` is a Rust-only lazy resolution
helper, not a Python coercer, so R-10/R-11 function/macro forms do not expose
a gap in this source union/protocol chunk. No generic runtime protocol
predicate or fake array implementation was added.

## Verification

Final verification snapshot completed **2026-12-11 02:53:21 +07:00**. The
workspace was settling owner-backed shape changes during an earlier clippy
attempt; the final commands below were rerun after that transient state.

Commands run during this review:

- `cargo test --test typing_test` — **5 passed, 0 failed**.
- `cargo check --lib` — passed.
- `cargo test` — passed: all unit, integration, and doc-test targets in the
  current workspace completed successfully, including the five typing tests.
- `cargo clippy --test typing_test -- -D warnings` — passed.
- `cargo clippy --lib --tests -- -D warnings` — passed on the final run with
  no allowances. An earlier concurrent run saw owner-work `core_shape_test`
  symbol errors; rerunning after the workspace settled passed, so this is not
  reported as a typing blocker.
- `rustfmt --edition 2024 --check src/_src/typing.rs tests/typing_test.rs` —
  passed.
- `cargo fmt --all -- --check` — failed only on pre-existing/unowned formatting
  differences in `src/macros/_src/core.rs` and `tests/core_shape_test.rs`; the
  typing files are clean under the focused check.

## Residual scope/evidence

- The static Rust traits intentionally do not claim Python's dynamic
  `runtime_checkable` behavior. Native arrays, host tensors, `ArrayLike`, and
  actual symbolic dimension identity remain active as documented.
- The Rust GitNexus receipt remains the pre-typing 123-file/2,344-node/4,847-
  edge index. No graph refresh was performed, and no source, index, or
  persisted-state file was changed by this review.

