# `jax._src.util` axis rank-ordering fix review

Review date: 2026-12-11.

Scope: the frozen fix to `canonicalize_axis_tuple` in
`src/_src/util.rs`, its stateful ordering tests in `tests/util_test.rs`, and
the existing axis/name and sequence regressions. This is a follow-up to
`util-axis.review.md`; no caller, array, native, graph, or Cargo completion is
claimed.

## Findings

No remaining actionable defects found in the bounded fix.

The implementation now probes `ndim` immediately only for `AxisInput::None`,
where `range(ndim)` requires it. Scalar and sequence branches pass the original
rank object to `canonicalize_axis`, which calls the axis/index protocol first
and rank conversion second. The new stateful `CountingRank` fixture genuinely
fails the old eager implementation and verifies that:

- an empty sequence never probes rank;
- a first sequence getter/index failure never probes rank;
- a later index failure retains exactly the rank probes from earlier
  successful canonicalizations; and
- a scalar protocol failure occurs before any rank probe.

Sequence items are still visited in source order, and duplicate detection runs
only after all successful canonicalizations. Existing `SourceError` class,
message, and cause propagation through `ShapeDimensionIndex` are unchanged.
`None` rank handling, bool/BigInt/negative/huge ranks, checked allocation,
macros, `wrap_name`, and the previously reviewed sequence helpers remain
covered without regression.

The `Vec<BigInt>` return remains the documented Rust adaptation of Python's
canonical axis tuple; this review does not claim the whole utility module or
any array/native consumer.

## Verification

- `cargo test --test util_test`: **20 passed**.
- `cargo clippy --test util_test -- -D warnings`: **passed**.
- `rustfmt --edition 2024 --check src/_src/util.rs
  src/macros/_src/util.rs src/_src/core.rs tests/util_test.rs`: **passed**.

The pinned upstream source and the axis contract were compared directly.
The Rust GitNexus index is stale after later repository edits; no index or
graph state was refreshed or changed. The leaf remains bounded to these axis
and name helpers, with `moveaxis`, arrays, and native providers active.
