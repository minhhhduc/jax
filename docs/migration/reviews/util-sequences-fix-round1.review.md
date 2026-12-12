# `jax._src.util` sequence-index boundary fix review

Review date: 2026-12-11.

Scope: the round-1 fix in `src/_src/util.rs` and its focused coverage in
`tests/util_test.rs`. This is a follow-up to
`util-sequences.review.md`, not a re-review of unrelated utility helpers or a
whole-module completion claim.

## Finding addressed

The original review missed one actionable boundary defect: the shared
`sequence_index` path normalized a `BigInt` before checking the signed
`Py_ssize_t`/`isize` boundary and collapsed every huge value into the ordinary
out-of-range diagnostic. Consequently, `subvals` and `subs_list` returned
`IndexError` with `list assignment index out of range` or `list index out of
range` for values outside the signed index-sized range, instead of CPython's
overflow diagnostic. The defect affected both callers and both signs of huge
indices.

The fix at `src/_src/util.rs:139-152` checks against `isize::MIN..=isize::MAX`
before negative-index normalization and carries an explicit `Overflow` versus
`OutOfRange` result. The two callers preserve their operation-specific ordinary
range messages while mapping overflow to
`cannot fit 'int' into an index-sized integer`. Slice endpoints intentionally
remain on the separate clamping path, so huge `split_list` sizes still clamp
as Python slices do rather than becoming index overflow errors.

The new tests cover positive and negative arbitrary-precision values, values
just beyond both signed bounds, both helper callers, and the distinction
between overflow and ordinary range failures. This closes the missed finding.

## Focused review

No remaining actionable defect found in the bounded fix. The checked conversion
occurs before normalization, preserving negative in-range indices; ordinary
negative and positive out-of-range values still reach the source-style list
messages. The final `subs_list` base iterator assertion and all eight macro
forwards are unchanged.

## Bounded graph recommendation

If the coordinator accepts the documented Rust `Vec`/tuple and
`MergeValue`/heterogeneous-list representations as the required static
adaptations, this eight-helper pure sequence slice is suitable for a bounded
completion recommendation after its normal graph-edge and caller checks. That
recommendation applies only to these eight helpers and their macro forwards;
the remaining `jax._src.util` helpers, native utility boundaries, and active
callers must remain active. No graph state was changed by this review.

## Verification

- `cargo test --test util_test`: **7 passed**.
- `cargo clippy --test util_test -- -D warnings`: **passed**.
- `rustfmt --edition 2024 --check src/_src/util.rs src/macros/_src/util.rs
  tests/util_test.rs`: **passed**.

The source boundary was cross-checked against CPython 3.12's list indexing
conversion in `Objects/listobject.c` and `Objects/abstract.c`, as recorded in
the author handoff. No Rust index was refreshed or mutated. The original
review's broader residual limits remain: typed Rust representations are
documented adaptations, integration callers are not complete, and the rest of
`jax._src.util` remains active.
