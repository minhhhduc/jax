# `jax._src.util` axis/name helper review

Review date: 2026-12-11.

Scope: `wrap_name`, `canonicalize_axis`, and `canonicalize_axis_tuple` from
the pinned `jax/jax/_src/util.py:433-473`, their Rust implementations and
macro forwards, the shared fallible index protocol and shape adapter, and the
20 focused cases in `tests/util_test.rs`. `moveaxis`, arrays, native providers,
and the rest of `util.py` remain outside this bounded review.

## Finding (resolved)

### P2 — Tuple canonicalization converted the rank before the axis protocol

- Initial Rust: `src/_src/util.rs:410-411`, before the `AxisInput` match; the
  sequence path then called `canonicalize_axis` at lines 438-443.
- Trigger: pass an `AxisInput::Scalar` or `AxisInput::Sequence` together with
  a custom `PyIndex` rank whose `to_bigint` records a call (or an axis/index
  provider/sequence whose conversion is intended to fail first).
- Consequence: `canonicalize_axis_tuple` invokes `ndim.to_bigint()` before
  `IndexProtocol::source_index()` or sequence visitation. This violates the
  source contract's required conversion order and the explicit axis boundary
  invariant that an index/provider failure occurs before rank conversion or
  rank representation. It is observable for Rust adapters with conversion
  side effects and makes the sequence failure path touch rank state even when
  no item can be obtained. Primitive `i32`/`BigInt` ranks do not expose the
  mismatch, so the current green fixtures do not catch it.
- Resolution: `ndim.to_bigint()` now occurs only in the `AxisInput::None`
  branch. Scalar and sequence branches pass the original rank reference into
  `canonicalize_axis`, so each successful axis conversion probes rank only
  after `IndexProtocol::source_index()`. Empty sequences and first getter/index
  failures do not probe rank; a later index failure preserves the count from
  earlier successful items. Stateful call-order and error-preservation cases
  were added to `tests/util_test.rs`.

## Verified bounded behavior

Apart from the ordering defect above, the implementation follows the contract:

- `IndexProtocol` is separate from the infallible sequence `PyIndex`; integer,
  bool, BigInt, reference, and standalone provider implementations preserve
  arbitrary precision. `ShapeDimensionIndex` moves the original
  `ShapeIndexError`'s `SourceError` unchanged, retaining its class, message,
  and cause chain without manufacturing a shape value.
- `canonicalize_axis` performs axis conversion before range checking, keeps
  negative/huge values intact, handles negative ranks without narrowing, and
  renders bool ranks as `True`/`False`. `canonicalize_axis_tuple` explicitly
  distinguishes `None`, scalar, and `Sequence`; sequence getter failures stop
  before duplicate checking; canonicalization precedes duplicate detection;
  `allow_duplicate` defaults to false and explicit true shares the same core.
- `None` rank construction is checked: negative ranks return an empty vector,
  positive values beyond `isize::MAX` produce the source overflow text, and
  allocation failures become `MemoryError` without an arbitrary policy cap.
  Sequence iteration is through `AxisSequence`, not an arbitrary
  `IntoIterator`, so provider/iterator failures remain representable.
- Duplicate diagnostics use canonical tuple spelling, including singleton and
  empty tuple forms. `wrap_name` performs exactly one Unicode-preserving
  interpolation with no extra escaping or validation.
- All three macro forms share the function implementations, use hygienic
  `$crate` paths, and evaluate arguments once in left-to-right order. Existing
  sequence and bool-index cases remain green; no `moveaxis`, array, or native
  fake was added.

The Rust `Vec<BigInt>` result is the documented static adaptation of Python's
tuple of arbitrary-precision ints. This review does not treat that container
difference as a defect, and it does not claim completion of the whole utility
module or any caller subtree.

## Verification

- `cargo test --test util_test`: **20 passed**.
- `cargo clippy --test util_test -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.
- `cargo clippy --lib --tests -- -D warnings`: **passed**.
- Full `cargo test`: **passed**.

The pinned upstream checkout is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`; direct source and contract
comparison was used. The Rust GitNexus index is stale after repository edits,
so no Rust graph freshness claim is made and no graph/index state was changed.
Array consumers, `moveaxis`, native providers, and the remaining utility
callers remain active.
