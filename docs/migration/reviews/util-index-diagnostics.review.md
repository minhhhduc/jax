# Primitive util-axis index diagnostic review

Review date: 2026-12-11.

Scope: the bounded `f32`/`f64`/`String`/`&str` changes in
`src/_src/core.rs`, their propagation through `ShapeDimensionIndex` into the
util axis protocol, and the focused util/core shape tests. This is not a review
of the whole core, array, or shape subsystem.

## Findings

No actionable diagnostic defects found.

The primitive non-indexable implementations now preserve CPython 3.12's
`_PyNumber_Index` TypeError text exactly for the documented Rust adaptations:
`f32`/`f64` map to Python `float`, and `String`/`&str` map to Python `str`.
`ShapeDimensionIndex` moves the original `ShapeIndexError` payload unchanged,
so util `canonicalize_axis` exposes the TypeError class and exact message
without replacing custom provider errors or their cause chains. The public
`canonicalize_shape`/`canonicalize_dim` invalid-shape TypeError and its
handler-context behavior remain unchanged; only the retained primitive source
message is corrected.

The `f32` mapping is explicitly a Rust-language adaptation of Python's float
protocol, not a claim to model NumPy `float32` or an array/native provider.
Integer, bool, BigInt, tracer/provider, and owner-backed paths remain
unchanged. The axis source/index and rank ordering fixes remain covered, and
no fake shape or native implementation was introduced.

## Verification

- `cargo test --test util_test`: **21 passed**.
- `cargo test --test core_shape_test`: **23 passed**.
- `cargo clippy --test util_test -- -D warnings`: **passed**.
- `cargo clippy --test core_shape_test -- -D warnings`: **passed**.
- Scoped `rustfmt --edition 2024 --check` over the changed core/util/macro and
  focused test files: **passed**.

The exact source contract was checked against CPython 3.12's
`_PyNumber_Index` diagnostic and the existing core shape boundary tests. No
production, Cargo, graph, or index changes were made by this review. Broader
core/array/native integration remains outside scope.
