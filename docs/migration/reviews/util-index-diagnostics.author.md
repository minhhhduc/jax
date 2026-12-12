# Util axis primitive index diagnostics

This change is limited to the primitive `ShapeDimensionInput::source_index`
diagnostics that are exposed through the util axis `ShapeDimensionIndex`
adapter. It does not change source-error classes, custom provider handling, or
shape canonicalization semantics.

## Source contract

CPython 3.12 implements the missing-index-protocol branch in
[`Objects/abstract.c::_PyNumber_Index`](https://github.com/python/cpython/blob/v3.12.8/Objects/abstract.c#L1306-L1348)
with the diagnostic `"'%.200s' object cannot be interpreted as an integer"`.
Consequently, the Rust language adaptation uses Python's type names for the
corresponding primitive values:

- `f32` and `f64` (the documented Python-float adaptation) report
  `"'float' object cannot be interpreted as an integer"`.
- `String` and `&str` (the documented Python-str adaptation) report
  `"'str' object cannot be interpreted as an integer"`.

Only these primitive messages changed from the previous fabricated
"not an integer or symbolic dimension" text. Custom `ShapeDimensionInput`
providers continue to return their original `ShapeIndexError` class, message,
and cause without a generic wrapper. Legacy symbolic dimensions and their
source behavior are unchanged.

The public `canonicalize_shape`/`canonicalize_dim` invalid-shape diagnostic
remains unchanged; its handler context now carries the exact primitive source
TypeError. The util adapter preserves that class and message, so
`canonicalize_axis(ShapeDimensionIndex::new(&1.5_f64), ...)` and the equivalent
string case expose the CPython-compatible source diagnostic.

## Verification

- `cargo test --test util_test` (21 passed)
- `cargo test --test core_shape_test` (23 passed)
- `cargo clippy --test util_test -- -D warnings`
- `cargo clippy --test core_shape_test -- -D warnings`
- `cargo fmt --all -- --check`

No graph/index, Cargo, dependency, native, or unrelated util changes were
made.
