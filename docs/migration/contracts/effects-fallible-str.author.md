# Fallible ErrorEffect string projections

`ErrorEffect` ordering now routes its eager left-then-right projection through
`ShapeComparisonProvider::error_type_display` and
`ShapeComparisonProvider::dtype_display`. Existing providers remain source
compatible because both methods default to the current infallible Rust
`Display` calls. A source-backed provider may override either method and
return the original `SourceError` class, message, and cause through
`SourceCompareError::Source`; failures stop the projection at the same point
where source key construction would fail.

Projection order remains: left error text, all left dtype text, right error
text, all right dtype text, then tuple comparison and the symbolic-shape
provider. No later display or shape comparison runs after a provider error.
`SourceCompareError` retains symbolic-shape equality and compares source-error
variants by shared identity; it does not invent value equality for provider
exceptions. Existing source total-ordering helpers and stable sorting remain
on the shared comparison core.

This slice does not claim complete Python `__str__` parity: the default Rust
display boundary is infallible. A future source provider is the required seam
for genuinely fallible Python string conversion; no panic-to-error conversion
or placeholder text is used.

## Verification

- `cargo test --test effects_test` (20 passed)
- `cargo clippy --test effects_test -- -D warnings`
- `cargo fmt --all -- --check`

The regressions cover all four projection failure positions, exact source
error identity/class/cause retention, short-circuiting after failures, and
successful full projection before provider-backed shape comparison.
