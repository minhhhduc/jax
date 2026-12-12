# ErrorEffect ordering projection

This bounded fix preserves the pinned JAX `ErrorEffect.__lt__` projection:
`unpack(self)` fully constructs the left key, then `unpack(other)` fully
constructs the right key, before tuple comparison begins. Rust now eagerly
captures each error-type display and every dtype display in that order. The
comparison then short-circuits exactly like tuple ordering: error-type text,
provider-backed shapes, dtype text, and final sequence length.

Symbolic dimensions remain behind `ShapeComparisonProvider`; no lexical or
Rust `Ord` fallback is introduced. Existing `source_lt`/`source_le`/
`source_gt`/`source_ge`, stable source sorting, and equal-key ties are
unchanged.

Rust's current `Display` boundary is infallible, while Python `str(value)` can
raise. This slice therefore retains the existing typed display boundary and
does not convert panics into source errors or claim complete Python `__str__`
parity. A future source-backed display provider should replace the boundary
with a fallible projection while preserving the same left-then-right eager
ordering and error propagation.

## Verification

- `cargo test --test effects_test` (18 passed)
- `cargo clippy --test effects_test -- -D warnings`
- `cargo fmt --all -- --check`

The added stateful regressions prove that all left/right displays happen even
when error strings differ, and that both complete dtype projections happen
before a provider-backed shape comparison.
