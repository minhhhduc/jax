# Core shape fix round 2

Status: implemented and focused-verified.

Reference: JAX 0.12.1 at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Implemented findings

- The public canonicalization boundary now classifies TypeError-class failures
  regardless of whether they arrive as `DimensionFailure::Source`,
  `DimensionFailure::Core`, or `ShapeInputError::Core`. TypeError failures
  from `as_shape_dim` are included. The diagnostic passes remain outside this
  initial classification, so failures raised while constructing diagnostics
  propagate directly.
- Float diagnostics use Rust's shortest `Debug` representation, normalized to
  Python's exponent thresholds (`e < -4` or `e >= 16`), explicit exponent
  signs, and two-digit exponent padding. Special values and negative zero are
  retained. The same formatter is used for `f32` and `f64`; this is an
  intentional Rust adaptation because Python's `float` and NumPy `float32`
  repr rules are not identical.
- Replaced replaying shape fixtures with a cursor-backed one-shot visitor. It
  honors `ShapeVisitControl::Stop`, leaves the original failed item pending,
  consumes it during the diagnostic pass, and exposes only the remaining item
  to the separate origin pass.

## Verification

- `rustfmt --edition 2024 --check src/_src/core.rs tests/core_shape_test.rs`
- `cargo test --test core_shape_test`: 23 passed
- `cargo clippy --lib --tests -- -D warnings`: passed
- `cargo test --no-run`: passed for all test targets
- Wrapped TypeError, exponent threshold, f32, and cursor-consumption
  regressions are included in the focused suite.

The full runtime suite was not rerun in this bounded slice; no graph/index
state was changed.
