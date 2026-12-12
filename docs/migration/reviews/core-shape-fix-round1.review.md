# Core shape and owned-dimension fix round 1 review

Status: reviewed against JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. This review is limited to the
round-one core shape/memory changes in `src/_src/core.rs`, the related owner
protocol in `src/_src/effects.rs`, and `tests/core_shape_test.rs`.

## Findings

### P1 - The public canonicalization boundary does not classify every wrapped TypeError

- Rust: `src/_src/core.rs:732-745`, `861-900`.
- Trigger: the initial `ShapeArgument::visit_dimensions` or a dimension adapter
  returns `ShapeInputError::Core(CoreError::Source(SourceError { class:
  TypeError, ... }))`, or `as_shape_dim` returns a TypeError-class
  `SourceError` (the latter is currently put in `DimensionFailure::Source`).
- Impact: Python's `canonicalize_shape` catches any `TypeError` raised by the
  original mapping operation and then calls `_invalid_shape_error`. Rust
  returns the wrapped source error directly for `ShapeInputError::Core` and
  `DimensionFailure::Source`, skipping the public `InvalidShape` diagnostic,
  JIT hint, and handler-context behavior. The current regression only covers a
  direct `is_dim` TypeError, which is the path already normalized.
- Suggested fix: at the public canonicalization boundary, classify the initial
  result by `CoreError::is_type_error()`/`SourceErrorClass::is_type_error()`
  regardless of the internal wrapper, and route it through `invalid_shape`.
  Keep the separate diagnostic passes outside that original catch so their
  TypeError/AttributeError/provider failures continue to propagate directly.

### P2 - Float shape diagnostics are not Python-compatible for exponent values

- Rust: `src/_src/core.rs:594-641` (`python_float_repr`).
- Trigger: invalid dimensions such as `1e20_f64`, `1e-5_f64`, `1e-7_f64`, or
  `1.2e30_f64`.
- Impact: the helper feeds Rust `to_string()` through unchanged whenever it
  contains a decimal point or exponent, but Rust's formatting uses decimal
  expansion for these values (and does not provide Python's `e+20`/`e-05`
  spelling). The resulting `got ...` text differs from Python's `str(shape)`;
  for example, Rust renders `1e20` as a long decimal and `1e-5` as `0.00001`,
  while Python renders `1e+20` and `1e-05`. The existing tests cover `-0.0`,
  `nan`, `inf`, and ordinary `1.0`, but not exponent thresholds or f32.
- Suggested fix: use one Python-compatible shortest-float formatter for both
  float implementations, including exponent notation, explicit positive
  exponent signs, and two-digit exponent padding. Add positive/negative
  exponent and f32 regression cases while retaining the singleton-tuple
  comma and special-value cases.

### P2 - The focused stop/one-shot tests do not exercise a consumed iterator

- Tests: `tests/core_shape_test.rs:211-226`, `441-459`, and
  `611-624`.
- Trigger: `ShortCircuitShape` ignores the callback's `Stop` result after the
  first item, and `OneShotShape` replays the same item on every visit instead
  of advancing a cursor. Consequently, the tests can pass even if a future
  implementation evaluates a post-stop item or incorrectly re-iterates an
  already-consumed shape.
- Impact: the `ShapeVisitControl::Stop` API is correctly distinct from an
  error sentinel in the implementation, but the focused tests do not prove
  the source behavior of `any(...)` short-circuiting or Python's one-shot
  iterator consumption. A later getter/iteration failure after the matching
  tracer could therefore regress without detection.
- Suggested fix: make the test shape hold an interior cursor/iterator, honor
  `Stop` in its visitor, and put a failing second dimension behind the stop.
  Assert that the second dimension is not probed in the first diagnostic pass,
  and that a subsequent pass sees only the iterator's remaining items.

## Verified source-boundary behavior

- `is_dim` retry TypeError subclasses are recognized through
  `SourceErrorClass::is_type_error`; non-TypeError initial index failures
  propagate.
- `is_symbolic_dim` suppresses only the AttributeError equivalent of
  `getattr(value, "dimension_as_value", None)`; other probe errors propagate.
- `is_constant_dim` uses the non-concrete fast path only after the explicit
  tracer marker, and otherwise swallows only the later index-probe failure.
- The JIT hint lazily probes shaped-aval state only for tracers and then the
  fallible concrete state; a successful `ShapeVisitControl::Stop` short-circuits
  the built-in slice/array visitors without using an error sentinel.
- The origin pass is separate from the hint pass, scans all tracers after the
  hint matches (including non-shaped tracers), performs presence lookup before
  the hook call, suppresses AttributeError only at presence lookup, and invokes
  the hook once in the provided counting case. Diagnostic iteration/getter
  failures are returned outside the original canonicalization catch.
- `OwnedDimensionValue` retains the original `Arc` owner and uses class-aware
  owner equality/hash rather than display text. Memory-space conversion keeps
  the two-stage `hasattr`/getter behavior: AttributeError at presence lookup
  becomes the source assertion path, while AttributeError from the subsequent
  getter propagates.
- `OneDimension` supplies the singleton trailing comma and shares each
  dimension's Python-facing representation helper. The special float values
  (`-0.0`, `nan`, `inf`) are correct; exponent formatting is the P2 finding
  above.
- No `AbstractValue`, `ShapedArray`, native adapter, weak interner, or related
  future subsystem was rewritten in this slice.

## Checks and evidence limits

- `cargo test --test core_shape_test`: 23 passed.
- `cargo clippy --test core_shape_test -- -D warnings`: passed.
- `rustfmt --edition 2024 --check src/_src/core.rs tests/core_shape_test.rs`:
  passed.
- The upstream checkout is detached at the pinned revision above. No GitNexus
  index was refreshed or mutated; the connected Rust/upstream graph handoff is
  stale/mismatched, so this review relies on direct source and focused Rust
  checks rather than graph evidence. The full runtime suite was intentionally
  not rerun because concurrent dtype/util work remains outside this review.

Verdict: **needs-fix** for the wrapped-TypeError and exponent-formatting
findings; the stop/one-shot item is a focused-test coverage gap that should be
closed before treating the iterator semantics as verified.
