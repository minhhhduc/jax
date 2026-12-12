# Core shape fix round 2 review

Status: scoped re-review against JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Scope is the frozen round-two
changes in `src/_src/core.rs` and `tests/core_shape_test.rs`, with the existing
owner/memory behavior in `src/_src/effects.rs` checked for regressions.

## Findings

No actionable production findings in this round-two scope.

## Prior findings verified fixed

- The initial public canonicalization result now classifies TypeError-class
  failures regardless of whether they are wrapped as `DimensionFailure::Source`,
  `DimensionFailure::Core`, `ShapeInputError::NonTypeError`, or
  `ShapeInputError::Core`. TypeError from `as_shape_dim` is classified before
  the public `invalid_shape` call. The new wrapped-shape and as-shape tests
  assert both the plain TypeError class and retained handler context.
- The diagnostic passes remain outside that initial catch. Errors returned by
  `invalid_shape`'s shape traversal or origin traversal are returned directly;
  they are not reclassified as a new `InvalidShape`. The fallible shaped-aval
  and origin getter tests cover provider, AttributeError-presence, and
  subsequent-hook-call failures.
- Float rendering uses the shortest Rust `Debug` form and applies the Python
  exponent thresholds (`e < -4` or `e >= 16`), positive exponent signs, and
  two-digit exponent padding. Focused cases cover positive/negative exponent
  thresholds, `f64`, and `f32`, as well as `-0.0`, `nan`, `inf`, and the
  singleton tuple comma. The round-two handoff explicitly records that f32 is
  an intentional Rust adaptation rather than a claim of identical Python
  `float`/NumPy `float32` repr rules; no unrecorded exactness claim is made in
  this review.
- The cursor-backed shape fixture is genuinely one-shot: the initial failed
  dimension remains pending, the successful `ShapeVisitControl::Stop` pass
  consumes only that item, and the separate origin pass sees the remaining
  item. The cursor, visitor count, and failing-item count assertions verify the
  state transitions. Built-in slice/array visitors also honor `Stop` directly.

## Bounded regression checks

- Owned dimensions still retain the original `Arc` owner across the fallback,
  preserve owner identity/equality/hash behavior, and recanonicalize through
  the same owner.
- Symbolic AttributeError fallback, tracer-only constant fast path, lazy and
  fallible shaped-aval probing, all-tracer origin collection, separate origin
  presence lookup/call, single hook invocation, and two-stage memory-kind
  `hasattr`/getter errors remain covered and unchanged.
- No `AbstractValue`, `ShapedArray`, native adapter, weak interner, or other
  deferred core subsystem was added or rewritten. The source core file remains
  an active translation frontier.

## Checks and evidence limits

- `cargo test --test core_shape_test`: 23 passed.
- `cargo clippy --test core_shape_test -- -D warnings`: passed.
- `cargo clippy --lib --tests -- -D warnings`: passed.
- `rustfmt --edition 2024 --check src/_src/core.rs tests/core_shape_test.rs`:
  passed.
- The upstream checkout is detached at the pinned revision above. No GitNexus
  index or graph state was refreshed or changed; current graph evidence is not
  treated as fresh after concurrent updates. The full workspace suite was not
  rerun in this bounded re-review; coordinator-level checks and concurrent
  dtype/util work remain outside this artifact.

Verdict: **scoped no findings** for the round-two core-shape fixes. The f32
formatting difference is an explicitly documented Rust adaptation, not an
unreported source-compatibility claim.
