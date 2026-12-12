# Core shape and owned-dimension fix round 1

Status: implemented and focused-verified.

Reference: JAX 0.12.1 at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, checked
against `jax/jax/_src/core.py` shape helpers and memory-space conversion.

## Implemented findings

- TypeError-class failures from the `is_dim` retry are normalized through the
  public invalid-shape boundary; non-TypeError failures still propagate.
- `is_symbolic_dim` treats an AttributeError from `dimension_as_value` as the
  source `getattr(..., None)` fallback, while preserving other failures.
- Invalid-shape JIT diagnostics require all source facts: `Tracer`,
  `ShapedArray`, and non-concrete state. The provider protocol now exposes
  explicit defaulted markers for the first two facts.
- Diagnostic non-concrete detection short-circuits at the first match through
  an explicit successful visitor control (not an input-error sentinel). Origin
  collection remains a separate full pass over all source tracers (including
  non-`ShapedArray` tracers). The `hasattr`-style presence lookup suppresses
  AttributeError, while an AttributeError from the subsequent hook call, and
  all other failures, propagate.
- One-dimensional shape rendering uses a trailing tuple comma, and primitive
  bool/string rendering follows Python-facing shape diagnostics.
- Memory-space tests cover AttributeError at both the `has_memory_kind`
  (`hasattr`) boundary and the actual `memory_kind` getter boundary.
- Diagnostic provider and shape-iteration failures propagate instead of being
  discarded; concrete-state probing is guarded by the explicit source-tracer
  marker, and the fallible shaped-aval probe is lazy.

## Protocol notes

The additive `origin_msg_lookup`/`origin_msg_result` methods separate the
`hasattr` lookup from invoking the hook while preserving the existing
`origin_msg` accessor for simple providers. `is_tracer` and
`is_shaped_array` have default false implementations, and
`shaped_array_state` is a fallible adapter for lazy `typeof` checks.
No abstract-value, fake tracer/array, native adapter, or interner implementation
was added.

## Verification

- `rustfmt --edition 2024 --check src/_src/core.rs tests/core_shape_test.rs`
- `cargo test --test core_shape_test`: 23 passed
- `cargo clippy --test core_shape_test -- -D warnings`: passed
- `cargo test --no-run`: passed for all test targets

The full runtime test suite was not rerun in this bounded slice; the compile
check covered all targets and the focused suite exercises the changed paths.
