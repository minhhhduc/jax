# Core Jaxpr construction fix round-3 review

Review target: commit `d3a1581` (`Match DebugInfo assertion branch
diagnostics`) on `work/core-ir`, on top of `b890fba`, compared with JAX 0.12.1
commit `f89b64d60e936e8612f15d8d5dd0c0003d5007fb` and the prior constructor
reviews.

## Bounded acceptance

No actionable findings remain in this fix delta.

The fallible DebugInfo checks now match the source branch behavior:

- `Known` result-path length mismatches produce the assertion tuple
  `(expected_count, DebugInfo(...))`.
- `InitialResultPaths` and repr-provided callable paths produce the self-only
  DebugInfo assertion text, as required by the source type assertion branch;
  argument-name mismatches still wrap `(expected_count, self)`.
- `Unknown` result paths return successfully before attempting any repr.
- Repr-provider failures return their original `SourceError` class/cause and
  occur only after the corresponding mismatch branch requires a repr.
- The process-wide initial marker retains identity across clones. Its default
  repr uses the real shared Rust allocation address with the source
  module/class spelling; the documented platform pointer-format adaptation is
  explicit, and `initial_with_repr` remains available for an owning source
  boundary.
- Bare callable result paths intentionally require
  `callable_with_repr` when an assertion diagnostic needs an opaque callback
  representation; this remains an explicit provider boundary rather than a
  fabricated Rust callback/type repr.

The earlier replacement regressions remain covered: normal and legacy
`consts=None` behavior, receiver-constant retention when legacy `jaxpr`
changes, legacy unknown-before-malformed ordering, normal unknown-after-
constructor ordering, ordered duplicate mapping semantics, and opaque value
provider ordering/cause preservation.

Pretty printing, evaluator/context providers, full equation construction, and
external-NumPy literal operations remain active frontiers; this review does
not claim those are complete.

## Evidence and checks

- Upstream source read directly at `jax/jax/_src/linear_util.py` DebugInfo
  assertions and `jax/jax/_src/core.py:99-311` replacement behavior.
- `cargo test --test core_jaxpr_test` passed (15 tests).
- `cargo test --test linear_util_test` passed (9 tests), `core_ir_test` passed
  (11 tests), and `core_shape_test` passed (23 tests).
- `cargo clippy --test core_jaxpr_test -- -D warnings`,
  `linear_util_test`, and `core_ir_test` checks passed.
- `cargo fmt --all -- --check` passed.
- Upstream GitNexus is the pinned `jax` baseline with FTS unavailable. The
  current project-local depgraph reference snapshot is all-active; its
  canonical working snapshot records 135 deactive/285,399 active nodes and
  114 deactive/355,033 active edges (mutation revision
  `b7a28e2d765db6def1206f49cdf41986e5a237eb11ee44ac0e3b950b0f477f8e`).
- The Rust GitNexus index was not refreshed; current primary metadata is
  `285 files / 6,193 nodes` at `540672d`, and this constructor branch is not
  indexed. No source, Cargo, graph, index, or production changes were made by
  this review.

