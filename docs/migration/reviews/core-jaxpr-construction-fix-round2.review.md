# Core Jaxpr construction fix round-2 review

Review target: commit `7ccd9b6` (`Refine Jaxpr replacement source
compatibility`) on `work/core-ir`, on top of `430584b`, compared with JAX
0.12.1 commit `f89b64d60e936e8612f15d8d5dd0c0003d5007fb` and the prior
constructor reviews.

## Finding

### P1 — fallible DebugInfo checks misclassify Initial/Callable result paths

`DebugInfo::try_assert_arg_names` and `try_assert_result_paths` now produce the
correct classified `AssertionError` and exact NamedTuple message for ordinary
`Known`/`Unknown` paths. However, `try_source_repr` delegates to
`result_paths_source_repr` at `src/_src/linear_util.rs:178-186`, which returns a
`ProviderError` for `ResultPaths::Initial` and `ResultPaths::Callable`.
Consequently, a public fallible check such as an argument-count mismatch on a
`DebugInfo` carrying `InitialResultPaths` returns `ProviderError` rather than
the source `AssertionError` whose message contains the DebugInfo repr. A
result-count check on either variant has the same behavior.

The normal Jaxpr constructor usually resolves a callable first and rejects the
initial marker in `resolve_result_paths`, so the focused constructor path does
not expose this. The new fallible methods are nevertheless public and the
source `assert_arg_names`/`assert_result_paths` contract reaches these variants
(the Python result-path assertion uses the DebugInfo repr for the failure).

Suggested fix: preserve the assertion class for these variants while using an
explicit source-representation boundary for any opaque callback identity, or
document that `try_assert_*` accepts only resolved `Known`/`Unknown` values and
return a deliberately classified unsupported-provider error through a
separate API. Do not fabricate Rust type names or placeholder values in the
source diagnostic.

## Verified behavior and accepted boundaries

## Follow-up fix status (`d3a1581`)

Round 3 resolves the remaining DebugInfo finding: known-length mismatches
retain the assertion tuple, Initial/explicitly repr-provided callable type
failures use self-only DebugInfo text, Unknown returns before repr, and
provider errors preserve class/cause. Bare callable repr remains intentionally
provider-required. The round-3 review records bounded acceptance.

- Legacy `replace(jaxpr=other, consts omitted/None)` now retains the receiver's
  constants, verified with distinct receiver/replacement constant values.
- Legacy unknown entries are normalized and represented before malformed
  `jaxpr`/`consts` validation; normal unknown representation remains after the
  normal constructor. Provider failures preserve `SourceError` class/cause at
  the point where source dict formatting would occur.
- Duplicate ordered entries normalize like a mapping: the last value wins and
  the first key position is retained. This is an explicit Rust adaptation for
  Python's unique-key kwargs mapping.
- `DebugInfo` known tuple/`None` diagnostics now use the source NamedTuple
  representation, and key quoting uses the shared Python-compatible helper.
- Built-in opaque JaxprField values do not guess Rust Debug/type names;
  callers must supply `JaxprField::with_source_repr` when an exact dynamic
  value representation is required. Provider callbacks are not called before
  the corresponding source constructor/unknown-key boundary.

Pretty printing, evaluator/context providers, full equation construction, and
external-NumPy literal operations remain active frontiers; this review does
not claim those are complete.

## Evidence and checks

- Upstream source read directly at `jax/jax/_src/core.py:99-311` and
  `jax/jax/_src/linear_util.py` DebugInfo assertion/repr paths.
- `cargo test --test core_jaxpr_test` passed (15 tests).
- `cargo test --test core_ir_test` passed (11 tests), `core_shape_test` passed
  (23 tests), and `linear_util_test` passed (8 tests).
- `cargo clippy --test core_jaxpr_test -- -D warnings`,
  `core_ir_test`, and `linear_util_test` Clippy checks passed.
- `cargo fmt --all -- --check` passed.
- Upstream GitNexus is the pinned `jax` baseline with FTS unavailable. The
  project-local depgraph reference snapshot is all-active; the canonical
  working snapshot records 121 deactive/285,413 active nodes and 101
  deactive/355,046 active edges in
  `.degraph/canonical-store-location-verification-20261211.json`.
- The Rust GitNexus index was not refreshed; current primary metadata is
  `277 files / 6,072 nodes` at commit `485ed6f`, and this constructor branch
  is not indexed. No source, Cargo, graph, index, or production changes were
  made by this review.

