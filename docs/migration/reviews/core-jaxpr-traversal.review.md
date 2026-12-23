# Core Jaxpr traversal review

Review target: commit `7b394bd` (`Port lazy Jaxpr traversal helpers`) in the
`core-traversal` candidate worktree, compared with the coordinator contract
and pinned JAX 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Findings

### P1 - provider iterators do not use the required standard `Iterator` form

`src/_src/core.rs:909-926` defines public `JaxprValuesIter` and
`JaxprTupleItemsIter` traits with `next_value`/`next_item` methods, and the
provider returns boxed objects implementing those traits. The authoritative
coordinator section instead requires the narrow adapter to return boxed
standard iterators whose item type is
`Result<CoreIrValue, SourceError>`; it explicitly says that separate wrapper
traits for these identical iterator operations are unnecessary.

This is an API/acceptance blocker for an arbitrary mapping or tuple-subclass
adapter: a provider implementing the prescribed `Box<dyn Iterator<...>>`
surface cannot be passed to `jaxprs_in_params_with_provider`, and every
adapter must duplicate the bespoke wrapper traits. The focused tests encode
the candidate-only traits, so they do not detect this incompatibility.

Suggested fix: make `JaxprParamsValues` and `JaxprTupleItems` implement the
standard fallible iterator shape, change `values_iter` and `tuple_iter` to
return boxed standard iterators, and have the shared cursor consume
`Iterator::next()` while preserving the current error order, fusion, and
owned-state guarantees. Add one provider test using ordinary standard
iterator adapters and one error-with-cause case.

## Accepted behavior in the bounded slice

No other actionable findings were found in the implementation reviewed:

- The cursor is lazy: values-iterator creation and all provider callbacks are
  deferred until advancement; values are read under short locks and no guard
  crosses a yield.
- Typed parameter traversal captures the first observed key order, exposes
  existing-key replacement live, and reports/fuses on an observed insertion,
  deletion, or reorder. Structural checks are not made while a selected tuple
  is still being consumed.
- `subjaxprs` reads the current equation-list index on each outer advance,
  completes a selected tuple before requesting another equation, and exposes
  append/removal behavior without retaining an equation-list guard.
- The explicit `JaxprTuple` tag is one-level only. Nested tuples and plain
  `Vec` values are not recursively or implicitly classified, and direct
  `Jaxpr` results preserve identity through cloned handles.
- Provider factory, tuple-classification, tuple-iterator, value-iterator, and
  Jaxpr-classification errors retain the supplied `SourceError`, stop later
  callbacks, and fuse the iterator. The new `RuntimeError` class is used for
  structural/lock failures without changing the existing type-error mapping.
- Function and function-like macro forms forward once through the same core
  functions; no expression is duplicated by the macro definitions.

The broader recursive callers, visited/deduplication policies, and complete
public re-exports remain active follow-up work as stated by the contract; this
slice does not claim them complete.

## Evidence and checks

- Read `jax/jax/_src/core.py:316-329` directly. The pinned upstream GitNexus
  context confirms `jaxprs_in_params` at lines 316-321 and `subjaxprs` at
  lines 324-329. Its caller query found the expected core, dispatch,
  jaxpr-util, interpreter, Pallas, and test callers; no caller conversion was
  silently inferred from the bounded helper implementation.
- `cargo fmt --all -- --check`: passed.
- `cargo test --test core_jaxpr_traversal_test`: 9 passed.
- `cargo clippy --test core_jaxpr_traversal_test -- -D warnings`: passed.
- Regression targets passed: `core_jaxpr_test` (15), `core_jaxpr_util_test`
  (12), and `core_ir_test` (11). Combined strict Clippy for those targets
  passed.
- No Python was executed. No source, Cargo, graph, index, merge, commit, or
  push mutation was performed by this review; this file is the only change.

## Graph and residual limits

The local upstream GitNexus store was queried explicitly with `repo: "jax"`
and `GITNEXUS_HOME=D:/work/projects/rust-jax/.gitnexus`; it is pinned at the
JAX revision above (1,816 files, 65,337 nodes, 170,934 edges). The connected
GitNexus service does not expose the project repository. The separate Rust
index records `rust-jax` at commit `4b7e574` (313 files, 6,640 nodes), which
predates candidate commit `7b394bd`; therefore no current Rust-index caller or
coverage claim is made here. The review relies on direct source inspection and
the executable checks above.
