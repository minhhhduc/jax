# Dtype LUB cache and diagnostics review

Status: bounded independent read-only review, 2026-12-11. The scope is the
new `_least_upper_bound` cache and `TypePromotionError` diagnostics in
`src/_src/dtypes.rs` and `tests/dtypes_test.rs`, compared with pinned JAX
0.12.1 (`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`). This report is the only
file changed by this review; no Rust, test, graph, or persisted-state files
were modified.

## Findings

### P1 — Invalid-node diagnostic does not preserve the source full text

- Location: `src/_src/dtypes.rs:1262-1265`, compared with
  `jax/jax/_src/dtypes.py:861-865`.
- Trigger: use the provider catalog to omit an input and call the real direct
  promotion path, for example `DtypeConfig { available_dtypes: &[Int32], .. }`
  with `promote_types(Float32, Int32)`. The Rust `upper_bounds` lookup fails
  and formats `"{input:?} is not a valid dtype for JAX type promotion."`.
- Consequence: the source branch is `f"{dtype=} is not a valid dtype for JAX
  type promotion."`, including the `dtype=` field label and source dtype
  representation. The public Rust error has a different, Rust enum `Debug`
  representation and omits that label. The provider-absence test only checks
  `is_err()` (`tests/dtypes_test.rs:332-342`), so it does not detect this
  diagnostic regression.
- Suggested fix: add a source-shaped dtype/node representation for this branch
  (including `dtype=`) and assert the complete string through
  `promote_types` with an omitted provider dtype.

### P2 — Internal non-unique-LUB diagnostic is truncated

- Location: `src/_src/dtypes.rs:1285-1293`, compared with
  `jax/jax/_src/dtypes.py:915-920`.
- Trigger: a lattice/configuration that leaves more than one minimal common
  upper bound (`candidates.len() > 1`). Rust returns only
  `"internal type promotion lattice has no unique least upper bound"`.
- Consequence: the pinned source includes the complete `TypePromotionError`
  text: `Internal Type Promotion error: {nodes} do not have a unique least
  upper bound on the specified lattice; options are {LUB}. This is an
  unexpected error in JAX's internal logic; please report it to the JAX
  maintainers.` Future provider/catalog or lattice changes would lose the
  inputs and candidate options needed to diagnose the failure.
- Suggested fix: preserve the source message, including source-style node and
  candidate-set formatting, and add a focused helper/branch test. The current
  closed lattice may make this branch difficult to reach, but its source error
  contract should not be silently replaced.

### P2 — Cache tests do not prove that the real LUB algorithm uses the cache

- Location: `src/_src/dtypes.rs:1164-1223` and
  `src/_src/dtypes.rs:1820-1898`.
- Trigger: run the current `least_upper_bound_cache_preserves_order_config_and_lru_eviction`
  test. It calls `least_upper_bound_key`, constructs a fresh
  `LeastUpperBoundCache`, inserts fabricated values, and reads them back; it
  never calls `least_upper_bound` or `promote_types`. No test observes the
  module-level `LEAST_UPPER_BOUND_CACHE` at `src/_src/dtypes.rs:1226`.
- Consequence: the suite can pass while the production path fails to cache
  successful results, caches failures, omits key dimensions, fails to touch a
  hit for recency, or never evicts at 512 entries. It also does not verify
  duplicate/order distinctions, x64/promotion/catalog separation, or the
  two-thread miss behavior. The fake inserted value is not evidence that the
  lattice result is correct.
- Suggested fix: add test-only reset/metrics or an injectable cache around the
  real `least_upper_bound` call, then assert a real success hit, a repeated
  failure remains uncached, recency after a hit, 512-entry eviction, every
  config/key dimension, and concurrent calls. Keep the compute section outside
  the mutex; the current implementation does that correctly.

## Verified source/implementation behavior

- The pinned decorator is `@functools.lru_cache(512)` with key
  `(jax_numpy_dtype_promotion, x64, *nodes)` (`dtypes.py:821-824`). Rust's
  `LeastUpperBoundKey` preserves promotion, x64, the provider catalog, and the
  raw `nodes` vector, so order and duplicate nodes remain significant. The
  catalog is an intentional Rust provider extension to the source key.
- The lattice calculation itself still intersects upper-bound sets over the
  raw sequence, equivalent to the source's `N = set(nodes)` for represented
  inputs. Strict mode ignores x64, standard mode selects the x32/x64 lattice,
  and the standard x32 `uint32` edge matches the pinned source.
- Rust inserts only `Ok` results (`src/_src/dtypes.rs:1296-1302`), matching
  Python `lru_cache`'s non-caching of exceptions. Lookup touches the entry for
  LRU recency, insertion evicts at 512, and the mutex is released while
  calculating bounds and formatting diagnostics. Concurrent misses may repeat
  work, as with the Python wrapper, but are serialized safely at lookup and
  insertion.
- The strict, float8, and Python-tuple diagnostics covered by
  `tests/dtypes_test.rs:598-640` match the pinned source text by inspection.
  The implementation's float6, float4, narrow-integer, custom-complex, and
  fallback branches also match their corresponding source wording by direct
  line comparison, but the focused tests do not execute all of those branches.

## Checks and evidence

- Source checked directly: `jax/jax/_src/dtypes.py` and
  `src/_src/dtypes.rs`; upstream checkout is detached at the pinned commit.
- `rustfmt --edition 2024 --check --config skip_children=true
  src/_src/dtypes.rs tests/dtypes_test.rs`: passed.
- `cargo test --test dtypes_test`: blocked before test execution by a
  concurrent syntax error in `src/_src/core.rs` (unclosed delimiter reported
  at lines 282/338/983). This is not attributed to the dtype change, and no
  focused test pass is claimed from this run.
- `cargo fmt --all -- --check`: likewise blocked while resolving the same
  concurrent `core.rs` parse error. No broad suite or no-default-features
  distinction is claimed; `Cargo.toml` currently defines no features.
- The upstream reference graph is the project-local JAX 0.12.1 graph. The
  Rust GitNexus receipt `.gitnexus/rust-jax/analyze-rust-guard.last.json`
  predates the current dtype/core edits (123 files, completed 2026-12-10), so
  no current Rust graph coverage or caller claim is made. Direct source and
  focused-test inspection are the evidence for this review.

## Documentation and residual boundaries

The current dtype contract and canonical decorator map still describe the
private `_least_upper_bound` cache as active/unimplemented
(`docs/migration/contracts/dtypes-core.md` and
`docs/migration/decorator-macro-map.md:128`), although the Rust module now has
the bounded cache implementation. Update those status entries when the cache
author handoff is finalized; this review does not treat documentation drift
as proof of runtime parity. Native `ml_dtypes` storage, dynamic dtype
providers, translated callers, config context state, and native/backend
execution remain outside this bounded cache review.
