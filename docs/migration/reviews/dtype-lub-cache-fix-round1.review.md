# Dtype LUB cache fix round-1 review

Status: bounded read-only re-review, 2026-12-11. This review covers
`dtype-lub-cache-fix-round1.author.md`, the frozen `src/_src/dtypes.rs` and
focused tests, and the corresponding dtypes contract/decorator-map rows
against pinned JAX 0.12.1 (`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`). This
is the only file changed by this review.

## Verdict

No remaining blocking finding in the bounded represented-dtype LUB cache and
diagnostic slice. The three prior findings are addressed, and the tests now
exercise the real cache wrapper with an isolated cache instance rather than a
standalone fake insertion test.

## Verification

- `cargo test --lib --no-default-features -- --test-threads=1`: **8 passed**.
  This includes the real-LUB cache hit/failure/eviction tests, diagnostic
  tests, and the concurrent-miss test.
- `cargo test --test dtypes_test --no-default-features`: **23 passed**.
- `cargo clippy --lib --tests --no-default-features -- -D warnings`:
  passed with no lint suppressions.
- `rustfmt --edition 2024 --check src/_src/dtypes.rs tests/dtypes_test.rs`:
  passed.
- No broad workspace suite was run or claimed. `Cargo.toml` currently has no
  feature declarations, so `--no-default-features` does not establish a
  separate feature implementation.

## Source and implementation checks

- `least_upper_bound_with_cache` is the production cache wrapper used by the
  module-level `least_upper_bound`; tests inject only an isolated
  `Mutex<LeastUpperBoundCache>` to avoid global test contamination. The first
  real lattice call and repeated real call assert miss/hit counters and the
  actual `Float32` LUB.
- Failed real lookups are not inserted: the omitted-catalog case is called
  twice, increments misses twice, and leaves the successful entry as the only
  cache entry. Successful insertion is guarded by `if let Ok(...)`.
- The recency test touches the first real result, fills the cache through the
  512-entry boundary with real LUB calls, then asserts the touched entry is a
  hit while the older reversed-order entry misses. Ordered nodes and duplicate
  nodes are distinct keys; promotion mode, x64, and provider catalog are all
  included in key assertions.
- The two-thread test calls the real wrapper concurrently against one shared
  isolated cache and confirms one successful entry. The implementation keeps
  the mutex out of lattice calculation and diagnostic formatting, while
  serializing lookup and insertion; duplicate concurrent misses may repeat
  work as allowed by Python's `functools.lru_cache` wrapper.
- The source cache is `@functools.lru_cache(512)` at
  `jax/jax/_src/dtypes.py:821-824`. Rust preserves promotion, x64, ordered
  duplicate node arguments, and adds the explicit provider catalog to the key
  for the Rust provider seam. No trace-context key is fabricated.

## Diagnostic checks

- The invalid-node test calls `promote_types` through the represented provider
  omission path and asserts the source-shaped complete text:
  `dtype=dtype('float32') is not a valid dtype for JAX type promotion.` This
  matches `jax/jax/_src/dtypes.py:861-865` for the represented dtype form.
- The non-unique-LUB formatter preserves the full source message from
  `jax/jax/_src/dtypes.py:915-920`, including nodes, candidate options, and
  maintainer-report guidance. Candidate formatting is deterministically sorted
  in Rust; the source uses a Python set whose display order is not a semantic
  contract.
- Existing strict, float8, and Python-tuple diagnostics remain covered by
  `tests/dtypes_test.rs`; direct source comparison found no regressions in the
  float6, float4, narrow-integer, custom-complex, or fallback wording.

## Honest active boundaries

The source invalid-node branch raises generic `ValueError`, whereas the Rust
represented promotion API carries catalog-omission failures through its
`TypePromotionError` result family. Exact exception-class mapping for raw
provider objects, unsupported dtype coercions, and native `ml_dtypes` values
remains active as documented by the author handoff; this review does not
claim that boundary as translated. Likewise, empty/zero-argument promotion
handling remains at the existing caller boundary: no synthetic test or
full-fidelity claim was added for it.

The dtypes contract now records the private 512-entry cache, success-only
insertion, and key dimensions at `docs/migration/contracts/dtypes-core.md:159-164`.
The canonical decorator map records the same source-specific mapping at
`docs/migration/decorator-macro-map.md:123-128`; neither row claims a generic
cache decorator or raw coercion parity. No current Rust graph refresh or native
backend claim is made in this bounded review.
