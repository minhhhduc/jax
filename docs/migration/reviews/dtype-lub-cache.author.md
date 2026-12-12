# Dtype LUB cache review

This slice maps JAX 0.12.1 `jax._src.dtypes._least_upper_bound`, whose
source decorator is `functools.lru_cache(512)`. The Rust implementation keeps
the cache private to the dtype module and uses a bounded standard-library
`HashMap` plus recency queue.

The key contains the promotion mode, x64 state, the complete provider/catalog
availability list, and the ordered raw node vector. Duplicate nodes therefore
remain part of identity, while the lattice calculation may continue to use
sets. Successful LUB values are inserted; errors are recomputed and are never
cached. Cache locks are released before lattice work or diagnostic formatting.

Promotion diagnostics now render the source tuple form (`('int32',)` and
`('int32', 'float32')`), including Python builtin scalar-class strings such as
`"<class 'int'>"`. Existing branch priority and source message wording are
preserved.

The cache is intentionally not the filesystem compilation cache and does not
provide a public cache-control API. Provider-backed raw dtype coercion,
`SCALARCANONCACHE`, and the native weak-value interner remain outside this
slice.

Verification: focused cache/diagnostic unit tests and `tests/dtypes_test.rs`
were added. `cargo test --test dtypes_test --no-default-features` passed all
23 tests, the targeted cache unit test passed, and
`cargo clippy --lib --tests --no-default-features -- -D warnings` passed.
The broader no-default-features suite reached one unrelated concurrent
`tests/util_test.rs` expectation failure; the default-feature build was also
blocked by concurrent `src/_src/core.rs` work involving `DiagnosticStop`.
Owned-file formatting checks passed.
