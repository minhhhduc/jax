# Dtype LUB cache review fixes

This handoff addresses the independent review findings for the represented
JAX 0.12.1 `_least_upper_bound` path.

- Invalid-node failures now preserve the source `dtype=...` label and
  source-shaped dtype/node text, for example
  `dtype=dtype('float32') is not a valid dtype for JAX type promotion.`
- The non-unique-LUB branch now retains the complete source diagnostic,
  including nodes, candidate options, and the maintainer-report text.
- Tests use the production `least_upper_bound_with_cache` wrapper with an
  isolated test cache. They exercise a real successful hit, repeated failure
  misses without insertion, order/duplicate and promotion/x64/catalog key
  dimensions, recency, 512-entry eviction, and concurrent misses.

The production cache remains private and uses no new dependency or public test
API. Empty public promotion input handling remains at its existing caller
boundary; exact upstream exception-class mapping for unsupported source
objects remains active outside this bounded metadata slice.

Verification:

- `cargo test --lib --no-default-features -- --test-threads=1`: 8 passed.
- `cargo test --test dtypes_test --no-default-features`: 23 passed.
- `cargo clippy --lib --tests --no-default-features -- -D warnings`: passed.
- `rustfmt --edition 2024 --check src/_src/dtypes.rs tests/dtypes_test.rs`:
  passed.
