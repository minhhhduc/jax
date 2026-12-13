# Review: SourceMap value fidelity

Candidate reviewed: `e353d971bd4309a5959999e5e4118b5cf8391afd` in
`worktrees/sourcemap-value-fidelity`, based on the independently reviewed JSON
implementation. The pinned reference is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Result

No actionable findings remain in this bounded slice.

- `SourceMapValue` string and sequence cross-views compare exact UTF-16 units,
  preserve list/tuple kind, and retain live-handle behavior. Nullable `Some`
  values compare correctly with ordinary strings; JSON arrays use the same
  sequence-kind rule.
- Nested mapping views compare outer/line sequence kind and exact segment
  numeric values, including canonical bool/int/integral-float equality.
- Numeric hashes canonicalize equal bool/int/finite-float values, signed zero,
  and the retained NaN equality adaptation. String and nested mapping hashes
  use the same scalar representation as their equal dynamic views.
- `source_hash` preserves list/dict rejection and field/nested validation order,
  with the source-shaped quoted `unhashable type: 'list'` and
  `unhashable type: 'dict'` messages. The implementation makes no claim of
  CPython's randomized numeric hash algorithm.
- Existing live aliases, JSON UTF-16 key/repr behavior, scanner diagnostics,
  mappings TypeError behavior, and duplicate/order fixes remain unchanged.

## Checks and evidence

- `cargo test --test sourcemap_json_test --test sourcemap_test -- --nocapture`:
  14 + 18 passed.
- `cargo test --lib sourcemap::hash_contract_tests -- --nocapture`: 4 passed.
- Strict clippy for the focused integration tests and library passed.
- `cargo fmt --all -- --check` and `git diff --check` passed.
- Public callers and SourceMap tests were searched; no unupdated callers were
  found. The Rust GitNexus index is stale for this candidate; no graph/index,
  source, Cargo, Python, or native files were changed by this review.

Provider, source-mapper, exact CPython randomized hash, and broader constructor
frontiers remain active; this artifact does not claim full SourceMap closure.
No commit or push was made.
