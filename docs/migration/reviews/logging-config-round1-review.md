# Logging configuration round-1 scoped re-review

Review date: 2026-12-10

Scope: the prior logging registry finding and the author's follow-up changes in
`src/_src/logging_config.rs`, `src/_src/hardware_utils.rs`,
`src/_src/lru_cache.rs`, and their focused tests. The pinned upstream sources
are `jax/jax/_src/logging_config.py`, `hardware_utils.py`, and `lru_cache.py`.
This is a bounded re-review, not a whole-project logging or native-backend
completion claim.

## Prior finding status

The prior P1 finding, that the Rust logger registry was disconnected from
production producers, is **addressed for the reviewed slice**.

- All hardware diagnostic call sites (AMD probe failures and `/dev/shm`
  failures) pass through the shared helper in
  `src/_src/hardware_utils.rs:208-223`, which routes to the canonical
  `jax._src.hardware_utils` logger at the corresponding Debug or Warning
  level. This is not limited to `emit_log_for_test`; the real probe paths at
  lines 260, 294, and 349 use the same helper.
- Real LRU cache hits, misses, and evictions use
  `jax._src.lru_cache` through `src/_src/lru_cache.rs:164-172,266-268,321-328`.
  The focused cache test exercises those real `get`/`put` paths and observes
  the canonical logger name and levels.
- The logger hierarchy applies origin-level filtering, child-to-parent handler
  propagation, and the source debug-handler duplicate filter. With no
  configured handler, Warning-and-above records go through the explicit
  `lastResort` equivalent at `logging_config.rs:396-401`; with global logging,
  the shared handler is attached to both `jax` and `jaxlib`.
- `emit_log` snapshots handlers while holding the registry mutex and invokes
  them only after dropping it (`logging_config.rs:366-409`). The hardware
  override similarly clones its callback before invocation
  (`hardware_utils.rs:208-223`). This preserves reentrant custom-handler
  operations instead of invoking callbacks under either mutex.

The native C++ setter remains an active provider boundary. `_set_cpp_min_log_level`
calls the installed `CppMinLogLevelProvider` and reports
`NativeProviderUnavailable` when no provider is installed; it does not claim
native success or replace the boundary with a test-only fake.

## Verification

On Windows:

- `cargo test --test logging_config_test`: **7 passed**.
- `cargo test --test hardware_utils_test`: **10 passed**.
- `cargo test --test lru_cache_test`: **15 passed**.
- `cargo clippy --test logging_config_test --test hardware_utils_test
  --test lru_cache_test --test deprecation_test -- -D warnings`: **passed**.
- `cargo test --all-targets`: **passed** (all current targets).
- `cargo clippy --all-targets -- -D warnings`: **failed** on the unrelated
  `src/_src/effects.rs:17` unused `num_bigint::BigInt` import.
  The scoped Clippy command above remains green; this review did not alter the
  unrelated file.

The hardware test uses the public synthetic emission hook for deterministic
severity checks, while the actual probe call sites were source-inspected. The
environment did not force every OS error branch (for example, KFD read
failure), so those branches are not claimed as runtime-exercised here. The
native C++ ABI/provider and platform stderr capture remain integration limits,
not regressions in this fix.

The pinned source checkout is JAX 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. No source, Cargo, or graph/index
state was modified by this review.
