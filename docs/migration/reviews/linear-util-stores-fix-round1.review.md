# `jax._src.linear_util` Store fix round-1 review

Review date: 2026-12-12.

Scope: commit `52271be` (`src/_src/linear_util.rs` and the focused Store
regressions), re-reviewed against the prior Store review, the updated author
contract, and pinned `jax/jax/_src/linear_util.py` lines 90–142. This is a
bounded fix review; `WrappedFun`, transformation callers, and native
integration remain active.

## Finding status

No remaining actionable findings in the submitted fix.

- Provider comparison/truthiness failures now return a suppressed
  `StoreException("Store occupied")` with `Error::source() == None` while
  retaining the exact provider error in a separate `handler_context`. The
  context preserves a supplied `SourceError` class, message, and cause, and
  the Arc-held provider object remains the original error instance.
- A false comparison now returns the exact not-equal message with suppression
  enabled and separately retains the original occupied exception as context.
  The occupied context itself remains unsuppressed, matching the source’s
  original caught exception before `raise ... from None` creates the mismatch
  error.
- The new `suppress_context()`/`handler_context()` accessors keep implicit
  context separate from `std::error::Error::source()`, so the fix does not
  accidentally expose a suppressed context as an explicit cause.

## Regression and interaction checks

- `EqualStore::store_with` obtains an Arc snapshot and releases every storage
  mutex guard before invoking the equality/truthiness provider. Callback
  reset/store mutation still survives, and provider errors, false results,
  and callback panics cannot execute a callback or value destructor under the
  storage guard. `Store::reset` continues replacing state before dropping the
  prior value, preserving reentrant destructor safety.
- Empty-marker singleton identity, valid `None`/`false`/zero/empty-string
  occupancy, Arc value identity, exact StoreException messages, and
  single-assignment behavior remain unchanged.
- Generic `PartialEq` and explicit fallible-provider adapters, constructor and
  empty-marker aliases, `_missing_debug_info` aliases, and all bang macros
  continue to use the shared implementations and `$crate` hygiene.
- The earlier DebugInfo privacy, newline-regex, and nonempty flat-index
  cleaning fixes remain present in this commit and pass the same focused
  target.

## Verification

- `cargo test --test linear_util_test`: **16 passed**.
- `cargo clippy --test linear_util_test -- -D warnings`: **passed**.
- `cargo test --test deprecation_test`: **17 passed**.
- `cargo clippy --test deprecation_test -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.

The pinned upstream checkout remains JAX 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The connected GitNexus registry
does not contain this Store-fix branch’s current Rust symbols, so no
graph-backed caller or completeness claim is made. No source, Cargo, Git
metadata, graph, or index files were modified; only this owned review and the
original review’s status note were written.

