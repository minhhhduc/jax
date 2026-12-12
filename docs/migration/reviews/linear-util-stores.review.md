# `jax._src.linear_util` Store review

Review date: 2026-12-12.

Scope: commit `713c323` (`src/_src/linear_util.rs`, its linear-util macro
forwards, and the additions to `tests/linear_util_test.rs`) against the
pinned `jax/jax/_src/linear_util.py` lines 90–142 and
`docs/migration/contracts/linear-util-stores.author.md`. This is a bounded
review of `Store`, `EqualStore`, and the empty-marker adapters; the source
`WrappedFun` and transformation callers remain active.

Status after round-1 fix review: the single context-preservation finding was
addressed by commit `52271be`; see
`linear-util-stores-fix-round1.review.md` for the re-review. The finding text
is retained as historical review context.

## Finding

### P2 — `EqualStore` drops Python’s suppressed handled-exception context

In the source, the occupied path first raises `StoreException("Store
occupied")`, catches that original exception, and then evaluates equality and
truthiness. If either operation fails, `raise e from None` preserves the
original StoreException while setting `__cause__` to `None` and suppressing
display of the chain; Python still retains the comparison/truthiness exception
as `e.__context__`. This is distinct from `Error::source()`/`__cause__` and is
the same kind of separately retained context represented by the existing
`CoreError::handler_context` field.

`EqualStore::store_with` (`src/_src/linear_util.rs:218-235`) instead discards
the provider error (`Err(_)`) and synthesizes a fresh `StoreException` with
`Error::source() == None`. Its visible class/message and no-cause behavior
match the author contract, but callers cannot inspect the handled comparison
or truthiness failure at all. The current regression test checks only the
message and `source() == None`, so it would pass despite this loss.

Preserve the handled provider error in a separate context channel on
`StoreException` (without exposing it through `Error::source()`, which must
remain `None` for the `from None` behavior), or document and explicitly accept
this narrowed error-model difference before enabling source callers that
inspect exception context. Keep the generic typed provider boundary in mind:
the fix needs a concrete error/context representation rather than silently
requiring every infallible `PartialEq` adapter to implement `Error`.

## Behavior checked without findings

- `empty_store_value()` and `_empty_store_value()` return one process-wide
  identity marker. `Store::new` and `reset` use that marker; the private state
  representation cannot confuse a valid `Store<Option<T>>` value of `None` with
  empty state. Focused tests also cover occupied `false`, `0`, and empty-string
  values.
- `Store::store` is single-assignment and preserves the first value on a
  second attempt. `val` returns an `Arc` handle, so repeated reads preserve
  pointer identity. Empty and occupied diagnostics are exact
  `StoreException` messages (`Store empty` and `Store occupied`).
- `reset` replaces state while holding the mutex, then drops the old state
  after the guard is released; the reentrant `DropProbe` confirms that a
  destructor can inspect the same store without deadlock.
- `EqualStore` first uses normal Store insertion. For occupied stores, the
  equality/truthiness provider runs after `current()` releases all storage
  guards. `true` retains the old value unless the provider mutates the store;
  `false` returns the exact not-equal message without replacing the old value;
  callback-induced reset/store mutations survive. Provider panics are not
  converted into success.
- The generic `PartialEq` adapter, explicit fallible provider, constructors,
  empty-marker aliases, `_missing_debug_info` aliases, and bang macros route
  through shared implementations with `$crate` hygiene and single evaluation.
- The previous DebugInfo privacy, newline-regex, and nonempty flat-index
  cleaning fixes remain present and covered by the same focused test target.

## Verification

- `cargo test --test linear_util_test`: **14 passed**.
- `cargo clippy --test linear_util_test -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.

The pinned upstream checkout is JAX 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The connected GitNexus registry
does not contain this Store branch’s Rust symbols; no graph-backed caller or
completeness claim is made. No source, Cargo, Git metadata, graph, or index
files were modified by this review.

