# Store sentinel fidelity review

Review date: 2026-12-12. Primary checkpoint: `485ed6f`.

## P1: storing the canonical empty marker becomes an occupied value

Pinned `jax/_src/linear_util.py` stores the supplied value directly in `_val`
and tests emptiness by identity against `_EMPTY_STORE_VALUE`. Consequently,
storing that exact marker into an empty Store leaves it empty: truthiness is
false, reading `val` raises `StoreException("Store empty")`, and another
store operation remains allowed.

`src/_src/linear_util.rs::Store::store` instead unconditionally transitions
to `StoreState::Occupied(Arc::new(value))`. The public typed input
`Store<EmptyStoreValue>::store(empty_store_value())` therefore becomes occupied
and permits a read, contrary to the source identity test. `EqualStore`
delegates its initial storage to the same method and inherits the discrepancy.

Preserve the canonical marker's identity through the accepted typed boundary;
fresh marker instances must remain valid occupied values. Preserve the
existing treatment of valid `None`, false, zero, and empty strings and keep
callbacks/destructors outside storage locks. Add decisive sentinel-identity
regressions for Store and EqualStore before bounded graph completion.

## Evidence and scope

Direct source comparison: pinned `linear_util.py` lines 89–142 and current
Rust `StoreState`, `Store::store`, `val`, `is_occupied`, and `EqualStore`.
The existing passing 372-test snapshot does not cover this case. No new
behavior test has yet been run for this finding, and no production code was
changed during this review. The reviewed Store candidates remain active;
the graph preview is `.degraph/linear-stores-preview-20261212.json`.

The guarded Rust index at `485ed6f` resolves the Store paths and methods but
does not establish sentinel semantics. Previous accepted Store reviews are
bounded evidence superseded by this additional open finding.
