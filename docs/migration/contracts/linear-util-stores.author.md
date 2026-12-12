# `linear_util` Store contract

This slice ports the pinned `StoreException`, `EmptyStoreValue`, `Store`, and
`EqualStore` definitions from `jax/_src/linear_util.py` lines 90–142.

`Store<T>` is a typed Rust adaptation of Python's arbitrary object slot. Its
state uses an identity-bearing process singleton for empty state and an
`Arc<T>` for an occupied value. Consequently `Store<Option<T>>` can store a
valid `None`, as can `Store<bool>` store `false`, `Store<i32>` store `0`, and
`Store<String>` store an empty string. `val` returns a shared handle, not a
deep clone, so repeated reads preserve value identity. `StoreException`
messages are exactly `Store empty` and `Store occupied`.

`EqualStore` first stores an empty value normally. Once occupied, it invokes
an explicit fallible equality/truthiness provider outside the storage mutex.
`true` retains the original object; `false` raises
`Store occupied with not-equal value`; any provider error raises the original
`Store occupied` exception with no source cause, matching `raise ... from None`.
The resulting error exposes the handled provider `SourceError` (including its
class, message, and cause) through a separate `handler_context` channel while
keeping `Error::source()`/display suppression equivalent to `from None`.
False comparisons retain a separate handled context containing the original
occupied exception. Provider callbacks may reset or store into the same store,
and that current mutation survives. Reset takes and drops old values after
releasing the guard, so reentrant destructors cannot deadlock.

The source `WrappedFun` and transformation callers remain active; this slice
does not invent a Python VM or dynamic equality runtime. The explicit provider
is the narrow typed seam needed for fallible comparison/truthiness behavior.

## Source-to-Rust method record

| Source method/property | Rust behavior and evidence |
| --- | --- |
| `Store.__init__` | `Store::new` starts with the shared empty-marker identity; `Store<Option<T>>` proves `None` is an occupied value. |
| `Store.store` | `Store::store` accepts one value, preserves its `Arc` identity, and returns exact `Store occupied` on a second call without replacement. |
| `Store.reset` | `Store::reset` restores the singleton empty state and drops the prior value after unlocking; the reentrant `DropProbe` test observes the unlocked state. |
| `Store.val` | `Store::val` returns a shared handle or exact `Store empty`; repeated reads are pointer-identical. |
| `Store.__bool__` | `Store::is_occupied` checks presence only, so `false`, `0`, and empty strings remain valid occupied values. |
| `EqualStore.__init__` | `EqualStore::new` delegates to `Store::new`. |
| `EqualStore.store` | Empty delegates to Store; occupied uses equality, retains the old object on `true`, and returns exact not-equal text on `false`. |
| `EqualStore.store` exception path | `store_with` delegates comparison/truthiness to the explicit provider outside locks; provider errors return `Store occupied` with `Error::source() == None`, matching `from None`. |
| `EqualStore.val/reset` | Both delegate to the wrapped Store; callback and destructor tests verify current mutation and reentrant safety. |
