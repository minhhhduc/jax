# Linear-util Store marker fix evidence

Status: bounded sentinel correction, 2026-12-12.

The pinned source at `jax/jax/_src/linear_util.py:89-142` keeps the supplied
object directly in `_val` and tests emptiness by identity against the one
module marker. Therefore storing the canonical marker into an empty `Store`
must leave it empty; a fresh `EmptyStoreValue()` object is an ordinary stored
value.

The Rust adapter preserves this behavior for owned insertion values with the
existing `Any + 'static` typed boundary. `Store::store` and
`EqualStore::store`/`store_with` inspect only these established
representations:

- direct `EmptyStoreValue`, compared by its internal `Arc` identity;
- direct `Arc<dyn Any + Send + Sync>` handles containing an
  `EmptyStoreValue`, matching the established `CoreIrValue` representation.

Other `Box`/`Arc` wrappers are not recursively assigned marker semantics.
Non-insertion operations remain generic over `T`; borrowed or non-`'static`
Rust insertion values are outside this typed adapter rather than being
silently normalized.

Canonical-marker insertion returns success while retaining the empty state,
so `val()` still reports `Store empty`, `is_occupied()` is false, and a later
fresh value may be stored. Occupied stores still reject every later value.
`EqualStore` delegates the empty insertion path to `Store`, while occupied
comparison retains its existing equality/error/context behavior. Existing
valid `None`, false, zero, empty-string, callback, and destructor tests remain
unchanged; no storage lock is held across callbacks or value destruction.

Focused regressions cover direct `Store`, `EqualStore`, and the established
dynamic `CoreIrValue` handle, including canonical identity, fresh marker
occupancy, subsequent writes, and occupied rejection.
