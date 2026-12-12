# Core `clean_up_dead_vars` author evidence

Status: bounded core utility slice, 2026-12-12.

The pinned `jax/_src/core.py:4444-4451` helper is translated by
`src/_src/core.rs::clean_up_dead_vars`:

- input atoms are snapshotted while the equation read lock is held, then the
  lock is released before environment mutation or dropped values run;
- literals are ignored and non-literal `Var` inputs are deduplicated through a
  `HashSet`, retaining the source's deliberately unspecified set iteration
  order;
- a missing `last_used` key raises `CoreIrError::KeyError` carrying the exact
  `Var` identity;
- only a mapped equation with `JaxprEqn::is_same(eqn)` removes an environment
  entry with `IndexMap::shift_remove`; `None` and other equations retain it;
- a missing environment key raises the same payload-bearing `KeyError`, with
  earlier deletions left in place.

`CoreIrError::KeyError { key: Var }` reports `SourceErrorClass::KeyError`.
Its ordinary Rust `Display` is the non-fallible convenience text `KeyError`;
`try_source_message` delegates to `Var::try_repr` for source diagnostics and
preserves aval-provider failures instead of eagerly formatting or inventing a
fallback type name.

The `clean_up_dead_vars!` macro forwards each expression once to the shared
function. `clean_up_dead_vars` is intentionally generic over the typed
`IndexMap<Var, V>` environment and does not add a VM, native provider, or
external NumPy behavior. The source helper's broader callers and any
drop-order policy beyond this lock-release boundary remain outside this slice.
