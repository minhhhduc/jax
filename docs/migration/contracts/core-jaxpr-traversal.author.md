# Core Jaxpr traversal implementation

This slice ports the bounded `jaxprs_in_params` and `subjaxprs` helpers from
JAX 0.12.1 (`core.py:316-329`). The helpers are lazy, preserve insertion and
equation order, inspect tuple values exactly one level, and yield cloned
identity handles for direct `Jaxpr` values. An explicit `JaxprTuple` tag keeps
plain Rust vectors from being mistaken for Python tuples.

`JaxprParams` remains the existing `Arc<RwLock<IndexMap<...>>>`. Its typed
provider captures keys only on the first advancement, reads each current value
under a short lock, and checks the observed key sequence at subsequent outer
advancements. Existing-key replacement is therefore live; an observed key
insertion, deletion, or reorder returns source-shaped `RuntimeError` and the
iterator is fused. Equation traversal similarly reads the current list index
between yields, exposing ordinary append/removal behavior without retaining a
lock guard.

The narrow provider protocol uses owned boxed standard iterators with item type
`Result<CoreIrValue, SourceError>` and preserves the first provider
`SourceError`, including its cause. Tuple iteration is completed before the
next mapping value or equation is requested. The provider and boxed iterators
intentionally have no additional `Send`/`Sync` bounds.

Function-like `jaxprs_in_params!` and `subjaxprs!` macros forward to these same
functions. Focused tests cover classification, laziness, identity/order,
live replacement and equation mutation, structural failure, provider cause
retention/fusion, explicit tuple handling, and macro forwarding.

Recursive descent, visited sets, deduplication, caller conversions, and full
public re-exports remain active follow-up work outside this slice.
