# Store and EqualStore property-completion readiness

Review date: 2026-12-13. This is a read-only readiness assessment, not a
completion authorization or graph mutation. The primary worktree remains at
the accepted Store implementation; the typed-property candidate
`c4aad143848209eb63e621cdeb3a3c18d1b36d75` is isolated and its method-level
`where` fix is not yet accepted.

## Result

For the exact pinned `Store` and `EqualStore` classes, the existing Rust
storage methods plus a real no-argument `#[property]` metadata marker are the
smallest sufficient source adaptation. These classes do not use
`use_cpp_class`, `use_cpp_method`, `cached_property`, setters, or deleters in
the pinned source. Rust method syntax (`store.val()`) is therefore the
intentional caller spelling; a Python-like descriptor runtime or native class
collector is not required for these two class roots.

They are **not ready for closure yet**. The primary Rust worktree has not
integrated the property attribute, and the frozen candidate's review found a
real macro `where`-clause preservation defect. Root must wait for the author
fix, fresh candidate gates, and current-primary source evidence before any
Store/EqualStore state change.

## Exact source-owned subtree

Pinned source: `jax/jax/_src/linear_util.py:89-142`, JAX revision
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

The canonical working graph currently has 225 deactive nodes and 196
deactive edges, from `.degraph/mesh-ring-deactivation-20261213.json`. Both
class roots and every owned descendant below are still active:

| Root | Exact owned descendants (count) |
| --- | ---: |
| `class:jax/jax/_src/linear_util.py#Store` | 12 |
| `class:jax/jax/_src/linear_util.py#EqualStore` | 11 |

The `Store` subtree is exactly: the class, `Store.property`, `__init__`,
`__nonzero__`, `reset`, `store`, `val`, the `self` and `val` parameters, and
the `__slots__`, `_val`, and `__bool__` variables. The `EqualStore` subtree is
exactly: the class, `EqualStore.property`, `__init__`, `reset`, `store`,
`val`, the `self` and `val` parameters, and the `__slots__`, `_store`, and
`store.okay` variables. The union is 23 active nodes, with 38 internal edges.

The union has 22 active crossing edges. They include the active module and
`WrappedFun` class-to-class edges, active transformation/API callers of
`store`/`val`, the `StoreException` and `_EMPTY_STORE_VALUE` dependencies,
and the `EqualStore -> Store` delegation edges. These callers and support
nodes must remain active; their crossing status does not block deactivating
the two exact class subtrees after their own contract is satisfied. If only
these 23 nodes were added to the current deactive set, the structural counts
would become 248 deactive nodes and 234 deactive edges, with the global edge
rule (edge deactive iff both endpoints are deactive) applied by the
coordinator.

## Source-to-Rust behavior audit

The source and accepted Store reviews establish the following complete
method behavior:

- `Store.__slots__ = ("_val",)`, `__init__`, `store`, and `reset` map to
  private Rust state with a process-wide identity-bearing empty marker.
  Canonical marker insertion remains empty; fresh markers, `None`, `false`,
  zero, and empty strings remain valid occupied values.
- `Store.val` returns the existing `Arc` handle or exact `Store empty`; it
  does not clone payloads or change the error. `is_occupied` is the typed
  `__bool__`/`__nonzero__` adaptation and tests truthiness by presence, not
  stored-value truthiness.
- `EqualStore.__init__`, `val`, `reset`, and `store` preserve the one-level
  delegation. Equality/truthiness runs after releasing storage guards; true
  retains the original object, false reports exact
  `Store occupied with not-equal value`, and provider failure reports the
  suppressed `Store occupied` while retaining handled context separately.
  Reentrant callbacks and destructors, error class/message/cause, and Arc
  identity are covered by the accepted Store and auxiliary reviews.
- Existing `store!`, `equal_store!`, and empty-marker aliases remain shared
  hygienic forwards. No Store/EqualStore caller or method body is rewritten by
  property metadata.

The source has only the two ordinary `@property` declarations on `val`.
There is no `use_cpp_class` or `use_cpp_method` on either class, so the
generic native-copy and stacked property/use-cpp frontiers do not belong to
this exact class closure. `WrappedFun`, transformation callers, dynamic
subclass behavior, and unrelated properties in `linear_util.py` remain
active.

## Property candidate gate

The frozen candidate correctly retains the actual getter in
`Option<Getter>`, delays the blank `AssertionError` for a missing getter until
`_original_func`, preserves method bodies and borrowed returns, and annotates
both `Store::val` and `EqualStore::val`. Its focused runtime checks also
confirm empty errors, getter non-invocation during metadata construction, and
existing Store behavior.

However, its generated function-pointer type does not carry method-level
`where` clauses. That is the accepted P1 finding in
`property-descriptors.review.md`; it must be fixed or explicitly rejected by
the parser before this source-owned property frontier can close. The absence
of `cached_property`, Python descriptor lookup, and native class replacement
is not a Store/EqualStore blocker because none is used by these classes, but
those broader source nodes must remain active.

The follow-up audit also found a separate generic-fidelity issue in the
candidate's `_original_func` path: it groups a `CachedProperty` whose getter
is absent with the ordinary `property` missing-getter assertion. Pinned JAX
asserts only the ordinary-property branch; the cached branch returns its
callable field without that assertion. This does not affect Store or
EqualStore, which have ordinary getters only, but it remains a candidate gate
for honest generic property support and must be fixed or narrowed before the
candidate review can be accepted.

## Evidence and checks

Current primary graph hashes are working
`28e20ae74b383b83368e4251393d24f1c9159e621f1082ccf703744092426119` and
immutable reference
`536f5277dcfe59144e390088c2f7bff69d5c20f7e8ccbc2acdadc5c758f62c3a`.
The fresh primary Rust gate receipt records index commit
`3c899ce164a8dbc634b5b798bb11af7e90581420` (362 files, 7,546 nodes, zero
cycles); it represents the primary Store implementation but not the isolated
property candidate. No index refresh or graph write was performed here.

Current primary checks:

- `cargo test --test linear_util_test --test linear_util_aux_test`: 20 + 6 passed;
- strict focused Clippy (`-D warnings`): passed;
- `cargo fmt --all -- --check`: passed; and
- `git diff --check`: passed.

Readiness conclusion: after the property macro `where` fix is independently
reviewed and fresh gates verify the primary integration, the two class roots
are bounded candidates for closure with 22 active crossings. No broader
`linear_util` or generic property subtree completion follows.
