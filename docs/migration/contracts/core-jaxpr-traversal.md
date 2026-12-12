# Core Jaxpr traversal contract

Status: source-verified research handoff. This document specifies the bounded
translation contract for `jaxprs_in_params` and `subjaxprs`; it does not add
production code, tests, exports, or graph-state changes. All source nodes and
their callers remain active.

## Coordinator implementation decisions

These decisions supersede the generation-wrapper and iterator-thread-bound
proposals below. They preserve the existing core storage interfaces.

- Keep `JaxprParams` unchanged. On first outer advancement, retain its ordered
  keys, then read each current value under a short guard when that position is
  reached. Compare the current key sequence at outer advancements; observed
  size/key/order changes produce the documented `RuntimeError`. Do not add a
  new map owner or claim detection of every transient write between advances.
- Do not snapshot values or equations, hold guards across yields, or check
  outer-map changes in the middle of an already selected tuple iteration.
  The equation iterator reads its current list index on each advancement.
- Use the explicit immutable `JaxprTuple` tag. A plain `Vec` remains a list
  or opaque value and is never silently classified as a tuple.
- The required narrow provider adapter exposes values-iterator creation,
  tuple classification/iterator creation, and Jaxpr classification. Reuse
  boxed standard `Iterator<Item = Result<CoreIrValue, SourceError>>` values;
  separate wrapper traits for identical iterator operations are unnecessary.
- Do not add `Send`/`Sync` to providers or iterators merely because stored
  values already have those bounds. The source generator has no such promise.
- Add `RuntimeError` to the existing `SourceErrorClass` if needed; reuse the
  current source error/cause representation rather than a new error framework.

Python specifies dynamic dictionary views and permits iteration failures
when keys are added or deleted. The typed structural-mutation check above is
an explicit adapter behavior within that contract, not a reproduction of all
CPython hash-table mutation internals. Existing-value replacements and live
list traversal are preserved. See the
[Python 3.12 dictionary-view contract](https://docs.python.org/3.12/library/stdtypes.html#dictionary-view-objects).

Baseline: JAX 0.12.1, commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, reference checkout `jax/`.

## Evidence and graph binding

The exact source is `jax/jax/_src/core.py:316-329`:

```python
def jaxprs_in_params(params) -> Iterator[Jaxpr]:
  for val in params.values():
    vals = val if isinstance(val, tuple) else (val,)
    for v in vals:
      if isinstance(v, Jaxpr):
        yield v

def subjaxprs(jaxpr: Jaxpr) -> Iterator[Jaxpr]:
  """Generator for all subjaxprs found in the params of jaxpr.eqns.
  Does not descend recursively into the found subjaxprs.
  """
  for eqn in jaxpr.eqns:
    yield from jaxprs_in_params(eqn.params)
```

Pinned upstream GitNexus was queried through the local helper with repository
`jax` (the ambient MCP registry did not list that alias, but the repository
store and `registry.json` did). The exact symbol UIDs are:

| Symbol | GitNexus UID | Depgraph node | Source |
| --- | --- | --- | --- |
| `jaxprs_in_params` | `Function:jax/_src/core.py:jaxprs_in_params` | `function:jax/jax/_src/core.py#jaxprs_in_params` | 316-321 |
| `subjaxprs` | `Function:jax/_src/core.py:subjaxprs` | `function:jax/jax/_src/core.py#subjaxprs` | 324-329 |

The upstream index was pinned at the analyzed JAX revision with 1,816 files,
65,337 nodes, and 170,934 edges. The canonical project graph snapshot is the
coordinator's `135 deactive / 285,399 active` node state; both traversal nodes
and all dependent callers in this slice remain active. The Rust-only index is
separate and was current at `4b7e574`, with 313 files and 6,640 nodes; this
documentation-only worker did not refresh or mutate it.

## Exact source semantics

### `jaxprs_in_params`

The function accepts an untyped mapping-like object and returns a fresh Python
generator on every call. Its generator body does no work until the first
`next()`:

1. Call `params.values()` and iterate the returned values in mapping order.
2. For each value, test `isinstance(val, tuple)`.
3. A tuple is iterated exactly once, at one level. A non-tuple is wrapped as a
   one-element sequence.
4. For each selected item, test `isinstance(item, Jaxpr)` and yield only
   matching items.
5. Resume at the next tuple item, then the next mapping value, preserving this
   order.

The discrimination is deliberately narrow:

| Parameter value | Traversal |
| --- | --- |
| `Jaxpr` | Yield once |
| `tuple(Jaxpr, ...)` | Inspect each member and yield matching members |
| nested tuple | Inspect the nested tuple as one item; do not descend into it |
| `list[Jaxpr]` | Treat the list as one non-tuple item; yield nothing |
| arbitrary non-tuple | Inspect once; normally yield nothing |
| empty tuple | Yield nothing |

There is no recursive walk, deduplication, visited set, key in the output, or
validation of unrelated parameter values. A tuple member that is not a Jaxpr
is ignored; it is not an error. The mapping key is never yielded or attached
to the result.

### `subjaxprs`

`subjaxprs(jaxpr)` also returns a fresh lazy generator. On each advancement it
iterates `jaxpr.eqns` in equation-list order and delegates each equation's
`params` to `jaxprs_in_params`. It yields direct one-level parameter Jaxprs
only; it does not call itself recursively and does not descend into a yielded
Jaxpr. Recursion, if desired, belongs to callers such as `jaxpr_util._all_eqns`
and `test_util.iter_eqns`.

The first equation's parameter traversal completes before the second equation
is inspected. Consequently, a yielded Jaxpr appears before later equations,
and an error stops the generator before later values or equations are touched.

## Laziness, identity, and mutation boundary

The source promises generator shape and ordering, not a snapshot API:

* every invocation produces a distinct generator object;
* calling either function does not inspect the mapping or equation list;
* work, filtering, and any provider failure occur during iteration;
* callers consume the generator once and may stop early;
* source Jaxpr, equation, list, and dictionary objects are mutable, but the
  pinned baseline callers do not mutate the traversed `params` or `eqns` while
  consuming these helpers.

The Python dictionary view is dynamic. An existing-key value replacement is
visible to later iteration and does not move that key. Adding or deleting a
key during iteration may raise `RuntimeError` on a later advance; the exact
placement/order of structurally changed keys is an incidental CPython detail,
not a guarantee to reproduce. The source list iterator is also index-based:
an appended equation can become visible, while removal can shift or skip a
later index. These are distinct from the required one-level traversal order.

The typed Rust cursor must therefore read lazily before the first `next()` and
again between every yield. It must not snapshot mapping values or equation
lists at function-call time, and it must never hold a read guard across a
yield. Each advance acquires a short read guard, reads the current value or
equation at the cursor, releases the guard, and only then yields. Existing
value replacements are consequently live. Equation append/remove follows
ordinary index-cursor behavior; no extra structural snapshot is introduced.

For `JaxprParams`, structural key insertion/deletion observed by the cursor
must return the documented source-shaped `RuntimeError` at the outer advance,
while value replacement remains live. The map owner needs a structural
mutation generation (or equivalent owner metadata) that changes on key/order
mutation but not value replacement. The current raw `Arc<RwLock<IndexMap<...>>>`
alias has no generation hook, so implementation must route typed writes
through its owning adapter or explicitly document that raw lock writes cannot
provide this check; it must not silently call a values snapshot equivalent.

## Existing Rust representation and minimum adapter

The current core representation is:

```rust
pub type CoreIrValue = Arc<dyn Any + Send + Sync>;
pub type JaxprParams = Arc<RwLock<IndexMap<String, CoreIrValue>>>;
```

`Jaxpr`, `JaxprEqn`, and their identity/sharing rules already exist. The
`IndexMap` preserves the parameter insertion order required by the source,
and `CoreIrValue` can carry or downcast a direct `Jaxpr`. Existing abstract
value/flat-tree providers and typed effect values are unrelated: do not use a
flat-tree helper to infer parameter tuples, and do not introduce a competing
dynamic-value hierarchy.

`Any` cannot discover an unbounded family of Rust tuple arities. A Rust
`(Jaxpr, Jaxpr)` and `(Jaxpr, Jaxpr, Jaxpr)` are different concrete types, and
`Vec<CoreIrValue>` has no source-level tuple/list tag. This is a Rust language
representation constraint, not permission to treat every `Vec` as a Python
tuple or to add a Python VM.

The canonical baseline is an explicit, source-shaped tuple handle stored
inside `CoreIrValue`: `JaxprTuple(Arc<[CoreIrValue]>)`. Traversal recognizes
only that handle and direct `Jaxpr`; a plain `Vec<CoreIrValue>` or any future
list handle remains a non-tuple scalar. The tuple handle flattens one level
only, preserves element order, and carries no recursive traversal behavior.

Arbitrary mapping and tuple-subclass behavior requires a narrow fallible
provider adapter sharing this same cursor/order algorithm. It is not an
optional semantic scope exclusion. The adapter must expose only the
operations the source helper performs, with boxed owned iterators so no
self-referential borrow is needed:

```rust
pub trait JaxprTraversalProvider: Send + Sync {
    /// Called on the first cursor advance, not at helper-call time.
    fn values_iter(&self) -> Result<Box<dyn JaxprValuesIter>, SourceError>;

    /// Called lazily for each value. `None` means non-tuple; `Some` owns a
    /// one-level tuple-item iterator.
    fn tuple_iter(
        &self,
        value: &CoreIrValue,
    ) -> Result<Option<Box<dyn JaxprTupleItemsIter>>, SourceError>;

    /// Called for each scalar/tuple item immediately before a possible yield.
    fn as_jaxpr(&self, value: &CoreIrValue) -> Result<Option<Jaxpr>, SourceError>;
}

pub trait JaxprValuesIter: Send {
    fn next_value(&mut self) -> Result<Option<CoreIrValue>, SourceError>;
}

pub trait JaxprTupleItemsIter: Send {
    fn next_item(&mut self) -> Result<Option<CoreIrValue>, SourceError>;
}
```

The actual ownership may use generic associated iterators internally, but the
public erased form must own `Arc`-backed state and never return references tied
to a temporary lock guard. The provider's `SourceError` retains source class,
message, and cause. `JaxprParams` supplies the canonical typed provider with
the explicit `JaxprTuple` tag; custom mappings and tuple subclasses supply
fallible adapters using the same core cursor, not parallel traversal logic.

The following are explicitly not faithful choices:

* downcasting `Vec<CoreIrValue>` and calling it a tuple;
* recursively walking any nested collection;
* eagerly collecting all values at function-call time;
* deduplicating by Jaxpr identity in the helper;
* interpreting arbitrary `Any` values through reflection or a Python bridge.

## Proposed Rust-facing behavior

Keep the public helper names and upstream module path in
`src/_src/core.rs`. The exact concrete iterator names are an implementation
choice, but their behavior should be equivalent to:

```rust
pub fn jaxprs_in_params<'a>(params: &'a JaxprParams)
    -> impl Iterator<Item = Result<Jaxpr, CoreTraversalError>> + 'a;

pub fn subjaxprs<'a>(jaxpr: &'a Jaxpr)
    -> impl Iterator<Item = Result<Jaxpr, CoreTraversalError>> + 'a;
```

The canonical convenience functions remain source-shaped: typed callers pass
`&JaxprParams` or `&Jaxpr`. The narrow provider form is an explicit core
adapter for source-like mapping/tuple values, not a replacement public object
runtime.

For the ordinary typed map, the current source-defined callers can use an
infallible convenience projection after the lock/provider boundary is known;
the core iterator should not hide a poisoned-lock or provider error by
returning an empty traversal. If the accepted shared-lock policy proves
infallible for normal construction, the convenience form may expose
`Iterator<Item = Jaxpr>` while retaining the fallible internal adapter.

The iterator state must retain only the provider `Arc`, its owned values
iterator, current outer index/state, and (when applicable) the explicit tuple
iterator plus its element state. This preserves laziness and avoids cloning
or recursively materializing Jaxprs. Each yielded `Jaxpr` is a cloned identity
handle, not a deep copy. A tuple handle is itself metadata only; no source
parameter key or tuple wrapper is returned. `subjaxprs` uses the same cursor
shape over the shared equation list and creates the parameter cursor only when
the outer equation is reached.

### Error and callback order

For ordinary `JaxprParams` and `SharedList`, the only new Rust failure point
is shared-storage/provider access. It occurs when iteration reaches that map
or equation list, before inspecting its item, and then stops; later entries
are not evaluated. Preserve the existing `CoreIrError`/`SourceError` class and
cause when an underlying provider supplies one.

The provider adapter's required order is:

1. obtain the mapping values iterator;
2. obtain the next mapping value;
3. lazily classify tuple versus non-tuple;
4. lazily obtain/iterate tuple items if tagged as a tuple;
5. classify each item as Jaxpr and yield matching items;
6. resume the same tuple iterator before requesting the next outer mapping
   value.

An error at any step is propagated at that step and prevents later callbacks.
The typed `IndexMap` path uses the same order with direct downcasts and the
`JaxprTuple` tag instead of callbacks. Tuple subclass hooks and arbitrary
mapping `.values()` behavior are therefore represented by the narrow provider,
not emulated with `Any` or a generic object runtime.

## Caller and export conversion list

The following direct callers were verified from source and GitNexus. Each
Rust caller must consume the iterator in the same order and decide its own
recursive/visited policy; the traversal helper must not absorb that policy.

| Upstream caller | Required Rust adaptation |
| --- | --- |
| `core.subjaxprs` | equation-list iterator plus parameter iterator; one level only |
| `core.check_eqn` | recursively check each yielded Jaxpr in yielded order |
| `core.eqn_params_const_args` | traverse yielded Jaxprs, then preserve its identity-keyed accumulation |
| `core._pp_subjaxprs` | preserve parameter order and return the caller's `name` alongside each yielded Jaxpr |
| `jaxpr_util._all_eqns_with_traceback` | recurse with visited set and traceback propagation after each yield |
| `jaxpr_util._all_eqns` / `var_defs_and_refs` | recurse according to each caller's existing visited policy |
| `dispatch.jaxpr_has_primitive` / `jaxpr_has_prim_requiring_devices` | recurse and short-circuit on first true result |
| `dispatch.get_intermediate_shardings` | append direct results before recursively appending sub-Jaxpr results |
| `interpreters.pxla.jaxpr_transfer_mem_kinds` | preserve equation-local results, then recurse in order |
| `interpreters.mlir._find_manual_pallas_collective_ids` | union each yielded subtree while preserving early provider errors |
| `pallas.fuser.fuser_utils.jaxpr_all_prims` | recurse and union primitive identities; cache ownership stays with caller |
| `pallas.fuser.fusible_dtype.has_fusion_dtypes` | recurse through direct Jaxprs and short-circuit |
| `pallas.mosaic.pallas_call_registration._barrier_semaphore_tags` | recurse; caller owns its set and visited/caching behavior |
| `pallas.mosaic.pipeline._jaxpr_has_primitive` | recurse and short-circuit |
| `test_util.iter_eqns` | yield current equations, then recurse; it intentionally does not inspect other params itself |
| `tests/debug_info_test._collect_jaxprs` | preserve depth-first order; its pallas grid-mapping scan remains an explicit caller step before traversal |
| API, pjit, and shard-map DCE tests | count equations over root plus direct sub-Jaxprs only |
| `jax.extend.core` re-exports | expose both helpers at the same Rust namespace after implementation |

The source test that monkey-patches `core.subjaxprs` confirms call identity,
not eager materialization: `jax/tests/pallas/tpu_pallas_test.py:7351-7374`
expects one helper call per recursive level and verifies calls increase only
when the caller actually scans another Jaxpr. The translated test should
instrument the Rust helper/provider rather than depend on Python monkey
patching.

## Required focused checks before implementation acceptance

The eventual Rust slice should add checks for:

* direct Jaxpr, explicit tuple, nested tuple, list/`Vec`, empty tuple, and
  unrelated values, proving exact yields and no recursive flattening;
* insertion order of multiple parameter keys and equation order across
  `subjaxprs`;
* fresh iterator state, no work at function call, and work beginning at the
  first advancement;
* direct Jaxpr identity handles are cloned/aliased, not deep-copied;
* a provider/lock error stops before later values/equations and preserves its
  source class/cause;
* a recursive caller, separately from the helper, proves depth-first versus
  one-level behavior and its visited-set policy;
* plain `Vec<CoreIrValue>` is not accepted as a tuple unless explicitly wrapped
  in the tuple adapter.

No Python execution, Python bridge, external NumPy dependency, generic object
runtime, graph rescan, graph mutation, production edit, or dependency change
is part of this contract.

## Active boundaries and next ownership

The next implementation owner is the core owner of `src/_src/core.rs` and its
focused core traversal test target. That owner should first confirm the
`JaxprTuple`/narrow provider representation with the coordinator, then wire
the two helpers and their exports. Caller modules remain separate follow-up
owners and must not be marked complete merely because the core iterator exists.

The following remain active and are intentionally not completed by this
documentation handoff:

* implementation of the required narrow mapping/tuple-subclass provider and
  its boxed owned iterators;
* structural-generation metadata for typed parameter maps and its
  `RuntimeError` mapping;
* the concrete `CoreTraversalError` spelling/wrapper for a source-shaped
  `RuntimeError` (the current `SourceErrorClass` enum has no RuntimeError
  member, so this is a Rust error-surface detail, not a source semantic
  choice);
* mutation-during-iteration behavior beyond the documented live-cursor
  contract;
* array values and real Jaxpr execution/lowering;
* recursive traversal, deduplication, caching, and visited sets owned by
  callers;
* full public exports and macro facades;
* graph-state updates and Rust-index refresh.
