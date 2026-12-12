# `jax._src.util.PyArgs` implementation contract

Status: source-derived contract with a reviewed bounded implementation in
`util-pyargs.author.md`. The implementation includes typed shared containers,
source-aware `PyArgsProtocol` output storage, validated constructor providers,
and phase-specific iterator errors. Independent fix-round review verifies
the generator, cached-hash/source-equality, and constructor corrections.
The property macro and arbitrary Python-object validation frontier remain
active; this is not a whole-class, whole-file, or caller completion claim.

## Pinned source and graph scope

The reference checkout is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. `PyArgs` is
`jax/jax/_src/util.py:697-726`; its source methods are `__init__`,
`filter_with_mask`, the `args_kwargs` property, `map`, `map2`, and `__len__`.

The project-local upstream GitNexus helper was run with repository `jax`
explicitly selected. It reports the pinned commit and 1,816 files, 65,337
symbols, and 170,934 edges. Exact method probes reported:

- `PyArgs.map2` incoming calls from
  `flattree.flatten_static_argnums_argnames` and
  `flattree.flatten_static_argnums_argnames_and_return_various_trees`;
  outgoing call to `PyArgs.map`.
- `PyArgs.filter_with_mask` incoming call from
  `flattree.flatten_static_argnums_argnames_and_return_various_trees`.
- `PyArgs.map` has an exactness limitation in the upstream index (`lower-bound`)
  and shows `PyArgs.map2` plus `safe_map` as incoming references; this is not
  treated as a complete caller inventory.
- `PyArgs.args_kwargs` and `PyArgs.__len__` have no reported external calls in
  their exact probes, but both are required by the source methods and the
  returned `args_kwargs` pair is consumed by the flattree callers.

The persisted owned subtree contains 19 nodes:

```text
class:jax/jax/_src/util.py#PyArgs
parameter:jax/jax/_src/util.py#PyArgs.self
parameter:jax/jax/_src/util.py#PyArgs.args
parameter:jax/jax/_src/util.py#PyArgs.kwargs
parameter:jax/jax/_src/util.py#PyArgs.mask
parameter:jax/jax/_src/util.py#PyArgs.f
parameter:jax/jax/_src/util.py#PyArgs.f~2
parameter:jax/jax/_src/util.py#PyArgs.ys
variable:jax/jax/_src/util.py#PyArgs.args
variable:jax/jax/_src/util.py#PyArgs.kwargs
variable:jax/jax/_src/util.py#PyArgs.filter_with_mask.keeps
variable:jax/jax/_src/util.py#PyArgs.map2.ys_iter
function:jax/jax/_src/util.py#PyArgs.__init__
function:jax/jax/_src/util.py#PyArgs.__len__
function:jax/jax/_src/util.py#PyArgs.args_kwargs
function:jax/jax/_src/util.py#PyArgs.filter_with_mask
function:jax/jax/_src/util.py#PyArgs.map
function:jax/jax/_src/util.py#PyArgs.map2
decorator:jax/jax/_src/util.py#PyArgs.property
```

The eight active crossing edges are the file ownership edge; the three
flattree calls to `map2`; the flattree call to `filter_with_mask`; and the
flattree reads of `args` and `kwargs` from `statics_mask` and
`flatten_static_argnums_argnames`. No caller or neighboring subtree should be
deactivated by this contract.

## Source behavior to preserve

| Method | Required behavior and order |
| --- | --- |
| `__init__(args, kwargs)` | Assert `args` is a tuple, then assert `kwargs` is a dict, before assigning either field. Store both original objects, including aliases. The source assertions are bare `AssertionError`s. |
| `filter_with_mask(mask)` | Assert `len(mask) == len(self)` before calling `iter(mask)` or touching either container. Consume mask items in argument order, then keyword insertion order. Each item is converted for truthiness only when reached; false drops the value. Read live keyword values through the aliased dictionary while guarding key/order mutation. Construct a new tuple and new insertion-ordered dict. |
| `args_kwargs` | Return `(self.args, self.kwargs)` with the original tuple and dict identities, not snapshots or copies. |
| `map(f)` | Apply `f` left-to-right to all positional values, then to keyword values in dict insertion order. Keys are unchanged. Stop at the first callback failure and propagate it; do not invoke later callbacks. Return new containers. |
| `map2(ys, f)` | Create `iter(ys)` before mapping anything. For every value, consume exactly one `ys` item and then call `f(x, y)`, first across args and then kwargs. A short one-shot iterator is phase-sensitive: exhaustion from the positional tuple generator expression is converted by PEP 479 to `RuntimeError("generator raised StopIteration")` with the original `StopIteration` as cause, while exhaustion from the keyword dict comprehension propagates the underlying `StopIteration`; a long iterator is not over-consumed. Callback errors propagate unchanged. |
| `__len__` | Return `len(args) + len(kwargs)` using the source container lengths. |

`kwargs.items()` is obtained only after all positional work in `map` and
`filter_with_mask`, matching the source's generator/comprehension order. A
failure while processing positional values therefore prevents any keyword
iteration. A failure in the keyword phase leaves the newly built result
unreturned and does not roll back effects already caused by the callback. The
same phase distinction applies to mask exhaustion: the positional tuple
generator produces the PEP 479 `RuntimeError` wrapper, while the keyword dict
comprehension preserves the underlying exhaustion error.

PEP 479 specifies that a `StopIteration` escaping a generator frame becomes a
`RuntimeError` retaining the original exception as its cause, and explicitly
distinguishes generator expressions from list comprehensions. The source uses
a tuple generator expression and a dict comprehension in these methods, so an
implementation must not blanket-map all iterator exhaustion to a bare
`StopIteration`. See [PEP 479](https://peps.python.org/pep-0479/) and the
official [built-in exceptions documentation](https://docs.python.org/3.11/library/exceptions.html#StopIteration).

## Recommended Rust representation

Use the existing `indexmap` dependency and the established `CoreIrValue`
adapter; do not add a Python object runtime or a new dependency.

The ordinary typed path should use identity-bearing handles for values and
keys (for example `Arc<V>`/`Arc<K>`, or the existing `CoreIrValue` handles),
not arbitrary user-defined `Clone`/`Hash`/`Eq` implementations while the
input map is locked. A minimal shape is therefore

```text
PyArgs<K, V> {
    args: Arc<[Arc<V>]>,
    kwargs: Arc<RwLock<IndexMap<Arc<K>, Arc<V>>>>,
}
```

with `get_index()`-style access that clones only `Arc` handles under a short
read guard. If a concrete value type is already an immutable identity handle,
the extra `Arc<V>` layer may be omitted; the invariant is unchanged. The
`RwLock` is required: Python's `kwargs` is a mutable dictionary object, and
the constructor aliases that object rather than snapshotting it.
`args_kwargs` must return cloned handles with `Arc::ptr_eq` to the
constructor's original tuple and dictionary handles, so mutations through
either alias remain visible. `IndexMap` preserves keyword insertion order; it
must not be replaced with `BTreeMap` or an unordered `HashMap`. The actual JAX
callers use ordinary function-call keyword dictionaries whose keys are
strings, so a caller-facing alias may use `K = String`; the reusable class
itself must not silently narrow the source dictionary contract to strings.

The existing `JaxprParams = Arc<RwLock<IndexMap<String, CoreIrValue>>>` is a
useful storage pattern but is not itself the `PyArgs` representation: it
narrowly fixes keys to `String` and carries Jaxpr parameter semantics. Reuse
its live-map ordering and short-guard pattern without aliasing the two types.

For every `kwargs` phase, take only short read locks. Capture the current key
order as identity handles, then before each item re-read the map and compare
key identities/order, as `JaxprParamsValues` does at
`src/_src/core.rs:1291-1325`. Use `get_index()` to clone the current value and
release the lock before calling user mapping, truthiness, hashing, or output
insertion code. A key/order change must produce the source
mutation-during-iteration `RuntimeError`; a value replacement that does not
change keys may be observed by a later item. Never hold a lock across a
callback, truthiness conversion, arbitrary `Clone`/`Hash`/`Eq`, or iterator
yield. Jaxpr's `String` plus `Arc` implementation is a useful pattern, but it
does not make arbitrary generic key/value cloning or hashing safe by itself.

For fallible callback APIs, use generic `FnMut`/iterator boundaries and retain
the callback's error type. Reuse `UtilError::AssertionError` for the two bare
source assertions and the existing `StopIteration` representation as the
inner exhaustion error. Positional generator exhaustion additionally needs a
source `RuntimeError("generator raised StopIteration")` wrapper with the
original exhaustion error as its cause. Do not turn a callback/provider
failure into `StopIteration` merely because it occurs during iteration.

## Boundaries that are source-defined versus unresolved

Ready to implement from source and caller evidence:

- Generic hashable/equatable keyword keys, insertion order, and key preservation
  are required by the source class; real JAX call sites currently supply
  strings.
- Positional and keyword value aliases are required at construction and through
  `args_kwargs`; transformations return fresh containers while retaining each
  callback-produced value as returned.
- `map2` must accept a one-shot iterator, not snapshot `ys` into a vector, and
  must preserve callback/consumption order and leftover behavior.
- Source caller masks are ordinary bool sequences generated by
  `statics_mask` and `flatten_static_argnums_argnames_and_return_various_trees`.
  Their lengths equal `PyArgs::len()` by construction.

The typed implementation also needs a narrow fallible provider seam for the
source API's dynamic cases. Keep it small and standard-library-shaped rather
than introducing a general object runtime:

- A dictionary provider must preserve the source `dict` validation, `len`
  failure, `items()` acquisition failure, and a boxed iterator of
  `Result<(K, V), SourceError>` items. It must preserve provider class,
  message, cause, and phase/order; output insertion or key hash/equality
  failures must likewise remain fallible rather than being silently dropped.
- A mask provider must perform `len` before iterator creation and expose a
  boxed iterator plus a `FnMut` truthiness callback returning
  `Result<bool, SourceError>`. Truthiness is called only when its item is
  reached. The provider must not hold the kwargs lock while invoking it.
- The typed plain-map path may use `Arc<RwLock<IndexMap<K,V>>>` and the
  Jaxpr-style short key-order guard. The dynamic provider path must retain the
  same live-alias and mutation/error order without requiring a wrapper iterator
  trait or Python VM.

The following details are not established by any actual JAX caller and require
an explicit technical boundary decision before broadening the typed adapter:

1. Arbitrary Python dict subclasses: `PyArgs` accepts `isinstance(kwargs,
   dict)`, and `kwargs.items()` is dynamically dispatched. No pinned caller
   passes a custom dict subclass, but R-09/R-19 do not authorize deleting this
   source behavior. Use the narrow dictionary provider above if direct
   arbitrary-object behavior is required; do not silently replace it with a
   snapshot or string-key map.
2. Arbitrary mask item truthiness: source accepts any sized iterable whose items
   can be truth-tested, while all observed JAX masks are `bool`. The typed
   caller path may use `bool`; the required provider seam must retain
   fallible `FnMut` truthiness for dynamic values. The remaining choice is only
   the concrete provider/error wrapper, not whether full source behavior is in
   scope.
3. Python key mutation/hash side effects and callbacks that mutate the source
   dict during `.items()` iteration require the short key/order guard and
   fallible provider path above. The typed `K: Hash + Eq` adapter cannot model
   arbitrary Python hash/equality side effects; preserve that as an explicit
   adapter boundary rather than snapshotting silently.

These are representation boundaries, not permission to coerce values to
strings/bools or to add a Python bridge. Keep the dependent caller work active
until any genuinely required dynamic boundary is resolved.

## Tests required before any bounded completion claim

Add focused Rust tests covering:

1. Constructor assertion order (invalid args prevents kwargs validation and
   assignment; invalid kwargs leaves both fields untouched) and
   `Arc::ptr_eq` identity from `args_kwargs`.
2. `map` left-to-right args-before-kwargs callback order, insertion-preserving
   arbitrary keys, callback failure short-circuit, and fresh-container output.
3. `map2` iterator construction before callbacks, exact one-item consumption,
   callback order across args then kwargs, short iterator `StopIteration`,
   callback error identity, and unconsumed extra items.
4. `filter_with_mask` length assertion before iterator access, args-before-
   kwargs consumption, false/true selection, mask exhaustion, and the chosen
   truthiness boundary. Include an observable custom iterator/provider if the
   dynamic option is accepted.
5. `__len__` for empty, positional-only, keyword-only, and mixed containers.
6. The flattree caller path with string keyword keys, confirming static masks,
   `args_kwargs` aliasing, and output ordering.

The `args_kwargs` property is a Python decorator node in the owned subtree.
The canonical decorator map currently has no `PyArgs.property` row and no
generic property attribute macro. Record a source-specific getter mapping and
keep the `PyArgs` class and property node active until the getter/macro
decision is implemented and reviewed; documentation alone is not support.

No Python execution, graph mutation, Rust-index refresh, production prototype,
new dependency, commit, or push is part of this contract.
