# `jax._src.util` sequence helpers

## Source comparison

The pinned `jax/jax/_src/util.py` implementations of `unzip2`, `unzip3`,
`subvals`, `split_list`, `split_list_checked`, `partition_list`, `merge_lists`,
and `subs_list` are translated in `src/_src/util.rs`.  The native
`safe_zip`, `safe_map`, `foreach`, and `weak_value_interner` paths remain
native/provider boundaries and are intentionally not reimplemented here.

Rust sequence values are borrowed slices and cloned into fresh `Vec`s, while
the source creates fresh Python tuple/list containers.  `Clone` is an explicit
caller-supplied shallow-value/aliasing contract here (for example, cloning an
`Arc` preserves identity); the helper does not promise Python-style deep-copy
or identity behavior for arbitrary `Clone` types.  `PyIndex` converts
primitive integers and `BigInt` exactly; sequence indexing and slicing retain
Python negative and arbitrarily large integer behavior rather than narrowing
at the API boundary.

`UtilError` preserves source failure classes for assertions, invalid sequence
indices, and exhausted base iterators.  Assertion and exhaustion diagnostics
are intentionally empty like the source operations; list indexing uses the
source list diagnostic wording.  Index conversion checks the signed
`Py_ssize_t`/`isize` bounds first, preserving CPython's distinct
`cannot fit 'int' into an index-sized integer` diagnostic for arbitrary large
indices.  `merge_lists` uses the typed
`MergeValue<T0, T1>` enum because Rust cannot return one `Vec` containing two
unrelated static element types.  This is a representation difference only;
mask ordering and count validation are preserved.

Function-like macros in `src/macros/_src/util.rs` forward to the same
functions.  Each macro argument is written once, preserving one-shot
iterator consumption and source argument evaluation order.

Untranslated remainder: the other utility decorators, caches, weak-reference
helpers, and native utility bindings in `util.py` are outside this bounded
sequence slice and remain active.
