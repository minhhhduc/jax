# PyArgs Rust implementation notes

This slice implements the typed, identity-handle `PyArgs<K, V>` adapter in
`src/_src/util.rs` and the `py_args_map!`, `py_args_map2!`, and
`py_args_filter_with_mask!` forwarding macros.

`PyArgs` stores positional values as `Arc` handles and keyword entries as
`Arc<K>`/`Arc<V>` in an aliased `Arc<RwLock<IndexMap<...>>>`. Keyword iteration
captures key pointers, rechecks pointer order before each item, and releases
the read guard before callbacks or source protocols. `args_kwargs()` returns
the original handles. `PyArgsDictProvider` and `PyArgsMaskProvider` are the
narrow boxed-iterator seams for dynamic providers; they preserve provider
errors and acquisition/iteration order without introducing a Python runtime.

`map2` creates the source iterator first, consumes exactly one item per value,
and distinguishes positional generator exhaustion (`RuntimeError` with a
`StopIteration` cause) from keyword-comprehension exhaustion (`StopIteration`).
Mask length is read before iterator creation and truthiness is invoked only for
reached items. Output maps are fresh insertion-ordered maps.

The provider seam remains active for arbitrary dict subclasses and arbitrary
mask truthiness providers. The attribute-property macro for `args_kwargs` is
not implemented by this slice; the class and property mapping remain active.
