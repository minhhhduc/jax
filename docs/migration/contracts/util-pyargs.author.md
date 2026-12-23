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

Typed operations return the typed `PyArgs`; provider/protocol operations return
`PyArgsProtocol`, whose ordered entries retain each incoming source hash and
never recollect through Rust `Hash`/`Eq`. Source-equal keys retain their first
key identity and receive the latest value. Existing hashes are cached, so a
later insertion never rehashes an earlier key.

`map2` creates the source iterator first, consumes exactly one item per value,
and distinguishes positional generator exhaustion and positional callback or
truthiness `StopIteration` (`RuntimeError` with the original cause) from
keyword-comprehension exhaustion (`StopIteration`). Mask length is read before
iterator creation and truthiness is invoked only for reached items. Output
maps are fresh insertion-ordered maps.

`try_from_shared_providers` performs the tuple provider validation before the
dictionary provider validation and stores both original handles only after both
checks succeed. The owned `new` constructor remains a separate typed Rust
convenience constructor.

The provider seam remains active for arbitrary dict subclasses and arbitrary
mask truthiness providers. The attribute-property macro for `args_kwargs` is
not implemented by this slice; the class and property mapping remain active.

Executable coverage in `tests/util_pyargs_test.rs` invokes the canonical
function forms plus both documented public macro paths for `map2` and
`filter_with_mask`. The tests record argument, iterator/mask, and callback
expression events to verify one evaluation in source order, assert the source
outputs directly, and check positional `StopIteration` retains its PEP 479
wrapper and original cause through the bang forms.
