# `source_info_util.Frame` contract

This slice ports the pinned `jax._src.source_info_util.Frame` six-field
`NamedTuple` and `_summarize_frame` helper from
`jax/_src/source_info_util.py:37-44,189-194`.

`Frame` is an immutable typed Rust adapter with `String` file/function names
and arbitrary-precision `BigInt` line/column fields. Its constructor, getters,
structural equality, hashing, and Python-shaped debug representation cover all
six source fields. No tuple-class inheritance or traceback capture is inferred;
callers provide the already decoded frame values.

`_summarize_frame` emits exactly `file:line (function)` when `start_column ==
0`, and `file:line:column (function)` otherwise. `end_line` and `end_column`
are retained in the immutable value but never affect this summary. The
function-like macro evaluates its frame expression once, stores that typed
value locally, and forwards to the same function core through `$crate`.

Traceback capture, user-frame filtering, thread-local source context, path
matching, native location decoding, Python, and NumPy remain active frontiers.
