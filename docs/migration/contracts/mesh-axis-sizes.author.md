# Mesh axis-size canonicalization

This slice ports JAX 0.12.1 `_canonicalize_axis_sizes` from
`jax/_src/mesh_utils.py:804-812`. It consumes the input iterator in source
order, applies `int(s)` to each item, returns the converted arbitrary-precision
values on success, and returns `None` after the first conversion failure.
Iterator/provider failures are represented as `Result` items and propagate
outside the conversion catch, preserving the source try/except boundary.

The narrow `AxisSizeItem` seam covers bools, arbitrary-precision integers,
finite floats with truncation toward zero, `Option<T>` (`None` is a conversion
failure), and Python base-10 strings with signs, underscores, Unicode decimal
digits, and surrounding Unicode whitespace. Decimal strings retain Python
3.12's default 4300-digit limit after underscore normalization; the four
ASCII control separators U+001C--U+001F remain rejected, as they are by the
pinned CPython 3.12 path. Custom `__int__`/`__index__` adapters can return a
conversion failure; no Python runtime, generic object VM, NumPy dependency,
or narrowing to `usize` is introduced.

The function and root/facade macro share one implementation and evaluate the
iterator expression once. This leaf does not wire `create_device_mesh` or
change its caller order; that public caller remains an active frontier.
