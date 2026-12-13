# CPython integer-format fidelity in mesh diagnostics

This bounded slice ports the observable CPython 3.12 default integer string
limit for the two mesh f-string diagnostics that can receive arbitrary
`BigInt` values: `_transpose_trick` unavailable-shape errors and
`_get_physical_tpu_mesh` population/core diagnostics.

The shared formatter compares the magnitude against `10**4300` without first
allocating a decimal string. Values with 4300 decimal digits retain normal
formatting; values with 4301 or more digits return the exact CPython
`ValueError` text:

`Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to increase the limit`

Formatting remains fallible and sequential. Provider/device representation
phases occur before the corresponding f-string integer field, and a core
diagnostic integer failure occurs before the later device representation read.
The raw `assert len(dims) == 3, dims` path is intentionally unchanged: its
`AssertionError` class and construction phase are preserved rather than being
converted through the display formatter.

Tests cover exactly-at-limit and over-limit transpose shapes, population
mismatch provider ordering, and core diagnostic ordering. Existing bounded
host-int tuple/reshape formatting remains unchanged. No public dispatch,
native code, dependency, graph, or index state is modified.
