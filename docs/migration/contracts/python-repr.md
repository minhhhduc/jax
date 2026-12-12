# `python_repr` Unicode contract

`deprecations::python_repr` is the single Rust representation helper used by
the deprecation and LRU diagnostic paths. Its output follows CPython 3.12's
`unicode_repr` quote and escape rules for Rust UTF-8 strings:

- Start with a single quote. Use a double quote only when the value contains a
  single quote and no double quote. If both occur, retain the single quote and
  escape single quotes.
- Escape backslash, newline, carriage return, tab, and ASCII controls using
  CPython's standard spellings and width classes.
- A character is printable when its Unicode general category is in `L`, `M`,
  `N`, `P`, or `S`, or when it is ASCII space (`U+0020`). Other categories
  (`C` and `Z`, including private-use and unassigned scalars) are escaped as
  `\\xNN`, `\\uNNNN`, or `\\UNNNNNNNN` according to the scalar value.

The category lookup uses `unicode-general-category` pinned to exactly
**0.6.0**, generated from Unicode **15.0.0**. This is the intended data
revision for the CPython 3.12 baseline; the contract does not claim parity
with every Python or Unicode revision. A compile-time and focused test
invariant assert the crate's `UNICODE_VERSION` constant is `(15, 0, 0)`.
Rust `char` is a Unicode scalar value and cannot contain surrogate
(`Cs`) code points, so surrogate-containing Python strings have no direct Rust
`str` input representation.

References:

- [Python 3.12 `str.isprintable()` documentation](https://docs.python.org/3.12/library/stdtypes.html#str.isprintable)
- [Python 3.12 Unicode C API printability contract](https://docs.python.org/3.12/c-api/unicode.html#c.Py_UNICODE_ISPRINTABLE)
- [CPython 3.12 `unicodeobject.c`](https://github.com/python/cpython/blob/3.12/Objects/unicodeobject.c)
- [`unicode-general-category` 0.6.0 documentation](https://docs.rs/unicode-general-category/0.6.0/unicode_general_category/)
