# `jax._src.util` sequence-index boundary fix

The shared index path now checks the arbitrary-precision value against the
signed `Py_ssize_t` boundary (`isize`) before negative-index normalization.
This preserves CPython's overflow class and diagnostic for both positive and
negative huge values, while ordinary in-range-but-out-of-range values retain
the operation-specific `list assignment index out of range` or
`list index out of range` text.

The source boundary is CPython 3.12's list indexing conversion in
[`Objects/listobject.c`](https://github.com/python/cpython/blob/v3.12.0/Objects/listobject.c#L2708-L2758),
which delegates to [`Objects/abstract.c`](https://github.com/python/cpython/blob/v3.12.0/Objects/abstract.c#L1366-L1405)
for the `Py_ssize_t` overflow diagnostic.  Rust keeps the value as `BigInt`
until the checked conversion, so no user index is silently narrowed.

Verification performed for this fix:

- `rustfmt --edition 2024 --check src/_src/util.rs src/macros/_src/util.rs tests/util_test.rs`
- `cargo test --test util_test`
- `cargo clippy --test util_test -- -D warnings -A clippy::collapsible_if` (the
  suppression covers an unrelated concurrent `core.rs` lint)

The full workspace check remains coordinated by the root agent because other
owned files are changing concurrently.
