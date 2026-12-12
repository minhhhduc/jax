# `jax._src.util` sequence helpers, round two

The pinned source definitions of `subs_list2`, `concatenate`/`flatten`,
`unflatten`, `tuple_insert`, `tuple_delete`, `tuple_update`, and
`ceil_of_ratio` are implemented in `src/_src/util.rs`. Their bang forms in
`src/macros/_src/util.rs` forward to the same functions; these are ordinary
helpers, not decorator APIs, so no decorator-map entry is applicable.

`subs_list2` checks equal substitution lengths before constructing or
consuming the base iterator. It prioritizes the first source, then the second,
then base consumption, and performs the source-style final extra-base check.
`unflatten` treats negative lengths as empty, consumes positive lengths one
item at a time (so huge lengths do not preallocate), and preserves
`StopIteration` versus final-remainder assertion failures.

Tuple helpers retain the source bare-assertion `(index, length)` diagnostic and
reject negative indices. `ceil_of_ratio` uses exact `BigInt` arithmetic for all
sign combinations and reports `ZeroDivisionError` with the source message.
`flatten` is a Rust re-export alias of `concatenate`; its bang macro forwards to
that shared implementation.

Verification:

- `rustfmt --edition 2024 --check src/_src/util.rs src/macros/_src/util.rs tests/util_test.rs`
- `cargo test --test util_test`
- `cargo clippy --test util_test -- -D warnings`

The first-round helpers remain unchanged except for sharing their existing
index/error machinery.
