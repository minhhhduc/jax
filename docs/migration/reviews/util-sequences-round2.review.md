# `jax._src.util` sequence-helper round-2 review

Review date: 2026-12-11.

Scope: the seven additional pure helpers in the pinned
`jax/jax/_src/util.py` (`subs_list2`, `concatenate`/`flatten`, `unflatten`,
`tuple_insert`, `tuple_delete`, `tuple_update`, and `ceil_of_ratio`), their
Rust implementations in `src/_src/util.rs`, eight macro forwards in
`src/macros/_src/util.rs`, parent exports, and all 12 cases in
`tests/util_test.rs`. The first eight sequence helpers remain a previously
reviewed/deactivated bounded slice; the rest of `jax._src.util`, native
utility boundaries, and integration callers remain active.

## Findings

No actionable translation or forwarding defects found.

`subs_list2` checks equal substitution lengths before constructing the base
iterator, then evaluates branches in source priority (first source, second
source, base) and performs the final extra base `next` assertion. It uses the
shared signed-index boundary, preserving negative indices, huge-index
overflow diagnostics, and ordinary list-index errors without regressing the
first-round helpers.

`concatenate` consumes outer and inner iterables once in encounter order;
`flatten` is a direct Rust re-export alias of the same implementation, matching
the source assignment rather than duplicating logic. `unflatten` treats zero
and negative lengths as empty, consumes positive lengths one item at a time,
and therefore reports `StopIteration` for an undersized one-shot input without
trying to allocate a huge requested length. Its final extra `next` maps the
source bare assertion for leftover values.

The tuple helpers enforce the source bounds (`0 <= idx <= len` for insertion,
`0 <= idx < len` for deletion/update), reject negative and arbitrary-precision
out-of-range indices without narrowing, and retain the bare assertion tuple
diagnostic `(idx, len)`. Their `Vec` results and `Clone` bounds are the
documented Rust adaptation of Python tuple construction and shallow value
references.

`ceil_of_ratio` uses exact `BigInt` arithmetic and matches Python floor-based
ceiling for all numerator/denominator sign combinations, including zero
numerators; zero denominators map to `ZeroDivisionError` with the source
message. The error enum preserves the source classes used in this slice:
`AssertionError`, `IndexError`, `StopIteration`, and `ZeroDivisionError`.

All eight new macros expand to one `$crate` call to the canonical function,
with each input expression appearing once. This preserves shared behavior,
evaluation order, and macro hygiene. Parent module exports expose both the
function and macro namespaces. The focused macro cases cover every new
forward; direct source inspection confirms no duplicate expression use.

## Verification

- `cargo test --test util_test`: **12 passed** (including the original eight
  helper cases and all round-2 cases).
- `cargo clippy --test util_test -- -D warnings`: **passed**.
- `rustfmt --edition 2024 --check src/_src/util.rs
  src/macros/_src/util.rs tests/util_test.rs`: **passed**.

The pinned upstream checkout is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Direct source comparison and the
local upstream GitNexus helper covered `subs_list2`, `concatenate`,
`unflatten`, `tuple_insert`, and `ceil_of_ratio`; its results include dynamic
caller lower-bound warnings for some utility symbols. The Rust GitNexus index
is stale after later repository edits, so no Rust freshness claim is made and
no graph/index state was changed.

This review accepts only the bounded pure helper slice and its function-like
macros. It does not claim completion of the whole utility module or its
callers/native bootstrap boundaries.
