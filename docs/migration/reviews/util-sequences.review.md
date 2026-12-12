# `jax._src.util` sequence-helper review

Review date: 2026-12-11.

Scope: the eight bounded sequence helpers in the pinned
`jax/jax/_src/util.py` (`unzip2`, `unzip3`, `subvals`, `split_list`,
`split_list_checked`, `partition_list`, `merge_lists`, and `subs_list`), their
Rust implementations in `src/_src/util.rs`, the eight function-like forwards
in `src/macros/_src/util.rs`, module wiring, and `tests/util_test.rs`. This is
not a review of `safe_zip`, `safe_map`, `foreach`, `weak_value_interner`, or
the other utility decorators/cache helpers; those remain outside this bounded
slice and active.

## Status update

The initial review below incorrectly reported no actionable defects. A
round-1 re-review found that `sequence_index` normalized arbitrary-precision
indices before checking the signed `Py_ssize_t`/`isize` boundary, conflating
huge positive and negative values with ordinary out-of-range indices in both
`subvals` and `subs_list`. The author fixed this by separating overflow from
ordinary range failure and preserving CPython's overflow diagnostic. The fix
and focused re-review are recorded in
`util-sequences-fix-round1.review.md`; this document remains the original
review record and is not a whole-utility completion claim.

## Findings

The original review missed the signed-index overflow defect described above;
the defect is now addressed. No additional sequence or forwarding defect was
found in the follow-up review.

The implementation preserves the relevant source behavior:

- `unzip2`/`unzip3` eagerly consume one-shot iterators in source order.
- `subvals` applies replacements in iterator order, supports negative and
  arbitrary-precision indices, and reports the source list-assignment
  `IndexError` text on an invalid index.
- `split_list` applies Python slice clamping for negative, oversized, and
  `BigInt` sizes. `split_list_checked` validates non-negative sizes and the
  arbitrary-precision total before producing only the requested partitions.
- `partition_list` preserves false/true ordering and validates mask length;
  `merge_lists` validates both branch counts before consuming branch values
  and emits mask order through the documented typed `MergeValue` adaptation.
- `subs_list` consumes one base item per `None`, preserves source-index
  behavior, reports index and exhaustion classes, and performs the final extra
  `next(base_)` assertion equivalent before success.

The Rust `Vec`/`MergeValue` results and `Clone` bounds are the documented static
slice/tuple and heterogeneous-list adaptations. Cloning an `Arc` preserves
caller-visible identity, while arbitrary `Clone` implementations retain their
own Rust cloning semantics. This is explicitly documented in the author
handoff and does not alter helper ordering or validation behavior.

All eight macros forward exactly once to the corresponding `$crate` function,
with the same argument order and implementation path. Each macro input token
appears once, so argument evaluation is not duplicated; `$crate` keeps the
forwarders hygienic for external macro callers. The direct and macro forms are
wired through `src/_src/mod.rs` and `src/macros/_src.rs`.

## Verification

- `cargo test --test util_test`: **7 passed**.
- `cargo clippy --test util_test -- -D warnings`: **passed** after the
  overflow fix; no util warning was reported.
- `cargo fmt --all -- --check`: blocked by an unrelated formatting diff in
  `src/_src/dtypes.rs:1238`, part of concurrent dtype-cache work; the scoped
  util/macro/test `rustfmt --edition 2024 --check` check passes.

The upstream checkout is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Its local GitNexus metadata is at
that revision (indexed 2026-12-10), and the local helper query confirmed the
upstream `unzip2` and `subs_list` symbols and their callers. The available
Rust GitNexus slot is stale relative to current edits, so no Rust graph claim
is made and no index was refreshed or modified. Upstream and project-local
graph stores were left unchanged.

The focused tests do not independently exercise macro evaluation counters for
every one of the eight forwards or every diagnostic string; the static
one-expansion inspection and direct-helper tests cover the implementation
contract, while broader integration callers remain active.
