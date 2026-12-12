# Ordered collections second-probe fix review, round 1

Scope: the round-1 correction to `OrderedSetProtocol::add` in
`src/_src/util.rs`, focused regressions in `tests/util_test.rs`, and the
unchanged forwards in `src/macros/_src/util.rs`. The pinned source is JAX
0.12.1 at commit `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`jax/_src/util.py:617-649`. This is a bounded review and does not claim
completion of the broader utility module or callers.

## Findings

No remaining findings. The previously reported P2 verification gap is resolved
by the direct assertion at `tests/util_test.rs:1001-1002` that the appended
second-probe-found candidate is absent from membership. If the implementation
incorrectly inserted that index into membership, the candidate's identity fast
path would make `contains` return true and this regression would fail.

## Re-review result

The original P2 implementation finding is resolved. `add` now calls
`probe_protocol_indices` twice over membership indices. Each probe hashes
first, checks identity before equality only on hash matches, and propagates the
original `SourceError` before any entry, membership, or ordered-list mutation.
The stateful regressions cover:

- first equality false and second equality raising, with callback order
  `hash, equality, hash, equality` and unchanged state;
- a second hash failure with unchanged state;
- update stopping at the first item error while retaining its successful
  prefix; and
- second equality true, preserving the source's ordered-list versus membership
  divergence, identity behavior, and count; the test now directly asserts the
  appended candidate is not a member.

The owned-entry plus membership/list-index representation preserves one owned
value per attempted append, `Arc` identity behavior, iteration order, and the
source branch decision. `stable_unique_fallible` remains eager, retains first
values, and propagates iterator/protocol errors unchanged. No production
defect was found in this re-review.

## Macro review

The six ordered-collection forms remain direct `$crate` forwards to shared
functions/constructors: `stable_unique!`, `stable_unique_fallible!`,
`stable_unique_protocol!`, `ordered_set!`, `ordered_set_protocol!`, and
`fallible_ordered_set!`. Their expressions are evaluated once, with no bare
fallback or Python/native rewrite. The focused macro test verifies shared
function wiring and one-time evaluation; static inspection confirms the same
hygienic form for every listed macro.

## Evidence and checks

- Upstream checkout `jax` remains at
  `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`; source lines were inspected
  directly. The upstream graph remains the full retained 0.12.1 index.
- The Rust GitNexus guard receipt predates this fix, so its structural snapshot
  is stale for the changed lines and is not used as evidence about the
  corrected implementation. No graph/index mutation was made; root should
  refresh the isolated `rust-jax` index after concurrent writers settle.
- `cargo test --test util_test`: 33 passed.
- `cargo clippy --test util_test -- -D warnings`: passed.
- Scoped `rustfmt --edition 2024 --check` for `src/_src/util.rs`,
  `src/macros/_src/util.rs`, and `tests/util_test.rs`: passed.

## Bounded recommendation

Accept the production second-probe correction and its focused regressions as
complete for this ordered-collection slice. This does not justify deactivating
the whole `util` module, its callers, or the active translation graph.
