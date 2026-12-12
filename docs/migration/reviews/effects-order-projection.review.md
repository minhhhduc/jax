# ErrorEffect ordering projection review

## Result

No actionable findings in commit `6d8e4fa` (`Eagerly project ErrorEffect
ordering keys`). The projection change in `src/_src/effects.rs:793-820`
matches the pinned JAX `ErrorEffect.__lt__` evaluation order, and the added
regressions in `tests/effects_test.rs:149-220` exercise the relevant eager
display paths.

## Contract checks

- The pinned source is `jax/jax/_src/effects.py` at JAX 0.12.1,
  `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Its `__lt__` builds
  `unpack(self)` completely, then `unpack(other)`, before tuple comparison.
- Rust evaluates `source_projection()` for the left effect and then the right
  effect. Each projection captures the error display once and every dtype
  display once, in sequence order, before comparing any key component.
- Comparison then short-circuits in source order: error text, provider-backed
  shape, dtype text, and sequence length (`effects.rs:803-807, 943-958`). A
  differing error string does not invoke the shape provider; equal error text
  still lets the provider decide symbolic-shape ordering.
- `ErrorEffect` has no `Ord` or `PartialOrd` implementation. Equal source keys
  remain ties even when typed equality differs; insertion sorting swaps only on
  `Greater`, preserving stable input order (`effects.rs:971-990`).
- `source_lt`, `source_le`, `source_gt`, and `source_ge` retain the
  `functools.total_ordering` formulas and delegate through the same fallible
  comparison path (`effects.rs:846-898`). Existing owner-provider and
  stateful-provider tests cover symbolic ordering, stable ties, and failure
  propagation.

## Verification

All checks were run in the `effects-order` worktree without executing Python:

- `cargo test --test effects_test`: 18 passed.
- `cargo test --test core_shape_test`: 23 passed.
- `cargo clippy --test effects_test --test core_shape_test -- -D warnings`:
  passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check`: passed; the worktree was clean apart from the committed
  review target and this new review artifact.

## Graph and impact evidence

- Local upstream GitNexus metadata records repository `jax` at the pinned
  commit with 1,816 files, 65,337 nodes, and 170,934 edges; the local
  depgraph source node for `jax/jax/_src/effects.py` was inspected. No graph
  state was changed.
- The project Rust GitNexus registry records `rust-jax` at indexed commit
  `540672dfa404ac03eba4d64125af3b598939084f`, branch
  `work/jax-0.12.1-port`; the review commit is newer and that index is stale
  for this worktree. The connected GitNexus service did not expose
  `rust-jax`, so graph-based Rust caller/impact claims were not made. Text
  inspection found no production callers of the new private projection; the
  public effects module remains wired through `src/_src/mod.rs`.
- The coordinator-supplied canonical depgraph counts are 285,534 nodes
  (285,399 active; 135 deactive) and 355,147 edges (355,033 active; 114
  deactive). A direct MCP lookup resolved the same graph names in a different
  store/revision and returned all-active counts, so that mismatched response
  was not used as completion evidence. No graph/index mutation was performed.

## Active frontier and residual scope

Rust `Display`/`ToString` is infallible at the current typed-value boundary,
whereas Python `str(error_type)` and `str(dtype)` can raise. The contract
explicitly leaves this source-fallible display behavior active and does not
claim complete `__str__` parity. A future fallible display provider must keep
the same left-then-right eager projection order and propagate display errors.
Downstream effects consumers and the stale Rust graph remain active; this is a
bounded ordering review, not a whole-project completion claim.
