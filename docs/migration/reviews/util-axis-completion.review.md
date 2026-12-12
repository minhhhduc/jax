# `jax._src.util` axis/name completion review

Review date: 2026-12-12.

Scope: the three pinned helpers `wrap_name`, `canonicalize_axis`, and
`canonicalize_axis_tuple` (`jax/jax/_src/util.py:433-473`), their Rust core
and function-like macro forwards, the shared index/shape adapters, and the
focused Rust tests. This is a bounded recommendation for the three upstream
roots only. It does not claim completion of `util.py`, `core.rs`, array
consumers, `moveaxis`, or native integration.

## Findings

No actionable defects found in the bounded slice.

`wrap_name` preserves the source's single `f"{transform_name}({name})"`
formatting operation. `canonicalize_axis` invokes the fallible axis protocol
before probing the rank, retains `SourceError` class/message/cause, keeps
arbitrary-precision negative and huge values, and renders bool ranks as
`True`/`False`. The tuple helper keeps the explicit `None`, scalar, and
sequence branches: negative `None` ranks produce an empty result, positive
`None` ranks above `isize::MAX` produce the source overflow diagnostic, and
checked reservation maps allocation failure to `MemoryError`.

Sequence items are visited in source order. A getter/index/provider error
short-circuits before duplicate validation, while duplicate detection runs
only after all items canonicalize. The default and explicit
`allow_duplicate` paths share one implementation. The Rust `Vec<BigInt>` is
the documented static adaptation of Python's tuple of arbitrary-precision
integers.

The three macros each forward through `$crate` to the corresponding function
implementation. Each input expression occurs once, so the forwarding forms
retain hygiene and left-to-right single evaluation. The current source also
retains the earlier rank-ordering fix: scalar/sequence paths do not call
`ndim.to_bigint()` before the axis/index protocol or sequence getter.

## Verification

- Pinned upstream checkout: JAX 0.12.1, commit
  `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.
- `cargo test --test util_test`: **25 passed**.
- `cargo clippy --test util_test -- -D warnings`: **passed**.
- `cargo test --test core_shape_test`: **23 passed**.
- `cargo clippy --test core_shape_test -- -D warnings`: **passed**.
- Scoped `rustfmt --edition 2024 --check` over `src/_src/util.rs`,
  `src/macros/_src/util.rs`, and `tests/util_test.rs`: **passed**.
- Workspace `cargo fmt --all -- --check` remains blocked by unrelated existing
  formatting in `jaxlib/tests/pjrt_error_test.rs`; no axis-slice formatting
  issue was reported.

The current Rust source was compared directly with the pinned upstream source
and with the accepted ordering and diagnostic follow-up reviews
(`util-axis-fix-round1.review.md` and `util-index-diagnostics.review.md`).
The Rust GitNexus snapshot is stale after subsequent edits: its bounded guard
receipt indexed 235 files/5,137 nodes and recorded the relevant axis context,
but the current hashes for `src/_src/util.rs`, `src/macros/_src/util.rs`, and
`tests/util_test.rs` differ from that receipt. No Rust index refresh or graph
mutation was performed.

## Graph recommendation and frontier

The project-local depgraph working graph
`jax-v0-12-1-full-working-20261211` was queried explicitly. It reports
285,534 nodes (106 deactive) and 355,147 edges (89 deactive), with these exact
owned roots still active:

- `function:jax/jax/_src/util.py#wrap_name`
- `function:jax/jax/_src/util.py#canonicalize_axis`
- `function:jax/jax/_src/util.py#canonicalize_axis_tuple`

Their owned descendants are the 10 active parameter/variable nodes listed in
`.degraph/util-axis-preview-20261211.json`, for 13 active owned nodes total.
The bounded evidence supports a coordinator-controlled deactivation preview
for exactly those three roots and their owned descendants. It does not support
deactivating the containing `file:jax/jax/_src/util.py` or any caller subtree.

Crossing edges remain active and must remain in the frontier, notably
`function:jax/jax/_src/pjit.py#_pjit_lower_jaxpr_to_fun` -> `wrap_name`,
`function:jax/jax/_src/util.py#moveaxis` -> `canonicalize_axis`, and the
containing util-file edges. The upstream graph's internal
`canonicalize_axis_tuple` -> `canonicalize_axis` edge is within this bounded
root set; state propagation should make it deactive only if the coordinator
deactivates both endpoints, while all active caller/file edges remain active.

This is a bounded leaf recommendation only; no whole-util, core, array, or
native completion claim is made.
