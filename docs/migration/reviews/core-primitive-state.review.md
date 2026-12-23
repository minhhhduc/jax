# Core `Primitive` state review

Status: bounded read-only review of `0f6f57b094d53b6b702371995b53ac68d45fae63`,
2026-12-12. The review owns this document only; it does not change Rust,
Cargo, graph/index state, the upstream checkout, or Git history.

## Scope and source contract

The pinned authority is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`jax/jax/_src/core.py:611-734`. The reviewed Rust slice is
`src/_src/core.rs:848-1213`, its function-like forwards in
`src/macros/_src/core.rs:57-80`, and `tests/core_primitive_test.rs`.
The author contract is `docs/migration/contracts/core-primitive-state.author.md`.

The committed implementation matches the bounded contract: construction
creates five false flags and `is_effectful = None`; cloned `Primitive` handles
share locked state, while fresh same-name values have distinct identity;
identity `Eq`/`Hash` is independent of mutable name; and `Debug`/`Display`/
`repr` use the source name. Name, all flags, and opaque effect values are
updated through the shared allocation. Replaced names/effect values are
dropped after releasing the write guard, including the re-entrant-drop case.

`From<Primitive>`, `From<&Primitive>`, `as_primitive_ref`, and
`from_primitive_ref` preserve the `Arc<PrimitiveInner>` allocation. The
committed `IntoPrimitiveRef` dispatch makes `PrimitiveRef::new(Primitive)` use
that same path while retaining the old `PrimitiveProvider` path for custom
providers and preserving provider `SourceError`s. `get_bind_params` returns
the incoming `JaxprParams` handle exactly. `is_high` ignores avals, scans
insertion-ordered values only, recognizes direct high `Jaxpr`s, does not walk
nested tuples, and releases its read guard before returning.

The four function-like macros are one-expression `$crate` forwards to those
functions, so construction/helper evaluation and hygiene remain shared. No
attribute macro, eager array execution, JIT success stub, or bind/trace/
callback ABI is claimed; the broader source methods remain active as stated by
the author contract.

## Finding

P1 — preserve the committed `IntoPrimitiveRef` conversion design. The shared
worktree currently contains an uncommitted concurrent edit that removes
`IntoPrimitiveRef`, adds `impl PrimitiveProvider for Primitive`, and restores
`PrimitiveRef::new<P: PrimitiveProvider>` (`src/_src/core.rs:1065-1113` in the
current worktree). If retained, `PrimitiveRef::new(p)` stores `Arc<Primitive>`
inside the provider variant, while `p.as_primitive_ref()` stores
`Arc<PrimitiveInner>`; `same_identity` is false despite referring to the same
logical primitive. This is exactly the prohibited Arc-around-`Primitive`
split-identity case. The concurrent test edit also removes the constructor
identity assertion. Keep the committed `IntoPrimitiveRef` implementation (or
equivalent specialized dispatch) and retain a regression assertion that
`PrimitiveRef::new(p).same_identity(&p.as_primitive_ref())` is true. This
finding is against the current dirty worktree state, not the committed
`0f6f57b` implementation, which has the correct dispatch.

No other actionable findings were found in the committed slice. Existing
custom providers remain opaque provider handles, direct Jaxpr scanning and
parameter identity follow the pinned source, and the macro forwards do not
invent decorator support.

## Verification

On the current worktree (which includes the concurrent uncommitted identity
edit), these focused checks passed:

- `cargo test --test core_primitive_test`: 6 passed
- `cargo test --test core_jaxpr_test`: 15 passed
- `cargo test --test core_jaxpr_util_test`: 12 passed
- `cargo test --test core_ir_test`: 11 passed
- strict Clippy for each of those four test targets: passed
- `cargo fmt --all -- --check`: passed

The current six-test primitive target does not cover the removed constructor
identity assertion, so its passing result does not clear the finding above.
The broader bind/trace/callback ABI, native backend behavior, and full
workspace runtime were not claimed by this bounded review.

## Graph and residual evidence

The supplied isolated Rust GitNexus receipt is
`.gitnexus/rust-jax/analyze-rust-guard.last.json`: 313 files and 6,640 nodes,
with the upstream metadata/lbug hashes unchanged; the index excludes the
`/jax/` reference tree. Supplied depgraph state is 135 deactive / 285,399
active nodes. No graph or index mutation was performed. The Primitive source
subtree and its callers remain active for coordinator review; this artifact
does not authorize deactivation.
