# Helper graph gate preparation

Review date: 2026-12-12.

## Gate result

The persisted project-local working graph was read without mutation. The
revised request contains five roots resolving to exactly 25 owned nodes: 5, 5,
6, 2, and 7 respectively. The prepared sequential request contains only
those five root mutations and must be run by the coordinator; this worker did
not call `set_node_status`.

The structural preview is recorded in
`.degraph/helper-completion-owned-preview-20261212.json`, and the standalone
before/after verifier is `.degraph/verify-helper-completion-20261212.mjs`.
The request is `.degraph/helper-completion-mutation-request-20261212.json`.

The original seven-root preview is preserved as
`.degraph/helper-completion-owned-preview-7roots-20261212.json` for audit
history. Store and EqualStore are intentionally excluded from the current
request.

## Deferred decorator roots

The canonical [decorator-to-macro map](../decorator-macro-map.md) now records
both source decorators explicitly and honestly states that their property
attribute macros remain unimplemented. The Rust implementation intentionally
exposes typed `val()` getter methods, but that is not R-10 decorator support.
Therefore the following remain active and are not in the request:

- `class:jax/jax/_src/linear_util.py#Store`
- `class:jax/jax/_src/linear_util.py#EqualStore`
- `decorator:jax/jax/_src/linear_util.py#Store.property`
- `decorator:jax/jax/_src/linear_util.py#EqualStore.property`

This is a code/macro completion blocker for those two roots, not a reason to
deactivate them through documentation classification.

## Evidence

- Reference graph SHA-256:
  `536f5277dcfe59144e390088c2f7bff69d5c20f7e8ccbc2acdadc5c758f62c3a`.
- Working graph SHA-256 before any mutation:
  `732a3ca9dd41d349c23e5d7738588e610486b7294917c6a9e87eb04468821625`.
- Persisted graph counts: 285,534 nodes and 355,147 edges; 135 nodes and
  114 edges are already deactive.
- The proposed union has 25 nodes. Its proposed state is 160 deactive nodes
  and 138 deactive edges; every edge is deactive exactly when both endpoints
  are in that proposed deactive set. The five-root union has 34 crossing
  edges.
- The Rust checkpoint has 313 indexed files, 6,640 nodes, zero cycles, and
  428 passing tests. The source receipt covers 98 hashes; all still match.
  `git diff --name-only 4b7e574..HEAD` contains documentation only, so the
  Rust index's 4b7e574 source snapshot remains fresh for this gate.
- The connected depgraph endpoint is a different store: its read-only graph
  info reported the same totals but 0 deactive nodes and 0 deactive edges.
  The local persisted graph and its checksum remain the authority for this
  prepared request; no connected-store mutation or repair was attempted.
- The connected GitNexus registry likewise did not expose a `rust-jax` repo;
  the project-local Rust guard and gate receipts are the only Rust-index
  evidence used here. No connected index was refreshed or reconfigured.

The verifier has three modes: `before` records the immutable prior node set,
`after` compares the post-mutation graph against that saved set without
recomputing it, and `self-test` validates a cloned in-memory fixture plus
rejection of bad node, edge, and reference states. The self-test passed.

This is a bounded preparation artifact, not a whole-project completion claim.
Native/backend execution, active callers, and all other graph frontiers remain
outside this request.
