[Index](README.md) | [Requirements](../requirements.md)

# Depgraph state and translation navigation

Depgraph is a persistent navigation aid for locating source symbols, following dependencies, and resuming a bounded translation slice. Its `active` and `deactive` flags do not, by themselves, prove Rust implementation progress or correctness.

## Verified tool semantics

- **Active working graph & store**: Use ONLY `jax-v0-12-1-full-working-20261211` with `DEPGRAPH_HOME=D:\work\projects\rust-jax\.degraph`. Do not mutate baseline snapshots.
- **Sequential calls only**: Never run parallel `depgraph` calls; concurrent invocations cause store lock errors.
- **Exact node IDs**: Resolve node IDs via `get_node_tree` first. Do not pass guessed IDs to `get_node`.
- `set_node_status(graph, node_id, status)` accepts the exact strings `active` and `deactive` and persists the changed graph.
- The operation changes the selected node and its entire owned subtree. Ownership is different from call/import dependencies: changing a function does not recursively change every function it calls.
- Ancestors are recomputed: an ancestor is `active` when any directly owned child is active, otherwise `deactive`. Parent status is therefore an aggregate, not an independent task flag.
- Every edge is recomputed: it is `deactive` only when both endpoint nodes are deactive. Edges crossing between active and deactive nodes remain active.
- Deactivation is a stored flag, not deletion. It does not prove that a dependency is unused or that the corresponding Rust code is complete.
- MCP continuation revisions are specific to the query kind and filters:
  `get_graph_info`, `get_node`, `get_children`, `get_edges`, and mutations do
  not return interchangeable revision tokens. Always omit `expected_revision`
  when switching query types; reuse a returned token only for continuation
  pages of the same query. Passing a mutation token to `get_node` can report
  `STALE_RESULT` even when the graph file is unchanged. Use the persisted graph
  checksum and exact state verification for comparisons across query kinds.

These behaviors were checked against the installed depgraph implementation. Recheck them after tool upgrades rather than assuming a future version has identical propagation rules.

## Preserve baseline evidence

The baseline snapshot and checksum in [evidence](evidence.md) describe parsed upstream source. Preserve that snapshot when using state as mutable working information.

Create a separate working graph in the same project-local `/.degraph/` store by exporting the baseline graph and importing it under a distinct working name. Verify the copy's source, counts, and initial states before using it. Do not rescan merely to copy a graph, or mutate the baseline snapshot and leave its recorded checksum unchanged.

The coordinator creates working copies only from confirmed reference snapshots and records their identities in [translation progress](../migration/progress.md). Incomplete graph coverage remains a blocker to any whole-project completion claim.

## Navigate a translation slice

1. Read the active release and graph coverage from [evidence](evidence.md), then confirm `DEPGRAPH_HOME=D:\work\projects\rust-jax\.degraph` and working graph `jax-v0-12-1-full-working-20261211`.
2. Navigate map-first: use `get_node_tree` to resolve exact node IDs (do not guess IDs in `get_node`), `get_children` for the owned subtree, and `get_edges` in both directions for dependency boundaries. Omit `expected_revision` when switching query types, and never run parallel `depgraph` calls. Read only the minimal needed slices of `.py`/`.rs` files (reading `.py` for reference is required; modifying `.py` is forbidden).
3. Batch work by whole module or subdirectory (~1,000–2,500 lines when practical); avoid micro-PRs and single-function loops. Record roots, relevant dependencies, upstream paths, mapped Rust paths/symbols, outstanding work, and verification evidence in the PR/handoff.
4. Before changing status, inspect affected descendants and crossing edges. Keep files `active` when required runtime dependencies are unavailable (e.g., keep `jax2tf.py` active if it requires TF).
5. After ONE batch cycle (`cargo test --offline --test <t1> --test <t2>` for all batch binaries -> one branch/PR/merge into `work/jax-0.12.1-port`), run sequential `file:jax/jax/...` deactivations on `jax-v0-12-1-full-working-20261211` followed by one `depgraph info jax-v0-12-1-full-working-20261211`. Refresh `.gitnexus/rust-jax` via `.agent\skills\review-rust-jax\scripts\analyze-rust.ps1` every few large batches and run `cargo clean` when `target/` exceeds 8–10 GiB.
6. On a baseline change, retain old working state as historical information. Reconcile symbol IDs, source changes, Rust mappings, and verification evidence against the new graph before transferring any completion marks.

The graph store is gitignored, so its mutable flags must not be the sole record of completed translation. Keep implementation mappings and verification evidence in the project's maintained progress documentation/handoffs. Graph flags cannot replace Rust tests or GitNexus inspection of the actual Rust implementation.

## Confirmed project convention

| State | Meaning |
| --- | --- |
| `active` | Translation or verification remains, including blocked or unsupported behavior. |
| `deactive` | Translation is implemented and verified for the entire affected owned subtree. |

Do not use the same flags for temporary focus filtering. A file can be worked on without changing its state. Deactivate only after source mappings, tests, and review establish that all affected work is complete; never deactivate a parent to skip unfinished descendants. Keep files requiring unavailable native/framework runtimes `active` (for example, keep `jax2tf.py` active if it requires TF). When an entire file or module is complete, deactivate its exact `file:jax/jax/...` node sequentially (one call per file, never in parallel) rather than issuing dozens of per-function calls, then finish the batch with a single `depgraph info jax-v0-12-1-full-working-20261211`.

The final completion gate is full inventory coverage, every node in the full-scope working graph deactive, passing Rust checks, and a fresh Rust-only GitNexus check/review with no unresolved findings. The existing 7-file interpreter graph alone cannot establish completion of the whole JAX port.

## File-scoped subagent dispatch

Assign each worker an exact source file and Rust target, expected behavior/tests, node IDs when available, and ownership of specific output files. Give it only necessary dependency signatures and shared decisions. It can query GitNexus for additional callers/callees or contracts when needed; file-scoped context does not authorize guessing cross-file interfaces.

The coordinator owns shared crate wiring, integration tests, review findings, the progress ledger, and working graph mutations. Workers report implemented and missing behavior instead of deactivating their own unreviewed files. Parallel workers must not revert each other's changes.
