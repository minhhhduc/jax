# Foundation completion preparation (blocked)

This is a read-only preparation record. No graph, index, source, Cargo, or
mutation request was executed. The initially prepared ten-root scope is stale
and must not be used by the coordinator.

## Scope audit before the blocker

Against the current persisted graph snapshot (`.degraph/mesh-ring-deactivation-20261213.json`,
225 deactive nodes and 196 deactive edges), the graph traversal resolved the
requested candidate roots as follows:

| Root family | Exact owned nodes |
| --- | ---: |
| `Store` | 12 |
| `EqualStore` | 11 |
| `util._original_func` | 3 |
| `util.pprint_bytes` | 5 |
| mesh `_v5e_create_device_mesh` | 22 |
| mesh `_v5p_create_device_mesh` | 14 |
| four v5 order constants | 4 |
| **union** | **71** |

The provisional union had 82 internal edges and 35 boundary edges. It would
have predicted 296 deactive nodes and 279 deactive edges from the old 225/196
state. The external ancestor frontier was only the three source files and
their `jax` folder ancestors plus `project:#`; no ancestor was selected for
deactivation. Nine edges are internal to the union but cross the per-root
partition (five `EqualStore` -> `Store` edges and four v5 function -> order
constant edges), so the coordinator must use the union boundary rather than
sum per-root crossings.

The exact root traversal and these provisional IDs are retained in
`.degraph/foundation-scope-derived-20261213.json`. The ten sequential requests
are retained in `.degraph/foundation-completion-mutation-request-20261213.json`.
They are historical preparation only and are not authorized for execution.

## Blocking source finding

The integrated DeviceGrid source has a pre-existing compatibility defect that
invalidates the v2/v4 mesh handler roots and the v5 source-eligibility claim:
`DeviceInput` reports the total flattened length, while NumPy `len(array)` is
axis-0 length. For a grid with shape `[4, 2]`, the source `len` is four but the
typed adapter reports eight; the v4i/v8i handler therefore returns `None` for a
source-successful shape-eight case. The same candidate rejects negative
reshape dimensions that NumPy accepts (for example `reshape([-1])`) and emits
Rust `Vec` formatting instead of the source tuple formatting on the relevant
error path.

Root has paused graph closure, will reopen the affected 17 old v2/v4 nodes,
and is dispatching a DeviceGrid fix followed by fresh source/index gates. The
current 225/196 snapshot and the provisional foundation request must not be
treated as a valid before state after that repair. Store/EqualStore,
`_original_func`, and `pprint_bytes` may remain bounded candidates, but their
before/after state bindings must be regenerated from the post-repair snapshot
(expected baseline approximately 208 nodes, subject to the coordinator's
exact receipt).

## Evidence status

The integrated workspace receipt and structural gate receipt were observed at
`d66756041a358e7bd46848e0f6c1df08b5c3ef4f` (534 tests, 60 summaries, 128
source hashes, 113 Rust files, 395 indexed files, 7,892 indexed nodes), but
those are not semantic acceptance of the blocked mesh behavior. No `before`
verifier was run against that stale scope. The full exported active graph is
retained as `.degraph/foundation-working-export.json` for audit only.

The completion verifier and final source-bound request should be regenerated
only after the DeviceGrid fix and its fresh gate receipt. Broader util, mesh,
Trace, PyArgs, cached, native, and runtime frontiers remain active.
