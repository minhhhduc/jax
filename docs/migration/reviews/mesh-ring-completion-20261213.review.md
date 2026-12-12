# Mesh prime-factor and ring-handler completion gate

Review date: 2026-12-13. This is read-only completion preparation for the
first R-21 host-grid/ring batch. No graph or index mutation was performed.

## Result

The bounded source slice is ready for coordinator review: the five explicit
roots resolve to 25 active owned descendants, and the focused implementation
and structural gates pass. The prepared sequential request contains only
those five roots. It does not close the rest of `mesh_utils.py`, its public
dispatch, or any native/device frontier.

The exact persisted preview is
`.degraph/mesh-ring-owned-preview-20261213.json`; the request is
`.degraph/mesh-ring-mutation-request-20261213.json`; and the standalone
before/after verifier is `.degraph/mesh-ring-verify-20261213.mjs`. The
verifier's `before` mode records the immutable prior deactive ID set, `after`
compares against that saved set rather than deriving it from post-state, and
`self-test` validates an in-memory success fixture plus bad node, edge, and
reference rejection. Running `before` and `self-test` passed; no `after` mode
was run because the coordinator alone may mutate the graph.

## Exact graph boundary

The source graph is JAX 0.12.1 at pinned revision
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The immutable reference graph
SHA-256 is
`536f5277dcfe59144e390088c2f7bff69d5c20f7e8ccbc2acdadc5c758f62c3a`.
The current working graph before any proposed mutation is
`137375277efc8c8a1be22ed71256d2b4d381640b0ec13aa10fa84859b0fd4cb9` with
285,534 nodes and 355,147 edges; 200 nodes and 174 edges are already
deactive. The proposed state is 225 deactive nodes and 196 deactive edges,
with every edge deactive exactly when both endpoints are in the proposed
deactive node set.

The roots and owned counts are:

| Root | Owned descendants |
| --- | ---: |
| `function:jax/jax/_src/mesh_utils.py#_get_prime_factors` | 6 |
| `function:jax/jax/_src/mesh_utils.py#_tpu_v2_v3_create_device_mesh` | 10 |
| `function:jax/jax/_src/mesh_utils.py#_v4i_v8i_create_device_mesh` | 7 |
| `variable:jax/jax/_src/mesh_utils.py#_TRAY_RING_ORDER` | 1 |
| `variable:jax/jax/_src/mesh_utils.py#_TRAY_2x2_RING_ORDER` | 1 |

The union is exactly 25 nodes. Its nine active crossing edges are recorded
verbatim in the preview and intentionally remain active:

- the active module-to-root edges for the three functions and two order-table
  constants;
- `_enumerate_feasible_logical_axis_assignments` to `_get_prime_factors`;
- both ring handlers to `basearray.pyi#Array.reshape`; and
- `_v5e_create_device_mesh` to `_TRAY_2x2_RING_ORDER`.

The module/file and folder ancestors remain active. The crossing union is
computed once for the five-root union; if a future per-root mutation reports
an edge internal to this union, that edge may correctly become deactive.

## Source and Rust contract

The pure helper matches pinned `mesh_utils.py:483-495`: positive arbitrary
precision factorization, blank `AssertionError` adaptation for nonpositive
inputs, sorted multiplicity, and no narrowing. The v2/v3 handler preserves
the source branch order at `:81-103`: length-eight conversion, ring gather,
reshape; otherwise final-axis probe before conversion, reshape, and optional
last-axis gather. The v4i/v8i handler preserves the length-four gate and
returns `None` before conversion for other lengths (`:105-113`). The empty
non-eight v2/v3 shape path retains source `IndexError("tuple index out of
range")` ordering.

`DeviceGrid` is the approved thin ndarray-backed adapter. Reshape/transpose
views share storage, advanced gather creates fresh slots while retaining
device-handle identity, and signed/nonstandard source views route through
ndarray. The accepted safety review establishes that the sole raw view is
immutable, all signed span/isize/storage checks precede construction, no raw
view escapes its borrow, and `set` replaces a unique slot only after its
immutable view guard is released. A repeated-slot/overlapping writable
`from_strided` layout is rejected as a Rust-only safety bound; this does not
reject the claimed source handler inputs, whose C-order, transpose, and gather
paths are non-overlapping. Read-only overlapping layouts are not silently
claimed writable source parity.

The provider surface remains deliberately typed (`MeshShapeInput` and
`DeviceInput`), with original `SourceError` class/message/cause propagation.
It is not a Python/NumPy runtime, fake native device layer, or full arbitrary
array-like coercion implementation. Public mesh dispatch, physical TPU
topology, v5/v7 handlers, hybrid assembly, PJRT metadata, and all other
`mesh_utils.py` callers remain active frontiers.

`mesh_utils.py` declares no decorators, so the canonical decorator-to-macro
map has no attribute-macro claim for this slice. The three function-like
macros in `src/macros/_src/mesh_utils.rs` each make one `$crate` forwarding
call; direct and macro tests cover single evaluation and source-shaped
wiring. No decorator blocker is being hidden by this gate.

## Evidence and checks

The fresh Rust gate receipt is
`.gitnexus/rust-jax/leader-device-grid-integrated-gates-verified-20261213.json`:
primary commit `3c899ce164a8dbc634b5b798bb11af7e90581420`, 503 passing tests,
56 summaries, 110 source hashes, 362 indexed files, 7,546 index nodes, zero
cycles, and zero excluded paths. The workspace snapshot receipt is
`.gitnexus/rust-jax/leader-workspace-device-grid-integrated-summary-20261213.json`.
The relevant source hashes are persisted in the preview, including the
pinned upstream source, Rust implementation and macros, and all three mesh
test files. The upstream checkout and reference graph were read only.

Focused checks on the current worktree:

- `cargo test --test mesh_device_grid_test --test mesh_ring_test --test mesh_utils_test`: 9 + 7 + 6 passed;
- strict focused clippy: passed;
- `cargo fmt --all -- --check`: passed; and
- `git diff --check`: passed.

This is a bounded gate artifact, not a whole-project completion claim. The
coordinator must independently confirm the unchanged before preview and run
the sequential request if it elects to mutate the working graph.
