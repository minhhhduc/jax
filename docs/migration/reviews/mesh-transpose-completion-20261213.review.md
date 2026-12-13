# Mesh transpose-trick completion preparation

Source checkpoint: `85436b3c9ee8a5e2479454a02ceadcc37b2ba7e5`.
Upstream: JAX 0.12.1 at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Scope and result

This bounded graph transaction covers only the accepted upstream roots:

- `variable:jax/jax/_src/mesh_utils.py#_TRANSPOSE_TRICKS`
- `function:jax/jax/_src/mesh_utils.py#_transpose_trick`

The first root owns one node and the second owns eight nodes; their union is
nine nodes. The current canonical working graph has 351 deactive nodes and 331
deactive edges. Five edges cross the selected subtree (three entering and two
leaving), so the frozen endpoint rule predicts 360 deactive nodes and 339
deactive edges after this transaction.

The source and focused Rust review found no actionable defect in either root.
Both roots are eligible for the root coordinator's later status mutation. This
document and the controller do not mutate graph state; the `before` preview
only freezes IDs, crossings, hashes, and endpoint counts.

## Source and Rust semantics

The pinned source defines six physical topologies and seven nontrivial logical
shape keys, preserving insertion order for the available-shape diagnostic.
`_transpose_trick` first materializes `mesh_shape`, reads the physical
topology, filters dimensions equal to one, validates the topology/shape pair,
and then applies the selected permutation. Unsupported topology and shape
errors retain source wording and tuple/list ordering.

The Rust slice at `src/_src/mesh_utils.rs:36-53,872-921` preserves that order:
`_TRANSPOSE_TRICKS` uses static slices, `MeshShapeInput::shape_values` is the
fallible provider boundary, and `DeviceGrid::transpose` returns the
permutation view while retaining storage and device-handle identity. The
function and facade macro both forward through the shared implementation.
This is the approved R-21 typed host-array adaptation using `DeviceGrid` and
`ndarray`; it is not an external NumPy runtime or a general dynamic coercion
claim.

The five graph crossings are retained as explicit boundaries:

1. the source file to `_transpose_trick`;
2. the source file to `_TRANSPOSE_TRICKS`;
3. `_transpose_trick` to `basearray.Array.shape`;
4. `_transpose_trick` to `basearray.pyi.Array.transpose`; and
5. `create_device_mesh` to `_transpose_trick`.

These crossings are not silently absorbed into the owned subtree. The public
dispatch, split/unsplit torus helpers, provider/coercion edges, and native
backend remain active frontiers.

## Executable evidence

The candidate integration checkpoint passed the focused mesh transpose suite
(5 tests), and the combined accepted integration run passed:

- split: 9 tests;
- transpose: 5 tests;
- enumerator: 11 tests;
- assignment: 11 tests;
- SourceMap JSON: 14 tests; and
- SourceMap/hash: 18 tests.

The corresponding focused Clippy, rustfmt, and diff checks passed. The root
full-gate receipts are now present and match the frozen source checkpoint:
643 tests, 70 summaries, 153 source paths, 137 Rust files, 482 indexed files,
9,233 indexed nodes, zero cycles/leaks, and preserved upstream/reference
hashes. The pinned upstream mesh source hash is
`e188220996bb39270b354a41283a648a9cdaae716b0e442a342ebfc34414168f`.

The immutable graph reference hash is
`536f5277dcfe59144e390088c2f7bff69d5c20f7e8ccbc2acdadc5c758f62c3a`; the
working graph hash at preview time is
`824beac79d991d8db8db0c8503ca37acf82fb0099743c45d00f1b77708fae62d`.
The upstream checkout was clean and pinned when the controller prepared the
preview.

## Controller and gate state

Controller: `.degraph/mesh-transpose-completion-20261213.mjs`.
The read-only `before` preview produced the expected roots=2, owned=9,
crossings=5, expected nodes=360, and expected edges=339. Its self-test passed
and rejected deliberately wrong node, edge, and immutable-reference states.
Artifacts are `.degraph/mesh-transpose-completion-20261213-before.json` and
`.degraph/mesh-transpose-completion-20261213-request.json`.

No `after` verification or graph status mutation has been run. The root
coordinator owns the two later `set_node_status` calls and must verify the
persisted node/edge counts and unchanged source/index/reference evidence before
accepting closure. Whole-project completion remains false.

## Root execution result

Root ran the refreshed preview and self-test, then both MCP status operations and the persisted-state verifier. Final state: 360 deactive nodes and 339 deactive edges; reference and source hashes are unchanged. Receipt: .degraph/mesh-transpose-completion-20261213-verified.json. Revision: 24492c314a060e8e8feff93fb4e45fc40452ba11264bbdce277d5d69e16c2ad5. Only the nine frozen owned nodes were added; remaining scope stays active.
