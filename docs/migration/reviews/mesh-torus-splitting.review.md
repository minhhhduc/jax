# Independent review: split-axis torus assignment

Candidate reviewed: `a57a911ef41da5f1068257a83468016fe0822803`
(`work/mesh-torus-splitting`), clean at review time. The comparison target is
JAX 0.12.1 at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`jax/jax/_src/mesh_utils.py:406-480`, with the corresponding split-axis cases
in `jax/tests/mesh_utils_test.py:415-522`. This review covers the split root,
its shared enumerator/preference/generator calls, the root/facade macro, and
the existing `DeviceGrid` view/identity path.

## Findings

### P1 — logical-shape providers are cached where the source traverses twice

Location: `src/_src/mesh_utils.rs:1381-1425`.

The source evaluates `np.prod(mesh_shape)` for the device-count gate, then
evaluates `tuple(mesh_shape)` again before allocating the assignment and
processing axes (`mesh_utils.py:434-443`). The candidate calls
`mesh_shape.shape_values()` once and reuses that snapshot for both the product
and the assignment/generator. A fallible or stateful `MeshShapeInput` therefore
observes one traversal instead of the source's two: a second provider failure,
mutation, or changed length is hidden, and the resulting shape can differ.
The author contract currently documents this cache, so the tests encode the
divergence (`mesh_torus_splitting_test.rs:120-143`) rather than detecting it.

Suggested fix: preserve the source phases with an independent product
traversal followed by the tuple/shape traversal used for assignment and final
generation. Add a provider whose second traversal changes or fails and assert
the source order; do not infer source equivalence from the current cached
provider test.

### P2 — mismatch diagnostics erase list-versus-tuple representation

Location: `src/_src/mesh_utils.rs:1384-1388`.

The source interpolates the original `mesh_shape` object in the mismatch
`ValueError` (`mesh_utils.py:435-439`), so a list is rendered as
`[2, 2, 2]` while a tuple is rendered as `(2, 2, 2)`. The candidate always
renders `shape_tuple(&logical_shape)`, producing tuple text even when the
caller supplied a list or another sequence with list-style source
representation. This is observable on every mismatch through the direct split
helper, and the focused test at `mesh_torus_splitting_test.rs:81-90` only
asserts the tuple adaptation.

Suggested fix: retain the source representation needed by the input adapter
for this diagnostic and use it only in the mismatch path; keep the tuple form
for the physical ndarray shape, which is tuple-shaped in the source.

## What checked out

- The physical product is evaluated before the logical provider, and the
  current `numpy_population_product` path preserves the established signed,
  unsigned, float, object, wrapping, and empty-product adaptations for the
  count gate.
- Logical axes are processed in reverse order; the lazy enumerator is consumed
  one-shot, preference is called only after the first candidate, and selected
  values update the corresponding assignment column.
- The corrected no-candidate path now reports the NumPy-shaped `TypeError`
  for assigning `None` to the `int64` assignment column rather than inventing
  an assertion error.
- `_generate_logical_mesh` retains the source physical-broadcast-before-logical
  probe order, stable `(logical_axis, physical_axis, original_position)` sort,
  transpose/reshape delegation, and device-handle identity. The shared
  function/macro forwarding evaluates inputs once and uses the same core.

## Verification and limits

From the candidate worktree:

- `cargo test --test mesh_torus_splitting_test --test mesh_assignment_test --test mesh_enumerator_test -- --nocapture`: 5 + 11 + 11 passed.
- Matching focused `cargo clippy` with `-D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- Candidate status was clean; this review added only this document.

The pinned upstream source was inspected directly, with the project-local
upstream helper evidence and the mesh assignment contract used read-only. The
candidate Rust GitNexus index is stale, so no current Rust graph claim is made
and no graph/index state was changed. Public `create_device_mesh`, unsplit and
hybrid callers, provider/native boundaries, 32-bit behavior, and the remaining
mesh frontier stay active.
