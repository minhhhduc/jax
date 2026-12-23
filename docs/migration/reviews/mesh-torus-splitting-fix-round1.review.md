# Fix re-review: split-axis torus assignment

Candidate reviewed: `fca4a94ae8a5c813a291187ffdbee69cbc61b58b`
(`work/mesh-torus-splitting`), clean at review time. The pinned comparison is
JAX 0.12.1 at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`jax/jax/_src/mesh_utils.py:406-480`, and the split tests at
`jax/tests/mesh_utils_test.py:415-522`.

## Finding

### P1 - list mismatch diagnostics omit Python's separator spaces

Location: `src/_src/mesh_utils.rs:423-431`.

The new `shape_repr` split correctly distinguishes vector inputs from tuple,
slice, array, and custom inputs, but `shape_list` renders elements with `,`
instead of Python list repr's `, ` separator. For example, a mismatching
`Vec<usize>` currently reports `logical mesh [2,2,2]`; the source f-string
reports `logical mesh [2, 2, 2]`. This is exercised by the new test at
`tests/mesh_torus_splitting_test.rs:203-213`, whose expected text encodes the
same incorrect no-space form.

Suggested fix: use the same `", "` separator as `shape_tuple` while retaining
the list brackets. Add one multi-element exact-message assertion against the
source-shaped text.

## What checked out

- The split root now performs a first live shape traversal for the logical
  `np.prod` phase and, only after a matching count, a second traversal for the
  source `tuple(mesh_shape)` phase. A changed second value and a second-phase
  provider failure are both covered; mismatch short-circuits before the second
  traversal.
- Physical product evaluation still precedes the logical provider. Existing
  signed/unsigned/float/object, wrapping, and empty-product adaptations remain
  in the count gate.
- The `None` assignment path retains the source-shaped `TypeError`; reverse
  logical-axis order, lazy enumeration/preference, assignment-column updates,
  stable generation ordering, DeviceGrid identity, and shared macros remain
  correct.
- Adding the default `shape_repr` method did not break other
  `MeshShapeInput` implementations or call sites. `DeviceGrid::reshape`, ring
  handlers, and the existing generator tests still compile and pass.

## Verification and limits

From the candidate worktree:

- `cargo test --test mesh_torus_splitting_test --test mesh_assignment_test --test mesh_enumerator_test --test mesh_ring_test -- --nocapture`: 8 + 11 + 11 + 10 passed.
- Matching focused Clippy with `-D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check`: passed; candidate worktree was clean.

The pinned source and project-local upstream evidence were inspected read-only.
The Rust GitNexus index is stale for this candidate, so no current Rust graph
claim is made and no graph/index state was changed. Public dispatch, unsplit
and hybrid callers, provider/native boundaries, and 32-bit behavior remain
active; this review does not close the whole mesh function.

## Root disposition after the spacing fix

Root inspected a15e10e61fbd79fc34e562440a971b7ed0424a30: only the shared list separator and its exact-message regression changed. Both callers are the new vector shape-repr adapters. The separator now matches Python list repr; the author reran all eight split tests, formatting and diff checks successfully. This resolves the remaining finding for integration. The combined workspace/index gate is still required; broader provider/native/caller scope remains active.

Root follow-up: the same inspection exposed an additional existing tuple-format defect: the mismatch test still expected physical (4,4), whereas the source f-string uses Python tuple repr (4, 4). Tuple logical inputs also require Python spacing. Integration is withheld until the mismatch path and provider tuple repr use the existing Python formatter; compact NumPy reshape/broadcast formatting must remain separate.

Root inspected d27657a08d1702f07c8c739e07fdccb3c01cd8a6: physical and logical tuple diagnostics now use Python separators, vector diagnostics keep list brackets, and singleton tuples retain the trailing comma. Nine focused tests, strict Clippy, formatting and diff checks passed. Integration also removes the duplicate tuple formatter in favor of existing physical_tuple. Both review findings are resolved for the accepted typed slice, subject to the combined gate; remaining whole-function/provider/caller/native scope stays active.
