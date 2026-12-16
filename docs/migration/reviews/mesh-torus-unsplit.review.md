# Independent review: unsplit ND torus assignment

Candidate reviewed: `19f220bf0154aadcf1aec9a6ab173d2597368a8a`
(`work/mesh-torus-unsplit`), clean at review time. The pinned comparison is
JAX 0.12.1 at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`jax/jax/_src/mesh_utils.py:252-403`, and the direct/split/v7 cases in
`jax/tests/mesh_utils_test.py:340-522` and `:672-756`.

## Findings

### P1 - cached metadata is not the source's live `flat[0]` lookup

Locations: `src/_src/mesh_utils.rs:44-64`, `:567-582`, `:1078-1233`, and
`:1480-1493`.

The source tests the rank-four branch with
`getattr(physical_mesh.flat[0], "device_kind", None)`. The candidate instead
stores one `Option<String>` copied from the input provider's first device and
uses that detached value for every later grid view. This changes behavior when
coordinate placement makes the physical grid's actual flat-zero device differ
from the provider's first device, when a device metadata property is mutable,
or when a getter raises. It also returns `None` for an empty rank-four grid,
where source `flat[0]` raises `IndexError` before `getattr`; source `getattr`
only defaults on a missing attribute/`AttributeError`, while other getter
errors propagate. No candidate seam can currently preserve those distinctions,
and no callback/error test exercises them.

Suggested fix: use a narrow fallible per-device metadata provider against the
actual first element of the current grid at the rank-four priority phase. Keep
the access outside `RefCell`/lock guards, default only the missing-attribute
case, and propagate all other errors. Do not cache a provider-wide kind as a
substitute for the source lookup.

### P1 - metadata is dropped by existing copy/gather paths

Locations: `src/_src/mesh_utils.rs:748-772` and `:800-831`.

`DeviceGrid::reshape` loses `device_kind` on its non-view copy fallback via
`Self::from_vec`, and `gather_axis` always returns `Self::from_vec`. The new
metadata field is therefore absent after a valid copy or gather even though
the device handles remain identity-preserving. A later rank-four unsplit call
then takes the unknown-kind path instead of observing the first returned
device's metadata. The candidate tests cover only a view reshape and do not
exercise metadata through a copy or gather.

Suggested fix: carry the same metadata/provider through every view and copy
constructor, while replacing the detached field with the live per-device seam
above.

### P1 - logical-shape traversal is still snapshotted across source phases

Location: `src/_src/mesh_utils.rs:1480-1501` and `:1567`.

The source independently traverses `mesh_shape` for the initial assignment
list (`[() for _ in mesh_shape]`), for the reversed `enumerate(mesh_shape)`
loop, and again when passing the original shape to final `reshape` (or to the
split delegate). The candidate reads `shape_len`/`shape_at` once into
`logical_shape`, uses that snapshot for assignment, and only re-reads the
original provider inside `reshape`. A stateful or fallible provider can
therefore hide changes/failures during the assignment phases, and the
`allow_split_physical_axes` delegation has a different traversal count.
The current counting test expects the candidate's two reads rather than the
source's independent phases.

Suggested fix: retain independent live provider traversals for assignment
initialization, reversed enumeration, and the original-shape delegation/
reshape phase, preserving each phase's error order.

## What checked out

- Physical and logical combination enumeration is stable and follows the
  source largest-subset-first order. The v7/v7x priority key is `(best,
  total)` with core rank zero, and logical axes are processed in reverse.
- The default false branch preserves the source `NotImplementedError` class,
  message, and remaining-mesh representation. The true branch delegates to
  the split helper with the original inputs.
- Final assignment construction, transpose/reshape delegation, handle
  identity for the tested view path, and root/facade macro evaluation-once
  behavior are correct. The existing split, assignment, and ring helper tests
  continued to pass after the metadata field was added.
- Candidate product comparisons remain arbitrary precision. No additional
  overflow finding was claimed for valid `DeviceGrid` shapes, whose existing
  layout validation bounds their materialized product.

## Verification and limits

From the candidate worktree:

- `cargo test --test mesh_torus_unsplit_test --test mesh_torus_splitting_test --test mesh_assignment_test --test mesh_ring_test -- --nocapture`: 8 + 8 + 11 + 10 passed.
- Matching focused Clippy with `-D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check`: passed; candidate worktree was clean.

The pinned source and project-local upstream evidence were inspected read-only.
The candidate Rust GitNexus index is stale, so no current Rust graph claim is
made and no graph/index state was changed. Public dispatch, hybrid callers,
provider/native boundaries, and 32-bit behavior remain active; this review does
not close the whole mesh function.
