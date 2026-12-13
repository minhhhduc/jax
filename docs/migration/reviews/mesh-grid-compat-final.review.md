# DeviceGrid compatibility final review

Candidate reviewed: `380ecf18f9f71a93ca1a74b50d3a8ad015d7aa4d` over
`77cd388` in `D:\work\projects\rust-jax\.worktrees\mesh-grid-compat-fix`.
The candidate worktree was clean before and after verification. This review
covers the DeviceGrid final delta only.

## Findings

No actionable findings.

`DeviceGrid::set` now resolves the target through an immutable ndarray view,
clones only the target `Rc`, and releases that storage/view borrow before the
single mutable slot replacement. The replaced `Rc` is explicitly dropped
after the mutable borrow ends. This permits a `D: Drop` callback to re-enter a
shared grid safely, and the regression test exercises that callback path.
The immutable lookup and delayed drop contain no user `Clone`, formatting, or
provider callback while a storage guard is held.

Removing the unique-slot rejection is consistent with the approved NumPy
aliasing contract. Repeated-stride and zero-stride views now replace the one
physical `Rc` slot selected by the ndarray view, so all logical aliases observe
the write. The focused tests cover both overlap and zero stride, including
subsequent writes through the alternate aliases. Advanced gather still clones
values into fresh storage, preserving `Arc` device identity without sharing
the gathered grid's storage.

The constructors and layout checks remain unchanged and safe for this delta:
rank/stride validation, shape product and storage limits, signed stride spans,
offset bounds, and ndarray `isize` constraints are checked before view use.
The existing signed-stride, reshape/transpose sharing, rank-zero, arbitrary
precision shape, axis/index diagnostic, and provider-order regressions remain
covered. No production API, native code, graph/index, Cargo, or unrelated
worktree changes were made.

## Verification

Passed:

- `cargo test --test mesh_device_grid_test --test mesh_ring_test --test mesh_utils_test --test mesh_v5_test` ? 42 tests (16 DeviceGrid, 10 ring, 6 mesh-utils, 10 v5).
- The same four targets under `cargo clippy ... -- -D warnings`.
- `cargo fmt --all -- --check`.
- `git diff --check`.

An initial command including `mesh_physical_test` was rejected by Cargo before
execution because that test target is not present in this earlier worktree;
the available branch-local targets above were then run successfully. No C
tests are part of this DeviceGrid host-array delta, so MinGW/`CC` checks were
not applicable. The tests are host-provider evidence only and do not claim a
real TPU/native backend.

The primary Rust GitNexus index is a separate workspace snapshot and predates
this worktree; it was not refreshed or used as candidate-completeness evidence.
The upstream and canonical graph/index stores were not mutated.

## Residual scope

Physical topology, public handler registration, assignment-array logic,
hybrid/process/slice assembly, native descriptor ownership, and real backend
validation remain active outside this DeviceGrid compatibility review.
