# DeviceGrid and initial ring-handler assignment

Status: original assignment authorized by R-21, including the user's explicit
choice of Rust `ndarray`. The bounded batch and reviewed safety fixes are
integrated through `3c899ce`; this prompt is retained as the assignment
contract, not an instruction to restart completed work. See the current
progress ledger for verification and remaining handler frontiers.

Read `AGENTS.md`, the requirements, local Rust/port skills,
`docs/architectures/host-device-grids.md`, and
`docs/migration/contracts/mesh-utils-host-arrays.md` before changing code.
The upstream reference is JAX 0.12.1, commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Ownership

Use a dedicated worktree. The worker owns additions in
`src/_src/mesh_utils.rs`, `src/macros/_src/mesh_utils.rs`, new focused
`tests/mesh_device_grid_test.rs` and `tests/mesh_ring_test.rs`, and
`docs/migration/contracts/mesh-device-grid.author.md`. Preserve the existing
prime-factor helper and its six tests. Cargo manifests and shared module
wiring remain coordinator-owned. You are not alone; do not revert others.

## Implementation

Use the installed `ndarray` 0.17.2 dependency for array mechanics. DeviceGrid
is only the JAX compatibility wrapper: identity-bearing device handles,
source view/copy behavior, and fallible provider/error boundaries. Do not
write a new reshape, transpose, view, stride, or indexing engine.

Implement the source constants and the two handlers
`_tpu_v2_v3_create_device_mesh` and `_v4i_v8i_create_device_mesh` from
`jax/jax/_src/mesh_utils.py`. Preserve each branch's length/shape access,
conversion, gather, and reshape order, including the v4/v8 `None` fallback.
Do not add public mesh dispatch or a successful native backend substitute.

Ordinary typed sequence/grid inputs share the same operation core as narrow
fallible conversion, indexing, and device-access providers. Provider errors
retain source class/message/cause and stop later work. Reuse existing errors
where their ownership bounds fit; report a concrete incompatibility before
choosing a different representation. Do not add unsafe thread guarantees.

Delegate array operations to ndarray while preserving JAX's source contract.
ArcArray is copy on write, so cloning it alone is not proof that a mutation
through one source view is visible through another. Use the smallest safe
ownership/view adapter that passes the aliasing checks. Advanced gathers
copy storage while retaining device object identity.

Preserve source integer validation before narrowing and source C-order
behavior. Do not use ndarray for traced JAX arrays or replace native C/C++
algorithms. External NumPy remains outside the port and runtime; `jax.numpy`
remains fully required. The ndarray choice is settled and needs no new
permission; genuinely unresolved source behavior goes to the coordinator.

## Evidence and handoff

Use the project-local upstream GitNexus/depgraph stores read-only and keep
the full reference immutable. Check exact owned descendants and callers;
never mutate graph/index state as a worker.

Test both ring orders, all handler branches, provider failure order, invalid
shapes, device identity, reshape/transpose aliases, gather copy isolation,
and function/macro parity with single evaluation. Run focused tests,
formatting, strict Clippy, and prime-factor regressions without Python.

Report actual source mappings, remaining behavior, exact `git rev-parse HEAD`
output, checks, and dirty paths. Commit only owned files. Do not push, amend,
or keep editing after reporting; await a coordinator fix assignment.
