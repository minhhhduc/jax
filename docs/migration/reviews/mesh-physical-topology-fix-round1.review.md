# Physical topology fix round-1 review

Candidate reviewed: `0c950f5e09ef3df8313bde4eded1d5d16840b83d` in
`D:\work\projects\rust-jax\.worktrees\mesh-physical-topology`; the worktree
was clean before and after verification. Its parent implementation is
`0ab4688362a43a52dfdfe3ebf88222c912101071`. The pinned JAX checkout is clean
at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Findings

No actionable findings in this bounded physical-topology slice.

The prior review's four P1 findings are addressed:

- `numpy_population_product` discovers the representation across all Python
  integer dimensions before reduction, covering signed default integer,
  unsigned-64, mixed signed/unsigned float, and object/BigInt paths. The
  oversized unsigned dimensions `[9223372036854775809,
  9223372036854775811, 12297829382473034411]` take the modular unsigned
  product path, allowing the two-device population assertion to pass before
  the shape converter reports `ValueError("Maximum allowed dimension
  exceeded")`.
- Population scalar multiplication keeps the source boundary for
  `cores_per_chip`: fixed-width products reject an unrepresentable Python
  integer with `OverflowError`, while object products retain arbitrary
  precision. The product is compared only after the source-ordered length and
  reduction work.
- Shape conversion checks the signed platform `intp` maximum before narrowing
  to `usize`, preserving the source maximum-dimension `ValueError` phase.
- Physical placement uses `ndarray::ArrayD<Option<D>>` and `IxDyn` indexing,
  rather than a hand-rolled flat index engine. Negative normalized indices are
  accepted with ndarray/Python in-range semantics, while identity-bearing
  handles are retained.
- Placement now obtains fresh handles, reads coordinates first, and defers
  core access until the selected source branch requests it. v2/v3 z failures
  stop before core access; ordinary megacore diagnostics reread the core only
  on the failing condition and then obtain the representation.

The source order and boundary checks remain intact: first-device kind, all
coordinate maxima before all minima, separate max/min core passes, count and
population validation before shape allocation, first-kind branch selection,
post-placement comparison of every slot against `None`, and late conversion
of the original input for `_7x_create_device_mesh`. The direct, root, and
source-facade macro forms forward once through the shared implementation.

The implementation remains bounded to host topology. It does not register
public handlers, add process/slice metadata, initialize a PJRT backend, or
claim native TPU lifecycle coverage. The accepted ndarray `DeviceGrid`
boundary and the active compatibility/assignment/native frontiers are not
silently expanded.

## Verification

Focused tests passed:

- `cargo test --test mesh_physical_test --test mesh_ring_test --test mesh_device_grid_test --test mesh_v5_test` — 35 tests passed (9 physical, 7 ring, 9 grid, 10 v5).
- The same four targets under `cargo clippy ... -- -D warnings` — passed.
- `cargo fmt --all -- --check` and `git diff --check` — passed.

The physical suite covers unsigned modular population and intp conversion,
BigInt/object and scalar-overflow boundaries, deferred placement getters,
negative indexing, offset cuboids, v2/v3/v5/7x/ordinary branches, duplicate
holes and all-slot comparison, early 7x fallbacks, ring ordering, reshape
failure order, identity retention, and direct/root/source-facade evaluation
once. These are Rust-only provider tests and do not use a Python oracle or
claim a real backend. No C tests are part of this host-only slice, so MinGW
`PATH`/`CC` configuration was not invoked.

The primary Rust GitNexus index remains the workspace snapshot at
`d66756041a358e7bd46848e0f6c1df08b5c3ef4f`; it predates this worktree and was
not refreshed. It was not used as candidate-completeness evidence. The pinned
upstream and canonical graph/index stores were not mutated.

## Residual scope

Public dynamic handler registration, general assignment/transpose logic,
hybrid/process/slice assembly, native descriptor ownership, backend/platform
selection, and real TPU/PJRT validation remain active as specified by the
physical-topology and R21 contracts.
