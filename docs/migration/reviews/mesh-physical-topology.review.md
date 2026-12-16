# Physical topology review

Candidate reviewed: `1fd8c6ec7869d222c79cee14ce1f34887d3832d4` in the
`mesh-physical-topology` worktree. The source comparison is pinned JAX
0.12.1 (`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`) and the corrected
physical-topology contract.

## Findings

### P1 — population promotion treats every non-`i64` dimension as object

`src/_src/mesh_utils.rs:773-804` switches to exact `BigInt` as soon as a
dimension does not fit `NumpyDefaultInt` (`i64` on this host). NumPy 2.0's
Python-integer descriptor discovery first tries signed `long long`, then
`unsigned long long`, and only then falls back to object; see
[NumPy `abstractdtypes.c`](https://raw.githubusercontent.com/numpy/numpy/v2.0.0/numpy/_core/src/multiarray/abstractdtypes.c),
`discover_descriptor_from_pylong`.

This changes both acceptance and error phase. For example, dimensions
`[9223372036854775809, 9223372036854775811, 12297829382473034411]` are
representable as `uint64`; their modular product is `1`, and with
`cores_per_chip = 2` the source population assertion can pass for two
devices before `np.empty` rejects the oversized shape. The candidate enters
the `BigInt` branch, computes the enormous exact product, and raises the
population assertion instead. The code also cannot recover when a later
dimension requires the promotion decision, because it has already retained
the earlier wrapped `i64` product or switched to exact `BigInt`.

Infer the dtype across all dimensions before multiplying, retaining the
source signed/unsigned/object choice and modular arithmetic. Add a boundary
regression rather than relying only on the existing `2^100` object-fallback
case.

### P1 — shape conversion accepts values outside NumPy `intp`

`physical_host_dimension` at `src/_src/mesh_utils.rs:813-816` converts a
dimension directly to `usize`. On a 64-bit host this accepts positive values
above `isize::MAX`, even though NumPy converts shape dimensions to signed
`npy_intp` first and maps conversion overflow to `ValueError("Maximum allowed
dimension exceeded")`. The official conversion path is
[NumPy `conversion_utils.c`](https://raw.githubusercontent.com/numpy/numpy/v2.0.0/numpy/_core/src/multiarray/conversion_utils.c),
`dimension_from_scalar` and `PyArray_IntpConverter`.

Consequently the candidate can pass population validation, narrow an
unrepresentable NumPy shape to host `usize`, and fail later with its own
`OverflowError`/allocation message rather than the source `ValueError` at
shape conversion. Enforce the signed `intp` range before host allocation and
preserve the source error class/message and phase. This is distinct from the
separate population-promotion defect above.

### P1 — physical placement uses a hand-rolled flat indexing engine

`src/_src/mesh_utils.rs:818-870` computes a C-order flat offset in
`physical_linear_index` and writes `slots[index]` at line 1004. The physical
object grid is therefore a `Vec<Option<D>>` with custom bounds/stride logic,
only wrapped in `DeviceGrid::from_vec` after placement. R-21 requires the
physical operation to reuse ndarray's object-array allocation and indexing;
the thin `DeviceGrid` wrapper is not permission to implement a second array
engine in this helper.

Replace the temporary storage/indexing path with an ndarray-backed
`ArrayD<Option<D>>` (or the accepted equivalent) and use ndarray indexing for
normalized coordinates. Keep the existing identity-bearing handles and final
`DeviceGrid` conversion, but do not duplicate row-major indexing or silently
claim ndarray semantics from a final `from_vec` call.

### P1 — placement records prefetch fields before source branch checks

The `PhysicalPlacement`/`physical_placements` seam at
`src/_src/mesh_utils.rs:241-264` requires each iterator item to contain the
device, coordinates, and `core_on_chip` together. This forces the provider to
obtain all three values before `_get_physical_tpu_mesh` performs the
branch-specific checks at lines 970-1004. The pinned source placement loop
reads `coords` first, checks v2/v3 `coords[2] == 0` before core-axis indexing,
and for ordinary kinds checks `core_on_chip != 0` before the diagnostic-only
core and repr rereads.

A provider whose core getter fails after a nonzero v2 z coordinate, or whose
core getter must not run for an invalid coordinate, observes a different
error class/order with the bundled record. The current tests log only one
`placement` acquisition and cannot detect this. Expose a fresh placement
phase with deferred per-device field access (or equivalent ordered callbacks)
so coordinates, core checks, diagnostic rereads, and repr calls retain the
source order without snapshotting all fields into `PhysicalPlacement` first.

## Bounded behavior that did pass

The candidate preserves first-device kind selection, separate coordinate and
max/min-core phases, normalized negative coordinate arithmetic, branch shape
predicates, identity-bearing handles, hole checking after placement, 7x early
fallbacks, ring order, and direct/root/source-facade macro evaluation in the
covered typed-provider cases. It does not add public handler registration,
native PJRT lifecycle, or fake backend behavior.

The existing `PhysicalDevices` fixture is useful provider evidence, but it
returns cloned metadata vectors from the bundled placement iterator and does
not exercise deferred field failures or arbitrary native field callbacks.
The author contract's claim that non-`i64` values can directly use an object
fallback is not source-equivalent for Python `int` dimensions and should be
corrected with the implementation.

## Verification

In the candidate worktree:

- `cargo test --test mesh_physical_test --test mesh_ring_test --test mesh_device_grid_test --test mesh_v5_test` — 33 tests passed (7 physical, 7 ring, 9 grid, 10 v5).
- The same four targets under strict Clippy (`-D warnings`) — passed.
- `cargo fmt --all -- --check` — passed.

No source, test, Cargo, graph, index, commit, or push changes were made by
this review.
