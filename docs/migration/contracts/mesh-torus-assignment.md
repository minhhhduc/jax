# Mesh torus assignment and logical-mesh contract

Status: research-only contract for the next R-21 host-array batch. No Rust
implementation, test, Cargo, native, graph, or index changes are made by this
document.

## Authority and active source frontier

The source is pinned JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`jax/jax/_src/mesh_utils.py`. The existing host-array contract selects Rust
`ndarray` 0.17.2 with a thin identity-preserving `DeviceGrid`; assignment
matrices are ordinary fixed-width `np.int64` values represented by an ndarray
integer matrix. This contract does not add a NumPy runtime, a traced array, or
a native topology algorithm.

The exact assignment frontier is:

| Source root | Lines | Role | Status |
| --- | ---: | --- | --- |
| `_create_device_mesh_for_nd_torus` | 252-403 | unsplit physical-to-logical assignment and v7 core priority | active |
| `_create_device_mesh_for_nd_torus_splitting_axes` | 406-480 | factor-enumerating split assignment | active |
| `_enumerate_feasible_logical_axis_assignments` | 498-563 | feasible int64 assignment candidates | active |
| `_prefer_first_logical_axis_assignment` | 565-637 | source preference ordering | active |
| `_generate_logical_mesh` | 639-680 | assignment-derived transpose and reshape | active |
| `_transpose_trick` | 777-802 | contiguous-submesh permutation caller | active |
| `create_device_mesh` | 814-891 | shape validation, handler/fallback dispatch, torus caller | active |
| `create_hybrid_device_mesh` | 910-971 | granule meshes and DCN block assembly | active |

The upstream graph `jax` was queried read-only at revision
`2d6b3558841b178ce32d63ff5f1397e14039dc86fa943c80a92d60eb20473f9e`.
The targeted edges confirm that the unsplit root is called by
`create_device_mesh` and the direct/v7 assignment tests, and can delegate to
the split root. The split root calls the feasible-enumerator, preference
helper, and logical-mesh generator; the enumerator calls `_get_prime_factors`.
The direct test roots are `MeshUtilsTest.test_create_device_mesh_for_nd_torus`,
`MeshUtilsTest.test_create_device_mesh_for_nd_torus_split_axes_can_handle_axes_split`,
`MeshUtilsTest.test_v7_core_axis_priority`, and
`MeshUtilsTest.test_v7_core_axis_priority_direct`. The split helper tests are
`SplitAxesDeviceMeshCreationTest.test_enumerate_feasible_axis_assignments`,
`test_generate_logical_mesh`, `test_prefer_assignment_whole_axis_size`,
`test_prefer_assignment_more_whole_axes`, and
`test_prefer_assignment_avoid_already_assigned`, plus the backward-compatible
split-assignment parameterized test. All these nodes remain active until the
whole affected assignment subtree is implemented and reviewed.

## Source behavior and NumPy boundary

The torus helpers operate on host device-object arrays and an internal
`np.int64` assignment matrix. The physical mesh already has its own
identity-bearing storage contract; assignment arithmetic must not clone device
objects or convert them to display strings.

| Source operation | Dtype/shape behavior | Required Rust consequence |
| --- | --- | --- |
| `np.ones([physical_ndim, logical_ndim], dtype=np.int64)` | C-order fixed-width signed 64-bit assignment matrix | Use `ndarray::Array2<i64>` (or a thin wrapper), retaining int64 modular arithmetic rather than checked or arbitrary-precision multiplication. |
| `np.prod(c_axes)` and products of assignment rows/columns | NumPy fixed-width integer product at each site; overflow is observable | Keep the source dtype at every product site. Do not replace an internal NumPy overflow with a generic checked-error policy. |
| `np.array(physical_mesh_shape) // np.prod(assignment, axis=-1)` | int64 array conversion and integer floor division | Convert through the established fallible shape/provider boundary, then use ndarray integer operations with source ordering and errors. |
| `_get_prime_factors` and factor `defaultdict`/`set(combinations(...))` | Python arbitrary-precision factor loop; factor-key insertion order matters, while a Python set has its own hash iteration order | Reuse the existing prime-factor helper. Preserve factor-key insertion order, set deduplication, CPython tuple/set hash iteration behavior, Cartesian-product order, and one-shot iterator consumption; do not substitute an insertion-ordered set. |
| `physical_mesh.transpose(transpose).reshape(mesh_shape)` | transpose permutation is assignment-derived; reshape is C-order and may view or copy | Delegate permutation/reshape to the existing `DeviceGrid`/ndarray path. Preserve device identity and source alias/copy behavior. |
| `np.arange(..., dtype=np.int64)`, `expand_dims`, `broadcast_to`, `reshape` | int64 index labels; broadcast view is read-only; flattened labels are sorted as triples | Use ndarray labels or typed vectors only as an adapter; do not create a second array engine. Preserve row-major flattening and sorting keys. |
| `np.transpose(..., transpose_axes)` and final `np.reshape(..., logical_mesh_shape)` | output values and shape are observable; assignment entries are shape factors | Validate rank, nonnegative dimensions, product, and permutation at the actual ndarray boundary, preserving source error class/order. |
| `physical_mesh.flat[0].device_kind` | first physical element controls the v7/v7x priority-map branch | Read the first live device handle/metadata once at this branch; do not infer device kind from strings or from a later sorted copy. |

The unsplit algorithm reverses logical-axis priority, tries candidate subsets
from largest subset size to one axis, and accepts a candidate only when the
product of its currently assignable physical dimensions equals the logical
axis size. Assigned physical dimensions are zeroed before the next logical
axis. For v7/v7x four-dimensional meshes, candidate subsets are stably sorted
by `(best_priority, total_priority)` with core axis 3 ranked ahead of x/y/z.
If no candidate exists for an axis larger than one, the default path raises
the exact source `NotImplementedError`; with splitting enabled it delegates to
the split root instead. Axis-size one may remain unassigned and therefore
contributes ones in the assignment matrix.

The split algorithm first compares `np.prod(physical_mesh.shape)` with
`np.prod(mesh_shape)` and raises the source `ValueError` with both shapes on a
mismatch. Its exact diagnostic is `The number of devices in physical mesh
{physical_mesh.shape} does not match the number of devices in logical mesh
{mesh_shape}.` It creates an int64 ones matrix, processes logical axes in reverse
order, enumerates every feasible candidate, selects the first candidate under
the three source preference rules, writes the chosen column, then calls
`_generate_logical_mesh`. The preference order is: largest product of whole
physical axes, then largest count of nontrivial whole axes, then largest
product of the candidate `x`/`y` entries at indices where
`assigned_physical_mesh_shape[i] > 1`, and finally reverse lexicographic
candidate order. The third predicate is intentionally literal: despite the
source comment/name describing non-overlap, the implementation selects those
indices with an already-assigned product greater than one.

`_generate_logical_mesh` builds physical/logical axis labels with int64
`arange`, broadcasts and flattens them in C order, reshapes the physical mesh
using the flattened assignment values, sorts `(logical_axis, physical_axis,
original_position)` triples, transposes by the resulting original positions,
and reshapes to the requested logical shape. The stable triple tie-break is
part of the output ordering; it is not an optimization detail.

## Validation and error order

The public caller's order remains source-defined: canonicalize every logical
shape item with `int(s)`, compute the arbitrary-precision public `math.prod`,
compare with the device count, select the last device's handler, and only then
enter the TPU physical/torus path. Handler `None` results fall through to the
generic TPU path. The assignment helpers must not eagerly convert a device
sequence or allocate a logical mesh before these checks.

Within the assignment roots, preserve these boundaries:

- rank and shape conversion precede ndarray allocation/indexing;
- the physical/logical product mismatch is a `ValueError` before candidate
  enumeration, with the exact source diagnostic recorded above;
- an unsplit infeasible axis uses the exact `NotImplementedError` branch and
  message before transpose/reshape. The message is `Failed to find assignment
  for logical_axis_index {logical_axis_index} of size {logical_axis_size} with
  remaining assignable mesh {assignable_physical_mesh}. The size of each axis
  in your logical mesh must be equal to the product of some subset of the
  physical mesh axis sizes. E.g. logical mesh (4, 16) is compatible with
  physical mesh 4x4x4 since 4=4 and 16=4x4. If you want to split physical
  axes, set allow_split_physical_axes to True.` (the placeholders use source
  Python formatting);
- invalid assignment dimensions, rank mismatches, or impossible reshape
  products retain the existing `SourceError` taxonomy at the ndarray
  boundary;
- int64 products retain fixed-width overflow semantics; `math.prod` in the
  public dispatch remains arbitrary precision;
- candidate generation preserves factor discovery, combination, Cartesian
  product, and preference ordering. Python `set(combinations(...))` is not an
  insertion-ordered deduplication: its iteration order depends on CPython's
  tuple/set hashing and must receive a separate compatibility audit before the
  enumerator is implemented. No hash-map iteration order may replace source
  insertion order where the source actually relies on it;
- a failed provider/device metadata read stops before later conversion or
  native work and retains its class, message, and cause.

The external-NumPy array-like coercion boundary remains the approved narrow
fallible provider seam from the host-array contract. No Python `__array__`
runtime, fake object model, or broad ndarray conversion API is introduced.
Native PJRT device ownership, public handler registration, and backend
dispatch remain prerequisites outside this assignment batch.

## Smallest coherent implementation batches

1. **Assignment representation and pure helpers.** Add an `Array2<i64>`
   assignment wrapper only if needed to keep shape/dtype checks localized.
   Implement feasible enumeration and preference with source ordering, then
   `_generate_logical_mesh` over the existing identity-bearing DeviceGrid.
   Cover factor multiplicity/order, empty/infeasible candidates, all three
   preference rules, int64 overflow boundaries, shape/permutation errors, and
   device identity.
2. **Unsplit ND torus.** Implement reverse logical-axis assignment, the v7
   priority map, exact NotImplementedError path, assignment-matrix readout,
   and transpose/reshape through ndarray. Add the ten direct assignment cases
   from `MeshUtilsTest` plus v7 core-priority cases.
3. **Split-axis ND torus.** Add the device-count gate, feasible candidate
   enumeration, preference selection, and split logical-mesh generation. Add
   the six backward-compatible/split cases, assignment matrices, and logical
   output value/order checks.
4. **Callers and contiguous/hybrid dispatch.** Only after the helper subtree
   is verified, wire `_transpose_trick`, `create_device_mesh`, and
   `create_hybrid_device_mesh` through the existing provider/device boundary.
   This batch includes handler `None` fallthrough, GPU/generic ordering,
   granule sorting, DCN block shape, and public/experimental aliases. It must
   not invent a backend or claim real-device validation.

The first implementation batch should stop after pure assignment helpers and
the unsplit torus if the split/provider representation is not yet available;
the split and public-dispatch roots remain active rather than being stubbed or
marked complete. The approved DeviceGrid is the only array engine. No new
dependency, native algorithm, Python bridge, or fake PJRT object is needed.

## Unresolved boundaries and evidence

The pinned source defines the assignment arithmetic, ordering, and errors
clearly; no product decision is unresolved here. The remaining dependency is
representation of live device metadata (`device_kind`, shape, identity,
provider failures) and public/native dispatch. Those are already tracked as
the PJRT/provider frontier in the host-array contract and must be resolved by
that boundary, not hidden in torus code.

The pinned tests provide source-derived values for direct assignment,
split-axis compatibility, split-axis feasible enumeration, preference, logical
mesh generation, v7 core priority, global-shape dispatch, and hybrid assembly.
Rust tests should translate these cases without executing Python or using a
Python oracle. The upstream graph remains read-only; no graph/index mutation or
completion-state change is justified by this research document.
