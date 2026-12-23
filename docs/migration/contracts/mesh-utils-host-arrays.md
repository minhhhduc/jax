# Mesh-utils host-array contract

Status: the user approved the DeviceGrid/provider design on 2026-12-13,
recorded as requirement R-21. This is an implementation contract, not evidence
that DeviceGrid or the NumPy-dependent handlers are implemented. It covers
the pinned JAX 0.12.1 `jax/_src/mesh_utils.py` external NumPy boundary without
a NumPy library/runtime or native-device substitute. The user explicitly
selected Rust `ndarray` for the array operations, with only a thin DeviceGrid
compatibility wrapper; do not build a replacement array engine.

## Authority and scope

The source authority is the checked-out JAX 0.12.1 revision recorded in
`.agent/skills/sources.json` (`jax/jax/_src/mesh_utils.py`, 971 lines). The
experimental module is an alias surface:

```text
jax/experimental/mesh_utils.py
  -> create_device_mesh
  -> create_hybrid_device_mesh
  -> device_kind_handler_dict
```

There is no `jax.numpy` use in this module. `import numpy as np` is external
NumPy, used for host-side topology and integer assignment arrays. External
NumPy is not a Rust-JAX runtime dependency under requirements R19/R20. The
mesh helpers operate on host metadata (device objects and integer plans), not
traced numerical arrays.

The current Rust tree has no mesh-utils implementation, `Device` implementation,
or `Mesh` implementation. The existing PJRT contract therefore remains the
native prerequisite; in particular, the device metadata and ownership rules in
`docs/migration/contracts/pjrt-client-devices.md` must be resolved before the
host device-grid batch can be implemented.

## Source and graph frontier

The read-only isolated upstream graph was queried for the checked-out `jax`
source. The relevant roots and source locations are:

| Root | Source location | Role |
| --- | --- | --- |
| `file:jax/_src/mesh_utils.py` | lines 1-971 | module, constants, handlers, public helpers |
| `function:jax/_src/mesh_utils.py#_get_prime_factors` | 483-495 | pure integer factorization |
| `function:jax/_src/mesh_utils.py#_create_device_mesh_for_nd_torus` | 252-403 | unsplit physical-to-logical assignment |
| `function:jax/_src/mesh_utils.py#_create_device_mesh_for_nd_torus_splitting_axes` | 406-480 | split-axis assignment |
| `function:jax/_src/mesh_utils.py#_get_physical_tpu_mesh` | 693-773 | device-coordinate host grid |
| `function:jax/_src/mesh_utils.py#_transpose_trick` | 777-802 | TPU layout permutation |
| `function:jax/_src/mesh_utils.py#_canonicalize_axis_sizes` | 804-812 | shape coercion |
| `function:jax/_src/mesh_utils.py#create_device_mesh` | 814-895 | public device-grid construction |
| `function:jax/_src/mesh_utils.py#create_hybrid_device_mesh` | 898-971 | DCN/host hybrid composition |

The graph frontier is:

* `create_device_mesh` is called by `_src/sharding_impls.py#make_mesh`,
  `experimental/topologies.py#make_mesh`, the mesh-utils tests, and several
  Pallas tests. Its outgoing frontier includes shape canonicalization,
  `_get_physical_tpu_mesh`, `_transpose_trick`, the ND-torus helper,
  `xla_bridge.devices`, and device `device_kind`/`platform` attributes.
* `create_hybrid_device_mesh` is called by its two mesh-utils tests and the
  experimental alias; it calls `create_device_mesh`, `xla_bridge.devices`, and
  reads `process_index` or `slice_index`.
* The ND-torus helper calls the splitting helper and the assignment preference,
  enumeration, and logical-mesh generators. The splitting helper is covered by
  the direct torus tests and the split-axis tests.
* The mesh-utils test frontier includes
  `test_get_physical_tpu_mesh`, `test_create_device_mesh_for_nd_torus`,
  `test_create_device_mesh_non_int_error`,
  `test_create_device_mesh_for_nd_torus_split_axes_backward_compatible`,
  `test_create_device_mesh_for_nd_torus_split_axes_can_handle_axes_split`,
  `test_create_hybrid_device_mesh`, `test_create_hybrid_device_mesh_device_sorting`,
  the TPU v2/v3/v4/v5e/v7x tests, contiguous-submesh tests, and the split-class
  tests for `_get_prime_factors`, feasible assignments, logical generation, and
  assignment preference.

The isolated graph is used for source navigation only. Its persisted revision
was changing while the repository's canonical graph was being updated, so no
mutable graph revision is treated as a completion or freshness claim here. No
graph or index was written.

## Two different host-array domains

Both host-array domains use Rust ndarray, with distinct element semantics:
device-object handles retain identity, while assignment entries use `i64`
arithmetic. Neither domain is a traced JAX numerical array.

1. A **device-object grid** is an object array containing identity-bearing JAX
   device objects. It is returned by handlers, `_get_physical_tpu_mesh`, and
   the public helpers. Its values must retain device identity and its shape and
   C-order arrangement determine mesh topology.
2. An **integer assignment array** is an explicitly `dtype=np.int64` matrix in
   the split-axis algorithm. It records, for every logical axis, the product
   assigned to each physical axis. It is an internal planning value, but its
   fixed-width dtype and exact values are observable in tests and affect later
   transposition.

The source also creates short-lived integer index arrays for constant ring
orders, `arange`-based axis labels, and reshape/transpose metadata. Those are
not numerical JAX arrays.

## Exact external-NumPy operations

The following inventory is source-defined. NumPy documentation links describe
the behavior that a replacement must either reproduce or explicitly decline to
promise.

| Source operation | Uses in mesh-utils | Contract consequence |
| --- | --- | --- |
| `np.asarray(devices)` | TPU handlers and generic/GPU fallback | Coerces an arbitrary array-like sequence to an ndarray. With no dtype argument, an existing ndarray is reused when possible; an ndarray subclass is exposed as a base ndarray, retaining the source view where NumPy can do so. A list/sequence is converted to new storage and device values remain object elements. Accepted Rust provider forms and exception mapping remain a narrow API question. |
| `np.array(constant_order)` | Ring and iota gathers | Creates integer gather indices. These constants are bounded and can be represented as static `usize`/integer slices once the gather contract is chosen. |
| Advanced integer indexing, e.g. `array[..., order]` | TPU handler reorderings | Integer advanced indexing broadcasts indices and returns a copy; out-of-bounds indices raise `IndexError`. A Rust grid must preserve the resulting values, order, and shape, without assuming a view/alias. |
| `.reshape(shape)` / `np.reshape` | All handlers, physical/logical construction, hybrid blocks | C-order shape interpretation is required. NumPy may return a view or a copy; the public source contract is values and shape, not a stable storage alias. The Rust representation must still make its aliasing/copy policy explicit. |
| `.transpose(axes)` / `np.transpose` | ND torus and transpose trick | Permutes axes and preserves C-order logical interpretation after the following reshape. The assignment-derived permutation is significant; it is not a cosmetic layout operation. |
| `np.empty(shape, dtype=object)` | Physical TPU mesh | Allocates an object grid, then fills coordinates. A hole check compares against `None`; missing/duplicate/out-of-range coordinates have source-defined assertion behavior. |
| `np.ones(shape, dtype=np.int64)` | ND-torus assignment matrices | Requires an integer matrix with NumPy int64 semantics. The matrix is returned by the splitting helper and consumed by logical-mesh generation. |
| `np.arange(..., dtype=np.int64)` | Physical/logical axis labels and generation | Produces fixed-width integer labels used to derive a transpose permutation. Labels are not device IDs. |
| `np.broadcast_to`, `np.expand_dims`, `.reshape` | `_generate_logical_mesh` | Builds matching logical-axis and physical-axis labels before sorting triples. Broadcasting is read-only in NumPy; only the resulting labels matter to this algorithm. |
| `np.prod(...)` | Candidate products, available physical shape, whole-axis preference, device-count checks, DCN count | Integer product behavior is not uniform across all call sites. `create_device_mesh` uses Python `math.prod` for the initial shape check, while these helpers use NumPy products. The internal NumPy calls preserve their source integer dtype and fixed-width overflow behavior; they are not to be silently changed to checked or arbitrary-precision products. |
| `np.vectorize(..., otypes=[object])` | Hybrid mesh blocks | Applies Python object selection over a DCN index grid; it is not numerical vectorization. A typed nested-grid/block operation is needed, or this operation must remain an explicitly bounded host helper. |
| `np.block(blocks.tolist())` | Hybrid mesh assembly | Concatenates per-granule object grids according to the DCN block layout. Shape compatibility, ordering, and object identity must be retained. |
| `np.any`/comparisons in tests and `np.testing.assert_array_equal` | Test-only assertions | These are not production requirements, but tests make shape, ordering, object identity/equality, and assignment values observable. |

References for the non-obvious NumPy semantics are the official NumPy
documentation: [`asarray`](https://numpy.org/doc/stable/reference/generated/numpy.asarray.html),
[advanced indexing](https://numpy.org/doc/stable/user/basics.indexing.html),
[copies and views](https://numpy.org/doc/stable/user/basics.copies.html),
[reshape](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html),
[array manipulation](https://numpy.org/doc/stable/reference/routines.array-manipulation.html),
and [dtype promotion and integer arithmetic](https://numpy.org/doc/stable/reference/arrays.promotion.html).
The latter documents that default integer results are commonly `int64` and that
fixed-width integer arithmetic can overflow. The port must preserve the source
dtype at each NumPy product site; this does not authorize a broad NumPy
dependency or a different overflow policy.

### Exact conversion and operation order

The simple handlers have materially different source branches, so a common
"convert then reshape" shortcut is not sufficient:

* `_tpu_v2_v3_create_device_mesh` checks `len(devices) == 8` first, then does
  `np.asarray -> advanced gather(_TRAY_RING_ORDER) -> reshape`. Otherwise it
  checks `mesh_shape[-1] == 8`, does `np.asarray -> reshape -> last-axis
  advanced gather(_TRAY_RING_ORDER)`, and otherwise does `np.asarray ->
  reshape`. The shape indexing and length checks happen before conversion.
* `_v4i_v8i_create_device_mesh` returns `None` immediately unless the length
  is four. The successful branch is `np.asarray -> gather(_TRAY_2x2_RING_ORDER)
  -> reshape`.
* `_v5e_create_device_mesh` and `_v5p_create_device_mesh` first read coordinate
  attributes, sort devices by reversed coordinates, and only then convert the
  selected sorted sequence with `np.asarray`; unsupported topology returns
  `None` without array conversion. `_7x_create_device_mesh` first checks the
  length and physical TPU shape, then performs `np.asarray -> gather ->
  reshape`.
* `create_device_mesh` performs shape `int(s)` conversion, the arbitrary-
  precision `math.prod`/device-count check, and `devices[-1]` dispatch before
  any generic `np.asarray` fallback. A handler's `None` result causes TPU
  fallback, not an eager conversion of the original sequence.

These orderings must be testable with fallible sequence and device-metadata
providers. In particular, a provider error must not be hidden by an earlier
eager array conversion or by a later reshape error.

## Source-defined behavior to preserve

### Shape, dispatch, and ordering

`create_device_mesh` first canonicalizes every shape item with `int(s)` and
rejects a shape if any conversion fails. It then uses Python `math.prod` and
requires the product to equal `len(devices)`. It dispatches by the last device's
`device_kind`, trying a registered TPU handler first. A handler returning
`None` falls through to the generic TPU path. `contiguous_submeshes` reaches
the TPU handler; `allow_split_physical_axes` reaches the ND-torus helper.

The GPU fallback sorts by `device.id`. The generic fallback preserves input
order. TPU handlers preserve their source-specific ring/iota order and reshape
in C order. Empty devices are not given a special source branch: source access
to the last device therefore has the corresponding Python failure.

`create_hybrid_device_mesh` groups by `process_index` when
`process_is_granule=True`, otherwise by `slice_index`; missing the selected
attribute raises the source `ValueError`. Keys are sorted by default, or
insertion order is retained when sorting is disabled. It validates the DCN
product, builds one mesh per granule, then assembles DCN blocks in the reshaped
index order. It does not pass `contiguous_submeshes` because that option is not
part of this API.

### TPU topology and errors

`_get_physical_tpu_mesh` computes coordinate bounds and core-on-chip bounds,
checks the device count, selects a shape based on TPU generation/megacore mode,
and fills an object grid. It rejects nonzero `z` coordinates for v2/v3,
rejects unsupported megacore modes, and reports a hole when the coordinates do
not form a contiguous cuboid. The exact source exception classes and messages,
including formatted device lists and shapes, are part of the compatibility
surface tested by `mesh_utils_test.py`.

The ND-torus assignment processes logical axes in reverse priority order. It
selects combinations of available physical axes whose product equals the
logical size. On failure it raises the source `NotImplementedError`, unless
axis splitting is enabled. The split path requires equal physical/logical
device counts, enumerates factor placements, chooses the source preference
ordering, and calls `_generate_logical_mesh`.

`_get_prime_factors` is independent of NumPy: it asserts `x > 0`, trial-divides
by 2 and then increments the candidate factor by one on every iteration
(`p += 1`, including even candidates), and returns sorted factors. It is the
clearest source-defined helper that can be ported without deciding any array or
device representation.

### Coercion, identity, and storage

`np.asarray` is intentionally not equivalent to "clone every device". With no
dtype argument it can reuse ndarray storage, and for an ndarray subclass it
returns a base-class view when that is possible; a list-like input normally
creates array storage. Advanced integer indexing always materializes a copy.
`reshape` and `transpose` retain a view when NumPy's strides permit it and may
copy otherwise. A Rust implementation must therefore use shared, view-aware
storage for the input/reshape/transpose path. Advanced gathers may copy storage
but must retain the identity-bearing device handles; owned-copy-everywhere
cannot silently erase the source aliasing behavior.

The source's object-array coercion accepts Python/NumPy array-like behavior and
can invoke user-defined conversion hooks. There is no Rust equivalent implied
by the repository requirements. A narrow fallible sequence/array provider and a
narrow fallible device-metadata provider can represent the source's
`__array__`, `__getitem__`, and property-access failure boundaries without a
Python or NumPy runtime. They must not cast devices to strings or invent a
fake Python object model. Error class, message, cause, and conversion ordering
for provider failures remain part of that narrow provider contract.

### Product and int64 boundaries

The initial public shape product is Python arbitrary-precision `math.prod`.
The assignment algorithm uses NumPy products over integer arrays and tuples;
assignment arrays are explicitly `np.int64`. The physical-device count and
DCN count also use `np.prod` in source paths. Internal NumPy fixed-width
operations must retain the source dtype and overflow behavior. In contrast,
`math.prod` remains arbitrary precision; public arbitrary-size integer values
must survive source validation and product comparison before narrowing at the
actual finite allocation or indexing boundary. A Rust `Vec<i64>` plus shape in
a small `AssignmentMatrix` is an ordinary representation of the source
`np.int64` matrix, not a new product policy and not a reason to invent checked
errors.

## Approved Rust ndarray boundary

R-21 authorizes `ndarray` 0.17.2 with standard features and the first
DeviceGrid/ring-handler implementation batch:

* A thin `DeviceGrid<D>` wraps ndarray storage/views and delegates reshape,
  transpose, strides, and indexing to the crate. `D` must be an identity-bearing device handle
  (eventually the PJRT device type), not a string or copied metadata record.
  `np.asarray`/reshape/transpose-compatible paths must be able to retain a
  shared view; advanced integer gathers must allocate new storage while
  retaining each `D` handle. It needs checked reshape, axis permutation,
  constant-index gather, and block assembly operations.
* Use an ndarray `Array2<i64>` for assignment matrices, with a JAX wrapper
  only if its behavior requires one. Its
  arithmetic must preserve the source i64 dtype/overflow behavior. It should
  expose the exact matrix values expected by the split-axis tests and feed only
  the logical mesh permutation logic.
* A small `DeviceDescriptor`/trait boundary must expose at least `id`,
  `platform`, `device_kind`, `coords`, `core_on_chip`, `process_index`, and
  `slice_index`, with absence/failure preserving the native/provider error
  boundary. The existing PJRT ownership contract should supply this rather
  than a new metadata clone.
* Constant ring permutations can be static integer slices. Reuse ndarray for
  their array indexing. This module does not introduce a Python bridge, fake
  JAX array/backend, or numerical tracing representation.

The ndarray dependency handles array mechanics; DeviceGrid handles only JAX
compatibility. Its ownership choice must preserve source-visible aliases:
ndarray ArcArray is copy on write, so shared writes need the appropriate
safe view/ownership adapter rather than an assumption that cloning is enough.
See [ndarray 0.17.2](https://docs.rs/ndarray/0.17.2/ndarray/) and its
[ArcArray contract](https://docs.rs/ndarray/0.17.2/ndarray/type.ArcArray.html).

The storage aliasing behavior of a Rust `DeviceGrid` must be stated explicitly:
the source can preserve views for `asarray`, reshape, and transpose, while
advanced gathers are copies. Shared view-aware storage is therefore part of the
host-array contract; an owned-copy-everywhere implementation would erase a
source-visible alias. Any view or copy must retain device identity, order,
shape, and mutation/error behavior.

## Coherent implementation batches

These are the smallest batches that keep source contracts coherent; they are
not implementation work in this research task.

1. **Pure integer batch:** `_get_prime_factors`, then tests for all factor
   cases. The source increments `p` by one, so this batch must not optimize the
   trial loop into an odd-only loop unless the observable result and cost
   contract are intentionally reviewed.
2. **First host-grid/ring batch (ready after root review):** add the minimal
   shared-storage/shape/stride `DeviceGrid` operations; static
   `_TRAY_RING_ORDER` and `_TRAY_2x2_RING_ORDER`; and
   `_tpu_v2_v3_create_device_mesh` plus `_v4i_v8i_create_device_mesh`.
   Preserve each source branch's `len`/shape checks and exact
   `asarray -> gather -> reshape` or `asarray -> reshape -> gather` order.
   Source nodes are lines 71-113 and handler-table entries 231-249 in
   `jax/_src/mesh_utils.py`; dependencies are only the internal grid, a
   fallible typed device sequence, and identity-bearing device handles. The
   focused tests should cover the v2/v3 eight-device branch, last-axis-eight
   branch, fallback reshape, v4/v8 four-device branch and `None` fallback,
   ring order, shape, handle identity, and alias-preserving input/reshape
   views. This batch deliberately does not implement a fake JAX array,
   numerical kernel, native topology algorithm, or full public dispatch.
3. **Assignment batch:** feasible factor enumeration, assignment preference,
   logical mesh generation, split-axis ND-torus, and direct ND-torus tests.
   This batch must include exact row-major shapes, transpose ordering, int64
   results, and the source fixed-width product behavior together.
4. **Host topology batch:** device descriptor/PJRT handles, physical TPU mesh,
   remaining TPU handlers, transpose trick, GPU/generic fallbacks, and
   `create_device_mesh`. It must be wired through the internal sharding caller
   and experimental alias together.
5. **Hybrid batch:** granule grouping/order, per-granule meshes, DCN block
   assembly, and both hybrid tests. It depends on batch 4 and the selected
   object-grid representation.

Decorator lookup is not applicable: `mesh_utils.py` declares no decorators or
decorator macros. The module wiring is the source inventory mapping
`jax/_src/mesh_utils.py` to `src/_src/mesh_utils.rs` and
`jax/experimental/mesh_utils.py` to `src/experimental/mesh_utils.rs`; the
tests map to `tests/mesh_utils_test.rs`. Native `xla_bridge.devices` and PJRT
device metadata remain an explicit integration edge, not a host-array port.

## Confirmed implementation boundary

The prime-factor helper and constant order tables are NumPy-independent.
DeviceGrid and the first ring handlers are authorized under R-21. Native
device adapters remain a separate dependency; host algorithms can be tested
with identity-bearing provider fixtures without claiming backend execution.

* Provide ordinary typed sequence/grid inputs and narrow fallible
  sequence/array/device providers for source-like conversion and indexing.
  Preserve access order, source class/message/cause, and original device
  handle identity. Reuse the existing source-error representation where its
  ownership bounds fit; do not discard a native cause or add unsafe thread
  guarantees to force an error or device into a core value.
* Accept shared host views through the Rust provider seam, retaining storage,
  offset, shape, and strides. Preserve asarray/reshape/transpose aliases and
  the storage-copy behavior of advanced gathers. This is a Rust provider API;
  it does not accept Python objects through a runtime bridge.
* Keep conversion, dtype, indexing, and allocation failures fallible at their
  actual source operation. If a concrete operation remains genuinely
  unresolved from the pinned source/specification, report that exact case
  before selecting different behavior.

No decision is needed about `Vec<i64>` versus a struct, checked versus NumPy
overflow, or owned versus view storage: those are already fixed above by the
source contract. Internal NumPy fixed-width arithmetic preserves source dtype
and overflow; `math.prod` remains arbitrary precision; and the host grid is
view-aware with gather copies. Device arrays remain host topology metadata and
must never become traced JAX arrays, kernels, or native algorithm replacements.

Proceed with the first host-grid/ring batch under this contract. Keep its
nodes active until implementation, source-derived tests, independent review,
and a current isolated Rust index establish the entire affected subtree.
