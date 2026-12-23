# Mesh-utils next handler batch: TPU v5e and v5p

Status: research contract only, 2026-12-13. This is the smallest coherent
handler batch after the accepted `_tpu_v2_v3_create_device_mesh` and
`_v4i_v8i_create_device_mesh` ring handlers. It does not implement code or
change graph state.

The source authority is JAX 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`jax/jax/_src/mesh_utils.py`. The existing Rust target is
`src/_src/mesh_utils.rs`; the accepted `DeviceGrid`/ring contract and safety
reviews remain authoritative. R-21 fixes the host-array boundary at ndarray
plus a thin identity-preserving `DeviceGrid`; this document does not introduce
a numerical array engine, a Python runtime, or a native backend.

## Recommended bounded slice

Port these source symbols together:

| Pinned source | Rust mapping | Role |
| --- | --- | --- |
| `_V5E_TRAY_RING_ORDER` (line 75) | `src/_src/mesh_utils.rs` | 4x2 v5e ring order: `[0,1,2,3,7,6,5,4]` |
| `_V5E_TRAY_IOTA_ORDER` (line 76) | same | 2x2x2 v5e iota order: `[0,4,2,6,1,5,3,7]` |
| `_V5P_2x2x2_ORDER` (line 77) | same | v5p 2x2x2 order: `[0,1,3,2,6,7,5,4]` |
| `_TRAY_4x4_RING_ORDER` (line 74) | same | v5e 4x4 order: `[0,1,2,3,7,6,5,9,10,11,15,14,13,12,8,4]` |
| `_v5e_create_device_mesh` (116-162) | `src/_src/mesh_utils.rs` | coordinate-sort, ring/iota gather, reshape |
| `_v5p_create_device_mesh` (165-192) | same | coordinate-sort, v5p gather, reshape |

The source handler table (234-249) maps `TPU v5 lite`, `TPU v5e`, and
`TPU v6 lite` to `_v5e_create_device_mesh`, and `TPU v5p` and `TPU v5`
to `_v5p_create_device_mesh`. A later typed dispatch surface can register
these associations; this batch must not invent a dynamically callable
Python-style registry or claim public `create_device_mesh` completion.

The 7x handler is deliberately excluded. `_7x_create_device_mesh`
(`194-228`) calls `_get_physical_tpu_mesh`, depends on a physical topology
grid and core metadata, and has a different dependency frontier. It should be
the next topology batch after that helper is ported, not silently approximated
by a repeated ring gather. Assignment enumeration, transpose tricks, public
dispatch, GPU/generic fallback, and hybrid assembly remain active.

## Exact source behavior and order

Both handlers first read all device coordinates to compute Python's
lexicographic `max` of the coordinate tuples, then sort the devices by
`tuple(reversed(coords))`. Python's stable `sorted` preserves input order for
equal keys. The implementation must retain identity-bearing device handles and
must not sort by display strings or device IDs.

For `_v5e_create_device_mesh`:

1. Read `coords` for the `max` scan and compute `bound_x = max_x + 1`,
   `bound_y = max_y + 1`, and `bound_z = max_z + 1`.
2. Read `coords` again for the stable reversed-coordinate sort.
3. If the bounds are `(2, 2, 1)` and there are four devices, convert the
   sorted sequence, gather `_TRAY_2x2_RING_ORDER`, and reshape to
   `mesh_shape`.
4. Otherwise, if there are eight devices, select
   `_V5E_TRAY_IOTA_ORDER` exactly when bounds are `(2, 2, 2)`; otherwise
   select `_V5E_TRAY_RING_ORDER`. Convert, gather, then reshape.
5. Otherwise, if bounds are `(4, 4, 1)` and there are 16 devices, evaluate
   `max(mesh_shape)`. Only when it equals 16, convert, gather
   `_TRAY_4x4_RING_ORDER`, and reshape. A non-replica shape returns `None`.
6. Every other topology or count returns `None` without device-grid
   conversion.

For `_v5p_create_device_mesh`:

1. Perform the same two coordinate passes and stable reversed-coordinate sort.
2. Only bounds `(2, 2, 2)` with eight devices are supported. Convert the
   sorted sequence, gather `_V5P_2x2x2_ORDER`, and reshape.
3. Every other topology or count returns `None` without conversion.

The successful paths are therefore `metadata scan -> metadata sort -> ordered
conversion -> advanced gather (fresh storage) -> reshape`. The source does not
convert the original input before metadata or sorting. A provider failure in
either coordinate pass stops before sorting, conversion, gather, or reshape.
Returning `None` is a normal handler fallback, not an error.

The source uses `getattr(d, "coords", (0, 0, 0))`; a missing coordinate
attribute has the default triple rather than an invented hard failure. Native
device descriptors normally provide a three-element integer coordinate tuple.
The adapter must preserve the source class/message/cause for a failing
attribute or malformed coordinate sequence instead of hiding it in a generic
reshape error. `max(mesh_shape)` is evaluated only in the v5e 4x4/16 branch;
an invalid or empty shape must not be probed on fallback branches. Successful
gather and reshape failures remain ordered after conversion and gathering.

## Required Rust provider boundary

The existing `DeviceInput<D>` only exposes `device_len` and conversion of
the original order. It is sufficient for the accepted ring handlers but
cannot represent the two metadata passes and a reordered conversion without
adding a new narrow seam. The next implementation should add a typed adapter,
for example a `DeviceMetadataInput<D>`/`DeviceDescriptorProvider` boundary,
with these source-visible capabilities:

- ordered length and coordinate access for every input device, with the
  `coords` default `(0, 0, 0)` represented explicitly;
- preservation of the original device index and identity-bearing `D` handle;
- stable sorting by reversed coordinate tuple, without invoking arbitrary
  `Clone`, formatting, hashing, or user callbacks while a storage borrow is
  held;
- conversion of the selected sorted order only after both metadata passes;
- fallible access to `mesh_shape` values for the one source branch that calls
  `max(mesh_shape)`.

The descriptor need not expose `platform`, `device_kind`, `id`,
`process_index`, or `slice_index` for these two direct handlers. Those
fields belong to public dispatch, physical topology, or hybrid batches. The
existing host-grid architecture still requires them eventually, but adding
them here would widen this batch without source need. `D` remains the device
identity; metadata must not be copied into a replacement string-keyed device
record.

`DeviceGrid::gather` is the correct ndarray-backed advanced-indexing
operation: it produces fresh grid storage while retaining each device handle.
Reshape may remain a shared view when the layout permits it, as established by
the device grid contract. The implementation must preserve the accepted
no-clone-under-borrow and raw-view safety invariants.

## Tests required for a complete slice

Add source-shaped tests beside the existing mesh ring/grid tests. Use
identity-bearing mock devices with `(id, coords)` and fallible
metadata/conversion providers; do not run Python.

- v5e 4x2/8-device ring produces
  `[0,1,2,3,7,6,5,4]` after arbitrary input ordering;
- v5e 2x2x2/8-device topology produces the iota order
  `[0,4,2,6,1,5,3,7]`;
- v5e 2x2x1/4-device topology reuses the existing 2x2 ring order;
- v5e 4x4/16-device topology uses the 4x4 order only when
  `max(mesh_shape) == 16`, and returns `None` otherwise;
- v5p 2x2x2/8-device topology produces
  `[0,1,3,2,6,7,5,4]`; unsupported counts/topologies return `None`;
- reversed input and equal coordinate keys verify stable sorting and handle
  identity, not merely equal display values;
- an event-logging provider proves the first coordinate scan, second sort-key
  scan, selected-order conversion, gather, and reshape order. A fallback
  case proves conversion is not called after `None` is determined;
- coordinate/provider failures preserve their source error and prevent later
  conversion; a reshape mismatch occurs only after the selected gather;
- the v5e 4x4 branch checks `mesh_shape` only after its topology/count branch;
  other fallback branches do not force shape conversion;
- function-like macro forms use one shared implementation, evaluate each
  expression once in source order, and preserve the direct function result and
  error path. The existing v2/v3, v4i/v8i, and prime-factor tests remain
  unchanged.

The source's current `mesh_utils_test.py` exercises v5e public dispatch at
lines 603-613 and uses mock coordinate-bearing devices at lines 181-188. The
Rust equivalent should additionally test the direct v5p handler because the
baseline test has no hardware-independent v5p case. Do not claim public
`create_device_mesh` tests until the descriptor and dispatch dependencies are
implemented.

## Dependency and graph frontier

The source graph identifies these active roots in
`jax-v0-12-1-full-reference-20261211`:

- `function:jax/jax/_src/mesh_utils.py#_v5e_create_device_mesh`, lines
  116-162, 21 owned children;
- `function:jax/jax/_src/mesh_utils.py#_v5p_create_device_mesh`, lines
  165-192, 13 owned children;
- `function:jax/jax/_src/mesh_utils.py#_7x_create_device_mesh`, lines
  194-228, 10 owned children, intentionally deferred;
- `file:jax/jax/_src/mesh_utils.py`, including handler-table entries
  234-249 and the active `create_device_mesh` caller at 814-895.

Read-only depgraph queries confirmed the v5e/v5p/7x roots and their source
locations, but the mutable graph revision changed during coordinator refreshes;
individual edge results are not used as freshness or completion evidence. The
connected GitNexus MCP registry did not expose a repository named `jax` during
this research, so no GitNexus call graph is claimed. Root's current isolated
Rust index receipt is the relevant Rust evidence: `source3c899ce`, 503 tests,
95 Rust files, 362 indexed files, 7,546 nodes, zero cycles/exclusions. It is
used only to confirm the accepted DeviceGrid/ring baseline, not to prove this
unimplemented handler batch.

The remaining crossing edges are source-defined: handler-table dispatch from
`create_device_mesh`, device-kind metadata, the future physical TPU mesh for
7x, and the experimental alias
`jax/experimental/mesh_utils.py -> _src.mesh_utils`. No decorator is present
in this source file; the decorator-to-macro map has no applicable entry.
R-10 still requires function and function-like macro forms for the translated
Rust API, but no attribute macro is warranted.

## Ready versus unresolved

Ready under existing decisions: the four constant orders, coordinate-based
stable sort, v5e/v5p branch predicates, ordered metadata/conversion protocol,
ndarray gather/reshape, identity preservation, `None` fallback, and focused
provider tests. No choice about external NumPy, ndarray, or integer product
policy is open for this batch.

Still active and outside this contract: the public handler registry/dispatch
representation, native PJRT device descriptor implementation,
`_get_physical_tpu_mesh`, 7x topology and core-axis priority,
assignment/splitting algorithms, GPU and generic fallback, contiguous-submesh
transpose tricks, hybrid mesh assembly, experimental/public exports, and
backend/platform selection (Q-04). These are not reasons to alter the two
source handlers or to substitute a fake device model. Keep their source roots
active until their own contracts and native ownership evidence exist.
