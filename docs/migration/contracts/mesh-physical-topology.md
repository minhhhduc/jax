# Physical TPU topology and 7x mesh contract

Status: research contract only, 2026-12-13. This document defines the
smallest source-complete topology batch after the accepted `DeviceGrid` and
the v5e/v5p metadata handlers. It does not implement production code, native
descriptors, or public dispatch.

The source authority is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`jax/jax/_src/mesh_utils.py`:

- `_7x_create_device_mesh`, lines 194-228;
- `device_kind_handler_dict`, lines 234-249;
- `_get_physical_tpu_mesh`, lines 693-773;
- `create_device_mesh`, lines 814-895 and its physical-mesh callers.

The Rust host-array boundary is fixed by R-21: reuse `ndarray` through the
thin identity-preserving `DeviceGrid`, with no NumPy runtime, Python bridge,
new array engine, or fake native backend. The existing v5 seam is the
reference provider boundary for sorted handlers: it materializes identity-
bearing handles before key reads. Physical topology must additionally retain
the source's fresh live iterator/field-access phase boundaries described below;
it must not turn the whole method into one v5-style snapshot. See [host device grids](../../architectures/host-device-grids.md) and the
[v5 handler contract](mesh-next-handlers.md) for those already-accepted
invariants.

## Minimal complete batch

Port these source-defined pieces together:

| Source | Rust responsibility | Boundary |
| --- | --- | --- |
| `_get_physical_tpu_mesh` | Build a physical object grid from device coordinates and core IDs | Requires a native-field metadata provider; no backend initialization |
| `_7x_create_device_mesh` | Validate count, inspect physical shape, gather repeated 2x2x2 rings, reshape | Depends on the physical helper and existing `DeviceGrid` |
| `_7X_TRAY_2x2x2_RING_ORDER` | `[0, 1, 2, 3, 6, 7, 4, 5]` | Must remain a constant, not recomputed |

The batch may expose direct functions and function-like macro forwards through
one shared implementation. It must not register the handlers in the public
dynamic table yet. The table remains active and source-defined: `TPU7x` and
`TPU7` select `_7x_create_device_mesh`, while public `create_device_mesh` can
fall back to general topology logic when a handler returns `None`.

Still outside this batch are handler registration/public exports, general
`create_device_mesh` assignment and transpose logic, hybrid mesh assembly,
process/slice splitting, GPU/generic fallback, native PJRT device creation,
and backend/platform selection (Q-04). Their source roots remain active.

## Native metadata required

The physical helper reads only these fields from each device object:

| Field | Use | Required Rust representation |
| --- | --- | --- |
| `device_kind` on the first device | Selects the physical output branch | Source-compatible string/enum value, with first-device-only semantics |
| `coords` | Position-wise min/max, normalized placement, hole detection | Ordered integer sequence; preserve arbitrary-precision Python-int behavior until host allocation/index boundaries |
| `core_on_chip` | Position-wise min/max and optional core axis | Integer with source-preserving arithmetic and fallible host-index conversion |
| `core_on_chip` (again) | Megacore assertion diagnostic | Preserve the source's second field read; do not substitute a device `id` |
| device `repr` | Megacore and hole assertion diagnostics | Provider-supplied source-facing representation, or an explicitly retained diagnostic error |
| device identity handle | Object-array contents and returned mesh | The identity-bearing `D` handle from placement; no replacement metadata record or string key |

`platform`, `process_index`, and `slice_index` are not read by either helper.
They must remain available on the eventual native descriptor because other
source callers use them: process/slice fields belong to hybrid assembly and
device splitting, not this topology batch. Do not add fake process metadata
just to satisfy this contract.

The provider should layer over the accepted v5 `DeviceMetadataInput<D>` rather
than introduce a second device sequence abstraction, but physical topology
must not blindly reuse v5's whole-method capture. The source reacquires the
input sequence for each phase. A minimal physical extension therefore exposes
fresh, ordered phase iterators/views for:

1. first-device `device_kind` access;
2. the complete `coords` list comprehension;
3. a fresh `core_on_chip` iterator for `max`;
4. a separate fresh `core_on_chip` iterator for `min`;
5. the placement loop, which rereads each device's `coords` and
   `core_on_chip`, and retains the actual identity handle for the output.

The first coordinate list must finish before either core extrema iterator is
read. The extrema passes must not be combined, and the placement pass must not
be replaced by cached coordinate/core records merely because v5 sorting needs
captured handles. A stable native device sequence may implement these phases
with repeated iteration over the same identity-bearing storage, but provider
callbacks and field access must retain the source-visible phase boundaries.
Providers must release any storage borrow before arbitrary cloning, formatting,
or native work, as required by the accepted grid safety contract.

## `_get_physical_tpu_mesh` exact behavior

The source operation order is part of the contract:

1. Read `jax_devices[0].device_kind` through a fresh first-element access. An empty input naturally fails at the
   first-element access; the Rust adapter must not silently return an empty
   grid.
2. Materialize `d.coords` for every input device in input order. The length of
   the first coordinate sequence defines `coord_size`; later sequences are
   indexed at those positions by the source.
3. For every coordinate position, compute position-wise `max` and `min`, then
   `dims = tuple(high - low + 1 for high, low in zip(max_coords, min_coords))`.
   This is not a lexicographic maximum and not a componentwise maximum tuple.
4. Reacquire the input and compute `max(d.core_on_chip)`, then reacquire it
   again and compute `min(d.core_on_chip)`, then
   `cores_per_chip = max_core - min_core + 1`.
5. Assert `len(dims) == 3`, with the tuple as the assertion value.
6. Assert
   `len(jax_devices) == np.prod(dims) * cores_per_chip`, with the source
   diagnostic containing `jax_devices=`, `dims=`, and `cores_per_chip=`.
7. Select the output branch from the *first* device's `device_kind`; do not
   validate that all device kinds agree before this branch.
8. Reacquire the input for placement. Reread each device's `coords` and
   `core_on_chip`, allocate an object grid initialized with `None`, place each
   actual device handle using normalized coordinates, and perform the
   branch-specific core checks below.
9. If any slot remains `None`, raise the exact hole assertion class/message
   family. Otherwise return a grid containing the original identity handles.

Branch behavior:

- `TPU v2`/`TPU v3`: output shape is `dims[:2] + (cores_per_chip,)`.
  Every device must have `coords[2] == 0`; placement indexes
  `(x-min_x, y-min_y, core_on_chip-min_core)`.
- `TPU7x`, `TPU7`, `TPU8i`, or `TPU v5p`/`TPU v5` when
  `cores_per_chip == 2`: output shape is `dims + (cores_per_chip,)`.
  Placement indexes normalized x, y, z, and core axes.
- Every other kind: output shape is `dims`. Each device must have
  `core_on_chip == 0`; otherwise raise the source-formatted assertion:
  `Creating meshes for TPU >v3 requires one device per chip ("megacore" mode). Got device id {d.core_on_chip} for a device of kind {device_kind}: {d}.`
  Placement indexes normalized x, y, and z.

Coordinate offsets are allowed: normalization subtracts each position-wise
minimum, so `(1, 0, 4)` can be the first corner. Negative coordinates remain
valid source integers. Missing coordinates are not a default in this helper;
that `(0, 0, 0)` default belongs to the v5e/v5p `getattr` adapter and must not
be silently reused for a native physical descriptor whose `coords` field is
missing.

The hole check is semantically important. Equal coordinates or duplicate core
IDs can overwrite a slot; because the count assertion has already established
the expected population, an overwritten slot normally leaves a `None` hole.
The final check must therefore occur after all placement, not merely compare
counts. Return `DeviceGrid<D>` only after all slots are populated.

## `_7x_create_device_mesh` exact behavior

The handler is deliberately small and has an early fallback:

1. If `len(devices) % 8 != 0` or `len(devices) > 32`, return `None` without
   reading device metadata, physical shape, or `mesh_shape`.
2. Call `_get_physical_tpu_mesh(devices)` and read its shape.
3. If physical shape axis 0 or axis 1 is greater than 2, return `None` without
   ring gathering or reshape. The physical helper has already completed its
   source validation and hole check.
4. For each `i` in `range(0, len(devices), 8)`, append
   `[x + i for x in _7X_TRAY_2x2x2_RING_ORDER]` to an index vector. The
   repeated rings preserve input sequence order and do not inspect
   `process_index` or `slice_index`.
5. Convert the original device sequence to an object grid, apply advanced
   indexing with the complete index vector, then reshape to `mesh_shape`.
   Return the resulting grid and preserve each original identity-bearing
   device handle.

The physical shape is the authoritative gate; `_7x_create_device_mesh` must
not infer a 7x topology from count alone or substitute a repeated v5 ring.
The source does not special-case a mesh-shape mismatch before the final
reshape. A mismatch therefore occurs after physical validation and gather.

## ndarray and integer boundary

R-21 requires the Rust operation to retain NumPy host-array semantics through
`ndarray`:

- advanced integer indexing creates fresh storage while retaining the same
  device objects; basic reshape can remain a shared view where the layout
  permits it ([NumPy indexing](https://numpy.org/doc/stable/user/basics.indexing.html));
- an object `empty` grid starts with `None`-equivalent holes, enabling the
  post-placement check ([`numpy.empty`](https://numpy.org/doc/stable/reference/generated/numpy.empty.html));
- the population assertion uses source `np.prod` coercion and dtype behavior,
  not an unexplained arbitrary-precision or unconditional `i64` product
  ([`numpy.prod`](https://numpy.org/doc/stable/reference/generated/numpy.prod.html));
- the final hole test is the object-array `any` reduction
  ([`numpy.any`](https://numpy.org/doc/stable/reference/generated/numpy.any.html)).

Coordinate and core calculations should remain `BigInt` until a source-
equivalent NumPy coercion or finite ndarray shape/index boundary is reached.
The source uses flexible Python integers for coordinate arithmetic, then passes
the Python-int `dims` tuple to `np.prod`. NumPy's documented rules are:

- an inferred integer array uses the platform/default integer for `prod` (and
  integer reduction is modular on overflow);
- if the input cannot be represented by a normal numeric dtype, NumPy's
  promotion rules may select `object`, in which case Python-object
  multiplication retains arbitrary precision;
- explicit or otherwise forced conversion of an oversized Python integer can
  raise `OverflowError`, rather than silently becoming a valid small integer.

The source then multiplies the `np.prod(dims)` scalar by the Python
`cores_per_chip` scalar. That second scalar coercion is part of the same
boundary: a fixed-width NumPy scalar can reject an oversized Python integer,
whereas an object result retains Python multiplication. It must not be
rewritten as an unconditional Rust `BigInt * BigInt` or `i64 * i64` path.

Likewise, `np.empty` receives the resulting Python/NumPy shape values only
after the count assertion. Invalid or unrepresentable shape values map to the
source `ValueError`/`OverflowError` boundary; a failed object-pointer
allocation maps to `MemoryError`. The object-array `None` initialization is
not a substitute for catching allocation failure.

Therefore the Rust adapter must model the source coercion boundary, retain
arbitrary-precision values until that decision, and never unconditionally
narrow dimensions to `i64` or replace the source product with an always-
checked BigInt product. The official promotion guidance documents both the
default integer rule for `prod` and object fallback when no numeric promotion
is viable ([NumPy promotion](https://numpy.org/doc/stable/reference/arrays.promotion.html)).

## Error and identity contract

Tests must preserve operation order and source error class/cause for:

- empty input, coordinate/core provider failure, and malformed coordinate
  length;
- non-three-dimensional coordinates (the tuple assertion occurs after extrema
  work), population/product mismatch, and negative/overflowing host indices;
- v2/v3 nonzero z coordinates;
- unsupported-kind megacore devices, including the exact diagnostic fields;
- duplicate placements or missing cuboid slots (the hole assertion);
- unsupported 7x physical x/y dimensions (`None` without gather/reshape);
- final reshape mismatch, which occurs only after physical validation and
  advanced gather.

Every successful output must contain the original identity-bearing handles.
Tests should use pointer-identity-bearing typed records, not equal integers or
display strings. Conversion, advanced gather, and reshape must not invoke
user `Hash`, `Eq`, formatting, or callbacks while a grid borrow is held.

The implementation contract adds canonical `OverflowError` and `MemoryError`
variants to `SourceErrorClass` (including their normal display/source-class
plumbing). Use `OverflowError` for source-compatible integer/shape coercion
failure and `MemoryError` for failed object-grid allocation; do not collapse
either into `ValueError`. NumPy documents that fixed-size integer coercion can
raise `OverflowError`, while its object `empty` allocation is a real data
allocation boundary ([array creation](https://numpy.org/doc/stable/user/basics.creation.html),
[NumPy memory management](https://numpy.org/doc/stable/reference/c-api/data_memory.html)).
An incompatible reshape remains `ValueError`, matching the documented reshape
contract ([`numpy.reshape`](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html)).
The native descriptor's own malformed-component policy remains Q-06; it does
not block the pure host topology implementation.

## Tests for a complete bounded slice

Use Rust-only typed metadata providers and topology fixtures; these validate
the host algorithm and provider order, not a real TPU backend. Do not execute
Python, instantiate a fake PJRT backend, or claim native-device coverage.

Required cases:

- offset cuboids, nontrivial x/y/z extents, negative coordinates, and both
  one-core and multi-core branches;
- v2/v3 shape and z assertion, v5p/v5 two-core axis, 7x/7/8i core axis, and
  ordinary one-device-per-chip output;
- count/product mismatch, malformed coordinate rank, duplicate/hole, and
  megacore diagnostics with class/message/cause checks;
- identity preservation through physical placement, 7x repeated-ring gather,
  and reshape; gather must produce fresh storage while retaining handles;
- provider event logs proving fresh source-phase access for first-device kind,
  the complete coordinate list, separate max-core and min-core passes,
  rank/count assertions, branch placement rereads, hole check, and final
  conversion order; failures must stop later fields and conversion;
- 7x early count fallback and x/y physical-shape fallback must not read
  metadata beyond the source-required boundary;
- 7x one-ring and multi-ring order, final reshape mismatch, direct function,
  root macro, and source-facade macro forms with single evaluation.

Keep real native descriptor/client lifecycle tests in the native integration
workstream. A source-shaped provider test is evidence for this host algorithm
only and cannot close the native-field or backend frontier.

## Graph and dependency frontier

Read-only upstream graph context at the pinned source identifies:

- `_7x_create_device_mesh` as the caller of `_get_physical_tpu_mesh`;
- `create_device_mesh` as the dynamic handler-table consumer and physical-mesh
  fallback caller;
- `device_kind_handler_dict` entries for `TPU7x` and `TPU7`;
- hybrid/experimental mesh callers that remain downstream and active.

The graph is reference evidence, not behavioral proof. No graph/index state is
changed by this contract. The dynamic handler dictionary, public dispatch,
physical assignment, hybrid assembly, and native descriptor roots remain
active until their own source-complete contracts and reviews exist.

## Ready versus unresolved

Ready without a user choice: the physical coordinate/core algorithm, exact
branch predicates, first-device kind selection, normalized placement, hole
assertion, 7x count/shape gates, ring indices, ndarray copy/reshape boundary,
identity preservation, provider call order, and the exclusion of process and
slice metadata from this direct helper batch.

Genuinely unresolved and requiring root escalation before implementation:

- concrete native descriptor/provider type and ownership/thread boundary for
  `device_kind`, coordinates, core IDs, and repr. The pure host `D` identity
  seam is ready under R-21; only native ownership/lifecycle remains Q-06;
- whether the public dynamic handler registry will use a typed enum, map, or
  another Rust dispatch surface; this contract intentionally does not choose;
- the native backend/platform policy and real TPU/PJRT validation plan.

These questions do not justify weakening the source-defined host algorithm or
claiming `_get_physical_tpu_mesh`, `_7x_create_device_mesh`, or public mesh
dispatch complete before the provider and native boundaries are accepted.
