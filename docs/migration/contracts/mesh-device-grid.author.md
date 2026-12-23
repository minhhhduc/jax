# DeviceGrid and initial ring-handler implementation

Status: implemented in the first R-21 host-grid batch, 2026-12-13.

This slice maps the pinned `jax/_src/mesh_utils.py` helpers
`_tpu_v2_v3_create_device_mesh` and `_v4i_v8i_create_device_mesh`, together
with `_TRAY_RING_ORDER` and `_TRAY_2x2_RING_ORDER`, to
`src/_src/mesh_utils.rs`. The existing `_get_prime_factors` helper is retained
unchanged.

`DeviceGrid<D>` is a thin typed wrapper over ndarray views. Its backing values
are identity-bearing `Rc<D>` slots inside `Rc<RefCell<...>>`; this keeps reshape
and transpose views observably aliased even though ndarray `ArcArray` is
copy-on-write. Slot references are cloned while the short storage borrow is
held, then arbitrary `D::Clone` callbacks run only after that guard is dropped.
The wrapper stores signed offset/shape/stride metadata; ndarray validates
indexing, reshape, transpose, slicing, and advanced selection. `gather_axis`
uses ndarray `select`, then allocates fresh slots while retaining each device
object's `D` identity. `set` and `get` are thin ndarray accessors used to
verify the alias contract, including negative/nonstandard strides.

The sole raw ndarray constructor is the read-only view path. Before it runs,
the adapter checks every dimension, nonzero-shape product, signed span,
absolute stride, storage length, and base offset against `isize` and backing
allocation limits; the pointer remains local to the storage borrow. Mutation
never constructs a mutable raw ndarray view: it resolves the target through
the immutable ndarray view, drops the view and storage borrow, replaces the
single identity-bearing `Rc` slot, and drops the old value after the mutable
borrow. Repeated indices therefore retain NumPy-style shared-write behavior,
including overlapping and zero-stride views, without creating mutable raw
aliases or undefined behavior.

`MeshShapeInput` and `DeviceInput` are narrow Rust provider seams. Shape
dimensions remain `BigInt` through product validation and are narrowed only at
the finite ndarray allocation/view boundary. Handler branch order is source
order: probe device length, select the v2/v3 or v4i/v8i branch, convert with
`as_device_grid`, then gather/reshape in the same order as the pinned source.
Provider errors return the original `SourceError` class/message and stop later
operations. A v4i/v8i non-four-device input returns `None` for caller fallback.

Rust-specific differences are limited to typed shape/device inputs and
`Result`-returning operations; Python `**unused_kwargs` has no Rust equivalent
in this internal helper API. No public mesh dispatch, native device metadata,
traced array, or numerical backend behavior is claimed by this batch.

Focused evidence is in `tests/mesh_device_grid_test.rs` and
`tests/mesh_ring_test.rs`: ring values and shapes, all handler branches,
provider call order, arbitrary-precision dimensions, macro single evaluation,
shared reshape/transpose writes, overlapping/zero-stride shared writes, gather
copy isolation, and `Arc` device-handle identity. Regression fixtures also
verify empty-shape `IndexError` ordering, no eager view clones, reentrant
clone/drop callbacks outside storage borrows, and signed-stride aliasing.
