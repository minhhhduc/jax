# Mesh transpose trick

This slice ports the pinned JAX 0.12.1 `_TRANSPOSE_TRICKS` literal table and
`_transpose_trick` helper (`jax/jax/_src/mesh_utils.py:41-69, 777-802`). The
ordered static slices preserve topology and available-mesh-shape insertion
order for source diagnostics.

The Rust helper materializes `mesh_shape` before topology validation, removes
only dimensions exactly equal to one, preserves arbitrary-precision shape
values until table matching/diagnostic formatting, and delegates the selected
permutation to `DeviceGrid::transpose`. Transpose therefore preserves the
existing storage identity/view behavior and device handles.

Focused tests cover every table entry, permutation value order, trivial-dimension
filtering, view identity, exact unsupported-topology and unsupported-shape
diagnostics, provider-before-topology ordering, and root/facade macro
evaluation-once parity.

This slice does not wire `create_device_mesh`, implement public dispatch, add
native code, add external NumPy/Python, or mutate graph/index state.
